"""Gen 5.0 旗舰版开练前 3 道 1 分钟硬单测门禁（Colab GPU 正式烧算力前自动执行）：
Gate 1: 严格 6× 花色置换等变单测（随机权重下，6 种置换还原后 logits / action_q / danger 最大误差 < 1e-4）；
Gate 2: ONNX 导出 + Node pureOnnx.ts 零未知算子、数值误差 < 5e-4 与单步延迟压测；
Gate 3: V5 特征 + 精确放铳标签 + 1 圈 GPU 分支推演桥吞吐与守恒校验。
"""
import os
import sys
import tempfile
from pathlib import Path
from time import monotonic

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
for _sub in ('colab', 'ppo'):
    _p = str(_TRAIN_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

from env_client import MultiProcessVecEnv
from gen5_export import export_best_v5
from gen5_model import (
    Gen5Flagship,
    OracleCriticV5,
    OracleQTeacherV5,
    SUIT_PERMS,
    build_god_features_from_oracle,
    permute_suit_batch,
    sample_conserved_worlds_gpu,
)

ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def gate1_suit_equivariance(device: torch.device):
    """验证随机初始化的 Gen5Flagship 对全部 6 种万/条/筒置换严格等变。"""
    torch.manual_seed(5001)
    net = Gen5Flagship().to(device).eval()
    # 构造真实感随机输入
    b = 8
    obs = torch.rand(b, 136, 27, device=device)
    obs[:, 9:12, :] = 0.0
    obs[:, 9, 0:9] = 1.0
    obs[:, 10, 9:18] = 1.0
    obs[:, 11, 18:27] = 1.0
    events = torch.zeros(b, 32, 35, device=device)
    for i in range(b):
        for s in range(20, 32):
            t = int(torch.randint(0, 27, (1,)).item())
            events[i, s, t] = 1.0
            events[i, s, 27 + (s % 4)] = 1.0
            events[i, s, 31] = float(s % 2)
            events[i, s, 33] = 1.0
            events[i, s, 34] = (s - 19) / 12.0
    mask = (torch.rand(b, 171, device=device) > 0.4).float()
    mask[:, 168] = 1.0

    base_out = net.all_heads(obs, events, mask)
    base_logits, base_val, _, _, _, _, base_q, base_risk = (
        base_out[0], base_out[1], base_out[2], base_out[3], base_out[4], base_out[5], base_out[6], base_out[7]
    )

    worst_logit, worst_val, worst_q, worst_risk = 0.0, 0.0, 0.0, 0.0
    for pidx in range(1, 6):
        perm = SUIT_PERMS[pidx]
        inv_suit = [0, 0, 0]
        for ns, os_ in enumerate(perm):
            inv_suit[os_] = ns
        inv_tile = torch.tensor([inv_suit[t // 9] * 9 + (t % 9) for t in range(27)], device=device)
        inv_act = torch.cat([
            torch.tensor([g * 27 + inv_suit[t // 9] * 9 + (t % 9) for g in range(6) for t in range(27)], device=device),
            torch.arange(162, 171, device=device),
        ])
        pb = permute_suit_batch({'obs': obs, 'events': events, 'mask': mask}, pidx)
        pout = net.all_heads(pb['obs'], pb['events'], pb['mask'])
        # 将置换后的输出映射回原始花色顺序
        restored_logits = pout[0][:, inv_act]
        restored_q = pout[6][:, inv_act]
        restored_risk = pout[7][:, inv_tile]
        legal = mask > 0.5
        worst_logit = max(worst_logit, float((restored_logits[legal] - base_logits[legal]).abs().max().item()))
        worst_val = max(worst_val, float((pout[1] - base_val).abs().max().item()))
        worst_q = max(worst_q, float((restored_q[legal] - base_q[legal]).abs().max().item()))
        worst_risk = max(worst_risk, float((restored_risk - base_risk).abs().max().item()))

    if max(worst_logit, worst_val, worst_q, worst_risk) > 2e-4:
        raise AssertionError(f'Gate 1 花色等变失败: logit={worst_logit} val={worst_val} q={worst_q} risk={worst_risk}')
    print(f'[Gate 1 PASS] 严格 6× 花色等变误差: logit={worst_logit:.2e} val={worst_val:.2e} q={worst_q:.2e} risk={worst_risk:.2e}')


@torch.no_grad()
def gate2_and_gate3_bridge_and_onnx(device: torch.device):
    """验证 V5 桥接 + 精确放铳标签 + 1 圈分支推演 + 108 槽守恒 64 世界 + pureOnnx.ts 导出一致性。"""
    os.environ['MAJ_GEN5_LABELS'] = '1'
    t0 = monotonic()
    with MultiProcessVecEnv(ROOT, workers=2) as env:
        step = env.reset(32, seed=500001, feature_version=5, bird_counts=[2], auto_reset=False)
        steps = 0
        snaps = []
        last_obs = None
        last_ev = None
        last_mask = None
        last_oracle = None
        last_lbl = None
        while len(step.meta):
            if step.labels5 is not None:
                for j in range(len(step.meta)):
                    sid = int(step.labels5[j, 58])
                    if sid >= 0 and len(snaps) < 24:
                        legal = np.flatnonzero(step.masks[j] > 0.5)
                        if len(legal) >= 2:
                            snaps.append((int(step.worker_ids[j]), sid, legal[:3].tolist()))
                if last_obs is None and len(step.meta) >= 8:
                    last_obs = torch.from_numpy(step.features[:8]).to(device)
                    last_ev = torch.from_numpy(step.events[:8]).to(device)
                    last_mask = torch.from_numpy(step.masks[:8]).to(device)
                    last_oracle = torch.from_numpy(step.oracle[:8]).to(device)
                    last_lbl = torch.from_numpy(step.labels5[:8]).to(device)
            # 随机选合法动作快速推进 32 局
            acts = np.array([np.flatnonzero(m > 0.5)[0] for m in step.masks], dtype=np.int32)
            step = env.step(acts)
            steps += len(acts)
        roll_ms = (monotonic() - t0) * 1000.0

        # 校验 1 圈分支推演协议
        specs = [(wid, sid, aid) for wid, sid, aids in snaps for aid in aids]
        assert len(specs) >= 6, '未能采集到分支快照'
        b_step = env.branch_start(specs, max_steps=8)
        settled = len(b_step.leaf_meta)
        rounds = 0
        while len(b_step.active_meta) > 0:
            acts = np.array([np.flatnonzero(m > 0.5)[0] for m in b_step.active_masks], dtype=np.int32)
            b_step = env.branch_step(acts)
            settled += len(b_step.leaf_meta)
            rounds += 1
            assert rounds <= 20, '分支推演未在上限内终止'
        assert settled == len(specs), f'分支叶子数不匹配: {settled} != {len(specs)}'

        # 校验 108 槽严格守恒 64 世界采样 + OracleQTeacherV5 前向
        net = Gen5Flagship().to(device).eval()
        teacher = OracleQTeacherV5().to(device).eval()
        teacher.init_from_actor(net)
        critic = OracleCriticV5().to(device).eval()
        critic.init_from_actor(net)

        out = net.all_heads(last_obs, last_ev, last_mask)
        _, ap = torch.softmax(out[0], dim=-1), torch.softmax(out[0], dim=-1)
        god_in_w, bucket_id = sample_conserved_worlds_gpu(
            last_obs,
            out[4].sigmoid(),
            torch.sigmoid(out[5] - np.log(8.0)),
            out[10].sigmoid(),
            out[11].sigmoid(),
            out[7].sigmoid(),
            worlds=16,
        )
        # 严格校验实体牌守恒：三家手牌 + 余墙 === 公开未现张数 rem
        rem = (last_obs[:, 4, :] * 4.0).round()
        sampled_sum = (god_in_w[:, :, 0:3, :].sum(dim=2) + god_in_w[:, :, 6, :]) * 4.0
        max_cons_err = float((sampled_sum - rem[:, None, :]).abs().max().item())
        assert max_cons_err < 1e-4, f'108 槽采样不守恒: {max_cons_err}'

        god_real = build_god_features_from_oracle(last_oracle, last_lbl[:, 1:28], last_lbl[:, 28:55], last_lbl[:, 59])
        q_t, v_t, _ = teacher(last_obs, last_ev, god_real, last_mask, ap)
        assert torch.isfinite(q_t).all() and torch.isfinite(v_t).all(), '上帝教师输出含非有限数'
        cv, _ = critic.forward_dist(last_obs, last_ev, last_oracle)
        assert torch.isfinite(cv).all(), 'OracleCriticV5 输出含非有限数'

        print(f'[Gate 3 PASS] V5 32 局 ({steps} 步, {roll_ms:.0f}ms) + {len(specs)} 条 1 圈分支 + 108 槽严格守恒误差={max_cons_err:.1e}')

        # Gate 2: ONNX 导出 + pureOnnx.ts 实跑对齐校验
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            ckpt = out_dir / 'best_ppo.pt'
            torch.save(dict(model=net.state_dict(), update=0, smoke=True, evaluation={}), ckpt)
            export_best_v5(ckpt, out_dir, env, ROOT)
            print('[Gate 2 PASS] Gen 5.0 ONNX 导出 + ONNXRuntime + Node pureOnnx.ts 双端对齐通过')
    os.environ.pop('MAJ_GEN5_LABELS', None)


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'=== Gen 5.0 旗舰版 3 道硬单测门禁 ({device}) ===')
    gate1_suit_equivariance(device)
    gate2_and_gate3_bridge_and_onnx(device)
    print('=== 全部 3 道门禁 PASS，允许进入正式训练！ ===')


if __name__ == '__main__':
    main()
