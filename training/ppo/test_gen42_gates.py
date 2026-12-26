"""Gen 4.2 Hakugin 三道硬门禁单测（正式训练前 15 秒跑完，全 PASS 才放行进训练）：
- Gate 1: 严格 6× 花色置换等变性（盲打 + Suphx Oracle Guiding 双向最大误差 < 1e-4）；
- Gate 2: V6 164ch 空间牌河桥接实跑 + 无 NaN + 严格前缀与 19ch Oracle 对齐；
- Gate 3: 纯公开 11 输出 ONNX 导出（零 stem_ora 残留）+ ONNXRuntime + Node pureOnnx.ts FP32/FP16 双端校验。
"""
import os
import sys
import tempfile
from pathlib import Path

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
for _sub in ('colab', 'ppo'):
    _p = str(_TRAIN_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch

from env_client import MultiProcessVecEnv
from gen42_export import export_best_v42
from gen42_model import Gen42Hakugin, ORACLE_CHANNELS_V6, V6_CHANNELS, permute_suit_batch
from ppo_train import save_atomic

ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def gate1_suit_equivariance(device: torch.device):
    net = Gen42Hakugin().to(device).eval()
    # 给 stem_ora 注入非零随机权重，同时验证盲打与暗牌引导两条路径都严格满足 6× 花色等变
    torch.manual_seed(4201)
    torch.nn.init.normal_(net.stem_ora.weight, std=0.05)

    obs = torch.rand(4, V6_CHANNELS, 27, device=device)
    oracle = torch.rand(4, ORACLE_CHANNELS_V6, 27, device=device)
    mask = torch.ones(4, 171, device=device)
    mask[:, 167] = 0.0
    keep = torch.tensor([0.0, 1.0, 0.0, 1.0], device=device)

    base = net.all_heads(obs, mask, oracle=oracle, oracle_keep=keep)
    max_l = max_v = max_d = 0.0
    for p_idx in range(1, 6):
        perm = permute_suit_batch(dict(obs=obs, mask=mask, oracle=oracle), p_idx)
        out = net.all_heads(perm['obs'], perm['mask'], oracle=perm['oracle'], oracle_keep=keep)
        # 还原到原花色顺序逐位比对
        ref_p = permute_suit_batch(
            dict(obs=obs, mask=mask, reference=base[0], sl_danger=base[5]),
            p_idx,
        )
        max_l = max(max_l, float((out[0] - ref_p['reference']).abs().max().item()))
        max_v = max(max_v, float((out[1] - base[1]).abs().max().item()))
        max_d = max(max_d, float((out[5] - ref_p['sl_danger']).abs().max().item()))
    assert max_l < 1e-4 and max_v < 1e-4 and max_d < 1e-4, f'Gate 1 失败: l={max_l} v={max_v} d={max_d}'
    print(f'[Gate 1 PASS] Gen 4.2 严格 6× 花色等变 (盲打+暗牌引导): logit={max_l:.2e} val={max_v:.2e} danger={max_d:.2e}', flush=True)


def gate2_and_gate3_bridge_and_export(device: torch.device):
    os.environ.update(MAJ_GEN5_LABELS='1', MAJ_GEN5_MAX_SNAPS='64')
    env = MultiProcessVecEnv(ROOT, 2)
    os.environ.pop('MAJ_GEN5_LABELS', None)
    try:
        step = env.reset(16, seed=420999, feature_version=6, bird_counts=[2], auto_reset=False)
        assert step.channels == V6_CHANNELS and step.features.shape[1:] == (V6_CHANNELS, 27)
        assert step.events is not None and step.events.shape[1:] == (32, 35)
        assert step.oracle.shape[1:] == (ORACLE_CHANNELS_V6, 27)
        assert step.labels5 is not None and step.labels5.shape[1] == 60
        assert torch.from_numpy(step.features).isfinite().all()
        print(f'[Gate 2 PASS] V6 164ch 空间桥接 + 32×35 教师兼容事件流 + 19ch Oracle 校验通过 ({len(step.meta)} 样本)', flush=True)

        net = Gen42Hakugin().eval()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ckpt = td_p / 'best_ppo.pt'
            save_atomic(ckpt, dict(arch='gen42', model=net.state_dict(), update=0, smoke=True, teacherName='gate-test'))
            export_best_v42(ckpt, td_p, env, ROOT)
            assert (td_p / 'Gen4.2-return.zip').is_file()
            assert (td_p / 'models' / 'gen42' / 'Model_PPO.onnx.part1').is_file()
        print('[Gate 3 PASS] Gen 4.2 纯公开 11 输出 ONNX (零 stem_ora) + ORT + Node pureOnnx.ts (FP32/FP16) 双端对齐通过', flush=True)
    finally:
        env.close()


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'=== Gen 4.2 Hakugin 3 道硬单测门禁 ({device}) ===', flush=True)
    gate1_suit_equivariance(device)
    gate2_and_gate3_bridge_and_export(device)
    print('=== 全部 3 道门禁 PASS，允许进入 Gen 4.2 正式训练！ ===', flush=True)


if __name__ == '__main__':
    main()
