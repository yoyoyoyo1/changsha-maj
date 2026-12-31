"""Gen 6 ExIt 四道硬单测门禁（正式训练前 ~20 秒跑完，全 PASS 才放行）：
- Gate 1: Gen6ExIt (含 Attention Pooling + Target-Aware 吃碰头) 与 OracleFutureValueNet 严格 6× 花色置换等变 (<1e-4)；
- Gate 2: exitBridge.ts V7 176ch 对局 + 64 维标签 + CRN 同随机数多分支推演无 NaN & 牌数守恒；
- Gate 3: Gen42OnnxTeacher 加载仓库自带 models/gen42/ FP16 ONNX 三片并实跑校验；
- Gate 4: ExportGen6 FP32/FP16 ONNX 导出 + ORT + Node pureOnnx.ts (Wasm SIMD128) 双端数值对齐。
"""
import os
import sys
import tempfile
from pathlib import Path

_GEN6_DIR = Path(__file__).resolve().parent
if str(_GEN6_DIR) not in sys.path:
    sys.path.insert(0, str(_GEN6_DIR))

import numpy as np
import torch

from env_client import CHANNELS_V7, LABEL6_WIDTH, MultiProcessExitEnv, ORACLE_CHANNELS
from export import export_best_gen6
from gen42_teacher import Gen42OnnxTeacher
from model import Gen6ExIt, OracleFutureValueNet, permute_suit_batch_v7

ROOT = Path(__file__).resolve().parents[2]


@torch.no_grad()
def gate1_suit_equivariance(device: torch.device):
    torch.manual_seed(6001)
    net = Gen6ExIt().to(device).eval()
    ov = OracleFutureValueNet().to(device).eval()

    obs = torch.rand(4, CHANNELS_V7, 27, device=device)
    # 构造合法的 react 路线掩码（每行随机激活 1 张牌以验证 MatMul Target-Aware 头严格等变）
    obs[:, 168:172, :] = 0.0
    obs[:, 6, :] = 0.0
    for b in range(4):
        obs[b, 6, 4 + b] = 1.0
        obs[b, 168, 3 + b] = 0.5
        obs[b, 168, 4 + b] = 0.25
        obs[b, 168, 5 + b] = 0.25
        obs[b, 171, 4 + b] = 1.0
    oracle = torch.rand(4, ORACLE_CHANNELS, 27, device=device)
    mask = torch.ones(4, 171, device=device)
    mask[:, 167] = 0.0

    base = net.all_heads(obs, mask)
    base_ov = ov(obs, oracle)
    max_l = max_v = max_q = max_d = max_ov = 0.0

    for p_idx in range(1, 6):
        perm = permute_suit_batch_v7(dict(obs=obs, mask=mask, oracle=oracle), p_idx)
        out = net.all_heads(perm["obs"], perm["mask"])
        p_ov = ov(perm["obs"], perm["oracle"])

        ref = permute_suit_batch_v7(
            dict(obs=obs, mask=mask, sl_logits=base[0], sl_q=base[4], sl_danger=base[5]),
            p_idx,
        )
        max_l = max(max_l, float((out[0] - ref["sl_logits"]).abs().max().item()))
        max_v = max(max_v, float((out[1] - base[1]).abs().max().item()))
        max_q = max(max_q, float((out[4] - ref["sl_q"]).abs().max().item()))
        max_d = max(max_d, float((out[5] - ref["sl_danger"]).abs().max().item()))
        max_ov = max(max_ov, float((p_ov - base_ov).abs().max().item()))

    assert max(max_l, max_v, max_q, max_d, max_ov) < 1e-4, (
        f"Gate 1 等变失败: l={max_l} v={max_v} q={max_q} d={max_d} ov={max_ov}"
    )
    print(
        f"[Gate 1 PASS] Gen 6 (Target-Aware + AttnPool) & OracleFutureValue 严格 6× 花色等变: "
        f"logit={max_l:.2e} val={max_v:.2e} q={max_q:.2e} danger={max_d:.2e} ov={max_ov:.2e}",
        flush=True,
    )


def gate2_3_4_bridge_teacher_export(device: torch.device):
    os.environ.update(MAJ_GEN6_LABELS="1", EXIT_AUDIT="1")
    env = MultiProcessExitEnv(ROOT, workers=2)
    os.environ.pop("MAJ_GEN6_LABELS", None)
    os.environ.pop("EXIT_AUDIT", None)
    try:
        # Gate 2: V7 对局 + 快照 + CRN 推演
        step = env.reset(12, seed=600999, feature_version=7, bird_counts=[2], auto_reset=False, save_snapshots=True, max_snapshots=64)
        assert step.channels == CHANNELS_V7 and step.features.shape[1:] == (CHANNELS_V7, 27)
        assert step.oracle.shape[1:] == (ORACLE_CHANNELS, 27)
        assert step.labels6 is not None and step.labels6.shape[1] == LABEL6_WIDTH
        assert np.isfinite(step.features).all()

        snaps_by_w: list[list[dict]] = [[] for _ in range(env.workers_count)]
        total_jobs = 0
        while len(step.meta) > 0:
            acts = np.zeros(len(step.meta), dtype=np.int32)
            for i in range(len(step.meta)):
                legal = np.flatnonzero(step.masks[i] > 0.5)
                acts[i] = 167 if 167 in legal else int(legal[0])
                sid = int(round(float(step.labels6[i, 58])))
                if sid >= 0 and total_jobs < 4 and len(legal) >= 2:
                    wi = int(step.worker_ids[i])
                    snaps_by_w[wi].append(
                        dict(snapId=sid, actions=[int(a) for a in legal[:3]], wallShuffles=2, seed=7000 + total_jobs, maxSteps=16, rolloutMode="self")
                    )
                    total_jobs += 1
            step = env.step(acts)

        assert total_jobs >= 2, f"Gate 2 未采集到足够快照: {total_jobs}"
        crn, _ = env.crn_start(snaps_by_w, feature_version=7)
        done_cnt = 0
        while True:
            done_cnt += len(crn.leaf_meta)
            if len(crn.active_meta) == 0:
                break
            c_acts = np.array([int(np.flatnonzero(crn.active_masks[i] > 0.5)[0]) for i in range(len(crn.active_meta))], dtype=np.int32)
            crn = env.crn_step(c_acts)
        exp_branches = sum(len(j["actions"]) * j["wallShuffles"] for wj in snaps_by_w for j in wj)
        assert done_cnt == exp_branches, f"Gate 2 CRN 分支数不匹配: {done_cnt}/{exp_branches}"
        print(f"[Gate 2 PASS] exitBridge V7 176ch + 64 维标签 + CRN 同随机数推演 ({exp_branches} 分支全守恒通过)", flush=True)

        # Gate 3: 加载仓库/训练包自带的老师 ONNX 三片（优先 models/gen41，否则回退 models/gen42）
        t_dir = (ROOT / "models" / "gen41") if (ROOT / "models" / "gen41" / "model.json").is_file() else (ROOT / "models" / "gen42")
        teacher = Gen42OnnxTeacher(t_dir, device)
        t_step = env.reset(4, seed=601001, feature_version=7, bird_counts=[2], auto_reset=False)
        t_out = teacher.predict_distill_targets(t_step.features, t_step.masks)
        assert np.isfinite(t_out["logits"]).all() and np.isfinite(t_out["action_q"]).all()
        print(f"[Gate 3 PASS] 教师 {teacher.tag} ({teacher.channels}ch) ONNX 三片加载与 V7 前缀切片推理通过 (provider={teacher.provider})", flush=True)

        # Gate 4: ExportGen6 FP32/FP16 ONNX + ORT + Node pureOnnx.ts (Wasm SIMD128)
        net = Gen6ExIt().eval()
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ckpt = td_p / "best_gen6.pt"
            torch.save(dict(arch="gen6", model=net.state_dict(), iter=0, qBlendAlpha=0.25, smoke=True), ckpt)
            export_best_gen6(ckpt, td_p, env, ROOT)
            assert (td_p / "Gen6-return.zip").is_file()
            assert (td_p / "models" / "gen6" / "Model_PPO.onnx.part1").is_file()
        print("[Gate 4 PASS] ExportGen6 (176ch, 11输出, qBlend) + ORT + Node pureOnnx.ts FP32/FP16 双端对齐通过", flush=True)
    finally:
        env.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Gen 6 ExIt 四道硬单测门禁 ({device}) ===", flush=True)
    gate1_suit_equivariance(device)
    gate2_3_4_bridge_teacher_export(device)
    print("=== 全部 4 道门禁 PASS，允许进入 Gen 6 零 PPO 正式训练！ ===", flush=True)


if __name__ == "__main__":
    main()
