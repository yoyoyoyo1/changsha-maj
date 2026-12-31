"""Gen 6 ExIt 全闭环零 PPO 训练器（固定 2 鸟 + V7 176ch + CRN 同随机数反事实搜索蒸馏 + 纯监督多代迭代）。

核心流程（全程零 PPO、零 GAE/Clip/KL 抖动，只靠仓库自带 models/gen42/ FP16 ONNX 起步）：
- Stage 0 (~12–18 min): 纯 SL 软蒸馏冷启 Gen6ExIt (V7 Target-Aware) 与 OracleFutureValueNet，
  同步引入纯未来净分 (去除起手胡沉没分) 与零方差精确点炮 Q；
- Stage 1 (Iter 1..N, 每代全自动断点续跑):
  1A) 刷新 OracleFutureValueNet（适配当前最新策略，纯 SL）；
  1B) 多风格对手桌采集关键局面（100% 吃碰杠/海底 + 高杠杆切牌）+ 多源候选提案（神经网 Top-4 ∪ 4 个精确数学候选）
      + CRN 同随机数多牌墙洗牌反事实分支推演（剥离 80~90% 发牌/摸牌方差）；
  1C) 纯监督学习训练（Pairwise ΔQ 差价损失 + 绝对 Q + 立即放铳 Q + Mirror-Descent 策略改进 KL + 全域辅助头 + 6×花色增强 + EMA）；
  1D) 严格 2 鸟配对镜像盲测 vs 冻结 Gen 4.2 ONNX 与上一代，并自动标定最优 logits + α·action_q 融合系数；
  1E) 刷新最佳即热导出即插即用 FP16 三片 Gen6-return.zip。
"""
import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path
from time import monotonic

_GEN6_DIR = Path(__file__).resolve().parent
if str(_GEN6_DIR) not in sys.path:
    sys.path.insert(0, str(_GEN6_DIR))

import numpy as np
import torch
import torch.nn.functional as F

from env_client import CHANNELS_V7, MultiProcessExitEnv, ORACLE_CHANNELS
from export import export_best_gen6
from gen42_teacher import Gen42OnnxTeacher, apply_opponent_style
from model import (
    Gen6ExIt,
    OracleFutureValueNet,
    SCORE_SCALE,
    compute_blind_q_loss,
    compute_policy_consolidation_loss,
    compute_stage0_sl_loss,
    evaluate_val_true_gain,
    masked_log_probs,
    permute_suit_batch_v7,
    two_hot_value_loss,
)

ROOT = Path(__file__).resolve().parents[2]
CF_MAX_K = 8
OPP_STYLES = ("gen42_clone", "aggressive_caller", "dahu_hunter", "tight_defender", "fast_tempo")


def save_atomic(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def state_dict_cpu(net: torch.nn.Module) -> dict:
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def make_adamw(params, lr: float, weight_decay: float, use_cuda: bool):
    kw = dict(lr=lr, weight_decay=weight_decay)
    if use_cuda:
        try:
            return torch.optim.AdamW(params, fused=True, **kw)
        except Exception:
            pass
    return torch.optim.AdamW(params, **kw)


def update_ema(ema_net: torch.nn.Module, src_net: torch.nn.Module, decay: float = 0.992) -> None:
    with torch.no_grad():
        for ep, sp in zip(ema_net.parameters(), src_net.parameters()):
            ep.data.mul_(decay).add_(sp.data, alpha=1.0 - decay)
        for eb, sb in zip(ema_net.buffers(), src_net.buffers()):
            eb.copy_(sb)


@torch.no_grad()
def forward_gen6(
    net: Gen6ExIt,
    obs: torch.Tensor,
    mask: torch.Tensor,
    use_amp: bool,
    amp_dtype,
    q_blend_alpha: float = 0.0,
):
    with torch.autocast(device_type=obs.device.type, dtype=amp_dtype, enabled=use_amp):
        out = net.all_heads(obs, mask)
    logits = out[0].float()
    val = out[1].float()
    action_q = out[4].float()
    danger = torch.sigmoid(out[5].float())
    if q_blend_alpha != 0.0:
        score = (logits + action_q * q_blend_alpha).masked_fill(mask < 0.5, -1e9)
    else:
        score = logits
    return score, logits, val, action_q, danger


def sample_with_temp(logits: torch.Tensor, mask: torch.Tensor, temp: float = 1.0) -> torch.Tensor:
    if temp <= 0.0:
        act = logits.masked_fill(mask < 0.5, -1e9).argmax(dim=1)
    else:
        _, probs = masked_log_probs(logits / max(0.05, temp), mask)
        act = torch.multinomial(probs, 1)[:, 0]
    must_hu = mask[:, 167] > 0.5
    return torch.where(must_hu, torch.full_like(act, 167), act)


@torch.no_grad()
def evaluate_mirror_v7(
    env: MultiProcessExitEnv,
    actor: Gen6ExIt,
    opponent,
    opp_is_onnx: bool,
    device: torch.device,
    deals: int,
    first_seed: int,
    learner_seats_per_table: int = 1,
    q_blend_alpha: float = 0.0,
    opp_q_alpha: float = 0.0,
    batch_envs: int = 256,
    per_deal_out: np.ndarray | None = None,
) -> dict:
    """严格 2 鸟四座轮换配对纯公开盲打镜像评测（支持对阵冻结 Gen 4.2 ONNX 或任意上一代 Gen 6）。"""
    actor.eval()
    if not opp_is_onnx:
        opponent.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    jobs = []
    for d in range(deals):
        seed = first_seed + d
        for seat in range(4):
            if learner_seats_per_table == 1:
                roles = [1, 1, 1, 1]
                roles[seat] = 0
            else:
                roles = [0, 0, 0, 0]
                roles[seat] = 1
            jobs.append((d, seed, d % 4, (d % 8) < 4, seat, roles))

    deal_net = np.zeros(deals, dtype=np.float64)
    total_seat_net = 0.0
    total_learner_seats = 0
    wins = dahu = deal_ins = draws = 0

    for start in range(0, len(jobs), batch_envs):
        chunk = jobs[start:start + batch_envs]
        step = env.reset(
            num_envs=len(chunk),
            seed=first_seed,
            feature_version=7,
            bird_counts=[2],
            auto_reset=False,
            save_snapshots=False,
            modes=[j[5] for j in chunk],
            seeds=[j[1] for j in chunk],
            dealers=[j[2] for j in chunk],
            kamo_modes=[j[3] for j in chunk],
        )

        def record(fin):
            nonlocal total_seat_net, total_learner_seats, wins, dahu, deal_ins, draws
            for row in fin:
                e = int(row[0])
                deal_idx, _, _, _, _, roles = chunk[e]
                l_seats = [s for s in range(4) if roles[s] == 0]
                net_sum = sum(int(row[2 + s]) for s in l_seats)
                total_seat_net += net_sum
                total_learner_seats += len(l_seats)
                deal_net[deal_idx] += (net_sum / len(l_seats)) / 4.0
                for s in l_seats:
                    wins += (int(row[6]) >> s) & 1
                    dahu += (int(row[7]) >> s) & 1
                    deal_ins += int(int(row[8]) == s)
                draws += int(row[9])

        record(step.finished)
        while len(step.meta) > 0:
            roles = step.meta[:, 2]
            actions = np.zeros(len(roles), dtype=np.int32)

            idx0 = np.flatnonzero(roles == 0)
            if len(idx0) > 0:
                x0 = torch.from_numpy(step.features[idx0]).to(device)
                m0 = torch.from_numpy(step.masks[idx0]).to(device)
                sc0, _, _, _, _ = forward_gen6(actor, x0, m0, use_amp, amp_dtype, q_blend_alpha=q_blend_alpha)
                actions[idx0] = sample_with_temp(sc0, m0, temp=0.0).cpu().numpy()

            idx1 = np.flatnonzero(roles == 1)
            if len(idx1) > 0:
                if opp_is_onnx:
                    o_log = opponent.predict_logits(step.features[idx1], step.masks[idx1])
                    o_act = o_log.argmax(axis=1).astype(np.int32)
                    must_hu = step.masks[idx1, 167] > 0.5
                    o_act = np.where(must_hu, 167, o_act)
                    actions[idx1] = o_act
                else:
                    x1 = torch.from_numpy(step.features[idx1]).to(device)
                    m1 = torch.from_numpy(step.masks[idx1]).to(device)
                    sc1, _, _, _, _ = forward_gen6(opponent, x1, m1, use_amp, amp_dtype, q_blend_alpha=opp_q_alpha)
                    actions[idx1] = sample_with_temp(sc1, m1, temp=0.0).cpu().numpy()

            step = env.step(actions)
            record(step.finished)

    total_rounds = deals * 4
    if per_deal_out is not None:
        per_deal_out[:] = deal_net
    mean_net = total_seat_net / max(1, total_learner_seats)
    se = float(np.std(deal_net, ddof=1) / math.sqrt(deals)) if deals > 1 else 0.0
    return dict(
        rounds=total_rounds,
        meanNet=round(mean_net, 4),
        ci95=round(1.96 * se, 4),
        winRate=round(wins / max(1, total_learner_seats), 4),
        dahuRate=round(dahu / max(1, total_learner_seats), 4),
        dealInRate=round(deal_ins / max(1, total_learner_seats), 4),
        drawRate=round(draws / max(1, total_rounds), 4),
    )


def paired_mirror_eval_v7(
    env: MultiProcessExitEnv,
    actor: Gen6ExIt,
    opponent,
    opp_is_onnx: bool,
    device: torch.device,
    deals: int,
    first_seed: int = 640000000,
    q_blend_alpha: float = 0.0,
    opp_q_alpha: float = 0.0,
    batch_envs: int = 256,
) -> dict:
    """1v3 + 3v1 合并同牌墙 2 鸟盲打验收。"""
    paired = np.empty((2, deals), dtype=np.float64)
    b_envs = min(batch_envs, max(8, deals * 4))
    d1 = evaluate_mirror_v7(env, actor, opponent, opp_is_onnx, device, deals, first_seed, 1, q_blend_alpha, opp_q_alpha, b_envs, paired[0])
    d3 = evaluate_mirror_v7(env, actor, opponent, opp_is_onnx, device, deals, first_seed, 3, q_blend_alpha, opp_q_alpha, b_envs, paired[1])
    means = 0.5 * paired[0] + 0.5 * paired[1]
    center = float(means.mean())
    half = 1.96 * float(means.std(ddof=1)) / math.sqrt(deals) if deals > 1 else 0.0
    return dict(
        meanNet=round(center, 4),
        ci95=[round(center - half, 4), round(center + half, 4)],
        d1=d1,
        d3=d3,
    )


def _backfill_aux_fields(games: list[list[tuple[int, int, float, int]]], finished_games: list[tuple[int, np.ndarray]], total_m: int, past_q_np: np.ndarray):
    """倒序回填 opp[3] / opp_post[3] / plan / future_score (= end_denoised - past_qishou)。"""
    opp_np = np.full((total_m, 3), -1, dtype=np.int64)
    opp_post_np = np.zeros((total_m, 3), dtype=np.float32)
    plan_np = np.full(total_m, -1, dtype=np.int64)
    fut_score_np = np.zeros(total_m, dtype=np.float32)

    for eid, end_scores in finished_games:
        future = [-1, -1, -1, -1]
        after = [0.0, 0.0, 0.0, 0.0]
        next_act = [-1, -1, -1, -1]
        next_post = [0.0, 0.0, 0.0, 0.0]
        has_next = [False, False, False, False]
        for seat, act, post, sid in reversed(games[eid]):
            if sid >= 0:
                r1, r2, r3 = (seat + 1) & 3, (seat + 2) & 3, (seat + 3) & 3
                opp_np[sid, 0], opp_np[sid, 1], opp_np[sid, 2] = future[r1], future[r2], future[r3]
                opp_post_np[sid, 0], opp_post_np[sid, 1], opp_post_np[sid, 2] = after[r1], after[r2], after[r3]
                if 162 <= act <= 165 and has_next[seat] and next_post[seat] > 0.0 and next_act[seat] < 54:
                    plan_np[sid] = next_act[seat] % 27
                fut_score_np[sid] = float(end_scores[seat]) - float(past_q_np[sid])
            if act < 54:
                future[seat] = act % 27
                after[seat] = post
            has_next[seat] = True
            next_act[seat] = act
            next_post[seat] = post

    return opp_np, opp_post_np, plan_np, fut_score_np


@torch.no_grad()
def rollout_stage0_v7(
    env: MultiProcessExitEnv,
    student: Gen6ExIt,
    teacher42: Gen42OnnxTeacher,
    device: torch.device,
    n_games: int,
    seed: int,
    update_idx: int,
    use_dagger: bool,
    rollout_temp: float = 1.05,
) -> dict:
    """Stage 0 采标：用仓库自带 Gen 4.2 ONNX 标注 V7 176ch 状态，后期 DAgger 混入学生自博弈与 Gen 0 扩展状态分布。"""
    student.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_games)
    modes = []
    for k in range(n_games):
        r = (k + update_idx) % 8
        if not use_dagger:
            modes.append([0, 0, 0, 0] if r < 7 else [0, 2, 2, 2])
        else:
            if r < 4:
                modes.append([0, 0, 0, 0])
            elif r < 6:
                row = [1, 1, 1, 1]
                row[(k // 8 + update_idx) % 4] = 0
                modes.append(row)
            elif r == 6:
                row = [0, 0, 0, 0]
                row[(k // 8 + update_idx) % 4] = 1
                modes.append(row)
            else:
                row = [2, 2, 2, 2]
                row[(k // 8 + update_idx) % 4] = 0
                modes.append(row)

    step = env.reset(
        n_games,
        seed=seed,
        feature_version=7,
        bird_counts=[2],
        auto_reset=False,
        save_snapshots=False,
        modes=modes,
        seeds=list(range(seed, seed + n_games)),
        dealers=(order % 4).tolist(),
        kamo_modes=(order % 8 < 4).tolist(),
    )

    games: list[list[tuple[int, int, float, int]]] = [[] for _ in range(n_games)]
    finished_games: list[tuple[int, np.ndarray]] = []
    obs_c, mask_c, ora_c = [], [], []
    risk_c, df_c, threat_c, pastq_c, act_c = [], [], [], [], []
    sl_log_c, sl_q_c = [], []
    next_sid = 0
    done_cnt = 0

    while len(step.meta) > 0:
        acts = np.zeros(len(step.meta), dtype=np.int32)
        role0 = np.flatnonzero(step.meta[:, 2] == 0)
        if len(role0) > 0:
            t_out = teacher42.predict_distill_targets(step.features[role0], step.masks[role0])
            if use_dagger:
                x0 = torch.from_numpy(step.features[role0]).to(device)
                m0 = torch.from_numpy(step.masks[role0]).to(device)
                _, s_log, _, _, _ = forward_gen6(student, x0, m0, use_amp, amp_dtype)
                beh_log = s_log
            else:
                beh_log = torch.from_numpy(t_out["logits"]).to(device)
                m0 = torch.from_numpy(step.masks[role0]).to(device)

            picks = sample_with_temp(beh_log, m0, temp=rollout_temp)
            greedy = sample_with_temp(beh_log, m0, temp=0.0)
            use_exp = torch.from_numpy((step.meta[role0, 0] % 2 == 0)).to(device)
            chosen = torch.where(use_exp, picks, greedy).cpu().numpy().astype(np.int32)
            acts[role0] = chosen

            obs_c.append(step.features[role0])
            mask_c.append(step.masks[role0])
            ora_c.append(step.oracle[role0])
            lbl0 = step.labels6[role0]
            risk_c.append(lbl0[:, 1:28])
            df_c.append(lbl0[:, 28:55])
            threat_c.append(lbl0[:, 55:58])
            pastq_c.append(lbl0[:, 59])
            act_c.append(chosen.astype(np.int64))
            sl_log_c.append(t_out["logits"])
            sl_q_c.append(t_out["action_q"])

        role1 = np.flatnonzero(step.meta[:, 2] == 1)
        if len(role1) > 0:
            o_log = teacher42.predict_logits(step.features[role1], step.masks[role1])
            o_act = o_log.argmax(axis=1).astype(np.int32)
            o_act = np.where(step.masks[role1, 167] > 0.5, 167, o_act)
            acts[role1] = o_act

        meta_np = step.meta
        lbl_np = step.labels6
        for j in range(len(meta_np)):
            eid = int(meta_np[j, 0])
            seat = int(meta_np[j, 1])
            role = int(meta_np[j, 2])
            sid = next_sid if role == 0 else -1
            if role == 0:
                next_sid += 1
            games[eid].append((seat, int(acts[j]), float(lbl_np[j, 0]), sid))

        step = env.step(acts)
        for row in step.finished:
            finished_games.append((int(row[0]), row[11:15] / 1000.0))
            done_cnt += 1

    if done_cnt != n_games or next_sid == 0:
        raise RuntimeError(f"Stage 0 采标不完整: done={done_cnt}/{n_games}")

    pastq_np = np.concatenate(pastq_c, axis=0).astype(np.float32, copy=False)
    opp_np, opp_post_np, plan_np, fut_np = _backfill_aux_fields(games, finished_games, next_sid, pastq_np)

    return dict(
        obs=torch.from_numpy(np.concatenate(obs_c, axis=0)).to(device),
        mask=torch.from_numpy(np.concatenate(mask_c, axis=0)).to(device),
        oracle=torch.from_numpy(np.concatenate(ora_c, axis=0)).to(device),
        risk=torch.from_numpy(np.concatenate(risk_c, axis=0).astype(np.float32, copy=False)).to(device),
        dealin_future=torch.from_numpy(np.concatenate(df_c, axis=0).astype(np.float32, copy=False)).to(device),
        opp_threat=torch.from_numpy(np.concatenate(threat_c, axis=0).astype(np.float32, copy=False)).to(device),
        action=torch.from_numpy(np.concatenate(act_c, axis=0)).to(device),
        sl_logits=torch.from_numpy(np.concatenate(sl_log_c, axis=0)).to(device),
        sl_q=torch.from_numpy(np.concatenate(sl_q_c, axis=0)).to(device),
        opp=torch.from_numpy(opp_np).to(device),
        opp_post=torch.from_numpy(opp_post_np).to(device),
        plan=torch.from_numpy(plan_np).to(device),
        future_score=torch.from_numpy(fut_np).to(device),
    )


def refresh_oracle_value_net(
    env: MultiProcessExitEnv,
    cur_actor: Gen6ExIt,
    s0_actor: Gen6ExIt,
    oracle_v: OracleFutureValueNet,
    device: torch.device,
    total_games: int,
    seed: int,
    batch_size: int = 2048,
    epochs: int = 3,
) -> dict:
    """用当前策略 + 异风格对手纯 GPU 快跑对局，纯 SL 刷新 OracleFutureValueNet（供 CRN 叶子截断）。"""
    cur_actor.eval()
    s0_actor.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    obs_list, ora_list, fut_list = [], [], []
    chunk_g = min(512, max(16, total_games))
    n_chunks = max(1, math.ceil(total_games / chunk_g))
    t0 = monotonic()

    with torch.no_grad():
        for ci in range(n_chunks):
            g_cnt = min(chunk_g, total_games - ci * chunk_g)
            if g_cnt <= 0:
                break
            c_seed = seed + ci * 10000
            style = OPP_STYLES[ci % len(OPP_STYLES)]
            rng = np.random.default_rng(c_seed)
            order = rng.permutation(g_cnt)
            modes = []
            for k in range(g_cnt):
                r = (k + ci) % 10
                if r < 5:
                    modes.append([0, 0, 0, 0])
                elif r < 7:
                    row = [1, 1, 1, 1]
                    row[(k + ci) % 4] = 0
                    modes.append(row)
                elif r < 9:
                    row = [0, 0, 0, 0]
                    row[(k + ci) % 4] = 1
                    modes.append(row)
                else:
                    row = [2, 2, 2, 2]
                    row[(k + ci) % 4] = 0
                    modes.append(row)

            step = env.reset(
                g_cnt,
                seed=c_seed,
                feature_version=7,
                bird_counts=[2],
                auto_reset=False,
                save_snapshots=False,
                modes=modes,
                seeds=list(range(c_seed, c_seed + g_cnt)),
                dealers=(order % 4).tolist(),
                kamo_modes=(order % 8 < 4).tolist(),
            )
            g_recs: list[list[tuple[int, int]]] = [[] for _ in range(g_cnt)]
            fin_scores: list[tuple[int, np.ndarray]] = []
            c_obs, c_ora, c_pq = [], [], []
            sid = 0
            while len(step.meta) > 0:
                x = torch.from_numpy(step.features).to(device)
                m = torch.from_numpy(step.masks).to(device)
                acts = torch.empty(len(x), dtype=torch.long, device=device)

                r0 = np.flatnonzero(step.meta[:, 2] == 0)
                if len(r0) > 0:
                    i0 = torch.as_tensor(r0, device=device)
                    _, log0, _, _, _ = forward_gen6(cur_actor, x[i0], m[i0], use_amp, amp_dtype)
                    acts[i0] = sample_with_temp(log0, m[i0], temp=0.85)
                    # 降采样 50% 省显存与内存，足够覆盖全对局分布
                    keep = (np.arange(len(r0)) + sid) % 2 == 0
                    k_rows = r0[keep]
                    if len(k_rows) > 0:
                        c_obs.append(step.features[k_rows].astype(np.float16))
                        c_ora.append(step.oracle[k_rows].astype(np.float16))
                        c_pq.append(step.labels6[k_rows, 59].astype(np.float32))
                        for pos in k_rows:
                            g_recs[int(step.meta[pos, 0])].append((int(step.meta[pos, 1]), sid))
                            sid += 1

                r1 = np.flatnonzero(step.meta[:, 2] == 1)
                if len(r1) > 0:
                    i1 = torch.as_tensor(r1, device=device)
                    if style == "gen42_clone":
                        _, log1, _, _, _ = forward_gen6(s0_actor, x[i1], m[i1], use_amp, amp_dtype)
                    else:
                        _, raw1, _, _, d1 = forward_gen6(cur_actor, x[i1], m[i1], use_amp, amp_dtype)
                        log1 = apply_opponent_style(raw1, x[i1], m[i1], d1, style)
                    acts[i1] = sample_with_temp(log1, m[i1], temp=0.0)

                step = env.step(acts.cpu().numpy().astype(np.int32))
                for row in step.finished:
                    fin_scores.append((int(row[0]), row[11:15] / 1000.0))

            if sid > 0:
                pq_arr = np.concatenate(c_pq, axis=0)
                fut_arr = np.zeros(sid, dtype=np.float32)
                for eid, end_s in fin_scores:
                    for seat, idx in g_recs[eid]:
                        fut_arr[idx] = float(end_s[seat]) - float(pq_arr[idx])
                obs_list.append(torch.from_numpy(np.concatenate(c_obs, axis=0)))
                ora_list.append(torch.from_numpy(np.concatenate(c_ora, axis=0)))
                fut_list.append(torch.from_numpy(fut_arr))

    all_obs = torch.cat(obs_list, dim=0)
    all_ora = torch.cat(ora_list, dim=0)
    all_fut = torch.cat(fut_list, dim=0)
    n_tot = len(all_fut)
    perm = torch.randperm(n_tot)
    val_n = max(1, min(16384, n_tot // 12))
    val_idx, tr_idx = perm[:val_n], perm[val_n:]

    opt = make_adamw(oracle_v.parameters(), lr=2.5e-4, weight_decay=1e-4, use_cuda=(device.type == "cuda"))
    best_mae = float("inf")
    best_sd = state_dict_cpu(oracle_v)

    for ep in range(epochs):
        oracle_v.train()
        order = tr_idx[torch.randperm(len(tr_idx))]
        for s0 in range(0, len(order), batch_size):
            idx = order[s0:s0 + batch_size]
            bx = all_obs[idx].to(device, dtype=torch.float32)
            bo = all_ora[idx].to(device, dtype=torch.float32)
            bf = all_fut[idx].to(device)
            p_idx = int(torch.randint(0, 6, (1,)).item())
            if p_idx != 0:
                sub = permute_suit_batch_v7(dict(obs=bx, oracle=bo), p_idx)
                bx, bo = sub["obs"], sub["oracle"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                val, bins = oracle_v.forward_dist(bx, bo)
            loss = 0.40 * two_hot_value_loss(bins, bf) + 0.50 * (val[:, 0] / SCORE_SCALE - bf / SCORE_SCALE).square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(oracle_v.parameters(), 1.0)
            opt.step()

        oracle_v.eval()
        se_sum = ae_sum = var_sum = 0.0
        v_mean = float(all_fut[val_idx].mean().item())
        with torch.no_grad():
            for s0 in range(0, len(val_idx), batch_size):
                idx = val_idx[s0:s0 + batch_size]
                bx = all_obs[idx].to(device, dtype=torch.float32)
                bo = all_ora[idx].to(device, dtype=torch.float32)
                bf = all_fut[idx].to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    pred = oracle_v(bx, bo)[:, 0].float()
                ae_sum += float((pred - bf).abs().sum().item())
                se_sum += float((pred - bf).square().sum().item())
                var_sum += float((bf - v_mean).square().sum().item())
        mae = ae_sum / max(1, len(val_idx))
        r2 = 1.0 - se_sum / max(1e-6, var_sum)
        if mae < best_mae:
            best_mae = mae
            best_sd = state_dict_cpu(oracle_v)
        print(f"  [OracleV ep {ep+1}/{epochs}] n={n_tot:,} | val_MAE={mae:.3f} | val_R2={r2:.3f}", flush=True)

    oracle_v.load_state_dict(best_sd)
    oracle_v.eval()
    return dict(samples=n_tot, valMae=round(best_mae, 4), sec=round(monotonic() - t0, 1))


@torch.no_grad()
def collect_crn_chunk(
    env: MultiProcessExitEnv,
    cur_actor: Gen6ExIt,
    s0_actor: Gen6ExIt,
    oracle_v: OracleFutureValueNet,
    device: torch.device,
    n_games: int,
    seed: int,
    chunk_idx: int,
    wall_shuffles: int,
    crn_max_steps: int,
    q_blend_alpha: float = 0.0,
    high_leverage: bool = False,
) -> tuple[dict, dict, dict]:
    """采集一个批次的多风格对局，筛出高杠杆关键局面并执行 CRN 同随机数反事实多分支推演。"""
    cur_actor.eval()
    s0_actor.eval()
    oracle_v.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    style = OPP_STYLES[chunk_idx % len(OPP_STYLES)]
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_games)

    # 45% 当前最优自博弈 + 20% vs 异风格/Gen4.2克隆 (1v3) + 20% (3v1) + 15% vs Gen 0
    modes = []
    for k in range(n_games):
        r = (k * 7 + chunk_idx) % 20
        if r < 9:
            modes.append([0, 0, 0, 0])
        elif r < 13:
            row = [1, 1, 1, 1]
            row[(k // 4 + chunk_idx) % 4] = 0
            modes.append(row)
        elif r < 17:
            row = [0, 0, 0, 0]
            row[(k // 4 + chunk_idx) % 4] = 1
            modes.append(row)
        else:
            row = [2, 2, 2, 2]
            row[(k // 4 + chunk_idx) % 4] = 0
            modes.append(row)

    step = env.reset(
        n_games,
        seed=seed,
        feature_version=7,
        bird_counts=[2],
        auto_reset=False,
        save_snapshots=True,
        max_snapshots=n_games * 28,
        modes=modes,
        seeds=list(range(seed, seed + n_games)),
        dealers=(order % 4).tolist(),
        kamo_modes=(order % 8 < 4).tolist(),
    )

    games: list[list[tuple[int, int, float, int]]] = [[] for _ in range(n_games)]
    finished_games: list[tuple[int, np.ndarray]] = []
    aux_obs, aux_mask, aux_ora = [], [], []
    aux_risk, aux_df, aux_threat, aux_pastq, aux_act = [], [], [], [], []
    aux_next_sid = 0

    # 记录被选中的高杠杆快照元数据，待本批对局跑完后一次性并发跑 CRN 分支
    selected_snaps: list[dict] = []
    sel_rng = np.random.default_rng(seed + 99991)

    while len(step.meta) > 0:
        x = torch.from_numpy(step.features).to(device)
        m = torch.from_numpy(step.masks).to(device)
        acts = torch.empty(len(x), dtype=torch.long, device=device)

        r0 = np.flatnonzero(step.meta[:, 2] == 0)
        if len(r0) > 0:
            i0 = torch.as_tensor(r0, device=device)
            sc0, log0, _, _, d0 = forward_gen6(cur_actor, x[i0], m[i0], use_amp, amp_dtype, q_blend_alpha=q_blend_alpha)
            _, probs0 = masked_log_probs(sc0, m[i0])
            # 轻度探索采样扩大局面覆盖，50% 贪心 + 50% 温度 0.90
            picks = sample_with_temp(sc0, m[i0], temp=0.90)
            greedy = sample_with_temp(sc0, m[i0], temp=0.0)
            use_exp = torch.from_numpy((step.meta[r0, 0] % 2 == 0)).to(device)
            chosen0 = torch.where(use_exp, picks, greedy)
            acts[i0] = chosen0

            probs0_np = probs0.cpu().numpy()
            d0_np = d0.cpu().numpy()
            lbl0 = step.labels6[r0]

            # 收集 aux 样本（保留全部 role0，之后降采样至合理规模）
            aux_obs.append(step.features[r0].astype(np.float16))
            aux_mask.append(step.masks[r0].astype(np.float32))
            aux_ora.append(step.oracle[r0].astype(np.float16))
            aux_risk.append(lbl0[:, 1:28].astype(np.float32))
            aux_df.append(lbl0[:, 28:55].astype(np.float32))
            aux_threat.append(lbl0[:, 55:58].astype(np.float32))
            aux_pastq.append(lbl0[:, 59].astype(np.float32))
            aux_act.append(chosen0.cpu().numpy().astype(np.int64))

            # 筛选高杠杆快照进入 CRN 反事实评估
            for k_local, g_pos in enumerate(r0):
                snap_id = int(round(float(lbl0[k_local, 58])))
                if snap_id < 0:
                    continue
                feat_i = step.features[g_pos]
                mask_i = step.masks[g_pos]
                legal_ids = np.flatnonzero(mask_i > 0.5)
                if len(legal_ids) < 2 or mask_i[167] > 0.5:
                    continue

                is_react = bool(feat_i[38, 0] > 0.5)
                is_haidi = bool(feat_i[39, 0] > 0.5)
                probs_i = probs0_np[k_local]
                top1_id = int(probs_i.argmax())
                top1_p = float(probs_i[top1_id])
                disc_m = np.maximum(mask_i[:27], mask_i[27:54]) > 0.5
                max_d = float((d0_np[k_local] * disc_m).max()) if disc_m.any() else 0.0
                cur_sh = int(round(float(feat_i[82, 0]) * 14.0)) - 1
                has_special = bool(mask_i[54:162].sum() > 0.5)

                dahu_fork = False
                if is_react or is_haidi:
                    keep_snap = True
                    max_k = 6 if high_leverage else CF_MAX_K
                    cands = [int(a) for a in legal_ids[:max_k]]
                    math_set = set()
                elif high_leverage:
                    order_nn = legal_ids[np.argsort(-probs_i[legal_ids])]
                    top2_p = float(probs_i[order_nn[1]]) if len(order_nn) >= 2 else 0.0
                    big_mc = int(round(float(lbl0[k_local, 61])))
                    dahu_fork = (
                        0 <= big_mc < 171
                        and mask_i[big_mc] > 0.5
                        and big_mc != top1_id
                        and cur_sh <= 2
                        and top1_p < 0.92
                    )
                    keep_snap = (
                        (top1_p < 0.68)
                        or (top2_p >= 0.18)
                        or dahu_fork
                        or has_special
                        or (max_d >= 0.12 and top1_p < 0.92)
                        or (sel_rng.random() < 0.03)
                    )
                    if not keep_snap:
                        continue
                    # 高杠杆定向提案 (K<=6)：神经网 Top-3 ∪ 优先补入大胡/牌效/安全/杠开骰精确数学候选
                    max_k = 6
                    cands = [int(a) for a in order_nn[:3]]
                    cand_set = set(cands)
                    math_set = set()
                    for mc_raw in (lbl0[k_local, 61], lbl0[k_local, 60], lbl0[k_local, 62], lbl0[k_local, 63]):
                        mc = int(round(float(mc_raw)))
                        if 0 <= mc < 171 and mask_i[mc] > 0.5:
                            if mc not in cand_set and len(cands) < max_k:
                                cands.append(mc)
                                cand_set.add(mc)
                                math_set.add(mc)
                    if len(cands) < 2:
                        continue
                else:
                    keep_snap = (
                        (top1_p < 0.78)
                        or (max_d >= 0.08)
                        or (cur_sh <= 1)
                        or has_special
                        or (sel_rng.random() < 0.08)
                    )
                    if not keep_snap:
                        continue
                    # 多源候选提案：神经网 Top-4 ∪ 精确数学 4 候选（牌效/大胡/安全/杠开骰）
                    order_nn = legal_ids[np.argsort(-probs_i[legal_ids])]
                    cands = [int(a) for a in order_nn[:4]]
                    cand_set = set(cands)
                    math_set = set()
                    for mc_raw in lbl0[k_local, 60:64]:
                        mc = int(round(float(mc_raw)))
                        if 0 <= mc < 171 and mask_i[mc] > 0.5:
                            if mc not in cand_set and len(cands) < CF_MAX_K:
                                cands.append(mc)
                                cand_set.add(mc)
                                math_set.add(mc)
                    if len(cands) < 2:
                        continue

                selected_snaps.append(
                    dict(
                        wid=int(step.worker_ids[g_pos]),
                        snapId=snap_id,
                        actions=cands,
                        mathSet=math_set,
                        prevTop1=top1_id,
                        isCallOrHaidi=(is_react or is_haidi),
                        isDahuFork=dahu_fork,
                        obs=feat_i.astype(np.float16).copy(),
                        mask=mask_i.astype(np.float32).copy(),
                        prevProbs=probs_i.astype(np.float32).copy(),
                        risk=lbl0[k_local, 1:28].astype(np.float32).copy(),
                        dealinFuture=lbl0[k_local, 28:55].astype(np.float32).copy(),
                    )
                )

        r1 = np.flatnonzero(step.meta[:, 2] == 1)
        if len(r1) > 0:
            i1 = torch.as_tensor(r1, device=device)
            if style == "gen42_clone":
                _, log1, _, _, _ = forward_gen6(s0_actor, x[i1], m[i1], use_amp, amp_dtype)
            else:
                _, raw1, _, _, d1 = forward_gen6(cur_actor, x[i1], m[i1], use_amp, amp_dtype)
                log1 = apply_opponent_style(raw1, x[i1], m[i1], d1, style)
            acts[i1] = sample_with_temp(log1, m[i1], temp=0.0)

        acts_np = acts.cpu().numpy().astype(np.int32)
        meta_np = step.meta
        lbl_np = step.labels6
        for j in range(len(meta_np)):
            eid = int(meta_np[j, 0])
            seat = int(meta_np[j, 1])
            role = int(meta_np[j, 2])
            sid = aux_next_sid if role == 0 else -1
            if role == 0:
                aux_next_sid += 1
            games[eid].append((seat, int(acts_np[j]), float(lbl_np[j, 0]), sid))

        step = env.step(acts_np)
        for row in step.finished:
            finished_games.append((int(row[0]), row[11:15] / 1000.0))

    # --- 执行 CRN 同随机数反事实多分支推演（按批切片防止峰值并发过大） ---
    n_sel = len(selected_snaps)
    cf_obs = np.zeros((n_sel, CHANNELS_V7, 27), dtype=np.float16)
    cf_mask = np.zeros((n_sel, 171), dtype=np.float32)
    cf_prev_p = np.zeros((n_sel, 171), dtype=np.float32)
    cf_risk = np.zeros((n_sel, 27), dtype=np.float32)
    cf_df = np.full((n_sel, 27), np.nan, dtype=np.float32)
    cf_actions = np.full((n_sel, CF_MAX_K), -1, dtype=np.int64)
    cf_q = np.zeros((n_sel, CF_MAX_K), dtype=np.float32)
    cf_weight = np.ones(n_sel, dtype=np.float32)

    snaps_per_wave = max(16, min(96, 384 // max(1, wall_shuffles)))
    term_leaves = ora_leaves = 0
    flips = math_wins = 0
    gain_sum = 0.0

    for w0 in range(0, n_sel, snaps_per_wave):
        wave = selected_snaps[w0:w0 + snaps_per_wave]
        jobs_by_w: list[list[dict]] = [[] for _ in range(env.workers_count)]
        wave_map: list[tuple[int, int, int, int]] = []  # (global_snap_idx, worker_id, local_branch_start, k_len)
        w_local_cnt = [0] * env.workers_count

        for local_i, sn in enumerate(wave):
            g_idx = w0 + local_i
            wi = sn["wid"]
            b_start = w_local_cnt[wi]
            k_len = len(sn["actions"])
            jobs_by_w[wi].append(
                dict(
                    snapId=sn["snapId"],
                    actions=sn["actions"],
                    wallShuffles=wall_shuffles,
                    seed=(seed ^ ((g_idx + 1) * 2654435761)) & 0xFFFFFFFF,
                    maxSteps=crn_max_steps,
                    rolloutMode="inherit",
                )
            )
            wave_map.append((g_idx, wi, b_start, k_len))
            w_local_cnt[wi] += k_len * wall_shuffles

        crn, w_offsets = env.crn_start(jobs_by_w, feature_version=7)
        total_b = sum(w_local_cnt)
        branch_vals = np.full(total_b, np.nan, dtype=np.float32)

        def harvest_leaves(cstep):
            nonlocal term_leaves, ora_leaves
            if len(cstep.leaf_meta) == 0:
                return
            ora_ptr = 0
            ora_bidx = []
            ora_deltas = []
            for row in cstep.leaf_meta:
                b_idx, d_type, _, sc_x1000 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
                if d_type == 1:
                    branch_vals[b_idx] = sc_x1000 / 1000.0
                    term_leaves += 1
                else:
                    ora_bidx.append(b_idx)
                    ora_deltas.append(sc_x1000 / 1000.0)
                    ora_ptr += 1
            if ora_ptr > 0:
                lx = torch.from_numpy(cstep.leaf_features).to(device)
                lo = torch.from_numpy(cstep.leaf_oracle).to(device)
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    lv = oracle_v(lx, lo)[:, 0].float().cpu().numpy()
                for k_o, b_idx in enumerate(ora_bidx):
                    branch_vals[b_idx] = ora_deltas[k_o] + float(lv[k_o])
                ora_leaves += ora_ptr

        harvest_leaves(crn)
        while len(crn.active_meta) > 0:
            ax = torch.from_numpy(crn.active_features).to(device)
            am = torch.from_numpy(crn.active_masks).to(device)
            aroles = crn.active_meta[:, 2]
            c_acts = torch.empty(len(ax), dtype=torch.long, device=device)

            ir0 = np.flatnonzero(aroles == 0)
            if len(ir0) > 0:
                t0_i = torch.as_tensor(ir0, device=device)
                sc0, _, _, _, _ = forward_gen6(cur_actor, ax[t0_i], am[t0_i], use_amp, amp_dtype, q_blend_alpha=q_blend_alpha)
                c_acts[t0_i] = sample_with_temp(sc0, am[t0_i], temp=0.0)

            ir1 = np.flatnonzero(aroles == 1)
            if len(ir1) > 0:
                t1_i = torch.as_tensor(ir1, device=device)
                if style == "gen42_clone":
                    _, log1, _, _, _ = forward_gen6(s0_actor, ax[t1_i], am[t1_i], use_amp, amp_dtype)
                else:
                    _, raw1, _, _, d1 = forward_gen6(cur_actor, ax[t1_i], am[t1_i], use_amp, amp_dtype)
                    log1 = apply_opponent_style(raw1, ax[t1_i], am[t1_i], d1, style)
                c_acts[t1_i] = sample_with_temp(log1, am[t1_i], temp=0.0)

            crn = env.crn_step(c_acts.cpu().numpy().astype(np.int32))
            harvest_leaves(crn)

        if not np.isfinite(branch_vals).all():
            raise RuntimeError("CRN 分支估值出现未结算或非有限值")

        for g_idx, wi, b_start, k_len in wave_map:
            sn = selected_snaps[g_idx]
            g_off = w_offsets[wi] + b_start
            q_mat = branch_vals[g_off:g_off + k_len * wall_shuffles].reshape(k_len, wall_shuffles)
            q_means = q_mat.mean(axis=1)

            cf_obs[g_idx] = sn["obs"]
            cf_mask[g_idx] = sn["mask"]
            cf_prev_p[g_idx] = sn["prevProbs"]
            cf_risk[g_idx] = sn["risk"]
            cf_df[g_idx] = sn["dealinFuture"]
            cf_actions[g_idx, :k_len] = sn["actions"]
            cf_q[g_idx, :k_len] = q_means

            if high_leverage:
                # 仅按可观测局面特征加权（完全不依赖推演结果，零选择偏差）
                w_val = 1.8 if sn["isCallOrHaidi"] else (1.35 if sn.get("isDahuFork") else 1.0)
            else:
                spread = float(q_means.max() - q_means.min())
                w_val = 1.6 if sn["isCallOrHaidi"] else (1.3 if spread >= 1.5 else 1.0)
            cf_weight[g_idx] = w_val

            best_k = int(q_means.argmax())
            best_aid = sn["actions"][best_k]
            if best_aid != sn["prevTop1"]:
                flips += 1
                if best_aid in sn["mathSet"]:
                    math_wins += 1
            if sn["prevTop1"] in sn["actions"]:
                p_idx = sn["actions"].index(sn["prevTop1"])
                gain_sum += float(q_means[best_k] - q_means[p_idx])

    # 整理 aux 数据（最多保留 3× 反事实样本数以控制磁盘体积）
    aux_pastq_np = np.concatenate(aux_pastq, axis=0)
    opp_np, opp_post_np, plan_np, fut_np = _backfill_aux_fields(games, finished_games, aux_next_sid, aux_pastq_np)
    keep_aux_n = min(aux_next_sid, max(512, n_sel * 3))
    if keep_aux_n < aux_next_sid:
        a_sel = sel_rng.choice(aux_next_sid, size=keep_aux_n, replace=False)
        a_sel.sort()
    else:
        a_sel = np.arange(aux_next_sid)

    cf_dict = dict(
        obs=torch.from_numpy(cf_obs),
        mask=torch.from_numpy(cf_mask),
        prev_probs=torch.from_numpy(cf_prev_p),
        risk=torch.from_numpy(cf_risk),
        dealin_future=torch.from_numpy(cf_df),
        cf_actions=torch.from_numpy(cf_actions),
        cf_q=torch.from_numpy(cf_q),
        cf_weight=torch.from_numpy(cf_weight),
    )
    aux_dict = dict(
        obs=torch.from_numpy(np.concatenate(aux_obs, axis=0)[a_sel]),
        mask=torch.from_numpy(np.concatenate(aux_mask, axis=0)[a_sel]),
        oracle=torch.from_numpy(np.concatenate(aux_ora, axis=0)[a_sel]),
        risk=torch.from_numpy(np.concatenate(aux_risk, axis=0)[a_sel]),
        dealin_future=torch.from_numpy(np.concatenate(aux_df, axis=0)[a_sel]),
        opp_threat=torch.from_numpy(np.concatenate(aux_threat, axis=0)[a_sel]),
        action=torch.from_numpy(np.concatenate(aux_act, axis=0)[a_sel]),
        opp=torch.from_numpy(opp_np[a_sel]),
        opp_post=torch.from_numpy(opp_post_np[a_sel]),
        plan=torch.from_numpy(plan_np[a_sel]),
        future_score=torch.from_numpy(fut_np[a_sel]),
    )
    stats = dict(
        style=style,
        cfStates=n_sel,
        auxStates=len(a_sel),
        termRatio=round(term_leaves / max(1, term_leaves + ora_leaves), 3),
        flipRate=round(flips / max(1, n_sel), 3),
        mathWinRate=round(math_wins / max(1, n_sel), 3),
        meanGain=round(gain_sum / max(1, n_sel), 4),
    )
    return cf_dict, aux_dict, stats


def concat_tensor_dicts(dicts: list[dict]) -> dict:
    keys = dicts[0].keys()
    return {k: torch.cat([d[k] for d in dicts], dim=0) for k in keys}


def slice_batch_to_device(d: dict, idx: torch.Tensor, device: torch.device) -> dict:
    out = {}
    for k, v in d.items():
        t = v[idx]
        if k in ("obs", "oracle"):
            out[k] = t.to(device, dtype=torch.float32)
        else:
            out[k] = t.to(device)
    return out


def train_exit_sl_iteration(
    actor: Gen6ExIt,
    cf_new: dict,
    aux_new: dict,
    cf_prev: dict | None,
    aux_prev: dict | None,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    reset_q_head: bool = False,
) -> dict:
    """
    Gen 6.2 严格无偏两阶段解耦纯 SL（彻底根除 Ron-Only 条件化 Q 偏置与 Jensen 噪声翻盘）：
    - reset_q_head=True 时清零 4 个 Q 线性输出头（清除旧版 Stage 0 遗留的 Ron-Only 偏置），保留主干与 logits；
    - Phase 1 (无偏盲打 Q 拟合): 仅用严格无偏 CRN Pairwise/Abs Q (beta=4.0) + 全域无偏 MC 回归拟合 action_q，
      Q 头 3× 加速学习率，同时锚定 logits 到上一代干净分布；每轮用留出集零乐观偏差 ValTrueGain(α) 严格挑最佳 EMA 权重！
    - Phase 2 (无噪声 Mirror-Descent 策略固化): 若 ValTrueGain(α*) > 0，用冻结的 Phase 1 盲打 Q 在全域态上
      计算无噪声优势 log π_prev + α*·clip(A_blind, -6, 6)，稳健固化进 logits。
    """
    if reset_q_head:
        for layer in (actor.tile_q_fc2, actor.tile_q_ctx, actor.call_q, actor.spec_q):
            torch.nn.init.zeros_(layer.weight)
            torch.nn.init.zeros_(layer.bias)

    n_new = len(cf_new["obs"])
    perm = torch.randperm(n_new)
    val_n = max(1, min(6144, n_new // 10))
    val_idx, tr_new_idx = perm[:val_n], perm[val_n:]

    cf_val = {k: v[val_idx] for k, v in cf_new.items()}
    cf_tr_parts = [{k: v[tr_new_idx] for k, v in cf_new.items()}]
    if cf_prev is not None and len(cf_prev["obs"]) > 0:
        keep_prev = min(len(cf_prev["obs"]), max(1, len(tr_new_idx) * 3 // 7))
        p_sel = torch.randperm(len(cf_prev["obs"]))[:keep_prev]
        cf_tr_parts.append({k: v[p_sel] for k, v in cf_prev.items()})
    cf_tr = concat_tensor_dicts(cf_tr_parts)

    aux_tr_parts = [aux_new]
    if aux_prev is not None and len(aux_prev["obs"]) > 0:
        keep_a = min(len(aux_prev["obs"]), max(1, len(aux_new["obs"]) * 3 // 7))
        a_sel = torch.randperm(len(aux_prev["obs"]))[:keep_a]
        aux_tr_parts.append({k: v[a_sel] for k, v in aux_prev.items()})
    aux_tr = concat_tensor_dicts(aux_tr_parts)

    ema_actor = copy.deepcopy(actor).to(device).eval()
    q_head_ids = {
        id(p)
        for mod in (actor.tile_q_fc1, actor.tile_q_fc2, actor.tile_q_ctx, actor.call_q, actor.spec_q)
        for p in mod.parameters()
    }
    q_params = [p for p in actor.parameters() if id(p) in q_head_ids]
    trunk_params = [p for p in actor.parameters() if id(p) not in q_head_ids]
    opt = make_adamw(
        [
            {"params": trunk_params, "lr": lr * 0.35, "weight_decay": 2e-4},
            {"params": q_params, "lr": lr * 3.0, "weight_decay": 1e-3},
        ],
        lr=lr,
        weight_decay=2e-4,
        use_cuda=(device.type == "cuda"),
    )
    group_lr_mults = (0.35, 3.0)

    n_cf = len(cf_tr["obs"])
    n_aux = len(aux_tr["obs"])
    steps_per_ep = max(1, math.ceil(n_cf / batch_size))
    total_steps = epochs * steps_per_ep
    g_step = 0

    best_gain = -float("inf")
    best_pair_q = float("inf")
    best_alpha = 0.0
    best_flip = 0.0
    best_sd = state_dict_cpu(actor)
    val_hist = []

    # -------- Phase 1: 严格无偏盲打 Q 拟合（绝不破坏干净 logits！） --------
    for ep in range(epochs):
        t_ep = monotonic()
        actor.train()
        cf_order = torch.randperm(n_cf)
        acc = {k: 0.0 for k in ("pair_q", "abs_q", "q_mc", "anc_kl", "danger")}
        seen = 0

        for s0 in range(0, n_cf, batch_size):
            prog = g_step / max(1, total_steps - 1)
            lr_now = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg, mult in zip(opt.param_groups, group_lr_mults):
                pg["lr"] = lr_now * mult

            c_idx = cf_order[s0:s0 + batch_size]
            bsz = len(c_idx)
            a_idx = torch.randint(0, n_aux, (bsz,))

            b_cf = permute_suit_batch_v7(slice_batch_to_device(cf_tr, c_idx, device), int(torch.randint(0, 6, (1,)).item()))
            b_aux = permute_suit_batch_v7(slice_batch_to_device(aux_tr, a_idx, device), int(torch.randint(0, 6, (1,)).item()))

            opt.zero_grad(set_to_none=True)
            loss, metrics = compute_blind_q_loss(actor, b_cf, b_aux)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            ema_d = min(0.992, (1.0 + g_step) / (10.0 + g_step)) if reset_q_head else 0.992
            update_ema(ema_actor, actor, decay=ema_d)

            g_step += 1
            seen += bsz
            for k in acc:
                acc[k] += float(metrics[k].item()) * bsz

        # 留出集零乐观偏差 ValTrueGain 验收
        a_opt, g_opt, f_opt, v_pq, a_tbl = evaluate_val_true_gain(ema_actor, cf_val, device, batch_size=batch_size)
        d = max(1, seen)
        improved = (g_opt > best_gain + 1e-4) or (abs(g_opt - best_gain) <= 1e-4 and v_pq < best_pair_q)
        if improved:
            best_gain = g_opt
            best_pair_q = v_pq
            best_alpha = a_opt
            best_flip = f_opt
            best_sd = state_dict_cpu(ema_actor)

        curve_str = " ".join(
            f"{a:.2f}:{a_tbl[a]['gain']:+.3f}({100*a_tbl[a]['flip']:.1f}%)"
            for a in (0.20, 0.35, 0.55, 0.80)
            if a in a_tbl
        )
        rec = dict(
            ep=ep + 1,
            trPairQ=round(acc["pair_q"] / d, 4),
            trAncKL=round(acc["anc_kl"] / d, 4),
            valPairQ=round(v_pq, 4),
            valTrueGain=round(g_opt, 4),
            bestAlpha=a_opt,
            flipRate=round(100.0 * f_opt, 1),
            alphaCurve=a_tbl,
            sec=round(monotonic() - t_ep, 1),
        )
        val_hist.append(rec)
        print(
            f"  [Phase1 BlindQ ep {ep+1:02d}/{epochs}] {rec['sec']}s | "
            f"tr(pairQ={rec['trPairQ']:.4f} ancKL={rec['trAncKL']:.4f}) | "
            f"val(pairQ={rec['valPairQ']:.4f} TrueGain={rec['valTrueGain']:+.4f} @α={a_opt:.2f} 改选={rec['flipRate']:.1f}%) | "
            f"曲线[{curve_str}]",
            flush=True,
        )

    actor.load_state_dict(best_sd)
    actor.eval()

    # -------- Phase 2: 用冻结的 Phase 1 盲打 Q 无噪声固化进 logits --------
    consol_alpha = best_alpha if best_gain > 0.002 else 0.0
    if consol_alpha > 0.0:
        frozen_ref = copy.deepcopy(actor).to(device).eval().requires_grad_(False)
        opt2 = make_adamw(actor.parameters(), lr=lr * 0.45, weight_decay=1e-4, use_cuda=(device.type == "cuda"))
        c_epochs = 1 if epochs <= 2 else 2
        for ep2 in range(c_epochs):
            t2 = monotonic()
            actor.train()
            cf_order = torch.randperm(n_cf)
            kl_sum = qk_sum = seen2 = 0.0
            for s0 in range(0, n_cf, batch_size):
                c_idx = cf_order[s0:s0 + batch_size]
                bsz = len(c_idx)
                a_idx = torch.randint(0, n_aux, (bsz,))
                b_cf = permute_suit_batch_v7(slice_batch_to_device(cf_tr, c_idx, device), int(torch.randint(0, 6, (1,)).item()))
                b_aux = permute_suit_batch_v7(slice_batch_to_device(aux_tr, a_idx, device), int(torch.randint(0, 6, (1,)).item()))
                opt2.zero_grad(set_to_none=True)
                loss2, m2 = compute_policy_consolidation_loss(actor, frozen_ref, b_cf, b_aux, alpha_star=consol_alpha)
                loss2.backward()
                torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True)
                opt2.step()
                kl_sum += float(m2["pol_kl"].item()) * bsz
                qk_sum += float(m2["q_keep"].item()) * bsz
                seen2 += bsz
            print(
                f"  [Phase2 固化 ep {ep2+1}/{c_epochs}] {monotonic()-t2:.1f}s | α*={consol_alpha:.2f} | "
                f"polKL={kl_sum/max(1.0,seen2):.4f} qKeep={qk_sum/max(1.0,seen2):.4f}",
                flush=True,
            )
        del frozen_ref
        actor.eval()
    else:
        print(f"  [Phase2] 留出集 ValTrueGain={best_gain:+.4f} 未达阈值，跳过策略固化，保留高准度盲打 Q", flush=True)

    return dict(
        nCfTrain=n_cf,
        nCfVal=val_n,
        bestValPairQ=round(best_pair_q, 4),
        bestValTrueGain=round(best_gain, 4),
        consolAlpha=consol_alpha,
        flipRate=round(best_flip, 4),
        epochs=val_hist,
    )


def main():
    parser = argparse.ArgumentParser(description="Gen 6 ExIt 零 PPO 反事实搜索蒸馏全闭环训练器（固定 2 鸟）")
    parser.add_argument("--gen42-dir", "--teacher-dir", dest="gen42_dir", type=Path, default=ROOT / "models" / "gen42", help="教师与盲测基准 ONNX 目录（支持 Gen 4.1 108ch 或 Gen 4.2 164ch）")
    parser.add_argument("--stage0-from", type=Path, default=None, help="可选：复用已有 Stage 0 底座 stage0_best.pt，零等待直入 Iter 1")
    parser.add_argument("--seed-buffers", type=Path, nargs="*", default=None, help="可选：复用云盘已采干净 CRN 缓存 (iter*_buffer.pt)，Iter 1 零采集秒出结果")
    parser.add_argument("--high-leverage", action="store_true", help="高杠杆定向 CRN 采集（100% 吃碰/海底 + 大胡分岔/犹豫/高危切牌，K<=6，零结果条件加权）")
    parser.add_argument("--out", type=Path, required=True, help="断点与产物输出目录")
    # Stage 0 纯 SL 冷启（零 .pt 依赖，直接由 Gen 4.2 FP16 ONNX 软蒸馏迁入 V7 Target-Aware）
    parser.add_argument("--s0-updates", type=int, default=24)
    parser.add_argument("--s0-games", type=int, default=1024)
    parser.add_argument("--s0-epochs", type=int, default=2)
    parser.add_argument("--s0-lr", type=float, default=4.5e-4)
    parser.add_argument("--s0-eval-deals", type=int, default=256)
    # Stage 1 多代 CRN 反事实专家迭代（零 PPO，解耦盲打 Q 拟合 + ValTrueGain 无偏门控）
    parser.add_argument("--iters", type=int, default=3, help="专家迭代代数（默认 3 代）")
    parser.add_argument("--ov-games", type=int, default=20480, help="每代刷新 OracleFutureValueNet 的对局数")
    parser.add_argument("--cf-states-per-iter", type=int, default=36000, help="每代 CRN 反事实精标关键局面数")
    parser.add_argument("--chunk-games", type=int, default=320, help="每批对局数（按批持久化断点防断连）")
    parser.add_argument("--wall-shuffles", type=int, default=3, help="同随机数 CRN 剩余牌墙重洗次数 M（省算力换 2× 更多独立暗手局面）")
    parser.add_argument("--crn-max-steps", type=int, default=44, help="CRN 分支最大推演步数（~85%+ 走到真实终局减少截断误差）")
    parser.add_argument("--sl-epochs", type=int, default=8, help="每代 Phase 1 纯 SL 训练轮数")
    parser.add_argument("--sl-lr", type=float, default=1.8e-4)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--fast-deals", type=int, default=128)
    parser.add_argument("--eval-deals", type=int, default=384)
    parser.add_argument("--holdout-deals", type=int, default=512)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.s0_updates = 2
        args.s0_games = 16
        args.s0_epochs = 1
        args.s0_eval_deals = 2
        args.iters = 1
        args.ov_games = 16
        args.cf_states_per_iter = 20
        args.chunk_games = 16
        args.wall_shuffles = 2
        args.crn_max_steps = 12
        args.sl_epochs = 2
        args.batch = 32
        args.fast_deals = 2
        args.eval_deals = 2
        args.holdout_deals = 2
        args.workers = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(60001)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stage0_path = out / "stage0_best.pt"
    best_path = out / "best_gen6.pt"
    state_path = out / "train_state.json"

    teacher42 = Gen42OnnxTeacher(args.gen42_dir, device)
    # 若 ORT 自动回退 CPU，适度收缩 Stage 0 单轮局数避免冷启耗时过长
    if (not args.smoke) and ("CPU" in teacher42.provider) and args.s0_games > 512:
        args.s0_games = 512
        print(f"[提示] Gen 4.2 ONNX 运行在 CPU EP，Stage 0 自动调整为 {args.s0_updates}×{args.s0_games} 局提速冷启", flush=True)

    actor = Gen6ExIt().to(device)
    s0_actor = Gen6ExIt().to(device).eval().requires_grad_(False)
    oracle_v = OracleFutureValueNet().to(device)

    n_params = sum(p.numel() for p in actor.parameters())
    print(
        f"=== Gen 6 ExIt 零 PPO 启动 | V7 176ch Target-Aware ({n_params/1e6:.2f}M) | 2 鸟 | "
        f"iters={args.iters} × {args.cf_states_per_iter:,} CRN 关键态 (M={args.wall_shuffles}, H={args.crn_max_steps}) ===",
        flush=True,
    )

    os.environ["MAJ_GEN6_LABELS"] = "1"
    env = MultiProcessExitEnv(ROOT, workers=args.workers)
    os.environ.pop("MAJ_GEN6_LABELS", None)

    t0_all = monotonic()
    iter_reports = []
    best_net_vs42 = -float("inf")
    best_q_alpha = 0.0
    best_iter = 0

    try:
        # =====================================================================
        # STAGE 0: 从仓库自带 Gen 4.2 FP16 ONNX 纯 SL 冷启 V7 Target-Aware 底座
        # =====================================================================
        reuse_s0 = (
            stage0_path
            if (args.resume and stage0_path.is_file())
            else (args.stage0_from if (args.stage0_from and args.stage0_from.is_file()) else None)
        )
        if reuse_s0 is not None:
            s0_ckpt = torch.load(reuse_s0, map_location="cpu", weights_only=True)
            actor.load_state_dict(s0_ckpt["model"])
            s0_actor.load_state_dict(s0_ckpt["model"])
            oracle_v.load_state_dict(s0_ckpt["oracleV"])
            s0_eval = s0_ckpt.get("evalVs42")
            if reuse_s0 != stage0_path:
                save_atomic(stage0_path, s0_ckpt)
            print(f"=== 已复用 Stage 0 V7 底座 ({reuse_s0}) | evalVs42={s0_eval} ===", flush=True)
        else:
            print(f"=== Stage 0: 从 Gen 4.2 ONNX 纯 SL 冷启 Gen 6 ({args.s0_updates} 轮 × {args.s0_games} 局) ===", flush=True)
            s0_params = list(actor.parameters()) + list(oracle_v.parameters())
            s0_opt = make_adamw(s0_params, lr=args.s0_lr, weight_decay=1e-4, use_cuda=(device.type == "cuda"))

            for u in range(args.s0_updates):
                tu = monotonic()
                ratio = u / max(1, args.s0_updates - 1)
                lr_now = args.s0_lr * (0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * ratio)))
                for pg in s0_opt.param_groups:
                    pg["lr"] = lr_now
                use_dagger = u >= max(1, min(4, args.s0_updates // 4))
                data = rollout_stage0_v7(env, actor, teacher42, device, args.s0_games, 601000000 + u * 2048, u, use_dagger)
                size = len(data["obs"])
                actor.train()
                oracle_v.train()
                acc = {k: 0.0 for k in ("kl", "acc", "q", "q_ron", "ov", "danger")}
                seen = 0
                for _ in range(args.s0_epochs):
                    perm_ids = torch.randperm(size, device=device)
                    for s0 in range(0, size, args.batch):
                        idx = perm_ids[s0:s0 + args.batch]
                        sub = {k: v[idx] for k, v in data.items()}
                        p_idx = int(torch.randint(0, 6, (1,)).item())
                        sub = permute_suit_batch_v7(sub, p_idx)
                        s0_opt.zero_grad(set_to_none=True)
                        loss, mv = compute_stage0_sl_loss(actor, oracle_v, sub, temperature=1.05)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(s0_params, 1.0, error_if_nonfinite=True)
                        s0_opt.step()
                        bsz = len(idx)
                        seen += bsz
                        for k in acc:
                            acc[k] += float(mv[k].item()) * bsz
                actor.eval()
                oracle_v.eval()
                del data
                d = max(1, seen)
                print(
                    f"Stage 0 [{u+1:02d}/{args.s0_updates}] | {'DAgger' if use_dagger else 'ONNX42'} | "
                    f"{monotonic()-tu:.1f}s | KL={acc['kl']/d:.4f} top1={100*acc['acc']/d:.2f}% "
                    f"q={acc['q']/d:.3f} qRon={acc['q_ron']/d:.3f} ov={acc['ov']/d:.3f}",
                    flush=True,
                )

            s0_actor.load_state_dict(state_dict_cpu(actor))
            s0_eval = paired_mirror_eval_v7(env, actor, teacher42, True, device, args.s0_eval_deals, 641000000)
            print(f"=== Stage 0 盲打验收 vs {teacher42.tag} ({args.s0_eval_deals} 种子): {s0_eval} ===", flush=True)
            save_atomic(
                stage0_path,
                dict(
                    arch="gen6",
                    teacher=teacher42.tag,
                    model=state_dict_cpu(actor),
                    oracleV=state_dict_cpu(oracle_v),
                    evalVs42=s0_eval,
                    smoke=args.smoke,
                ),
            )

        # 恢复已完成的历史迭代状态
        completed_iters = 0
        if args.resume and best_path.is_file():
            b_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
            actor.load_state_dict(b_ckpt["model"])
            if "oracleV" in b_ckpt:
                oracle_v.load_state_dict(b_ckpt["oracleV"])
            best_iter = int(b_ckpt.get("iter", 0))
            best_q_alpha = float(b_ckpt.get("qBlendAlpha", 0.0))
            ev_prev = b_ckpt.get("evalVs42")
            if isinstance(ev_prev, dict) and "meanNet" in ev_prev:
                best_net_vs42 = float(ev_prev["meanNet"])
        else:
            best_net_vs42 = float(s0_eval["meanNet"]) if isinstance(s0_eval, dict) else -0.5
            save_atomic(
                best_path,
                dict(
                    arch="gen6",
                    teacher=teacher42.tag,
                    model=state_dict_cpu(actor),
                    oracleV=state_dict_cpu(oracle_v),
                    iter=0,
                    qBlendAlpha=0.0,
                    evalVs42=s0_eval,
                    smoke=args.smoke,
                ),
            )

        if args.resume and state_path.is_file():
            st = json.loads(state_path.read_text(encoding="utf8"))
            completed_iters = int(st.get("completedIters", 0))
            iter_reports = list(st.get("iterReports", []))
            print(f"=== 断点恢复: 已完成 {completed_iters}/{args.iters} 代 | 当前最佳 vs Gen 4.2 = {best_net_vs42:+.4f} (iter={best_iter}, alpha={best_q_alpha}) ===", flush=True)

        # 保留上一代反事实缓存用于 70/30 Replay Buffer 混合防遗忘
        prev_cf_buf = None
        prev_aux_buf = None
        if completed_iters > 0:
            prev_merged = out / f"iter{completed_iters}_buffer.pt"
            if prev_merged.is_file():
                pb = torch.load(prev_merged, map_location="cpu", weights_only=True)
                prev_cf_buf, prev_aux_buf = pb["cf"], pb["aux"]
            elif completed_iters == 1 and args.seed_buffers:
                valid_sb = [p for p in args.seed_buffers if p.is_file()]
                if valid_sb:
                    pb = torch.load(valid_sb[-1], map_location="cpu", weights_only=True)
                    prev_cf_buf, prev_aux_buf = pb["cf"], pb["aux"]

        # =====================================================================
        # STAGE 1: 多代零 PPO CRN 反事实搜索蒸馏 (Iter 1 .. N)
        # =====================================================================
        for it in range(completed_iters + 1, args.iters + 1):
            t_it = monotonic()
            print(f"\n================ Gen 6 ExIt 第 {it}/{args.iters} 代 (零 PPO CRN 反事实迭代) ================", flush=True)

            # 锁定本代起点策略作为对照基准
            prev_best_actor = Gen6ExIt().to(device).eval().requires_grad_(False)
            prev_best_actor.load_state_dict(state_dict_cpu(actor))
            prev_alpha = best_q_alpha

            seed_buf_paths = [p for p in (args.seed_buffers or []) if p.is_file()] if (it == 1 and not args.smoke) else []
            if seed_buf_paths:
                ov_stats = dict(reusedSeedBuffers=len(seed_buf_paths))
                chunk_stats = []
                cf_seed_parts, aux_seed_parts = [], []
                for sp in seed_buf_paths:
                    sb = torch.load(sp, map_location="cpu", weights_only=True)
                    cf_seed_parts.append(sb["cf"])
                    aux_seed_parts.append(sb["aux"])
                    print(f"  [1A/1B 零等待复用] 已加载云盘干净 CRN 缓存 {sp.name}: {len(sb['cf']['obs']):,} 反事实态 + {len(sb['aux']['obs']):,} 辅助态", flush=True)
                cf_new = concat_tensor_dicts(cf_seed_parts)
                aux_new = concat_tensor_dicts(aux_seed_parts)
                del cf_seed_parts, aux_seed_parts
            else:
                # 1A) 刷新 OracleFutureValueNet
                ov_cache = out / f"iter{it}_oracle_v.pt"
                if args.resume and ov_cache.is_file():
                    ov_saved = torch.load(ov_cache, map_location="cpu", weights_only=True)
                    oracle_v.load_state_dict(ov_saved["oracleV"])
                    ov_stats = ov_saved.get("stats", {})
                    print(f"  [1A] 已复用本代 OracleFutureValueNet: {ov_stats}", flush=True)
                else:
                    print(f"  [1A] 刷新 OracleFutureValueNet ({args.ov_games:,} 局纯 GPU 采样)...", flush=True)
                    ov_stats = refresh_oracle_value_net(
                        env, actor, s0_actor, oracle_v, device,
                        total_games=args.ov_games,
                        seed=610000000 + it * 1_000_000,
                        batch_size=min(2048, max(64, args.batch * 2)),
                        epochs=1 if args.smoke else 5,
                    )
                    save_atomic(ov_cache, dict(oracleV=state_dict_cpu(oracle_v), stats=ov_stats))

                # 1B) 按批采集 CRN 反事实精标数据（逐 chunk 落盘，断连零浪费！）
                chunk_dir = out / f"iter{it}_chunks"
                chunk_dir.mkdir(parents=True, exist_ok=True)
                cf_parts, aux_parts, chunk_stats = [], [], []
                collected_cf = 0
                c_idx = 0

                while collected_cf < args.cf_states_per_iter:
                    c_path = chunk_dir / f"chunk_{c_idx:03d}.pt"
                    if args.resume and c_path.is_file():
                        ch_obj = torch.load(c_path, map_location="cpu", weights_only=True)
                        cf_d, aux_d, st_c = ch_obj["cf"], ch_obj["aux"], ch_obj["stats"]
                        cf_parts.append(cf_d)
                        aux_parts.append(aux_d)
                        chunk_stats.append(st_c)
                        collected_cf += len(cf_d["obs"])
                        c_idx += 1
                        continue

                    tc = monotonic()
                    cf_d, aux_d, st_c = collect_crn_chunk(
                        env, actor, s0_actor, oracle_v, device,
                        n_games=args.chunk_games,
                        seed=620000000 + it * 10_000_000 + c_idx * 5000,
                        chunk_idx=c_idx,
                        wall_shuffles=args.wall_shuffles,
                        crn_max_steps=args.crn_max_steps,
                        q_blend_alpha=prev_alpha,
                        high_leverage=args.high_leverage,
                    )
                    save_atomic(c_path, dict(cf=cf_d, aux=aux_d, stats=st_c))
                    cf_parts.append(cf_d)
                    aux_parts.append(aux_d)
                    chunk_stats.append(st_c)
                    collected_cf += len(cf_d["obs"])
                    print(
                        f"  [1B] Iter {it} chunk {c_idx+1:02d} ({st_c['style']}) | {monotonic()-tc:.1f}s | "
                        f"累计反事实态={collected_cf:,}/{args.cf_states_per_iter:,} | "
                        f"终局比={st_c['termRatio']:.0%} 改选率={st_c['flipRate']:.1%} "
                        f"数学发现={st_c['mathWinRate']:.1%} 搜索均增={st_c['meanGain']:+.3f}",
                        flush=True,
                    )
                    c_idx += 1

                cf_new = concat_tensor_dicts(cf_parts)
                aux_new = concat_tensor_dicts(aux_parts)
                del cf_parts, aux_parts
                save_atomic(out / f"iter{it}_buffer.pt", dict(cf=cf_new, aux=aux_new))
                # 清理更老的 2 代前缓存防云盘膨胀
                old_buf = out / f"iter{it - 2}_buffer.pt"
                if it > 2 and old_buf.is_file():
                    old_buf.unlink(missing_ok=True)

            # 1C) 严格无偏两阶段解耦纯 SL（Iter 1 清零旧版 Stage 0 Q 输出头消除遗留 Ron 偏置）
            print(f"  [1C] Iter {it} 严格无偏两阶段纯 SL ({len(cf_new['obs']):,} 反事实态 + {len(aux_new['obs']):,} 辅助态)...", flush=True)
            sl_lr_it = args.sl_lr * (0.85 ** (it - 1))
            sl_stats = train_exit_sl_iteration(
                actor, cf_new, aux_new, prev_cf_buf, prev_aux_buf, device,
                epochs=args.sl_epochs,
                batch_size=args.batch,
                lr=sl_lr_it,
                reset_q_head=(it == 1),
            )

            # 1D) 标定微调 Q 融合系数（若 Phase 2 已固化则避免二次叠加偏置）并跑完整 384 种子双基准盲测
            best_alpha_it = 0.0
            best_fast_net = -float("inf")
            if args.smoke:
                alpha_grid = (0.0,)
            elif float(sl_stats.get("consolAlpha", 0.0)) > 0.0:
                alpha_grid = (0.0, 0.08)
            else:
                alpha_grid = (0.0, 0.15, 0.30)
            for alpha_try in alpha_grid:
                fev = paired_mirror_eval_v7(env, actor, teacher42, True, device, args.fast_deals, 646000000, q_blend_alpha=alpha_try)
                print(f"  [1D-α={alpha_try:.2f}] 快速盲测 vs {teacher42.tag} ({args.fast_deals} 种子): meanNet={fev['meanNet']:+.4f} ci95={fev['ci95']}", flush=True)
                if float(fev["meanNet"]) > best_fast_net:
                    best_fast_net = float(fev["meanNet"])
                    best_alpha_it = alpha_try

            ev_vs42 = paired_mirror_eval_v7(env, actor, teacher42, True, device, args.eval_deals, 645000000, q_blend_alpha=best_alpha_it)
            ev_vs_prev = paired_mirror_eval_v7(
                env, actor, prev_best_actor, False, device, args.eval_deals, 648000000,
                q_blend_alpha=best_alpha_it, opp_q_alpha=prev_alpha,
            )
            print(
                f"=== Iter {it} 正式 2 鸟盲测 ({args.eval_deals} 种子 = {args.eval_deals*8:,} 局, α={best_alpha_it:.2f}) ===\n"
                f"    vs {teacher42.tag} ONNX : {ev_vs42}\n"
                f"    vs 上一代 Iter{it-1}: {ev_vs_prev}",
                flush=True,
            )

            it_mean_vs42 = float(ev_vs42["meanNet"])
            avg_wr = 0.5 * (float(ev_vs42["d1"]["winRate"]) + float(ev_vs42["d3"]["winRate"]))
            s0_wr = (
                0.5 * (float(s0_eval["d1"]["winRate"]) + float(s0_eval["d3"]["winRate"]))
                if isinstance(s0_eval, dict) and "d1" in s0_eval
                else 0.24
            )
            wr_ok = args.smoke or (avg_wr >= s0_wr - 0.015)
            promoted = wr_ok and ((it_mean_vs42 > best_net_vs42) or (float(ev_vs_prev["meanNet"]) > 0.05))
            if promoted or args.smoke:
                best_net_vs42 = max(best_net_vs42, it_mean_vs42)
                best_q_alpha = best_alpha_it
                best_iter = it
                save_atomic(
                    best_path,
                    dict(
                        arch="gen6",
                        teacher=teacher42.tag,
                        model=state_dict_cpu(actor),
                        oracleV=state_dict_cpu(oracle_v),
                        iter=it,
                        qBlendAlpha=best_q_alpha,
                        evalVs42=ev_vs42,
                        evalVsPrev=ev_vs_prev,
                        smoke=args.smoke,
                    ),
                )
                ms_dir = out / f"milestone_iter{it}"
                export_best_gen6(best_path, ms_dir, env, ROOT)
                print(f">>> Iter {it} 晋级刷新 Gen 6 最佳模型并热导出 -> {ms_dir / 'Gen6-return.zip'}", flush=True)
            else:
                print(f">>> Iter {it} 未超过当前最佳 ({it_mean_vs42:+.4f} vs {best_net_vs42:+.4f})，下代继续从最佳底座迭代", flush=True)
                actor.load_state_dict(state_dict_cpu(prev_best_actor))

            prev_cf_buf, prev_aux_buf = cf_new, aux_new
            del prev_best_actor

            iter_reports.append(
                dict(
                    iter=it,
                    elapsedSec=round(monotonic() - t_it, 1),
                    oracleV=ov_stats,
                    meanFlipRate=round(float(np.mean([s["flipRate"] for s in chunk_stats])), 3) if chunk_stats else 0.0,
                    meanMathWinRate=round(float(np.mean([s["mathWinRate"] for s in chunk_stats])), 3) if chunk_stats else 0.0,
                    meanSearchGain=round(float(np.mean([s["meanGain"] for s in chunk_stats])), 4) if chunk_stats else 0.0,
                    sl=sl_stats,
                    qBlendAlpha=best_alpha_it,
                    evalVs42=ev_vs42,
                    evalVsPrev=ev_vs_prev,
                    promoted=promoted,
                )
            )
            state_path.write_text(
                json.dumps(dict(completedIters=it, bestIter=best_iter, bestNetVs42=best_net_vs42, iterReports=iter_reports), ensure_ascii=False, indent=2),
                encoding="utf8",
            )

        # =====================================================================
        # FINAL: 512 全新未见种子 (4,096 局) 2 鸟盲打终极复验 + FP16 三片直出
        # =====================================================================
        best_ckpt = torch.load(best_path, map_location="cpu", weights_only=True)
        actor.load_state_dict(best_ckpt["model"])
        actor.eval()
        final_alpha = float(best_ckpt.get("qBlendAlpha", 0.0))
        holdout_ev = paired_mirror_eval_v7(
            env, actor, teacher42, True, device, args.holdout_deals, 936000000, q_blend_alpha=final_alpha,
        )
        print(
            f"\n=== Gen 6 ExIt 终局独立盲测 ({args.holdout_deals} 种子 = {args.holdout_deals*8:,} 局, α={final_alpha:.2f}) "
            f"vs {teacher42.tag} ONNX ===\n    {holdout_ev}",
            flush=True,
        )
        best_ckpt["holdoutVs42"] = holdout_ev
        save_atomic(best_path, best_ckpt)

        report = dict(
            arch="gen6",
            method="zero-ppo-crn-exit",
            params=n_params,
            teacher=teacher42.tag,
            highLeverage=bool(args.high_leverage),
            wallShuffles=args.wall_shuffles,
            birdCount=2,
            bestIter=best_iter,
            qBlendAlpha=final_alpha,
            stage0Eval=s0_eval,
            holdoutVs42=holdout_ev,
            elapsedSec=round(monotonic() - t0_all, 1),
            iterations=iter_reports,
        )
        (out / "gen6_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
        export_best_gen6(best_path, out, env, ROOT)
    finally:
        env.close()


if __name__ == "__main__":
    main()
