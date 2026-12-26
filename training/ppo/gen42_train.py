"""Gen 4.2 Hakugin 全闭环训练器：
Stage 0: 用高熵 Gen 5.1 (u106) 软蒸馏零损耗冷启 164ch 纯空间平面主干；
Stage 1: Suphx 输入层暗牌渐进 Dropout (Oracle Guiding) + 同牌复式 PPO (RLOO+GAE) + 多风格强敌池 + 4,096 局独立盲验 + FP16 三片直出。

关键设计纪律：
1. 全流程 100% 同策略且同牌复式无偏：每副牌 d 的 4 局轮换共享同一 `deal_keep[d] ∈ {0,1}`，
   使同副牌留一法基线 B_loo 与 PPO 重要采样比 π_new/π_old 均严格零偏差；
2. 前 55% 轮次将输入暗牌保留率 `keep_prob` 从 0.75 线性退火至 0.00，后 45% 轮次纯盲打复式 PPO 彻底消除退火落差；
3. 全部镜像评测、晋级复核（384 种子 + 胡牌率硬护栏）与终局 512 种子（4,096 局）独立复验均为 100% 纯公开盲打；
4. 严格复刻 Gen 4.1 黄金稳态（pub_val=0.10、clip=0.15、lr=1.5e-5、固定强锚定 0.035->0.020 不滚锚、零硬弹簧、全程冻结 Actor BN）；
5. 导出 ONNX 前物理剥离 `stem_ora`，同步生成即插即用 FP16 三片 (~13MB) `models/gen42/`。
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path
from time import monotonic

import numpy as np
import torch

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
for _sub in ('colab', 'ppo'):
    _p = str(_TRAIN_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from env_client import MultiProcessVecEnv
from gen42_export import export_best_v42
from gen42_model import (
    Gen42Hakugin,
    OracleCriticV6,
    SCORE_SCALE,
    behavior,
    entropy_groups,
    optimize_dup_ppo_batch_v42,
    optimize_sl_batch_v42,
    permute_suit_batch,
)
from gen51_dup_ppo import build_duplicate_schedule
from gen51_fusion_distill import load_gen5_checkpoint
from gen5_model import Gen5Flagship
from gen5_train import PFSPPool, _make_adamw, load_compat_model
from ppo_train import masked_log_probs, sample_masked, save_atomic

ROOT = Path(__file__).resolve().parents[2]


def _raw_entropy_stats(logits: torch.Tensor, mask: torch.Tensor) -> tuple[float, float, float, float]:
    disc_m, call_m = entropy_groups(mask)
    logp, probs = masked_log_probs(logits.float(), mask)
    ent = -(probs * logp.clamp_min(-30.0) * (mask > 0.5).float()).sum(dim=1)
    return (
        float((ent * disc_m.float()).sum().item()),
        float(disc_m.float().sum().item()),
        float((ent * call_m.float()).sum().item()),
        float(call_m.float().sum().item()),
    )


def _actor_state_cpu(net: Gen42Hakugin) -> dict:
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


@torch.no_grad()
def forward_any_v6(
    net,
    kind: str,
    obs: torch.Tensor,
    events: torch.Tensor | None,
    mask: torch.Tensor,
    use_amp: bool,
    amp_dtype,
    oracle: torch.Tensor | None = None,
    oracle_keep: torch.Tensor | None = None,
):
    """统一接口调用 V6 Gen 4.2 (164ch) / V5 Gen 5.1 (136ch+events) / Gen 4.1 (108ch) / 旧模型。"""
    with torch.autocast(device_type=obs.device.type, dtype=amp_dtype, enabled=use_amp):
        if kind == 'v6':
            out = net.all_heads(obs, mask, oracle=oracle, oracle_keep=oracle_keep)
            return out[0].float(), out[1].float(), out[4].float()
        if kind == 'v5':
            out = net.all_heads(obs[:, :136, :], events, mask)
            return out[0].float(), out[1].float(), out[6].float()
        if kind == 'gen41':
            out = net.all_heads(obs[:, :108, :], mask)
            return out[0].float(), out[1].float(), out[6].float()
        in_ch = int(net.body[0].weight.shape[1])
        logits, val, _ = net(obs[:, :in_ch, :], mask)
        return logits.float(), val.float(), None


@torch.no_grad()
def evaluate_mirror_v6(
    env: MultiProcessVecEnv,
    actor: Gen42Hakugin,
    opponent,
    opp_kind: str,
    device: torch.device,
    deals: int,
    first_seed: int,
    learner_seats_per_table: int = 1,
    bird_counts: list[int] | None = None,
    batch_envs: int = 256,
    per_deal_out: np.ndarray | None = None,
):
    """V6 100% 纯公开盲打四座轮换镜像评测（永远传 oracle=None，真实 2 鸟结算）。"""
    actor.eval()
    opponent.eval()
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    b_list = bird_counts or [2]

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
            feature_version=6,
            bird_counts=b_list,
            auto_reset=False,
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
            for role_id, net, kind in ((0, actor, 'v6'), (1, opponent, opp_kind)):
                idx = np.flatnonzero(roles == role_id)
                if len(idx) == 0:
                    continue
                x = torch.from_numpy(step.features[idx]).to(device)
                ev = torch.from_numpy(step.events[idx]).to(device) if kind == 'v5' else None
                m = torch.from_numpy(step.masks[idx]).to(device)
                logits, _, _ = forward_any_v6(net, kind, x, ev, m, use_amp, amp_dtype)
                act, _ = sample_masked(logits, m, greedy=True)
                must_hu = m[:, 167] > 0.5
                act = torch.where(must_hu, torch.full_like(act, 167), act)
                actions[idx] = act.cpu().numpy()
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


def paired_mirror_eval_v6(env, actor, opponent, opp_kind, device, deals, first_seed=840000000, batch_envs=256):
    """V6 1v3 + 3v1 合并同牌墙纯公开镜像验收。"""
    paired = np.empty((2, deals), dtype=np.float64)
    b_envs = min(batch_envs, max(8, deals * 4))
    d1 = evaluate_mirror_v6(env, actor, opponent, opp_kind, device, deals, first_seed, 1, [2], b_envs, paired[0])
    d3 = evaluate_mirror_v6(env, actor, opponent, opp_kind, device, deals, first_seed, 3, [2], b_envs, paired[1])
    means = 0.5 * paired[0] + 0.5 * paired[1]
    center = float(means.mean())
    half = 1.96 * float(means.std(ddof=1)) / math.sqrt(deals) if deals > 1 else 0.0
    return dict(
        meanNet=round(center, 4),
        ci95=[round(center - half, 4), round(center + half, 4)],
        d1=d1,
        d3=d3,
    )


@torch.no_grad()
def rollout_stage0_v42(
    env: MultiProcessVecEnv,
    student: Gen42Hakugin,
    teacher51: Gen5Flagship,
    opp41,
    opp41_kind: str,
    device: torch.device,
    n_games: int,
    seed: int,
    update_idx: int,
    use_dagger: bool,
    rollout_temp: float = 1.08,
):
    """Stage 0 流式采集：用 Gen 5.1 (u106) 标注全量 164ch 状态，后期 DAgger 混入学生自采 + 对战 Gen 4.1 扩展分布。"""
    student.eval()
    teacher51.eval()
    opp41.eval()
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_games)
    # 前 4 轮纯教师自博弈打底；之后 50% 学生 DAgger 自博弈 + 25% 1v3 vs 4.1 + 25% 3v1 vs 4.1
    modes = []
    for k in range(n_games):
        if not use_dagger:
            modes.append([0, 0, 0, 0])
        else:
            r = (k + update_idx) % 4
            if r < 2:
                modes.append([0, 0, 0, 0])
            elif r == 2:
                row = [1, 1, 1, 1]
                row[(k // 4 + update_idx) % 4] = 0
                modes.append(row)
            else:
                row = [0, 0, 0, 0]
                row[(k // 4 + update_idx) % 4] = 1
                modes.append(row)

    step = env.reset(
        n_games,
        feature_version=6,
        bird_counts=[2],
        auto_reset=False,
        modes=modes,
        seeds=list(range(seed, seed + n_games)),
        dealers=(order % 4).tolist(),
        kamo_modes=(order % 8 < 4).tolist(),
    )

    games: list[list[tuple[int, int, float, int]]] = [[] for _ in range(n_games)]
    finished_games: list[tuple[int, np.ndarray]] = []
    obs_chunks, mask_chunks, oracle_chunks = [], [], []
    risk_chunks, threat_chunks, act_chunks = [], [], []
    sl_log_chunks, sl_q_chunks = [], []
    next_sid = 0
    done_cnt = 0

    while len(step.meta):
        x = torch.from_numpy(step.features).to(device)
        ev = torch.from_numpy(step.events).to(device)
        mask = torch.from_numpy(step.masks).to(device)
        acts = torch.empty(len(x), dtype=torch.long, device=device)

        role0 = np.flatnonzero(step.meta[:, 2] == 0)
        if len(role0) > 0:
            idx0 = torch.as_tensor(role0, device=device)
            t_logits, _, t_q = forward_any_v6(teacher51, 'v5', x[idx0], ev[idx0], mask[idx0], use_amp, amp_dtype)
            if use_dagger:
                s_logits, _, _ = forward_any_v6(student, 'v6', x[idx0], None, mask[idx0], use_amp, amp_dtype)
                beh_logits = s_logits
            else:
                beh_logits = t_logits
            _, probs = behavior(beh_logits, mask[idx0], rollout_temp)
            picks = torch.multinomial(probs, 1)[:, 0]
            greedy = beh_logits.argmax(1)
            use_exp = torch.from_numpy((step.meta[role0, 0] % 2 == 0)).to(device)
            chosen = torch.where(use_exp, picks, greedy)
            must_hu = mask[idx0, 167] > 0.5
            chosen = torch.where(must_hu, torch.full_like(chosen, 167), chosen)
            acts[idx0] = chosen

            obs_chunks.append(step.features[role0])
            mask_chunks.append(step.masks[role0])
            oracle_chunks.append(step.oracle[role0])
            lbl0 = step.labels5[role0]
            risk_chunks.append(lbl0[:, 1:28])
            threat_chunks.append(lbl0[:, 55:58])
            act_chunks.append(chosen.cpu().numpy().astype(np.int64))
            sl_log_chunks.append(t_logits.cpu().numpy())
            sl_q_chunks.append(t_q.cpu().numpy())

        role1 = np.flatnonzero(step.meta[:, 2] == 1)
        if len(role1) > 0:
            idx1 = torch.as_tensor(role1, device=device)
            o_logits, _, _ = forward_any_v6(opp41, opp41_kind, x[idx1], None, mask[idx1], use_amp, amp_dtype)
            acts[idx1] = o_logits.argmax(1)

        actions = acts.cpu().numpy()
        meta_np = step.meta
        lbl_np = step.labels5
        for j in range(len(meta_np)):
            eid = int(meta_np[j, 0])
            seat = int(meta_np[j, 1])
            role = int(meta_np[j, 2])
            sid = next_sid if role == 0 else -1
            if role == 0:
                next_sid += 1
            games[eid].append((seat, int(actions[j]), float(lbl_np[j, 0]), sid))

        step = env.step(actions)
        for row in step.finished:
            finished_games.append((int(row[0]), row[11:15] / 1000.0))
            done_cnt += 1

    if done_cnt != n_games or next_sid == 0:
        raise RuntimeError(f'Stage 0 V6 采标不完整: done={done_cnt}/{n_games}')

    total_m = next_sid
    opp_np = np.full((total_m, 3), -1, dtype=np.int64)
    opp_post_np = np.zeros((total_m, 3), dtype=np.float32)
    plan_np = np.full(total_m, -1, dtype=np.int64)
    score_np = np.zeros(total_m, dtype=np.float32)

    for eid, scores in finished_games:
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
                score_np[sid] = float(scores[seat])
            if act < 54:
                future[seat] = act % 27
                after[seat] = post
            has_next[seat] = True
            next_act[seat] = act
            next_post[seat] = post

    return dict(
        obs=torch.from_numpy(np.concatenate(obs_chunks, axis=0)).to(device),
        mask=torch.from_numpy(np.concatenate(mask_chunks, axis=0)).to(device),
        oracle=torch.from_numpy(np.concatenate(oracle_chunks, axis=0)).to(device),
        risk=torch.from_numpy(np.concatenate(risk_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        opp_threat=torch.from_numpy(np.concatenate(threat_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        action=torch.from_numpy(np.concatenate(act_chunks, axis=0)).to(device),
        sl_logits=torch.from_numpy(np.concatenate(sl_log_chunks, axis=0)).to(device),
        sl_q=torch.from_numpy(np.concatenate(sl_q_chunks, axis=0)).to(device),
        opp=torch.from_numpy(opp_np).to(device),
        opp_post=torch.from_numpy(opp_post_np).to(device),
        plan=torch.from_numpy(plan_np).to(device),
        score=torch.from_numpy(score_np).to(device),
    )


@torch.no_grad()
def rollout_duplicate_guiding_v42(
    env: MultiProcessVecEnv,
    actor: Gen42Hakugin,
    critic: OracleCriticV6,
    opp_net,
    opp_kind: str,
    device: torch.device,
    num_deals: int,
    base_seed: int,
    temperature: float,
    update_idx: int,
    oracle_keep_prob: float,
    dup_weight: float = 0.40,
    infer_batch: int = 4096,
):
    """同牌复式 PPO + Suphx Oracle Guiding 严格无偏采样：
    - 每副牌 d 的 4 座轮换共享同一 deal_keep[d] ∈ {0,1}，确保同副牌留一法基线 B_loo 与 PPO 比率 100% 无偏；
    - 分别汇报盲打复式净分与暗牌引导复式净分，便于精确监控引导收益与退火衔接。
    """
    actor.eval()
    critic.eval()
    opp_net.eval()
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    n_envs = num_deals * 4
    modes, seeds, dealers, kamos, deal_types = build_duplicate_schedule(num_deals, base_seed, update_idx)
    rng = np.random.default_rng(base_seed + 1337)
    if oracle_keep_prob <= 0.0:
        deal_keep = np.zeros(num_deals, dtype=np.float32)
    elif oracle_keep_prob >= 1.0:
        deal_keep = np.ones(num_deals, dtype=np.float32)
    else:
        deal_keep = (rng.random(num_deals) < oracle_keep_prob).astype(np.float32)
    env_keep = np.repeat(deal_keep, 4)  # [n_envs]

    step = env.reset(
        n_envs,
        feature_version=6,
        bird_counts=[2],
        auto_reset=False,
        modes=modes,
        seeds=seeds,
        dealers=dealers,
        kamo_modes=kamos,
    )

    games: list[list[tuple[int, int, float, int]]] = [[] for _ in range(n_envs)]
    deal_scores = np.zeros((num_deals, 4, 4), dtype=np.float32)
    deal_done = np.zeros((num_deals, 4), dtype=bool)
    obs_chunks, mask_chunks, oracle_chunks, keep_chunks = [], [], [], []
    risk_chunks, threat_chunks, logp_chunks, act_chunks = [], [], [], []
    use_guiding_now = oracle_keep_prob > 0.0

    next_sid = 0
    done_cnt = 0
    while len(step.meta):
        x = torch.from_numpy(step.features).to(device)
        mask = torch.from_numpy(step.masks).to(device)
        acts = torch.empty(len(x), dtype=torch.long, device=device)
        logs = torch.zeros(len(x), dtype=torch.float32, device=device)

        role0 = np.flatnonzero(step.meta[:, 2] == 0)
        if len(role0) > 0:
            idx0 = torch.as_tensor(role0, device=device)
            if use_guiding_now:
                o0 = torch.from_numpy(step.oracle[role0]).to(device)
                k0 = torch.from_numpy(env_keep[step.meta[role0, 0]]).to(device)
            else:
                o0 = None
                k0 = None
            logits, _, _ = forward_any_v6(actor, 'v6', x[idx0], None, mask[idx0], use_amp, amp_dtype, o0, k0)
            logp, probs = behavior(logits, mask[idx0], temperature)
            picks = torch.multinomial(probs, 1)[:, 0]
            must_hu = mask[idx0, 167] > 0.5
            picks = torch.where(must_hu, torch.full_like(picks, 167), picks)
            acts[idx0] = picks
            logs[idx0] = logp.gather(1, picks[:, None]).squeeze(1)

        role1 = np.flatnonzero(step.meta[:, 2] == 1)
        if len(role1) > 0:
            idx1 = torch.as_tensor(role1, device=device)
            ev1 = torch.from_numpy(step.events[role1]).to(device) if opp_kind == 'v5' else None
            o_logits, _, _ = forward_any_v6(opp_net, opp_kind, x[idx1], ev1, mask[idx1], use_amp, amp_dtype)
            o_act = o_logits.argmax(1)
            o_act = torch.where(mask[idx1, 167] > 0.5, torch.full_like(o_act, 167), o_act)
            acts[idx1] = o_act

        actions = acts.cpu().numpy()
        log_np = logs.cpu().numpy()
        meta_np = step.meta
        lbl_np = step.labels5

        if len(role0) > 0:
            obs_chunks.append(step.features[role0])
            mask_chunks.append(step.masks[role0])
            oracle_chunks.append(step.oracle[role0])
            keep_chunks.append(env_keep[meta_np[role0, 0]])
            lbl0 = lbl_np[role0]
            risk_chunks.append(lbl0[:, 1:28])
            threat_chunks.append(lbl0[:, 55:58])
            logp_chunks.append(log_np[role0])
            act_chunks.append(actions[role0].astype(np.int64))

        for j in range(len(meta_np)):
            eid = int(meta_np[j, 0])
            seat = int(meta_np[j, 1])
            role = int(meta_np[j, 2])
            sid = next_sid if role == 0 else -1
            if role == 0:
                next_sid += 1
            games[eid].append((seat, int(actions[j]), float(lbl_np[j, 0]), sid))

        step = env.step(actions)
        for row in step.finished:
            eid = int(row[0])
            d, r = divmod(eid, 4)
            deal_scores[d, r] = row[11:15] / 1000.0
            deal_done[d, r] = True
            done_cnt += 1

    if done_cnt != n_envs or next_sid == 0 or not bool(deal_done.all()):
        raise RuntimeError(f'V6 复式采样不完整: done={done_cnt}/{n_envs}, samples={next_sid}')

    total_m = next_sid
    obs_t = torch.from_numpy(np.concatenate(obs_chunks, axis=0)).to(device)
    mask_t = torch.from_numpy(np.concatenate(mask_chunks, axis=0)).to(device)
    oracle_t = torch.from_numpy(np.concatenate(oracle_chunks, axis=0)).to(device)
    keep_t = torch.from_numpy(np.concatenate(keep_chunks, axis=0)).to(device)

    val_parts = []
    for s0 in range(0, total_m, infer_batch):
        sl = slice(s0, min(total_m, s0 + infer_batch))
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            v_chunk = critic(obs_t[sl], oracle_t[sl])[:, 0].float() / SCORE_SCALE
        val_parts.append(v_chunk)
    val_np = torch.cat(val_parts).cpu().numpy()

    opp_np = np.full((total_m, 3), -1, dtype=np.int64)
    opp_post_np = np.zeros((total_m, 3), dtype=np.float32)
    plan_np = np.full(total_m, -1, dtype=np.int64)
    score_np = np.zeros(total_m, dtype=np.float32)
    adv_np = np.zeros(total_m, dtype=np.float32)
    ret_np = np.zeros(total_m, dtype=np.float32)

    blind_nets, guided_nets = [], []
    sum_by_seat = deal_scores.sum(axis=1)
    w_gae = 1.0 - float(dup_weight)
    w_dup = float(dup_weight)

    for d in range(num_deals):
        dtype = deal_types[d]
        if dtype == 0:
            net_d = float(np.mean([deal_scores[d, r, r] for r in range(4)]))
            (guided_nets if deal_keep[d] > 0.5 else blind_nets).append(net_d)
        elif dtype == 1:
            net_d = float(np.mean([deal_scores[d, r, s] for r in range(4) for s in range(4) if s != r]))
            (guided_nets if deal_keep[d] > 0.5 else blind_nets).append(net_d)

        for r in range(4):
            eid = d * 4 + r
            scores = deal_scores[d, r]
            future = [-1, -1, -1, -1]
            after = [0.0, 0.0, 0.0, 0.0]
            next_act = [-1, -1, -1, -1]
            next_post = [0.0, 0.0, 0.0, 0.0]
            has_next = [False, False, False, False]
            next_val = [0.0, 0.0, 0.0, 0.0]
            gae = [0.0, 0.0, 0.0, 0.0]
            steps_left = [0, 0, 0, 0]
            loo_scaled = [
                float(scores[s] - (sum_by_seat[d, s] - scores[s]) / 3.0) / SCORE_SCALE
                for s in range(4)
            ]

            for seat, act, post, sid in reversed(games[eid]):
                if sid >= 0:
                    r1, r2, r3 = (seat + 1) & 3, (seat + 2) & 3, (seat + 3) & 3
                    opp_np[sid, 0], opp_np[sid, 1], opp_np[sid, 2] = future[r1], future[r2], future[r3]
                    opp_post_np[sid, 0], opp_post_np[sid, 1], opp_post_np[sid, 2] = after[r1], after[r2], after[r3]
                    if 162 <= act <= 165 and has_next[seat] and next_post[seat] > 0.0 and next_act[seat] < 54:
                        plan_np[sid] = next_act[seat] % 27
                    sc = float(scores[seat])
                    score_np[sid] = sc
                    v_cur = float(val_np[sid])
                    reward = 0.0 if has_next[seat] else (sc / SCORE_SCALE)
                    delta = reward + 0.995 * next_val[seat] - v_cur
                    g_cur = delta + 0.995 * 0.95 * gae[seat]
                    gae[seat] = g_cur
                    ret_np[sid] = g_cur + v_cur
                    dup_term = (0.995 ** steps_left[seat]) * loo_scaled[seat]
                    adv_np[sid] = w_gae * g_cur + w_dup * dup_term
                    next_val[seat] = v_cur
                    steps_left[seat] += 1
                if act < 54:
                    future[seat] = act % 27
                    after[seat] = post
                has_next[seat] = True
                next_act[seat] = act
                next_post[seat] = post

    batch = dict(
        obs=obs_t,
        mask=mask_t,
        oracle=oracle_t,
        oracle_keep=keep_t,
        risk=torch.from_numpy(np.concatenate(risk_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        opp_threat=torch.from_numpy(np.concatenate(threat_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        logp=torch.from_numpy(np.concatenate(logp_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        action=torch.from_numpy(np.concatenate(act_chunks, axis=0)).to(device),
        opp=torch.from_numpy(opp_np).to(device),
        opp_post=torch.from_numpy(opp_post_np).to(device),
        plan=torch.from_numpy(plan_np).to(device),
        ret=torch.from_numpy(ret_np).to(device),
        adv=torch.from_numpy(adv_np).to(device),
        score=torch.from_numpy(score_np).to(device),
    )
    free = (batch['mask'].sum(1) > 1.5) & (batch['mask'][:, 167] < 0.5)
    std, mean = torch.std_mean(batch['adv'][free], unbiased=False)
    batch['adv'] = ((batch['adv'] - mean) / std.clamp_min(1e-5)).clamp(-5.0, 5.0)
    all_nets = blind_nets + guided_nets
    mean_opp = float(np.mean(all_nets)) if all_nets else 0.0
    blind_opp = float(np.mean(blind_nets)) if blind_nets else float('nan')
    return batch, mean_opp, blind_opp


def build_pfsp_opp_v6(entry: dict, device: torch.device, base_net, teacher51):
    """构建 PFSP 对手实例（支持 v6 Gen 4.2、v5 Gen 5.1/5.0、gen41 混合强敌池）。"""
    kind = entry['kind']
    if entry.get('isBase'):
        return base_net
    if entry.get('isTeacher51'):
        return teacher51
    if kind == 'v6':
        net = Gen42Hakugin().to(device).eval().requires_grad_(False)
        net.load_state_dict(entry['state_cpu'])
        return net
    if kind == 'v5':
        net = Gen5Flagship().to(device).eval().requires_grad_(False)
        net.load_state_dict(entry['state_cpu'])
        return net
    return base_net


def main():
    parser = argparse.ArgumentParser(description='Gen 4.2 Hakugin 全闭环训练器（5.1 软蒸馏 + Suphx Oracle Guiding + 同牌复式 PPO）')
    parser.add_argument('--gen51', type=Path, required=True, help='Gen 5.1 融合版 (u106) 权重 (.pt 或 Gen5.1-return.zip)')
    parser.add_argument('--gen41', type=Path, required=True, help='Gen 4.1 (u574) best_ppo.pt 基线与快攻强敌')
    parser.add_argument('--extra-opps', type=str, default='', help='逗号分隔额外异风格强敌路径（旧 Gen 5.0 铁龟/高熵版等）')
    parser.add_argument('--stage0-from', type=Path, default=None, help='可选：复用已练好的 Stage 0 底座 stage0_best.pt，跳过冷启直入 PPO')
    parser.add_argument('--out', type=Path, required=True, help='输出与断点目录')
    # Stage 0 蒸馏超参（新 7.23M 主干需要 ~36k 局喂透，T=1.00 精准复刻 u106 高熵 0.56/0.39 不虚高）
    parser.add_argument('--sl-updates', type=int, default=36, help='Stage 0 软蒸馏轮数（36×1024局 ≈ 3.7万局，L4 约 22 分钟）')
    parser.add_argument('--sl-games', type=int, default=1024)
    parser.add_argument('--sl-epochs', type=int, default=2)
    parser.add_argument('--sl-lr', type=float, default=4.5e-4)
    parser.add_argument('--sl-temp', type=float, default=1.00)
    parser.add_argument('--sl-eval-deals', type=int, default=256)
    # Stage 1 Suphx Oracle Guiding + 同牌复式 PPO 超参
    parser.add_argument('--updates', type=int, default=600, help='正式复式 PPO 轮数（600×1024=61.4万复式局）')
    parser.add_argument('--critic-warm', type=int, default=2)
    parser.add_argument('--deals-per-update', type=int, default=256, help='256 副牌 × 4 座复式 = 1,024 局/轮')
    parser.add_argument('--dup-weight', type=float, default=0.40)
    parser.add_argument('--oracle-keep-start', type=float, default=0.75, help='Suphx Oracle Guiding 初始暗牌保留率')
    parser.add_argument('--oracle-anneal-frac', type=float, default=0.55, help='前 55% 轮次线性退火至 0，后 45% 纯盲打收口')
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch', type=int, default=2048)
    parser.add_argument('--effective-batch', type=int, default=4096)
    parser.add_argument('--infer-batch', type=int, default=4096)
    parser.add_argument('--actor-lr', type=float, default=2.8e-5, help='退火迁移期保证主干可塑性 (2.8e-5 -> 后半段自然落回 ~1.0e-5 稳态)')
    parser.add_argument('--ora-lr-mult', type=float, default=2.5, help='零初始化 stem_ora 引导期唤醒倍率（避免跑太快甩开主干）')
    parser.add_argument('--critic-lr', type=float, default=8.0e-5)
    parser.add_argument('--anchor-kl-max', type=float, default=0.032)
    parser.add_argument('--anchor-kl-min', type=float, default=0.018)
    parser.add_argument('--ent-coef-max', type=float, default=0.005)
    parser.add_argument('--ent-coef-min', type=float, default=0.0025)
    parser.add_argument('--logit-pen-coef', type=float, default=6.0e-4)
    parser.add_argument('--max-step-kl', type=float, default=0.012)
    parser.add_argument('--base-opp-floor', type=float, default=0.35)
    parser.add_argument('--eval-every', type=int, default=25)
    parser.add_argument('--fast-deals', type=int, default=128)
    parser.add_argument('--promote-deals', type=int, default=384)
    parser.add_argument('--holdout-deals', type=int, default=512)
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    if args.smoke:
        args.sl_updates = 2
        args.sl_games = 16
        args.sl_epochs = 1
        args.sl_eval_deals = 2
        args.updates = 3
        args.critic_warm = 1
        args.deals_per_update = 4
        args.epochs = 1
        args.batch = 64
        args.effective_batch = 128
        args.infer_batch = 128
        args.eval_every = 3
        args.fast_deals = 2
        args.promote_deals = 2
        args.holdout_deals = 2
        args.workers = 2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(42001)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    base_net, base_state, base_kind = load_compat_model(args.gen41, device)
    base_tag = f"{base_state.get('arch', 'gen41')}-u{int(base_state.get('update', 0))}"

    saved51 = load_gen5_checkpoint(args.gen51)
    t51_arch = str(saved51.get('arch', 'gen51'))
    if t51_arch not in ('gen5', 'gen51'):
        raise ValueError(f'需要 Gen 5.1/5.0 老师权重，实际收到 arch={t51_arch}')
    t51_update = int(saved51.get('update', 0))
    t51_tag = f'{t51_arch}-u{t51_update}'
    teacher51 = Gen5Flagship().to(device).eval().requires_grad_(False)
    t51_trunk = {k: v for k, v in saved51['model'].items() if not k.startswith('search_meta.')}
    teacher51.load_state_dict(t51_trunk)
    del saved51

    actor = Gen42Hakugin().to(device)
    anchor = Gen42Hakugin().to(device).eval().requires_grad_(False)
    critic = OracleCriticV6().to(device)

    n_params = sum(p.numel() for p in actor.parameters())
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stage0_path = out / 'stage0_best.pt'
    last_path = out / 'last_ppo.pt'
    best_path = out / 'best_ppo.pt'

    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    games_per_u = args.deals_per_update * 4

    print(
        f"=== Gen 4.2 Hakugin (164ch, 12×ResSE + 4×Attn, {n_params/1e6:.2f}M) 启动 | "
        f"蒸馏老师={t51_tag} | 基线={base_tag} | Suphx Oracle Guiding ({args.oracle_keep_start:.2f}->0 @ {args.oracle_anneal_frac:.0%}) + "
        f"同牌复式 PPO ({args.updates}×{games_per_u}局) ===",
        flush=True,
    )

    os.environ.update(MAJ_GEN5_LABELS='1', MAJ_GEN5_MAX_SNAPS='128')
    env = MultiProcessVecEnv(ROOT, args.workers)
    os.environ.pop('MAJ_GEN5_LABELS', None)

    t0_all = monotonic()
    try:
        # =====================================================================
        # STAGE 0: Gen 5.1 (u106) 高熵软蒸馏冷启 Gen 4.2 (纯盲打，stem_ora=0)
        # =====================================================================
        reuse_s0 = args.stage0_from if (args.stage0_from and args.stage0_from.is_file()) else (stage0_path if (args.resume and stage0_path.is_file()) else None)
        sl_eval = None
        if reuse_s0 is not None:
            s0_ckpt = torch.load(reuse_s0, map_location='cpu', weights_only=True)
            actor.load_state_dict(s0_ckpt['model'])
            critic.load_state_dict(s0_ckpt['critic'])
            sl_eval = s0_ckpt.get('slEval')
            print(f"=== 已复用 Stage 0 蒸馏底座 ({reuse_s0}) | slEval={sl_eval} ===", flush=True)
        else:
            print(f"=== Stage 0: 从 {t51_tag} 软蒸馏冷启 Gen 4.2 ({args.sl_updates} 轮 × {args.sl_games} 局, T={args.sl_temp}) ===", flush=True)
            actor.stem_ora.weight.requires_grad_(False)
            sl_params = [p for p in actor.parameters() if p.requires_grad] + list(critic.parameters())
            sl_opt = _make_adamw(sl_params, lr=args.sl_lr, weight_decay=1e-4, use_cuda=(device.type == 'cuda'))

            for u in range(args.sl_updates):
                t_u = monotonic()
                ratio = u / max(1, args.sl_updates - 1)
                lr_now = args.sl_lr * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * ratio)))
                for pg in sl_opt.param_groups:
                    pg['lr'] = lr_now

                use_dagger = (u >= max(1, min(4, args.sl_updates // 3)))
                data = rollout_stage0_v42(
                    env, actor, teacher51, base_net, base_kind, device,
                    args.sl_games, 421000000 + u * args.sl_games, u, use_dagger=use_dagger,
                )
                size = len(data['obs'])
                actor.train()
                critic.train()
                acc = {k: 0.0 for k in ('kl', 'acc', 'q', 'vf', 'pub_val', 'danger')}
                disc_h_s = disc_n = call_h_s = call_n = 0.0
                seen = 0
                for ep in range(args.sl_epochs):
                    perm_ids = torch.randperm(size, device=device)
                    for s0 in range(0, size, args.batch):
                        idx = perm_ids[s0:s0 + args.batch]
                        sub = {k: v[idx] for k, v in data.items()}
                        p_idx = int(torch.randint(0, 6, (1,)).item())
                        sub = permute_suit_batch(sub, p_idx)
                        sl_opt.zero_grad(set_to_none=True)
                        loss, m_vals, s_log = optimize_sl_batch_v42(actor, critic, sub, temperature=args.sl_temp)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(sl_params, 1.0, error_if_nonfinite=True)
                        sl_opt.step()
                        bsz = len(idx)
                        seen += bsz
                        for k in acc:
                            acc[k] += float(m_vals[k].item()) * bsz
                        dh, dn, ch, cn = _raw_entropy_stats(s_log, sub['mask'])
                        disc_h_s += dh
                        disc_n += dn
                        call_h_s += ch
                        call_n += cn
                actor.eval()
                critic.eval()
                del data
                d = max(1, seen)
                print(
                    f"Stage 0 [{u+1:02d}/{args.sl_updates}] | {'DAgger' if use_dagger else 'Teacher'} | {monotonic()-t_u:.1f}s | "
                    f"lr={lr_now:.2e} | KL={acc['kl']/d:.4f} top1={100*acc['acc']/d:.2f}% q={acc['q']/d:.3f} vf={acc['vf']/d:.3f} | "
                    f"熵(出/吃)={disc_h_s/max(1.0,disc_n):.3f}/{call_h_s/max(1.0,call_n):.3f}",
                    flush=True,
                )

            actor.stem_ora.weight.requires_grad_(True)
            sl_eval = paired_mirror_eval_v6(env, actor, base_net, base_kind, device, args.sl_eval_deals, 841000000)
            print(f"=== Stage 0 验收 vs {base_tag} ({args.sl_eval_deals} 种子): {sl_eval} ===", flush=True)
            save_atomic(
                stage0_path,
                dict(
                    arch='gen42',
                    model=_actor_state_cpu(actor),
                    critic={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                    teacherName=t51_tag,
                    slEval=sl_eval,
                    smoke=args.smoke,
                ),
            )

        # 永久锁定 Stage 0 高熵底座为固定锚点（永不滚偏！）
        anchor.load_state_dict(_actor_state_cpu(actor))

        # =====================================================================
        # STAGE 1: Suphx Oracle Guiding + 同牌复式 PPO + 多风格强敌池
        # =====================================================================
        ora_params = [actor.stem_ora.weight]
        ora_ids = {id(p) for p in ora_params}
        main_params = [p for p in actor.parameters() if id(p) not in ora_ids]
        for p in actor.parameters():
            p.requires_grad_(True)

        optim = _make_adamw(
            [
                dict(params=main_params, lr=args.actor_lr, weight_decay=1e-4),
                dict(params=ora_params, lr=args.actor_lr * args.ora_lr_mult, weight_decay=1e-4),
                dict(params=list(critic.parameters()), lr=args.critic_lr, weight_decay=1e-4),
            ],
            lr=args.actor_lr,
            weight_decay=1e-4,
            use_cuda=(device.type == 'cuda'),
        )

        # 多风格强敌池：Gen 4.1 (极速快攻) + Gen 5.1 u106 (高熵融合) + Gen 4.2 Stage 0 + 额外异风格老 Gen 5
        pfsp = PFSPPool(max_size=14)
        pfsp.add(base_tag, base_kind, base_state['model'])
        pfsp.entries[-1]['isBase'] = True
        pfsp.add(f'teacher-{t51_tag}', 'v5', t51_trunk)
        pfsp.entries[-1]['isTeacher51'] = True
        pfsp.add('gen42-stage0', 'v6', _actor_state_cpu(actor))
        del base_state

        extra_loaded = []
        for raw_p in [s.strip() for s in args.extra_opps.split(',') if s.strip()]:
            ep = Path(raw_p)
            if not ep.is_file():
                continue
            try:
                st = load_gen5_checkpoint(ep) if ep.suffix.lower() == '.zip' else torch.load(ep, map_location='cpu', weights_only=True)
                arch = str(st.get('arch', ''))
                upd = int(st.get('update', 0))
                if arch in ('gen5', 'gen51'):
                    sd = {k: v for k, v in st['model'].items() if not k.startswith('search_meta.')}
                    tag = f'style-{ep.parent.name[:14]}-u{upd}'
                    pfsp.add(tag, 'v5', sd)
                    extra_loaded.append(tag)
            except Exception as exc:
                print(f'[提示] 跳过异风格对手 {ep}: {exc}', flush=True)

        start_u = 0
        record = -float('inf')
        init_win_rate = 0.0
        history = []

        if args.resume and last_path.is_file():
            ckpt = torch.load(last_path, map_location='cpu', weights_only=False)
            actor.load_state_dict(ckpt['model'])
            critic.load_state_dict(ckpt['critic'])
            anchor.load_state_dict(ckpt['anchor'])
            optim.load_state_dict(ckpt['optim'])
            start_u = int(ckpt.get('nextStep', 0))
            record = float(ckpt.get('record', -float('inf')))
            init_win_rate = float(ckpt.get('initWinRate', 0.0))
            history = list(ckpt.get('history', []))
            if ckpt.get('pfspPool'):
                pfsp.entries = ckpt['pfspPool']
            print(
                f"=== 已从断点恢复 Gen 4.2 复式 PPO: step={start_u}/{args.critic_warm + args.updates} | "
                f"当前最佳={record:+.4f} (胡率底线={max(0.0, init_win_rate - 0.012):.3f}) ===",
                flush=True,
            )

        total_steps = args.critic_warm + args.updates
        if start_u == 0 and not best_path.is_file():
            init_ev = paired_mirror_eval_v6(env, actor, base_net, base_kind, device, args.promote_deals, 845000000)
            record = float(init_ev['meanNet'])
            init_win_rate = 0.5 * (float(init_ev['d1']['winRate']) + float(init_ev['d3']['winRate']))
            print(
                f"=== Stage 1 起点纯盲打基线 vs {base_tag} ({args.promote_deals} 种子, 均胡率 {init_win_rate:.4f}): {init_ev} ===",
                flush=True,
            )
            save_atomic(
                best_path,
                dict(
                    arch='gen42',
                    model=_actor_state_cpu(actor),
                    critic={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                    update=0,
                    teacherName=t51_tag,
                    smoke=args.smoke,
                    evalVs41=init_ev,
                ),
            )

        all_actor_params = main_params + ora_params
        for i in range(start_u, total_steps):
            tick = monotonic()
            warm = i < args.critic_warm
            ppo_idx = max(0, i - args.critic_warm)
            torch.manual_seed(42700 + i)

            ratio = ppo_idx / max(1, args.updates - 1)
            decay = 0.5 * (1.0 + math.cos(math.pi * ratio))
            actor_ramp = 0.0 if warm else min(1.0, 0.35 + 0.65 * (ppo_idx / 5.0))
            decay_mul = 0.25 + 0.75 * decay

            # Suphx 暗牌渐进 Dropout 退火表：前 anneal_frac (55%) 线性降到 0，后 45% 纯盲打收口
            if warm or args.oracle_anneal_frac <= 0.0:
                keep_prob = 0.0
            else:
                keep_prob = max(0.0, args.oracle_keep_start * (1.0 - ratio / args.oracle_anneal_frac))
            use_guiding = keep_prob > 0.0

            temp = 1.00 + 0.06 * decay
            anchor_kl_coef = args.anchor_kl_min + (args.anchor_kl_max - args.anchor_kl_min) * decay
            ent_coef = args.ent_coef_min + (args.ent_coef_max - args.ent_coef_min) * decay

            optim.param_groups[0]['lr'] = (args.actor_lr * actor_ramp) * decay_mul
            optim.param_groups[1]['lr'] = (args.actor_lr * args.ora_lr_mult * actor_ramp * decay_mul) if use_guiding else 0.0
            optim.param_groups[2]['lr'] = args.critic_lr * decay_mul

            opp_entry = pfsp.sample(np.random.default_rng(42800 + i), base_floor=args.base_opp_floor)
            opp_net = build_pfsp_opp_v6(opp_entry, device, base_net, teacher51)

            t_roll = monotonic()
            data, opp_net_score, blind_opp_score = rollout_duplicate_guiding_v42(
                env, actor, critic, opp_net, opp_entry['kind'],
                device, args.deals_per_update, 560000000 + i * args.deals_per_update,
                temp, i, oracle_keep_prob=keep_prob, dup_weight=args.dup_weight, infer_batch=args.infer_batch,
            )
            roll_sec = monotonic() - t_roll
            if opp_net is not base_net and opp_net is not teacher51:
                del opp_net
            pfsp.update_result(opp_entry['name'], blind_opp_score if math.isfinite(blind_opp_score) else opp_net_score)

            size = len(data['obs'])
            if not warm:
                anchor.eval()
                ref_l = []
                with torch.no_grad():
                    for s0 in range(0, size, args.infer_batch):
                        sl = slice(s0, min(size, s0 + args.infer_batch))
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            rl, _, _ = anchor(data['obs'][sl], data['mask'][sl], oracle=None, oracle_keep=None)
                        ref_l.append(rl.float())
                data['reference'] = torch.cat(ref_l, dim=0)

            t_ppo = monotonic()
            if not warm:
                actor.train()
                # PPO 微步严格冻结 Actor BatchNorm1d，彻底避免分布抖动与假 KL
                for _m in actor.modules():
                    if isinstance(_m, torch.nn.BatchNorm1d):
                        _m.eval()
            else:
                actor.eval()
            critic.train()

            acc = {k: 0.0 for k in ('policy', 'kl', 'step_kl', 'clip', 'vf', 'pub_val', 'danger', 'ent')}
            disc_h_s = disc_n = call_h_s = call_n = 0.0
            steps_done, seen, stopped = 0, 0, False
            batches = math.ceil(size / args.effective_batch)

            for _ in range(1 if warm else args.epochs):
                for ids in torch.tensor_split(torch.randperm(size, device=device), batches):
                    optim.zero_grad(set_to_none=True)
                    step_kl_sum = 0.0
                    part_acc = {k: 0.0 for k in acc}
                    for part in torch.tensor_split(ids, math.ceil(len(ids) / args.batch)):
                        sub = {k: v[part] for k, v in data.items() if torch.is_tensor(v) and len(v) == size}
                        loss, m_vals, s_log = optimize_dup_ppo_batch_v42(
                            actor, critic, sub, temp, anchor_kl_coef, ent_coef,
                            args.logit_pen_coef, use_guiding, warm,
                        )
                        (loss * (len(part) / len(ids))).backward()
                        for k in acc:
                            part_acc[k] += float(m_vals[k].item()) * len(part)
                        step_kl_sum += float(m_vals['step_kl'].item()) * len(part)
                        if s_log is not None:
                            dh, dn, ch, cn = _raw_entropy_stats(s_log, sub['mask'])
                            disc_h_s += dh
                            disc_n += dn
                            call_h_s += ch
                            call_n += cn

                    for k in acc:
                        acc[k] += part_acc[k]
                    seen += len(ids)
                    if (not warm) and steps_done > 0 and (step_kl_sum / len(ids)) > args.max_step_kl:
                        optim.zero_grad(set_to_none=True)
                        stopped = True
                        break
                    if not warm:
                        torch.nn.utils.clip_grad_norm_(all_actor_params, 1.0, error_if_nonfinite=True)
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
                    optim.step()
                    steps_done += 1
                if stopped:
                    break

            actor.eval()
            critic.eval()
            ppo_sec = monotonic() - t_ppo

            denom = max(1, seen)
            ora_norm = float(actor.stem_ora.weight.detach().norm().item())
            rec = dict(
                step=i + 1,
                warm=warm,
                ppoGames=0 if warm else (ppo_idx + 1) * games_per_u,
                opp=opp_entry['name'],
                oracleKeep=round(keep_prob, 3),
                oraNorm=round(ora_norm, 3),
                dupOppNet=round(opp_net_score, 3),
                blindOppNet=round(blind_opp_score, 3) if math.isfinite(blind_opp_score) else None,
                policy=round(acc['policy'] / denom, 5),
                vf=round(acc['vf'] / denom, 5),
                pubVal=round(acc['pub_val'] / denom, 5),
                danger=round(acc['danger'] / denom, 5),
                ancKL=round(acc['kl'] / denom, 5),
                stepKL=round(acc['step_kl'] / denom, 5),
                clip=round(acc['clip'] / denom, 4),
                discH=round(disc_h_s / max(1.0, disc_n), 3),
                callH=round(call_h_s / max(1.0, call_n), 3),
                optSteps=steps_done,
                klStop=stopped,
                rollSec=round(roll_sec, 1),
                ppoSec=round(ppo_sec, 1),
                sec=round(monotonic() - tick, 1),
            )
            tag_str = f"Critic预热 {i+1}/{args.critic_warm}" if warm else f"G4.2复式PPO {(ppo_idx+1)*games_per_u:,}/{args.updates*games_per_u:,}局"
            b_str = f"盲={blind_opp_score:+.2f}" if math.isfinite(blind_opp_score) else "盲=--"
            print(
                f"{tag_str} | 对手 {opp_entry['name']} (总={opp_net_score:+.2f} {b_str}) | 暗牌={keep_prob:.0%}(‖ora‖={ora_norm:.2f}) | "
                f"{rec['sec']}s(r={rec['rollSec']} p={rec['ppoSec']}) | pol={rec['policy']:+.4f} vf={rec['vf']:.3f} pubV={rec['pubVal']:.3f} | "
                f"ancKL={rec['ancKL']:.4f} sKL={rec['stepKL']:.4f} | 熵={rec['discH']:.3f}/{rec['callH']:.3f} st={steps_done}",
                flush=True,
            )

            need_eval = (not warm) and (((ppo_idx + 1) % args.eval_every == 0) or (i + 1 == total_steps))
            if need_eval:
                fast_ev = paired_mirror_eval_v6(env, actor, base_net, base_kind, device, args.fast_deals, 846000000)
                rec['fastEval'] = fast_ev
                print(f"快速纯盲打验收 ({args.fast_deals} 种子) vs {base_tag}: {fast_ev}", flush=True)
                if fast_ev['meanNet'] >= record - 0.06 or (i + 1 == total_steps):
                    prom_ev = paired_mirror_eval_v6(env, actor, base_net, base_kind, device, args.promote_deals, 845000000)
                    rec['promoteEval'] = prom_ev
                    avg_wr = 0.5 * (float(prom_ev['d1']['winRate']) + float(prom_ev['d3']['winRate']))
                    wr_ok = args.smoke or (avg_wr >= max(0.0, init_win_rate - 0.012))
                    print(
                        f"=== 晋级纯盲打复核 ({args.promote_deals} 种子, 均胡率 {avg_wr:.4f}/{init_win_rate:.4f}) vs {base_tag}: {prom_ev} ===",
                        flush=True,
                    )
                    if prom_ev['meanNet'] > record and wr_ok:
                        record = float(prom_ev['meanNet'])
                        save_atomic(
                            best_path,
                            dict(
                                arch='gen42',
                                model=_actor_state_cpu(actor),
                                critic={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                                update=ppo_idx + 1,
                                teacherName=t51_tag,
                                smoke=args.smoke,
                                evalVs41=prom_ev,
                                entropy=dict(discH=rec['discH'], callH=rec['callH']),
                            ),
                        )
                        pfsp.add(f'gen42-u{ppo_idx + 1}', 'v6', _actor_state_cpu(actor))
                        print(f">>> 晋级刷新 Gen 4.2 最佳盲打权重 (meanNet={record:+.4f}, 均胡率={avg_wr:.4f}, 熵={rec['discH']:.3f}/{rec['callH']:.3f}): {best_path}", flush=True)
                    elif prom_ev['meanNet'] > record and not wr_ok:
                        print(f">>> 拦截缩龟假新高：均胡率 {avg_wr:.4f} 跌破护栏 {init_win_rate - 0.012:.4f}，拒绝覆盖！", flush=True)

            history.append(rec)
            if (i + 1) % 2 == 0 or (i + 1 == total_steps):
                save_atomic(
                    last_path,
                    dict(
                        arch='gen42',
                        model=_actor_state_cpu(actor),
                        critic={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                        anchor=_actor_state_cpu(anchor),
                        optim=optim.state_dict(),
                        pfspPool=pfsp.entries,
                        nextStep=i + 1,
                        record=record,
                        initWinRate=init_win_rate,
                        history=history,
                    ),
                )

        # 终局加载 best_ppo.pt 做 512 种子 (4,096 局) 完全未见独立纯盲打复验
        best_ckpt = torch.load(best_path, map_location='cpu', weights_only=True)
        actor.load_state_dict(best_ckpt['model'])
        actor.eval()
        holdout_ev = paired_mirror_eval_v6(env, actor, base_net, base_kind, device, args.holdout_deals, 925000000)
        print(
            f"=== 终局完全未见独立纯盲打复验 ({args.holdout_deals} 种子 = {args.holdout_deals * 8:,} 局) vs {base_tag}: {holdout_ev} ===",
            flush=True,
        )
        best_ckpt['holdoutVs41'] = holdout_ev
        save_atomic(best_path, best_ckpt)

        report = dict(
            arch='gen42',
            params=n_params,
            teacher=t51_tag,
            baseline=base_tag,
            extraOpps=extra_loaded,
            stage0Eval=sl_eval,
            totalDupGames=args.updates * games_per_u,
            elapsedSec=round(monotonic() - t0_all, 1),
            bestMeanNet=record,
            holdoutVs41=holdout_ev,
            history=history,
        )
        (out / 'gen42_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        export_best_v42(best_path, out, env, ROOT)
    finally:
        env.close()


if __name__ == '__main__':
    main()
