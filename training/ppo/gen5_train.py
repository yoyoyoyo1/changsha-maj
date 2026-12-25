"""Gen 5.0 旗舰版全链路训练器（A100 / L4 BF16 + TF32 + Fused AdamW 满血硬件自适应版）：
- 支持自动复用现成 Stage 0 蒸馏底座（--stage0-from），零等待直入 60 万局旗舰 PPO；
- A100 满血榨干：TF32 Tensor Cores + BF16 + Fused AdamW + 零梯度累积 2048 大批 + 4096 推理批 + 12 核并行 + 8 核极速评测；
- 采样环解耦 Critic：对局循环内仅跑策略选动作（Node 零空等），终局后一次性 4096 满载过 Critic + C 层连续拼接；
- 训练动力学根治：锚点 KL 对齐清晰原分布（去 /soften 模糊陷阱）、熵地板留 10% 决断余量、悲观下置信 128 世界 MPO(0.84/3.5)、
  PPO 期冻结 Actor BN + 轮末温和 EMA BN 刷新、独立 qGate 参数组自适应唤醒内化 Q 直连。
"""
import argparse
import copy
import json
import math
import os
import sys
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
from gen41_model import Gen41
from gen5_export import export_best_v5
from gen5_model import (
    Gen5Flagship,
    OracleCriticV5,
    OracleQTeacherV5,
    TeacherReplayBuffer,
    V5_CHANNELS,
    V5_SEQ_DIM,
    V5_SEQ_LEN,
    behavior,
    generate_multiworld_targets_v5,
    optimize_ppo_batch_v5,
    optimize_sl_batch_v5,
    permute_suit_batch,
    train_oracle_teacher_v5,
)
from ppo_train import SCORE_SCALE, build_actor, masked_log_probs, sample_masked, save_atomic

ROOT = Path(__file__).resolve().parents[2]
PPO_METRICS = [
    '出牌熵', '出牌参考熵', '出牌尖峰率', '吃碰熵', '吃碰参考熵', '吃碰尖峰率',
    '收益损失', '危险度损失', '听牌损失', '威胁损失', '对手预测损失', '副露计划损失',
    '分支收益损失', '分支蒸馏损失', '世界桶损失',
    '策略损失', '锚点KL', '估值损失', '本轮KL', '裁剪率', 'Logit超限惩罚',
]
KL_IDX = PPO_METRICS.index('本轮KL')


def load_compat_model(path: Path, device: torch.device):
    """兼容加载 Gen 4.1 (gen41)、Gen 4 (v4)、Gen 3.5 (v3/92ch)、Gen 5 (gen5) 任意历史模型。"""
    state = torch.load(path, map_location='cpu', weights_only=True)
    arch = state.get('arch', 'v4')
    if arch == 'gen5':
        net = Gen5Flagship()
        net.load_state_dict(state['model'])
        kind = 'v5'
    elif arch == 'gen41':
        net = Gen41()
        net.load_state_dict(state['model'])
        kind = 'gen41'
    else:
        net = build_actor(arch, in_channels=state['channels'])
        net.load_state_dict(state['model'])
        kind = 'legacy'
    return net.to(device).eval().requires_grad_(False), state, kind


@torch.no_grad()
def forward_any_policy(net, kind: str, obs: torch.Tensor, events: torch.Tensor, mask: torch.Tensor, use_amp: bool, amp_dtype):
    """统一接口调用 V5 旗舰 / Gen 4.1 / 旧 V4~V2 模型（旧模型自动切片公开通道）。"""
    with torch.autocast(device_type=obs.device.type, dtype=amp_dtype, enabled=use_amp):
        if kind == 'v5':
            logits, val, _ = net(obs, events, mask)
            return logits.float(), val.float(), None
        if kind == 'gen41':
            x = obs[:, :108, :]
            out = net.all_heads(x, mask)
            return out[0].float(), out[1].float(), out[6].float()
        in_ch = int(net.body[0].weight.shape[1])
        logits, val, _ = net(obs[:, :in_ch, :], mask)
        return logits.float(), val.float(), None


@torch.no_grad()
def evaluate_mirror_v5(
    env: MultiProcessVecEnv,
    actor: Gen5Flagship,
    opponent,
    opp_kind: str,
    device: torch.device,
    deals: int,
    first_seed: int,
    learner_seats_per_table: int = 1,
    bird_counts: list[int] | None = None,
    batch_envs: int = 128,
    per_deal_out: np.ndarray | None = None,
):
    """V5 独立种子四座轮换确定性双向镜像评测（支持对比 Gen 4.1 / Gen 4 / 历史 Gen 5，真实两鸟结算）。"""
    actor.eval()
    opponent.eval()
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    b_list = bird_counts or [2]

    jobs = []
    for d in range(deals):
        seed = first_seed + d
        for seat in range(4):
            roles = [1, 1, 1, 1] if learner_seats_per_table == 1 else [0, 0, 0, 0]
            roles[seat] = 0 if learner_seats_per_table == 1 else 1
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
            feature_version=5,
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
            for role_id, net, kind in ((0, actor, 'v5'), (1, opponent, opp_kind)):
                idx = np.flatnonzero(roles == role_id)
                if len(idx) == 0:
                    continue
                x = torch.from_numpy(step.features[idx]).to(device)
                ev = torch.from_numpy(step.events[idx]).to(device)
                m = torch.from_numpy(step.masks[idx]).to(device)
                logits, _, _ = forward_any_policy(net, kind, x, ev, m, use_amp, amp_dtype)
                act, _ = sample_masked(logits, m, greedy=True)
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


def paired_mirror_eval(env, actor, opponent, opp_kind, device, deals, first_seed=810000000, batch_envs=256):
    """1v3 + 3v1 合并同牌墙配对评估，返回精确均值、95% CI 与分向详情。"""
    paired = np.empty((2, deals), dtype=np.float64)
    b_envs = min(batch_envs, max(8, deals * 4))
    d1 = evaluate_mirror_v5(env, actor, opponent, opp_kind, device, deals, first_seed, 1, [2], b_envs, paired[0])
    d3 = evaluate_mirror_v5(env, actor, opponent, opp_kind, device, deals, first_seed, 3, [2], b_envs, paired[1])
    # 将 3v1 净分折算到同量纲（或按两方向平均），并严格计算配对置信区间
    means = 0.5 * paired[0] + 0.5 * paired[1]
    center = float(means.mean())
    half = 1.96 * float(means.std(ddof=1)) / math.sqrt(deals) if deals > 1 else 0.0
    return dict(
        meanNet=round(center, 4),
        ci95=[round(center - half, 4), round(center + half, 4)],
        d1=d1,
        d3=d3,
    )


def finish_game_v5(events, scores, keep_all: bool, samples: list):
    """倒序回填 GAE、对手下次公开打张与成功吃碰后首打。"""
    future = [-1] * 4
    after = [0] * 4
    following = [None] * 4
    next_val, gae = [0.0] * 4, [0.0] * 4
    for st in reversed(events):
        seat, act = st['seat'], st['action']
        if st['learn'] or keep_all:
            rel = [(seat + i) % 4 for i in (1, 2, 3)]
            st['opp'] = [future[s] for s in rel]
            st['opp_post'] = [after[s] for s in rel]
            st['plan'] = -1
            nxt = following[seat]
            if 162 <= act <= 165 and nxt is not None and nxt['post'] and nxt['action'] < 54:
                st['plan'] = nxt['action'] % 27
            st['score'] = float(scores[seat])
            reward = st['score'] / SCORE_SCALE if nxt is None else 0.0
            delta = reward + 0.995 * next_val[seat] - st['value']
            gae[seat] = delta + 0.995 * 0.95 * gae[seat]
            st['adv'] = gae[seat]
            st['ret'] = st['adv'] + st['value']
            next_val[seat] = st['value']
            samples.append(st)
        if act < 54:
            future[seat] = act % 27
            after[seat] = st['post']
        following[seat] = st


@torch.no_grad()
def rollout_stage0_sl(env: MultiProcessVecEnv, base_net, base_kind: str, device: torch.device, n: int, seed: int, sl_temp: float = 1.15):
    """Stage 0 流式采集：用 Gen 4.1 打 V5 对局，直接保存全套 4.1 教师 logits / Q 与真实 V5 Oracle。"""
    base_net.eval()
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    step = env.reset(
        n, feature_version=5, bird_counts=[2], auto_reset=False,
        modes=[[0, 0, 0, 0] for _ in range(n)],
        seeds=list(range(seed, seed + n)),
        dealers=(order % 4).tolist(),
        kamo_modes=(order % 8 < 4).tolist(),
    )
    games, samples = [[] for _ in range(n)], []
    count = 0
    while len(step.meta):
        x = torch.from_numpy(step.features).to(device)
        ev = torch.from_numpy(step.events).to(device)
        m = torch.from_numpy(step.masks).to(device)
        logits, val, q_pub = forward_any_policy(base_net, base_kind, x, ev, m, use_amp, amp_dtype)
        if q_pub is None:
            q_pub = val.expand(-1, 171)
        # 一半桌带轻微探索温度，扩大状态覆盖，防止 SL 过拟合窄轨迹
        _, probs = behavior(logits, m, sl_temp)
        picks = torch.multinomial(probs, 1)[:, 0]
        greedy = logits.argmax(1)
        use_explore = torch.from_numpy((step.meta[:, 0] % 2 == 0)).to(device)
        acts = torch.where(use_explore, picks, greedy)

        acts_np = acts.cpu().numpy()
        logits_np = logits.cpu().numpy()
        q_np = q_pub.cpu().numpy()
        val_np = (val[:, 0] / SCORE_SCALE).cpu().numpy()

        for j, (eid, seat, _, _) in enumerate(step.meta):
            lbl = step.labels5[j]
            games[eid].append(dict(
                seat=int(seat), action=int(acts_np[j]), learn=True, post=float(lbl[0]),
                obs=step.features[j], events=step.events[j], mask=step.masks[j], oracle=step.oracle[j],
                risk=lbl[1:28], dealin_target=lbl[28:55], opp_threat=lbl[55:58], past_qishou=float(lbl[59]),
                sl_logits=logits_np[j], sl_q=q_np[j], value=float(val_np[j]),
            ))
        step = env.step(acts_np)
        for row in step.finished:
            finish_game_v5(games[row[0]], row[11:15] / 1000.0, True, samples)
            count += 1

    if count != n or not samples:
        raise RuntimeError('Stage 0 采样批次不完整')
    keys = (
        'obs', 'events', 'mask', 'oracle', 'risk', 'dealin_target', 'opp_threat', 'past_qishou',
        'sl_logits', 'sl_q', 'action', 'opp', 'opp_post', 'plan', 'score', 'post',
    )
    batch = {}
    for key in keys:
        dtype = np.int64 if key in ('action', 'opp', 'plan') else np.float32
        batch[key] = torch.from_numpy(np.asarray([s[key] for s in samples], dtype=dtype)).to(device)
    return batch


def roles_for_v5(n: int, update: int):
    """50% 自博弈 + 50% 对抗 PFSP 强对手池（30% 1v3 高压快攻 + 20% 3v1 控场），轮换座位。"""
    modes = []
    for i in range(n):
        k = (i * 7 + update) % 10
        if k < 3:
            count = 3  # 30% 1v3：单挑三家强对手，专练牌效与抢听速度
        elif k < 5:
            count = 1  # 20% 3v1：三打一强对手，兼顾慢桌防守与围剿
        else:
            count = 0  # 50% 四家自博弈
        offset = (i // 10 + update) % 4
        seats = [(offset + j) % 4 for j in range(count)]
        modes.append([int(s in seats) for s in range(4)])
    return modes


@torch.no_grad()
def rollout_stage1_ppo(
    env: MultiProcessVecEnv,
    actor: Gen5Flagship,
    critic: OracleCriticV5,
    opp_net,
    opp_kind: str,
    device: torch.device,
    n: int,
    seed: int,
    temperature: float,
    update_idx: int,
    infer_batch: int = 4096,
):
    """A100 极速对局采集：内循环仅跑策略（Node 12 核零空等），终局后 C 层连续拼接 + 单次 4096 满载过 Critic。"""
    actor.eval()
    critic.eval()
    opp_net.eval()
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    rng = np.random.default_rng(seed)
    modes = roles_for_v5(n, update_idx)
    order = rng.permutation(n)
    step = env.reset(
        n, feature_version=5, bird_counts=[2], auto_reset=False,
        modes=modes,
        seeds=list(range(seed, seed + n)),
        dealers=(order % 4).tolist(),
        kamo_modes=(order % 8 < 4).tolist(),
    )
    games: list[list[tuple[int, int, float, int]]] = [[] for _ in range(n)]
    finished_games: list[tuple[int, np.ndarray]] = []
    obs_chunks, ev_chunks, mask_chunks, oracle_chunks = [], [], [], []
    post_chunks, risk_chunks, dealin_chunks, threat_chunks = [], [], [], []
    snap_chunks, past_chunks, wid_chunks, logp_chunks, act_chunks = [], [], [], [], []

    next_sid = 0
    count = 0
    opp_nets = []
    while len(step.meta):
        x = torch.from_numpy(step.features).to(device)
        ev = torch.from_numpy(step.events).to(device)
        mask = torch.from_numpy(step.masks).to(device)
        acts = torch.empty(len(x), dtype=torch.long, device=device)
        logs = torch.zeros(len(x), dtype=torch.float32, device=device)

        for role, net, kind in ((0, actor, 'v5'), (1, opp_net, opp_kind)):
            rows = np.flatnonzero(step.meta[:, 2] == role)
            if not len(rows):
                continue
            idx = torch.as_tensor(rows, device=device)
            logits, _, _ = forward_any_policy(net, kind, x[idx], ev[idx], mask[idx], use_amp, amp_dtype)
            if role == 1:
                acts[idx] = logits.argmax(1)
            else:
                logp, probs = behavior(logits, mask[idx], temperature)
                picks = torch.multinomial(probs, 1)
                acts[idx] = picks[:, 0]
                logs[idx] = logp.gather(1, picks)[:, 0]

        actions = acts.cpu().numpy()
        log_np = logs.cpu().numpy()
        meta_np = step.meta
        lbl_np = step.labels5

        learn_rows = np.flatnonzero(meta_np[:, 2] == 0)
        if len(learn_rows) > 0:
            obs_chunks.append(step.features[learn_rows])
            ev_chunks.append(step.events[learn_rows])
            mask_chunks.append(step.masks[learn_rows])
            oracle_chunks.append(step.oracle[learn_rows])
            lbl_l = lbl_np[learn_rows]
            post_chunks.append(lbl_l[:, 0])
            risk_chunks.append(lbl_l[:, 1:28])
            dealin_chunks.append(lbl_l[:, 28:55])
            threat_chunks.append(lbl_l[:, 55:58])
            snap_chunks.append(lbl_l[:, 58].astype(np.int64))
            past_chunks.append(lbl_l[:, 59])
            wid_chunks.append(step.worker_ids[learn_rows].astype(np.int64))
            logp_chunks.append(log_np[learn_rows])
            act_chunks.append(actions[learn_rows].astype(np.int64))

        for j in range(len(meta_np)):
            eid = int(meta_np[j, 0])
            seat = int(meta_np[j, 1])
            role = int(meta_np[j, 2])
            if role == 0:
                sid = next_sid
                next_sid += 1
            else:
                sid = -1
            games[eid].append((seat, int(actions[j]), float(lbl_np[j, 0]), sid))

        step = env.step(actions)
        for row in step.finished:
            eid = int(row[0])
            finished_games.append((eid, row[11:15] / 1000.0))
            m_roles = modes[eid]
            if 1 in m_roles:
                l_seats = [s for s in range(4) if m_roles[s] == 0]
                opp_nets.append(sum(int(row[2 + s]) for s in l_seats) / len(l_seats))
            count += 1

    if count != n or next_sid == 0:
        raise RuntimeError('Stage 1 训练批次不完整')

    total_m = next_sid
    obs_t = torch.from_numpy(np.concatenate(obs_chunks, axis=0)).to(device)
    ev_t = torch.from_numpy(np.concatenate(ev_chunks, axis=0)).to(device)
    mask_t = torch.from_numpy(np.concatenate(mask_chunks, axis=0)).to(device)
    oracle_t = torch.from_numpy(np.concatenate(oracle_chunks, axis=0)).to(device)

    # 一次性大批量跑完本轮全部状态的 OracleCriticV5，彻底消除内循环 90+ 次小核碎片调用
    val_parts = []
    for s0 in range(0, total_m, infer_batch):
        sl = slice(s0, min(total_m, s0 + infer_batch))
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            v_chunk = critic(obs_t[sl], ev_t[sl], oracle_t[sl])[:, 0].float() / SCORE_SCALE
        val_parts.append(v_chunk)
    val_np = torch.cat(val_parts).cpu().numpy()

    opp_np = np.full((total_m, 3), -1, dtype=np.int64)
    opp_post_np = np.zeros((total_m, 3), dtype=np.float32)
    plan_np = np.full(total_m, -1, dtype=np.int64)
    score_np = np.zeros(total_m, dtype=np.float32)
    adv_np = np.zeros(total_m, dtype=np.float32)
    ret_np = np.zeros(total_m, dtype=np.float32)

    for eid, scores in finished_games:
        future = [-1, -1, -1, -1]
        after = [0.0, 0.0, 0.0, 0.0]
        next_act = [-1, -1, -1, -1]
        next_post = [0.0, 0.0, 0.0, 0.0]
        has_next = [False, False, False, False]
        next_val = [0.0, 0.0, 0.0, 0.0]
        gae = [0.0, 0.0, 0.0, 0.0]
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
                adv_np[sid] = g_cur
                ret_np[sid] = g_cur + v_cur
                next_val[seat] = v_cur
            if act < 54:
                future[seat] = act % 27
                after[seat] = post
            has_next[seat] = True
            next_act[seat] = act
            next_post[seat] = post

    batch = dict(
        obs=obs_t,
        events=ev_t,
        mask=mask_t,
        oracle=oracle_t,
        risk=torch.from_numpy(np.concatenate(risk_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        dealin_target=torch.from_numpy(np.concatenate(dealin_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        opp_threat=torch.from_numpy(np.concatenate(threat_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        past_qishou=torch.from_numpy(np.concatenate(past_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        snap_id=torch.from_numpy(np.concatenate(snap_chunks, axis=0)).to(device),
        wid=torch.from_numpy(np.concatenate(wid_chunks, axis=0)).to(device),
        logp=torch.from_numpy(np.concatenate(logp_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        action=torch.from_numpy(np.concatenate(act_chunks, axis=0)).to(device),
        post=torch.from_numpy(np.concatenate(post_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        opp=torch.from_numpy(opp_np).to(device),
        opp_post=torch.from_numpy(opp_post_np).to(device),
        plan=torch.from_numpy(plan_np).to(device),
        ret=torch.from_numpy(ret_np).to(device),
        adv=torch.from_numpy(adv_np).to(device),
        score=torch.from_numpy(score_np).to(device),
    )
    free = batch['mask'].sum(1) > 1
    std, mean = torch.std_mean(batch['adv'][free], unbiased=False)
    batch['adv'] = ((batch['adv'] - mean) / std.clamp_min(1e-5)).clamp(-5.0, 5.0)
    mean_opp_net = float(np.mean(opp_nets)) if opp_nets else 0.0
    return batch, mean_opp_net


@torch.no_grad()
def run_one_circle_branches(
    env: MultiProcessVecEnv,
    actor: Gen5Flagship,
    critic: OracleCriticV5,
    data: dict,
    actor_p_all: torch.Tensor,
    max_states: int = 512,
    top_k: int = 3,
    max_steps: int = 10,
):
    """在真实快照池上执行 1 圈 GPU 策略分支推演 + OracleCriticV5 截断估值，喂养全能上帝与 L2 Q 头。"""
    actor.eval()
    critic.eval()
    device = data['obs'].device
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    snap_ok = data['snap_id'] >= 0
    if not snap_ok.any() or max_states <= 0:
        return None

    cand_idx = torch.nonzero(snap_ok, as_tuple=False).squeeze(1)
    mask_c = data['mask'][cand_idx]
    ap_c = actor_p_all[cand_idx]
    top1 = ap_c.amax(dim=1)
    is_call = (mask_c[:, 162:166].sum(1) > 0) & (mask_c[:, 168] > 0)
    is_post = data['post'][cand_idx] > 0.5
    has_risk = data['risk'][cand_idx].sum(1) > 0
    priority = 2.0 * is_call.float() + 1.2 * is_post.float() + 1.5 * (1.0 - top1) + 0.8 * has_risk.float()
    if cand_idx.numel() > max_states:
        pick = torch.topk(priority, k=max_states, largest=True).indices
        sel_idx = cand_idx[pick]
    else:
        sel_idx = cand_idx

    sel_cpu = sel_idx.cpu().numpy()
    wids = data['wid'][sel_idx].cpu().numpy()
    sids = data['snap_id'][sel_idx].cpu().numpy()
    ap_sel = actor_p_all[sel_idx].cpu().numpy()
    mask_sel = data['mask'][sel_idx].cpu().numpy()

    specs = []
    meta_map = []  # (local_state_i, global_data_idx, action_id)
    for li in range(len(sel_cpu)):
        legal = np.flatnonzero(mask_sel[li] > 0.5)
        if len(legal) < 2:
            continue
        # 按策略概率取 Top-K 候选（react 局面保证纳入 过=168 与最高概率吃碰）
        order = legal[np.argsort(-ap_sel[li, legal])]
        chosen = list(order[:top_k])
        if mask_sel[li, 168] > 0.5 and 168 not in chosen:
            chosen[-1] = 168
        for aid in chosen:
            specs.append((int(wids[li]), int(sids[li]), int(aid)))
            meta_map.append((li, int(sel_cpu[li]), int(aid)))

    if not specs:
        return None

    b_step = env.branch_start(specs, max_steps=max_steps)
    branch_vals = np.full(len(specs), np.nan, dtype=np.float32)

    critic_bidx, critic_steps = [], []
    critic_feats, critic_evs, critic_oracles = [], [], []

    def harvest(bs):
        c_ptr = 0
        for row in bs.leaf_meta:
            bidx, done_type, steps_taken, score_x1000 = int(row[0]), int(row[1]), int(row[2]), int(row[3])
            if done_type == 1:
                branch_vals[bidx] = score_x1000 / 1000.0
            else:
                critic_bidx.append(bidx)
                critic_steps.append(steps_taken)
                critic_feats.append(bs.leaf_features[c_ptr])
                critic_evs.append(bs.leaf_events[c_ptr])
                critic_oracles.append(bs.leaf_oracle[c_ptr])
                c_ptr += 1

    harvest(b_step)
    guard = 0
    while len(b_step.active_meta) > 0 and guard < max_steps + 6:
        ax = torch.from_numpy(b_step.active_features).to(device)
        ae = torch.from_numpy(b_step.active_events).to(device)
        am = torch.from_numpy(b_step.active_masks).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            alogits, _, _ = actor(ax, ae, am)
        a_act = alogits.float().argmax(dim=1).cpu().numpy().astype(np.int32)
        b_step = env.branch_step(a_act)
        harvest(b_step)
        guard += 1

    # 所有非终局叶子打包一次性过 OracleCriticV5 截断估值，并按 0.995 ** steps 与 GAE 折扣对齐
    if critic_bidx:
        lf_x = torch.from_numpy(np.asarray(critic_feats, dtype=np.float32)).to(device)
        lf_e = torch.from_numpy(np.asarray(critic_evs, dtype=np.float32)).to(device)
        lf_o = torch.from_numpy(np.asarray(critic_oracles, dtype=np.float32)).to(device)
        vals_out = []
        leaf_chunk = 2048 if device.type == 'cuda' else 512
        for s0 in range(0, len(lf_x), leaf_chunk):
            sl = slice(s0, min(len(lf_x), s0 + leaf_chunk))
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                v = critic(lf_x[sl], lf_e[sl], lf_o[sl])[:, 0].float()
            vals_out.append(v.clamp(-40.0, 40.0))
        v_np = torch.cat(vals_out).cpu().numpy()
        for k, bidx in enumerate(critic_bidx):
            discount = 0.995 ** critic_steps[k]
            branch_vals[bidx] = float(v_np[k] * discount)

    # 拼装 branch_q 矩阵写回 data（供 L2 Q 回归）并返回紧凑 branch_pack（供全能上帝配对分差监督）
    full_bq = torch.full((len(data['obs']), 171), float('nan'), device=device, dtype=torch.float32)
    pack_bq = torch.full((len(sel_cpu), 171), float('nan'), device=device, dtype=torch.float32)
    valid_states = set()
    for bidx, (li, gidx, aid) in enumerate(meta_map):
        val = branch_vals[bidx]
        if np.isfinite(val):
            full_bq[gidx, aid] = float(val)
            pack_bq[li, aid] = float(val)
            valid_states.add(li)

    data['branch_q'] = full_bq
    keep_li = sorted([li for li in valid_states if int(torch.isfinite(pack_bq[li]).sum().item()) >= 2])
    if not keep_li:
        return None
    keep_li_t = torch.tensor(keep_li, device=device, dtype=torch.long)
    keep_g = sel_idx[keep_li_t]
    return dict(
        obs=data['obs'][keep_g],
        events=data['events'][keep_g],
        mask=data['mask'][keep_g],
        oracle=data['oracle'][keep_g],
        risk=data['risk'][keep_g],
        dealin_target=data['dealin_target'][keep_g],
        past_qishou=data['past_qishou'][keep_g],
        actor_p=actor_p_all[keep_g],
        branch_q=pack_bq[keep_li_t],
    )


class PFSPPool:
    """CPU RAM 强对手池：优先挑与当前水平接近或略克制自己的强版本，零 GPU 显存膨胀。"""

    def __init__(self, max_size: int = 8):
        self.max_size = max_size
        self.entries: list[dict] = []  # {name, kind, state_cpu, ema_net, games}

    def add(self, name: str, kind: str, state_dict_cpu: dict):
        # 避免重复添加同名模型
        for e in self.entries:
            if e['name'] == name:
                e['state_cpu'] = {k: v.detach().cpu().clone() for k, v in state_dict_cpu.items()}
                return
        self.entries.append(dict(
            name=name,
            kind=kind,
            state_cpu={k: v.detach().cpu().clone() for k, v in state_dict_cpu.items()},
            ema_net=0.0,
            games=0,
        ))
        # 保留第 0 个基线(4.1)与最新强版本，淘汰最弱历史版本
        while len(self.entries) > self.max_size:
            drop_idx = max(range(1, len(self.entries) - 1), key=lambda i: self.entries[i]['ema_net'])
            self.entries.pop(drop_idx)

    def sample(self, rng: np.random.Generator, base_floor: float = 0.40) -> dict:
        if len(self.entries) == 1:
            return self.entries[0]
        # PFSP：我们赢越少（ema_net 越低）的强对手抽中权重越高；同时给第 0 项快攻基线保底 base_floor，防慢桌内卷
        scores = np.array([-e['ema_net'] / 0.6 for e in self.entries], dtype=np.float64)
        scores -= scores.max()
        probs = np.exp(scores)
        probs = 0.85 * (probs / probs.sum()) + 0.15 / len(self.entries)
        floor = max(0.0, min(0.85, float(base_floor)))
        # 动态快攻保底：未打赢基线 (ema_net <= 0) 时守住 floor，打正后平滑衰减至 0.15 防遗忘底线，把局数交给更强的新锚点
        if floor > 0.15 and self.entries[0]['games'] > 0 and self.entries[0]['ema_net'] > 0.0:
            floor = max(0.15, floor - 0.5 * float(self.entries[0]['ema_net']))
        if floor > 0.0 and probs[0] < floor:
            rem = float(probs[1:].sum())
            if rem > 1e-12:
                probs[1:] *= (1.0 - floor) / rem
            probs[0] = floor
        probs /= probs.sum()
        idx = int(rng.choice(len(self.entries), p=probs))
        return self.entries[idx]

    def update_result(self, name: str, mean_net: float):
        for e in self.entries:
            if e['name'] == name:
                e['ema_net'] = mean_net if e['games'] == 0 else (0.75 * e['ema_net'] + 0.25 * mean_net)
                e['games'] += 1
                break

    def build_model_on(self, entry: dict, device: torch.device, base_template):
        kind = entry['kind']
        if kind == 'v5':
            net = Gen5Flagship()
        elif kind == 'gen41':
            net = Gen41()
        else:
            net = copy.deepcopy(base_template).cpu()
        net.load_state_dict(entry['state_cpu'])
        return net.to(device).eval().requires_grad_(False)


def _make_adamw(params, lr: float = 1e-4, weight_decay: float = 1e-4, use_cuda: bool = False):
    """优先启用 CUDA 原生融合单核 AdamW (fused=True)，CPU / 旧环境自动安全回退。"""
    if use_cuda:
        try:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


@torch.no_grad()
def refresh_actor_bn_stats(
    actor: Gen5Flagship,
    data: dict,
    sample_cap: int = 4096,
    batch_size: int = 2048,
    momentum: float = 0.05,
):
    """每轮 PPO 更新结束后用真实轨迹温和刷新 Actor BatchNorm1d 移动统计，兼顾零假 KL 早停与长程分布对齐。"""
    bn_layers = [m for m in actor.modules() if isinstance(m, torch.nn.BatchNorm1d)]
    size = len(data['obs'])
    if not bn_layers or size < 64:
        return
    actor.eval()
    saved_mom = [m.momentum for m in bn_layers]
    for m in bn_layers:
        m.momentum = momentum
        m.train()
    dev = data['obs'].device
    use_amp = dev.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    take = min(size, sample_cap)
    perm = torch.randperm(size, device=dev)[:take]
    for s0 in range(0, take, batch_size):
        idx = perm[s0:s0 + batch_size]
        if idx.numel() < 32:
            continue
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            actor(data['obs'][idx], data['events'][idx], data['mask'][idx])
    for m, mom in zip(bn_layers, saved_mom):
        m.momentum = mom
        m.eval()
    actor.eval()


def resolve_hardware_profile(args, device: torch.device):
    """按实际 GPU 显存与 CPU 核数自动拉满硬件配置（A100 40/80GB 满血档 vs L4 24GB 均衡档）。"""
    cpu_cores = os.cpu_count() or 6
    vram_gb = (
        torch.cuda.get_device_properties(device).total_memory / (1024 ** 3)
        if device.type == 'cuda'
        else 0.0
    )
    is_a100_class = device.type == 'cuda' and vram_gb >= 38.0
    if not args.smoke:
        if args.workers <= 0:
            args.workers = min(12, max(6, cpu_cores - 1)) if is_a100_class else max(4, min(8, cpu_cores - 2))
        if args.eval_workers <= 0:
            args.eval_workers = min(args.workers, 8 if is_a100_class else 4)
        if args.batch <= 0:
            args.batch = 2048 if is_a100_class else 1024
        if args.infer_batch <= 0:
            args.infer_batch = 4096 if is_a100_class else 2048
        if args.teacher_worlds <= 0:
            args.teacher_worlds = 128 if is_a100_class else 64
        if args.branch_states <= 0:
            args.branch_states = 1024 if is_a100_class else 512
    else:
        if args.eval_workers <= 0:
            args.eval_workers = min(args.workers, 2)
        if args.infer_batch <= 0:
            args.infer_batch = max(128, args.batch)
    return vram_gb, is_a100_class


def run(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if not args.smoke and device.type != 'cuda':
        raise RuntimeError('Gen 5.0 旗舰版正式训练请使用 Colab L4/A100 GPU 运行时')
    vram_gb, is_a100 = resolve_hardware_profile(args, device)
    torch.set_num_threads(max(2, min(4, (os.cpu_count() or 6) // 3)))
    torch.manual_seed(51001)
    torch.set_float32_matmul_precision('high' if device.type == 'cuda' else 'highest')
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    gpu_label = f"{torch.cuda.get_device_name(0)} ({vram_gb:.1f}GB, A100满血={is_a100})" if device.type == 'cuda' else 'CPU'

    base_net, base_state, base_kind = load_compat_model(args.base, device)
    base_name = f"{base_state.get('arch', 'v4')}-u{base_state.get('update', 0)}"
    print(
        f'Gen 5.0 旗舰版 | GPU={gpu_label} | Node={args.workers}+{args.eval_workers}核 | '
        f'微批={args.batch}/推理批={args.infer_batch} | 基线={base_name} ({base_kind})',
        flush=True,
    )

    actor = Gen5Flagship().to(device).eval()
    critic = OracleCriticV5().to(device).eval()
    teacher = OracleQTeacherV5(god_width=160).to(device).eval()
    anchor = Gen5Flagship().to(device).eval().requires_grad_(False)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    stage0_ckpt = out / 'stage0_best.pt'
    stage0_last = out / 'stage0_last.pt'
    last_ckpt = out / 'last_ppo.pt'
    best_ckpt = out / 'best_ppo.pt'

    has_resume_weights = args.resume_weights is not None and args.resume_weights.is_file()
    # 若外部传入了现成通过验收的 stage0_best.pt，严格校验结构后直接复用，零等待直入 60 万局 PPO
    if not last_ckpt.exists() and not has_resume_weights and not stage0_ckpt.exists() and args.stage0_from is not None and args.stage0_from.is_file():
        s0_ext = torch.load(args.stage0_from, map_location='cpu', weights_only=True)
        actor.load_state_dict(s0_ext['model'])
        critic.load_state_dict(s0_ext['critic'])
        save_atomic(stage0_ckpt, s0_ext)
        print(f'=== 已校验并复用现成 Stage 0 蒸馏底座 ({args.stage0_from})，跳过 SL 直入 60 万局 PPO！ ===', flush=True)
        del s0_ext

    os.environ.update(MAJ_GEN5_LABELS='1', MAJ_GEN5_MAX_SNAPS=str(args.max_snaps))
    train_env = MultiProcessVecEnv(ROOT, args.workers)
    os.environ.pop('MAJ_GEN5_LABELS', None)

    try:
        with MultiProcessVecEnv(ROOT, args.eval_workers) as ev_env:
            # =====================================================================
            # STAGE 0: 流式知识蒸馏冷启动（6× 花色增广 + V5 Critic + 追平基线硬门槛）
            # =====================================================================
            if not last_ckpt.exists() and not has_resume_weights and not stage0_ckpt.exists():
                sl_opt = _make_adamw(
                    list(actor.parameters()) + list(critic.parameters()),
                    lr=args.sl_lr,
                    weight_decay=1e-4,
                    use_cuda=(device.type == 'cuda'),
                )
                sl_start = 0
                if stage0_last.exists():
                    s0 = torch.load(stage0_last, map_location='cpu', weights_only=True)
                    actor.load_state_dict(s0['model'])
                    critic.load_state_dict(s0['critic'])
                    sl_opt.load_state_dict(s0['opt'])
                    sl_start = int(s0['sl_update'])
                    del s0
                print(f'=== Stage 0 SL 冷启动蒸馏: {sl_start}/{args.sl_updates} 轮 (每轮 {args.envs} 局) ===', flush=True)
                for u in range(sl_start, args.sl_updates):
                    t0 = monotonic()
                    ratio = u / max(1, args.sl_updates - 1)
                    decay = 0.5 * (1.0 + math.cos(math.pi * ratio))
                    lr_now = args.sl_lr * (0.15 + 0.85 * decay)
                    for g in sl_opt.param_groups:
                        g['lr'] = lr_now
                    data = rollout_stage0_sl(train_env, base_net, base_kind, device, args.envs, 500000000 + u * args.envs)
                    actor.train()
                    critic.train()
                    size = len(data['obs'])
                    batches = math.ceil(size / args.effective_batch)
                    totals = torch.zeros(8, device=device)
                    seen = 0
                    for ids in torch.tensor_split(torch.randperm(size, device=device), batches):
                        sl_opt.zero_grad(set_to_none=True)
                        for part in torch.tensor_split(ids, math.ceil(len(ids) / args.batch)):
                            sub = {k: v[part] for k, v in data.items()}
                            # 6× 随机花色置换增广
                            sub = permute_suit_batch(sub, int(torch.randint(0, 6, (1,)).item()))
                            loss, vals = optimize_sl_batch_v5(actor, critic, sub, args.logit_pen_coef)
                            (loss * (len(part) / len(ids))).backward()
                            totals += torch.stack(vals).detach() * len(part)
                        seen += len(ids)
                        torch.nn.utils.clip_grad_norm_(list(actor.parameters()) + list(critic.parameters()), 1.0)
                        sl_opt.step()
                    actor.eval()
                    critic.eval()
                    avg = (totals / max(1, seen)).tolist()
                    print(
                        f'Stage 0 [{u+1}/{args.sl_updates}] | {(u+1)*args.envs:,} 局 | {monotonic()-t0:.1f}s | '
                        f'lr={lr_now:.2e} | slKL={avg[0]:.4f} slQ={avg[1]:.4f} vf={avg[2]:.4f} risk={avg[5]:.4f} tp={avg[6]:.4f}',
                        flush=True,
                    )
                    del data
                    if (u + 1) % 10 == 0 or u + 1 == args.sl_updates:
                        save_atomic(stage0_last, dict(
                            model=actor.state_dict(), critic=critic.state_dict(),
                            opt=sl_opt.state_dict(), sl_update=u + 1,
                        ))

                # Stage 0 硬门槛：必须先追平（或小超）Gen 4.1，才放行进入 60 万局 PPO！
                sl_eval = paired_mirror_eval(ev_env, actor, base_net, base_kind, device, args.sl_eval_deals, 805000000)
                print(f'=== Stage 0 验收 vs {base_name}: {sl_eval} ===', flush=True)
                if not args.smoke and sl_eval['meanNet'] < args.sl_min_net:
                    raise RuntimeError(
                        f"Stage 0 蒸馏未过追平门槛 ({sl_eval['meanNet']} < {args.sl_min_net})，已止损停机，请检查超参或延长 SL 轮次"
                    )
                save_atomic(stage0_ckpt, dict(
                    model=actor.state_dict(), critic=critic.state_dict(),
                    sl_eval=sl_eval, base_name=base_name,
                ))

            # =====================================================================
            # STAGE 1: 旗舰 60 万局 PPO + 1 圈真分支 + 128 世界极强上帝 + PFSP + 滚动锚点
            # =====================================================================
            actor_trunk_params = [p for n, p in actor.named_parameters() if n != 'q_logit_scale']
            optim = _make_adamw(
                [
                    {'params': actor_trunk_params, 'lr': args.actor_lr, 'weight_decay': 1e-4},
                    {'params': [actor.q_logit_scale], 'lr': args.actor_lr * 15.0, 'weight_decay': 0.0},
                    {'params': list(critic.parameters()), 'lr': args.critic_lr, 'weight_decay': 1e-4},
                ],
                lr=args.actor_lr,
                weight_decay=1e-4,
                use_cuda=(device.type == 'cuda'),
            )
            teacher_opt = _make_adamw(
                teacher.param_groups(args.teacher_lr),
                lr=args.teacher_lr,
                weight_decay=1e-4,
                use_cuda=(device.type == 'cuda'),
            )
            replay = TeacherReplayBuffer(
                max_rounds=4 if is_a100 else 3,
                max_per_round=32000 if is_a100 else 24000,
            )
            pfsp = PFSPPool(max_size=8)
            pfsp.add(base_name, base_kind, base_net.state_dict())

            _hw_keys = {'workers', 'eval_workers', 'batch', 'infer_batch', 'stage0_from', 'resume_weights'}
            signature = {
                k: v for k, v in vars(args).items()
                if not isinstance(v, Path) and v is not None and k not in _hw_keys
            }
            signature['upgrade'] = 'gen5-a100-ppo60w-v4-speed'
            start_u, record, anchor_version, history = 0, -float('inf'), 0, []

            if last_ckpt.exists():
                saved = torch.load(last_ckpt, map_location='cpu', weights_only=True)
                if saved['config'] != signature:
                    raise ValueError('Gen 5.0 训练配置有变化，请换用新输出目录')
                actor.load_state_dict(saved['model'])
                critic.load_state_dict(saved['critic'])
                teacher.load_state_dict(saved['teacher'])
                anchor.load_state_dict(saved['anchor'])
                optim.load_state_dict(saved['optimizer'])
                teacher_opt.load_state_dict(saved['teacherOpt'])
                start_u = int(saved['update'])
                record = float(saved['best'])
                anchor_version = int(saved.get('anchorVersion', 0))
                history = saved['history']
                pfsp.entries.clear()
                for pe in saved.get('pfspPool', []):
                    pfsp.entries.append(pe)
                del saved
            elif has_resume_weights:
                rw = torch.load(args.resume_weights, map_location='cpu', weights_only=True)
                actor.load_state_dict(rw['model'])
                if 'critic' in rw:
                    critic.load_state_dict(rw['critic'])
                if 'teacher' in rw:
                    teacher.load_state_dict(rw['teacher'])
                    teacher_src = args.resume_weights.name
                else:
                    sibling_last = args.resume_weights.parent / 'last_ppo.pt'
                    if sibling_last.is_file():
                        sl = torch.load(sibling_last, map_location='cpu', weights_only=True)
                        if 'teacher' in sl:
                            teacher.load_state_dict(sl['teacher'])
                            teacher_src = 'sibling last_ppo.pt'
                        else:
                            teacher.init_from_actor(actor)
                            teacher_src = 'fresh-init'
                        del sl
                    else:
                        teacher.init_from_actor(actor)
                        teacher_src = 'fresh-init'
                anchor.load_state_dict(actor.state_dict())
                pfsp.add('gen5-init', 'v5', actor.state_dict())
                print(
                    f'=== 牌效热启特训：已继承 {args.resume_weights} (update={rw.get("update", "?")}, '
                    f'teacher={teacher_src})，重置锚点直入强化！ ===',
                    flush=True,
                )
                del rw
            else:
                s0 = torch.load(stage0_ckpt, map_location='cpu', weights_only=True)
                actor.load_state_dict(s0['model'])
                critic.load_state_dict(s0['critic'])
                teacher.init_from_actor(actor)
                anchor.load_state_dict(actor.state_dict())
                pfsp.add('gen5-stage0', 'v5', actor.state_dict())
                del s0

            goal = args.updates * args.envs
            total = args.warm + args.updates
            rng_pfsp = np.random.default_rng(52001 + start_u)
            use_amp = device.type == 'cuda'
            amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
            print(
                f'=== Stage 1 Gen 5.0 旗舰 PPO: {max(0, start_u - args.warm) * args.envs:,}/{goal:,} 局 | '
                f'{args.teacher_worlds}世界×{args.teacher_states}局 | 1圈分支×{args.branch_states}局 | '
                f'MPO({args.mpo_gamma}/{args.mpo_tau}, pess={args.pess_beta}) | 快攻保底={int(args.base_opp_floor * 100)}% ===',
                flush=True,
            )

            for i in range(start_u, total):
                tick = monotonic()
                warm = i < args.warm
                ppo_idx = max(0, i - args.warm)
                torch.manual_seed(51002 + i)

                ratio = ppo_idx / max(1, args.updates - 1)
                decay = 0.5 * (1.0 + math.cos(math.pi * ratio))
                actor_ramp = 1.0 if warm else min(1.0, 0.25 + 0.75 * (ppo_idx / 10.0))
                # 上帝蒸馏随前 12 轮平稳爬坡接入，避免初期未熟透上帝冲击 Stage 0 主干
                distil_ramp = 0.0 if warm else min(1.0, (ppo_idx + 1) / 12.0)

                temp = 1.00 + 0.08 * decay
                soften = 1.00
                anchor_kl_coef = 0.004 + 0.014 * (decay ** 2)
                distil_coef = (0.025 + 0.035 * decay) * distil_ramp

                decay_mul = 0.25 + 0.75 * decay
                optim.param_groups[0]['lr'] = (args.actor_lr * actor_ramp) * decay_mul
                optim.param_groups[1]['lr'] = (args.actor_lr * 10.0 * actor_ramp) * decay_mul
                optim.param_groups[2]['lr'] = args.critic_lr * decay_mul
                t_lr = (args.teacher_lr * 1.8) if warm else (args.teacher_lr * (0.3 + 0.7 * decay))
                teacher_opt.param_groups[0]['lr'] = 0.0 if warm else t_lr * 0.2
                teacher_opt.param_groups[1]['lr'] = t_lr

                # PFSP 抽样对手（仅把抽中的 1 个对手搬上 GPU，带快攻基线保底防慢桌内卷）
                opp_entry = pfsp.sample(rng_pfsp, base_floor=args.base_opp_floor)
                opp_net = pfsp.build_model_on(opp_entry, device, base_net)

                t_roll = monotonic()
                data, opp_net_score = rollout_stage1_ppo(
                    train_env, actor, critic, opp_net, opp_entry['kind'],
                    device, args.envs, 510000000 + i * args.envs, temp, i,
                    infer_batch=args.infer_batch,
                )
                roll_sec = monotonic() - t_roll
                del opp_net
                pfsp.update_result(opp_entry['name'], opp_net_score)

                # 单次 4096 大批同时算出本轮 actor 全头信念与参考锚点 logits（消除后续多世界重复前向！）
                size = len(data['obs'])
                actor.eval()
                anchor.eval()
                with torch.no_grad():
                    ap_list, ref_list = [], []
                    hp_list, wp_list, rp_list, tpp_list, thp_list = [], [], [], [], []
                    for s0 in range(0, size, args.infer_batch):
                        sl = slice(s0, min(size, s0 + args.infer_batch))
                        bx, be, bm = data['obs'][sl], data['events'][sl], data['mask'][sl]
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            a_out = actor.all_heads(bx, be, bm)
                            rlog = anchor(bx, be, bm)[0].float()
                        alog, _, _, _, h_log, w_log, _, r_log, _, _, tp_log, th_log, _, _, _ = a_out
                        _, ap = masked_log_probs(alog.float(), bm)
                        ap_list.append(ap)
                        ref_list.append(rlog)
                        hp_list.append(h_log.float().sigmoid())
                        wp_list.append(torch.sigmoid(w_log.float() - math.log(8.0)))
                        rp_list.append(r_log.float().sigmoid())
                        tpp_list.append(tp_log.float().sigmoid())
                        thp_list.append(th_log.float().sigmoid())
                    actor_p_all = torch.cat(ap_list)
                    data['reference'] = torch.cat(ref_list)
                    precomputed_beliefs = dict(
                        actor_p=actor_p_all,
                        hand_p=torch.cat(hp_list),
                        wait_p=torch.cat(wp_list),
                        risk_p=torch.cat(rp_list),
                        tenpai_p=torch.cat(tpp_list),
                        threat_p=torch.cat(thp_list),
                    )

                # 1 圈 GPU 真分支推演（含预热轮一起喂养全能上帝，让上帝进 PPO 前就具备非放铳前瞻能力）
                t_br = monotonic()
                branch_pack = run_one_circle_branches(
                    train_env, actor, critic, data, actor_p_all,
                    max_states=args.branch_states, top_k=3, max_steps=10,
                )
                branch_sec = monotonic() - t_br

                # 更新极强全能上帝（四合一黄金损失 + 近期回放池 + 6× 花色增广）
                t_tea = monotonic()
                t_exec_l, t_cf_l, t_br_l = train_oracle_teacher_v5(
                    teacher, teacher_opt, data, actor_p_all, replay,
                    branch_pack=branch_pack, batch_size=args.batch, epochs=1,
                )
                teacher_sec = monotonic() - t_tea

                # 108 槽严格守恒 128 世界边际化 + 攻防平衡保锐度 MPO + 自适应 CVaR 4 语义桶
                t_mw = monotonic()
                t_states, t_weight = 0, 0.0
                if not warm:
                    t_states, t_weight, _ = generate_multiworld_targets_v5(
                        actor, teacher, data,
                        max_states=args.teacher_states,
                        worlds=args.teacher_worlds,
                        mpo_gamma=args.mpo_gamma,
                        mpo_tau=args.mpo_tau,
                        pess_beta=args.pess_beta,
                        batch_size=args.infer_batch,
                        precomputed=precomputed_beliefs,
                    )
                del precomputed_beliefs
                mw_sec = monotonic() - t_mw

                # PPO + 悲观阻尼 MPO + 4 语义桶联合更新（预热阶段严格冻结 Actor/Critic，只预热全能上帝）
                t_ppo = monotonic()
                totals = torch.zeros(len(PPO_METRICS), device=device)
                steps, seen, stopped = 0, 0, False
                if not warm:
                    actor.train()
                    # PPO 微步期间冻结 Actor BatchNorm1d 统计量，确保第 0 步 ratio===1.0，零假 KL 早停
                    for _m in actor.modules():
                        if isinstance(_m, torch.nn.BatchNorm1d):
                            _m.eval()
                    critic.train()
                    batches = math.ceil(size / args.effective_batch)
                    for _ in range(args.epochs):
                        for ids in torch.tensor_split(torch.randperm(size, device=device), batches):
                            optim.zero_grad(set_to_none=True)
                            stats = torch.zeros_like(totals)
                            for part in torch.tensor_split(ids, math.ceil(len(ids) / args.batch)):
                                sub = {k: v[part] for k, v in data.items() if torch.is_tensor(v) and len(v) == size}
                                loss, values = optimize_ppo_batch_v5(
                                    actor, critic, sub, temp, soften,
                                    anchor_kl_coef, distil_coef, args.logit_pen_coef, False,
                                )
                                (loss * (len(part) / len(ids))).backward()
                                stats += torch.stack(values).detach() * len(part)
                            totals += stats
                            seen += len(ids)
                            if steps > 0 and float(stats[KL_IDX] / len(ids)) > args.max_step_kl:
                                optim.zero_grad(set_to_none=True)
                                stopped = True
                                break
                            torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.7, error_if_nonfinite=True)
                            torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
                            optim.step()
                            with torch.no_grad():
                                actor.q_logit_scale.clamp_(0.0, 0.80)
                            steps += 1
                        if stopped:
                            break
                    # 每 5 轮温和刷新一次 Actor BN 移动均值/方差 (momentum=0.02)，避免起步频繁抖动 Stage 0 统计
                    if (ppo_idx + 1) % 5 == 0:
                        refresh_actor_bn_stats(actor, data, sample_cap=4096, batch_size=args.batch, momentum=0.02)
                    actor.eval()
                    critic.eval()
                ppo_sec = monotonic() - t_ppo

                metrics = {k: round(v, 5) for k, v in zip(PPO_METRICS, (totals / max(1, seen)).tolist())}
                metrics.update(
                    上帝执行损失=round(t_exec_l, 5),
                    上帝放铳损失=round(t_cf_l, 5),
                    上帝分支损失=round(t_br_l, 5),
                    qGate=round(float(actor.q_logit_scale.item()), 4),
                    samples=size,
                    branchStates=len(branch_pack['obs']) if branch_pack is not None else 0,
                    teacherStates=t_states,
                    teacherWeight=round(t_weight, 2),
                    optimizerSteps=steps,
                    klStopped=stopped,
                    rollSec=round(roll_sec, 1),
                    branchSec=round(branch_sec, 1),
                    teacherSec=round(teacher_sec, 1),
                    mwSec=round(mw_sec, 1),
                    ppoSec=round(ppo_sec, 1),
                )
                done_games = max(0, i + 1 - args.warm) * args.envs
                progress = f'预热 {i+1}/{args.warm}' if warm else f'PPO {done_games:,}/{goal:,} 局 ({done_games/goal:.2%})'
                print(f"{progress} | 对手 {opp_entry['name']} ({opp_net_score:+.2f}) | {monotonic()-tick:.1f}s | {metrics}", flush=True)

                entry = dict(
                    update=i + 1, ppoGames=done_games, targetGames=goal, opponent=opp_entry['name'],
                    warm=warm, anchorVersion=anchor_version, seconds=round(monotonic() - tick, 2), **metrics,
                )
                del data, branch_pack

                # 每 5 万局把最新强权重入 PFSP 强对手池
                if not warm and (i + 1 - args.warm) % args.pool_every == 0:
                    pfsp.add(f'gen5-u{i+1}', 'v5', actor.state_dict())

                # 定期快速镜像监控 + 过线高置信度晋级（防 128 局噪声幸存者偏差）
                check = not warm and ((i + 1 - args.warm) % args.eval_every == 0 or i + 1 == total)
                if check:
                    fast_eval = paired_mirror_eval(ev_env, actor, base_net, base_kind, device, args.deals, 810000000)
                    entry['fastEval'] = fast_eval
                    print(f'快速镜像评测 ({args.deals} 种子) vs {base_name}: {fast_eval}', flush=True)
                    promoted = False
                    if fast_eval['meanNet'] > record - 0.05 or i + 1 == total:
                        # 过门槛后执行 384 种子高置信度复核，确认真实超越才替换 best_ppo.pt
                        hard_eval = paired_mirror_eval(ev_env, actor, base_net, base_kind, device, args.promote_deals, 830000000)
                        entry['promoteEval'] = hard_eval
                        print(f'晋级复核评测 ({args.promote_deals} 种子) vs {base_name}: {hard_eval}', flush=True)
                        if hard_eval['meanNet'] > record:
                            record = hard_eval['meanNet']
                            promoted = True
                            save_atomic(best_ckpt, dict(
                                model=actor.state_dict(), critic=critic.state_dict(),
                                update=i + 1, arch='gen5', channels=V5_CHANNELS, featureVersion=5,
                                teacherName=base_name, evaluation=hard_eval, smoke=args.smoke,
                            ))
                            export_best_v5(best_ckpt, out, ev_env, ROOT)

                    # 滚动更新参考锚点：相对当前锚点 95% 置信区间下界 > 0 才升级，防温水煮青蛙漂移
                    if promoted and (i + 1 - args.warm) % (args.eval_every * 2) == 0:
                        vs_anc = paired_mirror_eval(ev_env, actor, anchor, 'v5', device, args.promote_deals, 850000000)
                        entry['anchorEval'] = vs_anc
                        print(f'锚点滚动考核 vs anchor-v{anchor_version}: {vs_anc}', flush=True)
                        if vs_anc['ci95'][0] > 0.0:
                            anchor.load_state_dict(actor.state_dict())
                            anchor_version += 1
                            pfsp.add(f'gen5-anchor-v{anchor_version}', 'v5', actor.state_dict())
                            print(f'>>> 锚点已安全滚动升级为 anchor-v{anchor_version}！', flush=True)

                history.append(entry)
                if check or i + 1 == args.warm or (not warm and (i + 1 - args.warm) % args.save_every == 0):
                    save_atomic(last_ckpt, dict(
                        model=actor.state_dict(), critic=critic.state_dict(),
                        teacher=teacher.state_dict(), anchor=anchor.state_dict(),
                        optimizer=optim.state_dict(), teacherOpt=teacher_opt.state_dict(),
                        pfspPool=pfsp.entries, anchorVersion=anchor_version,
                        history=history, update=i + 1, best=record, config=signature,
                    ))
                    (out / 'history.json').write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding='utf8')

            # 结束时 1 万局（1,250 独立种子）双向镜像终极复验
            if best_ckpt.exists():
                best_state = torch.load(best_ckpt, map_location='cpu', weights_only=True)
                actor.load_state_dict(best_state['model'])
                hold = paired_mirror_eval(ev_env, actor, base_net, base_kind, device, args.holdout_deals, 910000000)
                hold.update(opponent=base_name, update=best_state['update'], smoke=args.smoke,
                            birdCount=2, search=False, seeds=args.holdout_deals, games=args.holdout_deals * 8)
                print('=== 最终独立复验 (Holdout) ===', hold, flush=True)
                (out / 'holdout.json').write_text(json.dumps(hold, ensure_ascii=False, indent=2), encoding='utf8')
                export_best_v5(best_ckpt, out, ev_env, ROOT, confirmed=True)
    finally:
        train_env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--base', type=Path, default=ROOT / 'weights/base.pt')
    parser.add_argument('--stage0-from', type=Path, default=None, help='可选：直接复用已有 stage0_best.pt，零等待直入 60 万局 PPO')
    parser.add_argument('--resume-weights', type=Path, default=None, help='可选：热启已有 Gen 5.0 last_ppo.pt / best_ppo.pt 做牌效快攻强化微调（不触发旧签名冲突）')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--sl-lr', type=float, default=3e-4)
    parser.add_argument('--sl-min-net', type=float, default=-0.35)
    parser.add_argument('--actor-lr', type=float, default=2.0e-5)
    parser.add_argument('--critic-lr', type=float, default=5.0e-5)
    parser.add_argument('--teacher-lr', type=float, default=2.5e-4)
    parser.add_argument('--max-step-kl', type=float, default=0.015)
    parser.add_argument('--logit-pen-coef', type=float, default=1.5e-3)
    parser.add_argument('--mpo-gamma', type=float, default=1.0)
    parser.add_argument('--mpo-tau', type=float, default=4.0)
    parser.add_argument('--pess-beta', type=float, default=0.0, help='多世界方差悲观扣分系数（默认 0.0 纯期望，不压制快攻与冲大胡）')
    parser.add_argument('--base-opp-floor', type=float, default=0.40, help='PFSP 对手池快攻基线最低出场保底比例（默认 0.40）')
    # 设为 0 的硬件吞吐参数由 resolve_hardware_profile 按 A100 (>=38GB) / L4 自动满血适配
    for key, val in dict(
        envs=1000, workers=0, eval_workers=0, sl_updates=120, sl_eval_deals=256,
        warm=8, updates=600, epochs=3, batch=0, infer_batch=0, effective_batch=2048,
        teacher_worlds=0, teacher_states=4096, branch_states=0, max_snaps=4096,
        save_every=10, eval_every=30, pool_every=50,
        deals=128, promote_deals=384, holdout_deals=1250,
    ).items():
        parser.add_argument('--' + key.replace('_', '-'), type=int, default=val)
    args = parser.parse_args()

    if args.smoke:
        args.envs, args.workers, args.eval_workers = 12, 2, 2
        args.sl_updates, args.sl_eval_deals = 1, 2
        args.warm, args.updates, args.epochs = 1, 1, 2
        args.batch, args.infer_batch, args.effective_batch = 128, 128, 256
        args.teacher_worlds, args.teacher_states, args.branch_states = 8, 32, 16
        args.deals, args.promote_deals, args.holdout_deals = 2, 2, 3
        args.eval_every, args.save_every, args.pool_every = 1, 1, 1

    run(args)


if __name__ == '__main__':
    main()
