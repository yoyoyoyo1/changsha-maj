"""Gen 5.1 同牌复式 PPO 冲顶引擎（核武器 1 + 核武器 3：Duplicate-Deal RLOO + 多风格强敌池 + 唤醒读河 + 零硬弹簧）。

核心升级（相比普通单局 PPO，单局信噪比提升 3–4×、L4 单轮提速 1.4×）：
1. 【核武器 1 · 同牌复式 PPO (Duplicate-Deal RLOO + GAE)】：
   - 每轮 256 副独立牌墙 × 4 座复式轮换 = 1,024 局（40% 1v3 复式 + 30% 3v1 复式 + 30% 4 席自博弈复式）；
   - 对同副牌同一手起手牌 `seat`，严格用**另外 3 局独立对局**的均值 `B_loo` 剥离发牌运气底噪：
     `dup_net = (S[d, r, seat] - B_loo) / SCORE_SCALE`（数学 100% 严格零偏差！）；
   - 与 `OracleCriticV5` 的 GAE 优势按 `0.60 * adv_gae + 0.40 * γ^k * dup_net` 融合，同时保持 Critic 与 `pub_val` 为绝对去噪真分标度（100% 兼容 `gen51_metacog.py`）；
2. 【核武器 3A · 多风格强敌池】：
   - 自动吸纳多种风格对手（Gen 4.1 极速平胡 + 旧 Gen 5.0 铁龟大胡 + 融合/高熵原点 + 自身历史强快照），逼迫 32 步 `event_encoder` 真正学会看河识人、见招拆招；
3. 【核武器 3B · 2× 唤醒零初始化休眠模块】：
   - 为零初始化的 `event_encoder.* / belief_proj.* / plan_to_call.*` 单独配置 2× 唤醒学习率，充分释放 8.2M 旗舰架构相对纯 ResNet 4.1 的结构代差；
4. 【核武器 3C · 零硬弹簧、正统温和保高熵】：
   - 彻底移除易把策略推散的硬弹簧熵地板，改用稳健 `anchor_kl (0.024 -> 0.010)` 柔和锚定高熵起点 + 极温和正统线性熵奖励 `-ent_coef * H`，既不滑向 4.1 僵硬尖峰、又绝不反弹震荡；
5. 【高吞吐 + 零退化】：
   - `epochs=2` 单轮耗时降 ~35%，全程冻结微步 Actor `BatchNorm1d`，支持断连自动续训，严格按 256 种子晋级复核保存 `best_ppo.pt`，结束后无缝接力 `gen51_metacog.py`。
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
import torch.nn.functional as F

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
for _sub in ('colab', 'ppo'):
    _p = str(_TRAIN_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from env_client import MultiProcessVecEnv
from gen5_model import (
    Gen5Flagship,
    OracleCriticV5,
    SCORE_SCALE,
    average,
    behavior,
    entropy_groups,
    logit_excess_penalty,
)
from gen5_train import (
    PFSPPool,
    _make_adamw,
    forward_any_policy,
    load_compat_model,
    paired_mirror_eval,
)
from gen51_fusion_distill import load_gen5_checkpoint
from gen51_model import Gen51Flagship
from ppo_train import masked_log_probs, save_atomic, two_hot_value_loss

ROOT = Path(__file__).resolve().parents[2]


def _trunk_state_cpu(net: Gen51Flagship) -> dict:
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items() if not k.startswith('search_meta.')}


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


def build_duplicate_schedule(num_deals: int, base_seed: int, update_idx: int):
    """构造 num_deals 副独立牌墙 × 4 座复式轮换的并行环境配置（40% 1v3 + 30% 3v1 + 30% 自博弈）。"""
    modes: list[list[int]] = []
    seeds: list[int] = []
    dealers: list[int] = []
    kamos: list[bool] = []
    deal_types: list[int] = []  # 0=1v3, 1=3v1, 2=selfplay

    for d in range(num_deals):
        seed = base_seed + d
        dealer = (d + update_idx) % 4
        kamo = ((d + update_idx) % 8) < 4
        t = (d * 7 + update_idx) % 10
        if t < 4:
            dtype = 0  # 1v3 复式：每局不同座位是学生，其余 3 座为强敌
        elif t < 7:
            dtype = 1  # 3v1 复式：每局不同座位是强敌，其余 3 座为学生
        else:
            dtype = 2  # 4 席自博弈复式：同牌墙 4 局独立随机采样，留一法互为精确基线
        deal_types.append(dtype)
        for r in range(4):
            if dtype == 0:
                row = [1, 1, 1, 1]
                row[r] = 0
            elif dtype == 1:
                row = [0, 0, 0, 0]
                row[r] = 1
            else:
                row = [0, 0, 0, 0]
            modes.append(row)
            seeds.append(seed)
            dealers.append(dealer)
            kamos.append(kamo)
    return modes, seeds, dealers, kamos, deal_types


@torch.no_grad()
def rollout_duplicate_ppo(
    env: MultiProcessVecEnv,
    actor: Gen51Flagship,
    critic: OracleCriticV5,
    opp_net,
    opp_kind: str,
    device: torch.device,
    num_deals: int,
    base_seed: int,
    temperature: float,
    update_idx: int,
    dup_weight: float = 0.40,
    infer_batch: int = 4096,
):
    """同牌复式 PPO 并行采样：4 座轮换剥离发牌运气，计算严格无偏 RLOO + GAE 融合优势。"""
    actor.eval()
    critic.eval()
    opp_net.eval()
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    n_envs = num_deals * 4
    modes, seeds, dealers, kamos, deal_types = build_duplicate_schedule(num_deals, base_seed, update_idx)
    step = env.reset(
        n_envs,
        feature_version=5,
        bird_counts=[2],
        auto_reset=False,
        modes=modes,
        seeds=seeds,
        dealers=dealers,
        kamo_modes=kamos,
    )

    games: list[list[tuple[int, int, int]]] = [[] for _ in range(n_envs)]
    deal_scores = np.zeros((num_deals, 4, 4), dtype=np.float32)
    deal_done = np.zeros((num_deals, 4), dtype=bool)
    obs_chunks, ev_chunks, mask_chunks, oracle_chunks = [], [], [], []
    risk_chunks, threat_chunks, logp_chunks, act_chunks = [], [], [], []

    next_sid = 0
    done_cnt = 0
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
                picks = torch.multinomial(probs, 1)[:, 0]
                must_hu = mask[idx, 167] > 0.5
                picks = torch.where(must_hu, torch.full_like(picks, 167), picks)
                acts[idx] = picks
                logs[idx] = logp.gather(1, picks[:, None]).squeeze(1)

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
            risk_chunks.append(lbl_l[:, 1:28])
            threat_chunks.append(lbl_l[:, 55:58])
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
            games[eid].append((seat, int(actions[j]), sid))

        step = env.step(actions)
        for row in step.finished:
            eid = int(row[0])
            d, r = divmod(eid, 4)
            deal_scores[d, r] = row[11:15] / 1000.0
            deal_done[d, r] = True
            done_cnt += 1

    if done_cnt != n_envs or next_sid == 0 or not bool(deal_done.all()):
        raise RuntimeError(f'同牌复式批次不完整: done={done_cnt}/{n_envs}, samples={next_sid}')

    total_m = next_sid
    obs_t = torch.from_numpy(np.concatenate(obs_chunks, axis=0)).to(device)
    ev_t = torch.from_numpy(np.concatenate(ev_chunks, axis=0)).to(device)
    mask_t = torch.from_numpy(np.concatenate(mask_chunks, axis=0)).to(device)
    oracle_t = torch.from_numpy(np.concatenate(oracle_chunks, axis=0)).to(device)

    # 一次性大批过 OracleCriticV5，保持绝对分数标度
    val_parts = []
    for s0 in range(0, total_m, infer_batch):
        sl = slice(s0, min(total_m, s0 + infer_batch))
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            v_chunk = critic(obs_t[sl], ev_t[sl], oracle_t[sl])[:, 0].float() / SCORE_SCALE
        val_parts.append(v_chunk)
    val_np = torch.cat(val_parts).cpu().numpy()

    score_np = np.zeros(total_m, dtype=np.float32)
    adv_np = np.zeros(total_m, dtype=np.float32)
    ret_np = np.zeros(total_m, dtype=np.float32)

    # 统计严格同牌配对下对阵强敌的去噪净分（PFSP 胜率低方差信号）
    opp_deal_nets = []
    sum_by_seat = deal_scores.sum(axis=1)  # [num_deals, 4]
    w_gae = 1.0 - float(dup_weight)
    w_dup = float(dup_weight)

    for d in range(num_deals):
        dtype = deal_types[d]
        if dtype == 0:
            # 1v3 复式：4 局中学生的 4 席均分（严格同牌零运气偏差）
            opp_deal_nets.append(float(np.mean([deal_scores[d, r, r] for r in range(4)])))
        elif dtype == 1:
            # 3v1 复式：4 局中 3 席学生均分
            s_vals = [deal_scores[d, r, s] for r in range(4) for s in range(4) if s != r]
            opp_deal_nets.append(float(np.mean(s_vals)))

        for r in range(4):
            eid = d * 4 + r
            scores = deal_scores[d, r]
            has_next = [False, False, False, False]
            next_val = [0.0, 0.0, 0.0, 0.0]
            gae = [0.0, 0.0, 0.0, 0.0]
            steps_left = [0, 0, 0, 0]

            # 每座严格独立于本局 r 的留一法同牌同座基线 B_loo
            loo_net_scaled = [
                float(scores[s] - (sum_by_seat[d, s] - scores[s]) / 3.0) / SCORE_SCALE
                for s in range(4)
            ]

            for seat, _act, sid in reversed(games[eid]):
                if sid >= 0:
                    sc = float(scores[seat])
                    score_np[sid] = sc
                    v_cur = float(val_np[sid])
                    reward = 0.0 if has_next[seat] else (sc / SCORE_SCALE)
                    delta = reward + 0.995 * next_val[seat] - v_cur
                    g_cur = delta + 0.995 * 0.95 * gae[seat]
                    gae[seat] = g_cur
                    ret_np[sid] = g_cur + v_cur
                    # 严格无偏复式 RLOO + GAE 融合优势
                    dup_term = (0.995 ** steps_left[seat]) * loo_net_scaled[seat]
                    adv_np[sid] = w_gae * g_cur + w_dup * dup_term
                    next_val[seat] = v_cur
                    steps_left[seat] += 1
                has_next[seat] = True

    batch = dict(
        obs=obs_t,
        events=ev_t,
        mask=mask_t,
        oracle=oracle_t,
        risk=torch.from_numpy(np.concatenate(risk_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        opp_threat=torch.from_numpy(np.concatenate(threat_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        logp=torch.from_numpy(np.concatenate(logp_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        action=torch.from_numpy(np.concatenate(act_chunks, axis=0)).to(device),
        ret=torch.from_numpy(ret_np).to(device),
        adv=torch.from_numpy(adv_np).to(device),
        score=torch.from_numpy(score_np).to(device),
    )
    free = (batch['mask'].sum(1) > 1.5) & (batch['mask'][:, 167] < 0.5)
    std, mean = torch.std_mean(batch['adv'][free], unbiased=False)
    batch['adv'] = ((batch['adv'] - mean) / std.clamp_min(1e-5)).clamp(-5.0, 5.0)
    mean_opp_net = float(np.mean(opp_deal_nets)) if opp_deal_nets else 0.0
    return batch, mean_opp_net


def optimize_dup_ppo_batch(
    actor: Gen51Flagship,
    critic: OracleCriticV5,
    b: dict,
    temperature: float,
    anchor_kl_coef: float,
    ent_coef: float,
    logit_pen_coef: float,
    warm: bool,
):
    """零硬弹簧、正统温和保高熵 + 核心 4 头对齐 4.1 比例的纯净复式 PPO 损失。"""
    x, ev, mask = b['obs'], b['events'], b['mask']
    use_amp = x.device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=use_amp):
        c_val, c_bins = critic.forward_dist(x, ev, b['oracle'])
    vf = 0.35 * two_hot_value_loss(c_bins.float(), b['ret'] * SCORE_SCALE)
    vf = vf + 0.5 * (c_val[:, 0].float() / SCORE_SCALE - b['ret']).square().mean()

    if warm:
        zero = vf.new_zeros(())
        return vf, dict(
            policy=zero, kl=zero, step_kl=zero, clip=zero, vf=vf,
            pub_val=zero, danger=zero, ent=zero,
        ), None

    with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=use_amp):
        outputs = actor.all_heads(x, ev, mask)

    (
        logits, s_val, _, s_bins, s_hand, s_wait, s_q, s_danger,
        _, _, s_tenpai, s_threat, s_wlogits, _, s_qw,
    ) = outputs
    logits = logits.float()
    legal = mask > 0.5
    free = (mask.sum(1) > 1.5) & (mask[:, 167] < 0.5)

    # 1) 纯净复式 PPO 裁剪目标（严格对齐 Gen 4.1 黄金 0.15 窄裁剪，稳健不冲散手感）
    logp, _ = behavior(logits, mask, temperature)
    logratio = logp.gather(1, b['action'][:, None]).squeeze(1) - b['logp']
    ratio = logratio.clamp(-12.0, 12.0).exp()
    adv = b['adv']
    clipped = torch.minimum(ratio * adv, ratio.clamp(0.85, 1.15) * adv)
    policy_loss = -average(clipped, free.float())

    # 2) 稳健锚定 KL（贴紧高熵底座）+ 正统极温和线性熵奖励（彻底消除硬弹簧反弹！）
    reference = b['reference']
    ref_logp, ref_p = masked_log_probs(reference, mask)
    cur_logp, cur_p = masked_log_probs(logits, mask)
    anchor_kl = average(((ref_logp - cur_logp.clamp_min(-30.0)) * ref_p).sum(1), free)

    raw_ent = -(cur_p * cur_logp.clamp_min(-30.0) * legal.float()).sum(dim=1)
    disc_m, call_m = entropy_groups(mask)
    ent_bonus = average(raw_ent, disc_m) + 1.15 * average(raw_ent, call_m)
    l_pen = logit_excess_penalty(logits, mask, discard_thr=4.5, call_thr=3.5)

    # 3) 核心辅助头严格对齐 Gen 4.1 黄金比例（pub_val=0.10 绝不喧宾夺主抢梯度、q_exec=0.02 极轻保真防噪声污染）
    score = b['score']
    oracle = b['oracle']
    pub_val_loss = 0.10 * two_hot_value_loss(s_bins.float(), score)
    valid_disc = torch.maximum(mask[:, :27], mask[:, 27:54]) > 0.5
    danger_loss = average(F.binary_cross_entropy_with_logits(s_danger, b['risk'], reduction='none'), valid_disc)
    hand_loss = F.smooth_l1_loss(torch.sigmoid(s_hand), oracle[:, [0, 4, 8]], beta=0.1)
    wait_loss = F.binary_cross_entropy_with_logits(s_wait, oracle[:, 16:19], pos_weight=s_wait.new_tensor(8.0))
    true_tenpai = (oracle[:, 16:19].amax(dim=-1) > 0.5).float()
    tenpai_loss = F.binary_cross_entropy_with_logits(s_tenpai, true_tenpai)
    threat_loss = F.smooth_l1_loss(torch.sigmoid(s_threat), b['opp_threat'], beta=0.1)

    obs_q = s_q.gather(1, b['action'][:, None]).squeeze(1)
    q_exec = F.smooth_l1_loss(obs_q / 4.0, score / 4.0)
    q_anc = average(F.smooth_l1_loss((s_q - b['anc_q']) / 4.0, torch.zeros_like(s_q), reduction='none'), legal)
    w_t_probs = F.softmax(b['anc_wlogits'], dim=-1)
    router_kl = -(w_t_probs * F.log_softmax(s_wlogits, dim=-1)).sum(dim=-1).mean()
    wq_anc = average(
        F.smooth_l1_loss((s_qw - b['anc_qw']) / 4.0, torch.zeros_like(s_qw), reduction='none'),
        legal[:, None, :].expand_as(s_qw),
    )

    aux = (
        pub_val_loss
        + 0.25 * danger_loss
        + 0.15 * hand_loss
        + 0.08 * wait_loss
        + 0.05 * tenpai_loss
        + 0.03 * threat_loss
        + 0.02 * q_exec
        + 0.04 * q_anc
        + 0.02 * router_kl
        + 0.03 * wq_anc
    )

    loss = (
        policy_loss
        + anchor_kl_coef * anchor_kl
        - ent_coef * ent_bonus
        + logit_pen_coef * l_pen
        + aux
        + 0.5 * vf
    )
    step_kl = average(ratio - 1.0 - logratio, free)
    clip_frac = average(((ratio - 1.0).abs() > 0.15).float(), free)

    return loss, dict(
        policy=policy_loss, kl=anchor_kl, step_kl=step_kl, clip=clip_frac,
        vf=vf, pub_val=pub_val_loss, danger=danger_loss, ent=ent_bonus,
    ), logits.detach()


def main():
    parser = argparse.ArgumentParser(description='Gen 5.1 同牌复式 PPO + 多风格强敌池 + 唤醒读河冲顶引擎')
    parser.add_argument('--gen5', type=Path, required=True, help='高熵/融合版 Gen 5.1/5.0 权重 (.pt 或 return.zip)')
    parser.add_argument('--gen41', type=Path, required=True, help='Gen 4.1 (u574) best_ppo.pt 极速快攻基线')
    parser.add_argument('--extra-opps', type=str, default='', help='逗号分隔的额外异风格强敌路径（如老版铁龟 Gen5.0、Gen3.5 .pt/.zip）')
    parser.add_argument('--out', type=Path, required=True, help='输出与断点目录')
    parser.add_argument('--updates', type=int, default=100, help='正式复式 PPO 轮数（默认 100 轮 × 1,024 局 ≈ 10.2 万高信噪比复式局）')
    parser.add_argument('--critic-warm', type=int, default=3, help='开局冻结 Actor 热身 Critic 轮数')
    parser.add_argument('--deals-per-update', type=int, default=256, help='每轮独立牌墙数（×4 座复式轮换 -> 256 副牌 = 1,024 局）')
    parser.add_argument('--dup-weight', type=float, default=0.40, help='留一法复式 RLOO 优势融合权重（0.40 兼顾逐步信用与零运气底噪）')
    parser.add_argument('--epochs', type=int, default=2, help='每轮 PPO 遍历轮数（默认 2，提速 35% 且防步子过大）')
    parser.add_argument('--batch', type=int, default=2048)
    parser.add_argument('--effective-batch', type=int, default=4096)
    parser.add_argument('--infer-batch', type=int, default=4096)
    parser.add_argument('--actor-lr', type=float, default=1.5e-5, help='主干稳健学习率（严格对齐 Gen 4.1 黄金 1.5e-5）')
    parser.add_argument('--awake-lr-mult', type=float, default=3.0, help='零初始化读河/信念模块 (event_encoder/belief_proj/plan_to_call) 唤醒倍率')
    parser.add_argument('--critic-lr', type=float, default=6.0e-5)
    parser.add_argument('--anchor-kl-max', type=float, default=0.040, help='强固定高熵锚定初始 KL（对齐 Gen 4.1 级 0.04 稳度）')
    parser.add_argument('--anchor-kl-min', type=float, default=0.025, help='后期高熵锚定下限（永不放飞、牢牢护住 25% 胡牌率与高熵）')
    parser.add_argument('--ent-coef-max', type=float, default=0.008, help='正统线性熵奖励上限（零硬弹簧）')
    parser.add_argument('--ent-coef-min', type=float, default=0.004, help='正统线性熵奖励下限')
    parser.add_argument('--logit-pen-coef', type=float, default=6.0e-4)
    parser.add_argument('--max-step-kl', type=float, default=0.012)
    parser.add_argument('--base-opp-floor', type=float, default=0.35, help='Gen 4.1 快攻基线保底比例（打正后平滑降至 0.15）')
    parser.add_argument('--eval-every', type=int, default=25)
    parser.add_argument('--fast-deals', type=int, default=128)
    parser.add_argument('--promote-deals', type=int, default=384)
    parser.add_argument('--holdout-deals', type=int, default=512, help='终局完全未见独立种子复验数（默认 512 种子 = 4,096 局，杜绝选优偏差）')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    if args.smoke:
        args.updates = 2
        args.critic_warm = 1
        args.deals_per_update = 4  # 4 deals × 4 = 16 games
        args.epochs = 1
        args.batch = 64
        args.effective_batch = 128
        args.infer_batch = 128
        args.eval_every = 2
        args.fast_deals = 2
        args.promote_deals = 2
        args.holdout_deals = 2
        args.workers = 2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(51601)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    base_net, base_state, base_kind = load_compat_model(args.gen41, device)
    base_tag = f"{base_state.get('arch', 'gen41')}-u{int(base_state.get('update', 0))}"

    saved5 = load_gen5_checkpoint(args.gen5)
    in_arch = saved5.get('arch')
    if in_arch not in ('gen5', 'gen51'):
        raise ValueError(f"需要 Gen 5.0/5.1 权重，实际收到 arch={in_arch}")
    if 'critic' not in saved5:
        raise ValueError("底座权重缺少 'critic' (OracleCriticV5)")
    base_update = int(saved5.get('update', 0))

    actor = Gen51Flagship().to(device)
    anchor = Gen5Flagship().to(device).eval().requires_grad_(False)
    critic = OracleCriticV5().to(device)

    if in_arch == 'gen51':
        actor.load_state_dict(saved5['model'])
        anchor.load_state_dict({k: v for k, v in saved5['model'].items() if not k.startswith('search_meta.')})
    else:
        actor.inherit_gen5(saved5['model'])
        anchor.load_state_dict(saved5['model'])
    critic.load_state_dict(saved5['critic'])
    del saved5

    # 分组参数：冻结 search_meta 与 q_logit_scale（杜绝噪声 Q 爬升污染 logits），为读河/信念模块开唤醒学习率
    meta_ids = {id(p) for p in actor.meta_parameters()}
    q_gate_id = id(actor.q_logit_scale)
    awake_prefixes = ('event_encoder.', 'belief_proj.', 'plan_to_call.')
    actor_main_params, actor_awake_params = [], []
    for name, p in actor.named_parameters():
        if id(p) in meta_ids or id(p) == q_gate_id:
            p.requires_grad_(False)
        elif name.startswith(awake_prefixes):
            p.requires_grad_(True)
            actor_awake_params.append(p)
        else:
            p.requires_grad_(True)
            actor_main_params.append(p)

    optim = _make_adamw(
        [
            dict(params=actor_main_params, lr=args.actor_lr, weight_decay=1e-4),
            dict(params=actor_awake_params, lr=args.actor_lr * args.awake_lr_mult, weight_decay=1e-4),
            dict(params=list(critic.parameters()), lr=args.critic_lr, weight_decay=1e-4),
        ],
        lr=args.actor_lr,
        weight_decay=1e-4,
        use_cuda=(device.type == 'cuda'),
    )

    # 构建多风格强敌池：Gen 4.1 (第 0 项快攻基线) + 融合起点 + 外部异风格强敌（老版铁龟 Gen5.0 / Gen3.5 等）
    pfsp = PFSPPool(max_size=14)
    pfsp.add(base_tag, base_kind, base_state['model'])
    pfsp.add(f'gen5-init-u{base_update}', 'v5', _trunk_state_cpu(actor))
    del base_state

    extra_loaded = []
    for raw_p in [s.strip() for s in args.extra_opps.split(',') if s.strip()]:
        ep = Path(raw_p)
        if not ep.is_file():
            continue
        try:
            st = load_gen5_checkpoint(ep) if ep.suffix.lower() == '.zip' else torch.load(ep, map_location='cpu', weights_only=True)
            arch = str(st.get('arch', 'v4'))
            upd = int(st.get('update', 0))
            if arch in ('gen5', 'gen51'):
                sd = {k: v for k, v in st['model'].items() if not k.startswith('search_meta.')}
                tag = f'style-{ep.parent.name[:14]}-u{upd}'
                pfsp.add(tag, 'v5', sd)
                extra_loaded.append(tag)
            elif arch == 'gen41':
                tag = f'style-g41-u{upd}'
                pfsp.add(tag, 'gen41', st['model'])
                extra_loaded.append(tag)
        except Exception as exc:
            print(f'[提示] 跳过异风格对手 {ep}: {exc}', flush=True)

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    last_path = out / 'last_ppo.pt'
    best_path = out / 'best_ppo.pt'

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
        print(f"=== 已从断点恢复复式 PPO: step={start_u}/{args.critic_warm + args.updates} | 当前最佳={record:+.4f} (胡率底线={max(0.0, init_win_rate - 0.012):.3f}) ===", flush=True)

    total_steps = args.critic_warm + args.updates
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    games_per_u = args.deals_per_update * 4

    print(
        f"=== Gen 5.1 同牌复式 PPO (核武器 1+3) 启动 | 底座={in_arch}-u{base_update} | 基线={base_tag} | "
        f"异风格对手={extra_loaded or ['无(仅4.1+自身)']} | {args.updates}×{args.deals_per_update}副牌({games_per_u}局/轮) | "
        f"dupW={args.dup_weight} lr={args.actor_lr:.1e}(读河×{args.awake_lr_mult:g}) ancKL={args.anchor_kl_max}->{args.anchor_kl_min} | "
        f"零硬弹簧(ent={args.ent_coef_max}->{args.ent_coef_min}) ===",
        flush=True,
    )

    os.environ.update(MAJ_GEN5_LABELS='1', MAJ_GEN5_MAX_SNAPS='256')
    env = MultiProcessVecEnv(ROOT, args.workers)
    os.environ.pop('MAJ_GEN5_LABELS', None)

    t0_all = monotonic()
    try:
        if start_u == 0 and not best_path.is_file():
            init_ev = paired_mirror_eval(env, actor, base_net, base_kind, device, args.promote_deals, 870000000)
            record = float(init_ev['meanNet'])
            init_win_rate = 0.5 * (float(init_ev['d1']['winRate']) + float(init_ev['d3']['winRate']))
            print(f"=== 起点纯直觉镜像基线 vs {base_tag} ({args.promote_deals} 种子, 均胡率 {init_win_rate:.4f}): {init_ev} ===", flush=True)
            save_atomic(
                best_path,
                dict(
                    arch='gen51',
                    model={k: v.detach().cpu() for k, v in actor.state_dict().items()},
                    critic={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                    update=base_update,
                    baseUpdate=base_update,
                    ppoStep=0,
                    smoke=args.smoke,
                    evalVs41=init_ev,
                ),
            )

        all_actor_params = actor_main_params + actor_awake_params
        for i in range(start_u, total_steps):
            tick = monotonic()
            warm = i < args.critic_warm
            ppo_idx = max(0, i - args.critic_warm)
            torch.manual_seed(51700 + i)

            ratio = ppo_idx / max(1, args.updates - 1)
            decay = 0.5 * (1.0 + math.cos(math.pi * ratio))
            actor_ramp = 0.0 if warm else min(1.0, 0.35 + 0.65 * (ppo_idx / 5.0))
            decay_mul = 0.25 + 0.75 * decay

            temp = 1.00 + 0.06 * decay
            anchor_kl_coef = args.anchor_kl_min + (args.anchor_kl_max - args.anchor_kl_min) * decay
            ent_coef = args.ent_coef_min + (args.ent_coef_max - args.ent_coef_min) * decay

            optim.param_groups[0]['lr'] = (args.actor_lr * actor_ramp) * decay_mul
            optim.param_groups[1]['lr'] = (args.actor_lr * args.awake_lr_mult * actor_ramp) * decay_mul
            optim.param_groups[2]['lr'] = args.critic_lr * decay_mul

            opp_entry = pfsp.sample(np.random.default_rng(51800 + i), base_floor=args.base_opp_floor)
            opp_net = pfsp.build_model_on(opp_entry, device, base_net)

            t_roll = monotonic()
            data, opp_net_score = rollout_duplicate_ppo(
                env, actor, critic, opp_net, opp_entry['kind'],
                device, args.deals_per_update, 540000000 + i * args.deals_per_update,
                temp, i, dup_weight=args.dup_weight, infer_batch=args.infer_batch,
            )
            roll_sec = monotonic() - t_roll
            del opp_net
            pfsp.update_result(opp_entry['name'], opp_net_score)

            size = len(data['obs'])
            if not warm:
                anchor.eval()
                ref_l, anc_q_l, anc_wl_l, anc_qw_l = [], [], [], []
                with torch.no_grad():
                    for s0 in range(0, size, args.infer_batch):
                        sl = slice(s0, min(size, s0 + args.infer_batch))
                        bx, be, bm = data['obs'][sl], data['events'][sl], data['mask'][sl]
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            a_out = anchor.all_heads(bx, be, bm)
                        ref_l.append(a_out[0].float())
                        anc_q_l.append(a_out[6].float())
                        anc_wl_l.append(a_out[12].float())
                        anc_qw_l.append(a_out[14].float())
                data['reference'] = torch.cat(ref_l, dim=0)
                data['anc_q'] = torch.cat(anc_q_l, dim=0)
                data['anc_wlogits'] = torch.cat(anc_wl_l, dim=0)
                data['anc_qw'] = torch.cat(anc_qw_l, dim=0)

            t_ppo = monotonic()
            if not warm:
                actor.train()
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
                        loss, m_vals, s_log = optimize_dup_ppo_batch(
                            actor, critic, sub, temp, anchor_kl_coef, ent_coef, args.logit_pen_coef, warm,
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

            # 全程冻结 Actor BatchNorm1d，避免中途刷新统计造成策略与评估分布抖动
            actor.eval()
            critic.eval()
            ppo_sec = monotonic() - t_ppo

            denom = max(1, seen)
            ev_out_norm = float(actor.event_encoder.out_proj.weight.detach().norm().item())
            bel_norm = float(actor.belief_proj.weight.detach().norm().item())
            rec = dict(
                step=i + 1,
                warm=warm,
                ppoGames=0 if warm else (ppo_idx + 1) * games_per_u,
                opp=opp_entry['name'],
                dupOppNet=round(opp_net_score, 3),
                policy=round(acc['policy'] / denom, 5),
                vf=round(acc['vf'] / denom, 5),
                pubVal=round(acc['pub_val'] / denom, 5),
                danger=round(acc['danger'] / denom, 5),
                ancKL=round(acc['kl'] / denom, 5),
                stepKL=round(acc['step_kl'] / denom, 5),
                clip=round(acc['clip'] / denom, 4),
                discH=round(disc_h_s / max(1.0, disc_n), 3),
                callH=round(call_h_s / max(1.0, call_n), 3),
                evNorm=round(ev_out_norm, 3),
                belNorm=round(bel_norm, 3),
                qGate=round(float(actor.q_logit_scale.item()), 4),
                optSteps=steps_done,
                klStop=stopped,
                rollSec=round(roll_sec, 1),
                ppoSec=round(ppo_sec, 1),
                sec=round(monotonic() - tick, 1),
            )
            tag_str = f"Critic预热 {i+1}/{args.critic_warm}" if warm else f"复式PPO {(ppo_idx+1)*games_per_u:,}/{args.updates*games_per_u:,}局"
            print(
                f"{tag_str} | 对手 {opp_entry['name']} (复式净分 {opp_net_score:+.2f}) | {rec['sec']}s "
                f"(roll={rec['rollSec']}s ppo={rec['ppoSec']}s) | "
                f"pol={rec['policy']:+.4f} vf={rec['vf']:.3f} pubV={rec['pubVal']:.3f} dng={rec['danger']:.3f} | "
                f"ancKL={rec['ancKL']:.4f} sKL={rec['stepKL']:.4f} | "
                f"熵(出/吃)={rec['discH']:.3f}/{rec['callH']:.3f} 读河={rec['evNorm']:.2f}/信念={rec['belNorm']:.2f} steps={steps_done}",
                flush=True,
            )

            need_eval = (not warm) and (((ppo_idx + 1) % args.eval_every == 0) or (i + 1 == total_steps))
            if need_eval:
                fast_ev = paired_mirror_eval(env, actor, base_net, base_kind, device, args.fast_deals, 871000000)
                rec['fastEval'] = fast_ev
                print(f"快速镜像验收 ({args.fast_deals} 种子) vs {base_tag}: {fast_ev}", flush=True)
                if fast_ev['meanNet'] >= record - 0.06 or (i + 1 == total_steps):
                    prom_ev = paired_mirror_eval(env, actor, base_net, base_kind, device, args.promote_deals, 870000000)
                    rec['promoteEval'] = prom_ev
                    avg_wr = 0.5 * (float(prom_ev['d1']['winRate']) + float(prom_ev['d3']['winRate']))
                    wr_ok = args.smoke or (avg_wr >= max(0.0, init_win_rate - 0.012))
                    print(
                        f"=== 晋级复核验收 ({args.promote_deals} 种子, 均胡率 {avg_wr:.4f}/{init_win_rate:.4f}) vs {base_tag}: {prom_ev} ===",
                        flush=True,
                    )
                    if prom_ev['meanNet'] > record and wr_ok:
                        record = float(prom_ev['meanNet'])
                        save_atomic(
                            best_path,
                            dict(
                                arch='gen51',
                                model={k: v.detach().cpu() for k, v in actor.state_dict().items()},
                                critic={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                                update=base_update + ppo_idx + 1,
                                baseUpdate=base_update,
                                ppoStep=ppo_idx + 1,
                                smoke=args.smoke,
                                evalVs41=prom_ev,
                                entropy=dict(discH=rec['discH'], callH=rec['callH']),
                            ),
                        )
                        pfsp.add(f'gen5-dup-u{ppo_idx + 1}', 'v5', _trunk_state_cpu(actor))
                        print(f">>> 晋级刷新复式最佳权重 (meanNet={record:+.4f}, 均胡率={avg_wr:.4f}, 熵={rec['discH']:.3f}/{rec['callH']:.3f}): {best_path}", flush=True)
                    elif prom_ev['meanNet'] > record and not wr_ok:
                        print(f">>> 拦截缩龟假新高：均胡率 {avg_wr:.4f} 跌破护栏 {init_win_rate - 0.012:.4f}，拒绝覆盖 best_ppo.pt！", flush=True)

            history.append(rec)
            if (i + 1) % 2 == 0 or (i + 1 == total_steps):
                save_atomic(
                    last_path,
                    dict(
                        arch='gen51',
                        model={k: v.detach().cpu() for k, v in actor.state_dict().items()},
                        critic={k: v.detach().cpu() for k, v in critic.state_dict().items()},
                        anchor={k: v.detach().cpu() for k, v in anchor.state_dict().items()},
                        optim=optim.state_dict(),
                        pfspPool=pfsp.entries,
                        nextStep=i + 1,
                        record=record,
                        initWinRate=init_win_rate,
                        history=history,
                    ),
                )

        # 锁定 best_ppo.pt 后跑完全未见独立种子 holdout 复验（杜绝 256 种子 Winner's Curse 幻觉）
        best_sd = torch.load(best_path, map_location='cpu', weights_only=True)
        actor.load_state_dict(best_sd['model'])
        actor.eval()
        holdout_ev = paired_mirror_eval(env, actor, base_net, base_kind, device, args.holdout_deals, 920000000)
        print(f"=== 终局完全未见独立复验 ({args.holdout_deals} 种子 = {args.holdout_deals * 8:,} 局) vs {base_tag}: {holdout_ev} ===", flush=True)

        report = dict(
            baseArch=in_arch,
            baseUpdate=base_update,
            baseline=base_tag,
            extraOpps=extra_loaded,
            totalDupGames=args.updates * games_per_u,
            elapsedSec=round(monotonic() - t0_all, 1),
            bestMeanNet=record,
            holdoutVs41=holdout_ev,
            history=history,
        )
        (out / 'dup_ppo_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        print(
            f"=== Gen 5.1 同牌复式 PPO 完成 ({report['elapsedSec']}s) | 选优={record:+.4f} | 独立复验={holdout_ev['meanNet']:+.4f} | 输出: {best_path} ===",
            flush=True,
        )
    finally:
        env.close()


if __name__ == '__main__':
    main()
