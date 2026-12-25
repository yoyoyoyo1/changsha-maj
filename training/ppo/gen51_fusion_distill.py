"""Gen 5.1 冠军场景平滑融合蒸馏器（soft_gate_41heavy + 冻结 BN + pub_val 精校 + 256 种子验收）。

核心目标（L4 约 10–15 分钟，无需高方差 PPO）：
1. 完整继承现有高熵 Gen 5.1/5.0 主干权重与 OracleCriticV5，训练期严格冻结全部 BatchNorm1d；
2. 混合采样（50% 学生自博弈 + 50% 学生 vs Gen 4.1 镜像对局，2 鸟、开/关卡摸各半），无幸存者偏差；
3. 按 2,048 局盲测冠军配方 `soft_gate_41heavy` 实时在合法动作零均值 Logit 空间构造双老师融合目标：
   - 高危防守（maxDanger>=0.08 / maxOppTenpai>=0.35 / tailRisk>=0.28）或大胡胚子：w41 = 0.25（75% 护原 5.1）；
   - 安全关卡摸：w41 = 0.80（吸 4.1 快攻与少瞎副露）；
   - 安全开卡摸：w41 = 0.60（均衡提速与大胡）；
   目标策略熵自然收敛在出牌 ~0.52 / 吃碰 ~0.37（略低于原 5.1、明显高于 4.1）；
4. 同步用真实去噪终局分以 0.35 权重精校 `pub_val` 头，用融合 Q 协同对齐 `action_q`，并强锚定读牌感知与 4 隐世界头；
5. 自动跑 256 种子（2,048 局）纯直觉镜像验收 vs Gen 4.1，挑选最佳检查点保存为 `best_fusion.pt`，可直接无缝接力 `gen51_metacog.py` 重标 35 KB 元认知门控头。
"""
import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from time import monotonic
from zipfile import ZipFile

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
    SCORE_SCALE,
    average,
    behavior,
    entropy_groups,
    logit_excess_penalty,
    permute_suit_batch,
)
from gen5_train import forward_any_policy, load_compat_model, paired_mirror_eval
from gen51_model import Gen51Flagship
from ppo_train import masked_log_probs, save_atomic, two_hot_value_loss

ROOT = Path(__file__).resolve().parents[2]


def load_gen5_checkpoint(path: Path) -> dict:
    """支持直接加载 .pt 或从 Gen5.0-return.zip / Gen5.1-return.zip 中提取底座检查点。"""
    p = Path(path)
    if p.suffix.lower() == '.zip':
        with ZipFile(p) as zf:
            names = set(zf.namelist())
            inner = 'best_gen51.pt' if 'best_gen51.pt' in names else 'best_ppo.pt'
            if inner not in names:
                raise FileNotFoundError(f'压缩包缺少 best_gen51.pt / best_ppo.pt: {p}')
            with tempfile.TemporaryDirectory() as td:
                dst = Path(td) / inner
                dst.write_bytes(zf.read(inner))
                return torch.load(dst, map_location='cpu', weights_only=True)
    return torch.load(p, map_location='cpu', weights_only=True)


def cosine_lr(step: int, total: int, base_lr: float, min_lr: float, warmup: int = 2) -> float:
    if warmup > 0 and step < warmup:
        return base_lr * float(step + 1) / float(warmup)
    denom = max(1, total - max(0, warmup))
    progress = min(1.0, max(0.0, float(step - warmup) / float(denom)))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_mixed_roles(n: int, update_idx: int) -> list[list[int]]:
    """50% 学生 4 席自博弈 + 25% 1v3 vs Gen 4.1 + 25% 3v1 vs Gen 4.1。"""
    modes: list[list[int]] = []
    for k in range(n):
        r = (k + update_idx) % 4
        if r < 2:
            modes.append([0, 0, 0, 0])
        elif r == 2:
            seat = (k // 4 + update_idx) % 4
            row = [1, 1, 1, 1]
            row[seat] = 0
            modes.append(row)
        else:
            seat = (k // 4 + update_idx) % 4
            row = [0, 0, 0, 0]
            row[seat] = 1
            modes.append(row)
    return modes


@torch.no_grad()
def rollout_fusion_batch(
    env: MultiProcessVecEnv,
    student: Gen51Flagship,
    teacher41,
    t41_kind: str,
    device: torch.device,
    n_games: int,
    seed: int,
    update_idx: int,
    rollout_temp: float = 1.05,
):
    """并行采样一轮混合对局，保存全部学生决策状态与 Rao-Blackwell 去噪终局净分。"""
    student.eval()
    teacher41.eval()
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    rng = np.random.default_rng(seed)
    modes = build_mixed_roles(n_games, update_idx)
    order = rng.permutation(n_games)
    step = env.reset(
        n_games,
        feature_version=5,
        bird_counts=[2],
        auto_reset=False,
        modes=modes,
        seeds=list(range(seed, seed + n_games)),
        dealers=(order % 4).tolist(),
        kamo_modes=(order % 8 < 4).tolist(),
    )

    games: list[list[tuple[int, int]]] = [[] for _ in range(n_games)]
    finished_scores: list[tuple[int, np.ndarray]] = []
    obs_chunks, ev_chunks, mask_chunks, oracle_chunks = [], [], [], []
    risk_chunks, threat_chunks, act_chunks = [], [], []
    next_sid = 0
    done_cnt = 0

    while len(step.meta):
        x = torch.from_numpy(step.features).to(device)
        ev = torch.from_numpy(step.events).to(device)
        mask = torch.from_numpy(step.masks).to(device)
        acts = torch.empty(len(x), dtype=torch.long, device=device)

        for role in (0, 1):
            rows = np.flatnonzero(step.meta[:, 2] == role)
            if not len(rows):
                continue
            idx = torch.as_tensor(rows, device=device)
            if role == 0:
                with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                    logits, _, _ = student(x[idx], ev[idx], mask[idx])
                _, probs = behavior(logits, mask[idx], rollout_temp)
                picks = torch.multinomial(probs, 1)[:, 0]
                must_hu = mask[idx, 167] > 0.5
                acts[idx] = torch.where(must_hu, torch.full_like(picks, 167), picks)
            else:
                logits, _, _ = forward_any_policy(
                    teacher41, t41_kind, x[idx], ev[idx], mask[idx], use_amp, amp_dtype,
                )
                acts[idx] = logits.argmax(dim=1)

        actions = acts.cpu().numpy()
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
            act_chunks.append(actions[learn_rows].astype(np.int64))
            for r_pos in learn_rows:
                eid = int(meta_np[r_pos, 0])
                seat = int(meta_np[r_pos, 1])
                games[eid].append((seat, next_sid))
                next_sid += 1

        step = env.step(actions)
        for row in step.finished:
            eid = int(row[0])
            # row[11:15] / 1000.0 为 ppoBridge.ts 严格无偏 Rao-Blackwell 去噪终局净分
            finished_scores.append((eid, row[11:15] / 1000.0))
            done_cnt += 1

    if done_cnt != n_games or next_sid == 0:
        raise RuntimeError(f'融合蒸馏采样不完整: done={done_cnt}/{n_games}, samples={next_sid}')

    score_np = np.zeros(next_sid, dtype=np.float32)
    for eid, sc in finished_scores:
        for seat, sid in games[eid]:
            score_np[sid] = float(sc[seat])

    return dict(
        obs=torch.from_numpy(np.concatenate(obs_chunks, axis=0)).to(device),
        events=torch.from_numpy(np.concatenate(ev_chunks, axis=0)).to(device),
        mask=torch.from_numpy(np.concatenate(mask_chunks, axis=0)).to(device),
        oracle=torch.from_numpy(np.concatenate(oracle_chunks, axis=0)).to(device),
        risk=torch.from_numpy(np.concatenate(risk_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        opp_threat=torch.from_numpy(np.concatenate(threat_chunks, axis=0).astype(np.float32, copy=False)).to(device),
        action=torch.from_numpy(np.concatenate(act_chunks, axis=0)).to(device),
        score=torch.from_numpy(score_np).to(device),
    )


@torch.no_grad()
def attach_soft_gate_targets(
    data: dict,
    anchor5: Gen5Flagship,
    teacher41,
    t41_kind: str,
    args,
    infer_batch: int = 2048,
) -> dict:
    """用冻结的原版高熵 5.1 与 Gen 4.1 批量计算冠军 `soft_gate_41heavy` 融合目标与读牌感知锚点。"""
    anchor5.eval()
    teacher41.eval()
    device = data['obs'].device
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    n = len(data['obs'])

    sl_logits_list, sl_q_list = [], []
    sl_danger_list, sl_hand_list, sl_tenpai_list = [], [], []
    sl_wlogits_list, sl_wq_list = [], []
    w41_sum = danger_sum = dahu_sum = free_total = 0.0

    for s0 in range(0, n, infer_batch):
        sl = slice(s0, min(n, s0 + infer_batch))
        bx, be, bm = data['obs'][sl], data['events'][sl], data['mask'][sl]
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            a_out = anchor5.all_heads(bx, be, bm)
        l5 = a_out[0].float()
        h5 = a_out[4].float()
        q5 = a_out[6].float()
        d5_log = a_out[7].float()
        tp5_log = a_out[10].float()
        wl5 = a_out[12].float()
        ww5 = a_out[13].float()
        qw5 = a_out[14].float()

        l4, _, q4 = forward_any_policy(teacher41, t41_kind, bx, be, bm, use_amp, amp_dtype)

        legal = bm > 0.5
        legal_cnt = legal.float().sum(dim=1, keepdim=True).clamp_min(1.0)

        # 1) 高危防守判定（完全对齐 2,048 局冠军实测）
        danger_p = torch.sigmoid(d5_log)
        disc_legal_27 = (bm[:, :27] > 0.5) | (bm[:, 27:54] > 0.5)
        max_danger = torch.where(disc_legal_27, danger_p, torch.zeros_like(danger_p)).amax(dim=1)
        max_opp_tenpai = torch.sigmoid(tp5_log).amax(dim=1)
        tail_risk = ww5[:, 3] + 0.35 * ww5[:, 2]
        is_danger = (max_danger >= args.danger_thr) | (max_opp_tenpai >= args.tenpai_thr) | (tail_risk >= args.tail_thr)

        # 2) 大胡胚子保护（discard ch72 精确大胡向听 + react 大胡跃迁/清一色/七小对胚子）
        kamo = bx[:, 40, 0] > 0.5
        is_discard = bx[:, 37, 0] > 0.5
        ch72 = bx[:, 72, :].float()
        big_vals = torch.where(ch72 > 1e-4, ch72 * 14.0 - 1.0, torch.full_like(ch72, 99.0))
        min_big_disc = big_vals.amin(dim=1)
        dahu_thr = torch.where(kamo, torch.full_like(min_big_disc, 2.05), torch.full_like(min_big_disc, 1.05))
        is_dahu_disc = is_discard & (min_big_disc <= dahu_thr)

        hand_cnt = bx[:, 0:4, :].float().sum(dim=1)
        suit_sums = torch.stack(
            [hand_cnt[:, 0:9].sum(1), hand_cnt[:, 9:18].sum(1), hand_cnt[:, 18:27].sum(1)],
            dim=1,
        )
        max_suit = suit_sums.amax(dim=1)
        pair_cnt = (hand_cnt >= 1.5).float().sum(dim=1) + (hand_cnt >= 3.5).float().sum(dim=1)
        dahu_react_feat = (bx[:, 85, :].amax(dim=1) > 1e-4) | (bx[:, 81, :].amax(dim=1) > 1e-4)
        is_dahu_react = (~is_discard) & (dahu_react_feat | (max_suit >= 9.0) | (pair_cnt >= 5.0))
        is_dahu = is_dahu_disc | is_dahu_react

        # 3) soft_gate_41heavy 平滑门控权重 w41
        w41 = torch.where(
            is_danger | is_dahu,
            torch.full_like(max_danger, args.w41_protect),
            torch.where(
                kamo,
                torch.full_like(max_danger, args.w41_safe_kamo),
                torch.full_like(max_danger, args.w41_safe_nonk),
            ),
        )
        free_s = (bm.sum(1) > 1.5) & (bm[:, 167] < 0.5)
        free_f = free_s.float()
        free_total += float(free_f.sum().item())
        w41_sum += float((w41 * free_f).sum().item())
        danger_sum += float((is_danger.float() * free_f).sum().item())
        dahu_sum += float((is_dahu.float() * free_f).sum().item())

        # 4) 合法动作零均值归一化后在 Logit 空间平滑融合
        l5_f = torch.where(legal, l5, torch.zeros_like(l5))
        l4_f = torch.where(legal, l4, torch.zeros_like(l4))
        m5 = l5_f.sum(dim=1, keepdim=True) / legal_cnt
        m4 = l4_f.sum(dim=1, keepdim=True) / legal_cnt
        w41_col = w41[:, None]
        fused_logits = torch.where(
            legal,
            (1.0 - w41_col) * (l5_f - m5) + w41_col * (l4_f - m4),
            torch.full_like(l5, -1e9),
        )
        fused_q = ((1.0 - w41_col) * q5 + w41_col * q4) if q4 is not None else q5

        sl_logits_list.append(fused_logits)
        sl_q_list.append(fused_q)
        sl_danger_list.append(d5_log)
        sl_hand_list.append(h5)
        sl_tenpai_list.append(tp5_log)
        sl_wlogits_list.append(wl5)
        sl_wq_list.append(qw5)

    data['sl_logits'] = torch.cat(sl_logits_list, dim=0)
    data['sl_q'] = torch.cat(sl_q_list, dim=0)
    data['sl_danger'] = torch.cat(sl_danger_list, dim=0)
    data['sl_hand'] = torch.cat(sl_hand_list, dim=0)
    data['sl_tenpai'] = torch.cat(sl_tenpai_list, dim=0)
    data['sl_wlogits'] = torch.cat(sl_wlogits_list, dim=0)
    data['world_q_target'] = torch.cat(sl_wq_list, dim=0)
    denom = max(1.0, free_total)
    return dict(
        avgW41=round(w41_sum / denom, 3),
        dangerPct=round(danger_sum / denom, 3),
        dahuPct=round(dahu_sum / denom, 3),
    )


def compute_entropy_stats(logits: torch.Tensor, mask: torch.Tensor) -> tuple[float, float, float, float]:
    """返回 (出牌熵和, 出牌局数, 吃碰熵和, 吃碰局数)。"""
    disc_m, call_m = entropy_groups(mask)
    logp, probs = masked_log_probs(logits.float(), mask)
    ent = -(probs * logp.clamp_min(-30.0) * (mask > 0.5).float()).sum(dim=1)
    d_cnt = float(disc_m.float().sum().item())
    c_cnt = float(call_m.float().sum().item())
    d_sum = float((ent * disc_m.float()).sum().item())
    c_sum = float((ent * call_m.float()).sum().item())
    return d_sum, d_cnt, c_sum, c_cnt


def optimize_fusion_step(student: Gen51Flagship, b: dict, temp: float, logit_pen_coef: float):
    """单步融合蒸馏 + pub_val 精校 + 读牌感知头锚定。"""
    x, ev, mask = b['obs'], b['events'], b['mask']
    use_amp = x.device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.autocast(device_type=x.device.type, dtype=amp_dtype, enabled=use_amp):
        out = student.all_heads(x, ev, mask)

    (
        s_logits, s_val, _, s_bins, s_hand, s_wait, s_q, s_danger,
        _, _, s_tenpai, s_threat, s_wlogits, _, s_qw,
    ) = out
    s_logits = s_logits.float()
    legal = mask > 0.5
    free = (mask.sum(1) > 1.5) & (mask[:, 167] < 0.5)

    # 1) 冠军融合策略软 KL 蒸馏
    t_logp, t_probs = masked_log_probs(b['sl_logits'] / temp, mask)
    s_logp, _ = masked_log_probs(s_logits / temp, mask)
    kl_per = torch.where(legal, t_probs * (t_logp - s_logp.clamp_min(-30.0)), torch.zeros_like(t_probs)).sum(dim=1)
    policy_kl = average(kl_per, free) * (temp * temp)

    with torch.no_grad():
        t_top1 = b['sl_logits'].masked_fill(~legal, -1e9).argmax(dim=1)
        s_top1 = s_logits.masked_fill(~legal, -1e9).argmax(dim=1)
        top1_agree = float(average((s_top1 == t_top1).float(), free).item())

    # 2) 用 Rao-Blackwell 去噪终局分将 pub_val 精校至 0.35 权重级别
    score = b['score']
    val_loss = (
        0.35 * two_hot_value_loss(s_bins.float(), score)
        + 0.15 * F.smooth_l1_loss(s_val[:, 0].float() / SCORE_SCALE, score / SCORE_SCALE)
    )

    # 3) action_q 协同更新（真实终局分 + 融合 Q 锚定，防 q_logit_scale 与新策略内耗）
    act = b['action']
    obs_q = s_q.gather(1, act[:, None]).squeeze(1)
    q_exec_loss = F.smooth_l1_loss(obs_q / 4.0, score / 4.0)
    q_blend_loss = average(
        F.smooth_l1_loss((s_q - b['sl_q']) / 4.0, torch.zeros_like(s_q), reduction='none'),
        legal,
    )

    # 4) 读牌感知与 4 隐世界强锚定 + 真实 Oracle 监督（确保防守与读牌能力零退化）
    valid_disc = torch.maximum(mask[:, :27], mask[:, 27:54]) > 0.5
    danger_tgt = 0.55 * torch.sigmoid(b['sl_danger']) + 0.45 * b['risk']
    danger_loss = average(F.binary_cross_entropy_with_logits(s_danger, danger_tgt, reduction='none'), valid_disc)

    oracle = b['oracle']
    hand_tgt = 0.5 * torch.sigmoid(b['sl_hand']) + 0.5 * oracle[:, [0, 4, 8]]
    hand_loss = F.smooth_l1_loss(torch.sigmoid(s_hand), hand_tgt, beta=0.1)
    wait_loss = F.binary_cross_entropy_with_logits(s_wait, oracle[:, 16:19], pos_weight=s_wait.new_tensor(8.0))
    true_tenpai = (oracle[:, 16:19].amax(dim=-1) > 0.5).float()
    tenpai_tgt = 0.5 * torch.sigmoid(b['sl_tenpai']) + 0.5 * true_tenpai
    tenpai_loss = F.binary_cross_entropy_with_logits(s_tenpai, tenpai_tgt)
    threat_loss = F.smooth_l1_loss(torch.sigmoid(s_threat), b['opp_threat'], beta=0.1)

    w_t_probs = F.softmax(b['sl_wlogits'], dim=-1)
    router_kl = -(w_t_probs * F.log_softmax(s_wlogits, dim=-1)).sum(dim=-1).mean()
    wq_loss = average(
        F.smooth_l1_loss((s_qw - b['world_q_target']) / 4.0, torch.zeros_like(s_qw), reduction='none'),
        legal[:, None, :].expand_as(s_qw),
    )

    l_pen = logit_excess_penalty(s_logits, mask, discard_thr=4.2, call_thr=3.2)

    loss = (
        1.50 * policy_kl
        + val_loss
        + 0.12 * q_exec_loss
        + 0.15 * q_blend_loss
        + 0.30 * danger_loss
        + 0.20 * hand_loss
        + 0.08 * wait_loss
        + 0.12 * tenpai_loss
        + 0.08 * threat_loss
        + 0.05 * router_kl
        + 0.05 * wq_loss
        + logit_pen_coef * l_pen
    )
    return loss, dict(
        kl=float(policy_kl.item()),
        val=float(val_loss.item()),
        q=float((q_exec_loss + q_blend_loss).item()),
        danger=float(danger_loss.item()),
        top1=top1_agree,
    ), s_logits.detach()


def main():
    parser = argparse.ArgumentParser(description='Gen 5.1 soft_gate_41heavy 冠军场景融合蒸馏 + pub_val 精校')
    parser.add_argument('--gen5', type=Path, required=True, help='高熵 Gen 5.1/5.0 权重 (.pt 或 return.zip)')
    parser.add_argument('--gen41', type=Path, required=True, help='Gen 4.1 (u574) best_ppo.pt')
    parser.add_argument('--out', type=Path, required=True, help='输出目录')
    parser.add_argument('--updates', type=int, default=28, help='总蒸馏轮数（默认 28 轮）')
    parser.add_argument('--games-per-update', type=int, default=640, help='每轮混合采样局数（默认 640 局 -> 28 轮共 17,920 局）')
    parser.add_argument('--epochs', type=int, default=2, help='每轮遍历微批轮数')
    parser.add_argument('--batch', type=int, default=1024, help='训练微批大小')
    parser.add_argument('--infer-batch', type=int, default=2048, help='老师推理微批大小')
    parser.add_argument('--lr', type=float, default=1.5e-4, help='初始学习率')
    parser.add_argument('--min-lr', type=float, default=2.0e-5, help='余弦最低学习率')
    parser.add_argument('--temp', type=float, default=1.05, help='KL 蒸馏温度（默认 1.05，兼顾果断与保熵）')
    parser.add_argument('--rollout-temp', type=float, default=1.05, help='采样温度')
    parser.add_argument('--logit-pen-coef', type=float, default=1.0e-3, help='温和 Logit 超限惩罚系数')
    parser.add_argument('--w41-safe-nonk', type=float, default=0.80, help='安全关卡摸 4.1 融合权重（冠军配方 0.80）')
    parser.add_argument('--w41-safe-kamo', type=float, default=0.60, help='安全开卡摸 4.1 融合权重（冠军配方 0.60）')
    parser.add_argument('--w41-protect', type=float, default=0.25, help='高危防守/大胡胚子 4.1 权重（冠军配方 0.25 -> 75% 护 5.1）')
    parser.add_argument('--danger-thr', type=float, default=0.08)
    parser.add_argument('--tenpai-thr', type=float, default=0.35)
    parser.add_argument('--tail-thr', type=float, default=0.28)
    parser.add_argument('--eval-every', type=int, default=7, help='每隔多少轮跑一次 256 种子镜像验收 vs Gen 4.1')
    parser.add_argument('--eval-deals', type=int, default=256, help='镜像验收独立牌墙种子数（256 种子 = 2,048 局）')
    parser.add_argument('--workers', type=int, default=6, help='Node 模拟进程数')
    parser.add_argument('--smoke', action='store_true', help='快速端到端冒烟测试')
    args = parser.parse_args()

    if args.smoke:
        args.updates = 2
        args.games_per_update = 16
        args.epochs = 1
        args.batch = 64
        args.infer_batch = 128
        args.eval_every = 2
        args.eval_deals = 4
        args.workers = 2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(51201)
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    saved5 = load_gen5_checkpoint(args.gen5)
    in_arch = saved5.get('arch')
    if in_arch not in ('gen5', 'gen51'):
        raise ValueError(f"需要 Gen 5.0/5.1 权重，实际收到 arch={in_arch}")
    if 'critic' not in saved5:
        raise ValueError("底座权重缺少 'critic' (OracleCriticV5)，无法无缝接力 gen51_metacog.py")
    base_update = int(saved5.get('update', 0))
    critic_state = saved5['critic']

    student = Gen51Flagship().to(device)
    anchor5 = Gen5Flagship().to(device).eval().requires_grad_(False)
    if in_arch == 'gen51':
        student.load_state_dict(saved5['model'])
        trunk_sd = {k: v for k, v in saved5['model'].items() if not k.startswith('search_meta.')}
        anchor5.load_state_dict(trunk_sd)
    else:
        student.inherit_gen5(saved5['model'])
        anchor5.load_state_dict(saved5['model'])
    del saved5

    # 冻结 search_meta（留待蒸馏完后由 gen51_metacog.py 干净重标）
    meta_ids = {id(p) for p in student.meta_parameters()}
    trunk_params = [p for p in student.parameters() if id(p) not in meta_ids]
    for p in student.parameters():
        p.requires_grad_(id(p) not in meta_ids)

    teacher41, t41_state, t41_kind = load_compat_model(args.gen41, device)
    t41_tag = f"{t41_state.get('arch', 'gen41')}-u{int(t41_state.get('update', 0))}"
    del t41_state

    optim = torch.optim.AdamW(trunk_params, lr=args.lr, weight_decay=1e-4)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    print(
        f"=== Gen 5.1 冠军融合蒸馏 (soft_gate_41heavy) 启动 | 底座={in_arch}-u{base_update} | "
        f"快攻老师={t41_tag} | 轮次={args.updates}×{args.games_per_update}局 | "
        f"w41(关卡/开卡/保护)={args.w41_safe_nonk}/{args.w41_safe_kamo}/{args.w41_protect} | T={args.temp} ===",
        flush=True,
    )

    os.environ.update(MAJ_GEN5_LABELS='1', MAJ_GEN5_MAX_SNAPS='256')
    env = MultiProcessVecEnv(ROOT, args.workers)
    os.environ.pop('MAJ_GEN5_LABELS', None)

    history = []
    best_net = -float('inf')
    best_update = 0
    best_eval = None
    best_path = out / 'best_fusion.pt'
    t0 = monotonic()

    try:
        for u in range(1, args.updates + 1):
            tick = monotonic()
            lr_now = cosine_lr(u - 1, args.updates, args.lr, args.min_lr, warmup=0 if args.smoke else 2)
            for pg in optim.param_groups:
                pg['lr'] = lr_now

            t_r = monotonic()
            data = rollout_fusion_batch(
                env, student, teacher41, t41_kind, device,
                n_games=args.games_per_update,
                seed=520000000 + u * args.games_per_update,
                update_idx=u,
                rollout_temp=args.rollout_temp,
            )
            roll_sec = monotonic() - t_r

            t_t = monotonic()
            route_info = attach_soft_gate_targets(
                data, anchor5, teacher41, t41_kind, args, infer_batch=args.infer_batch,
            )
            tgt_sec = monotonic() - t_t

            t_o = monotonic()
            student.train()
            # 铁律：全程冻结所有 BatchNorm1d 统计量，杜绝分布漂移炸毁直觉
            for _m in student.modules():
                if isinstance(_m, torch.nn.BatchNorm1d):
                    _m.eval()

            n_samples = len(data['obs'])
            kl_s = val_s = q_s = d_s = top1_s = 0.0
            disc_h_s = disc_n = call_h_s = call_n = 0.0
            mb_cnt = 0

            for _ in range(args.epochs):
                perm = torch.randperm(n_samples, device=device)
                for s0 in range(0, n_samples, args.batch):
                    idx = perm[s0:s0 + args.batch]
                    sub = {k: v[idx] for k, v in data.items() if torch.is_tensor(v) and len(v) == n_samples}
                    perm_i = int(torch.randint(0, 6, (1,)).item())
                    sub = permute_suit_batch(sub, perm_i)
                    optim.zero_grad(set_to_none=True)
                    loss, m_step, s_log = optimize_fusion_step(student, sub, args.temp, args.logit_pen_coef)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trunk_params, 0.7, error_if_nonfinite=True)
                    optim.step()
                    with torch.no_grad():
                        student.q_logit_scale.clamp_(0.0, 0.80)
                        dh, dn, ch, cn = compute_entropy_stats(s_log, sub['mask'])
                        disc_h_s += dh
                        disc_n += dn
                        call_h_s += ch
                        call_n += cn
                    kl_s += m_step['kl']
                    val_s += m_step['val']
                    q_s += m_step['q']
                    d_s += m_step['danger']
                    top1_s += m_step['top1']
                    mb_cnt += 1

            student.eval()
            opt_sec = monotonic() - t_o

            rec = dict(
                update=u,
                games=u * args.games_per_update,
                samples=n_samples,
                lr=round(lr_now, 6),
                policyKL=round(kl_s / max(1, mb_cnt), 5),
                top1Agree=round(top1_s / max(1, mb_cnt), 4),
                valLoss=round(val_s / max(1, mb_cnt), 5),
                qLoss=round(q_s / max(1, mb_cnt), 5),
                dangerLoss=round(d_s / max(1, mb_cnt), 5),
                discH=round(disc_h_s / max(1.0, disc_n), 4),
                callH=round(call_h_s / max(1.0, call_n), 4),
                qGate=round(float(student.q_logit_scale.item()), 4),
                route=route_info,
                sec=round(monotonic() - tick, 1),
            )
            print(
                f"融合 [{u:02d}/{args.updates}] | {rec['games']:,} 局 | lr={lr_now:.2e} | "
                f"KL={rec['policyKL']:.4f} top1一致={rec['top1Agree']:.2%} val={rec['valLoss']:.4f} | "
                f"熵(出/吃)={rec['discH']:.3f}/{rec['callH']:.3f} | w41={route_info['avgW41']:.2f} | "
                f"roll={roll_sec:.1f}s tgt={tgt_sec:.1f}s opt={opt_sec:.1f}s",
                flush=True,
            )

            need_eval = (u % args.eval_every == 0) or (u == args.updates)
            if need_eval:
                ev = paired_mirror_eval(
                    env, student, teacher41, t41_kind, device,
                    deals=args.eval_deals, first_seed=975000000,
                )
                rec['evalVs41'] = ev
                print(
                    f"=== 融合验收 [{u:02d}/{args.updates}] vs {t41_tag} ({args.eval_deals} 种子): {ev} ===",
                    flush=True,
                )
                if ev['meanNet'] > best_net or not best_path.is_file():
                    best_net = float(ev['meanNet'])
                    best_update = u
                    best_eval = ev
                    save_atomic(
                        best_path,
                        dict(
                            arch='gen51',
                            model={k: v.detach().cpu() for k, v in student.state_dict().items()},
                            critic=critic_state,
                            update=base_update + u,
                            baseUpdate=base_update,
                            fusionUpdate=u,
                            smoke=args.smoke,
                            fusionConfig=dict(
                                w41SafeNonk=args.w41_safe_nonk,
                                w41SafeKamo=args.w41_safe_kamo,
                                w41Protect=args.w41_protect,
                                temp=args.temp,
                                teacher41=t41_tag,
                            ),
                            evalVs41=ev,
                            entropy=dict(discH=rec['discH'], callH=rec['callH']),
                        ),
                    )
                    print(f">>> 刷新最佳融合主干 (meanNet={best_net:+.4f}, discH={rec['discH']:.3f}, callH={rec['callH']:.3f}): {best_path}", flush=True)
            history.append(rec)

        report = dict(
            baseArch=in_arch,
            baseUpdate=base_update,
            teacher41=t41_tag,
            totalGames=args.updates * args.games_per_update,
            elapsedSec=round(monotonic() - t0, 1),
            bestUpdate=best_update,
            bestMeanNet=best_net,
            bestEval=best_eval,
            history=history,
        )
        (out / 'fusion_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        print(
            f"=== Gen 5.1 冠军融合蒸馏完成 ({report['elapsedSec']}s) | 最佳轮次 {best_update} | "
            f"纯直觉 vs {t41_tag}: {best_net:+.4f} | 输出: {best_path} ===",
            flush=True,
        )
    finally:
        env.close()


if __name__ == '__main__':
    main()
