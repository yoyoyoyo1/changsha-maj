"""Gen 5.1 纯净去内耗 PPO 续训器（零 1 圈短视上帝 + 轻辅助解绑 + 甜点熵地板 + 动态 PFSP）。

专为高熵/融合版 Gen 5.1 冲顶设计（L4 跑 10 万局约 45–55 分钟，支持断点无缝续训）：
1. 彻底关闭 1 圈短视 OracleTeacher 与 128 世界边际化蒸馏：不再拽怂、速度翻倍、纯靠整局去噪真分 + OracleCriticV5 GAE-PPO 驱动长线攻防权衡；
2. 解绑 13 头梯度内耗：保留 pub_val(0.30) / danger(0.20) / hand(0.15) / wait(0.08) / tenpai+threat 核心头，其余隐世界与 Q 仅轻锚定防漂移、彻底取消 opp/plan 杂波反传；
3. 取消吃碰 1.25× 倾斜加权，采用 `discard_floor=0.235 / call_floor=0.455 / ref_margin=0.72` 温和兜底，让策略熵自然收在略高于 Gen 4.1 的甜点区间；
4. 复用 PFSP 动态快攻保底池（未赢 4.1 前 40% 保底，打正后平滑降至 15% 防特攻），训练微步全程冻结 Actor BatchNorm1d，每 5 轮温和 EMA 刷新；
5. 自动保留全局最高 256 种子镜像分检查点 `best_ppo.pt`（含 OracleCriticV5），完成后直接无缝接力 `gen51_metacog.py` 重标 35 KB 元认知门控头。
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
    entropy_loss_with_floor,
    logit_excess_penalty,
)
from gen5_train import (
    PFSPPool,
    _make_adamw,
    load_compat_model,
    paired_mirror_eval,
    refresh_actor_bn_stats,
    rollout_stage1_ppo,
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


def optimize_pure_ppo_batch(
    actor: Gen51Flagship,
    critic: OracleCriticV5,
    b: dict,
    temperature: float,
    anchor_kl_coef: float,
    ent_coef: float,
    logit_pen_coef: float,
    discard_floor: float,
    call_floor: float,
    ref_margin: float,
    warm: bool,
):
    """纯净去内耗 PPO 联合损失：零 1 圈上帝蒸馏、核心 4 头对齐 4.1 比例、甜点熵地板。"""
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
            pub_val=zero, danger=zero, ent=zero, l_pen=zero,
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

    # 1) 纯净 GAE-PPO 策略损失（取消吃碰 1.25× 倾斜加权）
    logp, _ = behavior(logits, mask, temperature)
    logratio = logp.gather(1, b['action'][:, None]).squeeze(1) - b['logp']
    ratio = logratio.clamp(-12.0, 12.0).exp()
    adv = b['adv']
    clipped = torch.minimum(ratio * adv, ratio.clamp(0.80, 1.20) * adv)
    policy_loss = -average(clipped, free.float())

    # 2) 温和锚点 KL + 甜点熵地板（允许熵向 4.1 收紧但兜底高于 4.1）
    reference = b['reference']
    ref_logp, ref_p = masked_log_probs(reference, mask)
    cur_logp, _ = masked_log_probs(logits, mask)
    anchor_kl = average(((ref_logp - cur_logp.clamp_min(-30.0)) * ref_p).sum(1), free)

    ent_loss, _ = entropy_loss_with_floor(
        logits, mask, reference, soften=1.0,
        discard_floor=discard_floor, call_floor=call_floor, ref_margin=ref_margin,
    )
    l_pen = logit_excess_penalty(logits, mask, discard_thr=4.4, call_thr=3.4)

    # 3) 精简核心辅助头（对齐 Gen 4.1 比例：pub_val=0.30, hand=0.15, wait=0.08, danger=0.20）
    score = b['score']
    oracle = b['oracle']
    pub_val_loss = (
        0.30 * two_hot_value_loss(s_bins.float(), score)
        + 0.10 * F.smooth_l1_loss(s_val[:, 0].float() / SCORE_SCALE, score / SCORE_SCALE)
    )
    valid_disc = torch.maximum(mask[:, :27], mask[:, 27:54]) > 0.5
    danger_loss = average(F.binary_cross_entropy_with_logits(s_danger, b['risk'], reduction='none'), valid_disc)
    hand_loss = F.smooth_l1_loss(torch.sigmoid(s_hand), oracle[:, [0, 4, 8]], beta=0.1)
    wait_loss = F.binary_cross_entropy_with_logits(s_wait, oracle[:, 16:19], pos_weight=s_wait.new_tensor(8.0))
    true_tenpai = (oracle[:, 16:19].amax(dim=-1) > 0.5).float()
    tenpai_loss = F.binary_cross_entropy_with_logits(s_tenpai, true_tenpai)
    threat_loss = F.smooth_l1_loss(torch.sigmoid(s_threat), b['opp_threat'], beta=0.1)

    # 4) Q 与 4 隐世界仅极轻保真，绝不绑架主干梯度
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
        + 0.20 * danger_loss
        + 0.15 * hand_loss
        + 0.08 * wait_loss
        + 0.08 * tenpai_loss
        + 0.05 * threat_loss
        + 0.06 * q_exec
        + 0.04 * q_anc
        + 0.02 * router_kl
        + 0.03 * wq_anc
    )

    loss = (
        policy_loss
        + anchor_kl_coef * anchor_kl
        + ent_coef * ent_loss
        + logit_pen_coef * l_pen
        + aux
        + 0.5 * vf
    )
    step_kl = average(ratio - 1.0 - logratio, free)
    clip_frac = average(((ratio - 1.0).abs() > 0.20).float(), free)

    return loss, dict(
        policy=policy_loss, kl=anchor_kl, step_kl=step_kl, clip=clip_frac,
        vf=vf, pub_val=pub_val_loss, danger=danger_loss, ent=ent_loss, l_pen=l_pen,
    ), logits.detach()


def main():
    parser = argparse.ArgumentParser(description='Gen 5.1 纯净去内耗 PPO 续训器（零 1 圈短视上帝）')
    parser.add_argument('--gen5', type=Path, required=True, help='融合版/高熵版 Gen 5.1/5.0 权重 (.pt 或 return.zip)')
    parser.add_argument('--gen41', type=Path, required=True, help='Gen 4.1 (u574) best_ppo.pt 基线与 PFSP 快攻锚')
    parser.add_argument('--out', type=Path, required=True, help='输出与断点目录')
    parser.add_argument('--updates', type=int, default=100, help='正式 PPO 轮数（每轮 1,000 局 -> 10 万局）')
    parser.add_argument('--critic-warm', type=int, default=3, help='开局冻结 Actor 只热身 Critic 的轮数')
    parser.add_argument('--envs', type=int, default=1000, help='每轮采集局数')
    parser.add_argument('--epochs', type=int, default=3, help='每轮 PPO 遍历轮数')
    parser.add_argument('--batch', type=int, default=2048, help='微批大小')
    parser.add_argument('--effective-batch', type=int, default=4096, help='梯度累积有效批大小')
    parser.add_argument('--infer-batch', type=int, default=4096, help='推理批大小')
    parser.add_argument('--actor-lr', type=float, default=4.5e-5, help='Actor 学习率（热启精调宜稳）')
    parser.add_argument('--critic-lr', type=float, default=2.0e-4, help='Critic 学习率')
    parser.add_argument('--anchor-kl-max', type=float, default=0.010, help='前期锚点 KL 系数')
    parser.add_argument('--anchor-kl-min', type=float, default=0.002, help='后期锚点 KL 系数')
    parser.add_argument('--ent-coef', type=float, default=0.05, help='甜点熵地板损失权重')
    parser.add_argument('--discard-floor', type=float, default=0.235, help='出牌归一化熵底线（略高于 4.1 的 0.229）')
    parser.add_argument('--call-floor', type=float, default=0.455, help='吃碰归一化熵底线（略高于 4.1 的 0.437）')
    parser.add_argument('--ref-margin', type=float, default=0.72, help='允许单局面相对参考降熵的宽容系数')
    parser.add_argument('--logit-pen-coef', type=float, default=8.0e-4)
    parser.add_argument('--max-step-kl', type=float, default=0.015, help='单步 KL 早停红线')
    parser.add_argument('--base-opp-floor', type=float, default=0.40, help='快攻基线保底比例（打正后自动衰减到 0.15）')
    parser.add_argument('--eval-every', type=int, default=10, help='每隔多少轮做快速镜像验收')
    parser.add_argument('--fast-deals', type=int, default=128, help='快速镜像验收种子数（1,024 局）')
    parser.add_argument('--promote-deals', type=int, default=256, help='晋级复核种子数（2,048 局）')
    parser.add_argument('--workers', type=int, default=8, help='Node 模拟进程数')
    parser.add_argument('--resume', action='store_true', help='若输出目录存在 last_ppo.pt 则自动断点续训')
    parser.add_argument('--smoke', action='store_true', help='快速端到端冒烟验证')
    args = parser.parse_args()

    if args.smoke:
        args.updates = 2
        args.critic_warm = 1
        args.envs = 16
        args.epochs = 1
        args.batch = 64
        args.effective_batch = 128
        args.infer_batch = 128
        args.eval_every = 2
        args.fast_deals = 2
        args.promote_deals = 2
        args.workers = 2

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(51301)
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

    # 冻结 search_meta，只训主干与 Critic
    meta_ids = {id(p) for p in actor.meta_parameters()}
    q_gate_id = id(actor.q_logit_scale)
    actor_main_params, actor_gate_params = [], []
    for p in actor.parameters():
        if id(p) in meta_ids:
            p.requires_grad_(False)
        elif id(p) == q_gate_id:
            p.requires_grad_(True)
            actor_gate_params.append(p)
        else:
            p.requires_grad_(True)
            actor_main_params.append(p)

    optim = _make_adamw(
        [
            dict(params=actor_main_params, lr=args.actor_lr, weight_decay=1e-4),
            dict(params=actor_gate_params, lr=args.actor_lr * 3.0, weight_decay=0.0),
            dict(params=list(critic.parameters()), lr=args.critic_lr, weight_decay=1e-4),
        ],
        lr=args.actor_lr,
        weight_decay=1e-4,
        use_cuda=(device.type == 'cuda'),
    )

    pfsp = PFSPPool(max_size=12)
    pfsp.add(base_tag, base_kind, base_state['model'])
    pfsp.add(f'gen5-init-u{base_update}', 'v5', _trunk_state_cpu(actor))
    del base_state

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    last_path = out / 'last_ppo.pt'
    best_path = out / 'best_ppo.pt'

    start_u = 0
    record = -float('inf')
    anchor_version = 0
    history = []

    if args.resume and last_path.is_file():
        ckpt = torch.load(last_path, map_location='cpu', weights_only=False)
        actor.load_state_dict(ckpt['model'])
        critic.load_state_dict(ckpt['critic'])
        anchor.load_state_dict(ckpt['anchor'])
        optim.load_state_dict(ckpt['optim'])
        start_u = int(ckpt.get('nextStep', 0))
        record = float(ckpt.get('record', -float('inf')))
        anchor_version = int(ckpt.get('anchorVersion', 0))
        history = list(ckpt.get('history', []))
        if ckpt.get('pfspPool'):
            pfsp.entries = ckpt['pfspPool']
        print(f"=== 已从断点恢复纯净 PPO: step={start_u}/{args.critic_warm + args.updates} | 当前最佳={record:+.4f} ===", flush=True)

    total_steps = args.critic_warm + args.updates
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    print(
        f"=== Gen 5.1 纯净去内耗 PPO 启动 | 底座={in_arch}-u{base_update} | 基线={base_tag} | "
        f"热身={args.critic_warm} + PPO={args.updates} 轮 (×{args.envs:,}局) | 零1圈上帝 | "
        f"熵地板(出/吃)={args.discard_floor}/{args.call_floor} refMargin={args.ref_margin} | 快攻保底={int(args.base_opp_floor*100)}% ===",
        flush=True,
    )

    os.environ.update(MAJ_GEN5_LABELS='1', MAJ_GEN5_MAX_SNAPS='256')
    env = MultiProcessVecEnv(ROOT, args.workers)
    os.environ.pop('MAJ_GEN5_LABELS', None)

    t0_all = monotonic()
    try:
        # 第 0 步先测一次起点 256 种子镜像基线并落盘为初始保底 best_ppo.pt，绝对防止越训越退化
        if start_u == 0 and not best_path.is_file():
            init_ev = paired_mirror_eval(env, actor, base_net, base_kind, device, args.promote_deals, 860000000)
            record = float(init_ev['meanNet'])
            print(f"=== 起点纯直觉镜像基线 vs {base_tag} ({args.promote_deals} 种子): {init_ev} ===", flush=True)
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

        for i in range(start_u, total_steps):
            tick = monotonic()
            warm = i < args.critic_warm
            ppo_idx = max(0, i - args.critic_warm)
            torch.manual_seed(51400 + i)

            ratio = ppo_idx / max(1, args.updates - 1)
            decay = 0.5 * (1.0 + math.cos(math.pi * ratio))
            actor_ramp = 0.0 if warm else min(1.0, 0.35 + 0.65 * (ppo_idx / 6.0))
            decay_mul = 0.20 + 0.80 * decay

            temp = 1.00 + 0.06 * decay
            anchor_kl_coef = args.anchor_kl_min + (args.anchor_kl_max - args.anchor_kl_min) * (decay ** 1.5)

            optim.param_groups[0]['lr'] = (args.actor_lr * actor_ramp) * decay_mul
            optim.param_groups[1]['lr'] = (args.actor_lr * 3.0 * actor_ramp) * decay_mul
            optim.param_groups[2]['lr'] = args.critic_lr * decay_mul

            opp_entry = pfsp.sample(np.random.default_rng(51500 + i), base_floor=args.base_opp_floor)
            opp_net = pfsp.build_model_on(opp_entry, device, base_net)

            t_roll = monotonic()
            data, opp_net_score = rollout_stage1_ppo(
                env, actor, critic, opp_net, opp_entry['kind'],
                device, args.envs, 530000000 + i * args.envs, temp, i,
                infer_batch=args.infer_batch,
            )
            roll_sec = monotonic() - t_roll
            del opp_net
            pfsp.update_result(opp_entry['name'], opp_net_score)

            # 单次大批算出 anchor 参考 logits / Q / 隐世界目标（零重复前向）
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
                # PPO 微步严格冻结 Actor BatchNorm1d，保证零假 KL 早停、零分布崩塌
                for _m in actor.modules():
                    if isinstance(_m, torch.nn.BatchNorm1d):
                        _m.eval()
            else:
                actor.eval()
            critic.train()

            acc = {k: 0.0 for k in ('policy', 'kl', 'step_kl', 'clip', 'vf', 'pub_val', 'danger', 'ent', 'l_pen')}
            disc_h_s = disc_n = call_h_s = call_n = 0.0
            steps_done, seen, stopped = 0, 0, False
            batches = math.ceil(size / args.effective_batch)
            all_params = actor_main_params + actor_gate_params

            for _ in range(1 if warm else args.epochs):
                for ids in torch.tensor_split(torch.randperm(size, device=device), batches):
                    optim.zero_grad(set_to_none=True)
                    step_kl_sum = 0.0
                    part_acc = {k: 0.0 for k in acc}
                    for part in torch.tensor_split(ids, math.ceil(len(ids) / args.batch)):
                        sub = {k: v[part] for k, v in data.items() if torch.is_tensor(v) and len(v) == size}
                        loss, m_vals, s_log = optimize_pure_ppo_batch(
                            actor, critic, sub, temp, anchor_kl_coef, args.ent_coef, args.logit_pen_coef,
                            args.discard_floor, args.call_floor, args.ref_margin, warm,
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
                        torch.nn.utils.clip_grad_norm_(all_params, 0.7, error_if_nonfinite=True)
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0, error_if_nonfinite=True)
                    optim.step()
                    if not warm:
                        with torch.no_grad():
                            actor.q_logit_scale.clamp_(0.0, 0.80)
                    steps_done += 1
                if stopped:
                    break

            if (not warm) and ((ppo_idx + 1) % 5 == 0):
                refresh_actor_bn_stats(actor, data, sample_cap=4096, batch_size=args.batch, momentum=0.02)
            actor.eval()
            critic.eval()
            ppo_sec = monotonic() - t_ppo

            denom = max(1, seen)
            rec = dict(
                step=i + 1,
                warm=warm,
                ppoGames=0 if warm else (ppo_idx + 1) * args.envs,
                opp=opp_entry['name'],
                oppNet=round(opp_net_score, 3),
                policy=round(acc['policy'] / denom, 5),
                vf=round(acc['vf'] / denom, 5),
                pubVal=round(acc['pub_val'] / denom, 5),
                danger=round(acc['danger'] / denom, 5),
                ancKL=round(acc['kl'] / denom, 5),
                stepKL=round(acc['step_kl'] / denom, 5),
                clip=round(acc['clip'] / denom, 4),
                discH=round(disc_h_s / max(1.0, disc_n), 3),
                callH=round(call_h_s / max(1.0, call_n), 3),
                qGate=round(float(actor.q_logit_scale.item()), 4),
                optSteps=steps_done,
                klStop=stopped,
                rollSec=round(roll_sec, 1),
                ppoSec=round(ppo_sec, 1),
                sec=round(monotonic() - tick, 1),
            )
            tag_str = f"Critic预热 {i+1}/{args.critic_warm}" if warm else f"纯净PPO {(ppo_idx+1)*args.envs:,}/{args.updates*args.envs:,}局"
            print(
                f"{tag_str} | 对手 {opp_entry['name']} ({opp_net_score:+.2f}) | {rec['sec']}s "
                f"(roll={rec['rollSec']}s ppo={rec['ppoSec']}s) | "
                f"pol={rec['policy']:+.4f} vf={rec['vf']:.3f} pubV={rec['pubVal']:.3f} dng={rec['danger']:.3f} | "
                f"ancKL={rec['ancKL']:.4f} sKL={rec['stepKL']:.4f} clip={rec['clip']:.3f} | "
                f"熵(出/吃)={rec['discH']:.3f}/{rec['callH']:.3f} qGate={rec['qGate']:.3f} steps={steps_done}",
                flush=True,
            )

            need_eval = (not warm) and (((ppo_idx + 1) % args.eval_every == 0) or (i + 1 == total_steps))
            if need_eval:
                fast_ev = paired_mirror_eval(env, actor, base_net, base_kind, device, args.fast_deals, 861000000)
                rec['fastEval'] = fast_ev
                print(f"快速镜像验收 ({args.fast_deals} 种子) vs {base_tag}: {fast_ev}", flush=True)
                # 创新高、压线或终轮时跑 256 种子晋级复核
                if fast_ev['meanNet'] >= record - 0.06 or (i + 1 == total_steps):
                    prom_ev = paired_mirror_eval(env, actor, base_net, base_kind, device, args.promote_deals, 860000000)
                    rec['promoteEval'] = prom_ev
                    print(f"=== 晋级复核验收 ({args.promote_deals} 种子) vs {base_tag}: {prom_ev} ===", flush=True)
                    if prom_ev['meanNet'] > record:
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
                        pfsp.add(f'gen5-ppo-u{ppo_idx + 1}', 'v5', _trunk_state_cpu(actor))
                        print(f">>> 晋级刷新最佳权重 (meanNet={record:+.4f}, 熵={rec['discH']:.3f}/{rec['callH']:.3f}): {best_path}", flush=True)

                    # 锚点安全滚动考核：对当前锚点明显赢分时将锚点前移，打开更大上限
                    vs_anc = paired_mirror_eval(env, actor, anchor, 'v5', device, args.fast_deals, 862000000)
                    rec['anchorEval'] = vs_anc
                    if vs_anc['meanNet'] > 0.08 and prom_ev['meanNet'] >= record - 0.03:
                        anchor.load_state_dict(_trunk_state_cpu(actor))
                        anchor_version += 1
                        pfsp.add(f'gen5-anc-v{anchor_version}', 'v5', _trunk_state_cpu(actor))
                        print(f">>> 锚点已安全滚动升级为 anchor-v{anchor_version} (vs 旧锚 {vs_anc['meanNet']:+.4f})！", flush=True)

            history.append(rec)
            # 每 2 轮原子保存断点，随时断连无缝续训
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
                        anchorVersion=anchor_version,
                        history=history,
                    ),
                )

        report = dict(
            baseArch=in_arch,
            baseUpdate=base_update,
            baseline=base_tag,
            totalPpoGames=args.updates * args.envs,
            elapsedSec=round(monotonic() - t0_all, 1),
            bestMeanNet=record,
            history=history,
        )
        (out / 'pure_ppo_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
        print(
            f"=== Gen 5.1 纯净 PPO 续训完成 ({report['elapsedSec']}s) | 最佳纯直觉 vs {base_tag}: {record:+.4f} | 输出: {best_path} ===",
            flush=True,
        )
    finally:
        env.close()


if __name__ == '__main__':
    main()
