"""Gen 5.1 / Gen 5.0 -> Gen 2.5 极速蒙特卡洛推演对手蒸馏器（v4_small · 108ch · ~717K 参数 · ~2.89 MB ONNX）。

核心设计：
1. 老师自动兼容 Gen 5.1 (`best_gen51.pt` / `Gen5.1-return.zip`) 与 Gen 5.0 (`best_ppo.pt` / `Gen5.0-return.zip`)；
2. 实时在 V5 引擎（136ch + 32 步事件序列）上生成 85% 老师自博弈 + 15% 老师 vs Gen 0 混合对局；
3. 学生采用 `v4_small` (`MahjongNetV4`, 108ch, W=128, 4 Conv + 2 Attn)，直接吃 V5 特征前 108 通道，
   在 Node Wasm SIMD128 上实测 batch=1 ~12.5ms / batch=48 ~232ms，与线上 MC 波次推演无缝对接；
4. 每步训练叠加 6× 随机花色置换增广，同时蒸馏老师的软策略分布 (T=1.5)、21 档分布价值与三家暗手/听口读牌能力；
5. 训练完成后自动执行「Gen 2.5 vs Gen 0」及「Gen 2.5 vs Gen 5.1/5.0 双向镜像大考」，导出 `Model_PPO.onnx` + `model.json`
   并调用本地 Node `pureOnnx.ts` 验证加载与推理一致性，打包 `Gen2.5-return.zip`。
"""
import argparse
import copy
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
import torch.nn.functional as F

_TRAIN_ROOT = Path(__file__).resolve().parents[1]
for _sub in ('colab', 'ppo'):
    _p = str(_TRAIN_ROOT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dataset import ACTION_IDS, require  # noqa: E402
from env_client import ACTION_COUNT, CHANNELS_V4, MultiProcessVecEnv, TILES  # noqa: E402
from gen5_model import Gen5Flagship, permute_suit_batch  # noqa: E402
from gen51_model import Gen51Flagship  # noqa: E402
from model import build_actor, export_checked  # noqa: E402
from ppo_train import evaluate_mirror, masked_log_probs, sample_masked, save_atomic  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def cosine_lr(step: int, total: int, base_lr: float, min_lr: float) -> float:
    if total <= 1:
        return base_lr
    warmup = max(1, int(total * 0.06))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def load_teacher_v5(path: Path, device: torch.device):
    """加载 Gen 5.1 或 Gen 5.0 老师（支持 .pt 或回传 .zip）。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'找不到老师权重: {path}')
    if path.suffix.lower() == '.zip':
        with ZipFile(path) as zf:
            names = set(zf.namelist())
            inner = 'best_gen51.pt' if 'best_gen51.pt' in names else 'best_ppo.pt' if 'best_ppo.pt' in names else None
            if inner is None:
                raise ValueError(f'ZIP 中未找到 best_gen51.pt 或 best_ppo.pt: {path}')
            with tempfile.TemporaryDirectory() as td:
                dst = Path(td) / inner
                dst.write_bytes(zf.read(inner))
                ckpt = torch.load(dst, map_location='cpu', weights_only=True)
    else:
        ckpt = torch.load(path, map_location='cpu', weights_only=True)

    arch = str(ckpt.get('arch', ''))
    if arch == 'gen51':
        teacher = Gen51Flagship().to(device).eval()
        teacher.load_state_dict(ckpt['model'])
        tag = f"gen51-u{ckpt.get('update', 0)}"
    elif arch == 'gen5':
        teacher = Gen5Flagship().to(device).eval()
        teacher.load_state_dict(ckpt['model'])
        tag = f"gen5-u{ckpt.get('update', 0)}"
    else:
        raise ValueError(f"distill_gen25 仅支持 Gen 5.1 / Gen 5.0 老师，实际 arch={arch!r}")

    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher, arch, tag, int(ckpt.get('update', 0))


@torch.no_grad()
def evaluate_v4_vs_v5_mirror(
    env: MultiProcessVecEnv,
    student_v4: torch.nn.Module,
    teacher_v5: torch.nn.Module,
    device: torch.device,
    deals: int,
    seed_start: int,
    bird_counts: list[int],
):
    """严格双向镜像评估：1v3 与 3v1 两组同种子配对，学生用 V4 108ch，老师用完整 V5 136ch+事件。"""
    student_v4.eval()
    teacher_v5.eval()
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    per_deal_dir = []
    directions = {}

    for stu_seats in (1, 3):
        all_nets = np.zeros(deals, dtype=np.float64)
        wins = dahus = dealins = draws = total_rounds = 0
        # 每次跑 32 个种子 × 4 座位轮换 = 128 并发局，保证镜像配对无偏
        batch_deals = min(32, max(1, deals))
        for d0 in range(0, deals, batch_deals):
            d1 = min(deals, d0 + batch_deals)
            cnt = d1 - d0
            n_envs = cnt * 4
            modes, seeds, dealers, kamos = [], [], [], []
            for di in range(cnt):
                sd = seed_start + d0 + di
                kamo = ((d0 + di) % 2) == 0
                dealer = (d0 + di) % 4
                for rot in range(4):
                    if stu_seats == 1:
                        row = [1, 1, 1, 1]
                        row[rot] = 0
                    else:
                        row = [0, 0, 0, 0]
                        row[rot] = 1
                    modes.append(row)
                    seeds.append(sd)
                    dealers.append(dealer)
                    kamos.append(kamo)

            step = env.reset(
                n_envs,
                feature_version=5,
                bird_counts=bird_counts,
                auto_reset=False,
                modes=modes,
                seeds=seeds,
                dealers=dealers,
                kamo_modes=kamos,
            )
            fin_scores = np.zeros(n_envs, dtype=np.float64)
            while len(step.meta) > 0:
                roles = step.meta[:, 2]
                acts = np.zeros(len(roles), dtype=np.int32)
                s_idx = np.flatnonzero(roles == 0)
                if len(s_idx) > 0:
                    sx = torch.from_numpy(step.features[s_idx, :CHANNELS_V4, :]).to(device)
                    sm = torch.from_numpy(step.masks[s_idx]).to(device)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        sl, _, _ = student_v4(sx, sm)
                    acts[s_idx] = sl.float().argmax(dim=1).cpu().numpy().astype(np.int32)
                t_idx = np.flatnonzero(roles == 1)
                if len(t_idx) > 0:
                    tx = torch.from_numpy(step.features[t_idx]).to(device)
                    te = torch.from_numpy(step.events[t_idx]).to(device)
                    tm = torch.from_numpy(step.masks[t_idx]).to(device)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        tl, _, _ = teacher_v5(tx, te, tm)
                    acts[t_idx] = tl.float().argmax(dim=1).cpu().numpy().astype(np.int32)
                step = env.step(acts)
                for row in step.finished:
                    eid = int(row[0])
                    sc = row[2:6].astype(np.float64)
                    win_m, dahu_m, loser, is_draw = int(row[6]), int(row[7]), int(row[8]), int(row[9])
                    seat_roles = modes[eid]
                    stu_pos = [s for s in range(4) if seat_roles[s] == 0]
                    fin_scores[eid] = float(np.mean([sc[s] for s in stu_pos]))
                    for s in stu_pos:
                        if (win_m >> s) & 1:
                            wins += 1
                        if (dahu_m >> s) & 1:
                            dahus += 1
                        if loser == s:
                            dealins += 1
                        if is_draw:
                            draws += 1
                        total_rounds += 1
            for di in range(cnt):
                all_nets[d0 + di] = float(np.mean(fin_scores[di * 4:(di + 1) * 4]))

        mean_net = float(all_nets.mean())
        half_ci = 1.96 * float(all_nets.std(ddof=1)) / math.sqrt(max(2, deals)) if deals > 1 else 0.0
        per_deal_dir.append(all_nets)
        directions[f'd{stu_seats}'] = dict(
            rounds=deals * 4,
            meanNet=round(mean_net, 4),
            ci95=round(half_ci, 4),
            winRate=round(wins / max(1, total_rounds), 4),
            dahuRate=round(dahus / max(1, total_rounds), 4),
            dealInRate=round(dealins / max(1, total_rounds), 4),
            drawRate=round(draws / max(1, total_rounds), 4),
        )

    paired = 0.5 * (per_deal_dir[0] + per_deal_dir[1])
    center = float(paired.mean())
    half = 1.96 * float(paired.std(ddof=1)) / math.sqrt(max(2, deals)) if deals > 1 else 0.0
    return dict(
        meanNet=round(center, 4),
        ci95=[round(center - half, 4), round(center + half, 4)],
        d1=directions['d1'],
        d3=directions['d3'],
    )


def verify_pure_onnx_v4_node(repo_root: Path, model_dir: Path) -> dict:
    """调用本地 Node pureOnnx.ts + Wasm SIMD128 验证导出的 Gen 2.5 ONNX 可直接上线推理（兼容 smoke 验证）。"""
    js = (
        "import { readFileSync } from 'node:fs';"
        "import { join } from 'node:path';"
        "import { loadOrBuildSuitTable } from './src/mahjong-core/inference/nodePolicy.ts';"
        "import { loadPolicy } from './src/mahjong-core/inference/onnx.ts';"
        "import { createPureOnnxRuntime } from './src/mahjong-core/inference/pureOnnx.ts';"
        "import { RuleAdapter } from './src/mahjong-core/engine/RuleAdapter.ts';"
        "const dir = process.argv[process.argv.length - 1];"
        "const table = loadOrBuildSuitTable();"
        "const bytes = new Uint8Array(readFileSync(join(dir, 'Model_PPO.onnx')));"
        "const info = JSON.parse(readFileSync(join(dir, 'model.json'), 'utf8'));"
        "const p = await loadPolicy(createPureOnnxRuntime(), bytes, { ...info, smoke: false }, table);"
        "const g = new RuleAdapter(20260525, { birdCount: 2, kamoMode: false }, table);"
        "const v = g.getPublicState(g.getDecisionSeat());"
        "const t0 = performance.now();"
        "const [r] = await p.predict([v]);"
        "const ms = Number((performance.now() - t0).toFixed(2));"
        "if (!v.legal_action_mask[r.id] || !Number.isFinite(r.value)) throw new Error('非法输出');"
        "await p.release();"
        "console.log(JSON.stringify({ ok: true, id: r.id, value: Number(r.value.toFixed(4)), ms }));"
    )
    proc = subprocess.run(
        ['node', '--input-type=module', '-e', js, str(model_dir)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    if proc.returncode != 0:
        raise RuntimeError(f'Gen 2.5 pureOnnx.ts 校验失败:\n{proc.stderr}\n{proc.stdout}')
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, default=ROOT)
    parser.add_argument('--table', type=Path, default=None)
    parser.add_argument('--teacher', type=Path, required=True, help='Gen 5.1 (best_gen51.pt / Gen5.1-return.zip) 或 Gen 5.0 权重')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bird-counts', type=str, default='2')
    parser.add_argument('--env-workers', type=int, default=0)
    parser.add_argument('--num-envs', type=int, default=512)
    parser.add_argument('--rollout-steps', type=int, default=100000, help='每轮采样步数（默认 100k × 30 轮 ≈ 300 万步 ≈ 10 万局）')
    parser.add_argument('--updates', type=int, default=30)
    parser.add_argument('--distill-epochs', type=int, default=2)
    parser.add_argument('--minibatch', type=int, default=2048)
    parser.add_argument('--lr', type=float, default=1.8e-3)
    parser.add_argument('--min-lr', type=float, default=1.0e-4)
    parser.add_argument('--distill-temp', type=float, default=1.5)
    parser.add_argument('--rollout-temp', type=float, default=1.05)
    parser.add_argument('--eval-deals', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20260525)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()

    bird_counts = [int(x.strip()) for x in args.bird_counts.split(',') if x.strip()]
    require(all(b in (0, 2, 4, 6) for b in bird_counts), 'bird-counts 只支持 0,2,4,6')
    if args.env_workers <= 0:
        cpu_n = os.cpu_count() or 6
        args.env_workers = max(2, min(10, cpu_n - 2)) if cpu_n >= 4 else 1

    if args.smoke:
        args.updates = 2
        args.env_workers = min(2, args.env_workers)
        args.num_envs = 16
        args.rollout_steps = 512
        args.distill_epochs = 1
        args.minibatch = 128
        args.eval_deals = 4

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if use_amp:
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, 'set_float32_matmul_precision'):
            torch.set_float32_matmul_precision('high')

    teacher, t_arch, t_tag, t_update = load_teacher_v5(args.teacher, device)
    student = build_actor('v4_small', in_channels=CHANNELS_V4).to(device)
    params = sum(p.numel() for p in student.parameters())
    print(
        f'=== Gen 2.5 蒸馏启动 | 老师={t_tag} ({t_arch}) -> 学生=v4_small ({params:,} 参数, 108ch) | 设备={device} ===',
        flush=True,
    )

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    aux_wait_pw = torch.tensor(8.0, device=device, dtype=torch.float32)
    temp = float(args.distill_temp)

    start_update = 1
    history = []
    ckpt_last = args.out / 'last_gen25.pt'
    if args.resume and ckpt_last.is_file():
        saved = torch.load(ckpt_last, map_location='cpu', weights_only=True)
        student.load_state_dict(saved['model'])
        opt.load_state_dict(saved['opt'])
        start_update = int(saved['update']) + 1
        history = saved.get('history', [])
        print(f'[Gen 2.5] 从第 {start_update - 1} 轮断点恢复', flush=True)

    # 85% 老师自博弈 + 15% 老师 vs Gen 0，兼顾顶级牌局与散乱人类牌局分布
    n_self = int(round(args.num_envs * 0.85))
    modes = [[0, 0, 0, 0] for _ in range(n_self)]
    for i in range(max(0, args.num_envs - n_self)):
        row = [2, 2, 2, 2]
        row[i % 4] = 0
        modes.append(row)

    last_sample_obs = None
    last_sample_mask = None
    session_t0 = perf_counter()

    with MultiProcessVecEnv(args.repo, workers=args.env_workers, table_path=args.table) as train_env, \
         MultiProcessVecEnv(args.repo, workers=max(1, min(4, args.env_workers)), table_path=args.table) as eval_env:
        step = train_env.reset(
            num_envs=args.num_envs,
            seed=args.seed + start_update * 10000,
            feature_version=5,
            bird_counts=bird_counts,
            modes=modes,
        )

        for update in range(start_update, args.updates + 1):
            t_roll = perf_counter()
            buf_x, buf_m, buf_o = [], [], []
            buf_tl, buf_tvl, buf_th = [], [], []
            collected = 0
            rounds_done = 0

            with torch.no_grad():
                while collected < args.rollout_steps:
                    roles = step.meta[:, 2]
                    actions = np.zeros(len(roles), dtype=np.int32)
                    l_idx = np.flatnonzero(roles == 0)
                    if len(l_idx) > 0:
                        lx = torch.from_numpy(step.features[l_idx]).to(device)
                        le = torch.from_numpy(step.events[l_idx]).to(device)
                        lm = torch.from_numpy(step.masks[l_idx]).to(device)
                        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                            out = teacher.all_heads(lx, le, lm)
                        tlogits = out[0].float()
                        tval_logits = out[3].float()
                        thand_p = torch.sigmoid(out[4].float())
                        act, _ = sample_masked(tlogits, lm, temperature=args.rollout_temp, greedy=False)
                        actions[l_idx] = act.cpu().numpy().astype(np.int32)

                        obs_v4 = step.features[l_idx, :CHANNELS_V4, :]
                        buf_x.append(obs_v4)
                        buf_m.append(step.masks[l_idx])
                        buf_o.append(step.oracle[l_idx])
                        buf_tl.append(tlogits.half().cpu().numpy())
                        buf_tvl.append(tval_logits.half().cpu().numpy())
                        buf_th.append(thand_p.half().cpu().numpy())
                        collected += len(l_idx)
                        if last_sample_obs is None and len(l_idx) >= 16:
                            last_sample_obs = obs_v4[:16].copy()
                            last_sample_mask = step.masks[l_idx[:16]].copy()

                    step = train_env.step(actions)
                    rounds_done += len(step.finished)

            roll_sec = perf_counter() - t_roll
            obs_t = torch.from_numpy(np.concatenate(buf_x, axis=0)).to(device)
            mask_t = torch.from_numpy(np.concatenate(buf_m, axis=0)).to(device)
            oracle_t = torch.from_numpy(np.concatenate(buf_o, axis=0)).to(device)
            tl_t = torch.from_numpy(np.concatenate(buf_tl, axis=0)).to(device).float()
            tvl_t = torch.from_numpy(np.concatenate(buf_tvl, axis=0)).to(device).float()
            th_t = torch.from_numpy(np.concatenate(buf_th, axis=0)).to(device).float()
            n_samples = len(obs_t)

            t_opt = perf_counter()
            student.train()
            cur_lr = cosine_lr(update - 1, args.updates, args.lr, args.min_lr)
            for pg in opt.param_groups:
                pg['lr'] = cur_lr

            kl_sum = top1_sum = val_kl_sum = free_cnt = mb_cnt = 0.0
            for _ in range(args.distill_epochs):
                perm = torch.randperm(n_samples, device=device)
                for s0 in range(0, n_samples, args.minibatch):
                    idx = perm[s0:s0 + args.minibatch]
                    # 6× 随机花色置换增广，把 Gen 5.1 的严格花色等变无偏性蒸馏进轻量 V4 学生
                    p_idx = int(torch.randint(0, 6, (1,)).item())
                    sub = permute_suit_batch(
                        dict(
                            obs=obs_t[idx],
                            mask=mask_t[idx],
                            oracle=oracle_t[idx],
                            sl_logits=tl_t[idx],
                            sl_hand=th_t[idx],
                        ),
                        p_idx,
                    )
                    bx, bm, bo = sub['obs'], sub['mask'], sub['oracle']
                    btl, bth = sub['sl_logits'], sub['sl_hand']
                    btvl = tvl_t[idx]

                    free_f = (bm.sum(1) > 1.5).float()
                    free_denom = free_f.sum().clamp(min=1.0)
                    t_logp_T, t_probs_T = masked_log_probs(btl / temp, bm)
                    t_top1 = btl.masked_fill(bm < 0.5, -1e9).argmax(dim=-1)
                    t_vprobs = F.softmax(btvl, dim=-1)

                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        sl, _, _, svl, s_hand, s_wait = student.forward_train(bx, bm)
                    s_logp_T, _ = masked_log_probs(sl.float() / temp, bm)
                    legal = bm > 0.5
                    kl_per = torch.where(legal, t_probs_T * (t_logp_T - s_logp_T), torch.zeros_like(t_probs_T)).sum(dim=-1)
                    policy_kl = (kl_per * free_f).sum() / free_denom * (temp * temp)
                    hard_ce = (F.cross_entropy(sl.float(), t_top1, reduction='none') * free_f).sum() / free_denom
                    val_kl = -(t_vprobs * F.log_softmax(svl.float(), dim=-1)).sum(dim=-1).mean()

                    hand_tgt = 0.5 * bo[:, [0, 4, 8], :] + 0.5 * bth
                    aux_hand_loss = F.smooth_l1_loss(s_hand.float(), hand_tgt, beta=0.1)
                    aux_wait_loss = F.binary_cross_entropy_with_logits(
                        s_wait.float(), bo[:, 16:19, :], pos_weight=aux_wait_pw,
                    )
                    loss = policy_kl + 0.15 * hard_ce + 0.25 * val_kl + 0.35 * aux_hand_loss + 0.12 * aux_wait_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                    opt.step()

                    with torch.no_grad():
                        s_top1 = sl.float().masked_fill(bm < 0.5, -1e9).argmax(dim=-1)
                        kl_sum += float((kl_per * free_f).sum().item())
                        top1_sum += float(((s_top1 == t_top1).float() * free_f).sum().item())
                        val_kl_sum += float(val_kl.item())
                        free_cnt += float(free_f.sum().item())
                        mb_cnt += 1.0

            rec = dict(
                update=update,
                rounds=rounds_done,
                samples=n_samples,
                lr=round(cur_lr, 6),
                policyKL=round(kl_sum / max(1.0, free_cnt), 5),
                top1Agree=round(top1_sum / max(1.0, free_cnt), 4),
                valKL=round(val_kl_sum / max(1.0, mb_cnt), 5),
                rollSec=round(roll_sec, 1),
                optSec=round(perf_counter() - t_opt, 1),
            )
            history.append(rec)
            print(
                f'Gen 2.5 [{update:02d}/{args.updates}] | 局数 +{rounds_done:,} | lr={cur_lr:.2e} | '
                f'KL={rec["policyKL"]:.4f} top1一致={rec["top1Agree"]:.2%} valKL={rec["valKL"]:.4f} | '
                f'roll={rec["rollSec"]}s opt={rec["optSec"]}s',
                flush=True,
            )

            if update % 5 == 0 or update == args.updates:
                save_atomic(
                    ckpt_last,
                    dict(
                        arch='v4_small',
                        tier='gen2.5',
                        featureVersion=4,
                        channels=CHANNELS_V4,
                        update=update,
                        teacher=t_tag,
                        model={k: v.cpu() for k, v in student.state_dict().items()},
                        opt=opt.state_dict(),
                        history=history,
                        smoke=args.smoke,
                    ),
                )

        # 大考 1：vs Gen 0；大考 2：双向镜像 vs 老师 (Gen 5.1 / Gen 5.0)
        student.eval()
        eval_gen0, _, _ = evaluate_mirror(
            eval_env, student, None, device, 4, args.eval_deals, 925000000, 1, bird_counts, batch_envs=64,
        )
        eval_teacher = evaluate_v4_vs_v5_mirror(
            eval_env, student, teacher, device, args.eval_deals, 926000000, bird_counts,
        )
        print(f'=== Gen 2.5 评测 vs Gen 0 ({args.eval_deals} 种子): {eval_gen0} ===', flush=True)
        print(f'=== Gen 2.5 镜像评测 vs {t_tag} ({args.eval_deals} 种子): {eval_teacher} ===', flush=True)

    # 导出 models/gen2.5/Model_PPO.onnx + model.json，并通过 pureOnnx.ts 实跑校验
    model_dir = args.out / 'models' / 'gen2.5'
    model_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        featureVersion=4,
        actionVersion=1,
        channels=CHANNELS_V4,
        tiles=TILES,
        actionCount=ACTION_COUNT,
        actionIds=ACTION_IDS,
    )
    info = dict(
        tier='gen2.5',
        arch='v4_small',
        params=params,
        birdCounts=bird_counts,
        smoke=bool(args.smoke),
        epoch=args.updates,
        source=f'online_distill_from_{t_arch}',
        teacher=f'distill-from-{t_tag}-gen2.5',
        teacherUpdate=t_update,
        evalVsGen0=eval_gen0,
        evalVsTeacher=eval_teacher,
        elapsedSec=round(perf_counter() - session_t0, 1),
    )
    export_checked(
        copy.deepcopy(student).cpu(),
        root=model_dir,
        meta=meta,
        out=model_dir,
        info=info,
        filename='Model_PPO.onnx',
        sample_x=last_sample_obs,
        sample_mask=last_sample_mask,
    )
    pure_check = verify_pure_onnx_v4_node(args.repo, model_dir)
    spec_path = model_dir / 'model.json'
    spec = json.loads(spec_path.read_text(encoding='utf8'))
    spec['pureOnnxCheck'] = pure_check
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding='utf8')

    best_pt = args.out / 'best_gen25.pt'
    save_atomic(
        best_pt,
        dict(
            arch='v4_small',
            tier='gen2.5',
            featureVersion=4,
            channels=CHANNELS_V4,
            update=args.updates,
            teacher=t_tag,
            model={k: v.cpu() for k, v in student.state_dict().items()},
            evalVsGen0=eval_gen0,
            evalVsTeacher=eval_teacher,
            smoke=args.smoke,
        ),
    )
    report = dict(
        tier='gen2.5',
        arch='v4_small',
        params=params,
        teacher=t_tag,
        teacherArch=t_arch,
        updates=args.updates,
        evalVsGen0=eval_gen0,
        evalVsTeacher=eval_teacher,
        pureOnnxCheck=pure_check,
        history=history,
    )
    (args.out / 'distill_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')

    zip_tmp = args.out / 'Gen2.5-return.tmp'
    with ZipFile(zip_tmp, 'w', compression=ZIP_DEFLATED) as z:
        z.write(model_dir / 'Model_PPO.onnx', 'models/gen2.5/Model_PPO.onnx')
        z.write(model_dir / 'model.json', 'models/gen2.5/model.json')
        z.write(best_pt, 'best_gen25.pt')
        z.write(args.out / 'distill_report.json', 'distill_report.json')
    zip_tmp.replace(args.out / 'Gen2.5-return.zip')
    print(
        f"Gen 2.5 导出 + pureOnnx.ts 校验通过 ({pure_check['ms']}ms) | "
        f"镜像分 vs {t_tag}: {eval_teacher['meanNet']:+.4f} | {args.out / 'Gen2.5-return.zip'}",
        flush=True,
    )


if __name__ == '__main__':
    main()
