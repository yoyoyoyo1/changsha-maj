"""V4 一锅多蒸梯队蒸馏器：
- 从满血 Gen 4 (4.1M, 108ch) 实时软标签同时蒸馏 Gen 3.6 (v4_lite, 2.35M) + Gen 2.4 (v4_small, 0.83M)；
- Gen 1.5 (v4_tiny, 0.35M) 优先直接复用 Gen 4 的 20 万局基础冷启动数据 (--gen15-data) 快速训出；
  若新会话硬盘无该 20 万局目录，则自动并入同锅在线蒸馏并在前 25% 轮早停，保证四档梯度分明且永不报错；
- 完成后自动执行「三档 vs Gen 0」及「三档 vs Gen 4 镜像」大考，并校验导出可直接上线的 Model_PPO.onnx + model.json。
"""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "colab"))
sys.path.insert(0, str(ROOT_DIR / "ppo"))

from dataset import ACTION_IDS, batches, require  # noqa: E402
from env_client import ACTION_COUNT, CHANNELS_V4, MultiProcessVecEnv, TILES  # noqa: E402
from model import build_actor, export_checked, two_hot_value_loss  # noqa: E402
from ppo_train import evaluate_mirror, masked_log_probs, sample_masked, save_atomic  # noqa: E402
from train import ShardBatches, load_multi_meta  # noqa: E402


def infer_spec(ckpt_dict: dict) -> tuple[str, int]:
    sd = ckpt_dict["model"]
    ch = int(sd["body.0.weight"].shape[1])
    width = int(sd["body.0.weight"].shape[0])
    if ckpt_dict.get("arch") in ("v1", "v2", "v3", "v4", "v4_lite", "v4_small", "v4_tiny"):
        return ckpt_dict["arch"], ch
    if ch == 108 or "aux_hand.weight" in sd:
        if width <= 96:
            return "v4_tiny", ch
        if width <= 128:
            return "v4_small", ch
        if width <= 192:
            return "v4_lite", ch
        return "v4", ch
    if width >= 256:
        return "v3", ch
    if width >= 192 or any(k.startswith("transformer.") for k in sd):
        return "v2", ch
    return "v1", ch


def cosine_lr(step: int, total: int, base_lr: float, min_lr: float) -> float:
    if total <= 1:
        return base_lr
    warmup = max(1, int(total * 0.05))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * prog))


def train_gen15_from_base_data(args, data_dirs: list[Path], device: torch.device, out_dir: Path) -> tuple[torch.nn.Module, dict]:
    """直接复用 Gen 4 的 20 万局基础冷启动数据快速训练 Gen 1.5 (v4_tiny, ~0.35M)。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    has_oracle = all((d / "oracle.json").is_file() for d in data_dirs)
    meta, _ = load_multi_meta(data_dirs, include_oracle=has_oracle)
    require(meta["featureVersion"] == 4 and meta["channels"] == CHANNELS_V4, "Gen 1.5 基础数据必须为 V4 108ch")

    model = build_actor("v4_tiny", in_channels=CHANNELS_V4).to(device)
    params = sum(p.numel() for p in model.parameters())
    print(f"\n[Gen 1.5] 复用 {len(data_dirs)} 个基础数据集训 v4_tiny ({params:,} 参数, oracle={has_oracle}, epochs={args.gen15_epochs})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.gen15_lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    aux_wait_pw = torch.tensor(8.0, device=device, dtype=torch.float32)

    class _Args:
        pass

    ds_args = _Args()
    ds_args.data = data_dirs
    ds_args.batch_size = args.gen15_batch
    ds_args.oracle = has_oracle
    workers = 0 if args.smoke else min(6, max(2, (os.cpu_count() or 4) // 2))
    steps_per_ep = math.ceil(meta["stats"]["train"] / args.gen15_batch)
    total_steps = max(1, args.gen15_epochs * steps_per_ep)
    global_step = 0
    history = []

    for epoch in range(1, args.gen15_epochs + 1):
        t0 = perf_counter()
        model.train()
        loader_kw = dict(batch_size=None, num_workers=workers, pin_memory=device.type == "cuda")
        if workers > 0:
            loader_kw["prefetch_factor"] = 4
        loader = DataLoader(ShardBatches(ds_args, meta, "train", epoch), **loader_kw)
        ce_sum = acc_sum = free_sum = 0.0
        for step_i, batch in enumerate(loader, start=1):
            if has_oracle:
                x, mask, action, delta, ox = [it.to(device, non_blocking=device.type == "cuda") for it in batch]
            else:
                x, mask, action, delta = [it.to(device, non_blocking=device.type == "cuda") for it in batch]
                ox = None
            lr = cosine_lr(global_step, total_steps, args.gen15_lr, args.gen15_lr * 0.1)
            for pg in opt.param_groups:
                pg["lr"] = lr
            global_step += 1
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits, _, _, val_logits, aux_hand, aux_wait = model.forward_train(x, mask)
            free = mask.sum(1) > 1
            ce = F.cross_entropy(logits, action, reduction="none")
            loss = ce.sum() / free.sum().clamp(min=1) + 0.10 * two_hot_value_loss(val_logits, delta)
            if ox is not None:
                loss = loss + 0.5 * F.smooth_l1_loss(aux_hand, ox[:, [0, 4, 8], :], beta=0.1)
                if ox.shape[1] >= 19:
                    loss = loss + 0.15 * F.binary_cross_entropy_with_logits(aux_wait, ox[:, 16:19, :], pos_weight=aux_wait_pw)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

            with torch.no_grad():
                ce_sum += float(ce.sum().item())
                free_sum += float(free.sum().item())
                acc_sum += float(((logits.argmax(1) == action) & free).sum().item())
            if args.smoke and step_i >= 4:
                break

        # 验证集评估
        model.eval()
        vloader = DataLoader(ShardBatches(ds_args, meta, "valid", epoch), **loader_kw)
        vce = vacc = vfree = 0.0
        with torch.no_grad():
            for step_i, batch in enumerate(vloader, start=1):
                x, mask, action = [it.to(device, non_blocking=device.type == "cuda") for it in batch[:3]]
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    logits, _, _ = model(x, mask)
                free = mask.sum(1) > 1
                vce += float(F.cross_entropy(logits, action, reduction="none").sum().item())
                vfree += float(free.sum().item())
                vacc += float(((logits.argmax(1) == action) & free).sum().item())
                if args.smoke and step_i >= 2:
                    break
        rec = dict(
            epoch=epoch,
            trainCE=round(ce_sum / max(1.0, free_sum), 4),
            trainFreeTop1=round(acc_sum / max(1.0, free_sum), 4),
            validCE=round(vce / max(1.0, vfree), 4),
            validFreeTop1=round(vacc / max(1.0, vfree), 4),
            sec=round(perf_counter() - t0, 1),
        )
        history.append(rec)
        print(f"[Gen 1.5 Epoch {epoch}/{args.gen15_epochs}] {json.dumps(rec, ensure_ascii=False)}", flush=True)

    return model, dict(source="base_200k_sl", history=history)


def build_rollout_modes(num_envs: int, has_opponents: bool) -> list[list[int]]:
    """55% Gen4 自博弈 + 35% Gen4 vs 历史强敌 + 10% Gen4 vs Gen0（无历史对手时 85%/15%）。"""
    if has_opponents:
        n_self = int(round(num_envs * 0.55))
        n_opp = int(round(num_envs * 0.35))
        n_gen0 = max(0, num_envs - n_self - n_opp)
    else:
        n_self = int(round(num_envs * 0.85))
        n_opp = 0
        n_gen0 = max(0, num_envs - n_self)
    modes = [[0, 0, 0, 0] for _ in range(n_self)]
    for i in range(n_opp):
        row = [1, 1, 1, 1]
        row[i % 4] = 0
        modes.append(row)
    for i in range(n_gen0):
        row = [2, 2, 2, 2]
        row[i % 4] = 0
        modes.append(row)
    return modes


def export_student_onnx(student: torch.nn.Module, out_dir: Path, tier: str, arch: str, info: dict, sample_obs, sample_mask):
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = dict(
        featureVersion=4,
        actionVersion=1,
        channels=CHANNELS_V4,
        tiles=TILES,
        actionCount=ACTION_COUNT,
        actionIds=ACTION_IDS,
    )
    export_checked(
        copy.deepcopy(student).cpu(),
        root=out_dir,
        meta=meta,
        out=out_dir,
        info=dict(teacher=f"distill-from-gen4-{tier}", arch=arch, **info),
        filename="Model_PPO.onnx",
        sample_x=sample_obs,
        sample_mask=sample_mask,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--teacher", type=Path, required=True, help="最终 Gen 4 best_ppo.pt")
    parser.add_argument("--opponents", type=Path, nargs="*", default=[], help="可选跨代陪练池，丰富蒸馏局面多样性")
    parser.add_argument("--gen15-data", type=Path, nargs="*", default=[], help="可选：Gen 4 的 20 万局基础数据目录，用于直训 Gen 1.5")
    parser.add_argument("--gen15-epochs", type=int, default=2)
    parser.add_argument("--gen15-batch", type=int, default=1024)
    parser.add_argument("--gen15-lr", type=float, default=2e-3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bird-counts", type=str, default="2")
    parser.add_argument("--env-workers", type=int, default=0)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--rollout-steps", type=int, default=131072)
    parser.add_argument("--updates", type=int, default=45, help="在线蒸馏总轮数（45×131k ≈ 590万步 ≈ 20万局全新 Gen4 对局）")
    parser.add_argument("--gen15-updates", type=int, default=0, help="Gen 1.5 在线蒸馏轮数（0=自动取 updates//3 早停拉开梯度；设为与 updates 相同则吃满全部全新对局）")
    parser.add_argument("--distill-epochs", type=int, default=2)
    parser.add_argument("--minibatch", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--distill-temp", type=float, default=1.5)
    parser.add_argument("--rollout-temp", type=float, default=1.0)
    parser.add_argument("--eval-deals", type=int, default=128)
    parser.add_argument("--seed", type=int, default=90261225)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    bird_counts = [int(x.strip()) for x in args.bird_counts.split(",") if x.strip()]
    require(all(b in (0, 2, 4, 6) for b in bird_counts), "bird-counts 只支持 0,2,4,6")
    if args.env_workers <= 0:
        cpu_n = os.cpu_count() or 4
        args.env_workers = max(2, min(10, cpu_n - 1)) if cpu_n >= 4 else 1

    if args.smoke:
        args.updates = 2
        args.gen15_epochs = 1
        args.env_workers = min(2, args.env_workers)
        args.num_envs = 16
        args.rollout_steps = 512
        args.distill_epochs = 1
        args.minibatch = 128
        args.eval_deals = 4
        args.out = args.out / "smoke"

    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")

    t_ckpt = torch.load(args.teacher, map_location="cpu", weights_only=True)
    t_arch, t_ch = infer_spec(t_ckpt)
    require(t_ch == CHANNELS_V4 and hasattr(build_actor(t_arch, t_ch), "forward_train"), f"老师必须为 V4 108ch: {t_arch}/{t_ch}")
    teacher = build_actor(t_arch, in_channels=t_ch).to(device).eval()
    teacher.load_state_dict(t_ckpt["model"])
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(f"[Distill] 老师已加载: {args.teacher} ({t_arch}, {t_ch}ch, {sum(p.numel() for p in teacher.parameters()):,} 参数) on {device}", flush=True)

    # 加载陪练池
    opponents = []
    for op in args.opponents:
        if not op.is_file():
            continue
        ock = torch.load(op, map_location="cpu", weights_only=True)
        if "model" not in ock:
            continue
        o_arch, o_ch = infer_spec(ock)
        if o_ch <= CHANNELS_V4:
            onet = build_actor(o_arch, in_channels=o_ch).to(device).eval()
            onet.load_state_dict(ock["model"])
            for p in onet.parameters():
                p.requires_grad_(False)
            opponents.append((f"{op.parent.name}_{op.stem}", onet, o_ch))
            print(f"[Distill] 局面多样性陪练: {op.parent.name}/{op.stem} ({o_arch}, {o_ch}ch)", flush=True)

    # 1) Gen 1.5：优先直接复用 Gen 4 的 20 万局基础数据；若硬盘不存在则并入同锅在线早停蒸馏
    valid_gen15_dirs = [d for d in args.gen15_data if (d / "manifest.json").is_file()]
    gen15_from_base = len(valid_gen15_dirs) > 0
    gen15_model = None
    gen15_meta: dict = {}
    if gen15_from_base:
        gen15_ckpt_path = args.out / "gen1.5" / "best_distill.pt"
        if args.resume and gen15_ckpt_path.is_file():
            saved15 = torch.load(gen15_ckpt_path, map_location="cpu", weights_only=True)
            gen15_model = build_actor("v4_tiny", in_channels=CHANNELS_V4).to(device)
            gen15_model.load_state_dict(saved15["model"])
            gen15_meta = saved15.get("meta", dict(source="base_200k_sl_resumed"))
            print(f"[Gen 1.5] 已复用云盘已训好的权重: {gen15_ckpt_path}", flush=True)
        else:
            gen15_model, gen15_meta = train_gen15_from_base_data(args, valid_gen15_dirs, device, args.out / "gen1.5")
            save_atomic(
                gen15_ckpt_path,
                dict(arch="v4_tiny", featureVersion=4, channels=CHANNELS_V4, model={k: v.cpu() for k, v in gen15_model.state_dict().items()}, meta=gen15_meta),
            )
    else:
        print("[Gen 1.5] 未检测到本地 20 万局基础目录，将自动并入同锅在线蒸馏并在前 25% 轮早停！", flush=True)

    # 2) 构建同锅在线蒸馏学生清单（Gen 3.6 + Gen 2.4，按需加 Gen 1.5）
    student_specs = [
        ("gen3.6", "v4_lite", args.updates),
        ("gen2.4", "v4_small", args.updates),
    ]
    if not gen15_from_base:
        g15_u = args.gen15_updates if args.gen15_updates > 0 else max(2 if args.smoke else 8, args.updates // 3)
        student_specs.append(("gen1.5", "v4_tiny", min(args.updates, g15_u)))

    students: dict[str, dict] = {}
    for tier, s_arch, max_upd in student_specs:
        net = build_actor(s_arch, in_channels=CHANNELS_V4).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
        students[tier] = dict(
            arch=s_arch,
            max_upd=max_upd,
            net=net,
            opt=opt,
            params=sum(p.numel() for p in net.parameters()),
        )
        print(f"[Distill] 学生 {tier}: arch={s_arch}, params={students[tier]['params']:,}, updates={max_upd}", flush=True)

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    aux_wait_pw = torch.tensor(8.0, device=device, dtype=torch.float32)
    T = float(args.distill_temp)

    start_update = 1
    history = []
    ckpt_last = args.out / "last_distill.pt"
    if args.resume and ckpt_last.is_file():
        saved = torch.load(ckpt_last, map_location="cpu", weights_only=True)
        for tier, st in students.items():
            if tier in saved["students"]:
                st["net"].load_state_dict(saved["students"][tier]["model"])
                st["opt"].load_state_dict(saved["students"][tier]["opt"])
        scaler.load_state_dict(saved["scaler"])
        start_update = int(saved["update"]) + 1
        history = saved.get("history", [])
        print(f"[Distill] 已从第 {start_update - 1} 轮断点恢复", flush=True)

    modes = build_rollout_modes(args.num_envs, len(opponents) > 0)
    last_sample_obs = None
    last_sample_mask = None
    session_t0 = perf_counter()

    with MultiProcessVecEnv(args.repo, workers=args.env_workers, table_path=args.table) as train_env, \
         MultiProcessVecEnv(args.repo, workers=max(1, min(4, args.env_workers)), table_path=args.table) as eval_env:
        step = train_env.reset(
            num_envs=args.num_envs,
            seed=args.seed + start_update * 10000,
            feature_version=4,
            bird_counts=bird_counts,
            modes=modes,
        )

        for update in range(start_update, args.updates + 1):
            t_roll = perf_counter()
            opp_label, cur_opp, cur_opp_ch = ("none", None, 0)
            if opponents:
                opp_label, cur_opp, cur_opp_ch = opponents[(update - 1) % len(opponents)]

            buf_x, buf_m, buf_o = [], [], []
            collected = 0
            rounds_done = 0
            with torch.no_grad():
                while collected < args.rollout_steps:
                    roles = step.meta[:, 2]
                    actions = np.zeros(len(roles), dtype=np.int32)

                    l_idx = np.flatnonzero(roles == 0)
                    if len(l_idx) > 0:
                        lx = torch.from_numpy(step.features[l_idx]).to(device)
                        lm = torch.from_numpy(step.masks[l_idx]).to(device)
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            tlogits, _, _ = teacher(lx, lm)
                        act, _ = sample_masked(tlogits, lm, temperature=args.rollout_temp, greedy=False)
                        actions[l_idx] = act.cpu().numpy()
                        buf_x.append(step.features[l_idx])
                        buf_m.append(step.masks[l_idx])
                        buf_o.append(step.oracle[l_idx])
                        collected += len(l_idx)
                        if last_sample_obs is None and len(l_idx) >= 16:
                            last_sample_obs = step.features[l_idx[:16]].copy()
                            last_sample_mask = step.masks[l_idx[:16]].copy()

                    o_idx = np.flatnonzero(roles == 1)
                    if len(o_idx) > 0 and cur_opp is not None:
                        ox = torch.from_numpy(step.features[o_idx][:, :cur_opp_ch, :]).to(device)
                        om = torch.from_numpy(step.masks[o_idx]).to(device)
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            ologits, _, _ = cur_opp(ox, om)
                        oact, _ = sample_masked(ologits, om, temperature=1.0, greedy=False)
                        actions[o_idx] = oact.cpu().numpy()

                    step = train_env.step(actions)
                    rounds_done += len(step.finished)

            roll_sec = perf_counter() - t_roll
            obs_t = torch.from_numpy(np.concatenate(buf_x, axis=0)).to(device)
            mask_t = torch.from_numpy(np.concatenate(buf_m, axis=0)).to(device)
            oracle_t = torch.from_numpy(np.concatenate(buf_o, axis=0)).to(device)
            n_samples = len(obs_t)

            # 一次前向计算老师软标签（整批共享给全部学生，极省 GPU 算力！）
            t_opt = perf_counter()
            t_logits_chunks, t_vlogits_chunks = [], []
            with torch.no_grad():
                for s0 in range(0, n_samples, args.minibatch):
                    s1 = min(n_samples, s0 + args.minibatch)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        tl, _, _, tvl, _, _ = teacher.forward_train(obs_t[s0:s1], mask_t[s0:s1])
                    t_logits_chunks.append(tl.float())
                    t_vlogits_chunks.append(tvl.float())
            t_logits_all = torch.cat(t_logits_chunks, dim=0)
            t_vlogits_all = torch.cat(t_vlogits_chunks, dim=0)

            tier_metrics = {}
            for tier, st in students.items():
                if update > st["max_upd"]:
                    continue
                net = st["net"]
                opt = st["opt"]
                net.train()
                cur_lr = cosine_lr(update - 1, st["max_upd"], args.lr, args.min_lr)
                for pg in opt.param_groups:
                    pg["lr"] = cur_lr

                kl_sum = top1_sum = val_kl_sum = aux_h_sum = aux_w_sum = free_cnt = mb_cnt = 0.0
                for _ in range(args.distill_epochs):
                    perm = torch.randperm(n_samples, device=device)
                    for s0 in range(0, n_samples, args.minibatch):
                        idx = perm[s0:s0 + args.minibatch]
                        bx, bm, bo = obs_t[idx], mask_t[idx], oracle_t[idx]
                        btl, btvl = t_logits_all[idx], t_vlogits_all[idx]

                        free_f = (bm.sum(1) > 1.5).float()
                        free_denom = free_f.sum().clamp(min=1.0)
                        t_logp_T, t_probs_T = masked_log_probs(btl / T, bm)
                        t_top1 = btl.masked_fill(bm < 0.5, -1e9).argmax(dim=-1)
                        t_vprobs = F.softmax(btvl, dim=-1)
                        t_vlogp = F.log_softmax(btvl, dim=-1)

                        opt.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                            sl, _, _, svl, shand, swait = net.forward_train(bx, bm)
                        s_logp_T, _ = masked_log_probs(sl / T, bm)
                        kl_vec = (t_probs_T * (t_logp_T - s_logp_T).clamp(-30.0, 30.0) * bm).sum(dim=-1)
                        kd_loss = (kl_vec * free_f).sum() / free_denom * (T * T)
                        hard_ce = (F.cross_entropy(sl, t_top1, reduction="none") * free_f).sum() / free_denom
                        s_vlogp = F.log_softmax(svl.float(), dim=-1)
                        val_kl = (t_vprobs * (t_vlogp - s_vlogp)).sum(dim=-1).mean()
                        aux_h = F.smooth_l1_loss(shand, bo[:, [0, 4, 8], :], beta=0.1)
                        aux_w = F.binary_cross_entropy_with_logits(swait, bo[:, 16:19, :], pos_weight=aux_wait_pw)

                        loss = kd_loss + 0.15 * hard_ce + 0.25 * val_kl + 0.50 * aux_h + 0.15 * aux_w
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                        scaler.step(opt)
                        scaler.update()

                        with torch.no_grad():
                            kl_sum += float((kl_vec * free_f).sum().item())
                            top1_sum += float(((sl.argmax(1) == t_top1).float() * free_f).sum().item())
                            free_cnt += float(free_f.sum().item())
                            val_kl_sum += float(val_kl.item())
                            aux_h_sum += float(aux_h.item())
                            aux_w_sum += float(aux_w.item())
                            mb_cnt += 1.0

                tier_metrics[tier] = dict(
                    lr=round(cur_lr, 6),
                    policyKL=round(kl_sum / max(1.0, free_cnt), 4),
                    matchTop1=round(top1_sum / max(1.0, free_cnt), 4),
                    valKL=round(val_kl_sum / max(1.0, mb_cnt), 4),
                    auxHand=round(aux_h_sum / max(1.0, mb_cnt), 5),
                    auxWait=round(aux_w_sum / max(1.0, mb_cnt), 5),
                )

            opt_sec = perf_counter() - t_opt
            done_u = update - start_update + 1
            eta_min = (args.updates - update) * ((perf_counter() - session_t0) / done_u) / 60.0
            rec = dict(
                update=update,
                opp=opp_label,
                samples=n_samples,
                rounds=rounds_done,
                rollSec=round(roll_sec, 1),
                optSec=round(opt_sec, 1),
                etaMin=round(eta_min, 1),
                students=tier_metrics,
            )
            history.append(rec)
            print(f"[Distill #{update}/{args.updates}] {json.dumps(rec, ensure_ascii=False)}", flush=True)

            if update % 4 == 0 or update == args.updates:
                save_atomic(
                    ckpt_last,
                    dict(
                        update=update,
                        students={
                            t: dict(arch=st["arch"], model={k: v.cpu() for k, v in st["net"].state_dict().items()}, opt=st["opt"].state_dict())
                            for t, st in students.items()
                        },
                        scaler=scaler.state_dict(),
                        history=history,
                    ),
                )

        # 3) 最终四档实力天梯大考 + 校验导出 ONNX
        all_eval_models: list[tuple[str, str, torch.nn.Module, dict]] = [
            (tier, st["arch"], st["net"], dict(source="online_distill_from_gen4", updates=st["max_upd"]))
            for tier, st in students.items()
        ]
        if gen15_model is not None:
            all_eval_models.append(("gen1.5", "v4_tiny", gen15_model, gen15_meta))

        summary = {}
        print("\n========== 开始全梯队镜像大考（vs Gen 0 与 vs Gen 4 老师） ==========", flush=True)
        for tier, s_arch, s_net, extra_meta in all_eval_models:
            vs_gen0, s_obs, s_mask = evaluate_mirror(
                eval_env, s_net, None, device, 4,
                deals=args.eval_deals, first_seed=51000000, learner_seats_per_table=1, bird_counts=bird_counts,
            )
            vs_t_1v3, _, _ = evaluate_mirror(
                eval_env, s_net, teacher, device, 4,
                deals=args.eval_deals, first_seed=52000000, learner_seats_per_table=1, bird_counts=bird_counts,
            )
            vs_t_3v1, _, _ = evaluate_mirror(
                eval_env, s_net, teacher, device, 4,
                deals=args.eval_deals, first_seed=53000000, learner_seats_per_table=3, bird_counts=bird_counts,
            )
            mirror_vs_gen4 = round(0.5 * (vs_t_1v3["meanNet"] + vs_t_3v1["meanNet"]), 4)
            if s_obs is not None:
                last_sample_obs, last_sample_mask = s_obs, s_mask

            tier_dir = args.out / tier
            tier_dir.mkdir(parents=True, exist_ok=True)
            tier_report = dict(
                tier=tier,
                arch=s_arch,
                params=sum(p.numel() for p in s_net.parameters()),
                birdCounts=bird_counts,
                smoke=args.smoke,
                epoch=args.updates if tier != "gen1.5" or not gen15_from_base else args.gen15_epochs,
                evalVsGen0=vs_gen0,
                evalVsGen4_1v3=vs_t_1v3,
                evalVsGen4_3v1=vs_t_3v1,
                mirrorVsGen4=mirror_vs_gen4,
                **extra_meta,
            )
            save_atomic(
                tier_dir / "best_distill.pt",
                dict(
                    arch=s_arch,
                    featureVersion=4,
                    channels=CHANNELS_V4,
                    model={k: v.cpu() for k, v in s_net.state_dict().items()},
                    report=tier_report,
                ),
            )
            export_student_onnx(s_net, tier_dir, tier, s_arch, tier_report, last_sample_obs, last_sample_mask)
            summary[tier] = tier_report
            print(
                f"[天梯报告] {tier:6s} ({s_arch:8s}, {tier_report['params']/1e6:.2f}M) | "
                f"vs Gen0: {vs_gen0['meanNet']:+.3f} (胡{vs_gen0['winRate']*100:.1f}% 铳{vs_gen0['dealInRate']*100:.1f}%) | "
                f"vs Gen4 镜像: {mirror_vs_gen4:+.3f} (1v3={vs_t_1v3['meanNet']:+.3f}, 3v1={vs_t_3v1['meanNet']:+.3f})",
                flush=True,
            )

        (args.out / "ladder_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        (args.out / "distill_history.json").write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n[Distill] 全部三档蒸馏、校验与导出完成！输出目录:", args.out, flush=True)


if __name__ == "__main__":
    main()
