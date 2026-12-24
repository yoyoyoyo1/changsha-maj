"""Colab 监督冷启动。按整轮恢复训练，在验证集上选出最优策略并导出。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from dataset import batches, read_manifest, require, verify_dataset
from model import SCORE_SCALE, build_actor, build_critic, export_checked, two_hot_value_loss


class ShardBatches(IterableDataset):
    """把 NumPy 解包器桥接至 PyTorch，加载进程各自只持有当前分片。"""

    def __init__(self, args, meta, split, epoch):
        """保存可序列化的调度参数，不跨进程共享已解压文件。"""
        self.args, self.meta, self.split, self.epoch = args, meta, split, epoch

    def __iter__(self):
        """所有进程先得到同一片序，再按照进程编号分工。"""
        worker = get_worker_info()
        data_root = self.args.data[0] if isinstance(self.args.data, list) else self.args.data
        yield from batches(data_root, self.meta, self.split, self.args.batch_size, self.epoch,
                           worker.id if worker else 0, worker.num_workers if worker else 1,
                           include_oracle=self.args.oracle)


def lr_for_step(step, total_steps, base_lr, min_lr, schedule):
    """支持 constant 与 warmup+cosine 退火，适合在 Gen 1 3 轮基础上继续精训。"""
    if schedule == "constant" or total_steps <= 1:
        return base_lr
    warmup = max(1, int(total_steps * 0.05))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def run_epoch(args, meta, epoch, model, critic, device, optimizer, critic_opt, scaler, split,
              global_step=0, total_steps=1):
    """训练或验证一轮，在设备端累计指标，避免每步拷回预测。"""
    train = split == "train"
    gpu = device.type == "cuda"
    model.train(train)
    if critic is not None:
        critic.train(train)
    loader_kwargs = dict(batch_size=None, num_workers=args.workers, pin_memory=gpu)
    if args.workers > 0:
        loader_kwargs["prefetch_factor"] = 4
    loader = DataLoader(ShardBatches(args, meta, split, epoch), **loader_kwargs)
    sums = torch.zeros(12, dtype=torch.float64, device=device)
    is_v4_model = hasattr(model, "forward_train")
    is_v4_critic = critic is not None and hasattr(critic, "forward_dist")
    aux_wait_pw = torch.tensor(args.aux_wait_pos_weight, device=device, dtype=torch.float32)
    start = perf_counter()
    count = 0
    for step, batch in enumerate(loader, start=1):
        if args.oracle:
            x, mask, action, delta, ox = [item.to(device, non_blocking=gpu) for item in batch]
        else:
            x, mask, action, delta = [item.to(device, non_blocking=gpu) for item in batch]
            ox = None
        if train:
            cur_lr = lr_for_step(global_step, total_steps, args.lr, args.min_lr, args.schedule)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            if critic_opt is not None:
                for pg in critic_opt.param_groups:
                    pg["lr"] = cur_lr
            optimizer.zero_grad(set_to_none=True)
            if critic_opt is not None:
                critic_opt.zero_grad(set_to_none=True)
            global_step += 1

        # 半精度仅用于 CUDA 前向。策略损失忽略唯一动作，价值头学习全部决策；V4 额外挂载读河猜牌双辅助头与分布价值。
        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=gpu):
                if is_v4_model:
                    logits, value, _, val_logits, aux_hand_pred, aux_wait_logits = model.forward_train(x, mask)
                else:
                    logits, value, _ = model(x, mask)
                    val_logits = aux_hand_pred = aux_wait_logits = None
            free = mask.sum(1) > 1
            discards = (action < 54) & (mask[:, :54].sum(1) > 1)
            ce = F.cross_entropy(logits, action, reduction="none", label_smoothing=args.label_smoothing if train else 0.0)
            error = value[:, 0] - delta
            mse = (error / SCORE_SCALE).square()
            aux_hand_l = torch.zeros((), device=device)
            aux_wait_l = torch.zeros((), device=device)
            if is_v4_model:
                v_term = 0.4 * two_hot_value_loss(val_logits, delta)
                loss = ce.sum() / free.sum().clamp(min=1) + args.value_weight * v_term
                if ox is not None:
                    aux_hand_l = F.smooth_l1_loss(aux_hand_pred, ox[:, [0, 4, 8], :], beta=0.1)
                    loss = loss + args.aux_hand_coef * aux_hand_l
                    if ox.shape[1] >= 19:
                        aux_wait_l = F.binary_cross_entropy_with_logits(
                            aux_wait_logits, ox[:, 16:19, :], pos_weight=aux_wait_pw
                        )
                        loss = loss + args.aux_wait_coef * aux_wait_l
            else:
                loss = ce.sum() / free.sum().clamp(min=1) + args.value_weight * mse.mean()
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)

            if critic is not None and ox is not None:
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=gpu):
                    if is_v4_critic:
                        oval, oval_logits = critic.forward_dist(x, ox)
                    else:
                        oval = critic(x, ox)
                        oval_logits = None
                oerr = oval[:, 0] - delta
                omse = (oerr / SCORE_SCALE).square()
                o_loss = two_hot_value_loss(oval_logits, delta) if is_v4_critic else omse.mean()
                if train:
                    scaler.scale(o_loss).backward()
                    scaler.unscale_(critic_opt)
                    torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0)
                    scaler.step(critic_opt)
            else:
                oerr = torch.zeros_like(error)
                omse = torch.zeros_like(mse)

            if train:
                scaler.update()

        with torch.no_grad():
            right = logits.argmax(1) == action
            bsz = float(len(action))
            sums += torch.stack([ce.sum(), mse.sum(), error.abs().sum(), free.sum(), (right & free).sum(),
                                 discards.sum(), (right & discards).sum(), right.sum(),
                                 omse.sum(), oerr.abs().sum(), aux_hand_l * bsz, aux_wait_l * bsz])
            count += len(action)
        if step % 500 == 0:
            print(f"第 {epoch} 轮 {split} 已处理 {count:,} 条", flush=True)
        if args.smoke and step == 3:
            break

    require(count > 0 and (args.smoke or count == meta["stats"][split]), "样本重复或缺失")
    ce, mse, mae, free, hits, discards, correct, all_hits, omse_s, omae_s, ah_s, aw_s = sums.tolist()
    require(all(math.isfinite(i) for i in (ce, mse, mae, omse_s, omae_s, ah_s, aw_s)), "损失异常，请检查精度设置或学习率")
    metrics = dict(samples=count, policyCE=ce / max(1, free), valueMSE=mse * SCORE_SCALE**2 / count,
                   scoreMAE=mae / count, top1=all_hits / count, freeTop1=hits / max(1, free),
                   discardTop1=correct / max(1, discards), freeCount=int(free), discardCount=int(discards),
                   samplesPerSecond=round(count / (perf_counter() - start), 1))
    if critic is not None:
        metrics["oracleMSE"] = omse_s * SCORE_SCALE**2 / count
        metrics["oracleMAE"] = omae_s / count
    if is_v4_model and args.oracle:
        metrics["auxHandLoss"] = round(ah_s / count, 5)
        metrics["auxWaitLoss"] = round(aw_s / count, 5)
    return metrics, global_step


def save_checkpoint(path, data):
    """完整写入临时文件再替换，断开连接后仍可读取上次成功的检查点。"""
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def load_multi_meta(data_dirs, include_oracle=False):
    """合并一个或多个同协议版本的数据集清单（支持 Gen0 与强敌对打数据集按 50/50 混合冷启动）。"""
    metas = []
    oracle_map = {}
    oracle_row_bytes = 116
    base_keys = ("featureVersion", "actionVersion", "channels", "tiles", "actionCount", "actionIds", "rowBytes")
    for d in data_dirs:
        m = read_manifest(d)
        if metas:
            for k in base_keys:
                require(m[k] == metas[0][k], f"多数据集混训协议不一致 {k}: {m[k]} != {metas[0][k]}")
        for sh in m["shards"]:
            sh["_root"] = str(d)
        if include_oracle:
            opath = Path(d) / "oracle.json"
            require(opath.exists(), f"开启 --oracle 需要目录内包含 oracle.json: {d}")
            oj = json.loads(opath.read_text(encoding="utf-8"))
            oracle_row_bytes = int(oj.get("rowBytes", 116))
            for item in oj["shards"]:
                item["_rowBytes"] = oracle_row_bytes
                oracle_map[(str(d), item["file"].replace("oracle/", "actor/"))] = item
        metas.append(m)

    merged = dict(metas[0])
    merged["teacher"] = "+".join(dict.fromkeys(m["teacher"] for m in metas))
    merged["shards"] = [sh for m in metas for sh in m["shards"]]
    merged["stats"] = {
        "train": sum(m["stats"]["train"] for m in metas),
        "valid": sum(m["stats"]["valid"] for m in metas),
        "forced": sum(m["stats"]["forced"] for m in metas),
        "actions": [sum(m["stats"]["actions"][i] for m in metas) for i in range(merged["actionCount"])],
    }
    if include_oracle:
        merged["oracleRowBytes"] = oracle_row_bytes
        merged["_oracle_map"] = oracle_map
    manifest_hashes = "+".join(
        hashlib.sha256((Path(d) / "manifest.json").read_bytes()).hexdigest() for d in data_dirs
    )
    return merged, manifest_hashes


def main():
    """解析训练参数，恢复同一批数据的权重与优化器，在训练结束或恢复后执行导出。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, nargs="+", default=[Path(".")], help="支持传入多个同版本数据集混合冷启动")
    parser.add_argument("--out", type=Path, default=Path("runs/gen1"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=1e-4)
    parser.add_argument("--schedule", choices=("cosine", "constant"), default="cosine")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--value-weight", type=float, default=0.25)
    parser.add_argument("--aux-hand-coef", type=float, default=1.0, help="V4 读河猜三家暗手辅助头损失权重")
    parser.add_argument("--aux-wait-coef", type=float, default=0.25, help="V4 读河猜三家听口辅助头损失权重")
    parser.add_argument("--aux-wait-pos-weight", type=float, default=8.0, help="V4 听口稀疏正样本加权")
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument(
        "--arch",
        choices=("auto", "v1", "v2", "v3", "v4", "v4_lite", "v4_small", "v4_tiny"),
        default="auto",
        help="网络骨干：auto 按数据版本自动选，或显式指定 v4_lite/v4_small/v4_tiny",
    )
    parser.add_argument("--oracle", action="store_true", help="同时训练非对称 Oracle Critic，供 PPO 热启动")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    require(args.batch_size > 0 and args.epochs > 0 and args.workers >= 0, "训练参数异常")
    if args.smoke:
        require(not args.resume and not args.export_only, "冒烟测试请独立运行")
        args.epochs, args.workers, args.out = 1, 0, args.out / "smoke"
    data_dirs = args.data if isinstance(args.data, list) else [args.data]
    root, out = data_dirs[0], args.out
    out.mkdir(parents=True, exist_ok=True)
    last, best = out / "last.pt", out / "best.pt"
    require(args.resume or args.export_only or args.smoke or not (last.exists() or best.exists()),
            "输出目录已有权重，使用 --resume 或选择新目录")
    if not args.export_only:
        for d in data_dirs:
            verify_dataset(d, oracle=args.oracle)
    meta, manifest_hashes = load_multi_meta(data_dirs, include_oracle=args.oracle)
    fv = meta["featureVersion"]
    arch = ("v4" if fv == 4 else ("v3" if fv == 3 else ("v2" if fv == 2 else "v1"))) if args.arch == "auto" else args.arch
    identity = dict(manifestSHA256=manifest_hashes,
                    teacher=meta["teacher"], smoke=args.smoke, arch=arch, featureVersion=meta["featureVersion"])
    torch.manual_seed(20261223)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.export_only else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision("high")
    model = build_actor(arch, in_channels=meta["channels"]).to(device)
    critic = build_critic(arch, in_channels=meta["channels"]).to(device) if args.oracle else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0001)
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=args.lr, weight_decay=0.0001) if critic is not None else None
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    print("设备", device, "策略参数量", sum(p.numel() for p in model.parameters()),
          ("OracleCritic 参数量 " + str(sum(p.numel() for p in critic.parameters()))) if critic else "", flush=True)

    # 支持从已有 Gen 1 best.pt 热启动续训或追加 Oracle Critic 预训练。
    start, best_ce, history, global_step = 1, math.inf, [], 0
    if args.resume and last.exists() and not args.export_only:
        saved = torch.load(last, map_location="cpu", weights_only=True)
        require(saved["identity"] == identity and best.exists(), "数据版本已变或最优权重缺失")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        if critic is not None:
            if "critic" in saved:
                critic.load_state_dict(saved["critic"])
                if "criticOptimizer" in saved and critic_opt is not None:
                    critic_opt.load_state_dict(saved["criticOptimizer"])
            else:
                critic.init_from_actor(model)
        start, best_ce, history = saved["epoch"] + 1, saved["bestCE"], saved["history"]
        global_step = saved.get("globalStep", (start - 1) * math.ceil(meta["stats"]["train"] / args.batch_size))
        del saved
        print("恢复到第", start - 1, "轮")
    elif args.init_from is not None and not args.export_only:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=True)
        model.load_state_dict(init_ckpt["model"])
        if critic is not None:
            if "critic" in init_ckpt:
                critic.load_state_dict(init_ckpt["critic"])
            else:
                critic.init_from_actor(model)
        print("已从权重热启动:", args.init_from)

    steps_per_epoch = math.ceil(meta["stats"]["train"] / args.batch_size)
    total_steps = max(1, args.epochs * steps_per_epoch)
    if not args.export_only:
        for epoch in range(start, args.epochs + 1):
            metrics = {"epoch": epoch}
            metrics["train"], global_step = run_epoch(
                args, meta, epoch, model, critic, device, optimizer, critic_opt, scaler, "train",
                global_step=global_step, total_steps=total_steps,
            )
            print(epoch, "train", metrics["train"], flush=True)
            metrics["valid"], _ = run_epoch(
                args, meta, epoch, model, critic, device, optimizer, critic_opt, scaler, "valid",
                global_step=global_step, total_steps=total_steps,
            )
            print(epoch, "valid", metrics["valid"], flush=True)
            history.append(metrics)
            state = dict(identity=identity, arch=arch, featureVersion=meta["featureVersion"],
                         channels=meta["channels"], epoch=epoch, model=model.state_dict(), valid=metrics["valid"])
            if critic is not None:
                state["critic"] = critic.state_dict()
            if metrics["valid"]["policyCE"] < best_ce:
                best_ce = metrics["valid"]["policyCE"]
                save_checkpoint(best, state)
            last_state = dict(**state, bestCE=best_ce, globalStep=global_step,
                              optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), history=history)
            if critic_opt is not None:
                last_state["criticOptimizer"] = critic_opt.state_dict()
            save_checkpoint(last, last_state)
            (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    require(best.exists(), "没有可导出的模型，请先训练")
    saved = torch.load(best, map_location="cpu", weights_only=True)
    require(saved["identity"] == identity, "模型与数据版本不匹配")
    model.load_state_dict(saved["model"])
    export_checked(model, root, meta, out, dict(**identity, epoch=saved["epoch"], valid=saved["valid"],
                                                hasOracleCritic="critic" in saved),
                   filename="Model_V4_SL.onnx" if meta["featureVersion"] == 4 else (
                       "Model_V3_SL.onnx" if meta["featureVersion"] == 3 else ("Model_V2_SL.onnx" if arch == "v2" else "Model_Weak.onnx")))


if __name__ == "__main__":
    main()
