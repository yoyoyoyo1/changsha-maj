"""使用已有强神经网络（如 Gen 3.8 / Gen 3.5 / Gen 3）在 GPU 向量环境中高速对局，导出 V4 (108ch + 19ch Oracle) 混训数据集。"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "colab"))
sys.path.insert(0, str(ROOT_DIR / "ppo"))

from dataset import ACTION_IDS, require  # noqa: E402
from env_client import (  # noqa: E402
    ACTION_COUNT,
    CHANNELS_V4,
    ORACLE_BYTES_MAP,
    ORACLE_CHANNELS_V4,
    ROW_BYTES_MAP,
    MultiProcessVecEnv,
)
from model import build_actor  # noqa: E402

SHARD_GAMES = 1250
PHASES = ["qishou", "discard", "react", "haidi"]


def infer_teacher_spec(ckpt_dict: dict) -> tuple[str, int]:
    sd = ckpt_dict["model"]
    ch = int(sd["body.0.weight"].shape[1])
    width = int(sd["body.0.weight"].shape[0])
    if ckpt_dict.get("arch") in ("v1", "v2", "v3", "v4"):
        arch = ckpt_dict["arch"]
    elif ch == 108 or "aux_hand.weight" in sd:
        arch = "v4"
    elif width >= 256:
        arch = "v3"
    elif width >= 192 or any(k.startswith("transformer.") for k in sd):
        arch = "v2"
    else:
        arch = "v1"
    return arch, ch


def atomic_write(path: Path, data: bytes | str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    if isinstance(data, str):
        tmp.write_text(data, encoding="utf-8")
    else:
        tmp.write_bytes(data)
    tmp.replace(path)


def export_neural_sl(args) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher_specs = []
    for tpath in args.teachers:
        if not tpath.is_file():
            continue
        ckpt = torch.load(tpath, map_location="cpu", weights_only=True)
        if "model" not in ckpt:
            continue
        arch, ch = infer_teacher_spec(ckpt)
        if ch > CHANNELS_V4:
            continue
        net = build_actor(arch, in_channels=ch).to(device).eval()
        net.load_state_dict(ckpt["model"])
        for p in net.parameters():
            p.requires_grad_(False)
        label = f"{tpath.parent.name}/{tpath.stem}"
        teacher_specs.append(dict(name=label, arch=arch, ch=ch, net=net))
        print(f"[NeuralSL] 已加载强敌老师 #{len(teacher_specs) - 1}: {label} ({arch}, {ch}ch) on {device}", flush=True)

    require(len(teacher_specs) > 0, "未加载到任何有效神经网络老师权重")
    out: Path = args.out
    for sub in ("actor", "oracle", "progress"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    bird_counts = [int(x.strip()) for x in args.bird_counts.split(",") if x.strip()]
    require(all(b in (0, 2, 4, 6) for b in bird_counts), "bird-counts 只支持 0,2,4,6")
    games = args.games
    first = args.seed
    train_games = games - max(1, games // 20)

    parts = []
    offset = 0
    while offset < games:
        split = "train" if offset < train_games else "valid"
        size = min(SHARD_GAMES, (train_games if split == "train" else games) - offset)
        parts.append(dict(split=split, seed=first + offset, offset=offset, games=size))
        offset += size

    rw = ROW_BYTES_MAP[CHANNELS_V4]
    ow = ORACLE_BYTES_MAP[CHANNELS_V4]
    chunk_limit = max(64, min(SHARD_GAMES, args.num_envs))
    t0 = perf_counter()
    total_samples = 0

    with MultiProcessVecEnv(args.repo, workers=args.env_workers, table_path=args.table) as env:
        for p_idx, part in enumerate(parts, start=1):
            name = f"{part['split']}-{part['seed']}"
            meta_file = out / "progress" / f"{name}.json"
            if args.resume and meta_file.is_file():
                prev = json.loads(meta_file.read_text(encoding="utf-8"))
                af = out / prev.get("actor", {}).get("file", "")
                of = out / prev.get("oracle", {}).get("file", "")
                if (
                    prev.get("version") == 4
                    and prev.get("part") == part
                    and af.is_file()
                    and of.is_file()
                    and hashlib.sha256(af.read_bytes()).hexdigest() == prev["actor"]["sha256"]
                    and hashlib.sha256(of.read_bytes()).hexdigest() == prev["oracle"]["sha256"]
                ):
                    total_samples += prev["samples"]
                    continue

            shard_rows_list = []
            shard_oracles_list = []
            shard_actions = [0] * ACTION_COUNT
            shard_forced = 0
            parity_sample = None

            num_k = len(teacher_specs)
            for sub_off in range(0, part["games"], chunk_limit):
                c_len = min(chunk_limit, part["games"] - sub_off)
                seeds = [part["seed"] + sub_off + i for i in range(c_len)]
                dealers = [(part["offset"] + sub_off + i) % 4 for i in range(c_len)]
                kamos = [((part["offset"] + sub_off + i) % 8) < 4 for i in range(c_len)]
                b_list = [bird_counts[(part["offset"] + sub_off + i) % len(bird_counts)] for i in range(len(bird_counts))]

                # 半数镜像纯对局 + 半数混合强敌互搏，覆盖同风格内战与跨风格博弈
                seat_teacher = np.empty((c_len, 4), dtype=np.int32)
                for i in range(c_len):
                    if num_k == 1:
                        seat_teacher[i, :] = 0
                    elif (i & 1) == 0:
                        seat_teacher[i, :] = (seeds[i] // 2) % num_k
                    else:
                        for s in range(4):
                            seat_teacher[i, s] = (seeds[i] + s) % num_k

                open_trajs: dict[int, list[tuple[np.ndarray, np.ndarray, int]]] = {i: [] for i in range(c_len)}
                finished_flags = [False] * c_len
                step = env.reset(
                    num_envs=c_len,
                    seed=seeds[0],
                    feature_version=4,
                    bird_counts=b_list,
                    auto_reset=False,
                    include_raw=True,
                    modes=[[0, 0, 0, 0]] * c_len,
                    seeds=seeds,
                    dealers=dealers,
                    kamo_modes=kamos,
                )

                def flush_finished(fin_arr: np.ndarray) -> None:
                    for row in fin_arr:
                        eid = int(row[0])
                        finished_flags[eid] = True
                        scores = [int(row[2 + s]) for s in range(4)]
                        steps = open_trajs[eid]
                        if not steps:
                            continue
                        ar = np.stack([x[0] for x in steps], axis=0)
                        oo = np.stack([x[1] for x in steps], axis=0)
                        seats = np.fromiter((x[2] for x in steps), dtype=np.int64, count=len(steps))
                        deltas = np.array([scores[s] for s in seats], dtype="<i4")
                        ar[:, 8:12] = deltas.view(np.uint8).reshape(-1, 4)
                        shard_rows_list.append(ar)
                        shard_oracles_list.append(oo)
                        open_trajs[eid] = []

                flush_finished(step.finished)
                while len(step.meta) > 0:
                    m_len = len(step.meta)
                    eids = step.meta[:, 0]
                    seats = step.meta[:, 1]
                    forced = step.meta[:, 3]
                    t_ids = seat_teacher[eids, seats]
                    actions = np.zeros(m_len, dtype=np.int32)

                    with torch.no_grad():
                        for tid, spec in enumerate(teacher_specs):
                            idx = np.flatnonzero(t_ids == tid)
                            if len(idx) == 0:
                                continue
                            lx = torch.from_numpy(step.features[idx][:, :spec["ch"], :]).to(device)
                            lm = torch.from_numpy(step.masks[idx]).to(device)
                            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                                logits, _, _ = spec["net"](lx, lm)
                            masked = logits.float().masked_fill(lm < 0.5, -1e9)
                            if args.temperature > 0.0:
                                logp = torch.log_softmax(masked / args.temperature, dim=-1)
                                probs = logp.exp() * lm
                                probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
                                chosen = torch.multinomial(probs, num_samples=1).squeeze(-1)
                            else:
                                chosen = masked.argmax(dim=-1)
                            actions[idx] = chosen.cpu().numpy()

                    raw_r = step.raw_rows.copy()
                    raw_o = step.raw_oracles.copy()
                    raw_r[:, 6] = actions.astype(np.uint8)
                    raw_r[:, 7] = t_ids.astype(np.uint8)

                    for row_i in range(m_len):
                        act_id = int(actions[row_i])
                        shard_actions[act_id] += 1
                        if forced[row_i]:
                            shard_forced += 1
                        eid = int(eids[row_i])
                        s = int(seats[row_i])
                        if parity_sample is None and int(seeds[eid]) == part["seed"] and int(raw_r[row_i, 4]) == 0:
                            parity_sample = dict(
                                x=step.features[row_i].flatten().tolist(),
                                mask=step.masks[row_i].flatten().tolist(),
                            )
                        open_trajs[eid].append((raw_r[row_i], raw_o[row_i], s))

                    step = env.step(actions)
                    flush_finished(step.finished)

                require(all(finished_flags), "存在未正常终局的牌局")

            all_rows = np.concatenate(shard_rows_list, axis=0)
            all_oracles = np.concatenate(shard_oracles_list, axis=0)
            seed_col = all_rows[:, :4].view("<u4").reshape(-1).astype(np.int64)
            step_col = all_rows[:, 4].astype(np.int64)
            order = np.lexsort((step_col, seed_col))
            all_rows = np.ascontiguousarray(all_rows[order])
            all_oracles = np.ascontiguousarray(all_oracles[order])

            # 精确记录排序后首条记录对应的 TS Parity（直接与 TS unpackPublicV4 对齐）
            require(parity_sample is not None, f"分片 {name} 缺失首条 Parity")
            actor_gz = gzip.compress(all_rows.tobytes(), compresslevel=3)
            oracle_gz = gzip.compress(all_oracles.tobytes(), compresslevel=3)
            actor_rel = f"actor/{name}.bin.gz"
            oracle_rel = f"oracle/{name}.bin.gz"
            atomic_write(out / actor_rel, actor_gz)
            atomic_write(out / oracle_rel, oracle_gz)

            samples = len(all_rows)
            total_samples += samples
            actor_info = dict(file=actor_rel, bytes=len(actor_gz), sha256=hashlib.sha256(actor_gz).hexdigest())
            oracle_info = dict(file=oracle_rel, bytes=len(oracle_gz), sha256=hashlib.sha256(oracle_gz).hexdigest())
            atomic_write(
                meta_file,
                json.dumps(
                    dict(
                        part=part,
                        teacher=f"neural-{num_k}x",
                        version=4,
                        samples=samples,
                        forced=shard_forced,
                        actions=shard_actions,
                        actor=actor_info,
                        oracle=oracle_info,
                        parity=parity_sample,
                    )
                ),
            )
            if p_idx % 5 == 0 or p_idx == len(parts):
                rate = total_samples / max(1e-6, perf_counter() - t0)
                print(f"[NeuralSL] {p_idx}/{len(parts)} 分片 {name} ({part['games']}局, {samples}条) | 累计 {total_samples:,} 条 ({rate:.0f}/s)", flush=True)

    stats = dict(train=0, valid=0, forced=0, actions=[0] * ACTION_COUNT)
    actor_shards = []
    oracle_shards = []
    for part in parts:
        name = f"{part['split']}-{part['seed']}"
        meta = json.loads((out / "progress" / f"{name}.json").read_text(encoding="utf-8"))
        stats[part["split"]] += meta["samples"]
        stats["forced"] += meta["forced"]
        for i, n in enumerate(meta["actions"]):
            stats["actions"][i] += n
        info = {**part, "samples": meta["samples"]}
        actor_shards.append({**info, **meta["actor"], "parity": meta["parity"]})
        oracle_shards.append({**info, **meta["oracle"]})

    common = dict(
        teacher="neural-mix-v4",
        first=first,
        games=games,
        trainGames=train_games,
        featureVersion=4,
        actionVersion=1,
    )
    atomic_write(
        out / "manifest.json",
        json.dumps(
            dict(
                **common,
                channels=CHANNELS_V4,
                tiles=27,
                actionCount=ACTION_COUNT,
                actionIds=ACTION_IDS,
                phases=PHASES,
                rowBytes=rw,
                stats=stats,
                shards=actor_shards,
            )
        ) + "\n",
    )
    atomic_write(
        out / "oracle.json",
        json.dumps(dict(**common, rowBytes=ow, oracleChannels=ORACLE_CHANNELS_V4, shards=oracle_shards)) + "\n",
    )
    print(f"[NeuralSL] 完成: {out} | 训练={stats['train']:,} 验证={stats['valid']:,} 动作覆盖={sum(x > 0 for x in stats['actions'])}/171", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--table", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--teachers", type=Path, nargs="+", required=True)
    parser.add_argument("--games", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20361224)
    parser.add_argument("--bird-counts", type=str, default="0,2,4,6")
    parser.add_argument("--temperature", type=float, default=0.0, help="0=贪婪老师最优动作；>0 轻量温度采样")
    parser.add_argument("--env-workers", type=int, default=4)
    parser.add_argument("--num-envs", type=int, default=625)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    export_neural_sl(args)


if __name__ == "__main__":
    main()
