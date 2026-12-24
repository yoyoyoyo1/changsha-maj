"""长沙麻将 M1.5 数据读取和跨语言校验。只依赖 NumPy，不导入游戏或训练框架。"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ACTION_IDS = {
    "discard": 0, "ting": 27, "an_gang": 54, "bu_gang": 81, "kai_shai": 108, "midway_sixi": 135,
    "chi_low": 162, "chi_middle": 163, "chi_high": 164, "peng": 165, "gang": 166, "hu": 167,
    "pass": 168, "qishou_hu": 169, "haidi": 170,
}
ORACLE_CHANNELS = 16
ORACLE_CHANNELS_V4 = 19


def require(condition, message):
    """校验失败时立即停止，不能在 Python 优化模式下跳过检查。"""
    if not condition:
        raise ValueError(message)


def read_manifest(root):
    """核对版本、尺寸与整局切分，同时兼容 V1 (64ch/384B)、V2 (80ch/672B)、V3 (92ch/996B) 与 V4 (108ch/1428B)。"""
    meta = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
    keys = ("featureVersion", "actionVersion", "channels", "tiles", "actionCount", "rowBytes")
    spec = [meta[k] for k in keys]
    require(
        spec in ([1, 1, 64, 27, 171, 384], [2, 1, 80, 27, 171, 672], [3, 1, 92, 27, 171, 996], [4, 1, 108, 27, 171, 1428]),
        f"数据版本或维度不匹配: {spec}",
    )
    require(meta["actionIds"] == ACTION_IDS, "动作编号不匹配")
    require(meta["phases"] == ["qishou", "discard", "react", "haidi"], "阶段定义不匹配")
    require(0 < meta["trainGames"] < meta["games"], "训练集或验证集为空")
    offset = 0
    for item in meta["shards"]:
        require(0 < item["games"] <= 1250 and item["samples"] >= item["games"], "分片大小异常")
        end = offset + item["games"]
        split = "train" if offset < meta["trainGames"] else "valid"
        require(item["seed"] == meta["first"] + offset and item["offset"] == offset, "种子不连续")
        require(item["split"] == split and not offset < meta["trainGames"] < end, "分片跨越数据集边界")
        require(item["file"] == f"actor/{split}-{item['seed']}.bin.gz", "分片路径不匹配")
        offset = end
    require(offset == meta["games"], "局数异常")
    return meta


def read_shard(root, item, width=384, verify=False):
    """一次只解压一个分片，可选择验证文件大小与 SHA-256。"""
    path = Path(root) / item["file"]
    if verify:
        require(path.stat().st_size == item["bytes"], f"{path} 长度异常")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == item["sha256"], f"{path} 校验失败")
    with gzip.open(path, "rb") as stream:
        data = stream.read()
    require(len(data) == item["samples"] * width, f"{path} 记录数量不符")
    return np.frombuffer(data, dtype=np.uint8).reshape(-1, width)


def unpack(rows):
    """只从第 12 字节起解码公开输入，按行宽自动解码 V1 (384B/64ch)、V2 (672B/80ch)、V3 (996B/92ch) 或 V4 (1428B/108ch)。"""
    size, width = rows.shape
    is_v4 = width == 1428
    is_v3 = width in (996, 1428)
    is_v2 = width in (672, 996, 1428)
    require(width in (384, 672, 996, 1428), f"公开记录长度异常: {width}")
    channels = 108 if is_v4 else (92 if is_v3 else (80 if is_v2 else 64))
    mask = np.unpackbits(rows[:, 12:34], axis=1, bitorder="little", count=171)
    x = np.empty((size, channels, 27), dtype=np.float32)
    planes = rows[:, 60:384].reshape(-1, 12, 27)
    card = planes[:, 0]
    for i in range(4):
        x[:, i] = (card & 7) > i
    x[:, 4] = (4 - ((card >> 3) & 7)) / 4
    x[:, 5] = (card >> 6) & 1
    x[:, 6] = card >> 7
    ranks = np.arange(27)
    x[:, 7] = ranks % 3 == 1
    x[:, 8] = (ranks % 9) / 8
    for suit in range(3):
        x[:, 9 + suit] = ranks // 9 == suit

    # 本人、下家、对家、上家各有弃牌、时序、吃、碰、杠五个通道。
    for k in range(4):
        pos = 12 + k * 5
        river, group = planes[:, 1 + k], planes[:, 5 + k]
        x[:, pos] = (river & 7) / 4
        x[:, pos + 1] = (river >> 3) / 31
        x[:, pos + 2] = (group & 7) / 4
        x[:, pos + 3] = (group >> 3) & 1
        x[:, pos + 4] = (group >> 4) & 1
    x[:, 32] = planes[:, 9] / 14
    x[:, 33] = planes[:, 10] / 108
    x[:, 34] = planes[:, 11] / 255
    x[:, 35] = mask[:, :27] + mask[:, 27:54]

    # 广播对局条件，掩码使用与 TypeScript 相同的小端位序。
    x[:, 36:40] = (rows[:, 34:35] == np.arange(4))[:, :, None]
    x[:, 40:45] = (rows[:, 35:40] / np.array([1, 6, 55, 3, 3]))[:, :, None]
    scores = rows[:, 52:60].view("<i2")
    for k in range(4):
        pos = 45 + k * 4
        x[:, pos] = rows[:, 40+k:41+k] / 14
        x[:, pos+1] = rows[:, 44+k:45+k]
        x[:, pos+2] = rows[:, 48+k:49+k] / 4
        x[:, pos+3] = np.tanh(scores[:, k:k+1] / 64)
    x[:, 61] = mask[:, 167:168]
    x[:, 62] = mask[:, 168:169]
    x[:, 63] = mask[:, 108:135].any(axis=1, keepdims=True)

    if is_v2:
        v2 = rows[:, 384:654].reshape(-1, 10, 27)
        for k in range(4):
            td = v2[:, k]
            x[:, 64 + k] = (td & 7) / 4
            x[:, 68 + k] = (td >> 3) / 31
        x[:, 72] = v2[:, 4] / 14
        x[:, 73] = v2[:, 5] / 108
        x[:, 74] = v2[:, 6] / 14
        x[:, 75] = v2[:, 7] / 14
        x[:, 76] = v2[:, 8] / 14
        x[:, 77] = v2[:, 9] / 14
        opp_has = (planes[:, 2:5] & 7) > 0
        x[:, 78] = opp_has.sum(axis=1) / 3.0
        locked = (rows[:, 45:48] > 0)[:, :, None]
        any_locked = locked.any(axis=1)
        x[:, 79] = (any_locked & ((~locked) | opp_has).all(axis=1)).astype(np.float32)

    if is_v3:
        v3 = rows[:, 672:996].reshape(-1, 12, 27)
        scales = np.array([255.0, 255.0, 14.0, 108.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0], dtype=np.float32)[None, :, None]
        x[:, 80:92] = v3 / scales

    if is_v4:
        v4 = rows[:, 996:1428].reshape(-1, 16, 27)
        scales4 = np.array(
            [4.0, 4.0, 4.0, 4.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0, 255.0],
            dtype=np.float32,
        )[None, :, None]
        x[:, 92:108] = v4 / scales4

    action = rows[:, 6].astype(np.int64)
    delta = rows[:, 8:12].view("<i4").reshape(-1).astype(np.float32)
    return x, mask.astype(np.float32), action, delta


def unpack_oracle(oracle_rows):
    """解码 116B(16ch) 或 V4 128B(19ch 含三家精确听口位图) 离线 Oracle 行（仅供训练期 Critic/辅助头，绝不进入推理）。"""
    size, width = oracle_rows.shape
    require(width in (116, 128), f"Oracle 记录长度异常: {width}")
    has_waits = width == 128
    out_ch = ORACLE_CHANNELS_V4 if has_waits else ORACLE_CHANNELS
    hidden = oracle_rows[:, 8:116].reshape(size, 4, 27)
    ox = np.empty((size, out_ch, 27), dtype=np.float32)
    for k in range(3):
        own = hidden[:, k]
        cnt = own & 7
        pos = k * 4
        ox[:, pos] = cnt * 0.25
        ox[:, pos + 1] = cnt >= 2
        ox[:, pos + 2] = cnt >= 3
        ox[:, pos + 3] = (own >> 3) & 1
    wall = hidden[:, 3]
    for i in range(4):
        ox[:, 12 + i] = wall > i
    if has_waits:
        wait_u32 = np.ascontiguousarray(oracle_rows[:, 116:128]).view("<u4").reshape(size, 3)
        shifts = np.arange(27, dtype=np.uint32)[None, None, :]
        ox[:, 16:19] = ((wait_u32[:, :, None] >> shifts) & 1).astype(np.float32)
    return ox


def check_private(rows, oracle):
    """独立核对离线 Oracle 的行号与实体牌，不由监督训练数据加载器调用。"""
    require(np.array_equal(rows[:, :6], oracle[:, :6]), "公开记录与 Oracle 错行")
    hidden = oracle[:, 8:116].reshape(-1, 4, 27)
    total = ((rows[:, 60:87] >> 3) & 7).astype(np.int16)
    for seat in range(3):
        own = hidden[:, seat]
        total += (own & 7) + ((own >> 3) * 4)
    total += hidden[:, 3]
    require((total == 4).all(), "实体牌不守恒")
    require((hidden[:, 3].sum(1) == rows[:, 37]).all(), "墙牌数不匹配")
    if oracle.shape[1] == 128:
        wait_u32 = np.ascontiguousarray(oracle[:, 116:128]).view("<u4").reshape(-1, 3)
        require(((wait_u32 >> 27) == 0).all(), "V4 听口位图高位越界")


def verify_dataset(root, oracle=False):
    """全量检查掩码、种子、逐局步序和两端特征一致性，可附加隐私侧数据校验。"""
    root = Path(root)
    meta = read_manifest(root)
    if oracle:
        private = json.loads((root / "oracle.json").read_text(encoding="utf-8"))
        require(len(private["shards"]) == len(meta["shards"]), "Oracle 分片数不匹配")
    counts = np.zeros(171, dtype=np.int64)
    totals = {"train": 0, "valid": 0, "forced": 0}
    row_bytes = meta["rowBytes"]
    for i, part in enumerate(meta["shards"]):
        rows = read_shard(root, part, width=row_bytes, verify=True)
        seeds = rows[:, :4].view("<u4").reshape(-1)
        start = np.flatnonzero(rows[:, 4] == 0)
        expected = np.arange(part["seed"], part["seed"] + part["games"])
        require(np.array_equal(seeds[start], expected) and start[0] == 0, "起始局号不符")
        lengths = np.diff(np.append(start, len(rows)))
        require(np.array_equal(seeds, np.repeat(expected, lengths)), "分片种子串局")
        require(np.array_equal(rows[:, 4], np.arange(len(rows)) - np.repeat(start, lengths)), "步号不连续")
        require((rows[:, 5] < 4).all() and (rows[:, 34] < 4).all(), "座位或阶段越界")
        if not str(meta.get("teacher", "")).startswith("neural-"):
            require(((seeds + rows[:, 5].astype(np.uint64)) % 5 == rows[:, 7]).all(), "专家风格与座位不符")
        require((rows[:, 33] < 8).all(), "掩码填充位异常")
        # 同一局同一玩家的所有决策必须回填相同收益，四家均有行动时校验净分守恒。
        index = (seeds.astype(np.int64) - part["seed"]) * 4 + rows[:, 5]
        delta = rows[:, 8:12].view("<i4").reshape(-1)
        scores = np.zeros(part["games"] * 4, dtype=np.int64)
        scores[index] = delta
        require(np.array_equal(scores[index], delta), "同一玩家的收益标签不一致")
        complete = (np.bincount(index, minlength=len(scores)).reshape(-1, 4) > 0).all(1)
        require((scores.reshape(-1, 4)[complete].sum(1) == 0).all(), "结算不守恒")
        mask = np.unpackbits(rows[:, 12:34], axis=1, bitorder="little", count=171)
        require((rows[:, 6] < 171).all() and mask[np.arange(len(rows)), rows[:, 6]].all(), "专家标签越权")
        require((mask[:, :27] + mask[:, 27:54] <= 1).all(), "出牌动作重复")
        counts += np.bincount(rows[:, 6], minlength=171)
        totals[part["split"]] += len(rows)
        totals["forced"] += int((mask.sum(1) == 1).sum())

        # 每片第一条与 TypeScript 生成的完整张量逐项比较，再篡改元数据排查标签泄漏。
        x, legal, _, _ = unpack(rows[:1])
        np.testing.assert_allclose(x.flatten(), part["parity"]["x"], atol=1e-6, rtol=0)
        np.testing.assert_array_equal(legal.flatten(), part["parity"]["mask"])
        altered = rows[:1].copy()
        altered[:, :12] ^= 255
        x2, legal2, _, _ = unpack(altered)
        require(np.array_equal(x, x2) and np.array_equal(legal, legal2), "元数据进入模型特征")
        if oracle:
            item = private["shards"][i]
            require(item["file"] == part["file"].replace("actor/", "oracle/"), "Oracle 文件名不匹配")
            check_private(rows, read_shard(root, item, private.get("rowBytes", 116), True))
    require(np.array_equal(counts, meta["stats"]["actions"]), "标签分布不符")
    require(all(meta["stats"][key] == count for key, count in totals.items()), "样本数不符")
    print("数据校验通过", totals, "动作覆盖", int(np.count_nonzero(counts)), "/ 171")


def batches(root, meta, split, batch_size, epoch, worker=0, workers=1, include_oracle=False):
    """按整片分配加载进程，支持单目录或多目录混合分片，每轮重排训练片和片内样本。"""
    require(split in ("train", "valid") and batch_size > 0 and 0 <= worker < workers, "加载参数异常")
    root = Path(root)
    oracle_map = {}
    oracle_row_bytes_default = int(meta.get("oracleRowBytes", 116))
    if include_oracle and "_oracle_map" not in meta:
        private = json.loads((root / "oracle.json").read_text(encoding="utf-8"))
        oracle_row_bytes_default = int(private.get("rowBytes", 116))
        oracle_map = {item["file"].replace("oracle/", "actor/"): item for item in private["shards"]}
    elif include_oracle:
        oracle_map = meta["_oracle_map"]
    parts = [p for p in meta["shards"] if p["split"] == split]
    if split == "train":
        np.random.default_rng(epoch).shuffle(parts)
    row_bytes = meta["rowBytes"]
    for part in parts[worker::workers]:
        shard_root = Path(part.get("_root", root))
        rows = read_shard(shard_root, part, width=row_bytes)
        orows = None
        if include_oracle:
            okey = (str(shard_root), part["file"]) if "_oracle_map" in meta else part["file"]
            oitem = oracle_map[okey]
            orows = read_shard(shard_root, oitem, width=int(oitem.get("_rowBytes", oracle_row_bytes_default)))
            require(np.array_equal(rows[:, :6], orows[:, :6]), "公开记录与 Oracle 错行")
        if split == "train":
            order = np.random.default_rng([epoch, part["seed"]]).permutation(len(rows))
        for offset in range(0, len(rows), batch_size):
            batch = slice(offset, offset + batch_size)
            idx = order[batch] if split == "train" else batch
            item = unpack(rows[idx])
            if include_oracle:
                yield (*item, unpack_oracle(orows[idx]))
            else:
                yield item


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--oracle", action="store_true")
    args = parser.parse_args()
    verify_dataset(args.root, args.oracle)
