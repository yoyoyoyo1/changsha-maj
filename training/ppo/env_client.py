"""Python <-> Node.js 多进程并行二进制向量化对局客户端（兼容 V1 64ch / V2 80ch，仅依赖 NumPy）。"""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import struct
import subprocess
from typing import List, Optional

import numpy as np

OP_RESET = 1
OP_STEP = 2
OP_SHUTDOWN = 3
OP_BRANCH_START = 4
OP_BRANCH_STEP = 5

CHANNELS_V1 = 64
CHANNELS_V2 = 80
CHANNELS_V3 = 92
CHANNELS_V4 = 108
CHANNELS_V5 = 136
CHANNELS_V6 = 164
SEQ_LEN_V5 = 32
SEQ_DIM_V5 = 35
LABEL5_WIDTH = 60
ORACLE_CHANNELS = 16
ORACLE_CHANNELS_V4 = 19
ROW_BYTES_MAP = {64: 384, 80: 672, 92: 996, 108: 1428, 136: 2184, 164: 2940}
ORACLE_BYTES_MAP = {64: 116, 80: 116, 92: 116, 108: 128, 136: 128, 164: 128}
TILES = 27
ACTION_COUNT = 171


@dataclass
class BridgeStep:
    """一次批量推理请求与本步新完成的终局结算汇总。"""
    meta: np.ndarray        # int32 [M, 4]: (env_id, seat, role, forced)
    features: np.ndarray    # float32 [M, C, 27] (C=64/80/92/108/136)
    masks: np.ndarray       # float32 [M, 171]
    oracle: np.ndarray      # float32 [M, 16/19, 27]
    finished: np.ndarray    # int32 [F, 16]: (env_id, seed, s0..s3, winMask, dahuMask, loserSeat, isDraw, steps, train0..3_x1000, 0)
    step_total: int
    channels: int
    events: Optional[np.ndarray] = None      # float32 [M, 32, 35] (V5)
    raw_rows: Optional[np.ndarray] = None
    raw_oracles: Optional[np.ndarray] = None
    labels41: Optional[np.ndarray] = None
    labels5: Optional[np.ndarray] = None     # float32 [M, 59] (Gen 5)
    worker_ids: Optional[np.ndarray] = None  # int32 [M]


@dataclass
class BranchStep:
    """1 圈真实分支推演单步返回：活跃待推理分支 + 新结算的终局/Critic 截断叶子。"""
    active_meta: np.ndarray      # int32 [M, 2]: (global_branch_idx, seat)
    active_features: np.ndarray  # float32 [M, 136, 27]
    active_events: np.ndarray    # float32 [M, 32, 35]
    active_masks: np.ndarray     # float32 [M, 171]
    leaf_meta: np.ndarray        # int32 [L, 4]: (global_branch_idx, doneType[1=term,2=critic], stepsTaken, termScoreX1000)
    leaf_features: np.ndarray    # float32 [C, 136, 27]
    leaf_events: np.ndarray      # float32 [C, 32, 35]
    leaf_oracle: np.ndarray      # float32 [C, 19, 27]


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        data = stream.read(remaining)
        if not data:
            raise EOFError(f"ppoBridge 意外关闭（还差 {remaining} 字节）")
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


class MahjongVecEnv:
    """管理单个 Node.js ppoBridge 子进程，提供高吞吐批量 reset/step 接口。"""

    def __init__(self, repo_root: Path, table_path: Optional[Path] = None, node_bin: str = "node"):
        bridge = Path(repo_root) / "scripts" / "nanikiru" / "ppoBridge.ts"
        if not bridge.is_file():
            raise FileNotFoundError(f"找不到对局桥脚本: {bridge}")
        cmd = [node_bin, str(bridge)]
        if table_path is not None:
            cmd.append(f"--table={table_path}")
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
            env=os.environ.copy(),
        )
        self._include_raw = False
        self._labels41 = os.environ.get("MAJ_GEN41_LABELS") == "1"
        self._labels5 = os.environ.get("MAJ_GEN5_LABELS") == "1"

    def _send(self, opcode: int, body: bytes) -> None:
        assert self.proc.stdin is not None
        frame = struct.pack("<IB", 1 + len(body), opcode) + body
        self.proc.stdin.write(frame)
        self.proc.stdin.flush()

    def _recv(self) -> BridgeStep:
        assert self.proc.stdout is not None
        header_len = struct.unpack("<I", _read_exact(self.proc.stdout, 4))[0]
        raw = _read_exact(self.proc.stdout, header_len)
        m, f, step_total, channels = struct.unpack_from("<IIII", raw, 0)
        off = 16

        fin_bytes = f * 64
        finished = np.frombuffer(raw, dtype="<i4", count=f * 16, offset=off).reshape(f, 16).copy()
        off += fin_bytes

        meta_bytes = m * 16
        meta = np.frombuffer(raw, dtype="<i4", count=m * 4, offset=off).reshape(m, 4).copy()
        off += meta_bytes

        feat_count = m * channels * TILES
        features = np.frombuffer(raw, dtype="<f4", count=feat_count, offset=off).reshape(m, channels, TILES).copy()
        off += feat_count * 4

        events = None
        if channels in (CHANNELS_V5, CHANNELS_V6):
            ev_count = m * SEQ_LEN_V5 * SEQ_DIM_V5
            events = np.frombuffer(raw, dtype="<f4", count=ev_count, offset=off).reshape(m, SEQ_LEN_V5, SEQ_DIM_V5).copy()
            off += ev_count * 4

        mask_count = m * ACTION_COUNT
        masks = np.frombuffer(raw, dtype="<f4", count=mask_count, offset=off).reshape(m, ACTION_COUNT).copy()
        off += mask_count * 4

        oracle_ch = ORACLE_CHANNELS_V4 if channels in (CHANNELS_V4, CHANNELS_V5, CHANNELS_V6) else ORACLE_CHANNELS
        oracle_count = m * oracle_ch * TILES
        oracle = np.frombuffer(raw, dtype="<f4", count=oracle_count, offset=off).reshape(m, oracle_ch, TILES).copy()
        off += oracle_count * 4

        raw_rows = None
        raw_oracles = None
        if self._include_raw:
            rw = ROW_BYTES_MAP[channels]
            ow = ORACLE_BYTES_MAP[channels]
            if off < len(raw):
                raw_rows = np.frombuffer(raw, dtype=np.uint8, count=m * rw, offset=off).reshape(m, rw).copy()
                off += m * rw
                raw_oracles = np.frombuffer(raw, dtype=np.uint8, count=m * ow, offset=off).reshape(m, ow).copy()
                off += m * ow
            else:
                raw_rows = np.zeros((0, rw), dtype=np.uint8)
                raw_oracles = np.zeros((0, ow), dtype=np.uint8)

        # 训练专用标签只在训练进程中传输，严禁拼入公开策略输入。
        labels41 = None
        labels5 = None
        if self._labels5 and channels in (CHANNELS_V5, CHANNELS_V6):
            labels5 = np.frombuffer(raw, dtype="<f4", count=m * LABEL5_WIDTH, offset=off).reshape(m, LABEL5_WIDTH).copy()
            off += m * LABEL5_WIDTH * 4
        elif self._labels41 and channels == CHANNELS_V4:
            width = 1 + TILES + ACTION_COUNT + 1
            labels41 = np.frombuffer(raw, dtype="<f4", count=m * width, offset=off).reshape(m, width).copy()
            off += m * width * 4
        if off != len(raw):
            raise ValueError(f"训练桥数据长度不匹配: parsed={off} total={len(raw)}")
        return BridgeStep(
            labels41=labels41,
            labels5=labels5,
            events=events,
            meta=meta,
            features=features,
            masks=masks,
            oracle=oracle,
            finished=finished,
            step_total=step_total,
            channels=channels,
            raw_rows=raw_rows,
            raw_oracles=raw_oracles,
        )

    def _recv_branch(self) -> BranchStep:
        assert self.proc.stdout is not None
        header_len = struct.unpack("<I", _read_exact(self.proc.stdout, 4))[0]
        raw = _read_exact(self.proc.stdout, header_len)
        m, l_cnt, c_cnt, ch = struct.unpack_from("<IIII", raw, 0)
        off = 16

        active_meta = np.frombuffer(raw, dtype="<i4", count=m * 2, offset=off).reshape(m, 2).copy()
        off += m * 8
        active_features = np.frombuffer(raw, dtype="<f4", count=m * ch * TILES, offset=off).reshape(m, ch, TILES).copy()
        off += m * ch * TILES * 4
        active_events = np.frombuffer(raw, dtype="<f4", count=m * SEQ_LEN_V5 * SEQ_DIM_V5, offset=off).reshape(m, SEQ_LEN_V5, SEQ_DIM_V5).copy()
        off += m * SEQ_LEN_V5 * SEQ_DIM_V5 * 4
        active_masks = np.frombuffer(raw, dtype="<f4", count=m * ACTION_COUNT, offset=off).reshape(m, ACTION_COUNT).copy()
        off += m * ACTION_COUNT * 4

        leaf_meta = np.frombuffer(raw, dtype="<i4", count=l_cnt * 4, offset=off).reshape(l_cnt, 4).copy()
        off += l_cnt * 16
        leaf_features = np.frombuffer(raw, dtype="<f4", count=c_cnt * ch * TILES, offset=off).reshape(c_cnt, ch, TILES).copy()
        off += c_cnt * ch * TILES * 4
        leaf_events = np.frombuffer(raw, dtype="<f4", count=c_cnt * SEQ_LEN_V5 * SEQ_DIM_V5, offset=off).reshape(c_cnt, SEQ_LEN_V5, SEQ_DIM_V5).copy()
        off += c_cnt * SEQ_LEN_V5 * SEQ_DIM_V5 * 4
        leaf_oracle = np.frombuffer(raw, dtype="<f4", count=c_cnt * ORACLE_CHANNELS_V4 * TILES, offset=off).reshape(c_cnt, ORACLE_CHANNELS_V4, TILES).copy()
        off += c_cnt * ORACLE_CHANNELS_V4 * TILES * 4
        if off != len(raw):
            raise ValueError(f"分支桥数据长度不匹配: parsed={off} total={len(raw)}")
        return BranchStep(
            active_meta=active_meta,
            active_features=active_features,
            active_events=active_events,
            active_masks=active_masks,
            leaf_meta=leaf_meta,
            leaf_features=leaf_features,
            leaf_events=leaf_events,
            leaf_oracle=leaf_oracle,
        )

    def branch_start(
        self,
        branches: list[dict],
        hand_estimates: Optional[dict[str, list[float]]] = None,
    ) -> BranchStep:
        payload: dict = {"branches": branches}
        if hand_estimates:
            payload["handEstimates"] = hand_estimates
        self._send(OP_BRANCH_START, json.dumps(payload).encode("utf-8"))
        return self._recv_branch()

    def branch_step(self, actions: np.ndarray) -> BranchStep:
        arr = np.ascontiguousarray(actions, dtype="<i4")
        self._send(OP_BRANCH_STEP, arr.tobytes())
        return self._recv_branch()

    def reset(
        self,
        num_envs: int,
        seed: int = 20261223,
        feature_version: int = 1,
        bird_count: int = 4,
        bird_counts: Optional[List[int]] = None,
        auto_reset: bool = True,
        include_raw: bool = False,
        modes: Optional[List[List[int]]] = None,
        seeds: Optional[List[int]] = None,
        dealers: Optional[List[int]] = None,
        kamo_modes: Optional[List[bool]] = None,
    ) -> BridgeStep:
        payload = {
            "numEnvs": int(num_envs),
            "seed": int(seed),
            "featureVersion": int(feature_version),
            "birdCount": int(bird_count),
            "autoReset": bool(auto_reset),
            "includeRaw": bool(include_raw),
        }
        if bird_counts is not None:
            payload["birdCounts"] = [int(b) for b in bird_counts]
        if modes is not None:
            payload["modes"] = modes
        if seeds is not None:
            payload["seeds"] = seeds
        if dealers is not None:
            payload["dealers"] = dealers
        if kamo_modes is not None:
            payload["kamoModes"] = kamo_modes
        self._include_raw = bool(include_raw)
        self._send(OP_RESET, json.dumps(payload).encode("utf-8"))
        return self._recv()

    def step(self, actions: np.ndarray) -> BridgeStep:
        arr = np.ascontiguousarray(actions, dtype="<i4")
        self._send(OP_STEP, arr.tobytes())
        return self._recv()

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                self._send(OP_SHUTDOWN, b"")
            except OSError:
                pass
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class MultiProcessVecEnv:
    """并发驱动多个 Node.js ppoBridge 进程（榨干 A100 多核 CPU，吞吐线性扩展 4~6 倍）。"""

    def __init__(self, repo_root: Path, workers: int = 1, table_path: Optional[Path] = None, node_bin: str = "node"):
        self.workers_count = max(1, int(workers))
        self.envs = [MahjongVecEnv(repo_root, table_path=table_path, node_bin=node_bin) for _ in range(self.workers_count)]
        self.pool = ThreadPoolExecutor(max_workers=self.workers_count) if self.workers_count > 1 else None
        self._offsets: list[int] = []
        self._counts: list[int] = []
        self._last_lens: list[int] = []

    def _merge(self, parts: list[BridgeStep], offsets: list[int]) -> BridgeStep:
        channels = parts[0].channels
        metas, feats, evs, masks, oracles, fins, wids = [], [], [], [], [], [], []
        r_rows, r_oracles = [], []
        has_raw = any(p.raw_rows is not None for p in parts)
        has_events = channels in (CHANNELS_V5, CHANNELS_V6)
        step_total = 0
        self._last_lens = []
        for wi, (part, off) in enumerate(zip(parts, offsets)):
            step_total += part.step_total
            m = len(part.meta)
            self._last_lens.append(m)
            if m > 0:
                meta = part.meta.copy()
                meta[:, 0] += off
                metas.append(meta)
                feats.append(part.features)
                if has_events and part.events is not None:
                    evs.append(part.events)
                masks.append(part.masks)
                oracles.append(part.oracle)
                wids.append(np.full(m, wi, dtype=np.int32))
                if has_raw and part.raw_rows is not None and part.raw_oracles is not None:
                    r_rows.append(part.raw_rows)
                    r_oracles.append(part.raw_oracles)
            if len(part.finished) > 0:
                fin = part.finished.copy()
                fin[:, 0] += off
                fins.append(fin)
        oracle_ch = ORACLE_CHANNELS_V4 if channels in (CHANNELS_V4, CHANNELS_V5, CHANNELS_V6) else ORACLE_CHANNELS
        raw_r = None
        raw_o = None
        if has_raw:
            rw = ROW_BYTES_MAP[channels]
            ow = ORACLE_BYTES_MAP[channels]
            raw_r = np.concatenate(r_rows, axis=0) if r_rows else np.zeros((0, rw), dtype=np.uint8)
            raw_o = np.concatenate(r_oracles, axis=0) if r_oracles else np.zeros((0, ow), dtype=np.uint8)
        return BridgeStep(
            labels41=np.concatenate([p.labels41 for p in parts]) if parts[0].labels41 is not None else None,
            labels5=np.concatenate([p.labels5 for p in parts]) if parts[0].labels5 is not None else None,
            events=(np.concatenate(evs, axis=0) if evs else np.zeros((0, SEQ_LEN_V5, SEQ_DIM_V5), dtype=np.float32)) if has_events else None,
            worker_ids=np.concatenate(wids, axis=0) if wids else np.zeros((0,), dtype=np.int32),
            meta=np.concatenate(metas, axis=0) if metas else np.zeros((0, 4), dtype=np.int32),
            features=np.concatenate(feats, axis=0) if feats else np.zeros((0, channels, TILES), dtype=np.float32),
            masks=np.concatenate(masks, axis=0) if masks else np.zeros((0, ACTION_COUNT), dtype=np.float32),
            oracle=np.concatenate(oracles, axis=0) if oracles else np.zeros((0, oracle_ch, TILES), dtype=np.float32),
            finished=np.concatenate(fins, axis=0) if fins else np.zeros((0, 16), dtype=np.int32),
            step_total=step_total,
            channels=channels,
            raw_rows=raw_r,
            raw_oracles=raw_o,
        )

    def _merge_branch(self, parts: list[BranchStep], id_maps: list[list[int]]) -> BranchStep:
        a_metas, a_feats, a_evs, a_masks = [], [], [], []
        l_metas, l_feats, l_evs, l_oracles = [], [], [], []
        self._branch_lens: list[int] = []
        for part, id_map in zip(parts, id_maps):
            m = len(part.active_meta)
            self._branch_lens.append(m)
            if m > 0:
                am = part.active_meta.copy()
                am[:, 0] = [id_map[int(i)] for i in am[:, 0]]
                a_metas.append(am)
                a_feats.append(part.active_features)
                a_evs.append(part.active_events)
                a_masks.append(part.active_masks)
            if len(part.leaf_meta) > 0:
                lm = part.leaf_meta.copy()
                lm[:, 0] = [id_map[int(i)] for i in lm[:, 0]]
                l_metas.append(lm)
            if len(part.leaf_features) > 0:
                l_feats.append(part.leaf_features)
                l_evs.append(part.leaf_events)
                l_oracles.append(part.leaf_oracle)
        return BranchStep(
            active_meta=np.concatenate(a_metas, axis=0) if a_metas else np.zeros((0, 2), dtype=np.int32),
            active_features=np.concatenate(a_feats, axis=0) if a_feats else np.zeros((0, CHANNELS_V5, TILES), dtype=np.float32),
            active_events=np.concatenate(a_evs, axis=0) if a_evs else np.zeros((0, SEQ_LEN_V5, SEQ_DIM_V5), dtype=np.float32),
            active_masks=np.concatenate(a_masks, axis=0) if a_masks else np.zeros((0, ACTION_COUNT), dtype=np.float32),
            leaf_meta=np.concatenate(l_metas, axis=0) if l_metas else np.zeros((0, 4), dtype=np.int32),
            leaf_features=np.concatenate(l_feats, axis=0) if l_feats else np.zeros((0, CHANNELS_V5, TILES), dtype=np.float32),
            leaf_events=np.concatenate(l_evs, axis=0) if l_evs else np.zeros((0, SEQ_LEN_V5, SEQ_DIM_V5), dtype=np.float32),
            leaf_oracle=np.concatenate(l_oracles, axis=0) if l_oracles else np.zeros((0, ORACLE_CHANNELS_V4, TILES), dtype=np.float32),
        )

    def branch_start(
        self,
        specs: list[tuple],
        max_steps: int = 10,
        opp_mode: str = "nn",
        hand_estimates: Optional[dict[tuple[int, int], list[float]]] = None,
        multi_circle: bool = False,
    ) -> BranchStep:
        """
        specs: [(worker_id, snap_id, action_id), ...] 或 [(worker_id, snap_id, action_id, determinize_seed), ...]，
        按 worker 并行克隆真实或无透视公开假设世界启动分支推演；multi_circle=True 推满 max_steps（约 4 圈）。
        """
        active_w = len(self._counts) if self._counts else self.workers_count
        per_w: list[list[dict]] = [[] for _ in range(active_w)]
        per_w_he: list[dict[str, list[float]]] = [{} for _ in range(active_w)]
        id_maps: list[list[int]] = [[] for _ in range(active_w)]
        for gidx, item in enumerate(specs):
            wid, snap_id, action_id = item[0], item[1], item[2]
            entry = {
                "snapId": int(snap_id),
                "actionId": int(action_id),
                "maxSteps": int(max_steps),
                "oppMode": opp_mode,
            }
            if multi_circle:
                entry["multiCircle"] = True
            if len(item) >= 4 and item[3] is not None:
                entry["determinizeSeed"] = int(item[3])
            per_w[wid].append(entry)
            id_maps[wid].append(gidx)
        if hand_estimates:
            for (wid, snap_id), vec in hand_estimates.items():
                if 0 <= int(wid) < active_w:
                    per_w_he[int(wid)][str(int(snap_id))] = vec
        self._branch_id_maps = id_maps

        def _call(i: int) -> BranchStep:
            return self.envs[i].branch_start(per_w[i], hand_estimates=per_w_he[i] or None)

        if self.pool is None or active_w == 1:
            parts = [_call(i) for i in range(active_w)]
        else:
            parts = list(self.pool.map(_call, range(active_w)))
        return self._merge_branch(parts, id_maps)

    def branch_step(self, actions: np.ndarray) -> BranchStep:
        active_w = len(self._branch_lens)
        slices = []
        cur = 0
        for n in self._branch_lens:
            slices.append(actions[cur:cur + n])
            cur += n

        def _call(i: int) -> BranchStep:
            if len(slices[i]) == 0:
                return BranchStep(
                    active_meta=np.zeros((0, 2), dtype=np.int32),
                    active_features=np.zeros((0, CHANNELS_V5, TILES), dtype=np.float32),
                    active_events=np.zeros((0, SEQ_LEN_V5, SEQ_DIM_V5), dtype=np.float32),
                    active_masks=np.zeros((0, ACTION_COUNT), dtype=np.float32),
                    leaf_meta=np.zeros((0, 4), dtype=np.int32),
                    leaf_features=np.zeros((0, CHANNELS_V5, TILES), dtype=np.float32),
                    leaf_events=np.zeros((0, SEQ_LEN_V5, SEQ_DIM_V5), dtype=np.float32),
                    leaf_oracle=np.zeros((0, ORACLE_CHANNELS_V4, TILES), dtype=np.float32),
                )
            return self.envs[i].branch_step(slices[i])

        if self.pool is None or active_w == 1:
            parts = [_call(i) for i in range(active_w)]
        else:
            parts = list(self.pool.map(_call, range(active_w)))
        return self._merge_branch(parts, self._branch_id_maps)

    def reset(
        self,
        num_envs: int,
        seed: int = 20261223,
        feature_version: int = 1,
        bird_count: int = 4,
        bird_counts: Optional[List[int]] = None,
        auto_reset: bool = True,
        include_raw: bool = False,
        modes: Optional[List[List[int]]] = None,
        seeds: Optional[List[int]] = None,
        dealers: Optional[List[int]] = None,
        kamo_modes: Optional[List[bool]] = None,
    ) -> BridgeStep:
        active_w = min(self.workers_count, num_envs)
        base, rem = divmod(num_envs, active_w)
        self._counts = [base + (1 if i < rem else 0) for i in range(active_w)]
        self._offsets = []
        cur = 0
        for c in self._counts:
            self._offsets.append(cur)
            cur += c

        def _call(i: int) -> BridgeStep:
            s, e = self._offsets[i], self._offsets[i] + self._counts[i]
            return self.envs[i].reset(
                num_envs=self._counts[i],
                seed=(seed + i * 1_000_003) & 0xFFFFFFFF,
                feature_version=feature_version,
                bird_count=bird_count,
                bird_counts=bird_counts,
                auto_reset=auto_reset,
                include_raw=include_raw,
                modes=modes[s:e] if modes is not None else None,
                seeds=seeds[s:e] if seeds is not None else None,
                dealers=dealers[s:e] if dealers is not None else None,
                kamo_modes=kamo_modes[s:e] if kamo_modes is not None else None,
            )

        if self.pool is None or active_w == 1:
            parts = [_call(i) for i in range(active_w)]
        else:
            parts = list(self.pool.map(_call, range(active_w)))
        return self._merge(parts, self._offsets)

    def step(self, actions: np.ndarray) -> BridgeStep:
        active_w = len(self._counts)
        slices = []
        cur = 0
        for n in self._last_lens:
            slices.append(actions[cur:cur + n])
            cur += n

        def _call(i: int) -> BridgeStep:
            return self.envs[i].step(slices[i])

        if self.pool is None or active_w == 1:
            parts = [_call(i) for i in range(active_w)]
        else:
            parts = list(self.pool.map(_call, range(active_w)))
        return self._merge(parts, self._offsets)

    def close(self) -> None:
        for env in self.envs:
            env.close()
        if self.pool is not None:
            self.pool.shutdown(wait=False)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
