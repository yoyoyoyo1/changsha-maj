"""Python <-> Node.js 高吞吐二进制向量化对局 + 同随机数 (CRN) 反事实分支推演客户端。"""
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
OP_CRN_START = 4
OP_CRN_STEP = 5

CHANNELS_V6 = 164
CHANNELS_V7 = 176
ORACLE_CHANNELS = 19
LABEL6_WIDTH = 64
TILES = 27
ACTION_COUNT = 171


@dataclass
class BridgeStep:
    meta: np.ndarray            # int32 [M, 4]: (env_id, seat, role, forced)
    features: np.ndarray        # float32 [M, C, 27]
    masks: np.ndarray           # float32 [M, 171]
    oracle: np.ndarray          # float32 [M, 19, 27]
    finished: np.ndarray        # int32 [F, 16]
    step_total: int
    channels: int
    labels6: Optional[np.ndarray] = None    # float32 [M, 64]
    worker_ids: Optional[np.ndarray] = None # int32 [M]


@dataclass
class CrnStep:
    active_meta: np.ndarray      # int32 [M, 3]: (global_branch_idx, seat, role)
    active_features: np.ndarray  # float32 [M, C, 27]
    active_masks: np.ndarray     # float32 [M, 171]
    leaf_meta: np.ndarray        # int32 [L, 4]: (global_branch_idx, doneType[1=term,2=oracle], stepsTaken, scoreX1000)
    leaf_features: np.ndarray    # float32 [C, ch, 27]
    leaf_oracle: np.ndarray      # float32 [C, 19, 27]
    channels: int


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        data = stream.read(remaining)
        if not data:
            raise EOFError(f"exitBridge 意外关闭（还差 {remaining} 字节）")
        chunks.append(data)
        remaining -= len(data)
    return b"".join(chunks)


class ExitVecEnv:
    """单个 Node.js exitBridge.ts 子进程封装。"""

    def __init__(self, repo_root: Path, table_path: Optional[Path] = None, node_bin: str = "node"):
        bridge = Path(repo_root) / "scripts" / "nanikiru" / "exitBridge.ts"
        if not bridge.is_file():
            raise FileNotFoundError(f"找不到对局桥脚本: {bridge}")
        cmd = [node_bin, str(bridge)]
        if table_path is not None:
            cmd.append(f"--table={table_path}")
        self._labels6 = os.environ.get("MAJ_GEN6_LABELS") == "1"
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
            env=os.environ.copy(),
        )

    def _send(self, opcode: int, body: bytes) -> None:
        assert self.proc.stdin is not None
        frame = struct.pack("<IB", 1 + len(body), opcode) + body
        self.proc.stdin.write(frame)
        self.proc.stdin.flush()

    def _recv_game(self) -> BridgeStep:
        assert self.proc.stdout is not None
        header_len = struct.unpack("<I", _read_exact(self.proc.stdout, 4))[0]
        raw = _read_exact(self.proc.stdout, header_len)
        m, f, step_total, ch = struct.unpack_from("<IIII", raw, 0)
        off = 16

        finished = np.frombuffer(raw, dtype="<i4", count=f * 16, offset=off).reshape(f, 16).copy()
        off += f * 64
        meta = np.frombuffer(raw, dtype="<i4", count=m * 4, offset=off).reshape(m, 4).copy()
        off += m * 16
        features = np.frombuffer(raw, dtype="<f4", count=m * ch * TILES, offset=off).reshape(m, ch, TILES).copy()
        off += m * ch * TILES * 4
        masks = np.frombuffer(raw, dtype="<f4", count=m * ACTION_COUNT, offset=off).reshape(m, ACTION_COUNT).copy()
        off += m * ACTION_COUNT * 4
        oracle = np.frombuffer(raw, dtype="<f4", count=m * ORACLE_CHANNELS * TILES, offset=off).reshape(m, ORACLE_CHANNELS, TILES).copy()
        off += m * ORACLE_CHANNELS * TILES * 4

        labels6 = None
        if self._labels6:
            labels6 = np.frombuffer(raw, dtype="<f4", count=m * LABEL6_WIDTH, offset=off).reshape(m, LABEL6_WIDTH).copy()
            off += m * LABEL6_WIDTH * 4

        if off != len(raw):
            raise ValueError(f"exitBridge 数据长度不匹配: parsed={off} total={len(raw)}")
        return BridgeStep(
            meta=meta,
            features=features,
            masks=masks,
            oracle=oracle,
            finished=finished,
            step_total=step_total,
            channels=ch,
            labels6=labels6,
        )

    def _recv_crn(self) -> CrnStep:
        assert self.proc.stdout is not None
        header_len = struct.unpack("<I", _read_exact(self.proc.stdout, 4))[0]
        raw = _read_exact(self.proc.stdout, header_len)
        m, l_cnt, c_cnt, ch = struct.unpack_from("<IIII", raw, 0)
        off = 16

        active_meta = np.frombuffer(raw, dtype="<i4", count=m * 3, offset=off).reshape(m, 3).copy()
        off += m * 12
        active_features = np.frombuffer(raw, dtype="<f4", count=m * ch * TILES, offset=off).reshape(m, ch, TILES).copy()
        off += m * ch * TILES * 4
        active_masks = np.frombuffer(raw, dtype="<f4", count=m * ACTION_COUNT, offset=off).reshape(m, ACTION_COUNT).copy()
        off += m * ACTION_COUNT * 4

        leaf_meta = np.frombuffer(raw, dtype="<i4", count=l_cnt * 4, offset=off).reshape(l_cnt, 4).copy()
        off += l_cnt * 16
        leaf_features = np.frombuffer(raw, dtype="<f4", count=c_cnt * ch * TILES, offset=off).reshape(c_cnt, ch, TILES).copy()
        off += c_cnt * ch * TILES * 4
        leaf_oracle = np.frombuffer(raw, dtype="<f4", count=c_cnt * ORACLE_CHANNELS * TILES, offset=off).reshape(c_cnt, ORACLE_CHANNELS, TILES).copy()
        off += c_cnt * ORACLE_CHANNELS * TILES * 4

        if off != len(raw):
            raise ValueError(f"CRN 分支桥数据长度不匹配: parsed={off} total={len(raw)}")
        return CrnStep(
            active_meta=active_meta,
            active_features=active_features,
            active_masks=active_masks,
            leaf_meta=leaf_meta,
            leaf_features=leaf_features,
            leaf_oracle=leaf_oracle,
            channels=ch,
        )

    def reset(
        self,
        num_envs: int,
        seed: int = 20261230,
        feature_version: int = 7,
        bird_counts: Optional[List[int]] = None,
        auto_reset: bool = False,
        save_snapshots: bool = False,
        max_snapshots: int = 4096,
        modes: Optional[List[List[int]]] = None,
        seeds: Optional[List[int]] = None,
        dealers: Optional[List[int]] = None,
        kamo_modes: Optional[List[bool]] = None,
    ) -> BridgeStep:
        payload = {
            "numEnvs": int(num_envs),
            "seed": int(seed),
            "featureVersion": int(feature_version),
            "birdCounts": [int(b) for b in (bird_counts or [2])],
            "autoReset": bool(auto_reset),
            "saveSnapshots": bool(save_snapshots),
            "maxSnapshots": int(max_snapshots),
        }
        if modes is not None:
            payload["modes"] = modes
        if seeds is not None:
            payload["seeds"] = seeds
        if dealers is not None:
            payload["dealers"] = dealers
        if kamo_modes is not None:
            payload["kamoModes"] = kamo_modes
        self._send(OP_RESET, json.dumps(payload).encode("utf-8"))
        return self._recv_game()

    def step(self, actions: np.ndarray) -> BridgeStep:
        arr = np.ascontiguousarray(actions, dtype="<i4")
        self._send(OP_STEP, arr.tobytes())
        return self._recv_game()

    def crn_start(self, jobs: list[dict], feature_version: int = 7) -> CrnStep:
        payload = {"featureVersion": int(feature_version), "jobs": jobs}
        self._send(OP_CRN_START, json.dumps(payload).encode("utf-8"))
        return self._recv_crn()

    def crn_step(self, actions: np.ndarray) -> CrnStep:
        arr = np.ascontiguousarray(actions, dtype="<i4")
        self._send(OP_CRN_STEP, arr.tobytes())
        return self._recv_crn()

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


class MultiProcessExitEnv:
    """并发驱动多个 Node.js exitBridge 进程，同时支持对局采集与 CRN 反事实分支推演。"""

    def __init__(self, repo_root: Path, workers: int = 1, table_path: Optional[Path] = None, node_bin: str = "node"):
        self.workers_count = max(1, int(workers))
        self.envs = [ExitVecEnv(repo_root, table_path=table_path, node_bin=node_bin) for _ in range(self.workers_count)]
        self.pool = ThreadPoolExecutor(max_workers=self.workers_count) if self.workers_count > 1 else None
        self._offsets: list[int] = []
        self._counts: list[int] = []
        self._last_lens: list[int] = []
        self._crn_lens: list[int] = []
        self._crn_offsets: list[int] = []
        self._crn_channels: int = CHANNELS_V7

    def _merge_game(self, parts: list[BridgeStep], offsets: list[int]) -> BridgeStep:
        ch = parts[0].channels
        metas, feats, masks, oracles, fins, wids, lbls = [], [], [], [], [], [], []
        has_lbl = parts[0].labels6 is not None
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
                masks.append(part.masks)
                oracles.append(part.oracle)
                wids.append(np.full(m, wi, dtype=np.int32))
                if has_lbl and part.labels6 is not None:
                    lbls.append(part.labels6)
            if len(part.finished) > 0:
                fin = part.finished.copy()
                fin[:, 0] += off
                fins.append(fin)
        return BridgeStep(
            meta=np.concatenate(metas, axis=0) if metas else np.zeros((0, 4), dtype=np.int32),
            features=np.concatenate(feats, axis=0) if feats else np.zeros((0, ch, TILES), dtype=np.float32),
            masks=np.concatenate(masks, axis=0) if masks else np.zeros((0, ACTION_COUNT), dtype=np.float32),
            oracle=np.concatenate(oracles, axis=0) if oracles else np.zeros((0, ORACLE_CHANNELS, TILES), dtype=np.float32),
            finished=np.concatenate(fins, axis=0) if fins else np.zeros((0, 16), dtype=np.int32),
            step_total=step_total,
            channels=ch,
            labels6=(np.concatenate(lbls, axis=0) if lbls else np.zeros((0, LABEL6_WIDTH), dtype=np.float32)) if has_lbl else None,
            worker_ids=np.concatenate(wids, axis=0) if wids else np.zeros((0,), dtype=np.int32),
        )

    def _merge_crn(self, parts: list[CrnStep], offsets: list[int]) -> CrnStep:
        ch = self._crn_channels
        a_metas, a_feats, a_masks = [], [], []
        l_metas, l_feats, l_oracles = [], [], []
        self._crn_lens = []
        for part, boff in zip(parts, offsets):
            m = len(part.active_meta)
            self._crn_lens.append(m)
            if m > 0:
                am = part.active_meta.copy()
                am[:, 0] += boff
                a_metas.append(am)
                a_feats.append(part.active_features)
                a_masks.append(part.active_masks)
            if len(part.leaf_meta) > 0:
                lm = part.leaf_meta.copy()
                lm[:, 0] += boff
                l_metas.append(lm)
            if len(part.leaf_features) > 0:
                l_feats.append(part.leaf_features)
                l_oracles.append(part.leaf_oracle)
        return CrnStep(
            active_meta=np.concatenate(a_metas, axis=0) if a_metas else np.zeros((0, 3), dtype=np.int32),
            active_features=np.concatenate(a_feats, axis=0) if a_feats else np.zeros((0, ch, TILES), dtype=np.float32),
            active_masks=np.concatenate(a_masks, axis=0) if a_masks else np.zeros((0, ACTION_COUNT), dtype=np.float32),
            leaf_meta=np.concatenate(l_metas, axis=0) if l_metas else np.zeros((0, 4), dtype=np.int32),
            leaf_features=np.concatenate(l_feats, axis=0) if l_feats else np.zeros((0, ch, TILES), dtype=np.float32),
            leaf_oracle=np.concatenate(l_oracles, axis=0) if l_oracles else np.zeros((0, ORACLE_CHANNELS, TILES), dtype=np.float32),
            channels=ch,
        )

    def reset(
        self,
        num_envs: int,
        seed: int = 20261230,
        feature_version: int = 7,
        bird_counts: Optional[List[int]] = None,
        auto_reset: bool = False,
        save_snapshots: bool = False,
        max_snapshots: int = 4096,
        modes: Optional[List[List[int]]] = None,
        seeds: Optional[List[int]] = None,
        dealers: Optional[List[int]] = None,
        kamo_modes: Optional[List[bool]] = None,
    ) -> BridgeStep:
        active_w = min(self.workers_count, max(1, int(num_envs)))
        base, rem = divmod(int(num_envs), active_w)
        counts = [base + (1 if i < rem else 0) for i in range(active_w)]
        offsets = []
        cur = 0
        for c in counts:
            offsets.append(cur)
            cur += c
        self._counts = counts
        self._offsets = offsets
        per_w_snaps = max(64, (int(max_snapshots) + active_w - 1) // active_w)

        def _call(i: int) -> BridgeStep:
            c, off = counts[i], offsets[i]
            return self.envs[i].reset(
                num_envs=c,
                seed=(seed + off) & 0xFFFFFFFF,
                feature_version=feature_version,
                bird_counts=bird_counts,
                auto_reset=auto_reset,
                save_snapshots=save_snapshots,
                max_snapshots=per_w_snaps,
                modes=modes[off:off + c] if modes is not None else None,
                seeds=seeds[off:off + c] if seeds is not None else None,
                dealers=dealers[off:off + c] if dealers is not None else None,
                kamo_modes=kamo_modes[off:off + c] if kamo_modes is not None else None,
            )

        if self.pool is None or active_w == 1:
            parts = [_call(i) for i in range(active_w)]
        else:
            parts = list(self.pool.map(_call, range(active_w)))
        return self._merge_game(parts, offsets)

    def step(self, actions: np.ndarray) -> BridgeStep:
        active_w = len(self._last_lens)
        slices = []
        cur = 0
        for n in self._last_lens:
            slices.append(actions[cur:cur + n])
            cur += n

        def _call(i: int) -> BridgeStep:
            if len(slices[i]) == 0:
                return BridgeStep(
                    meta=np.zeros((0, 4), dtype=np.int32),
                    features=np.zeros((0, CHANNELS_V7, TILES), dtype=np.float32),
                    masks=np.zeros((0, ACTION_COUNT), dtype=np.float32),
                    oracle=np.zeros((0, ORACLE_CHANNELS, TILES), dtype=np.float32),
                    finished=np.zeros((0, 16), dtype=np.int32),
                    step_total=0,
                    channels=CHANNELS_V7,
                    labels6=np.zeros((0, LABEL6_WIDTH), dtype=np.float32) if self.envs[i]._labels6 else None,
                )
            return self.envs[i].step(slices[i])

        if self.pool is None or active_w == 1:
            parts = [_call(i) for i in range(active_w)]
        else:
            parts = list(self.pool.map(_call, range(active_w)))
        return self._merge_game(parts, self._offsets)

    def crn_start(self, jobs_by_worker: list[list[dict]], feature_version: int = 7) -> tuple[CrnStep, list[int]]:
        """并行启动多 worker 的 CRN 反事实推演，返回 (CrnStep, 每个 worker 的全局 branch 起始偏移)。"""
        active_w = len(jobs_by_worker)
        self._crn_channels = CHANNELS_V7 if feature_version == 7 else CHANNELS_V6
        offsets: list[int] = []
        cur = 0
        for wj in jobs_by_worker:
            offsets.append(cur)
            for j in wj:
                cur += len(j["actions"]) * int(j["wallShuffles"])
        self._crn_offsets = offsets

        def _call(i: int) -> CrnStep:
            if not jobs_by_worker[i]:
                return CrnStep(
                    active_meta=np.zeros((0, 3), dtype=np.int32),
                    active_features=np.zeros((0, self._crn_channels, TILES), dtype=np.float32),
                    active_masks=np.zeros((0, ACTION_COUNT), dtype=np.float32),
                    leaf_meta=np.zeros((0, 4), dtype=np.int32),
                    leaf_features=np.zeros((0, self._crn_channels, TILES), dtype=np.float32),
                    leaf_oracle=np.zeros((0, ORACLE_CHANNELS, TILES), dtype=np.float32),
                    channels=self._crn_channels,
                )
            return self.envs[i].crn_start(jobs_by_worker[i], feature_version=feature_version)

        if self.pool is None or active_w == 1:
            parts = [_call(i) for i in range(active_w)]
        else:
            parts = list(self.pool.map(_call, range(active_w)))
        return self._merge_crn(parts, offsets), offsets

    def crn_step(self, actions: np.ndarray) -> CrnStep:
        active_w = len(self._crn_lens)
        slices = []
        cur = 0
        for n in self._crn_lens:
            slices.append(actions[cur:cur + n])
            cur += n

        def _call(i: int) -> CrnStep:
            if len(slices[i]) == 0:
                return CrnStep(
                    active_meta=np.zeros((0, 3), dtype=np.int32),
                    active_features=np.zeros((0, self._crn_channels, TILES), dtype=np.float32),
                    active_masks=np.zeros((0, ACTION_COUNT), dtype=np.float32),
                    leaf_meta=np.zeros((0, 4), dtype=np.int32),
                    leaf_features=np.zeros((0, self._crn_channels, TILES), dtype=np.float32),
                    leaf_oracle=np.zeros((0, ORACLE_CHANNELS, TILES), dtype=np.float32),
                    channels=self._crn_channels,
                )
            return self.envs[i].crn_step(slices[i])

        if self.pool is None or active_w == 1:
            parts = [_call(i) for i in range(active_w)]
        else:
            parts = list(self.pool.map(_call, range(active_w)))
        return self._merge_crn(parts, self._crn_offsets)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=True)
        for env in self.envs:
            env.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
