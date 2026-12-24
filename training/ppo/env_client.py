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

CHANNELS_V1 = 64
CHANNELS_V2 = 80
CHANNELS_V3 = 92
ORACLE_CHANNELS = 16
TILES = 27
ACTION_COUNT = 171


@dataclass
class BridgeStep:
    """一次批量推理请求与本步新完成的终局结算汇总。"""
    meta: np.ndarray        # int32 [M, 4]: (env_id, seat, role, forced)
    features: np.ndarray    # float32 [M, C, 27] (C=64 or 80)
    masks: np.ndarray       # float32 [M, 171]
    oracle: np.ndarray      # float32 [M, 16, 27]
    finished: np.ndarray    # int32 [F, 16]: (env_id, seed, s0..s3, winMask, dahuMask, loserSeat, isDraw, steps, train0..3_x1000, 0)
    step_total: int
    channels: int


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

        mask_count = m * ACTION_COUNT
        masks = np.frombuffer(raw, dtype="<f4", count=mask_count, offset=off).reshape(m, ACTION_COUNT).copy()
        off += mask_count * 4

        oracle_count = m * ORACLE_CHANNELS * TILES
        oracle = np.frombuffer(raw, dtype="<f4", count=oracle_count, offset=off).reshape(m, ORACLE_CHANNELS, TILES).copy()

        return BridgeStep(
            meta=meta,
            features=features,
            masks=masks,
            oracle=oracle,
            finished=finished,
            step_total=step_total,
            channels=channels,
        )

    def reset(
        self,
        num_envs: int,
        seed: int = 20261223,
        feature_version: int = 1,
        bird_count: int = 4,
        bird_counts: Optional[List[int]] = None,
        auto_reset: bool = True,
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
        metas, feats, masks, oracles, fins = [], [], [], [], []
        step_total = 0
        self._last_lens = []
        for part, off in zip(parts, offsets):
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
            if len(part.finished) > 0:
                fin = part.finished.copy()
                fin[:, 0] += off
                fins.append(fin)
        return BridgeStep(
            meta=np.concatenate(metas, axis=0) if metas else np.zeros((0, 4), dtype=np.int32),
            features=np.concatenate(feats, axis=0) if feats else np.zeros((0, channels, TILES), dtype=np.float32),
            masks=np.concatenate(masks, axis=0) if masks else np.zeros((0, ACTION_COUNT), dtype=np.float32),
            oracle=np.concatenate(oracles, axis=0) if oracles else np.zeros((0, ORACLE_CHANNELS, TILES), dtype=np.float32),
            finished=np.concatenate(fins, axis=0) if fins else np.zeros((0, 16), dtype=np.int32),
            step_total=step_total,
            channels=channels,
        )

    def reset(
        self,
        num_envs: int,
        seed: int = 20261223,
        feature_version: int = 1,
        bird_count: int = 4,
        bird_counts: Optional[List[int]] = None,
        auto_reset: bool = True,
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
