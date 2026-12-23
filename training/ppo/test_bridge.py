"""本地端到端验证 Python <-> 多进程 Node.js ppoBridge（覆盖 V1 64ch + V2 80ch + 期望抓鸟去噪）。"""
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "training" / "ppo"))

from env_client import ACTION_COUNT, MultiProcessVecEnv, ORACLE_CHANNELS, TILES  # noqa: E402


def verify_version(feature_version: int, workers: int):
    table = REPO / "build" / "nanikiru" / "tables" / "suit-v1.bin"
    rng = np.random.default_rng(20261223 + feature_version)
    expected_ch = 80 if feature_version == 2 else 64
    modes = [[0, 0, 0, 0]] * 8 + [[0, 2, 2, 2]] * 8

    with MultiProcessVecEnv(REPO, workers=workers, table_path=table if table.is_file() else None) as env:
        t0 = perf_counter()
        step = env.reset(
            num_envs=16,
            seed=50000001 + feature_version * 1000,
            feature_version=feature_version,
            bird_counts=[0, 2, 4, 6],
            auto_reset=True,
            modes=modes,
        )
        total_decisions = 0
        total_rounds = 0
        while total_rounds < 32:
            m = len(step.meta)
            assert m > 0
            assert step.channels == expected_ch
            assert step.features.shape == (m, expected_ch, TILES)
            assert step.masks.shape == (m, ACTION_COUNT)
            assert step.oracle.shape == (m, ORACLE_CHANNELS, TILES)
            assert np.isfinite(step.features).all()
            assert np.isfinite(step.oracle).all()
            assert (step.oracle >= 0).all() and (step.oracle <= 1).all()
            assert (step.masks.sum(axis=1) >= 1).all()

            actions = np.empty(m, dtype=np.int32)
            for i in range(m):
                legal = np.flatnonzero(step.masks[i] > 0.5)
                actions[i] = int(rng.choice(legal))
            step = env.step(actions)
            total_decisions += step.step_total
            for row in step.finished:
                actual = row[2:6]
                denoised = row[11:15] / 1000.0
                assert int(actual.sum()) == 0, f"实际结算不守恒: {actual}"
                assert abs(float(denoised.sum())) < 0.02, f"去噪期望结算不守恒: {denoised}"
                total_rounds += 1
        sec = perf_counter() - t0
        print(
            f"[PPO Bridge V{feature_version} x{workers}w] OK: {total_rounds} 局 / {total_decisions} 决策, "
            f"吞吐 {total_decisions / sec:.0f} steps/s ({sec:.2f}s), 实际与去噪期望净分守恒均通过"
        )


def main():
    verify_version(feature_version=1, workers=2)
    verify_version(feature_version=2, workers=2)


if __name__ == "__main__":
    main()
