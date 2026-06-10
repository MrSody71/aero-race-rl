"""Быстрый прогон среды случайным агентом (headless, без обучения).

    python -m aerorace.demo --episodes 5
"""
from __future__ import annotations

import argparse

import numpy as np

from .config import EnvConfig
from .env import AeroRaceEnv
from . import physics_backend as pb


def run(episodes: int = 5, seed: int = 0) -> None:
    env = AeroRaceEnv(EnvConfig())
    rng = np.random.default_rng(seed)
    print(f"backend физики: {pb.BACKEND}")

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total, done = 0.0, False
        while not done:
            action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            done = terminated or truncated
        print(f"эпизод {ep:>2} | награда {total:8.2f} | ворот пройдено {info['gate_idx']}/{env.cfg.n_gates}")

    env.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Демо случайного агента AeroRace")
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    run(args.episodes, args.seed)


if __name__ == "__main__":
    main()
