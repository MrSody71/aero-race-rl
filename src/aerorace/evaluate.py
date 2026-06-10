"""Оценка обученной policy: метрики прохождения трассы.

    python -m aerorace.evaluate --model models/ppo_latest.zip --episodes 20

День 2: добавить время круга, доверительные интервалы, экспорт метрик в файл/график.
"""
from __future__ import annotations

import argparse

import numpy as np

from .config import EnvConfig
from .env import AeroRaceEnv


def evaluate(model_path: str, episodes: int = 20, seed: int = 1000) -> dict:
    from stable_baselines3 import PPO

    env = AeroRaceEnv(EnvConfig())
    model = PPO.load(model_path)

    rewards, gates_passed, successes, lengths = [], [], [], []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        total, done, steps = 0.0, False, 0
        last_info: dict = {}
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, last_info = env.step(action)
            total += reward
            steps += 1
            done = terminated or truncated
        rewards.append(total)
        gates_passed.append(last_info.get("gate_idx", 0))
        successes.append(int(last_info.get("gate_idx", 0) >= env.cfg.n_gates))
        lengths.append(steps)

    env.close()
    metrics = {
        "episodes": episodes,
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "gates_mean": float(np.mean(gates_passed)),
        "success_rate": float(np.mean(successes)),
        "ep_len_mean": float(np.mean(lengths)),
    }
    for k, v in metrics.items():
        print(f"{k:>14}: {v}")
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description="Оценка модели AeroRace")
    p.add_argument("--model", required=True)
    p.add_argument("--episodes", type=int, default=20)
    args = p.parse_args()
    evaluate(args.model, args.episodes)


if __name__ == "__main__":
    main()
