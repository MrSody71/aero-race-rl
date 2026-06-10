"""Обучение PPO-агента (stable-baselines3).

    python -m aerorace.train --timesteps 200000

День 2: добавить колбэки оценки, сохранение лучшей модели, тюнинг гиперпараметров.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .config import EnvConfig, TrainConfig


def make_env(cfg: EnvConfig):
    from .env import AeroRaceEnv

    def _factory():
        return AeroRaceEnv(cfg)

    return _factory


def train(tcfg: TrainConfig, ecfg: EnvConfig) -> str:
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv

    Path(tcfg.model_dir).mkdir(parents=True, exist_ok=True)
    venv = SubprocVecEnv([make_env(ecfg) for _ in range(tcfg.n_envs)])

    model = PPO(
        "MlpPolicy",
        venv,
        learning_rate=tcfg.learning_rate,
        seed=tcfg.seed,
        tensorboard_log=tcfg.tensorboard_dir,
        verbose=1,
    )
    model.learn(total_timesteps=tcfg.total_timesteps)

    out = str(Path(tcfg.model_dir) / "ppo_latest.zip")
    model.save(out)
    venv.close()
    print(f"модель сохранена: {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Обучение PPO для AeroRace")
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--n-envs", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    tcfg = TrainConfig(total_timesteps=args.timesteps, n_envs=args.n_envs, seed=args.seed)
    train(tcfg, EnvConfig())


if __name__ == "__main__":
    main()
