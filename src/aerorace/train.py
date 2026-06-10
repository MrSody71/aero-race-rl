"""Обучение PPO-агента (stable-baselines3).

    python -m aerorace.train --timesteps 200000
    python -m aerorace.train --timesteps 200000 --vec subproc  # быстрее на многоядерном CPU

День 2: колбэки оценки, сохранение лучшей модели, логирование метрик трассы.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.env_util import make_vec_env as sb3_make_vec_env

from .config import EnvConfig, TrainConfig


# ---------------------------------------------------------------------------
# Вспомогательная фабрика сред
# ---------------------------------------------------------------------------

def _env_factory(cfg: EnvConfig, seed_offset: int = 0):
    """Фабрика для make_vec_env: замыкание на cfg и смещение seed.

    seed_offset нужен для eval-среды — она должна видеть трассы,
    отличные от тренировочных, чтобы оценка не была оверфиттингом на train-seeds.
    """
    from .env import AeroRaceEnv

    def _make() -> AeroRaceEnv:
        env = AeroRaceEnv(cfg)
        # seed выставляется gymnasium внутри reset(); смещение применяется
        # через wrapper-seed при вызове make_vec_env(seed=...).
        return env

    return _make


def _build_venv(cfg: EnvConfig, n_envs: int, vec_type: str, seed: int, seed_offset: int = 0):
    """Создать Monitor-обёрнутую векторизованную среду.

    Monitor — обязательная обёртка для ep_rew_mean / ep_len_mean в TensorBoard.
    sb3's make_vec_env добавляет её автоматически к каждой среде.

    DummyVecEnv (default, vec_type='dummy')
        Один процесс, без fork/spawn — безопасно на Windows, проще отлаживать.
        Достаточно для n_envs <= 4 и лёгкой Python-физики.

    SubprocVecEnv (vec_type='subproc')
        Настоящий параллелизм: каждая среда в отдельном процессе.
        Выгодно при n_envs >= 4 и тяжёлой среде (C++ бэкенд физики).
        На Windows требует запуска через if __name__ == '__main__',
        иначе multiprocessing.spawn упадёт с RuntimeError.
    """
    vec_cls_name = "SubprocVecEnv" if vec_type == "subproc" else "DummyVecEnv"
    return sb3_make_vec_env(
        _env_factory(cfg, seed_offset),
        n_envs=n_envs,
        seed=seed + seed_offset,
        vec_env_cls=_get_vec_cls(vec_cls_name),
    )


def _get_vec_cls(name: str):
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

    return SubprocVecEnv if name == "SubprocVecEnv" else DummyVecEnv


# ---------------------------------------------------------------------------
# Кастомный callback: метрики трассы
# ---------------------------------------------------------------------------

class TrackMetricsCallback(BaseCallback):
    """Логирует в TensorBoard метрики, специфичные для AeroRace.

    Стандартный Monitor пишет ep_rew_mean / ep_len_mean, но ничего не знает
    о доменных метриках. Этот callback читает поле 'final_info' из VecEnv
    (stable-baselines3 кладёт info завершённого эпизода в infos[i]['final_info']
    при использовании Monitor), извлекает gate_idx и n_gates и считает:

        success_rate   — доля эпизодов, в которых пройдены все ворота
        gates_mean     — среднее число пройденных ворот
        gates_frac     — gates_mean / n_gates (нормированный прогресс 0–1)

    Метрики пишутся в TensorBoard под префиксом train/.
    """

    def __init__(self, verbose: int = 0) -> None:
        super().__init__(verbose)
        self._ep_successes: list[float] = []
        self._ep_gates: list[float] = []
        self._ep_gates_frac: list[float] = []

    def _on_step(self) -> bool:
        # infos — список словарей, по одному на среду
        for info in self.locals.get("infos", []):
            # Monitor упаковывает финальный info завершённого эпизода
            # в ключ "final_info"; если его нет — эпизод ещё не закончен
            final = info.get("final_info") or (info if info.get("episode") else None)
            if final is None:
                continue
            gate_idx = final.get("gate_idx")
            n_gates = final.get("n_gates")
            if gate_idx is None or n_gates is None or n_gates == 0:
                continue
            self._ep_gates.append(float(gate_idx))
            self._ep_gates_frac.append(float(gate_idx) / float(n_gates))
            self._ep_successes.append(float(gate_idx >= n_gates))

        # пишем в TensorBoard раз в n_steps (когда SB3 вызывает on_rollout_end)
        return True

    def _on_rollout_end(self) -> None:
        if not self._ep_gates:
            return
        self.logger.record("train/success_rate", float(np.mean(self._ep_successes)))
        self.logger.record("train/gates_mean",   float(np.mean(self._ep_gates)))
        self.logger.record("train/gates_frac",   float(np.mean(self._ep_gates_frac)))
        self._ep_successes.clear()
        self._ep_gates.clear()
        self._ep_gates_frac.clear()


# ---------------------------------------------------------------------------
# Основная функция обучения
# ---------------------------------------------------------------------------

def train(tcfg: TrainConfig, ecfg: EnvConfig, vec_type: str = "dummy") -> str:
    from stable_baselines3 import PPO

    model_dir = Path(tcfg.model_dir)
    best_dir  = model_dir / "best"
    model_dir.mkdir(parents=True, exist_ok=True)
    best_dir.mkdir(parents=True, exist_ok=True)

    # --- тренировочные среды (с Monitor внутри) ---
    train_env = _build_venv(ecfg, tcfg.n_envs, vec_type, tcfg.seed, seed_offset=0)

    # --- отдельная среда для EvalCallback (другой seed → другие трассы) ---
    eval_env = _build_venv(ecfg, n_envs=1, vec_type="dummy", seed=tcfg.seed, seed_offset=10_000)

    eval_freq = max(tcfg.total_timesteps // 10, 2048)  # ~10 оценок за обучение
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=str(best_dir),
        log_path=str(best_dir),
        eval_freq=eval_freq,
        n_eval_episodes=10,
        deterministic=True,
        verbose=1,
    )

    track_cb = TrackMetricsCallback()

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=tcfg.learning_rate,
        seed=tcfg.seed,
        tensorboard_log=tcfg.tensorboard_dir,
        verbose=1,
    )
    model.learn(total_timesteps=tcfg.total_timesteps, callback=[eval_cb, track_cb])

    # --- сохранение модели ---
    out = str(model_dir / "ppo_latest.zip")
    model.save(out)
    train_env.close()
    eval_env.close()
    print(f"модель сохранена: {out}")

    # --- сохранение конфига рядом с моделью для воспроизводимости ---
    cfg_path = model_dir / "ppo_latest.config.json"
    _save_config(cfg_path, ecfg, tcfg, vec_type)
    print(f"конфиг сохранён: {cfg_path}")

    return out


def _save_config(path: Path, ecfg: EnvConfig, tcfg: TrainConfig, vec_type: str) -> None:
    payload: dict[str, Any] = {
        "env":   ecfg.model_dump(),
        "train": tcfg.model_dump(),
        "vec_type": vec_type,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    p = argparse.ArgumentParser(description="Обучение PPO для AeroRace")
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--n-envs",   type=int, default=4)
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument(
        "--vec",
        choices=["dummy", "subproc"],
        default="dummy",
        help="dummy — один процесс, безопасно на Windows; "
             "subproc — параллельные процессы, быстрее при n_envs >= 4",
    )
    args = p.parse_args()

    tcfg = TrainConfig(total_timesteps=args.timesteps, n_envs=args.n_envs, seed=args.seed)
    train(tcfg, EnvConfig(), vec_type=args.vec)


if __name__ == "__main__":
    main()
