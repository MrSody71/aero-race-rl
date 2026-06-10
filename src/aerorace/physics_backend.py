"""Бэкенд физики самолёта.

Семантика шага физики едина для Python и C++: один и тот же вход даёт один и тот же
выход (в пределах float-погрешности). Это проверяется тестом паритета.

По умолчанию работает чистый Python. Если собран C++-модуль ``aerorace_native``
(см. ``native/``), он используется автоматически как ускоритель.

Состояние самолёта — массив из 5 чисел: [x, y, vx, vy, heading].
"""
from __future__ import annotations

import math

import numpy as np

from .config import EnvConfig

STATE_DIM = 5  # x, y, vx, vy, heading


def _py_step_dynamics(
    state: np.ndarray, throttle: float, turn: float, cfg: EnvConfig
) -> np.ndarray:
    """Один шаг кинематики (Эйлер). throttle, turn ∈ [-1, 1]."""
    x, y, vx, vy, heading = (float(v) for v in state)

    # поворот
    heading += turn * cfg.turn_rate * cfg.dt

    # тяга вдоль текущего курса (throttle [-1,1] -> доля [0,1])
    thrust = (throttle + 1.0) * 0.5 * cfg.max_thrust
    ax = math.cos(heading) * thrust
    ay = math.sin(heading) * thrust

    vx += ax * cfg.dt
    vy += ay * cfg.dt

    # сопротивление
    vx -= cfg.drag * vx * cfg.dt
    vy -= cfg.drag * vy * cfg.dt

    # ограничение скорости
    speed = math.hypot(vx, vy)
    if speed > cfg.max_speed:
        scale = cfg.max_speed / speed
        vx *= scale
        vy *= scale

    x += vx * cfg.dt
    y += vy * cfg.dt

    return np.array([x, y, vx, vy, heading], dtype=np.float64)


# Подключение C++-ускорителя, если он собран.
try:  # pragma: no cover - зависит от наличия скомпилированного модуля
    import aerorace_native  # type: ignore

    def step_dynamics(state, throttle, turn, cfg: EnvConfig):
        return np.asarray(
            aerorace_native.step_dynamics(
                np.asarray(state, dtype=np.float64),
                float(throttle),
                float(turn),
                cfg.dt,
                cfg.turn_rate,
                cfg.max_thrust,
                cfg.drag,
                cfg.max_speed,
            ),
            dtype=np.float64,
        )

    BACKEND = "cpp"
except Exception:  # noqa: BLE001 - любой сбой импорта -> Python-фолбэк
    step_dynamics = _py_step_dynamics
    BACKEND = "python"
