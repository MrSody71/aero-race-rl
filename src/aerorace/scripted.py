"""Эвристическая политика по observation (без доступа к состоянию среды).

Используется для проверки среды до обучения RL и как baseline.

Observation layout (8 чисел):
    [0] dx_n  = (gate_x - x)  / diag   -- нормированное направление к воротам
    [1] dy_n  = (gate_y - y)  / diag
    [2] vx_n  = vx / max_speed
    [3] vy_n  = vy / max_speed
    [4] sin_h -- синус текущего курса
    [5] cos_h -- косинус текущего курса
    [6] dist_n = dist_to_gate / diag    -- нормированная дистанция
    [7] progress = gate_idx / n_gates
"""
from __future__ import annotations

import math

import numpy as np


def scripted_policy(obs: np.ndarray) -> np.ndarray:
    """Рулёжка по угловой ошибке к воротам; тяга падает в повороте.

    Алгоритм (точно по спецификации):

        target_angle = atan2(dy_to_gate, dx_to_gate)
        err          = wrap(target_angle - heading)   # ∈ [-π, π]
        turn         = clip(err / TURN_SCALE, -1, 1)  # рулим к воротам
        throttle     = 1  если |err| мал,  иначе меньше

    Нормировка obs на диагональ поля не меняет угол, поэтому
    atan2(dy_n, dx_n) == atan2(dy, dx) — можно брать напрямую из obs.

    TURN_SCALE = 0.6 рад: при ошибке ≥ 0.6 рад даём полный руль.
    Тяга линейно спадает от 1.0 (err=0) до THROTTLE_MIN (err=±π).

    Returns:
        np.ndarray([throttle, turn], float32), оба ∈ [-1, 1].
    """
    TURN_SCALE = 0.6     # рад; при |err| ≥ TURN_SCALE → |turn| = 1
    THROTTLE_MIN = 0.35  # тяга при err = ±π (максимальный разворот)

    dx_n  = float(obs[0])
    dy_n  = float(obs[1])
    sin_h = float(obs[4])
    cos_h = float(obs[5])

    target_angle = math.atan2(dy_n, dx_n)
    heading      = math.atan2(sin_h, cos_h)
    err = (target_angle - heading + math.pi) % (2 * math.pi) - math.pi

    turn     = float(np.clip(err / TURN_SCALE, -1.0, 1.0))
    throttle = 1.0 - (1.0 - THROTTLE_MIN) * min(abs(err) / math.pi, 1.0)

    return np.array([throttle, turn], dtype=np.float32)
