"""Среда гонок на самолётах для обучения RL-агентов (Gymnasium).

Минимальная рабочая версия: самолёт пролетает через последовательность ворот.
Наблюдение ориентировано на следующие ворота; награда — за прогресс к ним.
Расширяй (препятствия, raycasting, несколько агентов) после первого успешного обучения.
"""
from __future__ import annotations

import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import EnvConfig
from . import physics_backend as pb


class AeroRaceEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, cfg: EnvConfig | None = None, render_mode: str | None = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self.render_mode = render_mode

        # action: [throttle, turn] ∈ [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # observation: dx, dy (к воротам, норм.), vx, vy (норм.), sin h, cos h, dist (норм.), прогресс
        high = np.ones(8, dtype=np.float32)
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self.state = np.zeros(pb.STATE_DIM, dtype=np.float64)
        self._n_gates: int = self.cfg.n_gates  # фактическое число ворот в текущем эпизоде
        self.gates: np.ndarray = np.zeros((self.cfg.n_gates, 2), dtype=np.float64)
        self.gate_idx = 0
        self.steps = 0
        self._prev_dist = 0.0
        self._renderer = None  # ленивая инициализация pygame в render.py

    # ------------------------------------------------------------------ helpers
    def _diag(self) -> float:
        return float(np.hypot(self.cfg.width, self.cfg.height))

    def _next_gate(self) -> np.ndarray:
        return self.gates[min(self.gate_idx, self._n_gates - 1)]

    def _dist_to_gate(self) -> float:
        return float(np.hypot(*(self._next_gate() - self.state[:2])))

    def _obs(self) -> np.ndarray:
        gx, gy = self._next_gate()
        x, y, vx, vy, h = self.state
        diag = self._diag()
        return np.array(
            [
                (gx - x) / diag,
                (gy - y) / diag,
                vx / self.cfg.max_speed,
                vy / self.cfg.max_speed,
                np.sin(h),
                np.cos(h),
                self._dist_to_gate() / diag,
                self.gate_idx / self._n_gates,
            ],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------ API
    def _make_track(self) -> np.ndarray:
        """Параметрический генератор трассы-петли.

        Ворота равномерно расставляются по эллипсу с небольшим угловым и
        позиционным джиттером, чтобы трасса выглядела органично, но оставалась
        связной. Всё через self.np_random — детерминизм гарантирован seed'ом.
        """
        n = self._n_gates
        w, h = self.cfg.width, self.cfg.height
        margin = self.cfg.gate_radius * 2.5

        # центр и полуоси эллипса
        cx = self.np_random.uniform(w * 0.35, w * 0.65)
        cy = self.np_random.uniform(h * 0.35, h * 0.65)
        rx = self.np_random.uniform(w * 0.22, w * 0.38)
        ry = self.np_random.uniform(h * 0.22, h * 0.38)

        # равномерные углы + малый угловой джиттер (не меняет порядок обхода)
        base_angles = np.linspace(0.0, 2 * math.pi, n, endpoint=False)
        angle_jitter = self.np_random.uniform(-0.18, 0.18, size=n)
        angles = base_angles + angle_jitter

        # позиции на эллипсе + пространственный джиттер
        jitter_scale = min(rx, ry) * 0.12
        xs = cx + rx * np.cos(angles) + self.np_random.uniform(-jitter_scale, jitter_scale, n)
        ys = cy + ry * np.sin(angles) + self.np_random.uniform(-jitter_scale, jitter_scale, n)

        xs = xs.clip(margin, w - margin)
        ys = ys.clip(margin, h - margin)
        return np.stack([xs, ys], axis=1)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        # число ворот варьируется 4–6 (или фиксируется cfg, если вне диапазона)
        lo = max(4, min(self.cfg.n_gates, 4))
        hi = min(6, max(self.cfg.n_gates, 6))
        self._n_gates = int(self.np_random.integers(lo, hi + 1))

        self.gates = self._make_track()

        # старт — позади ворот 0, heading направлен к ним
        g0 = self.gates[0]
        g1 = self.gates[1]
        approach_angle = math.atan2(float(g1[1] - g0[1]), float(g1[0] - g0[0]))
        back_angle = approach_angle + math.pi
        start_dist = self.cfg.gate_radius * 3.0
        sx = float(g0[0]) + math.cos(back_angle) * start_dist
        sy = float(g0[1]) + math.sin(back_angle) * start_dist
        margin = self.cfg.gate_radius * 2.5
        sx = float(np.clip(sx, margin, self.cfg.width - margin))
        sy = float(np.clip(sy, margin, self.cfg.height - margin))
        heading = math.atan2(float(g0[1]) - sy, float(g0[0]) - sx)

        self.state = np.array([sx, sy, 0.0, 0.0, heading], dtype=np.float64)
        self.gate_idx = 0
        self.steps = 0
        self._prev_dist = self._dist_to_gate()
        return self._obs(), {}

    def step(self, action: Any):
        action = np.asarray(action, dtype=np.float64).clip(-1.0, 1.0)
        throttle, turn = float(action[0]), float(action[1])

        self.state = pb.step_dynamics(self.state, throttle, turn, self.cfg)
        self.steps += 1

        reward = -self.cfg.step_penalty
        terminated = False

        dist = self._dist_to_gate()
        reward += (self._prev_dist - dist) * self.cfg.progress_reward
        self._prev_dist = dist

        # бонус за выравнивание курса к следующим воротам
        # cos(angle_error) = dot(heading_vec, gate_dir_unit) ∈ [-1, 1]
        # прибавляем только положительную часть — нет штрафа за разворот
        if dist > 0 and self.cfg.align_bonus > 0:
            x, y, _, _, h = self.state
            gx, gy = self._next_gate()
            alignment = (math.cos(h) * (gx - x) + math.sin(h) * (gy - y)) / dist
            reward += self.cfg.align_bonus * max(0.0, float(alignment))

        # прохождение ворот
        if dist < self.cfg.gate_radius:
            reward += self.cfg.gate_bonus
            self.gate_idx += 1
            if self.gate_idx >= self._n_gates:
                terminated = True  # трасса пройдена
            else:
                self._prev_dist = self._dist_to_gate()

        # вылет за границы
        x, y = self.state[:2]
        if not (0 <= x <= self.cfg.width and 0 <= y <= self.cfg.height):
            reward -= self.cfg.crash_penalty
            terminated = True

        truncated = self.steps >= self.cfg.max_steps
        info = {"gate_idx": self.gate_idx, "n_gates": self._n_gates, "backend": pb.BACKEND}

        if self.render_mode == "human":
            self.render()

        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode is None:
            return None
        # отрисовка вынесена в render.py, чтобы не тянуть pygame в headless/CI
        from .render import draw_frame

        if self._renderer is None:
            self._renderer = {}
        return draw_frame(self, self._renderer)

    def close(self):
        if self._renderer:
            from .render import close_renderer

            close_renderer(self._renderer)
            self._renderer = None
