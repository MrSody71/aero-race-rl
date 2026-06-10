"""Среда гонок на самолётах для обучения RL-агентов (Gymnasium).

Минимальная рабочая версия: самолёт пролетает через последовательность ворот.
Наблюдение ориентировано на следующие ворота; награда — за прогресс к ним.
Расширяй (препятствия, raycasting, несколько агентов) после первого успешного обучения.
"""
from __future__ import annotations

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
        self.gates: np.ndarray = np.zeros((self.cfg.n_gates, 2), dtype=np.float64)
        self.gate_idx = 0
        self.steps = 0
        self._prev_dist = 0.0
        self._renderer = None  # ленивая инициализация pygame в render.py

    # ------------------------------------------------------------------ helpers
    def _diag(self) -> float:
        return float(np.hypot(self.cfg.width, self.cfg.height))

    def _next_gate(self) -> np.ndarray:
        return self.gates[min(self.gate_idx, self.cfg.n_gates - 1)]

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
                self.gate_idx / self.cfg.n_gates,
            ],
            dtype=np.float32,
        )

    # ------------------------------------------------------------------ API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        m = 0.15  # отступ ворот от краёв
        xs = self.np_random.uniform(self.cfg.width * m, self.cfg.width * (1 - m), self.cfg.n_gates)
        ys = self.np_random.uniform(self.cfg.height * m, self.cfg.height * (1 - m), self.cfg.n_gates)
        self.gates = np.stack([xs, ys], axis=1)

        self.state = np.array(
            [self.cfg.width / 2, self.cfg.height / 2, 0.0, 0.0, 0.0], dtype=np.float64
        )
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

        # прохождение ворот
        if dist < self.cfg.gate_radius:
            reward += self.cfg.gate_bonus
            self.gate_idx += 1
            if self.gate_idx >= self.cfg.n_gates:
                terminated = True  # трасса пройдена
            else:
                self._prev_dist = self._dist_to_gate()

        # вылет за границы
        x, y = self.state[:2]
        if not (0 <= x <= self.cfg.width and 0 <= y <= self.cfg.height):
            reward -= self.cfg.crash_penalty
            terminated = True

        truncated = self.steps >= self.cfg.max_steps
        info = {"gate_idx": self.gate_idx, "backend": pb.BACKEND}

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
