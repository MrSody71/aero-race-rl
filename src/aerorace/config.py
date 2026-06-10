"""Конфигурация проекта на Pydantic v2."""
from __future__ import annotations

from pydantic import BaseModel, Field


class EnvConfig(BaseModel):
    """Параметры среды AeroRace."""

    width: float = Field(default=100.0, gt=0, description="Ширина игрового поля")
    height: float = Field(default=100.0, gt=0, description="Высота игрового поля")
    n_gates: int = Field(default=5, ge=2, le=20, description="Число ворот на трассе")
    gate_radius: float = Field(default=8.0, gt=0, description="Радиус срабатывания ворот")

    dt: float = Field(default=0.1, gt=0, description="Шаг интегрирования, с")
    max_steps: int = Field(default=600, ge=1, description="Лимит шагов на эпизод")

    max_thrust: float = Field(default=30.0, gt=0, description="Максимальная тяга")
    turn_rate: float = Field(default=5.0, gt=0, description="Макс. угловая скорость, рад/с")
    drag: float = Field(default=0.6, ge=0, description="Коэффициент сопротивления")
    max_speed: float = Field(default=25.0, gt=0, description="Ограничение скорости")

    # reward shaping
    progress_reward: float = Field(default=1.0, description="Награда за сокращение дистанции")
    gate_bonus: float = Field(default=10.0, description="Бонус за прохождение ворот")
    step_penalty: float = Field(default=0.01, description="Штраф за шаг (стимул к скорости)")
    crash_penalty: float = Field(default=10.0, description="Штраф за вылет за границы")
    align_bonus: float = Field(default=0.02, description="Бонус за выравнивание курса к воротам (на шаг)")


class TrainConfig(BaseModel):
    """Параметры обучения PPO."""

    total_timesteps: int = Field(default=200_000, ge=1)
    n_envs: int = Field(default=4, ge=1, description="Число параллельных сред")
    seed: int = Field(default=42)
    learning_rate: float = Field(default=3e-4, gt=0)
    model_dir: str = Field(default="models")
    tensorboard_dir: str = Field(default="runs")
