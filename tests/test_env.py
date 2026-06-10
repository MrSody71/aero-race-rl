"""Тесты среды AeroRaceEnv."""
import numpy as np

from aerorace import AeroRaceEnv, EnvConfig


def test_reset_returns_valid_obs():
    env = AeroRaceEnv(EnvConfig())
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert isinstance(info, dict)


def test_step_contract():
    env = AeroRaceEnv(EnvConfig())
    env.reset(seed=0)
    obs, reward, terminated, truncated, info = env.step([0.5, 0.0])
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert "gate_idx" in info


def test_deterministic_with_seed():
    e1 = AeroRaceEnv(EnvConfig())
    e2 = AeroRaceEnv(EnvConfig())
    o1, _ = e1.reset(seed=123)
    o2, _ = e2.reset(seed=123)
    np.testing.assert_allclose(o1, o2)
    # одинаковые действия -> одинаковые наблюдения
    for _ in range(10):
        a = np.array([0.3, -0.2], dtype=np.float32)
        r1 = e1.step(a)
        r2 = e2.step(a)
        np.testing.assert_allclose(r1[0], r2[0], rtol=1e-6)


def test_truncates_at_max_steps():
    cfg = EnvConfig(max_steps=5)
    env = AeroRaceEnv(cfg)
    env.reset(seed=0)
    done = False
    steps = 0
    while not done:
        _, _, terminated, truncated, _ = env.step([-1.0, 0.0])  # без тяги
        steps += 1
        done = terminated or truncated
    assert steps <= cfg.max_steps
