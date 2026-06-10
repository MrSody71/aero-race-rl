"""Тесты среды AeroRaceEnv."""
import numpy as np
import pytest

from aerorace import AeroRaceEnv, EnvConfig
from aerorace.scripted import scripted_policy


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


SCRIPTED_SEEDS = [0, 1, 2, 7, 42]


@pytest.mark.parametrize("seed", SCRIPTED_SEEDS)
def test_scripted_passes_all_gates(seed: int) -> None:
    """scripted_policy обязан пройти все ворота трассы за < max_steps шагов.

    Если тест падает — среда мис-специфицирована. Подсказки по параметрам:
      - Слишком много промахов мимо ворот  → увеличь EnvConfig.gate_radius (6 → 8)
      - Не хватает шагов на эпизод         → увеличь EnvConfig.max_steps (600 → 900)
      - Самолёт не успевает повернуть      → увеличь EnvConfig.turn_rate (3.0 → 4.0)
      - Скорость слишком высокая для трассы → уменьши EnvConfig.max_speed (40 → 30)
      - Самолёт теряет скорость в поворотах → уменьши EnvConfig.drag (0.6 → 0.4)
    """
    env = AeroRaceEnv(EnvConfig())
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action = scripted_policy(obs)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

    n = info["n_gates"]
    passed = info["gate_idx"]
    assert passed == n, (
        f"seed={seed}: пройдено {passed}/{n} ворот за {env.steps}/{env.cfg.max_steps} шагов — "
        f"подкрути gate_radius (сейчас {env.cfg.gate_radius}) или max_steps (сейчас {env.cfg.max_steps})"
    )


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


def test_render_none_returns_none():
    """render() без render_mode не падает и возвращает None."""
    env = AeroRaceEnv(EnvConfig(), render_mode=None)
    env.reset(seed=0)
    assert env.render() is None
    env.close()  # close() без renderer тоже не падает


def test_info_contains_n_gates():
    env = AeroRaceEnv(EnvConfig())
    env.reset(seed=0)
    _, _, _, _, info = env.step([0.0, 0.0])
    assert "n_gates" in info
    assert info["n_gates"] == env._n_gates


def test_align_bonus_nonnegative():
    """Бонус выравнивания никогда не делает награду отрицательной сам по себе."""
    cfg = EnvConfig(step_penalty=0.0, progress_reward=0.0, crash_penalty=0.0,
                    gate_bonus=0.0, align_bonus=0.05)
    env = AeroRaceEnv(cfg)
    env.reset(seed=0)
    for _ in range(20):
        _, reward, terminated, _, _ = env.step([0.0, 0.0])
        assert reward >= 0.0, f"align_bonus дал отрицательную награду: {reward}"
        if terminated:
            break
