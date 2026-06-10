"""Отрисовка гонки на pygame.

pygame импортируется лениво внутри функций — чтобы headless-окружение (CI, обучение)
не требовало дисплея. Запуск визуализации обученной модели:

    python -m aerorace.render --model models/ppo_latest.zip

День 1: довести отрисовку (траектория, индикатор скорости, номер ворот).
"""
from __future__ import annotations

import argparse

SCALE = 6  # пикселей на единицу мира


def draw_frame(env, store: dict):
    """Нарисовать один кадр. store — словарь для хранения окна между вызовами."""
    import pygame

    if "screen" not in store:
        pygame.init()
        w = int(env.cfg.width * SCALE)
        h = int(env.cfg.height * SCALE)
        store["screen"] = pygame.display.set_mode((w, h))
        store["clock"] = pygame.time.Clock()
        pygame.display.set_caption("AeroRace")

    screen = store["screen"]
    screen.fill((18, 18, 22))

    # ворота
    for i, (gx, gy) in enumerate(env.gates):
        color = (90, 200, 160) if i >= env.gate_idx else (70, 70, 80)
        pygame.draw.circle(
            screen, color, (int(gx * SCALE), int(gy * SCALE)), int(env.cfg.gate_radius * SCALE), 2
        )

    # самолёт
    x, y, _, _, h = env.state
    import math

    px, py = int(x * SCALE), int(y * SCALE)
    nose = (px + int(12 * math.cos(h)), py + int(12 * math.sin(h)))
    pygame.draw.circle(screen, (230, 160, 60), (px, py), 5)
    pygame.draw.line(screen, (230, 160, 60), (px, py), nose, 2)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            store["quit"] = True

    pygame.display.flip()
    store["clock"].tick(env.metadata["render_fps"])
    return None


def close_renderer(store: dict) -> None:
    if "screen" in store:
        import pygame

        pygame.quit()


def watch(model_path: str, episodes: int = 3) -> None:
    from stable_baselines3 import PPO

    from .config import EnvConfig
    from .env import AeroRaceEnv

    env = AeroRaceEnv(EnvConfig(), render_mode="human")
    model = PPO.load(model_path)
    for ep in range(episodes):
        obs, _ = env.reset(seed=2000 + ep)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    env.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Визуализация модели AeroRace")
    p.add_argument("--model", required=True)
    p.add_argument("--episodes", type=int, default=3)
    args = p.parse_args()
    watch(args.model, args.episodes)


if __name__ == "__main__":
    main()
