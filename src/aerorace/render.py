"""Отрисовка гонки на pygame.

pygame импортируется лениво внутри функций — чтобы headless-окружение (CI, обучение)
не требовало дисплея. Запуск визуализации обученной модели:

    python -m aerorace.render --model models/ppo_latest.zip

День 1: довести отрисовку (траектория, индикатор скорости, номер ворот).
"""
from __future__ import annotations

import argparse
import math

SCALE = 6        # пикселей на единицу мира
TRAIL_LEN = 80   # максимальная длина следа (кадров)

# цветовая палитра
_BG         = (18,  18,  22)
_GATE_DONE  = (55,  55,  65)   # пройденные ворота
_GATE_NEXT  = (80, 220, 255)   # текущие (следующие) ворота — яркий голубой
_GATE_AHEAD = (70, 160, 110)   # будущие ворота
_PLANE      = (230, 160,  60)
_TRAIL_HEAD = (230, 160,  60)
_TRAIL_TAIL = ( 40,  40,  55)
_HUD_TEXT   = (200, 210, 220)
_HUD_BAR_BG = ( 35,  35,  45)
_HUD_BAR_FG = ( 80, 200, 140)
_SPEED_BAR  = ( 80, 160, 230)


def draw_frame(env, store: dict):
    """Нарисовать один кадр. store — словарь для хранения окна между вызовами."""
    import pygame

    if "screen" not in store:
        pygame.init()
        w = int(env.cfg.width * SCALE)
        h = int(env.cfg.height * SCALE)
        store["screen"] = pygame.display.set_mode((w, h))
        store["clock"]  = pygame.time.Clock()
        store["font"]   = pygame.font.SysFont("consolas", 13)
        store["trail"]  = []
        pygame.display.set_caption("AeroRace")

    screen = store["screen"]
    font   = store["font"]
    trail  = store["trail"]
    screen.fill(_BG)

    x, y, vx, vy, heading = env.state
    speed = math.hypot(vx, vy)

    # --- след траектории ---
    trail.append((int(x * SCALE), int(y * SCALE)))
    if len(trail) > TRAIL_LEN:
        trail.pop(0)
    n = len(trail)
    for i in range(1, n):
        t = i / n  # 0 → хвост, 1 → голова
        r = int(_TRAIL_TAIL[0] + t * (_TRAIL_HEAD[0] - _TRAIL_TAIL[0]))
        g = int(_TRAIL_TAIL[1] + t * (_TRAIL_HEAD[1] - _TRAIL_TAIL[1]))
        b = int(_TRAIL_TAIL[2] + t * (_TRAIL_HEAD[2] - _TRAIL_TAIL[2]))
        pygame.draw.line(screen, (r, g, b), trail[i - 1], trail[i], 1)

    # --- ворота ---
    r_px = int(env.cfg.gate_radius * SCALE)
    for i, (gx, gy) in enumerate(env.gates):
        cx, cy = int(gx * SCALE), int(gy * SCALE)
        if i < env.gate_idx:
            color, width = _GATE_DONE, 1
        elif i == env.gate_idx:
            color, width = _GATE_NEXT, 3   # текущие ворота — толще и ярче
        else:
            color, width = _GATE_AHEAD, 2
        pygame.draw.circle(screen, color, (cx, cy), r_px, width)
        # номер ворот
        label = font.render(str(i), True, color)
        screen.blit(label, (cx - label.get_width() // 2, cy - label.get_height() // 2))

    # --- линия к следующим воротам ---
    if env.gate_idx < env._n_gates:
        gx, gy = env.gates[env.gate_idx]
        pygame.draw.line(
            screen, (*_GATE_NEXT, 60),
            (int(x * SCALE), int(y * SCALE)),
            (int(gx * SCALE), int(gy * SCALE)),
            1,
        )

    # --- самолёт ---
    px, py = int(x * SCALE), int(y * SCALE)
    nose = (px + int(14 * math.cos(heading)), py + int(14 * math.sin(heading)))
    pygame.draw.circle(screen, _PLANE, (px, py), 5)
    pygame.draw.line(screen, _PLANE, (px, py), nose, 2)

    # --- HUD (левый верхний угол) ---
    hud_x, hud_y = 8, 8
    line_h = 16

    # скорость — текст + полоска
    max_spd = env.cfg.max_speed
    spd_ratio = min(speed / max_spd, 1.0)
    bar_w = 80
    pygame.draw.rect(screen, _HUD_BAR_BG, (hud_x, hud_y, bar_w, 8))
    pygame.draw.rect(screen, _SPEED_BAR,  (hud_x, hud_y, int(bar_w * spd_ratio), 8))
    spd_lbl = font.render(f"spd {speed:4.1f}/{max_spd:.0f}", True, _HUD_TEXT)
    screen.blit(spd_lbl, (hud_x + bar_w + 6, hud_y - 2))

    # курс
    deg = math.degrees(heading) % 360
    hdg_lbl = font.render(f"hdg {deg:5.1f}\u00b0", True, _HUD_TEXT)
    screen.blit(hdg_lbl, (hud_x, hud_y + line_h))

    # ворота / шаг
    gate_lbl = font.render(
        f"gate {env.gate_idx}/{env._n_gates}  step {env.steps}", True, _HUD_TEXT
    )
    screen.blit(gate_lbl, (hud_x, hud_y + 2 * line_h))

    # --- обработка событий ---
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


def _scripted_action(env):
    """Эвристика: правим курс на следующие ворота, тяга всегда полная."""
    import math
    import numpy as np

    x, y, _, _, heading = env.state
    gx, gy = env.gates[min(env.gate_idx, env._n_gates - 1)]
    desired = math.atan2(gy - y, gx - x)
    diff = (desired - heading + math.pi) % (2 * math.pi) - math.pi
    turn = float(np.clip(diff / (env.cfg.turn_rate * env.cfg.dt), -1.0, 1.0))
    return np.array([1.0, turn], dtype=np.float32)


def preview(mode: str, episodes: int = 3, seed: int = 0) -> None:
    """Запуск среды без обученной модели.

    mode: 'random' — случайные действия, 'scripted' — эвристический контроллер.
    """
    import numpy as np

    from .config import EnvConfig
    from .env import AeroRaceEnv

    env = AeroRaceEnv(EnvConfig(), render_mode="human")
    rng = np.random.default_rng(seed)

    for ep in range(episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        while not done:
            if mode == "random":
                action = rng.uniform(-1.0, 1.0, size=2).astype(np.float32)
            else:
                action = _scripted_action(env)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            if env._renderer and env._renderer.get("quit"):
                env.close()
                return
        print(
            f"эпизод {ep:>2} | ворот {info['gate_idx']}/{info['n_gates']}"
        )
    env.close()


def main() -> None:
    p = argparse.ArgumentParser(description="Визуализация модели AeroRace")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--model", help="Путь к обученной модели (.zip)")
    g.add_argument("--random", action="store_true", help="Случайный агент (без модели)")
    g.add_argument("--scripted", action="store_true", help="Эвристический контроллер (без модели)")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if args.model:
        watch(args.model, args.episodes)
    elif args.random:
        preview("random", args.episodes, args.seed)
    else:
        preview("scripted", args.episodes, args.seed)


if __name__ == "__main__":
    main()
