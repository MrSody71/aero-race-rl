# AeroRace RL — интеллектуальные агенты для гонок на самолётах

Курсовой проект (вариант 48). RL-агенты учатся управлять самолётом на 2D-трассе с
воротами-чекпоинтами. Среда и обучение — на Python (Gymnasium + stable-baselines3),
физика ускорена C++-ядром через pybind11 (с Python-фолбэком).

> Это стартовый README. Дополняется по мере разработки (день 4): метрики, бенчмарки,
> скриншоты/гифка прохождения трассы.

## Возможности

- Собственная среда `AeroRaceEnv` (Gymnasium): кинематика самолёта, ворота, reward shaping.
- Обучение PPO с логированием и чек-поинтами.
- Оценка обученной политики: время круга, доля успешных эпизодов, краши.
- Визуализация гонки (pygame).
- C++-ядро физики (опциональный ускоритель) с бенчмарком против Python.

## Быстрый старт

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

python -m aerorace.demo                 # случайный агент (headless smoke)
python -m aerorace.train --timesteps 200000
python -m aerorace.evaluate --model models/ppo_latest.zip --episodes 20
python -m aerorace.render --model models/ppo_latest.zip
```

## Сборка C++-ядра (опционально)

```bash
cmake -S native -B native/build && cmake --build native/build
# модуль aerorace_native станет доступен; иначе используется Python-бэкенд
```

## Тесты и качество

```bash
pytest --cov=aerorace --cov-report=term-missing
ruff check src tests
bandit -r src
pip-audit
```

## Docker

```bash
docker compose up --build      # прогон обучения/оценки в контейнере
```

## Структура

```
src/aerorace/   — среда, обучение, оценка, рендер, конфиг
native/         — C++-ядро физики (pybind11 + CMake)
tests/          — модульные тесты
docs/           — архитектура, API
.github/        — CI (тесты + SAST + SCA)
```

## Лицензия

MIT (учебный проект).
