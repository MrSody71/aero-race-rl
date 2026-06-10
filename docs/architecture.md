# Архитектура

## Компоненты

- **AeroRaceEnv** (`env.py`) — среда Gymnasium: трасса, ворота, observation/action, reward.
- **physics_backend** (`physics_backend.py`) — шаг физики; C++ (`aerorace_native`) с Python-фолбэком.
- **C++-ядро** (`native/`) — кинематика + raycasting, экспорт через pybind11.
- **train** (`train.py`) — обучение PPO (stable-baselines3), логи TensorBoard, чек-поинты.
- **evaluate** (`evaluate.py`) — метрики прохождения трассы.
- **render** (`render.py`) — визуализация на pygame.

## Поток данных при обучении

```mermaid
flowchart LR
    Trainer[PPO тренер<br/>stable-baselines3] -- action --> Env[Gym среда<br/>AeroRaceEnv]
    Env -- obs, reward --> Trainer
    Env -- шаг физики --> Core[C++ ядро<br/>pybind11]
    Core -. фолбэк .-> Py[Python-физика]
    Trainer -- save --> Model[(policy.zip)]
    Model --> Eval[Оценка и рендер]
```

## Жизненный цикл эпизода

```mermaid
stateDiagram-v2
    [*] --> Reset
    Reset --> Step
    Step --> Step: ворота не достигнуты
    Step --> GatePassed: dist < radius
    GatePassed --> Step: остались ворота
    GatePassed --> Success: все ворота пройдены
    Step --> Crash: вылет за границы
    Step --> Timeout: достигнут max_steps
    Success --> [*]
    Crash --> [*]
    Timeout --> [*]
```

## Контракт Python ↔ C++

Функция `step_dynamics(state, throttle, turn, ...)` имеет идентичную семантику в обеих
реализациях. Состояние — `[x, y, vx, vy, heading]`. Совпадение проверяется тестом
паритета `tests/test_physics.py` (rtol/atol = 1e-9).

> День 4: дополнить диаграммой компонентов C4 (уровень Container) и UML-диаграммой классов
> среды; вставить график кривой обучения и таблицу бенчмарка Python vs C++.
