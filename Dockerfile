FROM python:3.12-slim

# Зависимости для сборки C++-ядра (pybind11)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
COPY native ./native

RUN pip install --no-cache-dir -e ".[dev]"

# Сборка C++-ускорителя (необязательна — есть Python-фолбэк)
RUN cmake -S native -B native/build && cmake --build native/build || \
    echo "C++-ядро не собралось, используется Python-бэкенд"

CMD ["python", "-m", "aerorace.demo", "--episodes", "5"]
