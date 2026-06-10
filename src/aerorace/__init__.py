"""AeroRace — RL-агенты для гонок на самолётах."""
from .config import EnvConfig, TrainConfig
from .env import AeroRaceEnv

__all__ = ["AeroRaceEnv", "EnvConfig", "TrainConfig"]
__version__ = "0.1.0"
