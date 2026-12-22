"""Пути приложения. Настройки кэша применяются до импорта PyTorch и Matplotlib."""

import os
from pathlib import Path

DEFAULT_MODEL = Path("artifacts/model.joblib")
CACHE = Path(__file__).resolve().parents[1] / ".cache"
os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE / "matplotlib"))
