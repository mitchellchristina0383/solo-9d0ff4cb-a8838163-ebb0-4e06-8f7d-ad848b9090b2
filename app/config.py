"""Runtime configuration loaded from environment variables.

The service is intentionally small and fully local: every knob that changes the
model topology or the optimizer can be supplied through environment variables,
which makes both ``docker-compose.yml`` and the self-test script easy to drive.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


def _int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = int(raw)
    except ValueError as exc:  # pragma: no cover - defensive config parsing
        raise ValueError(f"environment variable {name} must be an integer, got {raw!r}") from exc
    return value


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:  # pragma: no cover - defensive config parsing
        raise ValueError(f"environment variable {name} must be a float, got {raw!r}") from exc
    return value


@dataclass(frozen=True)
class Settings:
    input_dim: int
    hidden_dim: int
    num_classes: int
    learning_rate: float
    momentum: float
    seed: int
    data_dir: str
    checkpoint_name: str
    max_job_history: int
    fail_next_saves: int = 0

    @property
    def checkpoint_path(self) -> str:
        return os.path.join(self.data_dir, self.checkpoint_name)


def load_settings() -> Settings:
    input_dim = _int_env("FT_INPUT_DIM", 20)
    hidden_dim = _int_env("FT_HIDDEN_DIM", 16)
    num_classes = _int_env("FT_NUM_CLASSES", 2)
    learning_rate = _float_env("FT_LEARNING_RATE", 0.05)
    momentum = _float_env("FT_MOMENTUM", 0.9)
    seed = _int_env("FT_SEED", 42)
    data_dir = os.environ.get("FT_DATA_DIR", "/data")
    checkpoint_name = os.environ.get("FT_CHECKPOINT_NAME", "checkpoint.npz")
    max_job_history = _int_env("FT_MAX_JOB_HISTORY", 1000)
    # Test/demo fault-injection knob: next N checkpoint saves fail with OSError.
    fail_next_saves = _int_env("FT_FAIL_NEXT_SAVES", 0)

    if min(input_dim, hidden_dim, num_classes) < 1:
        raise ValueError("FT_INPUT_DIM, FT_HIDDEN_DIM and FT_NUM_CLASSES must be >= 1")
    if max_job_history < 1:
        raise ValueError("FT_MAX_JOB_HISTORY must be >= 1")
    if fail_next_saves < 0:
        raise ValueError("FT_FAIL_NEXT_SAVES must be >= 0")
    if not 0.0 <= momentum < 1.0:
        raise ValueError("FT_MOMENTUM must satisfy 0.0 <= momentum < 1.0")
    if learning_rate <= 0.0:
        raise ValueError("FT_LEARNING_RATE must be > 0.0")
    return Settings(
        input_dim=input_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        learning_rate=learning_rate,
        momentum=momentum,
        seed=seed,
        data_dir=data_dir,
        checkpoint_name=checkpoint_name,
        max_job_history=max_job_history,
        fail_next_saves=fail_next_saves,
    )
