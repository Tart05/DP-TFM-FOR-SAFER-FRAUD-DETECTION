"""Configuration loading, validation, reproducibility seeding, and device helpers."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load and validate a YAML configuration file.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(config).__name__}")
    return config


def set_seed(seed: int = 42) -> None:
    """Set deterministic RNG seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve PyTorch compute device from configuration string."""
    pref = (device_pref or "auto").lower()
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def resolve_num_workers(requested_workers: int | None) -> int:
    """Enforce Windows-safe DataLoader worker count (`0` on Windows)."""
    workers = 0 if requested_workers is None else int(requested_workers)
    if os.name == "nt" and workers != 0:
        return 0
    if workers < 0:
        raise ValueError(f"num_workers must be >= 0, got {workers}")
    return workers
