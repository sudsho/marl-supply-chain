"""Misc utilities: config loading, seeding, run dir."""

from __future__ import annotations

import os
import random
from dataclasses import is_dataclass, fields
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def make_run_dir(base: str, name: str, seed: int) -> str:
    out = Path(base) / f"{name}_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    return str(out)


def update_dataclass(obj: Any, kwargs: Dict[str, Any]) -> Any:
    """Update a dataclass in place from a dict (only known fields)."""
    if not is_dataclass(obj):
        raise TypeError(f"{obj} is not a dataclass")
    valid = {f.name for f in fields(obj)}
    for k, v in kwargs.items():
        if k in valid:
            setattr(obj, k, v)
    return obj
