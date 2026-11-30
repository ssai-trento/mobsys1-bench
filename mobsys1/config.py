"""Configuration files, paths and deterministic seeds."""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def benchmark_config(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or CONFIGS / "benchmark.yaml")


def models_config(path: str | Path | None = None) -> dict[str, Any]:
    return load_yaml(path or CONFIGS / "models.yaml")


def path(cfg: dict[str, Any], key: str) -> Path:
    """A directory of `paths`, relative to the repository root unless absolute."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def stable_seed(*parts: Any) -> int:
    """32-bit seed from arbitrary parts, independent of PYTHONHASHSEED."""
    return zlib.crc32("\x1f".join(str(p) for p in parts).encode("utf-8")) & 0x7FFFFFFF


def rng_for(*parts: Any) -> np.random.Generator:
    return np.random.default_rng(stable_seed(*parts))


def slug(name: str) -> str:
    """File-name-safe version of a model id."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
