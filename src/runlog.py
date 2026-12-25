"""Seeding and JSON result files shared by all training scripts."""

import json
import platform
import random
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

# Only changes here count as dirty: results/ and docs/ change while training runs.
CODE_PATHS = ["src", "pyproject.toml", "uv.lock"]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and GPU)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _git(*args: str) -> str:
    """Run git in the current directory and return its output; raise if it fails."""
    done = subprocess.run(["git", *args], check=True, capture_output=True, text=True)
    return done.stdout.strip()


def _is_dirty() -> bool:
    return bool(_git("status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS))


def check_can_run(path: Path, allow_dirty: bool = False) -> None:
    """Fail before training if the result could not be saved afterwards."""
    if path.exists():
        raise FileExistsError(f"result already exists: {path}")
    if not allow_dirty and _is_dirty():
        raise RuntimeError(f"uncommitted changes in {CODE_PATHS}; commit them first")


def save_result(path: Path, config: dict, metrics: dict, allow_dirty: bool = False) -> None:
    """Write one run to a new JSON file; an existing file is never overwritten."""
    if "seed" not in config:
        raise KeyError("config must contain 'seed'")
    check_can_run(path, allow_dirty)
    versions = {"python": platform.python_version(), "torch": torch.__version__}
    for package in ["torchvision", "medmnist", "numpy", "scikit-learn"]:
        versions[package] = version(package)
    result = {
        "config": config,
        "metrics": metrics,
        "commit": _git("rev-parse", "HEAD"),
        "dirty": _is_dirty(),
        "versions": versions,
        "finished_at": datetime.now(UTC).isoformat(),
    }
    # Serialise first, so a bad value cannot leave a half-written file.
    text = json.dumps(result, indent=2, allow_nan=False)  # NaN/inf: ValueError
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        file.write(text + "\n")
