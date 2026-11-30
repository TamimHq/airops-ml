"""Small shared helpers."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def detect_device(requested: str = "auto") -> str:
    """Return 'cuda' if an NVIDIA GPU is visible (e.g. Colab), else 'cpu'."""
    if requested != "auto":
        return requested
    if shutil.which("nvidia-smi"):
        try:
            subprocess.run(["nvidia-smi"], check=True, capture_output=True, timeout=10)
            return "cuda"
        except Exception:
            pass
    return "cpu"


def save_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def load_json(path: str | Path):
    with open(path) as f:
        return json.load(f)
