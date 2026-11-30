"""Load the YAML config into plain Python structures."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else REPO_ROOT / "config.yaml"
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def channel_names(cfg: dict[str, Any]) -> list[str]:
    return [c["name"] for c in cfg["simulation"]["channels"]]
