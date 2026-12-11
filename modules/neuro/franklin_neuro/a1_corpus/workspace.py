"""Configurable workspace for corpus data and derived artifacts."""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ROOT = Path.home() / ".local" / "share" / "franklin" / "a1"


def workspace_root(explicit: str | Path | None = None) -> Path:
    raw = explicit or os.environ.get("A1_WORKSPACE") or DEFAULT_ROOT
    root = Path(raw).expanduser()
    return root


def ensure_layout(root: Path | None = None) -> Path:
    root = workspace_root(root)
    for name in ("raw", "derivatives", "models", "logs", "manifests"):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root
