from __future__ import annotations

import shutil
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def benchmark_workspace(tmp_path: Path) -> Path:
    for directory in ("benchmarks", "components", "tools", "robots", "configs"):
        shutil.copytree(PROJECT_ROOT / directory, tmp_path / directory)
    return tmp_path
