"""Franklin Nano is optional: Core must never depend on it.

The module boundary is the one property of Nano that cannot be checked by
running Nano — it is a statement about Franklin Core, and it degrades silently.
One convenience import from ``src/physical_agent`` into ``franklin_nano`` and
Core stops working for everyone who did not install the extra, which is exactly
the failure the "completely optional module" requirement exists to prevent.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "src" / "physical_agent"
NANO = ROOT / "modules" / "nano" / "franklin_nano"


def _imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_core_never_imports_nano():
    offenders = []
    for path in CORE.rglob("*.py"):
        for name in _imported_names(path):
            if name == "franklin_nano" or name.startswith("franklin_nano."):
                offenders.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not offenders, (
        "Franklin Core must run without the Nano module installed:\n  "
        + "\n  ".join(offenders)
    )


def test_core_imports_without_nano_on_the_path():
    """Core imports cleanly in an interpreter that cannot see Nano at all."""

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.path = [p for p in sys.path if 'modules/nano' not in p]; "
            "import physical_agent.harness_gate; "
            "import physical_agent.hardware.catalogue; "
            "assert 'franklin_nano' not in sys.modules; "
            "print('core-ok')",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "core-ok" in result.stdout


@pytest.mark.skipif(not NANO.exists(), reason="Nano module not present")
def test_nano_depends_only_on_numpy_and_itself():
    """Nano's own imports stay inside a small, declared surface.

    Nano may read Franklin's types; it may not grow a dependency Core does not
    already carry, or the "optional" extra stops being installable on its own.
    """

    allowed = {
        "numpy",
        "scipy",
        "franklin_nano",
        "physical_agent",
        # standard library used across the module
        "__future__", "ast", "dataclasses", "enum", "hashlib", "json", "math",
        "os", "pathlib", "shutil", "subprocess", "sys", "time", "typing",
    }
    offenders = []
    for path in NANO.rglob("*.py"):
        for name in _imported_names(path):
            root = name.split(".")[0]
            if root not in allowed:
                offenders.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not offenders, "unexpected Nano dependency:\n  " + "\n  ".join(offenders)
