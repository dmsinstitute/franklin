"""Franklin Interface is optional: Core must never depend on it."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "src" / "physical_agent"
INTERFACE = ROOT / "modules" / "interface" / "franklin_interface"

sys.path.insert(0, str(ROOT / "modules" / "interface"))


def _imported_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module)
    return names


def test_core_never_imports_interface():
    offenders = []
    for path in CORE.rglob("*.py"):
        for name in _imported_names(path):
            if name == "franklin_interface" or name.startswith("franklin_interface."):
                offenders.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not offenders, (
        "Franklin Core must run without the Interface module installed:\n  "
        + "\n  ".join(offenders)
    )


def test_core_imports_without_interface_on_the_path():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.path = [p for p in sys.path if 'modules/interface' not in p]; "
            "import physical_agent; "
            "import physical_agent.harness_gate; "
            "assert 'franklin_interface' not in sys.modules; "
            "print('core-ok')",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "core-ok" in result.stdout


@pytest.mark.skipif(not INTERFACE.exists(), reason="Interface module not present")
def test_interface_is_independent_of_sibling_modules():
    offenders = []
    for path in INTERFACE.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for sibling in ("franklin_nano", "franklin_bio", "franklin_neuro"):
            if sibling in source:
                offenders.append(f"{path.relative_to(ROOT)} references {sibling}")
    assert not offenders, f"Interface depends on a sibling: {offenders}"


@pytest.mark.skipif(not INTERFACE.exists(), reason="Interface module not present")
def test_interface_depends_only_on_numpy_and_itself():
    allowed = {
        "numpy",
        "franklin_interface",
        "__future__",
        "argparse",
        "collections",
        "dataclasses",
        "hashlib",
        "itertools",
        "json",
        "math",
        "sys",
        "typing",
    }
    offenders = []
    for path in INTERFACE.rglob("*.py"):
        for name in _imported_names(path):
            root = name.split(".")[0]
            if root not in allowed:
                offenders.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not offenders, "unexpected Interface dependency:\n  " + "\n  ".join(offenders)
