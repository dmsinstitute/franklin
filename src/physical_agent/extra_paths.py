"""Put in-tree optional extras on ``sys.path``.

Franklin Bio, Nano, Neuro, and Interface live under ``modules/`` as their own
top-level packages. Core must not import them, but it still has to *find*
them.
Launchers set ``PYTHONPATH=src``, and an editable install that only mapped
``src`` cannot see ``franklin_neuro.models.program``. Prepending the extra
directories when those files exist is not a static import: delete
``modules/neuro`` and Core still starts, with the extra reported missing.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

#: folder under modules/ → importable package name
OPTIONAL_EXTRAS: tuple[tuple[str, str], ...] = (
    ("bio", "franklin_bio"),
    ("nano", "franklin_nano"),
    ("neuro", "franklin_neuro"),
    ("interface", "franklin_interface"),
)


def checkout_root(*, start: Path | None = None) -> Path | None:
    """Franklin checkout root, or None for a site-packages install with no tree."""

    origins: list[Path] = []
    if start is not None:
        origins.append(Path(start).resolve())
    origins.append(Path(__file__).resolve())
    seen: set[Path] = set()
    for origin in origins:
        for parent in origin.parents:
            if parent in seen:
                continue
            seen.add(parent)
            if (parent / "src" / "physical_agent" / "__init__.py").is_file() and (
                parent / "modules"
            ).is_dir():
                return parent
    return None


def optional_extra_dir(folder: str, *, start: Path | None = None) -> Path | None:
    """``modules/<folder>`` containing ``franklin_<folder>/__init__.py``."""

    package = f"franklin_{folder}"
    root = checkout_root(start=start)
    if root is None:
        return None
    directory = root / "modules" / folder
    if (directory / package / "__init__.py").is_file():
        return directory
    return None


def ensure_optional_extra_paths(*, start: Path | None = None) -> list[str]:
    """Put each present extra first on ``sys.path``. Return the entries added."""

    added: list[str] = []
    for folder, _package in OPTIONAL_EXTRAS:
        directory = optional_extra_dir(folder, start=start)
        if directory is None:
            continue
        entry = str(directory)
        if entry in sys.path:
            sys.path.remove(entry)
        sys.path.insert(0, entry)
        added.append(entry)
    fel_root = ensure_fel_language_path(start=start)
    if fel_root:
        added.append(fel_root)
    if added:
        importlib.invalidate_caches()
    return added


def ensure_fel_language_path(*, start: Path | None = None) -> str | None:
    """Put the checkout root on ``sys.path`` so ``import fel`` works.

    The knowledge-language package lives at ``fel/`` next to ``src/``. Launchers
    set ``PYTHONPATH=src``, which cannot see it. Prepending the checkout root
    when ``fel/kernel/terms.py`` exists is the same construction as the extras:
    delete the tree and Core still starts.
    """

    root = checkout_root(start=start)
    if root is None:
        return None
    kernel = root / "fel" / "kernel" / "terms.py"
    if not kernel.is_file():
        return None
    entry = str(root)
    if entry in sys.path:
        sys.path.remove(entry)
    sys.path.insert(0, entry)
    return entry
