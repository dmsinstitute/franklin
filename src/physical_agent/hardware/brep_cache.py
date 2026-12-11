"""Content-addressed cache for feature-tree builds.

A modelled part costs roughly a quarter of a second to build: OpenCascade has
to run the booleans and then tessellate the result. That is unnoticeable once
and unusable seventy-three times, which is exactly what a palette refresh or a
document open asks for. Without a cache the choice is between parts that are
the right shape and a studio that responds, and that choice is what kept the
catalogue on unioned primitives.

The key is the feature tree itself. A ``PartDesign`` is a value: the same
sketches and the same features produce the same solid, so the serialised design
hashes to a name for its own result. Nothing else belongs in the key — not the
part id, which is cosmetic, and not the caller, which is irrelevant. Two
builders that happen to describe the same bracket share one entry.

What is stored is the *output* of the kernel, not the kernel's state: vertices,
triangles, normals, the volume it measured, and the ports the holes became. A
hit therefore skips OpenCascade entirely, which is why a hit is three orders of
magnitude cheaper than a miss rather than merely faster.

Two levels, because they fail differently. The in-process memo is exact and
vanishes with the interpreter. The disk level survives restarts, which is what
makes the *first* palette draw of a session fast, and is versioned by
``CACHE_VERSION``: tessellation is not a stable function of the design across
kernel versions, so a stale entry is a wrong mesh rather than a slow one. Bump
the version and every entry is orphaned rather than trusted.

A cache that hides failures would be worse than none, so a build that failed is
never stored. Corrupt or unreadable entries are treated as misses and deleted,
because the fallback -- building it again -- is always available and always
correct.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .catalogue import CatalogPart
from .features import BuildReport, PartDesign, build_part_design
from .solids import Mesh

#: Bumped when the stored shape stops meaning what it meant. Tessellation
#: parameters, the mesh schema, and the kernel's own boolean behaviour all
#: change the bytes for an unchanged design, and a stale mesh is a silently
#: wrong part rather than a slow one.
CACHE_VERSION = 3

#: Entries above this many triangles are still returned but not written. A
#: pathological design can tessellate into megabytes, and a cache that fills
#: the disk to save 250 ms is a bad trade.
MAX_CACHED_TRIANGLES = 200_000

_MEMO: dict[str, tuple[CatalogPart, BuildReport]] = {}


def cache_root() -> Path:
    """Where entries live. Overridable, mostly so tests do not touch $HOME."""

    override = os.environ.get("FRANKLIN_BREP_CACHE")
    if override:
        return Path(override).expanduser()
    base = os.environ.get("XDG_CACHE_HOME") or "~/.cache"
    return Path(base).expanduser() / "franklin" / "brep"


def design_key(design: PartDesign) -> str:
    """A name for what this design builds.

    The id and name are excluded deliberately: they label the part, they do not
    shape it. Including them would give two names to one solid and halve the
    hit rate for no gain in correctness.
    """

    payload = design.model_dump(mode="json")
    payload.pop("id", None)
    payload.pop("name", None)
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]
    return f"v{CACHE_VERSION}_{digest}"


def _entry_path(key: str) -> Path:
    # One level of fan-out: a flat directory of thousands of files is slow to
    # stat on some filesystems and unpleasant to look at on all of them.
    return cache_root() / key[:6] / f"{key}.json"


def _load(path: Path) -> tuple[CatalogPart, BuildReport] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        part = CatalogPart.model_validate(payload["part"])
        mesh = payload.get("display_mesh")
        if mesh:
            part.display_mesh = Mesh(
                vertices=[tuple(v) for v in mesh["vertices"]],
                triangles=[tuple(t) for t in mesh["triangles"]],
                normals=[tuple(n) for n in mesh.get("normals", [])],
            )
        report = BuildReport.model_validate(payload["report"])
    except (OSError, ValueError, KeyError, TypeError):
        # Unreadable, truncated, or written by an incompatible schema. Rebuild
        # rather than propagate: the source of truth is the design, not this.
        with contextlib.suppress(OSError):
            path.unlink()
        return None
    return part, report


def _store(path: Path, part: CatalogPart, report: BuildReport) -> None:
    mesh = part.display_mesh
    if mesh is not None and len(mesh.triangles) > MAX_CACHED_TRIANGLES:
        return
    payload: dict[str, Any] = {
        "part": part.model_dump(mode="json"),
        "report": report.model_dump(mode="json"),
    }
    if mesh is not None and mesh.triangles:
        payload["display_mesh"] = {
            "vertices": [list(v) for v in mesh.vertices],
            "triangles": [list(t) for t in mesh.triangles],
            "normals": [list(n) for n in mesh.normals],
        }
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write-then-rename: a reader must never see a half-written entry, and
        # two processes building the same part at once is normal here.
        handle, temporary = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, separators=(",", ":"))
        os.replace(temporary, path)
    except OSError:
        # A cache that cannot write is still a cache that can build.
        pass


def _has_edge_break(design: PartDesign) -> bool:
    return any(
        feature.kind in {"fillet", "chamfer"} for feature in design.features
    )


def cached_build(
    design: PartDesign, *, use_disk: bool = True
) -> tuple[CatalogPart | None, BuildReport]:
    """``build_part_design`` with its result memoised by design content.

    Returns a *copy* on every call. Callers rename parts, retag ports and edit
    parameters; handing out the cached object would let one builder's cosmetic
    edit rewrite another's part.
    """

    key = design_key(design)
    hit = _MEMO.get(key)
    if hit is None and use_disk:
        loaded = _load(_entry_path(key))
        if loaded is not None:
            _MEMO[key] = loaded
            hit = loaded

    if hit is None:
        part, report = build_part_design(design)
        if part is None and _has_edge_break(design):
            # Edge breaks are the fragile step. A chamfer has to fit in the
            # space between two features and has to find edges to act on; where
            # it cannot, OpenCascade fails the *whole* tree rather than that
            # one operation. The part without its edge break is still the right
            # part, so retry without it -- losing a bolt pattern because a
            # 0.3 mm chamfer did not fit would be a far worse trade.
            #
            # This lives here rather than in one caller so every path through
            # the cache gets it: the alternative was a plate that kept its
            # holes and a ball nut that silently degraded to a box.
            plain = design.model_copy(
                deep=True,
                update={
                    "features": [
                        feature for feature in design.features
                        if feature.kind not in {"fillet", "chamfer"}
                    ]
                },
            )
            retry, retry_report = build_part_design(plain)
            if retry is not None:
                retry_report.failure = f"edge break omitted: {report.failure}"
                part, report = retry, retry_report
        if part is None:
            # Failures are never cached: they are usually a missing kernel, and
            # that is a property of the machine, not of the design.
            return None, report
        _MEMO[key] = (part, report)
        if use_disk:
            _store(_entry_path(key), part, report)
        hit = (part, report)

    part, report = hit
    clone = part.model_copy(deep=True)
    clone.display_mesh = part.display_mesh
    clone.id = design.id
    clone.name = design.name or design.id
    return clone, report


def clear_cache(*, disk: bool = False) -> int:
    """Drop memoised builds. Returns the number of disk entries removed."""

    _MEMO.clear()
    if not disk:
        return 0
    removed = 0
    root = cache_root()
    if not root.exists():
        return 0
    for path in root.rglob("*.json"):
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def cache_stats() -> dict[str, Any]:
    """What the cache is holding, for the studio's diagnostics panel."""

    root = cache_root()
    entries = list(root.rglob("*.json")) if root.exists() else []
    return {
        "memo_entries": len(_MEMO),
        "disk_entries": len(entries),
        "disk_bytes": sum(
            path.stat().st_size for path in entries if path.exists()
        ),
        "root": str(root),
        "version": CACHE_VERSION,
    }


__all__ = [
    "CACHE_VERSION",
    "cache_root",
    "cache_stats",
    "cached_build",
    "clear_cache",
    "design_key",
]
