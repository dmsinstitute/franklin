"""Safe compressed display-mesh cache for fast document reopening.

Display meshes are derived presentation geometry and are deliberately excluded
from design hashes. A document may therefore reference a local cache entry by
relative path and content hash. If the entry is absent, corrupt, outside the
document directory, or has a different mesh hash, normal kernel rehydration
continues and the editable source remains authoritative.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

from .solids import Mesh

CACHE_SCHEMA = "franklin.display_mesh_cache.v1"


def _mesh_payload(mesh: Mesh) -> dict[str, Any]:
    return {
        "vertices": [list(vertex) for vertex in mesh.vertices],
        "triangles": [list(face) for face in mesh.triangles],
        "normals": [list(normal) for normal in mesh.normals],
    }


def write_mesh_cache(path: str | Path, mesh: Mesh) -> str:
    """Write one compressed mesh cache and return its authoritative mesh hash."""

    payload = {
        "schema": CACHE_SCHEMA,
        "mesh_sha256": mesh.content_sha256,
        "mesh": _mesh_payload(mesh),
    }
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(target, "wt", encoding="utf-8", compresslevel=6) as stream:
        json.dump(payload, stream, separators=(",", ":"), ensure_ascii=True)
    return mesh.content_sha256


def read_mesh_cache(path: str | Path, expected_sha256: str | None = None) -> Mesh | None:
    """Read and validate a cache entry, returning ``None`` on any mismatch."""

    target = Path(path)
    try:
        opener = gzip.open if target.suffix == ".gz" else open
        with opener(target, "rt", encoding="utf-8") as stream:
            payload = json.load(stream)
        if payload.get("schema") != CACHE_SCHEMA:
            return None
        mesh = Mesh.model_validate(payload["mesh"])
        recorded = str(payload.get("mesh_sha256") or "")
        if recorded != mesh.content_sha256:
            return None
        if expected_sha256 is not None and recorded != expected_sha256:
            return None
        return mesh
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _safe_cache_path(document_dir: Path, relative_path: str) -> Path | None:
    candidate = Path(relative_path)
    if candidate.is_absolute():
        return None
    try:
        resolved_dir = document_dir.resolve()
        resolved = (resolved_dir / candidate).resolve()
        resolved.relative_to(resolved_dir)
    except (OSError, ValueError):
        return None
    return resolved


def rehydrate_cached_display_meshes(assembly: Any, document_dir: str | Path) -> int:
    """Hydrate valid per-part display caches before invoking kernel builders."""

    root = Path(document_dir)
    restored = 0
    for instance in getattr(assembly, "instances", []):
        part = instance.part
        if part.display_mesh is not None and part.display_mesh.triangles:
            continue
        relative = part.parameters.get("display_mesh_cache")
        if not isinstance(relative, str) or not relative:
            continue
        path = _safe_cache_path(root, relative)
        if path is None:
            continue
        expected = part.parameters.get("display_mesh_cache_sha256")
        mesh = read_mesh_cache(path, expected_sha256=str(expected) if expected else None)
        if mesh is None:
            continue
        part.display_mesh = mesh
        part.parameters["display_cache_status"] = "hydrated"
        restored += 1
    return restored


__all__ = [
    "CACHE_SCHEMA",
    "read_mesh_cache",
    "rehydrate_cached_display_meshes",
    "write_mesh_cache",
]
