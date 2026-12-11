"""Linear and circular instance patterns. Not sketch patterns or skeletons.

Copies are new world-placed instances of the same catalogue part. Mates are
not duplicated. Feature-level hole patterns, mirrors of B-rep bodies, and
top-down skeletons stay missing.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any, Literal

import numpy as np

from .assembly import Assembly
from .solids import Transform

SCHEMA_ID = "franklin.instance_pattern.v1"
PatternKind = Literal["linear", "circular"]


def _unique_id(assembly: Assembly, prefix: str, index: int) -> str:
    candidate = f"{prefix}_{index}"
    existing = {item.instance_id for item in assembly.instances}
    if candidate not in existing:
        return candidate
    suffix = 0
    while f"{candidate}_{suffix}" in existing:
        suffix += 1
    return f"{candidate}_{suffix}"


@gated("physical_agent.hardware.instance_patterns.pattern_instances")
def pattern_instances(
    assembly: Assembly,
    source_id: str,
    *,
    kind: PatternKind,
    count: int,
    offset_m: tuple[float, float, float] | None = None,
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0),
    angle_deg: float | None = None,
    origin_m: tuple[float, float, float] | None = None,
    id_prefix: str = "",
) -> dict[str, Any]:
    """Place ``count`` copies of ``source_id``. Index 0 is the source itself."""

    source = assembly.instance(source_id)
    if count < 2:
        raise ValueError("pattern count must be at least 2 (source plus one copy)")
    prefix = id_prefix or f"{source_id}_pat"
    placements = assembly.solve()
    base = placements[source_id]
    created: list[str] = []

    if kind == "linear":
        if offset_m is None:
            raise ValueError("linear pattern needs offset_m; not inventing a pitch")
        step = np.asarray(offset_m, dtype=float)
        if float(np.linalg.norm(step)) < 1e-12:
            raise ValueError("linear offset_m must be a non-zero vector")
        for index in range(1, count):
            name = _unique_id(assembly, prefix, index)
            matrix = base.matrix.copy()
            matrix[:3, 3] = np.asarray(base.position_m, dtype=float) + step * index
            assembly.add(
                name,
                source.part.model_copy(deep=True),
                world_transform=Transform.from_matrix(matrix),
            )
            created.append(name)
    elif kind == "circular":
        if angle_deg is None:
            raise ValueError("circular pattern needs angle_deg between copies")
        axis_v = np.asarray(axis, dtype=float)
        norm = float(np.linalg.norm(axis_v))
        if norm < 1e-12:
            raise ValueError("circular axis must be a non-zero vector")
        axis_v = axis_v / norm
        pivot = np.asarray(
            origin_m if origin_m is not None else base.position_m, dtype=float
        )
        angle = math.radians(float(angle_deg))
        for index in range(1, count):
            name = _unique_id(assembly, prefix, index)
            theta = angle * index
            # Rodrigues rotation of the origin about axis through pivot.
            rel = np.asarray(base.position_m, dtype=float) - pivot
            rotated = (
                rel * math.cos(theta)
                + np.cross(axis_v, rel) * math.sin(theta)
                + axis_v * np.dot(axis_v, rel) * (1.0 - math.cos(theta))
            )
            matrix = base.matrix.copy()
            matrix[:3, 3] = pivot + rotated
            assembly.add(
                name,
                source.part.model_copy(deep=True),
                world_transform=Transform.from_matrix(matrix),
            )
            created.append(name)
    else:  # pragma: no cover - Literal guard
        raise ValueError(f"unknown pattern kind {kind!r}")

    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "kind": kind,
        "source_id": source_id,
        "count": count,
        "created": created,
        "mates_copied": False,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "World-placed copies of the catalogue part. Not a feature pattern, "
            "not a mirror of a B-rep, not a skeleton."
        ),
    }


__all__ = ["SCHEMA_ID", "pattern_instances"]
