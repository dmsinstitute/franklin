"""Exploded assembly transforms. Not a ballooned drawing package.

Each instance is offset away from the assembly centroid along the vector from
the centroid to its own origin, scaled by generation depth in the mate tree.
The live assembly is not mutated. Balloons and illustrated work instructions
remain absent.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

import numpy as np

from .assembly import Assembly
from .solids import Transform

SCHEMA_ID = "franklin.exploded_view.v1"


@gated("physical_agent.hardware.exploded.exploded_transforms")
def exploded_transforms(
    assembly: Assembly,
    *,
    factor: float = 1.5,
    poses: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Return exploded world transforms without mutating the assembly."""

    if not assembly.instances:
        raise ValueError("empty assembly; nothing to explode")
    if factor < 0.0:
        raise ValueError("explode factor must be non-negative")

    placements = assembly.solve(poses)
    origins = np.array(
        [placements[item.instance_id].matrix[:3, 3] for item in assembly.instances],
        dtype=float,
    )
    centroid = origins.mean(axis=0)
    depth: dict[str, int] = {}
    by_child = {mate.child: mate.parent for mate in assembly.tree_mates()}
    for item in assembly.instances:
        name = item.instance_id
        walk = 0
        seen: set[str] = set()
        current = name
        while current in by_child and current not in seen:
            seen.add(current)
            current = by_child[current]
            walk += 1
        depth[name] = walk

    exploded: dict[str, dict[str, Any]] = {}
    for item in assembly.instances:
        pose = placements[item.instance_id]
        origin = pose.matrix[:3, 3]
        offset = origin - centroid
        scale = factor * (1.0 + 0.35 * depth[item.instance_id])
        shifted = origin + offset * (scale - 1.0)
        matrix = pose.matrix.copy()
        matrix[:3, 3] = shifted
        exploded[item.instance_id] = Transform.from_matrix(matrix).model_dump(
            mode="json"
        )

    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "factor": float(factor),
        "centroid_m": [float(v) for v in centroid],
        "instance_count": len(exploded),
        "transforms": exploded,
        "depths": depth,
        "fidelity": "estimated",
        "physical_validation": False,
        "mutated": False,
        "note": (
            "Exploded placement preview. Not ballooned BOM, not illustrated "
            "work instructions, not a drawing view."
        ),
    }


__all__ = ["SCHEMA_ID", "exploded_transforms"]
