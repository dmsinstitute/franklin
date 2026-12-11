"""AABB face/edge/vertex queries. Not inspector-grade B-rep measure.

Studio already reports part-centre distance and AABB gap. This names the six
AABB faces, twelve edges, and eight vertices so a query has something to
point at. Imported STEP remains an AABB until a solid mesher lands.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

import numpy as np

from .assembly import Assembly

SCHEMA_ID = "franklin.geometry_measure.v1"
AXES = ("x", "y", "z")


def _aabb(assembly: Assembly, instance_id: str) -> tuple[np.ndarray, np.ndarray]:
    placements = assembly.solve()
    instance = assembly.instance(instance_id)
    mesh = instance.part.collision_mesh().transformed(placements[instance_id])
    low, high = mesh.bounds()
    return np.asarray(low, dtype=float), np.asarray(high, dtype=float)


@gated("physical_agent.hardware.geometry_measure.measure_aabb_features")
def measure_aabb_features(assembly: Assembly, instance_id: str) -> dict[str, Any]:
    """Six faces, twelve edges, eight vertices of the collision AABB."""

    low, high = _aabb(assembly, instance_id)
    faces = []
    for axis, name in enumerate(AXES):
        for sign, label, value in ((-1.0, "min", low[axis]), (1.0, "max", high[axis])):
            centroid = (low + high) / 2.0
            centroid[axis] = value
            normal = [0.0, 0.0, 0.0]
            normal[axis] = sign
            faces.append(
                {
                    "id": f"{name}_{label}",
                    "centroid_m": [float(v) for v in centroid],
                    "normal": normal,
                }
            )
    vertices = []
    for ix in (0, 1):
        for iy in (0, 1):
            for iz in (0, 1):
                point = [
                    float(low[0] if ix == 0 else high[0]),
                    float(low[1] if iy == 0 else high[1]),
                    float(low[2] if iz == 0 else high[2]),
                ]
                vertices.append({"id": f"v{ix}{iy}{iz}", "position_m": point})
    edges = []
    for axis, name in enumerate(AXES):
        for a in (0, 1):
            for b in (0, 1):
                start = [float(low[0]), float(low[1]), float(low[2])]
                end = [float(high[0]), float(high[1]), float(high[2])]
                coords = [low, high]
                if axis == 0:
                    start = [float(low[0]), float(coords[a][1]), float(coords[b][2])]
                    end = [float(high[0]), float(coords[a][1]), float(coords[b][2])]
                    edge_id = f"x_y{a}_z{b}"
                elif axis == 1:
                    start = [float(coords[a][0]), float(low[1]), float(coords[b][2])]
                    end = [float(coords[a][0]), float(high[1]), float(coords[b][2])]
                    edge_id = f"y_x{a}_z{b}"
                else:
                    start = [float(coords[a][0]), float(coords[b][1]), float(low[2])]
                    end = [float(coords[a][0]), float(coords[b][1]), float(high[2])]
                    edge_id = f"z_x{a}_y{b}"
                length = float(np.linalg.norm(np.asarray(end) - np.asarray(start)))
                edges.append(
                    {
                        "id": edge_id,
                        "a_m": start,
                        "b_m": end,
                        "length_m": length,
                    }
                )
    size = high - low
    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "instance_id": instance_id,
        "low_m": [float(v) for v in low],
        "high_m": [float(v) for v in high],
        "size_m": [float(v) for v in size],
        "faces": faces,
        "edges": edges,
        "vertices": vertices,
        "brep": "missing",
        "fidelity": "estimated",
        "physical_validation": False,
        "note": "Collision AABB features. Not B-rep faces of a STEP solid.",
    }


@gated("physical_agent.hardware.geometry_measure.measure_pair")
def measure_pair(assembly: Assembly, a: str, b: str) -> dict[str, Any]:
    """Centre distance plus AABB gap between two instances."""

    low_a, high_a = _aabb(assembly, a)
    low_b, high_b = _aabb(assembly, b)
    centre_a = (low_a + high_a) / 2.0
    centre_b = (low_b + high_b) / 2.0
    delta = centre_b - centre_a
    gaps = np.maximum(low_a - high_b, low_b - high_a)
    gaps = np.maximum(gaps, 0.0)
    clearance = float(np.linalg.norm(gaps))
    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "a": a,
        "b": b,
        "centre_distance_m": float(np.linalg.norm(delta)),
        "delta_m": [float(v) for v in delta],
        "aabb_gap_m": [float(v) for v in gaps],
        "clearance_m": clearance,
        "overlapping": bool(np.all(high_a > low_b) and np.all(high_b > low_a)),
        "fidelity": "estimated",
        "physical_validation": False,
        "note": "AABB clearance. Not a face-to-face B-rep distance.",
    }


__all__ = ["SCHEMA_ID", "measure_aabb_features", "measure_pair"]
