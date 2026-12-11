"""Harness bend-radius screen on an optional polyline.

Point-to-point harness lengths already exist. Flex life does not. Given
waypoints, this checks discrete three-point radii against a declared minimum
and reports missing when no route is supplied.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

SCHEMA_ID = "franklin.harness_bend_screen.v1"


def _radius(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float | None:
    ab = (b[0] - a[0], b[1] - a[1], b[2] - a[2])
    cb = (b[0] - c[0], b[1] - c[1], b[2] - c[2])
    ab_n = math.sqrt(ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2)
    cb_n = math.sqrt(cb[0] ** 2 + cb[1] ** 2 + cb[2] ** 2)
    if ab_n < 1e-12 or cb_n < 1e-12:
        return None
    dot = max(-1.0, min(1.0, (ab[0] * cb[0] + ab[1] * cb[1] + ab[2] * cb[2]) / (ab_n * cb_n)))
    angle = math.acos(dot)
    if angle < 1e-6 or abs(math.pi - angle) < 1e-6:
        return None
    # Circumradius of triangle ABC, via chord lengths.
    ac = math.sqrt((c[0] - a[0]) ** 2 + (c[1] - a[1]) ** 2 + (c[2] - a[2]) ** 2)
    if ac < 1e-12:
        return None
    cross_n = math.sqrt(
        (ab[1] * (c[2] - a[2]) - ab[2] * (c[1] - a[1])) ** 2
        + (ab[2] * (c[0] - a[0]) - ab[0] * (c[2] - a[2])) ** 2
        + (ab[0] * (c[1] - a[1]) - ab[1] * (c[0] - a[0])) ** 2
    )
    if cross_n < 1e-18:
        return float("inf")
    return (ab_n * cb_n * ac) / (2.0 * cross_n)


@gated("physical_agent.hardware.harness_bends.screen_harness_bends")
def screen_harness_bends(
    waypoints_m: list[list[float]] | None,
    *,
    min_radius_m: float,
    harness_id: str = "",
) -> dict[str, Any]:
    """Check a 3D polyline against a declared minimum bend radius.

    No waypoints → ``status=missing``. Flex-life cycles are never invented.
    """

    if min_radius_m <= 0.0:
        raise ValueError("min_radius_m must be positive")
    if not waypoints_m:
        return {
            "ok": False,
            "schema": SCHEMA_ID,
            "harness_id": harness_id,
            "status": "missing",
            "fidelity": "missing",
            "physical_validation": False,
            "note": "No route waypoints; bend radius cannot be screened.",
        }
    points = [tuple(float(v) for v in item) for item in waypoints_m]
    if any(len(item) != 3 for item in points):
        raise ValueError("each waypoint must be [x, y, z] metres")
    if len(points) < 3:
        return {
            "ok": False,
            "schema": SCHEMA_ID,
            "harness_id": harness_id,
            "status": "missing",
            "fidelity": "missing",
            "physical_validation": False,
            "note": "A bend radius needs three waypoints; this route is a segment.",
        }
    violations: list[dict[str, Any]] = []
    radii: list[float] = []
    for index in range(1, len(points) - 1):
        radius = _radius(points[index - 1], points[index], points[index + 1])
        if radius is None:
            continue
        radii.append(radius)
        if radius < min_radius_m:
            violations.append(
                {
                    "index": index,
                    "radius_m": radius,
                    "min_radius_m": min_radius_m,
                }
            )
    return {
        "ok": not violations,
        "schema": SCHEMA_ID,
        "harness_id": harness_id,
        "status": "computed" if radii else "missing",
        "fidelity": "computed" if radii else "missing",
        "physical_validation": False,
        "min_radius_m": float(min_radius_m),
        "waypoint_count": len(points),
        "min_observed_radius_m": min(radii) if radii else None,
        "violations": violations,
        "flex_life": "missing",
        "note": (
            "Discrete three-point radius screen. Not a 3D routed harness, not "
            "flex-life, not cable stiffness."
        ),
    }


__all__ = ["SCHEMA_ID", "screen_harness_bends"]
