"""DXF profile import: 2D loops become a thin custom part.

Franklin already exported millimetre XY footprints. Import reads LINE,
LWPOLYLINE, and CIRCLE entities and pads the outer loop. Circles inside the
outer loop become holes. 3D meshes, splines, and blocks are refused rather
than approximated.

The result is estimated sheet stock, not a kerf-compensated toolpath.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import math
from pathlib import Path
from typing import Any

from .catalogue import CatalogPart
from .features import Feature, PartDesign, build_part_design
from .sketch import Loop, Sketch, circle as circle_loop, polygon

SCHEMA_ID = "franklin.dxf_import.v1"
MM = 1000.0
_STITCH_TOL_MM = 0.05


class DxfImportError(ValueError):
    """The DXF had nothing Franklin can pad honestly."""


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _stitch_lines(
    segments: list[tuple[tuple[float, float], tuple[float, float]]],
) -> list[list[tuple[float, float]]]:
    unused = list(segments)
    loops: list[list[tuple[float, float]]] = []
    while unused:
        start, end = unused.pop()
        chain = [start, end]
        progressed = True
        while progressed:
            progressed = False
            for index, (left, right) in enumerate(unused):
                if _dist(chain[-1], left) <= _STITCH_TOL_MM:
                    chain.append(right)
                    unused.pop(index)
                    progressed = True
                    break
                if _dist(chain[-1], right) <= _STITCH_TOL_MM:
                    chain.append(left)
                    unused.pop(index)
                    progressed = True
                    break
        if _dist(chain[0], chain[-1]) <= _STITCH_TOL_MM and len(chain) >= 4:
            loops.append(chain[:-1])
    return loops


def _loop_area(points: list[tuple[float, float]]) -> float:
    total = 0.0
    for (x0, y0), (x1, y1) in zip(points, points[1:] + points[:1], strict=False):
        total += x0 * y1 - x1 * y0
    return abs(total) * 0.5


def _point_in_loop(point: tuple[float, float], loop: list[tuple[float, float]]) -> bool:
    x, y = point
    inside = False
    for (x0, y0), (x1, y1) in zip(loop, loop[1:] + loop[:1], strict=False):
        if ((y0 > y) != (y1 > y)) and (
            x < (x1 - x0) * (y - y0) / ((y1 - y0) or 1e-18) + x0
        ):
            inside = not inside
    return inside


def _centroid(points: list[tuple[float, float]]) -> tuple[float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def parse_dxf_profiles(path: str | Path) -> dict[str, Any]:
    """Read millimetre LINE / LWPOLYLINE / CIRCLE entities from a DXF."""

    try:
        import ezdxf
    except ImportError as exc:
        raise DxfImportError(
            "DXF import needs ezdxf; install it or keep DXF export-only"
        ) from exc

    document = ezdxf.readfile(str(path))
    model = document.modelspace()
    lines: list[tuple[tuple[float, float], tuple[float, float]]] = []
    polylines: list[list[tuple[float, float]]] = []
    circles: list[tuple[tuple[float, float], float]] = []
    refused: list[str] = []
    for entity in model:
        kind = entity.dxftype()
        if kind == "LINE":
            start = entity.dxf.start
            end = entity.dxf.end
            lines.append(((float(start.x), float(start.y)), (float(end.x), float(end.y))))
        elif kind == "LWPOLYLINE":
            points = [(float(p[0]), float(p[1])) for p in entity.get_points("xy")]
            if len(points) >= 3:
                polylines.append(points)
        elif kind == "CIRCLE":
            centre = entity.dxf.center
            circles.append(
                ((float(centre.x), float(centre.y)), float(entity.dxf.radius))
            )
        elif kind in {"ARC", "SPLINE", "INSERT", "3DFACE", "MESH", "POLYLINE"}:
            refused.append(kind)
    stitched = _stitch_lines(lines)
    loops = polylines + stitched
    return {
        "loops_mm": loops,
        "circles_mm": circles,
        "refused_entities": sorted(set(refused)),
        "line_count": len(lines),
    }


@gated("physical_agent.hardware.dxf_import.import_dxf_part")
def import_dxf_part(
    path: str | Path,
    *,
    part_id: str | None = None,
    thickness_m: float = 0.003,
    material: str = "6061-T6 aluminium",
) -> CatalogPart:
    """Pad the largest closed DXF profile into a thin custom part."""

    if thickness_m <= 0.0:
        raise DxfImportError("thickness_m must be positive")
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"DXF not found: {source}")
    parsed = parse_dxf_profiles(source)
    loops = parsed["loops_mm"]
    circles = parsed["circles_mm"]
    if not loops and not circles:
        raise DxfImportError(
            "DXF has no closed LINE/LWPOLYLINE/CIRCLE profile to pad"
        )
    if parsed["refused_entities"] and not loops and not circles:
        raise DxfImportError(
            "DXF uses "
            + ", ".join(parsed["refused_entities"])
            + "; Franklin imports planar LINE/LWPOLYLINE/CIRCLE only"
        )

    outer_points: list[tuple[float, float]] | None = None
    outer_circle: tuple[tuple[float, float], float] | None = None
    if loops:
        outer_points = max(loops, key=_loop_area)
    if circles:
        biggest = max(circles, key=lambda item: item[1])
        if outer_points is None or (math.pi * biggest[1] ** 2) > _loop_area(outer_points):
            outer_circle = biggest
            outer_points = None

    if outer_circle is not None:
        (cx, cy), radius = outer_circle
        outer = circle_loop(radius / MM, centre=(cx / MM, cy / MM))
        hole_circles = [item for item in circles if item is not biggest]
        inner_loops: list[Loop] = []
    else:
        assert outer_points is not None
        pts = [(x / MM, y / MM) for x, y in outer_points]
        outer = polygon(pts)
        hole_circles = [
            item
            for item in circles
            if _point_in_loop(item[0], outer_points) and item[1] > 0.0
        ]
        inner_loops = []
        for loop in loops:
            if loop is outer_points:
                continue
            if _loop_area(loop) <= 0.0:
                continue
            if not _point_in_loop(_centroid(loop), outer_points):
                continue
            candidate = polygon([(x / MM, y / MM) for x, y in loop])
            if candidate.is_self_intersecting():
                continue
            inner_loops.append(candidate)

    sketch = Sketch(
        id="dxf_profile",
        plane="XY",
        outer=outer,
        inner=inner_loops,
    )
    features = [
        Feature(id="pad", kind="pad", sketch="dxf_profile", depth_m=float(thickness_m)),
    ]
    holes = [
        {
            "diameter_m": 2.0 * radius / MM,
            "x_m": cx / MM,
            "y_m": cy / MM,
        }
        for (cx, cy), radius in hole_circles
    ]
    if holes:
        features.append(Feature(id="holes", kind="hole", holes=holes))

    stem = source.stem.replace(" ", "_") or "dxf_profile"
    design = PartDesign(
        id=part_id or f"dxf_{stem}",
        name=f"DXF profile {source.name}",
        material=material,
        sketches=[sketch],
        features=features,
    )
    part, report = build_part_design(design)
    if part is None:
        raise DxfImportError(report.failure or "DXF profile failed to build")
    payload = source.read_bytes()
    part.parameters["source_path"] = str(source.resolve())
    part.parameters["source_sha256"] = hashlib.sha256(payload).hexdigest()
    part.parameters["backend"] = "dxf_profile"
    part.parameters["fidelity"] = "estimated"
    part.parameters["physical_validation"] = False
    part.parameters["dxf_import"] = {
        "schema": SCHEMA_ID,
        "thickness_m": float(thickness_m),
        "refused_entities": parsed["refused_entities"],
        "built": report.as_dict(),
        "note": "Planar profile pad; not kerf-aware CAM and not a 3D B-rep.",
    }
    part.category = "imported"
    return part


__all__ = ["DxfImportError", "SCHEMA_ID", "import_dxf_part", "parse_dxf_profiles"]
