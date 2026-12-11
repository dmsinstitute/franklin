"""CAD handoff: assembly STEP export and nominal DXF profiles.

STEP export compounds transformed solids through CadQuery when available.
Imported instances reuse their source STEP B-rep; catalogue primitives become
CadQuery solids — tubes keep their bore (annular extrusion), not a filled
cylinder. DXF export writes millimetre XY footprints from authored solids
(boxes as rectangles, tubes/cylinders as circles) plus hole ports — not
kerf-compensated toolpaths.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np

from physical_agent.adapters.cad import CadBackendUnavailable, CadQueryAdapter

from .assembly import Assembly
from .solids import Solid, Transform

MM = 1000.0


def _solid_to_cq(cq: Any, solid: Solid) -> Any:
    """Build one CadQuery solid in millimetres from a Franklin primitive."""

    local = solid.transform
    rx, ry, rz = (math.degrees(v) for v in local.rotation_euler_xyz_rad)
    px, py, pz = (v * MM for v in local.position_m)

    if solid.shape == "mesh":
        # STEP is a boundary representation of analytic surfaces. A sculpted
        # body has none: writing it would emit a shell of several thousand
        # planar facets that opens in any CAD package as an unusable faceted
        # blob, while carrying a .step extension that says otherwise. STL is the
        # honest container for this geometry and is what the sculpt path emits.
        raise ValueError(
            "a sculpted mesh cannot be written to STEP; export STL instead"
        )
    if solid.shape == "box":
        sx, sy, sz = (v * MM for v in solid.size_m or (0.0, 0.0, 0.0))
        model = cq.Workplane("XY").box(sx, sy, sz, centered=True)
    elif solid.shape == "cylinder":
        radius = float(solid.radius_m or 0.0) * MM
        height = float(solid.height_m or 0.0) * MM
        model = cq.Workplane("XY").cylinder(height, radius)
    elif solid.shape == "sphere":
        radius = float(solid.radius_m or 0.0) * MM
        model = cq.Workplane("XY").sphere(radius)
    elif solid.shape == "tube":
        outer = float(solid.radius_m or 0.0) * MM
        inner = float(solid.inner_radius_m or 0.0) * MM
        height = float(solid.height_m or 0.0) * MM
        if inner <= 0.0 or inner >= outer:
            model = cq.Workplane("XY").cylinder(height, outer)
        else:
            # Same annular construction the planar-arm CadQuery path uses.
            model = (
                cq.Workplane("XY")
                .circle(outer)
                .circle(inner)
                .extrude(height / 2.0, both=True)
            )
    else:
        # cone/wedge → bounding box (declared approximation)
        if solid.size_m is not None:
            sx, sy, sz = (v * MM for v in solid.size_m)
        else:
            radius = float(solid.radius_m or 0.01) * MM
            height = float(solid.height_m or 0.01) * MM
            sx = sy = radius * 2
            sz = height
        model = cq.Workplane("XY").box(sx, sy, sz, centered=True)

    if abs(rx) > 1e-9:
        model = model.rotate((0, 0, 0), (1, 0, 0), rx)
    if abs(ry) > 1e-9:
        model = model.rotate((0, 0, 0), (0, 1, 0), ry)
    if abs(rz) > 1e-9:
        model = model.rotate((0, 0, 0), (0, 0, 1), rz)
    return model.translate((px, py, pz))


def _apply_world(cq: Any, model: Any, world: Transform) -> Any:
    rx, ry, rz = (math.degrees(v) for v in world.rotation_euler_xyz_rad)
    px, py, pz = (v * MM for v in world.position_m)
    if abs(rx) > 1e-9:
        model = model.rotate((0, 0, 0), (1, 0, 0), rx)
    if abs(ry) > 1e-9:
        model = model.rotate((0, 0, 0), (0, 1, 0), ry)
    if abs(rz) > 1e-9:
        model = model.rotate((0, 0, 0), (0, 0, 1), rz)
    return model.translate((px, py, pz))


def _instance_model(cq: Any, instance: Any, world: Transform) -> Any:
    part = instance.part
    source = part.parameters.get("source_path")
    if part.standard == "step_import" and source and Path(str(source)).is_file():
        loaded = cq.importers.importStep(str(Path(source).resolve()))
        shape = loaded.val() if hasattr(loaded, "val") else loaded
        model = cq.Workplane("XY").newObject([shape])
        return _apply_world(cq, model, world)

    result: Any | None = None
    for solid in part.solids:
        piece = _apply_world(cq, _solid_to_cq(cq, solid), world)
        result = piece if result is None else result.union(piece)
    if result is None:
        raise ValueError(f"instance {instance.instance_id!r} has no geometry")
    return result


@gated("cad_export.export_assembly_step")
def export_assembly_step(
    assembly: Assembly,
    path: str | Path,
    *,
    adapter: CadQueryAdapter | None = None,
) -> dict[str, Any]:
    """Write a compound STEP file for the assembly; return hashed manifest."""

    cad = adapter or CadQueryAdapter()
    if not cad.is_available():
        raise CadBackendUnavailable(
            "CadQuery is required for STEP export; install the 'cad' extra"
        )
    cq = cad._load()
    if not assembly.instances:
        raise ValueError("cannot export an empty assembly to STEP")

    placements = assembly.solve()
    compound: Any | None = None
    for instance in assembly.instances:
        world = placements[instance.instance_id]
        piece = _instance_model(cq, instance, world)
        compound = piece if compound is None else compound.union(piece)

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(compound, str(target))
    payload = target.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "ok": True,
        "path": str(target.resolve()),
        "bytes": len(payload),
        "sha256": digest,
        "backend": "cadquery",
        "kernel_version": str(getattr(cq, "__version__", "unknown")),
        "status": "generated",
        "instance_count": len(assembly.instances),
        "note": (
            "Compound STEP handoff of placed solids. Imported parts reuse "
            "source B-rep when available; catalogue tubes keep an annular "
            "bore. Cone/wedge still become boxes. Not a fabrication-tolerance "
            "or XCAF product-structure claim."
        ),
    }


@gated("cad_export.export_instance_step")
def export_instance_step(
    assembly: Assembly,
    instance_id: str,
    path: str | Path,
    *,
    adapter: CadQueryAdapter | None = None,
) -> dict[str, Any]:
    """Export one placed instance as a real STEP B-rep.

    A per-instance export is the unit required by a manufacturing release. It
    deliberately refuses an empty or faceted-only part instead of assigning a
    STEP extension to an approximation.
    """

    cad = adapter or CadQueryAdapter()
    if not cad.is_available():
        raise CadBackendUnavailable(
            "CadQuery is required for per-instance STEP export; install the 'cad' extra"
        )
    instance = assembly.instance(instance_id)
    placements = assembly.solve()
    cq = cad._load()
    model = _instance_model(cq, instance, placements[instance_id])
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    cq.exporters.export(model, str(target))
    payload = target.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    return {
        "ok": True,
        "instance_id": instance_id,
        "part_id": instance.part.id,
        "path": str(target.resolve()),
        "bytes": len(payload),
        "sha256": digest,
        "backend": "cadquery",
        "status": "generated",
        "fidelity": "parametric_brep",
        "physical_validation": False,
    }


#: A part is only exportable as a flat profile if it is markedly thinner in Z
#: than it is wide — that is what "cut this from sheet" means.
FLATNESS_RATIO = 0.25


def _is_flat(low: Any, high: Any) -> bool:
    size = [float(hi - lo) for lo, hi in zip(low, high, strict=True)]
    span = max(size[0], size[1])
    return span > 0 and size[2] <= span * FLATNESS_RATIO


def _inset_closed_mm(
    points_mm: list[tuple[float, float]], inset_mm: float
) -> list[tuple[float, float]] | None:
    """Radial shrink toward the centroid. Estimated kerf, not a clipper offset."""

    if inset_mm == 0.0:
        return points_mm
    if inset_mm < 0.0:
        raise ValueError("kerf inset must be non-negative")
    if len(points_mm) < 3:
        return None
    cx = sum(p[0] for p in points_mm) / len(points_mm)
    cy = sum(p[1] for p in points_mm) / len(points_mm)
    out: list[tuple[float, float]] = []
    for x, y in points_mm:
        dx, dy = x - cx, y - cy
        span = math.hypot(dx, dy)
        if span <= inset_mm:
            return None
        out.append((x - inset_mm * dx / span, y - inset_mm * dy / span))
    return out


def _append_polyline(lines: list[str], points_mm: list[tuple[float, float]]) -> None:
    if len(points_mm) < 2:
        return
    closed = list(points_mm)
    if closed[0] != closed[-1]:
        closed.append(closed[0])
    for (ax, ay), (bx, by) in zip(closed, closed[1:], strict=False):
        lines += [
            "0", "LINE",
            "8", "PROFILES",
            "10", f"{ax:.4f}", "20", f"{ay:.4f}", "30", "0.0",
            "11", f"{bx:.4f}", "21", f"{by:.4f}", "31", "0.0",
        ]


def _append_circle(
    lines: list[str], centre_m: tuple[float, float], radius_m: float, layer: str
) -> None:
    lines += [
        "0", "CIRCLE",
        "8", layer,
        "10", f"{centre_m[0] * MM:.4f}",
        "20", f"{centre_m[1] * MM:.4f}",
        "30", "0.0",
        "40", f"{radius_m * MM:.4f}",
    ]


def _box_xy_corners_mm(
    solid: Solid, world: Transform
) -> list[tuple[float, float]]:
    """Project a box solid's mid-plane corners into world XY (millimetres)."""

    sx, sy, _sz = solid.size_m or (0.0, 0.0, 0.0)
    hx, hy = sx / 2.0, sy / 2.0
    local_corners = [
        (-hx, -hy, 0.0),
        (hx, -hy, 0.0),
        (hx, hy, 0.0),
        (-hx, hy, 0.0),
    ]
    placed = world.compose(solid.transform)
    matrix = placed.matrix
    points: list[tuple[float, float]] = []
    for corner in local_corners:
        world_pt = matrix @ np.array([corner[0], corner[1], corner[2], 1.0])
        points.append((float(world_pt[0]) * MM, float(world_pt[1]) * MM))
    return points


def _emit_solid_profile(
    lines: list[str],
    solid: Solid,
    world: Transform,
    *,
    kerf_mm: float = 0.0,
) -> dict[str, int]:
    """Emit DXF entities for one authored solid; return counts."""

    inset = kerf_mm / 2.0
    counts = {"lines": 0, "circles": 0}
    if solid.shape == "box":
        corners = _inset_closed_mm(_box_xy_corners_mm(solid, world), inset)
        if corners is None:
            return counts
        _append_polyline(lines, corners)
        counts["lines"] = 4
        return counts
    if solid.shape in {"tube", "cylinder"}:
        placed = world.compose(solid.transform)
        centre = placed.matrix[:3, 3]
        outer = float(solid.radius_m or 0.0) - inset / MM
        if outer > 0:
            _append_circle(
                lines, (float(centre[0]), float(centre[1])), outer, "PROFILES"
            )
            counts["circles"] += 1
        if solid.shape == "tube":
            inner = float(solid.inner_radius_m or 0.0) + inset / MM
            if 0.0 < inner < outer:
                _append_circle(
                    lines,
                    (float(centre[0]), float(centre[1])),
                    inner,
                    "PROFILES",
                )
                counts["circles"] += 1
        return counts
    # Other shapes: fall back to mesh AABB rectangle for this solid alone.
    mesh = solid.mesh().transformed(world)
    low, high = mesh.bounds()
    x0, y0 = low[0] * MM, low[1] * MM
    x1, y1 = high[0] * MM, high[1] * MM
    corners = _inset_closed_mm([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], inset)
    if corners is None:
        return counts
    _append_polyline(lines, corners)
    counts["lines"] = 4
    return counts


@gated("cad_export.export_assembly_dxf")
def export_assembly_dxf(
    assembly: Assembly,
    path: str | Path,
    *,
    holes: list[Any] | None = None,
    include_all: bool = False,
    kerf_m: float = 0.0,
) -> dict[str, Any]:
    """Write a millimetre XY DXF of the flat parts, for laser or router.

    Pure-Python DXF R12 subset — no CadQuery required.

    Flat parts export from *authored solids*: each box becomes its projected
    rectangle (so an L-plate is an L, not a blank AABB), tubes/cylinders become
    outer (and inner) circles. Port holes remain CIRCLE entities. Optional
    ``kerf_m`` insets profiles by kerf/2 (estimated radial shrink, not CAM).
    Freeform B-rep sectioning is absent.
    """

    if not assembly.instances:
        raise ValueError("cannot export an empty assembly to DXF")
    if kerf_m < 0.0:
        raise ValueError("kerf_m must be non-negative")

    kerf_mm = float(kerf_m) * MM

    placements = assembly.solve()
    lines: list[str] = [
        "0", "SECTION", "2", "HEADER", "0", "ENDSEC",
        "0", "SECTION", "2", "ENTITIES",
    ]

    exported: list[str] = []
    skipped: list[dict[str, str]] = []
    circles = 0
    solid_profiles = 0

    for instance in assembly.instances:
        world = placements[instance.instance_id]
        mesh = instance.part.mesh().transformed(world)
        low, high = mesh.bounds()
        if not include_all and not _is_flat(low, high):
            skipped.append(
                {
                    "instance_id": instance.instance_id,
                    "part_id": instance.part.id,
                    "reason": "not a flat part; no sheet profile to cut",
                }
            )
            continue
        exported.append(instance.instance_id)

        profile_solids = [
            solid
            for solid in instance.part.solids
            if solid.shape in {"box", "tube", "cylinder"}
        ]
        if profile_solids:
            for solid in profile_solids:
                counts = _emit_solid_profile(
                    lines, solid, world, kerf_mm=kerf_mm
                )
                circles += counts["circles"]
                solid_profiles += 1
        else:
            # No box/tube/cylinder solids — keep AABB so something is cuttable.
            x0, y0 = low[0] * MM, low[1] * MM
            x1, y1 = high[0] * MM, high[1] * MM
            corners = _inset_closed_mm(
                [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], kerf_mm / 2.0
            )
            if corners is not None:
                _append_polyline(lines, corners)
                solid_profiles += 1

        # A hole is a circle you can cut, not a point you have to interpret.
        for port in instance.part.ports:
            if port.kind not in {"clearance_hole", "tapped_hole"}:
                continue
            diameter = port.parameters.get("diameter_m")
            if not diameter:
                continue
            radius = float(diameter) / 2.0 + (kerf_m / 2.0)
            if radius <= 0.0:
                continue
            centre = world.compose(port.transform).matrix[:3, 3]
            _append_circle(
                lines,
                (float(centre[0]), float(centre[1])),
                radius,
                "HOLES",
            )
            circles += 1

    # Explicitly supplied hole positions (e.g. from a fabrication package).
    hole_list = holes or []
    for hole in hole_list:
        pos = hole.position_m if hasattr(hole, "position_m") else hole["position_m"]
        x, y = float(pos[0]) * MM, float(pos[1]) * MM
        lines += [
            "0", "POINT",
            "8", "HOLES",
            "10", f"{x:.4f}", "20", f"{y:.4f}", "30", "0.0",
        ]

    lines += ["0", "ENDSEC", "0", "EOF", ""]
    text = "\n".join(lines)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="ascii", newline="\n")
    digest = hashlib.sha256(text.encode("ascii")).hexdigest()
    return {
        "ok": True,
        "path": str(target.resolve()),
        "bytes": len(text.encode("ascii")),
        "sha256": digest,
        "status": "generated" if exported else "empty",
        "profile_count": len(exported),
        "solid_profile_count": solid_profiles,
        "exported_instances": exported,
        "skipped_instances": skipped,
        "circle_count": circles,
        "hole_point_count": len(hole_list),
        "unit": "mm",
        "mime_type": "image/vnd.dxf",
        "format": "dxf",
        "kerf_m": float(kerf_m),
        "kerf_compensation": "estimated_inset" if kerf_m > 0.0 else "none",
        # Estimated geometry projection — not measured shop evidence.
        "fidelity": "estimated",
        "physical_validation": False,
        "not_included": [
            "CAM toolpaths, feeds and speeds",
            "clipper-accurate kerf with lead-ins",
            "freeform B-rep sectioning of imported STEP",
            "plates whose holes exist only as display booleans without ports",
        ],
        "human_review_status": "required",
    }


__all__ = [
    "export_assembly_dxf",
    "export_assembly_step",
]
