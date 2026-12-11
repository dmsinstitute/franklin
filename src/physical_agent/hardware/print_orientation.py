"""Mesh-measured FFF bed orientation and support estimates.

Agents can already model custom parts and export STL. They still need an
honest answer to "which face on the bed?" without pretending to be a slicer.

This module sweeps six axis-aligned bed normals, measures overhang from the
triangle mesh, estimates support volume from overhanging facets, and can stamp
a hashed report onto the part so fab gates consume measured evidence rather
than inventing wall/overhang/bridge declarations.

Fidelity is estimated. Bridge spans stay ``missing``. Continuous (non-axis)
orientation search is future work. Not deposition simulation.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .catalogue import CatalogPart
from .printed import PrintCheck, PrintProfile
from .solids import Mesh

BedNormal = Literal["+x", "-x", "+y", "-y", "+z", "-z"]

BED_NORMALS: dict[BedNormal, tuple[float, float, float]] = {
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}

#: Euler XYZ (radians) that maps the chosen bed normal onto +Z for reporting.
_BED_TO_PLUS_Z_EULER: dict[BedNormal, tuple[float, float, float]] = {
    "+z": (0.0, 0.0, 0.0),
    "-z": (math.pi, 0.0, 0.0),
    "+x": (0.0, -math.pi / 2.0, 0.0),
    "-x": (0.0, math.pi / 2.0, 0.0),
    "+y": (math.pi / 2.0, 0.0, 0.0),
    "-y": (-math.pi / 2.0, 0.0, 0.0),
}


class OrientationMeasure(BaseModel):
    """One axis-aligned bed orientation evaluated against a print profile."""

    model_config = ConfigDict(extra="forbid")

    bed_normal: BedNormal
    rotation_euler_xyz_rad: tuple[float, float, float]
    fits_build_volume: bool
    size_m: tuple[float, float, float]
    measured_maximum_overhang_deg: float
    overhang_area_m2: float
    support_volume_estimate_m3: float
    support_status: Literal["estimated", "missing"] = "estimated"
    bridge_status: Literal["missing"] = "missing"
    checks: list[PrintCheck] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class PrintOrientationReport(BaseModel):
    """Hashed orientation sweep for one fabricate instance."""

    model_config = ConfigDict(extra="forbid")

    ok: bool = True
    instance_id: str = ""
    part_id: str = ""
    mesh_status: Literal["brep_tessellated", "collision_solids", "missing"] = "missing"
    profile: str = "generic_fff_0.4mm"
    recommended: dict[str, Any] = Field(default_factory=dict)
    orientations: list[OrientationMeasure] = Field(default_factory=list)
    printable_in_recommended: bool = False
    content_sha256: str = ""
    physical_validation: bool = False
    fidelity: str = "estimated"
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    note: str = (
        "Axis-aligned bed normals only. Overhang and support from mesh facets; "
        "not a slicer. Bridge detection remains missing."
    )

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-15:
        return np.zeros(3, dtype=float)
    return vector / norm


def _part_mesh(part: CatalogPart) -> tuple[Mesh | None, str]:
    display = getattr(part, "display_mesh", None)
    if display is not None and getattr(display, "triangles", None):
        return display, "brep_tessellated"
    try:
        mesh = part.mesh()
    except Exception:
        return None, "missing"
    if mesh is None or not mesh.triangles:
        return None, "missing"
    return mesh, "collision_solids"


def _facet_stats(
    mesh: Mesh,
    up: np.ndarray,
) -> tuple[float, float, float]:
    """Return max overhang deg, overhang area, and support volume estimate.

    Overhang angle is degrees past vertical for downward-facing facets:
    vertical wall → 0°, flat underside → 90°. Support volume is estimated as
    Σ (overhanging facet area × height of centroid above the bed plane).
    """

    points, faces = mesh.as_arrays()
    if faces.size == 0:
        return 0.0, 0.0, 0.0

    # Bed frame: rotate so ``up`` becomes +Z, then shift so min Z is the bed.
    # Pick an orthonormal basis with up as e_z.
    up_u = _unit(up)
    helper = np.array([1.0, 0.0, 0.0]) if abs(up_u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e_x = _unit(np.cross(helper, up_u))
    e_y = _unit(np.cross(up_u, e_x))
    basis = np.column_stack([e_x, e_y, up_u])  # world = basis @ bed
    bed_points = points @ basis  # columns are bed-frame coords

    min_z = float(bed_points[:, 2].min())
    max_overhang = 0.0
    overhang_area = 0.0
    support_volume = 0.0

    a = bed_points[faces[:, 0]]
    b = bed_points[faces[:, 1]]
    c = bed_points[faces[:, 2]]
    cross = np.cross(b - a, c - a)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    normals = np.zeros_like(cross)
    mask = areas > 1e-16
    normals[mask] = cross[mask] / (2.0 * areas[mask, None])

    # In bed frame, up is +Z. Overhang past vertical:
    # dot(n, +Z) = n_z; acos(n_z) - 90° for downward faces.
    n_z = normals[:, 2]
    # Clamp for acos stability.
    n_z = np.clip(n_z, -1.0, 1.0)
    angle_from_up = np.degrees(np.arccos(n_z))
    overhang_deg = np.maximum(0.0, angle_from_up - 90.0)

    centroids = (a + b + c) / 3.0
    height = np.maximum(0.0, centroids[:, 2] - min_z)
    # Facets on the bed plane face "down" but are not overhangs — exclude them
    # from the angle and support tallies (one-layer epsilon in metres).
    above_bed = height > 1e-4

    # Facets that face downward *and* sit above the bed need support.
    down = (overhang_deg > 1e-6) & above_bed
    if np.any(down):
        max_overhang = float(overhang_deg[down].max())
        overhang_area = float(areas[down].sum())
        support_volume = float((areas[down] * height[down]).sum())
    else:
        max_overhang = 0.0
        overhang_area = 0.0
        support_volume = 0.0
    return max_overhang, overhang_area, support_volume


@gated("print_orientation.measure_orientation")
def measure_orientation(
    mesh: Mesh,
    bed_normal: BedNormal,
    profile: PrintProfile,
) -> OrientationMeasure:
    """Evaluate one bed normal against the mesh and profile."""

    up = np.asarray(BED_NORMALS[bed_normal], dtype=float)
    # Size in bed frame: project AABB extents onto bed axes.
    points, _ = mesh.as_arrays()
    up_u = _unit(up)
    helper = np.array([1.0, 0.0, 0.0]) if abs(up_u[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e_x = _unit(np.cross(helper, up_u))
    e_y = _unit(np.cross(up_u, e_x))
    basis = np.column_stack([e_x, e_y, up_u])
    bed_points = points @ basis
    low = bed_points.min(axis=0)
    high = bed_points.max(axis=0)
    size = tuple(float(v) for v in (high - low))
    fits = all(
        dimension <= limit + 1e-9
        for dimension, limit in zip(size, profile.build_volume_m, strict=True)
    )
    max_overhang, overhang_area, support_volume = _facet_stats(mesh, up)

    checks = [
        PrintCheck(
            name="fits_build_volume",
            passed=fits,
            measured={"size_m": [round(v, 6) for v in size]},
            limit={"build_volume_m": list(profile.build_volume_m)},
            detail="the part must fit the machine in this bed orientation",
        ),
        PrintCheck(
            name="overhang_angle",
            passed=max_overhang <= profile.maximum_overhang_deg + 1e-9,
            measured={"maximum_overhang_deg": round(max_overhang, 3)},
            limit={"maximum_overhang_deg": profile.maximum_overhang_deg},
            detail="steeper overhangs need support material (mesh-measured)",
        ),
        PrintCheck(
            name="bridge_span",
            passed=True,
            measured=None,
            limit={"maximum_bridge_m": profile.maximum_bridge_m},
            detail="bridge detection not implemented — status remains missing",
        ),
    ]
    # Mark bridge as informational non-fail; status stays missing in the measure.
    checks[-1] = PrintCheck(
        name="bridge_span",
        passed=True,
        measured={"status": "missing"},
        limit={"maximum_bridge_m": profile.maximum_bridge_m},
        detail="bridge detection not implemented — not a silent pass claim",
    )

    return OrientationMeasure(
        bed_normal=bed_normal,
        rotation_euler_xyz_rad=_BED_TO_PLUS_Z_EULER[bed_normal],
        fits_build_volume=fits,
        size_m=(round(size[0], 6), round(size[1], 6), round(size[2], 6)),
        measured_maximum_overhang_deg=round(max_overhang, 3),
        overhang_area_m2=float(overhang_area),
        support_volume_estimate_m3=float(support_volume),
        support_status="estimated",
        bridge_status="missing",
        checks=checks,
    )


def _recommend(
    measures: list[OrientationMeasure],
) -> OrientationMeasure:
    """Prefer orientations that fit, then minimize support, height, overhang."""

    fitting = [item for item in measures if item.fits_build_volume]
    pool = fitting or measures
    return min(
        pool,
        key=lambda item: (
            0 if item.fits_build_volume else 1,
            item.support_volume_estimate_m3,
            item.size_m[2],  # fewer layers when the thin axis is on the bed
            item.measured_maximum_overhang_deg,
            item.bed_normal,
        ),
    )


@gated("print_orientation.analyse_part_printability")
def analyse_part_printability(
    part: CatalogPart,
    *,
    instance_id: str = "",
    profile: PrintProfile | None = None,
) -> PrintOrientationReport:
    """Sweep six bed normals for one catalogue / custom part."""

    resolved = profile or PrintProfile()
    mesh, mesh_status = _part_mesh(part)
    report = PrintOrientationReport(
        instance_id=instance_id,
        part_id=part.id,
        mesh_status=mesh_status,  # type: ignore[arg-type]
        profile=resolved.name,
    )
    if mesh is None:
        report.ok = False
        report.causes = ["mesh_missing"]
        report.recovery_options = [
            "rebuild the custom part so display_mesh tessellates",
            "or ensure collision solids exist for mesh()",
        ]
        report.content_sha256 = _hash_report(report)
        return report

    measures = [
        measure_orientation(mesh, name, resolved) for name in BED_NORMALS
    ]
    report.orientations = measures
    best = _recommend(measures)
    printable = all(
        check.passed
        for check in best.checks
        if check.name != "bridge_span"
    )
    report.recommended = {
        "bed_normal": best.bed_normal,
        "rotation_euler_xyz_rad": list(best.rotation_euler_xyz_rad),
        "support_volume_estimate_m3": best.support_volume_estimate_m3,
        "measured_maximum_overhang_deg": best.measured_maximum_overhang_deg,
        "fits_build_volume": best.fits_build_volume,
    }
    report.printable_in_recommended = bool(printable and best.fits_build_volume)
    report.content_sha256 = _hash_report(report)
    return report


def stamp_printability(
    part: CatalogPart,
    report: PrintOrientationReport,
) -> dict[str, Any]:
    """Write measured printability onto part parameters for fab gates.

    Stores the recommended orientation's checks (including mesh overhang) and
    the measured overhang angle so ``printability_failures`` can consume them
    without inventing declarations.
    """

    best = None
    if report.recommended.get("bed_normal"):
        name = report.recommended["bed_normal"]
        best = next(
            (item for item in report.orientations if item.bed_normal == name),
            None,
        )
    payload = {
        "source": "analyse_printability",
        "fidelity": "estimated",
        "physical_validation": False,
        "mesh_status": report.mesh_status,
        "profile": report.profile,
        "recommended_bed_normal": report.recommended.get("bed_normal"),
        "rotation_euler_xyz_rad": report.recommended.get("rotation_euler_xyz_rad"),
        "support_volume_estimate_m3": report.recommended.get(
            "support_volume_estimate_m3"
        ),
        "support_status": "estimated",
        "bridge_status": "missing",
        "checks": [item.model_dump(mode="json") for item in (best.checks if best else [])],
        "content_sha256": report.content_sha256,
        "orientations": [item.as_dict() for item in report.orientations],
    }
    part.parameters["printability"] = payload
    if best is not None:
        # Declared overhang used by the legacy path — sourced from mesh measure.
        # Wall / bridge stay untouched: do not invent declarations.
        part.parameters["declared_maximum_overhang_deg"] = float(
            best.measured_maximum_overhang_deg
        )
    return payload


def _hash_report(report: PrintOrientationReport) -> str:
    payload = report.model_dump(mode="json")
    payload.pop("content_sha256", None)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


@gated("print_orientation.analyse_assembly_printability")
def analyse_assembly_printability(
    assembly: Any,
    *,
    instance_id: str | None = None,
    profile: PrintProfile | None = None,
    stamp: bool = True,
) -> dict[str, Any]:
    """Analyse one or all printed/custom fabricate instances."""

    from .sourcing import FABRICATED_CATEGORIES, FABRICATED_SOURCES

    resolved = profile or PrintProfile()
    targets = []
    for instance in assembly.instances:
        if instance_id is not None and instance.instance_id != instance_id:
            continue
        part = instance.part
        category = str(getattr(part, "category", "") or "")
        params = dict(getattr(part, "parameters", {}) or {})
        builder = str(params.get("builder") or "")
        procurement = str(params.get("procurement") or "")
        fabricate = (
            category in FABRICATED_CATEGORIES
            or builder in FABRICATED_SOURCES
            or procurement == "fabricate"
            or category in {"printed", "custom"}
        )
        if instance_id is None and not fabricate:
            continue
        if instance_id is None and category not in {"printed", "custom"}:
            continue
        targets.append(instance)

    if instance_id is not None and not targets:
        return {
            "ok": False,
            "error": f"instance {instance_id!r} not found",
            "instances": [],
        }

    reports: list[dict[str, Any]] = []
    for instance in targets:
        report = analyse_part_printability(
            instance.part,
            instance_id=instance.instance_id,
            profile=resolved,
        )
        if stamp and report.ok:
            stamp_printability(instance.part, report)
        reports.append(report.as_dict())

    digest = hashlib.sha256(
        json.dumps(reports, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return {
        "ok": all(item.get("ok", False) for item in reports) if reports else False,
        "profile": resolved.name,
        "instance_count": len(reports),
        "instances": reports,
        "content_sha256": digest,
        "physical_validation": False,
        "fidelity": "estimated",
        "stamped": bool(stamp),
        "note": (
            "Mesh overhang / support estimates for axis-aligned bed normals. "
            "Not a slicer; bridge detection remains missing."
        ),
    }


__all__ = [
    "BED_NORMALS",
    "OrientationMeasure",
    "PrintOrientationReport",
    "analyse_assembly_printability",
    "analyse_part_printability",
    "measure_orientation",
    "stamp_printability",
]
