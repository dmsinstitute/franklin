"""Deterministic scene-kinematics checks for analytic viewer assemblies.

These checks do not claim rigid-body dynamics. They assert declared support,
drive-train continuity, envelope completeness, and that optional display
primitives stay inside each component's verified AABB.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

from .types import AxisAlignedBoundingBox, Vector3


_SUPPORT_GAP_TOLERANCE_M = 0.0015
_COAXIAL_TOLERANCE_M = 0.002
_BELT_LENGTH_MARGIN_M = 0.01


def _finite_vec3(value: Sequence[float], *, name: str) -> Vector3:
    if len(value) != 3:
        raise ValueError(f"{name} must have three elements")
    return Vector3(float(value[0]), float(value[1]), float(value[2]))


def object_aabb(item: Mapping[str, Any]) -> AxisAlignedBoundingBox:
    """Return the verified AABB for a viewer-scene or scene-manifest object."""

    if "bounds" in item:
        bounds = item["bounds"]
        return AxisAlignedBoundingBox(
            Vector3.from_value(bounds["minimum_m"]),
            Vector3.from_value(bounds["maximum_m"]),
        )
    size = _finite_vec3(item["geometry"]["bounding_box_m"], name="bounding_box_m")
    center = _finite_vec3(item["pose"]["position_m"], name="position_m")
    return AxisAlignedBoundingBox.from_center_size(center, size)


def _object_index(scene: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    raw = scene.get("scene_objects") or scene.get("objects")
    if not isinstance(raw, list) or not raw:
        raise ValueError("scene requires scene_objects or objects")
    index: dict[str, Mapping[str, Any]] = {}
    for item in raw:
        object_id = str(item.get("id") or item.get("object_id") or "")
        if not object_id:
            raise ValueError("scene object is missing id")
        if object_id in index:
            raise ValueError(f"duplicate scene object id: {object_id}")
        index[object_id] = item
    return index


@dataclass(frozen=True)
class KinematicsFinding:
    code: str
    status: str
    subject: str
    detail: str
    evidence: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "status": self.status,
            "subject": self.subject,
            "detail": self.detail,
            "evidence": dict(self.evidence),
        }


@dataclass(frozen=True)
class KinematicsReport:
    passed: bool
    check: str
    findings: tuple[KinematicsFinding, ...]
    seed: int
    assumptions: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "adapter": "analytic_scene_kinematics",
            "check": self.check,
            "passed": self.passed,
            "seed": int(self.seed),
            "assumptions": list(self.assumptions),
            "findings": [item.as_dict() for item in self.findings],
        }


def check_envelope_completeness(scene: Mapping[str, Any]) -> KinematicsReport:
    """Every scene object must declare a positive AABB and a category/kind."""

    seed = int(scene.get("seed", 0))
    findings: list[KinematicsFinding] = []
    for object_id, item in _object_index(scene).items():
        try:
            bounds = object_aabb(item)
        except (KeyError, TypeError, ValueError) as exc:
            findings.append(
                KinematicsFinding(
                    code="missing_envelope",
                    status="fail",
                    subject=object_id,
                    detail=str(exc),
                    evidence={},
                )
            )
            continue
        size = bounds.size_m
        if size.x <= 0 or size.y <= 0 or size.z <= 0:
            findings.append(
                KinematicsFinding(
                    code="non_positive_envelope",
                    status="fail",
                    subject=object_id,
                    detail="AABB dimensions must be positive",
                    evidence={"size_m": size.as_list()},
                )
            )
        kind = item.get("kind") or item.get("category")
        if not kind:
            findings.append(
                KinematicsFinding(
                    code="missing_kind",
                    status="fail",
                    subject=object_id,
                    detail="object requires kind or category",
                    evidence={},
                )
            )
        else:
            findings.append(
                KinematicsFinding(
                    code="envelope_present",
                    status="pass",
                    subject=object_id,
                    detail="positive AABB present",
                    evidence={"size_m": size.as_list()},
                )
            )
    passed = all(item.status == "pass" for item in findings) and bool(findings)
    return KinematicsReport(
        passed=passed,
        check="envelope_completeness",
        findings=tuple(findings),
        seed=seed,
        assumptions=("Envelopes are author-declared analytic AABBs.",),
    )


def check_support_grounding(scene: Mapping[str, Any]) -> KinematicsReport:
    """Every object must rest on the workspace surface or a declared support."""

    seed = int(scene.get("seed", 0))
    surface = scene.get("workspace_surface")
    if not isinstance(surface, Mapping):
        return KinematicsReport(
            passed=False,
            check="support_grounding",
            findings=(
                KinematicsFinding(
                    code="missing_workspace_surface",
                    status="fail",
                    subject=str(scene.get("scene_id", "scene")),
                    detail="viewer scene requires workspace_surface",
                    evidence={},
                ),
            ),
            seed=seed,
            assumptions=("Support uses AABB contact along +Z only.",),
        )

    surface_z = float(surface["z_m"])
    index = _object_index(scene)
    findings: list[KinematicsFinding] = []
    for object_id, item in index.items():
        support = item.get("support")
        if not isinstance(support, Mapping):
            findings.append(
                KinematicsFinding(
                    code="missing_support_declaration",
                    status="fail",
                    subject=object_id,
                    detail="object requires an explicit support declaration",
                    evidence={},
                )
            )
            continue
        bounds = object_aabb(item)
        kind = str(support.get("kind", ""))
        if kind == "workspace_surface":
            gap = bounds.minimum_m.z - surface_z
            ok = abs(gap) <= _SUPPORT_GAP_TOLERANCE_M
            findings.append(
                KinematicsFinding(
                    code="surface_support",
                    status="pass" if ok else "fail",
                    subject=object_id,
                    detail=(
                        "object rests on workspace surface"
                        if ok
                        else f"z-gap to surface is {gap:.6f} m"
                    ),
                    evidence={
                        "gap_m": round(gap, 9),
                        "tolerance_m": _SUPPORT_GAP_TOLERANCE_M,
                        "zmin_m": bounds.minimum_m.z,
                        "surface_z_m": surface_z,
                    },
                )
            )
            continue
        if kind not in {"object", "attached"}:
            findings.append(
                KinematicsFinding(
                    code="unknown_support_kind",
                    status="fail",
                    subject=object_id,
                    detail=f"unsupported support kind {kind!r}",
                    evidence=dict(support),
                )
            )
            continue
        parent_id = str(support.get("object_id", ""))
        parent = index.get(parent_id)
        if parent is None:
            findings.append(
                KinematicsFinding(
                    code="missing_support_object",
                    status="fail",
                    subject=object_id,
                    detail=f"support object {parent_id!r} is absent",
                    evidence={},
                )
            )
            continue
        parent_bounds = object_aabb(parent)
        gap = bounds.minimum_m.z - parent_bounds.maximum_m.z
        xy_overlap = not (
            bounds.maximum_m.x < parent_bounds.minimum_m.x
            or bounds.minimum_m.x > parent_bounds.maximum_m.x
            or bounds.maximum_m.y < parent_bounds.minimum_m.y
            or bounds.minimum_m.y > parent_bounds.maximum_m.y
        )
        if kind == "object":
            # Resting contact: child bottom meets parent top (small mate penetration OK).
            ok = xy_overlap and -_SUPPORT_GAP_TOLERANCE_M <= gap <= _SUPPORT_GAP_TOLERANCE_M
            code = "object_support"
            detail = (
                f"rests on {parent_id}"
                if ok
                else f"does not rest on {parent_id} (gap={gap:.6f} m, xy_overlap={xy_overlap})"
            )
        else:
            # Attached/mounted: envelopes must overlap or remain within clearance.
            clearance = float(support.get("clearance_m", 0.02))
            separated = (
                bounds.maximum_m.x + clearance < parent_bounds.minimum_m.x
                or bounds.minimum_m.x - clearance > parent_bounds.maximum_m.x
                or bounds.maximum_m.y + clearance < parent_bounds.minimum_m.y
                or bounds.minimum_m.y - clearance > parent_bounds.maximum_m.y
                or bounds.maximum_m.z + clearance < parent_bounds.minimum_m.z
                or bounds.minimum_m.z - clearance > parent_bounds.maximum_m.z
            )
            ok = not separated
            code = "attached_support"
            detail = (
                f"attached near {parent_id}"
                if ok
                else f"not within attachment clearance of {parent_id}"
            )
        findings.append(
            KinematicsFinding(
                code=code,
                status="pass" if ok else "fail",
                subject=object_id,
                detail=detail,
                evidence={
                    "support_object_id": parent_id,
                    "support_kind": kind,
                    "gap_m": round(gap, 9),
                    "xy_overlap": xy_overlap,
                    "tolerance_m": _SUPPORT_GAP_TOLERANCE_M,
                },
            )
        )
    passed = all(item.status == "pass" for item in findings) and bool(findings)
    return KinematicsReport(
        passed=passed,
        check="support_grounding",
        findings=tuple(findings),
        seed=seed,
        assumptions=(
            "Support is an AABB +Z contact declaration, not a full statics solve.",
            f"Contact tolerance is {_SUPPORT_GAP_TOLERANCE_M} m.",
        ),
    )


def _axis_point_distance(
    point: Vector3, origin: Vector3, direction: Vector3
) -> float:
    offset = point - origin
    # distance from point to infinite axis
    cross = Vector3(
        offset.y * direction.z - offset.z * direction.y,
        offset.z * direction.x - offset.x * direction.z,
        offset.x * direction.y - offset.y * direction.x,
    )
    return cross.norm / direction.norm


def check_drive_train_continuity(scene: Mapping[str, Any]) -> KinematicsReport:
    """Assert coaxial couplings, belt tangency, and cut-length margin."""

    seed = int(scene.get("seed", 0))
    drive = scene.get("drive_train")
    if not isinstance(drive, Mapping):
        return KinematicsReport(
            passed=False,
            check="drive_train_continuity",
            findings=(
                KinematicsFinding(
                    code="missing_drive_train",
                    status="fail",
                    subject=str(scene.get("scene_id", "scene")),
                    detail="viewer scene requires drive_train",
                    evidence={},
                ),
            ),
            seed=seed,
            assumptions=("Drive-train geometry is analytic and author-declared.",),
        )

    index = _object_index(scene)
    findings: list[KinematicsFinding] = []

    motor_id = str(drive["motor_id"])
    pulley_id = str(drive["drive_pulley_id"])
    idler_id = str(drive["idler_id"])
    belt_id = str(drive["belt_id"])
    clamp_id = str(drive["clamp_id"])
    carriage_id = str(drive["carriage_id"])
    for required_id in (motor_id, pulley_id, idler_id, belt_id, clamp_id, carriage_id):
        if required_id not in index:
            findings.append(
                KinematicsFinding(
                    code="missing_drive_member",
                    status="fail",
                    subject=required_id,
                    detail="drive_train references an absent object",
                    evidence={},
                )
            )
    if findings:
        return KinematicsReport(
            passed=False,
            check="drive_train_continuity",
            findings=tuple(findings),
            seed=seed,
            assumptions=("Drive-train geometry is analytic and author-declared.",),
        )

    axis = _finite_vec3(drive["shaft_axis"], name="shaft_axis").normalized()
    motor_bounds = object_aabb(index[motor_id])
    pulley_bounds = object_aabb(index[pulley_id])
    idler_bounds = object_aabb(index[idler_id])
    clamp_bounds = object_aabb(index[clamp_id])
    carriage_bounds = object_aabb(index[carriage_id])

    motor_center = motor_bounds.center_m
    pulley_center = pulley_bounds.center_m
    idler_center = idler_bounds.center_m

    motor_axis_error = _axis_point_distance(pulley_center, motor_center, axis)
    coaxial_ok = motor_axis_error <= _COAXIAL_TOLERANCE_M
    findings.append(
        KinematicsFinding(
            code="motor_pulley_coaxial",
            status="pass" if coaxial_ok else "fail",
            subject=pulley_id,
            detail=(
                "drive pulley is coaxial with motor shaft"
                if coaxial_ok
                else f"pulley axis error {motor_axis_error:.6f} m"
            ),
            evidence={
                "axis_error_m": round(motor_axis_error, 9),
                "tolerance_m": _COAXIAL_TOLERANCE_M,
                "shaft_axis": axis.as_list(),
            },
        )
    )

    idler_axis = _finite_vec3(drive["idler_axis"], name="idler_axis").normalized()
    parallel = abs(abs(axis.x * idler_axis.x + axis.y * idler_axis.y + axis.z * idler_axis.z) - 1.0)
    findings.append(
        KinematicsFinding(
            code="idler_axis_parallel",
            status="pass" if parallel <= 1e-6 else "fail",
            subject=idler_id,
            detail=(
                "idler axis is parallel to drive shaft"
                if parallel <= 1e-6
                else "idler axis is not parallel"
            ),
            evidence={"parallel_error": round(parallel, 12)},
        )
    )

    drive_radius = float(drive["drive_pitch_radius_m"])
    idler_radius = float(drive["idler_radius_m"])
    # Belt plane is perpendicular to shaft axis; centers share the axis-perpendicular plane.
    center_delta = idler_center - pulley_center
    axial = (
        center_delta.x * axis.x + center_delta.y * axis.y + center_delta.z * axis.z
    )
    radial = Vector3(
        center_delta.x - axial * axis.x,
        center_delta.y - axial * axis.y,
        center_delta.z - axial * axis.z,
    )
    center_distance = radial.norm
    # Open-belt approximate path length around two pulleys.
    path_length = 2.0 * center_distance + math.pi * (drive_radius + idler_radius)
    cut_length = float(drive["belt_cut_length_m"])
    remaining = cut_length - path_length
    length_ok = remaining >= _BELT_LENGTH_MARGIN_M
    findings.append(
        KinematicsFinding(
            code="belt_length_margin",
            status="pass" if length_ok else "fail",
            subject=belt_id,
            detail=(
                f"belt cut length leaves {remaining:.4f} m margin"
                if length_ok
                else f"path length {path_length:.4f} m exceeds cut length margin"
            ),
            evidence={
                "path_length_m": round(path_length, 9),
                "cut_length_m": cut_length,
                "margin_m": round(remaining, 9),
                "required_margin_m": _BELT_LENGTH_MARGIN_M,
                "center_distance_m": round(center_distance, 9),
            },
        )
    )

    # Tangency: belt span midpoints should lie near the pitch radii.
    span_y = float(drive.get("belt_span_offset_m", drive_radius))
    # For Z-aligned shafts, spans sit at ±offset in Y at pulley Z.
    expected_half = (drive_radius + idler_radius) * 0.5
    tangency_error = abs(span_y - expected_half) if "belt_span_offset_m" not in drive else 0.0
    # Prefer explicit span declarations when present.
    spans = drive.get("belt_spans_m")
    if isinstance(spans, list) and spans:
        tangency_ok = True
        for span in spans:
            start = _finite_vec3(span["start_m"], name="span.start_m")
            end = _finite_vec3(span["end_m"], name="span.end_m")
            for point, center, radius in (
                (start, pulley_center, drive_radius),
                (end, idler_center, idler_radius),
            ):
                # Distance in plane perpendicular to axis should match radius.
                offset = point - center
                axial_off = offset.x * axis.x + offset.y * axis.y + offset.z * axis.z
                radial_vec = Vector3(
                    offset.x - axial_off * axis.x,
                    offset.y - axial_off * axis.y,
                    offset.z - axial_off * axis.z,
                )
                error = abs(radial_vec.norm - radius)
                if error > _COAXIAL_TOLERANCE_M:
                    tangency_ok = False
                    findings.append(
                        KinematicsFinding(
                            code="belt_tangency",
                            status="fail",
                            subject=belt_id,
                            detail=f"span endpoint not tangent within tolerance (error={error:.6f} m)",
                            evidence={
                                "point_m": point.as_list(),
                                "radius_m": radius,
                                "radial_distance_m": round(radial_vec.norm, 9),
                                "error_m": round(error, 9),
                            },
                        )
                    )
        if tangency_ok:
            findings.append(
                KinematicsFinding(
                    code="belt_tangency",
                    status="pass",
                    subject=belt_id,
                    detail="declared belt spans are tangent to both pulleys",
                    evidence={"span_count": len(spans)},
                )
            )
    else:
        findings.append(
            KinematicsFinding(
                code="belt_tangency",
                status="fail",
                subject=belt_id,
                detail="drive_train requires belt_spans_m for tangency evidence",
                evidence={"tangency_error_proxy": tangency_error},
            )
        )

    # Clamp must contact carriage (vertical stack or XY overlap with small gap).
    clamp_gap = clamp_bounds.minimum_m.z - carriage_bounds.maximum_m.z
    clamp_overlap = not (
        clamp_bounds.maximum_m.x < carriage_bounds.minimum_m.x
        or clamp_bounds.minimum_m.x > carriage_bounds.maximum_m.x
        or clamp_bounds.maximum_m.y < carriage_bounds.minimum_m.y
        or clamp_bounds.minimum_m.y > carriage_bounds.maximum_m.y
    )
    clamp_ok = clamp_overlap and -_SUPPORT_GAP_TOLERANCE_M <= clamp_gap <= _SUPPORT_GAP_TOLERANCE_M
    findings.append(
        KinematicsFinding(
            code="clamp_on_carriage",
            status="pass" if clamp_ok else "fail",
            subject=clamp_id,
            detail=(
                "belt clamp rests on carriage"
                if clamp_ok
                else "belt clamp is not supported by carriage"
            ),
            evidence={
                "gap_m": round(clamp_gap, 9),
                "xy_overlap": clamp_overlap,
            },
        )
    )

    # At least one belt span must intersect the clamp AABB (belt captured).
    captured = False
    if isinstance(spans, list):
        for span in spans:
            start = _finite_vec3(span["start_m"], name="span.start_m")
            end = _finite_vec3(span["end_m"], name="span.end_m")
            mid = Vector3(
                0.5 * (start.x + end.x),
                0.5 * (start.y + end.y),
                0.5 * (start.z + end.z),
            )
            # Sample a few points along the span.
            for alpha in (0.25, 0.5, 0.75):
                point = Vector3(
                    start.x + alpha * (end.x - start.x),
                    start.y + alpha * (end.y - start.y),
                    start.z + alpha * (end.z - start.z),
                )
                inside = (
                    clamp_bounds.minimum_m.x - _COAXIAL_TOLERANCE_M
                    <= point.x
                    <= clamp_bounds.maximum_m.x + _COAXIAL_TOLERANCE_M
                    and clamp_bounds.minimum_m.y - _COAXIAL_TOLERANCE_M
                    <= point.y
                    <= clamp_bounds.maximum_m.y + _COAXIAL_TOLERANCE_M
                    and clamp_bounds.minimum_m.z - _COAXIAL_TOLERANCE_M
                    <= point.z
                    <= clamp_bounds.maximum_m.z + _COAXIAL_TOLERANCE_M
                )
                if inside:
                    captured = True
                    break
            if captured:
                break
            _ = mid
    findings.append(
        KinematicsFinding(
            code="belt_captured_by_clamp",
            status="pass" if captured else "fail",
            subject=clamp_id,
            detail=(
                "a belt span passes through the clamp envelope"
                if captured
                else "no belt span intersects the clamp envelope"
            ),
            evidence={"captured": captured},
        )
    )

    passed = all(item.status == "pass" for item in findings)
    return KinematicsReport(
        passed=passed,
        check="drive_train_continuity",
        findings=tuple(findings),
        seed=seed,
        assumptions=(
            "Open-belt path length uses 2*center_distance + pi*(r_drive+r_idler).",
            f"Coaxial/tangency tolerance is {_COAXIAL_TOLERANCE_M} m.",
            f"Required leftover cut-length margin is {_BELT_LENGTH_MARGIN_M} m.",
        ),
    )


def _display_primitive_bounds(primitive: Mapping[str, Any]) -> AxisAlignedBoundingBox:
    kind = str(primitive.get("primitive", "box"))
    if kind == "box":
        center = _finite_vec3(primitive["center_m"], name="center_m")
        size = _finite_vec3(primitive["size_m"], name="size_m")
        return AxisAlignedBoundingBox.from_center_size(center, size)
    if kind == "cylinder":
        center = _finite_vec3(primitive["center_m"], name="center_m")
        axis = _finite_vec3(primitive["axis"], name="axis").normalized()
        radius = float(primitive["radius_m"])
        length = float(primitive["length_m"])
        if radius <= 0 or length <= 0:
            raise ValueError("cylinder radius and length must be positive")
        # Conservative AABB of a finite cylinder.
        half = length * 0.5
        extent = Vector3(
            abs(axis.x) * half + radius * math.sqrt(max(0.0, 1.0 - axis.x * axis.x)),
            abs(axis.y) * half + radius * math.sqrt(max(0.0, 1.0 - axis.y * axis.y)),
            abs(axis.z) * half + radius * math.sqrt(max(0.0, 1.0 - axis.z * axis.z)),
        )
        return AxisAlignedBoundingBox(center - extent, center + extent)
    raise ValueError(f"unsupported display primitive: {kind}")


def check_render_containment(scene: Mapping[str, Any]) -> KinematicsReport:
    """Optional display shapes must lie inside each object's verified AABB."""

    seed = int(scene.get("seed", 0))
    findings: list[KinematicsFinding] = []
    for object_id, item in _object_index(scene).items():
        display = item.get("display")
        if not display:
            findings.append(
                KinematicsFinding(
                    code="no_display_shapes",
                    status="pass",
                    subject=object_id,
                    detail="no optional display shapes declared",
                    evidence={},
                )
            )
            continue
        if not isinstance(display, list):
            findings.append(
                KinematicsFinding(
                    code="invalid_display",
                    status="fail",
                    subject=object_id,
                    detail="display must be a list of primitives",
                    evidence={},
                )
            )
            continue
        parent = object_aabb(item)
        all_inside = True
        for index, primitive in enumerate(display):
            try:
                child = _display_primitive_bounds(primitive)
            except (KeyError, TypeError, ValueError) as exc:
                all_inside = False
                findings.append(
                    KinematicsFinding(
                        code="invalid_display_primitive",
                        status="fail",
                        subject=object_id,
                        detail=str(exc),
                        evidence={"index": index},
                    )
                )
                continue
            inside = (
                child.minimum_m.x >= parent.minimum_m.x - 1e-9
                and child.minimum_m.y >= parent.minimum_m.y - 1e-9
                and child.minimum_m.z >= parent.minimum_m.z - 1e-9
                and child.maximum_m.x <= parent.maximum_m.x + 1e-9
                and child.maximum_m.y <= parent.maximum_m.y + 1e-9
                and child.maximum_m.z <= parent.maximum_m.z + 1e-9
            )
            if not inside:
                all_inside = False
                findings.append(
                    KinematicsFinding(
                        code="display_outside_envelope",
                        status="fail",
                        subject=object_id,
                        detail=f"display primitive {index} escapes verified AABB",
                        evidence={
                            "primitive": dict(primitive),
                            "primitive_bounds": child.as_dict(),
                            "parent_bounds": parent.as_dict(),
                        },
                    )
                )
        if all_inside:
            findings.append(
                KinematicsFinding(
                    code="display_contained",
                    status="pass",
                    subject=object_id,
                    detail="all display primitives lie inside the verified AABB",
                    evidence={"display_count": len(display)},
                )
            )
    passed = all(item.status == "pass" for item in findings) and bool(findings)
    return KinematicsReport(
        passed=passed,
        check="render_containment",
        findings=tuple(findings),
        seed=seed,
        assumptions=(
            "Display primitives are review aids; verifiers still own the AABB.",
            "Cylinder containment uses a conservative analytic AABB.",
        ),
    )


def verify_scene_kinematics(scene: Mapping[str, Any]) -> dict[str, Any]:
    """Run the full analytic kinematics suite and return a combined report."""

    reports = (
        check_envelope_completeness(scene),
        check_support_grounding(scene),
        check_drive_train_continuity(scene),
        check_render_containment(scene),
    )
    return {
        "schema_version": "1.0",
        "adapter": "analytic_scene_kinematics",
        "passed": all(report.passed for report in reports),
        "seed": int(scene.get("seed", 0)),
        "checks": {report.check: report.as_dict() for report in reports},
    }


__all__ = [
    "KinematicsFinding",
    "KinematicsReport",
    "check_drive_train_continuity",
    "check_envelope_completeness",
    "check_render_containment",
    "check_support_grounding",
    "object_aabb",
    "verify_scene_kinematics",
]
