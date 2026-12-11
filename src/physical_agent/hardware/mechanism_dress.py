"""Industrial dress for generated articulated morphology.

Functional synthesis used to emit a box (or four-wall rectangle) plus a tube
collar. That is a structural envelope, not something that reads as a machine.
This module is the default visual language for generated links:

* a joint housing sized to the declared interface (reducer OD after co-design)
* a polymer cover and a thin accent ring on that housing
* a tapered or round link that fairs into the housings
* a declared ``cable_exit`` on every movable-joint child

The solids stay constructive primitives in the Python kernel (tube, cone,
cylinder). They are estimated geometry, not a released industrial robot, and
they never set ``physical_validation``.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .articulated_structure import StructureSiteSpec, StructureSolidSpec
from .solids import Transform

Vector3 = tuple[float, float, float]

SCHEMA = "franklin.mechanism_dress.v1"
DEFAULT_SEGMENT_COLOR = "#9AA5AF"
HOUSING_SCALE = 1.08
HOUSING_MIN_M = 0.014
COVER_SCALE = 1.07
MIN_BEAM_RADIUS_M = 0.006
MIN_INNER_SPAN_M = 1e-6
LEAF_TAPER = 0.72
ALWAYS_TAPER = 0.86
BEAM_INTO_HOUSING = 0.32
HOUSING_MATERIAL = "6061-T6 aluminium"
COVER_MATERIAL = "nylon"

PALETTE = {
    "link": "#3D4A55",
    "housing": "#D0D5DA",
    "cover": "#1C2128",
    "accent": "#2A9D8F",
    "cable": "#111418",
}

EnvelopeStyle = Literal["industrial", "prism"]


class DressResult(BaseModel):
    """Constructive solids and extra sites for one dressed link."""

    model_config = ConfigDict(extra="forbid")

    solids: list[StructureSolidSpec]
    sites: list[StructureSiteSpec] = Field(default_factory=list)
    housing_radius_m: float = 0.0
    proximal_beam_radius_m: float = 0.0
    distal_beam_radius_m: float = 0.0
    fidelity: str = "estimated_constructive_shell"
    physical_validation: bool = False


def _norm(value: Vector3) -> float:
    return float(np.linalg.norm(np.asarray(value, dtype=float)))


def _x_for_z(z_axis: Vector3) -> Vector3:
    z = np.asarray(z_axis, dtype=float)
    z = z / np.linalg.norm(z)
    trial = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(z, trial))) > 0.85:
        trial = np.array([0.0, 0.0, 1.0])
    x = trial - z * float(np.dot(trial, z))
    x = x / np.linalg.norm(x)
    return tuple(float(item) for item in x)  # type: ignore[return-value]


def _unit(value: Vector3) -> Vector3:
    length = _norm(value)
    if length <= 1e-12:
        raise ValueError("axis cannot be zero")
    return tuple(float(item) / length for item in value)  # type: ignore[return-value]


def uses_industrial_palette(color_hex: str) -> bool:
    return str(color_hex).strip().upper() == DEFAULT_SEGMENT_COLOR


def section_radius_m(section_m: tuple[float, float]) -> float:
    return 0.5 * max(float(section_m[0]), float(section_m[1]))


def housing_radius_m(
    interface_outer_radius_m: float | None,
    section_m: tuple[float, float],
) -> float:
    if interface_outer_radius_m is not None:
        return max(HOUSING_MIN_M, float(interface_outer_radius_m) * HOUSING_SCALE)
    return max(HOUSING_MIN_M, section_radius_m(section_m) * 1.05)


def cover_radius_m(housing_r: float) -> float:
    return float(housing_r) * COVER_SCALE


def housing_length_m(
    interface_length_m: float | None,
    housing_r: float,
) -> float:
    if interface_length_m is not None:
        return max(0.014, float(interface_length_m))
    return max(0.016, float(housing_r) * 1.55)


def joint_span_clearance_m(
    *,
    joint_kind: str,
    interface_outer_radius_m: float | None,
    section_m: tuple[float, float],
    has_parent: bool,
) -> float:
    """How far along the span a proximal housing occupies.

    The housing is a tube about the joint axis. Along the link span that is
    its outer radius, the same quantity the old collar used as clearance.
    """

    if not has_parent or joint_kind == "fixed":
        return 0.0
    return housing_radius_m(interface_outer_radius_m, section_m)


def _colors(segment_color_hex: str) -> dict[str, str]:
    if uses_industrial_palette(segment_color_hex):
        return dict(PALETTE)
    colors = dict(PALETTE)
    colors["link"] = segment_color_hex
    return colors


def _solid(**kwargs: Any) -> StructureSolidSpec:
    return StructureSolidSpec(**kwargs)


def _joint_module_solids(
    *,
    axis: Vector3,
    housing_r: float,
    cover_r: float,
    length: float,
    wall_m: float,
    colors: dict[str, str],
) -> list[StructureSolidSpec]:
    z_axis = _unit(axis)
    x_axis = _x_for_z(z_axis)
    frame = Transform.from_basis(x_axis, z_axis, (0.0, 0.0, 0.0))
    inner = min(max(housing_r - wall_m, housing_r * 0.55), housing_r * 0.92)
    cover_inner = min(housing_r * 1.01, cover_r * 0.96)
    accent_offset = tuple(float(item) * (length * 0.36) for item in z_axis)
    accent_frame = Transform.from_basis(x_axis, z_axis, accent_offset)
    cap_h = max(0.0028, length * 0.06)
    cap_offset = length / 2.0 - cap_h / 2.0
    solids = [
        _solid(
            shape="tube",
            radius_m=housing_r,
            inner_radius_m=inner,
            height_m=length,
            position_m=frame.position_m,
            rotation_euler_xyz_rad=frame.rotation_euler_xyz_rad,
            color_hex=colors["housing"],
            material=HOUSING_MATERIAL,
            note="joint_housing",
        ),
        _solid(
            shape="tube",
            radius_m=cover_r,
            inner_radius_m=cover_inner,
            height_m=length * 0.78,
            position_m=frame.position_m,
            rotation_euler_xyz_rad=frame.rotation_euler_xyz_rad,
            color_hex=colors["cover"],
            material=COVER_MATERIAL,
            collides=False,
            note="joint_cover",
        ),
        _solid(
            shape="tube",
            radius_m=cover_r * 1.03,
            inner_radius_m=cover_r * 0.88,
            height_m=max(0.0035, length * 0.08),
            position_m=accent_frame.position_m,
            rotation_euler_xyz_rad=accent_frame.rotation_euler_xyz_rad,
            color_hex=colors["accent"],
            material=HOUSING_MATERIAL,
            collides=False,
            note="accent_ring",
        ),
    ]
    for sign in (-1.0, 1.0):
        cap_pos = tuple(float(item) * (sign * cap_offset) for item in z_axis)
        cap_frame = Transform.from_basis(x_axis, z_axis, cap_pos)
        solids.append(
            _solid(
                shape="cylinder",
                radius_m=housing_r,
                height_m=cap_h,
                position_m=cap_frame.position_m,
                rotation_euler_xyz_rad=cap_frame.rotation_euler_xyz_rad,
                color_hex=colors["housing"],
                material=HOUSING_MATERIAL,
                note="housing_cap",
            )
        )
    return solids


def _cable_exit(
    *,
    axis: Vector3,
    cover_r: float,
    colors: dict[str, str],
) -> tuple[StructureSolidSpec, StructureSiteSpec]:
    z_axis = _unit(axis)
    radial = np.asarray(_x_for_z(z_axis), dtype=float)
    origin = tuple(float(item) * (cover_r + 0.003) for item in radial)
    boss_axis = tuple(float(item) for item in radial)
    frame = Transform.from_basis(_x_for_z(boss_axis), boss_axis, origin)
    boss = _solid(
        shape="cylinder",
        radius_m=0.0055,
        height_m=0.011,
        position_m=frame.position_m,
        rotation_euler_xyz_rad=frame.rotation_euler_xyz_rad,
        color_hex=colors["cable"],
        material=COVER_MATERIAL,
        collides=False,
        note="cable_boss",
    )
    face = tuple(float(item) * (cover_r + 0.0085) for item in radial)
    site = StructureSiteSpec(
        id="cable_exit",
        position_m=face,  # type: ignore[arg-type]
        x_axis=_x_for_z(boss_axis),
        z_axis=boss_axis,
        interface_class="cable_exit",
        metadata={"synthesizer": SCHEMA, "physical_validation": False},
    )
    return boss, site


def _span_member(
    *,
    span: np.ndarray,
    full_length: float,
    proximal_clearance_m: float,
    inner_span: float,
    proximal_r: float,
    distal_r: float,
    wall_thickness_m: float | None,
    color_hex: str,
) -> StructureSolidSpec:
    z_axis = span / full_length
    x_axis = np.asarray(_x_for_z(tuple(float(item) for item in z_axis)), dtype=float)
    centre = z_axis * (proximal_clearance_m + inner_span / 2.0)
    frame = Transform.from_basis(x_axis, z_axis, centre)
    if abs(proximal_r - distal_r) < 0.001:
        radius = 0.5 * (proximal_r + distal_r)
        if wall_thickness_m is not None and 2.0 * wall_thickness_m < radius:
            return _solid(
                shape="tube",
                radius_m=radius,
                inner_radius_m=radius - float(wall_thickness_m),
                height_m=inner_span,
                position_m=frame.position_m,
                rotation_euler_xyz_rad=frame.rotation_euler_xyz_rad,
                color_hex=color_hex,
                note="link_beam",
            )
        return _solid(
            shape="cylinder",
            radius_m=radius,
            height_m=inner_span,
            position_m=frame.position_m,
            rotation_euler_xyz_rad=frame.rotation_euler_xyz_rad,
            color_hex=color_hex,
            note="link_beam",
        )
    return _solid(
        shape="cone",
        radius_m=proximal_r,
        top_radius_m=distal_r,
        height_m=inner_span,
        position_m=frame.position_m,
        rotation_euler_xyz_rad=frame.rotation_euler_xyz_rad,
        color_hex=color_hex,
        note="link_beam",
    )


def dress_link_solids(
    *,
    segment_id: str,
    span_m: Vector3,
    section_m: tuple[float, float],
    color_hex: str,
    wall_thickness_m: float | None,
    joint_kind: str,
    joint_axis_in_parent: Vector3,
    interface_outer_radius_m: float | None,
    interface_wall_m: float | None,
    interface_length_m: float | None,
    proximal_clearance_m: float,
    distal_clearance_m: float,
    distal_radius_m: float,
    is_root: bool,
) -> DressResult:
    """Emit industrial dress for one generated load-carrying member."""

    span = np.asarray(span_m, dtype=float)
    full_length = float(np.linalg.norm(span))
    colors = _colors(color_hex)
    housing_r = housing_radius_m(interface_outer_radius_m, section_m)
    cover_r = cover_radius_m(housing_r)
    proximal_beam = max(MIN_BEAM_RADIUS_M, housing_r * 0.92)
    if distal_radius_m > 0.0:
        distal_beam = max(MIN_BEAM_RADIUS_M, float(distal_radius_m) * 0.90)
    else:
        distal_beam = max(MIN_BEAM_RADIUS_M, proximal_beam * LEAF_TAPER)
    if distal_beam > proximal_beam * 0.94:
        distal_beam = max(MIN_BEAM_RADIUS_M, proximal_beam * ALWAYS_TAPER)

    if is_root:
        inner_span = full_length - distal_clearance_m
        if inner_span <= MIN_INNER_SPAN_M:
            raise ValueError(
                f"segment {segment_id!r} joint clearances consume its full span"
            )
        z_axis = span / full_length
        x_axis = np.asarray(_x_for_z(tuple(float(item) for item in z_axis)), dtype=float)
        section_r = max(section_radius_m(section_m), distal_beam)
        foot_h = min(0.014, max(0.006, full_length * 0.12))
        foot_centre = z_axis * (foot_h / 2.0)
        foot_frame = Transform.from_basis(x_axis, z_axis, foot_centre)
        column_length = inner_span
        column_centre = z_axis * (column_length / 2.0)
        column_frame = Transform.from_basis(x_axis, z_axis, column_centre)
        solids = [
            _solid(
                shape="cylinder",
                radius_m=section_r * 1.35,
                height_m=foot_h,
                position_m=foot_frame.position_m,
                rotation_euler_xyz_rad=foot_frame.rotation_euler_xyz_rad,
                color_hex=colors["housing"],
                material=HOUSING_MATERIAL,
                note="base_foot",
            ),
            _solid(
                shape="cone" if abs(section_r - distal_beam) >= 0.001 else "cylinder",
                radius_m=section_r,
                top_radius_m=distal_beam if abs(section_r - distal_beam) >= 0.001 else None,
                height_m=column_length,
                position_m=column_frame.position_m,
                rotation_euler_xyz_rad=column_frame.rotation_euler_xyz_rad,
                color_hex=colors["link"],
                note="link_beam",
            ),
        ]
        return DressResult(
            solids=solids,
            housing_radius_m=section_r,
            proximal_beam_radius_m=section_r,
            distal_beam_radius_m=distal_beam,
        )

    if housing_r >= full_length:
        raise ValueError(f"segment {segment_id!r} joint clearances consume its full span")
    # Overlap this link's own housing so the beam grows out of the joint
    # module instead of stopping at a visible gap. Distal clearance still
    # keeps the parent beam off the child's colliding housing.
    overlap_budget = proximal_clearance_m if proximal_clearance_m > 0.0 else housing_r
    beam_start = min(housing_r * BEAM_INTO_HOUSING, overlap_budget, full_length * 0.18)
    inner_span = full_length - beam_start - distal_clearance_m
    if inner_span <= MIN_INNER_SPAN_M:
        raise ValueError(f"segment {segment_id!r} joint clearances consume its full span")

    solids: list[StructureSolidSpec] = []
    sites: list[StructureSiteSpec] = []

    if joint_kind in {"revolute", "prismatic"}:
        axis = tuple(-float(item) for item in joint_axis_in_parent)
        wall = float(interface_wall_m or housing_r * 0.22)
        length = housing_length_m(interface_length_m, housing_r)
        solids.extend(
            _joint_module_solids(
                axis=axis,
                housing_r=housing_r,
                cover_r=cover_r,
                length=length,
                wall_m=wall,
                colors=colors,
            )
        )
        boss, site = _cable_exit(axis=axis, cover_r=cover_r, colors=colors)
        solids.append(boss)
        sites.append(site)

    z_axis = span / full_length
    x_axis = np.asarray(_x_for_z(tuple(float(item) for item in z_axis)), dtype=float)
    cuff_h = min(0.012, max(0.004, housing_r * 0.45))
    cuff_centre = z_axis * (beam_start + cuff_h / 2.0)
    cuff_frame = Transform.from_basis(x_axis, z_axis, cuff_centre)
    solids.append(
        _solid(
            shape="cylinder",
            radius_m=max(proximal_beam, housing_r * 0.98),
            height_m=cuff_h,
            position_m=cuff_frame.position_m,
            rotation_euler_xyz_rad=cuff_frame.rotation_euler_xyz_rad,
            color_hex=colors["housing"],
            material=HOUSING_MATERIAL,
            note="link_cuff",
        )
    )
    solids.append(
        _span_member(
            span=span,
            full_length=full_length,
            proximal_clearance_m=beam_start,
            inner_span=inner_span,
            proximal_r=proximal_beam,
            distal_r=distal_beam,
            wall_thickness_m=wall_thickness_m,
            color_hex=colors["link"],
        )
    )
    return DressResult(
        solids=solids,
        sites=sites,
        housing_radius_m=housing_r,
        proximal_beam_radius_m=proximal_beam,
        distal_beam_radius_m=distal_beam,
    )


def assert_estimated(result: DressResult) -> None:
    if result.physical_validation:
        raise ValueError("mechanism dress cannot claim physical_validation")
    if not math.isfinite(result.housing_radius_m):
        raise ValueError("dress housing radius must be finite")


__all__ = [
    "DEFAULT_SEGMENT_COLOR",
    "PALETTE",
    "SCHEMA",
    "DressResult",
    "EnvelopeStyle",
    "assert_estimated",
    "cover_radius_m",
    "dress_link_solids",
    "housing_length_m",
    "housing_radius_m",
    "joint_span_clearance_m",
    "section_radius_m",
    "uses_industrial_palette",
]
