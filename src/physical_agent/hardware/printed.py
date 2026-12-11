"""3D-printed parts: parametric generators plus printability checks.

Printed parts are where a bought-parts catalogue stops and design begins. They
are also where a design is most easily wrong in ways that only show up on the
bed, so every generator here is checked against process rules before it is
called a part: wall thickness, overhang angle, unsupported bridges, hole
diameter, and whether the thing fits the machine at all.

The checks are geometric rules of thumb for fused filament fabrication, stated
with their thresholds. They are not a slicer and they do not simulate
deposition; a part that passes can still fail to print.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .catalogue import DENSITY_KG_M3, CatalogPart, Port
from .solids import Solid, Transform

POLYMER = "#8F7A62"
POLYMER_DARK = "#5E4E40"

Process = Literal["fff", "sla"]


class PrintProfile(BaseModel):
    """Machine and process limits a printed part must respect."""

    model_config = ConfigDict(extra="forbid")

    name: str = "generic_fff_0.4mm"
    process: Process = "fff"
    nozzle_diameter_m: float = Field(default=0.0004, gt=0)
    layer_height_m: float = Field(default=0.0002, gt=0)
    #: Two perimeters is the practical minimum for a load-bearing wall.
    minimum_wall_m: float = Field(default=0.0012, gt=0)
    #: Measured from vertical. Beyond this an overhang needs support.
    maximum_overhang_deg: float = Field(default=50.0, gt=0, le=89.0)
    maximum_bridge_m: float = Field(default=0.030, gt=0)
    #: Holes print undersize; below this they close up entirely.
    minimum_hole_diameter_m: float = Field(default=0.002, gt=0)
    build_volume_m: tuple[float, float, float] = (0.220, 0.220, 0.250)
    material: str = "PETG"
    #: Fraction of solid volume actually deposited, for mass estimates.
    infill_fraction: float = Field(default=0.35, gt=0, le=1.0)
    #: Whether the part's modelled orientation is the orientation it prints in.
    #: Overhang is only meaningful once this is true: the same bracket is
    #: unprintable lying flat and trivial standing on edge, and nothing in the
    #: geometry says which was intended. Default false, so a measured overhang
    #: is reported and not graded until somebody chooses.
    print_orientation_declared: bool = False


class PrintCheck(BaseModel):
    """One printability rule evaluated against a part."""

    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    measured: Any = None
    limit: Any = None
    detail: str = ""


class PrintedPart(BaseModel):
    """A generated part plus the process it was checked against."""

    model_config = ConfigDict(extra="forbid")

    part: CatalogPart
    profile: PrintProfile
    checks: list[PrintCheck] = Field(default_factory=list)
    #: Declared minimum wall and largest unsupported span, from the generator.
    declared_minimum_wall_m: float
    declared_maximum_overhang_deg: float
    declared_maximum_bridge_m: float

    @property
    def printable(self) -> bool:
        return all(item.passed for item in self.checks)

    def estimated_print_mass_kg(self) -> float:
        density = DENSITY_KG_M3.get(self.profile.material, 1270.0)
        return (
            self.part.mesh().volume_m3()
            * density
            * self.profile.infill_fraction
        )

    def report(self) -> dict[str, Any]:
        return {
            "part_id": self.part.id,
            "process": self.profile.process,
            "profile": self.profile.name,
            "material": self.profile.material,
            "printable": self.printable,
            "estimated_print_mass_kg": round(self.estimated_print_mass_kg(), 5),
            "mass_status": "estimated_from_display_solids_and_infill",
            "checks": [item.model_dump(mode="json") for item in self.checks],
            "physical_validation": False,
        }


@gated("printed.measure_overhang_deg")
def measure_overhang_deg(
    part: CatalogPart, *, layer_height_m: float
) -> dict[str, Any]:
    """Worst unsupported overhang in the part's printed orientation.

    Measured from triangle normals rather than taken on trust, with one
    refinement that decides whether the number means anything: **a downward face
    resting on the build plate is not an overhang.** The underside of a box is
    at 90 degrees to vertical and is also completely supported, so a
    measurement that does not exclude the first layer reports every flat-bottomed
    part as unprintable and is worse than the declaration it replaced.

    Faces within one layer height of the model's lowest point are therefore
    treated as bed-supported. Everything below the horizon and above the bed is
    a real overhang and is reported with the area behind it, because one sliver
    at 80 degrees and a broad roof at 60 are different parts.
    """

    import numpy as np

    mesh = part.mesh()
    if not mesh.triangles:
        return {"evidence": "missing", "reason": "part has no triangles"}
    vertices, triangles = mesh.as_arrays()
    a, b, c = (vertices[triangles[:, k]] for k in range(3))
    raw = np.cross(b - a, c - a)
    twice_area = np.linalg.norm(raw, axis=1)
    live = twice_area > 1e-18
    if not np.any(live):
        return {"evidence": "missing", "reason": "no non-degenerate faces"}

    normals = raw[live] / twice_area[live].reshape(-1, 1)
    areas = twice_area[live] / 2.0
    centroids = ((a + b + c) / 3.0)[live]
    bed_z = float(vertices[:, 2].min())

    downward = -normals[:, 2]
    on_bed = centroids[:, 2] <= bed_z + float(layer_height_m)
    unsupported = (downward > 0.0) & (~on_bed)
    if not np.any(unsupported):
        return {
            "evidence": "measured",
            "maximum_overhang_deg": 0.0,
            "unsupported_area_m2": 0.0,
            "bed_supported_area_m2": round(float(areas[on_bed].sum()), 9),
        }
    angles = np.degrees(np.arcsin(np.clip(downward[unsupported], 0.0, 1.0)))
    return {
        "evidence": "measured",
        "maximum_overhang_deg": round(float(angles.max()), 3),
        "area_weighted_overhang_deg": round(
            float((angles * areas[unsupported]).sum()
                  / max(areas[unsupported].sum(), 1e-18)), 3
        ),
        "unsupported_area_m2": round(float(areas[unsupported].sum()), 9),
        "bed_supported_area_m2": round(float(areas[on_bed].sum()), 9),
    }


@gated("printed.check_printability")
def check_printability(
    part: CatalogPart,
    profile: PrintProfile,
    *,
    minimum_wall_m: float,
    maximum_overhang_deg: float,
    maximum_bridge_m: float,
) -> list[PrintCheck]:
    """Evaluate a generated part against the process rules.

    Wall thickness and bridge span remain the generator's declaration — it built
    the part and knows its section, and nothing in a triangle soup recovers a
    nominal wall better than the code that extruded it. Overhang does not: it is
    a property of the surface in its printed orientation, it is exact per
    triangle, and it is now measured.

    Both numbers are then compared. A declaration that disagrees with the
    geometry is reported as its own finding rather than quietly overridden,
    because the interesting case is not "which is right" — it is that the part
    is not the part its author thinks it is.
    """

    low, high = part.mesh().bounds()
    size = tuple(hi - lo for lo, hi in zip(low, high, strict=True))
    fits = all(
        dimension <= limit
        for dimension, limit in zip(size, profile.build_volume_m, strict=True)
    )
    holes = [
        float(value)
        for key, value in part.parameters.items()
        if key.endswith("_hole_diameter_m")
    ]
    smallest_hole = min(holes) if holes else None

    checks = [
        PrintCheck(
            name="fits_build_volume",
            passed=fits,
            measured={"size_m": [round(value, 4) for value in size]},
            limit={"build_volume_m": list(profile.build_volume_m)},
            detail="the part must fit the machine in its printed orientation",
        ),
        PrintCheck(
            name="wall_thickness",
            passed=minimum_wall_m >= profile.minimum_wall_m,
            measured={"minimum_wall_m": minimum_wall_m},
            limit={"minimum_wall_m": profile.minimum_wall_m},
            detail="thin walls print as single unbonded perimeters",
        ),
        PrintCheck(
            name="wall_is_nozzle_multiple",
            passed=minimum_wall_m >= 2 * profile.nozzle_diameter_m,
            measured={"minimum_wall_m": minimum_wall_m},
            limit={"two_perimeters_m": 2 * profile.nozzle_diameter_m},
            detail="a load-bearing wall needs at least two perimeters",
        ),
        PrintCheck(
            name="overhang_angle",
            passed=maximum_overhang_deg <= profile.maximum_overhang_deg,
            measured={"maximum_overhang_deg": maximum_overhang_deg,
                      "evidence": "declared_by_generator"},
            limit={"maximum_overhang_deg": profile.maximum_overhang_deg},
            detail="steeper overhangs need support material",
        ),
        PrintCheck(
            name="bridge_span",
            passed=maximum_bridge_m <= profile.maximum_bridge_m,
            measured={"maximum_bridge_m": maximum_bridge_m},
            limit={"maximum_bridge_m": profile.maximum_bridge_m},
            detail="long unsupported bridges sag",
        ),
    ]
    overhang = measure_overhang_deg(part, layer_height_m=profile.layer_height_m)
    if overhang.get("evidence") == "measured":
        worst = float(overhang["maximum_overhang_deg"])
        if profile.print_orientation_declared:
            # Somebody has said how this part goes on the bed, so the geometry
            # can be held to the process limit.
            checks.append(
                PrintCheck(
                    name="overhang_angle_measured",
                    passed=worst <= profile.maximum_overhang_deg,
                    measured={**overhang, "orientation": "declared"},
                    limit={"maximum_overhang_deg": profile.maximum_overhang_deg},
                    detail=(
                        "measured per triangle; faces within one layer of the "
                        "lowest point count as bed-supported, not overhangs"
                    ),
                )
            )
        else:
            # Nobody has. Overhang is a property of the part *in its printed
            # orientation*, and the modelled orientation is not a print
            # orientation — a gusset lying the way it was drawn has a
            # horizontal underside, and standing it on edge removes the
            # overhang entirely without changing the part at all.
            #
            # So this reports the number and refuses to grade it. Failing here
            # would condemn parts for an orientation nobody chose; passing
            # would be a claim that the measurement does not support. Declare
            # an orientation on the profile and the gate above applies instead.
            checks.append(
                PrintCheck(
                    name="overhang_orientation_undeclared",
                    passed=True,
                    measured={
                        **overhang,
                        "orientation": "as_modelled",
                        "gating": "none",
                        "declared_by_generator_deg": float(maximum_overhang_deg),
                    },
                    limit={"maximum_overhang_deg": profile.maximum_overhang_deg},
                    detail=(
                        f"as modelled this part has a {worst:.0f} deg overhang "
                        f"over {overhang['unsupported_area_m2'] * 1e4:.2f} cm2; "
                        "the generator declared "
                        f"{float(maximum_overhang_deg):.0f} deg. Neither is "
                        "graded because no print orientation has been declared "
                        "— set print_orientation_declared on the profile once "
                        "the part's orientation on the bed is chosen"
                    ),
                )
            )

    if smallest_hole is not None:
        checks.append(
            PrintCheck(
                name="hole_diameter",
                passed=smallest_hole >= profile.minimum_hole_diameter_m,
                measured={"smallest_hole_m": smallest_hole},
                limit={"minimum_hole_diameter_m": profile.minimum_hole_diameter_m},
                detail="small holes close up and need drilling out",
            )
        )
    return checks


# ------------------------------------------------------------------ #
# Generators
# ------------------------------------------------------------------ #


def corner_gusset(
    leg_m: float = 0.040,
    thickness_m: float = 0.006,
    profile: PrintProfile | None = None,
) -> PrintedPart:
    """A printed right-angle bracket for joining two extrusions."""

    resolved = profile or PrintProfile()
    solids = [
        Solid(
            shape="box", size_m=(leg_m, 0.020, thickness_m),
            transform=Transform(position_m=(leg_m / 2, 0.0, thickness_m / 2)),
            color_hex=POLYMER, material=resolved.material,
        ),
        Solid(
            shape="box", size_m=(thickness_m, 0.020, leg_m),
            transform=Transform(position_m=(thickness_m / 2, 0.0, leg_m / 2)),
            color_hex=POLYMER, material=resolved.material,
        ),
        Solid(
            shape="wedge", size_m=(0.006, leg_m * 0.7, leg_m * 0.7),
            transform=Transform(
                position_m=(thickness_m, 0.0, thickness_m),
                rotation_euler_xyz_rad=(0.0, 0.0, math.pi / 2),
            ),
            color_hex=POLYMER_DARK, material=resolved.material,
        ),
    ]
    part = CatalogPart(
        id=f"printed_gusset_{int(round(leg_m * 1000))}mm",
        name=f"Printed corner gusset, {leg_m * 1000:.0f} mm legs",
        category="printed",
        standard="generated bracket for 20 mm T-slot",
        material=resolved.material,
        solids=solids,
        ports=[
            Port(
                id="face_a",
                kind="clearance_hole",
                transform=Transform(
                    position_m=(leg_m * 0.6, 0.0, 0.0),
                    rotation_euler_xyz_rad=(math.pi, 0.0, 0.0),
                ),
                designation="M5",
            ),
            Port(
                id="face_b",
                kind="clearance_hole",
                transform=Transform(
                    position_m=(0.0, 0.0, leg_m * 0.6),
                    rotation_euler_xyz_rad=(0.0, -math.pi / 2, 0.0),
                ),
                designation="M5",
            ),
        ],
        parameters={
            "leg_m": leg_m,
            "thickness_m": thickness_m,
            "fastener_hole_diameter_m": 0.0055,
        },
    )
    return PrintedPart(
        part=part,
        profile=resolved,
        declared_minimum_wall_m=thickness_m,
        declared_maximum_overhang_deg=45.0,
        declared_maximum_bridge_m=0.020,
        checks=check_printability(
            part, resolved,
            minimum_wall_m=thickness_m,
            maximum_overhang_deg=45.0,
            maximum_bridge_m=0.020,
        ),
    )


def cable_clip(
    bore_m: float = 0.008,
    wall_m: float = 0.0025,
    profile: PrintProfile | None = None,
) -> PrintedPart:
    """A snap-fit cable clip that mounts in a T-slot."""

    resolved = profile or PrintProfile()
    solids = [
        Solid(
            shape="tube", radius_m=bore_m / 2 + wall_m, inner_radius_m=bore_m / 2,
            height_m=0.010, segments=20,
            transform=Transform(position_m=(0.0, 0.0, bore_m / 2 + wall_m)),
            color_hex=POLYMER, material=resolved.material,
        ),
        Solid(
            shape="box", size_m=(0.014, 0.010, 0.003),
            transform=Transform(position_m=(0.0, 0.0, 0.0015)),
            color_hex=POLYMER, material=resolved.material,
        ),
    ]
    part = CatalogPart(
        id=f"printed_cable_clip_{int(round(bore_m * 1000))}mm",
        name=f"Printed cable clip, {bore_m * 1000:.0f} mm bore",
        category="printed",
        standard="generated snap-fit clip",
        material=resolved.material,
        solids=solids,
        ports=[
            Port(
                id="base",
                kind="clearance_hole",
                transform=Transform(rotation_euler_xyz_rad=(math.pi, 0.0, 0.0)),
                designation="M5",
            )
        ],
        parameters={
            "bore_m": bore_m,
            "wall_m": wall_m,
            "cable_hole_diameter_m": bore_m,
        },
    )
    return PrintedPart(
        part=part,
        profile=resolved,
        declared_minimum_wall_m=wall_m,
        declared_maximum_overhang_deg=40.0,
        declared_maximum_bridge_m=bore_m,
        checks=check_printability(
            part, resolved,
            minimum_wall_m=wall_m,
            maximum_overhang_deg=40.0,
            maximum_bridge_m=bore_m,
        ),
    )


def motor_mount_plate(
    frame: str = "NEMA17",
    thickness_m: float = 0.006,
    profile: PrintProfile | None = None,
) -> PrintedPart:
    """A printed motor face plate with a pilot bore."""

    from .catalogue import NEMA_FRAMES

    resolved = profile or PrintProfile()
    spec = NEMA_FRAMES[frame]
    plate = spec["frame"] + 0.012
    solids = [
        Solid(
            shape="box", size_m=(plate, plate, thickness_m),
            color_hex=POLYMER, material=resolved.material,
        ),
        Solid(
            shape="tube", radius_m=spec["boss_d"] / 2 + 0.004,
            inner_radius_m=spec["boss_d"] / 2 + 0.0005,
            height_m=thickness_m + 0.004, segments=28,
            transform=Transform(position_m=(0.0, 0.0, 0.002)),
            color_hex=POLYMER_DARK, material=resolved.material,
        ),
    ]
    part = CatalogPart(
        id=f"printed_motor_plate_{frame.lower()}",
        name=f"Printed {frame} motor plate",
        category="printed",
        standard=f"generated plate, {frame} bolt pattern",
        material=resolved.material,
        solids=solids,
        ports=[
            Port(
                id="motor_face",
                kind="bolt_pattern",
                transform=Transform(position_m=(0.0, 0.0, thickness_m / 2)),
                designation=frame,
                parameters={"square_spacing_m": spec["bolt"], "thread": "M3"},
            ),
            Port(
                id="back",
                kind="face",
                transform=Transform(
                    position_m=(0.0, 0.0, -thickness_m / 2),
                    rotation_euler_xyz_rad=(math.pi, 0.0, 0.0),
                ),
                designation=frame,
            ),
        ],
        parameters={
            "frame": frame,
            "thickness_m": thickness_m,
            "pilot_hole_diameter_m": spec["boss_d"],
            "fastener_hole_diameter_m": 0.0034,
        },
    )
    return PrintedPart(
        part=part,
        profile=resolved,
        declared_minimum_wall_m=0.004,
        declared_maximum_overhang_deg=0.0,
        declared_maximum_bridge_m=spec["boss_d"],
        checks=check_printability(
            part, resolved,
            minimum_wall_m=0.004,
            maximum_overhang_deg=0.0,
            maximum_bridge_m=spec["boss_d"],
        ),
    )


def foot_pad(
    diameter_m: float = 0.036,
    height_m: float = 0.010,
    profile: PrintProfile | None = None,
) -> PrintedPart:
    """A printed furniture foot."""

    resolved = profile or PrintProfile()
    solids = [
        Solid(
            shape="cone", radius_m=diameter_m / 2, top_radius_m=diameter_m / 2.6,
            height_m=height_m, segments=28,
            transform=Transform(position_m=(0.0, 0.0, height_m / 2)),
            color_hex=POLYMER, material=resolved.material,
        ),
        Solid(
            shape="box", size_m=(0.019, 0.019, 0.008),
            transform=Transform(position_m=(0.0, 0.0, height_m + 0.004)),
            color_hex=POLYMER_DARK, material=resolved.material,
        ),
    ]
    part = CatalogPart(
        id=f"printed_foot_{int(round(diameter_m * 1000))}mm",
        name=f"Printed foot, {diameter_m * 1000:.0f} mm",
        category="printed",
        standard="generated foot for 20 mm extrusion",
        material=resolved.material,
        solids=solids,
        ports=[
            Port(
                id="top",
                kind="clearance_hole",
                transform=Transform(position_m=(0.0, 0.0, height_m + 0.008)),
                designation="M5",
            )
        ],
        parameters={"diameter_m": diameter_m, "height_m": height_m},
    )
    return PrintedPart(
        part=part,
        profile=resolved,
        declared_minimum_wall_m=0.003,
        declared_maximum_overhang_deg=20.0,
        declared_maximum_bridge_m=0.019,
        checks=check_printability(
            part, resolved,
            minimum_wall_m=0.003,
            maximum_overhang_deg=20.0,
            maximum_bridge_m=0.019,
        ),
    )


PRINTED_PARTS = {
    "corner_gusset": corner_gusset,
    "cable_clip": cable_clip,
    "motor_mount_plate": motor_mount_plate,
    "foot_pad": foot_pad,
}


@gated("printed.build_printed")
def build_printed(name: str, **kwargs: Any) -> PrintedPart:
    if name not in PRINTED_PARTS:
        raise ValueError(
            f"unknown printed part {name!r}; expected {sorted(PRINTED_PARTS)}"
        )
    return PRINTED_PARTS[name](**kwargs)


__all__ = [
    "PRINTED_PARTS",
    "PrintCheck",
    "PrintProfile",
    "PrintedPart",
    "Process",
    "build_printed",
    "check_printability",
    "corner_gusset",
    "cable_clip",
    "foot_pad",
    "motor_mount_plate",
]
