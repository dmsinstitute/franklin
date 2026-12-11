"""Shapes that read as aircraft rather than as packing crates.

Franklin's primitives are boxes, cylinders, tubes, cones, wedges and spheres.
There is no loft, no sweep along a spline and no fillet, so a shape that wants
to be smooth has to be *built* out of many small primitives and unioned by the
kernel. That is what this module does, and the cost is honest: a twisted blade
is forty thin boxes, and the boolean takes seconds rather than milliseconds.

Two shapes matter for a multirotor and neither is expressible as one primitive.

**A propeller blade** is a tapered, twisted, cambered surface. The catalogue
draws one as six stepped boxes lying flat, which is why a rendered rotor looks
like a pile of slats: no twist, no taper into the tip, no rounded leading edge.
Stacking many thin sections, each rotated a little further than the last, gives
a blade that reads as a blade — and, because the sections follow the real pitch,
one whose geometric pitch is the pitch on the box.

**A swept fuselage** is a body whose cross-section grows and shrinks along its
length. A cylinder with a lid is a can. A stack of ellipse-approximating
sections is a body.

What this does not claim: these are *display* shapes. The section spacing is
chosen for appearance, not for a lofted surface anybody could machine from, and
no aerodynamic property follows from them. A blade built here has the published
diameter and pitch and nothing else — its thrust still comes from the
performance record, not from its geometry.
"""

from __future__ import annotations

import math

from .catalogue import CatalogPart, Port
from .solids import Solid, Transform

#: Sections along one blade. Enough to read as continuous at viewport scale
#: without making the boolean unbearable.
BLADE_SECTIONS = 14

#: Sections along a fuselage.
BODY_SECTIONS = 12


def _blade_solids(
    *,
    radius_m: float,
    pitch_m: float,
    root_chord_m: float,
    tip_chord_m: float,
    thickness_ratio: float,
    hub_radius_m: float,
    colour: str,
    material: str,
    reverse: bool,
) -> list[Solid]:
    """One blade as stacked twisted sections, root to tip."""

    solids: list[Solid] = []
    span = radius_m - hub_radius_m
    step = span / BLADE_SECTIONS
    direction = -1.0 if reverse else 1.0

    for index in range(BLADE_SECTIONS):
        fraction = (index + 0.5) / BLADE_SECTIONS
        station = hub_radius_m + span * fraction

        # Chord tapers toward the tip, with an elliptical-ish fall-off so the
        # tip narrows rather than ending in a stub.
        chord = root_chord_m + (tip_chord_m - root_chord_m) * fraction
        chord *= math.sqrt(max(0.06, 1.0 - fraction**4))

        # Geometric twist: a real propeller holds roughly constant advance
        # angle, so the blade angle falls as radius rises.
        angle = math.atan2(pitch_m, 2.0 * math.pi * max(station, 1e-4))

        solids.append(
            Solid(
                shape="box",
                size_m=(step * 1.35, chord, max(chord * thickness_ratio, 0.0012)),
                color_hex=colour,
                material=material,
                transform=Transform(
                    position_m=(direction * station, 0.0, 0.0),
                    rotation_euler_xyz_rad=(direction * angle, 0.0, 0.0),
                ),
            )
        )
    return solids


def twisted_propeller(
    *,
    diameter_m: float,
    pitch_m: float,
    blade_count: int = 2,
    hub_bore_m: float = 0.008,
    colour: str = "#1B1D21",
    material: str = "carbon fibre laminate",
    part_id: str | None = None,
) -> CatalogPart:
    """A propeller with taper and twist instead of stepped slabs."""

    radius = diameter_m / 2.0
    hub_radius = max(0.012, radius * 0.055)
    root_chord = radius * 0.155
    tip_chord = radius * 0.075

    solids: list[Solid] = [
        Solid(shape="cylinder", radius_m=hub_radius, height_m=0.012, segments=28,
              color_hex=colour, material=material),
        Solid(shape="cylinder", radius_m=hub_bore_m / 2.0, height_m=0.03,
              segments=20, operation="cut", color_hex=colour, material=material),
    ]
    for blade in range(blade_count):
        bearing = 2.0 * math.pi * blade / blade_count
        for solid in _blade_solids(
            radius_m=radius, pitch_m=pitch_m, root_chord_m=root_chord,
            tip_chord_m=tip_chord, thickness_ratio=0.11, hub_radius_m=hub_radius,
            colour=colour, material=material, reverse=False,
        ):
            position = solid.transform.position_m
            rotation = solid.transform.rotation_euler_xyz_rad
            solids.append(
                solid.model_copy(
                    update={
                        "transform": Transform(
                            position_m=(
                                position[0] * math.cos(bearing),
                                position[0] * math.sin(bearing),
                                position[2],
                            ),
                            rotation_euler_xyz_rad=(
                                rotation[0], rotation[1], rotation[2] + bearing,
                            ),
                        )
                    }
                )
            )

    return CatalogPart(
        id=part_id or f"twisted_prop_{int(diameter_m*1000)}x{int(pitch_m*1000)}",
        name=(
            f"Propeller, {diameter_m*1000:.0f} mm dia, "
            f"{pitch_m*1000:.0f} mm pitch, {blade_count} blade"
        ),
        category="actuation",
        standard="generated twisted blade display geometry",
        material=material,
        solids=solids,
        ports=[Port(id="hub", kind="face", transform=Transform())],
        parameters={
            "builder": "twisted_propeller",
            "geometry_status": "display_shape",
            "diameter_m": diameter_m,
            "pitch_m": pitch_m,
            "blade_count": blade_count,
            # Said plainly: the shape carries the published numbers and nothing
            # else. Nobody should read a thrust off this.
            "detail": (
                "sectioned display geometry at the published diameter and "
                "pitch; no aerodynamic property follows from it"
            ),
            # The swept disk is the right collision model for something that
            # spins, but the proxy reads its size from these two keys and
            # raises without them — which silently drops the part out of the
            # solved scene rather than reporting a bad propeller.
            "collision_proxy": "propeller_swept_disk",
            "performance": {"diameter_m": diameter_m},
            "collision_height_m": max(0.010, diameter_m * 0.03),
        },
    )


def swept_body(
    *,
    length_m: float,
    width_m: float,
    height_m: float,
    nose_fraction: float = 0.42,
    wall_m: float = 0.0026,
    colour: str = "#D8DADC",
    material: str = "nylon",
    part_id: str | None = None,
    ports: list[Port] | None = None,
) -> CatalogPart:
    """A fuselage that tapers fore and aft rather than a can with a lid.

    Sections are ellipse-approximating cylinders whose radius follows a smooth
    fall-off from a shoulder near the front, which is the profile a camera
    multirotor actually has: blunt nose, widest just behind it, tapering to a
    narrow tail.
    """

    solids: list[Solid] = []
    for index in range(BODY_SECTIONS):
        fraction = (index + 0.5) / BODY_SECTIONS
        station = -length_m / 2.0 + length_m * fraction

        # Shoulder at ``nose_fraction``; cosine fall-off each side of it.
        if fraction <= nose_fraction:
            local = fraction / nose_fraction
            profile = math.sin(local * math.pi / 2.0) ** 0.6
        else:
            local = (fraction - nose_fraction) / (1.0 - nose_fraction)
            profile = math.cos(local * math.pi / 2.0) ** 0.45
        profile = max(profile, 0.18)

        solids.append(
            Solid(
                shape="cylinder",
                radius_m=width_m / 2.0 * profile,
                height_m=length_m / BODY_SECTIONS * 1.6,
                segments=28,
                color_hex=colour,
                material=material,
                transform=Transform(
                    position_m=(station, 0.0, 0.0),
                    rotation_euler_xyz_rad=(0.0, math.pi / 2.0, 0.0),
                ),
            )
        )

    # Hollow it. A solid fuselage of this size weighs several kilograms, which
    # is not a body shell — it is a billet. The cavity is the same section
    # profile inset by the wall, so the shell follows the outer shape instead
    # of being a cylinder bored down the middle.
    for index in range(BODY_SECTIONS):
        fraction = (index + 0.5) / BODY_SECTIONS
        station = -length_m / 2.0 + length_m * fraction
        if fraction <= nose_fraction:
            local = fraction / nose_fraction
            profile = math.sin(local * math.pi / 2.0) ** 0.6
        else:
            local = (fraction - nose_fraction) / (1.0 - nose_fraction)
            profile = math.cos(local * math.pi / 2.0) ** 0.45
        profile = max(profile, 0.18)
        inner = width_m / 2.0 * profile - wall_m
        if inner <= wall_m:
            continue
        solids.append(
            Solid(
                shape="cylinder", radius_m=inner,
                height_m=length_m / BODY_SECTIONS * 1.6, segments=28,
                operation="cut", color_hex=colour, material=material,
                transform=Transform(
                    position_m=(station, 0.0, 0.0),
                    rotation_euler_xyz_rad=(0.0, math.pi / 2.0, 0.0)),
            )
        )

    # Flatten top and bottom so the section is an ellipse rather than a circle:
    # a round body reads as a bottle, a flattened one as an airframe.
    trim = height_m / 2.0
    for sign in (1.0, -1.0):
        solids.append(
            Solid(
                shape="box",
                size_m=(length_m * 1.2, width_m * 1.4, width_m),
                operation="cut",
                color_hex=colour,
                material=material,
                transform=Transform(
                    position_m=(0.0, 0.0, sign * (trim + width_m / 2.0))
                ),
            )
        )

    return CatalogPart(
        id=part_id or f"swept_body_{int(length_m*1000)}mm",
        name=f"Swept body, {length_m*1000:.0f} x {width_m*1000:.0f} mm",
        category="structure",
        standard="generated swept fuselage",
        material=material,
        solids=solids,
        ports=ports or [Port(id="centre", kind="face", transform=Transform())],
        parameters={
            "builder": "swept_body",
            "geometry_status": "display_shape",
            "procurement": "fabricate",
            "detail": (
                "sectioned fuselage for display; section spacing is chosen for "
                "appearance and is not a lofted surface anybody could machine"
            ),
        },
    )


def nacelle(
    *,
    motor_diameter_m: float,
    colour: str = "#D8DADC",
    accent: str = "#2B2E33",
    material: str = "nylon",
) -> CatalogPart:
    """A streamlined motor pod: fairing, seat, and a rounded underside."""

    outer = motor_diameter_m / 2.0 + 0.009
    return CatalogPart(
        id=f"nacelle_{int(motor_diameter_m*1000)}mm",
        name=f"Motor nacelle, {motor_diameter_m*1000:.0f} mm motor",
        category="structure",
        standard="generated motor nacelle",
        material=material,
        solids=[
            Solid(shape="cone", radius_m=outer, top_radius_m=outer * 0.86,
                  height_m=0.020, segments=32, color_hex=colour,
                  material=material),
            Solid(shape="sphere", radius_m=outer, segments=28, color_hex=colour,
                  material=material,
                  transform=Transform(position_m=(0.0, 0.0, -0.010))),
            Solid(shape="box", size_m=(outer * 3, outer * 3, outer * 2),
                  operation="cut", color_hex=colour, material=material,
                  transform=Transform(position_m=(0.0, 0.0, -0.010 - outer))),
            Solid(shape="cylinder", radius_m=motor_diameter_m / 2.0 + 0.0004,
                  height_m=0.008, segments=32, operation="cut",
                  color_hex=colour, material=material,
                  transform=Transform(position_m=(0.0, 0.0, 0.008))),
            Solid(shape="tube", radius_m=outer * 0.88,
                  inner_radius_m=outer * 0.80, height_m=0.004, segments=32,
                  color_hex=accent, material=material,
                  transform=Transform(position_m=(0.0, 0.0, 0.010))),
        ],
        ports=[
            Port(id="boom", kind="face",
                 transform=Transform(position_m=(0.0, 0.0, -0.010))),
            Port(id="motor", kind="bolt_pattern",
                 transform=Transform(position_m=(0.0, 0.0, 0.010))),
        ],
        parameters={
            "builder": "motor_nacelle",
            "geometry_status": "display_shape",
            "procurement": "fabricate",
            "motor_bolt_pattern": "missing",
        },
    )


def gimbal_camera(
    *, colour: str = "#2B2E33", material: str = "ABS"
) -> CatalogPart:
    """A front gimbal: yoke, ball, and lens barrel."""

    return CatalogPart(
        id="gimbal_camera",
        name="Gimbal camera assembly",
        category="electrical",
        standard="generated gimbal display geometry",
        material=material,
        solids=[
            Solid(shape="tube", radius_m=0.026, inner_radius_m=0.022,
                  height_m=0.030, segments=28, color_hex="#4A4F57",
                  material=material,
                  transform=Transform(rotation_euler_xyz_rad=(math.pi/2, 0, 0))),
            Solid(shape="sphere", radius_m=0.021, segments=28, color_hex=colour,
                  material=material,
                  transform=Transform(position_m=(0.0, 0.0, -0.006))),
            Solid(shape="cylinder", radius_m=0.013, height_m=0.020, segments=28,
                  color_hex="#111316", material=material,
                  transform=Transform(
                      position_m=(0.018, 0.0, -0.006),
                      rotation_euler_xyz_rad=(0.0, math.pi/2, 0.0))),
            Solid(shape="cylinder", radius_m=0.0105, height_m=0.004, segments=28,
                  color_hex="#2E4B6B", material="glass",
                  transform=Transform(
                      position_m=(0.028, 0.0, -0.006),
                      rotation_euler_xyz_rad=(0.0, math.pi/2, 0.0))),
        ],
        ports=[Port(id="mount", kind="face",
                    transform=Transform(position_m=(0.0, 0.0, 0.014)))],
        parameters={
            "builder": "gimbal_camera",
            "geometry_status": "display_shape",
            "procurement": "unresolved",
            "detail": "display geometry only; no camera has been selected",
        },
    )


__all__ = [
    "BLADE_SECTIONS",
    "BODY_SECTIONS",
    "gimbal_camera",
    "nacelle",
    "swept_body",
    "twisted_propeller",
]
