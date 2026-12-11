"""A printed multirotor airframe: shell, booms, motor pods, canopy, legs.

``catalogue.multirotor_frame`` produces a flat plate with bolt holes. It is a
correct mass and bolt-pattern model and it looks like what it is — a slab —
which is fine for sizing and useless as a thing to build or to show anybody.

This builds the airframe as the set of printed parts somebody would actually
make: a shelled centre body, tapered booms, motor pods that cap each boom, a
canopy over the avionics, and splayed landing legs. Every piece is a real
printed part with a wall thickness, a material and a mass, so the result is
still a design rather than a picture of one.

Two things are deliberately not claimed. The shapes are constructive solids —
boxes, tubes, cones, wedges — so there are no fillets, no draft and no shelling
operations, and the parts are ``shape_synthetic``: Franklin's own model of a
frame nobody has confirmed. And a printed airframe at this scale is a
structural claim this module does not evaluate; the booms carry motor thrust
and want a modal and a bending check before anybody flies it.

Sizing follows from the machine rather than from taste. Boom length comes from
the motor span, boom diameter from the thrust it carries as a cantilever, and
the body from what has to fit inside it.
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict

from .catalogue import CatalogPart, Port
from .solids import Solid, Transform

#: Printed structural polymer. Nylon-CF is what this class of frame is made of.
SHELL = "#2C3138"
SHELL_LIGHT = "#3D454F"
ACCENT = "#C64A2E"
POLYMER_MATERIAL = "nylon"

#: Wall thickness for a printed structural shell, metres. Three perimeters at
#: 0.6 mm is the usual floor for a part that carries load.
WALL_M = 0.0024


class AirframeSpec(BaseModel):
    """What the airframe has to accommodate."""

    model_config = ConfigDict(extra="forbid")

    motor_span_m: float
    rotor_count: int = 4
    #: Peak thrust one boom carries, newtons. Drives boom diameter.
    thrust_per_rotor_n: float = 70.0
    battery_size_m: tuple[float, float, float] = (0.215, 0.067, 0.058)
    avionics_height_m: float = 0.040
    motor_diameter_m: float = 0.043
    leg_height_m: float = 0.115

    @property
    def boom_length_m(self) -> float:
        """Centre of body to motor axis, less the body it grows out of."""

        return self.motor_span_m / 2.0 - self.body_radius_m * 0.75

    @property
    def body_radius_m(self) -> float:
        """Wide enough for the battery plus wall and a routing gap."""

        return self.battery_size_m[0] / 2.0 + 0.022

    @property
    def body_height_m(self) -> float:
        return self.battery_size_m[2] + 2 * WALL_M + 0.006

    @property
    def boom_root_radius_m(self) -> float:
        """A cantilever tube sized off the thrust it carries.

        Section modulus for a thin tube is about ``pi r^2 t``. Solving for the
        radius that keeps bending stress under a printed nylon-CF allowable of
        45 MPa at the root, with a factor of two on peak thrust.
        """

        allowable_pa = 45e6
        moment = 2.0 * self.thrust_per_rotor_n * self.boom_length_m
        radius = math.sqrt(moment / (math.pi * WALL_M * allowable_pa))
        # Never thinner than something printable, never wider than the pod.
        return max(0.011, min(radius, 0.026))


def _boom(spec: AirframeSpec) -> CatalogPart:
    """One tapered hollow boom, root to motor pod."""

    root = spec.boom_root_radius_m
    tip = max(0.009, root * 0.72)
    length = spec.boom_length_m
    return CatalogPart(
        id=f"printed_boom_{int(length*1000)}mm",
        name=f"Printed boom, {length*1000:.0f} mm, {root*2000:.0f}→{tip*2000:.0f} mm",
        category="structure",
        standard="generated printed airframe boom",
        material=POLYMER_MATERIAL,
        solids=[
            # Tapered outer wall, lying along +x with the root at the origin.
            Solid(
                shape="cone", radius_m=root, top_radius_m=tip, height_m=length,
                segments=32, color_hex=SHELL, material=POLYMER_MATERIAL,
                transform=Transform(
                    position_m=(length / 2.0, 0.0, 0.0),
                    rotation_euler_xyz_rad=(0.0, math.pi / 2, 0.0),
                ),
            ),
            # Hollow core: the same cone inset by the wall, subtracted.
            Solid(
                shape="cone", radius_m=root - WALL_M, top_radius_m=tip - WALL_M,
                height_m=length + 0.002, segments=32, operation="cut",
                color_hex=SHELL, material=POLYMER_MATERIAL,
                transform=Transform(
                    position_m=(length / 2.0, 0.0, 0.0),
                    rotation_euler_xyz_rad=(0.0, math.pi / 2, 0.0),
                ),
            ),
            # Root gusset where the boom meets the body: a wedge that spreads
            # the bending moment into the shell instead of into one glue line.
            Solid(
                shape="wedge", size_m=(root * 2.4, root * 1.6, root * 1.5),
                color_hex=SHELL_LIGHT, material=POLYMER_MATERIAL,
                transform=Transform(position_m=(root * 1.1, 0.0, -root * 0.5)),
            ),
        ],
        ports=[
            Port(id="root", kind="face",
                 transform=Transform(position_m=(0.0, 0.0, 0.0))),
            Port(id="pod", kind="face",
                 transform=Transform(position_m=(length, 0.0, 0.0))),
            Port(id="leg", kind="face",
                 transform=Transform(position_m=(length * 0.72, 0.0, -tip))),
        ],
        parameters={
            "builder": "printed_airframe_boom",
            "geometry_status": "constructive_shell",
            "wall_thickness_m": WALL_M,
            "print_orientation": "boom axis vertical; no supports needed",
            "procurement": "fabricate",
        },
    )


def _motor_pod(spec: AirframeSpec) -> CatalogPart:
    """The cap that closes a boom and carries the motor."""

    outer = spec.motor_diameter_m / 2.0 + 0.008
    return CatalogPart(
        id=f"printed_motor_pod_{int(spec.motor_diameter_m*1000)}mm",
        name=f"Printed motor pod, {spec.motor_diameter_m*1000:.0f} mm motor",
        category="structure",
        standard="generated printed motor pod",
        material=POLYMER_MATERIAL,
        solids=[
            Solid(shape="cylinder", radius_m=outer, height_m=0.016, segments=32,
                  color_hex=SHELL, material=POLYMER_MATERIAL),
            # Motor seat: a shallow recess the stator sits in.
            Solid(shape="cylinder", radius_m=spec.motor_diameter_m / 2.0 + 0.0004,
                  height_m=0.006, segments=32, operation="cut",
                  color_hex=SHELL, material=POLYMER_MATERIAL,
                  transform=Transform(position_m=(0.0, 0.0, 0.006))),
            # Wire pass-through to the boom interior.
            Solid(shape="cylinder", radius_m=0.005, height_m=0.03, segments=16,
                  operation="cut", color_hex=SHELL,
                  material=POLYMER_MATERIAL,
                  transform=Transform(
                      position_m=(0.0, 0.0, 0.0),
                      rotation_euler_xyz_rad=(0.0, math.pi / 2, 0.0))),
            Solid(shape="tube", radius_m=outer, inner_radius_m=outer - 0.003,
                  height_m=0.006, segments=32, color_hex=ACCENT,
                  material=POLYMER_MATERIAL,
                  transform=Transform(position_m=(0.0, 0.0, -0.008))),
        ],
        ports=[
            Port(id="boom", kind="face",
                 transform=Transform(position_m=(0.0, 0.0, -0.008))),
            Port(id="motor", kind="bolt_pattern",
                 transform=Transform(position_m=(0.0, 0.0, 0.008))),
        ],
        parameters={
            "builder": "printed_motor_pod",
            "geometry_status": "constructive_shell",
            "print_orientation": "seat upward; no supports",
            "procurement": "fabricate",
            "motor_bolt_pattern": "missing",
            "detail": (
                "the motor seat is a diameter fit; the bolt circle is not "
                "modelled because the motor record does not publish one"
            ),
        },
    )


def _body(spec: AirframeSpec) -> CatalogPart:
    """The shelled centre body that holds the battery and avionics."""

    radius = spec.body_radius_m
    height = spec.body_height_m
    battery_x, battery_y, battery_z = spec.battery_size_m
    return CatalogPart(
        id=f"printed_body_{int(radius*2000)}mm",
        name=f"Printed centre body, {radius*2000:.0f} mm",
        category="structure",
        standard="generated printed airframe body",
        material=POLYMER_MATERIAL,
        solids=[
            # Outer shell, slightly tapered so it reads as a body rather than
            # a tin, and so it would draw off a print bed.
            Solid(shape="cone", radius_m=radius, top_radius_m=radius * 0.92,
                  height_m=height, segments=48, color_hex=SHELL,
                  material=POLYMER_MATERIAL),
            Solid(shape="cone", radius_m=radius - WALL_M,
                  top_radius_m=radius * 0.92 - WALL_M, height_m=height - WALL_M,
                  segments=48, operation="cut", color_hex=SHELL,
                  material=POLYMER_MATERIAL,
                  transform=Transform(position_m=(0.0, 0.0, WALL_M))),
            # Battery bay, open at the bottom so the pack slides in.
            Solid(shape="box",
                  size_m=(battery_x + 0.004, battery_y + 0.004, battery_z + 0.004),
                  operation="cut", color_hex=SHELL,
                  material=POLYMER_MATERIAL,
                  transform=Transform(position_m=(0.0, 0.0, -height * 0.18))),
            # Avionics deck: a floor the FC and power module bolt to.
            Solid(shape="cylinder", radius_m=radius * 0.86, height_m=0.003,
                  segments=48, color_hex=SHELL_LIGHT, material=POLYMER_MATERIAL,
                  transform=Transform(position_m=(0.0, 0.0, height * 0.30))),
            # Cooling louvres, front and back.
            *[
                Solid(shape="box", size_m=(0.004, radius * 0.9, 0.010),
                      operation="cut", color_hex=SHELL,
                      material=POLYMER_MATERIAL,
                      transform=Transform(
                          position_m=(sign * radius * 0.86, 0.0,
                                      height * 0.16 + row * 0.014)))
                for sign in (1.0, -1.0)
                for row in range(2)
            ],
        ],
        ports=[
            *[
                Port(
                    id=f"boom_{index + 1}", kind="face",
                    transform=Transform(
                        position_m=(
                            radius * 0.80 * math.cos(math.radians(45 + 90 * index)),
                            radius * 0.80 * math.sin(math.radians(45 + 90 * index)),
                            0.0,
                        ),
                        rotation_euler_xyz_rad=(
                            0.0, 0.0, math.radians(45 + 90 * index)),
                    ),
                )
                for index in range(spec.rotor_count)
            ],
            Port(id="canopy", kind="face",
                 transform=Transform(position_m=(0.0, 0.0, height / 2.0))),
            Port(id="battery", kind="face",
                 transform=Transform(position_m=(0.0, 0.0, -height / 2.0))),
            Port(id="avionics", kind="face",
                 transform=Transform(position_m=(0.0, 0.0, height * 0.32))),
        ],
        parameters={
            "builder": "printed_airframe_body",
            "geometry_status": "constructive_shell",
            "wall_thickness_m": WALL_M,
            "print_orientation": "battery bay downward on the bed",
            "procurement": "fabricate",
        },
    )


def _canopy(spec: AirframeSpec) -> CatalogPart:
    """A domed lid over the avionics."""

    radius = spec.body_radius_m * 0.92
    return CatalogPart(
        id=f"printed_canopy_{int(radius*2000)}mm",
        name=f"Printed canopy, {radius*2000:.0f} mm",
        category="structure",
        standard="generated printed canopy",
        material=POLYMER_MATERIAL,
        solids=[
            Solid(shape="sphere", radius_m=radius, segments=40,
                  color_hex=SHELL_LIGHT, material=POLYMER_MATERIAL,
                  transform=Transform(position_m=(0.0, 0.0, -radius * 0.42))),
            Solid(shape="sphere", radius_m=radius - WALL_M, segments=40,
                  operation="cut", color_hex=SHELL,
                  material=POLYMER_MATERIAL,
                  transform=Transform(position_m=(0.0, 0.0, -radius * 0.42))),
            # Everything below the parting line is not part of the lid. The
            # cutter has to reach past the bottom of the sphere it trims: a
            # cutter shorter than its target leaves the far cap behind, which
            # turned the canopy into a complete ball.
            Solid(shape="cylinder", radius_m=radius * 1.4, height_m=radius * 4.0,
                  segments=40, operation="cut", color_hex=SHELL,
                  material=POLYMER_MATERIAL,
                  transform=Transform(
                      position_m=(0.0, 0.0, -radius * 0.42 - radius * 2.0))),
            # GNSS mast pad on top.
            Solid(shape="cylinder", radius_m=0.036, height_m=0.004, segments=32,
                  color_hex=ACCENT, material=POLYMER_MATERIAL,
                  transform=Transform(position_m=(0.0, 0.0, radius * 0.55))),
        ],
        ports=[
            Port(id="base", kind="face",
                 transform=Transform(position_m=(0.0, 0.0, -radius * 0.42))),
            Port(id="gnss", kind="face",
                 transform=Transform(position_m=(0.0, 0.0, radius * 0.57))),
        ],
        parameters={
            "builder": "printed_canopy",
            "geometry_status": "constructive_shell",
            "print_orientation": "dome up, supports on the flange",
            "procurement": "fabricate",
        },
    )


def _leg(spec: AirframeSpec) -> CatalogPart:
    """A splayed landing leg with a soft foot."""

    height = spec.leg_height_m
    return CatalogPart(
        id=f"printed_leg_{int(height*1000)}mm",
        name=f"Printed landing leg, {height*1000:.0f} mm",
        category="structure",
        standard="generated printed landing leg",
        material=POLYMER_MATERIAL,
        solids=[
            Solid(shape="cone", radius_m=0.011, top_radius_m=0.007,
                  height_m=height, segments=24, color_hex=SHELL,
                  material=POLYMER_MATERIAL,
                  transform=Transform(
                      position_m=(0.0, 0.0, -height / 2.0),
                      rotation_euler_xyz_rad=(math.radians(14.0), 0.0, 0.0))),
            Solid(shape="cone", radius_m=0.011 - WALL_M,
                  top_radius_m=0.007 - WALL_M, height_m=height - 0.004,
                  segments=24, operation="cut", color_hex=SHELL,
                  material=POLYMER_MATERIAL,
                  transform=Transform(
                      position_m=(0.0, 0.0, -height / 2.0),
                      rotation_euler_xyz_rad=(math.radians(14.0), 0.0, 0.0))),
            Solid(shape="sphere", radius_m=0.016, segments=24,
                  color_hex="#1A1D21", material="TPU",
                  transform=Transform(
                      position_m=(0.0, height * math.sin(math.radians(14.0)),
                                  -height))),
        ],
        ports=[Port(id="top", kind="face",
                    transform=Transform(position_m=(0.0, 0.0, 0.0)))],
        parameters={
            "builder": "printed_landing_leg",
            "geometry_status": "constructive_shell",
            "print_orientation": "foot down; TPU foot printed separately",
            "procurement": "fabricate",
        },
    )


def printed_airframe(spec: AirframeSpec) -> dict[str, Any]:
    """Every printed piece of the airframe, ready to place.

    Returns a mapping of role → part. The caller mates them, because where a
    boom sits is a fact about the machine rather than about the boom.
    """

    return {
        "body": _body(spec),
        "canopy": _canopy(spec),
        "boom": _boom(spec),
        "motor_pod": _motor_pod(spec),
        "leg": _leg(spec),
    }


def airframe_mass_kg(spec: AirframeSpec) -> float:
    """What the printed structure weighs, before anything is bolted to it."""

    parts = printed_airframe(spec)
    return (
        parts["body"].estimated_mass_kg()
        + parts["canopy"].estimated_mass_kg()
        + spec.rotor_count
        * (
            parts["boom"].estimated_mass_kg()
            + parts["motor_pod"].estimated_mass_kg()
            + parts["leg"].estimated_mass_kg()
        )
    )


__all__ = [
    "ACCENT",
    "POLYMER_MATERIAL",
    "SHELL",
    "SHELL_LIGHT",
    "WALL_M",
    "AirframeSpec",
    "airframe_mass_kg",
    "printed_airframe",
]
