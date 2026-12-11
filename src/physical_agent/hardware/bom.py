"""A buildable bill of materials for the simulated gantry.

The simulated robot is parametric geometry. This module turns those parameters
into a physical parts list: rail lengths, belt lengths, extrusion cuts, and
fastener counts are *derived* from ``BlockMoveScene`` rather than typed in, so
the list and the machine cannot drift apart.

Evidence discipline, per the repository invariants:

* ``specification`` fields are real engineering designations (MGN12H, NEMA 17,
  GT2 2 mm pitch). These are standard product families, not invented SKUs.
* ``sourcing`` is ``unsourced`` with null vendor and null price. No price,
  vendor, stock status, or product URL is asserted anywhere in this module,
  because none has been verified. Missing data stays visibly missing.
* Nothing here has been physically built or measured. ``physical_validation``
  is ``False`` throughout.

Treat this as a shopping *specification* to source against, not a cart.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from physical_agent.sim.scene import BlockMoveScene

SCHEMA_VERSION = "1.0"

Category = Literal[
    "structure",
    "linear_motion",
    "transmission",
    "actuation",
    "end_effector",
    "electronics",
    "fasteners",
    "consumables",
]

#: How a part's quantity or size was arrived at.
Derivation = Literal["derived_from_scene", "standard_designation", "estimated"]


def _round_up(value: float, increment: float) -> float:
    """Round a length up to a stock increment, in metres."""

    return math.ceil(value / increment - 1e-9) * increment


class Sourcing(BaseModel):
    """Deliberately empty. Populated only by verified sourcing."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["unsourced", "sourced"] = "unsourced"
    vendor: str | None = None
    vendor_part_number: str | None = None
    product_url: str | None = None
    unit_price: float | None = None
    currency: str | None = None
    note: str = "not sourced; no vendor, price, or availability verified"


class Part(BaseModel):
    """One line of the bill of materials."""

    model_config = ConfigDict(extra="forbid")

    id: str
    category: Category
    description: str
    specification: str
    quantity: float
    unit: Literal["ea", "m", "set", "pack"] = "ea"
    derivation: Derivation
    derivation_note: str = ""
    substitutable: bool = True
    #: Placeable catalogue builder when one exists for this line.
    catalogue_builder: str | None = None
    #: Real manufacturer designations from ``components/printer_axis`` that
    #: match this line. Provenance only — does not populate ``sourcing``.
    catalogue_examples: list[dict[str, Any]] = Field(default_factory=list)
    sourcing: Sourcing = Field(default_factory=Sourcing)
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class GantryBom(BaseModel):
    """The complete parts list plus the parameters it was derived from."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    machine_id: str = "franklin_gantry_v1"
    description: str = (
        "Three-axis belt-and-screw gantry with a servo parallel gripper, "
        "matching the travels and payload of the simulated block-move scene."
    )
    scene_parameters_sha256: str
    derived_travels_m: dict[str, float]
    payload_kg: float
    parts: list[Part]

    @property
    def line_count(self) -> int:
        return len(self.parts)

    @property
    def unsourced_count(self) -> int:
        return sum(1 for item in self.parts if item.sourcing.status == "unsourced")

    def by_category(self) -> dict[str, list[Part]]:
        grouped: dict[str, list[Part]] = {}
        for item in self.parts:
            grouped.setdefault(item.category, []).append(item)
        return dict(sorted(grouped.items()))

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(
                self.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ).encode("utf-8")
        ).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["summary"] = {
            "line_count": self.line_count,
            "unsourced_count": self.unsourced_count,
            "total_cost": None,
            "total_cost_status": "missing",
            "total_cost_note": (
                "No prices are asserted. Source each line before estimating "
                "cost."
            ),
            "content_sha256": self.content_sha256,
            "human_review_status": "required",
        }
        return payload

    def to_markdown(self) -> str:
        lines = [
            f"# {self.machine_id} — bill of materials",
            "",
            self.description,
            "",
            f"Derived from scene `{self.scene_parameters_sha256[:12]}`. "
            f"{self.line_count} lines, {self.unsourced_count} unsourced.",
            "",
            "> No vendor, price, or availability is asserted anywhere in this "
            "list. Nothing here has been built or measured.",
            "",
        ]
        for category, items in self.by_category().items():
            lines.append(f"## {category.replace('_', ' ').title()}")
            lines.append("")
            lines.append("| Qty | Unit | Part | Specification | Derivation |")
            lines.append("| ---: | --- | --- | --- | --- |")
            for item in items:
                quantity = (
                    f"{item.quantity:g}"
                    if item.quantity == int(item.quantity)
                    else f"{item.quantity:.3f}"
                )
                example = ""
                if item.catalogue_examples:
                    first = item.catalogue_examples[0]
                    example = (
                        f" _(ex: {first.get('manufacturer')} "
                        f"{first.get('part_number')})_"
                    )
                builder = (
                    f" `{item.catalogue_builder}`"
                    if item.catalogue_builder
                    else ""
                )
                lines.append(
                    f"| {quantity} | {item.unit} | {item.description}{builder}"
                    f"{example} | {item.specification} | {item.derivation} |"
                )
            lines.append("")
        return "\n".join(lines)


@gated("bom.build_gantry_bom")
def build_gantry_bom(scene: BlockMoveScene | None = None) -> GantryBom:
    """Derive a buildable parts list from the simulated machine."""

    resolved = scene or BlockMoveScene()

    travel_x = resolved.slide_x_range_m.high - resolved.slide_x_range_m.low
    travel_y = resolved.slide_y_range_m.high - resolved.slide_y_range_m.low
    travel_z = resolved.slide_z_range_m.high - resolved.slide_z_range_m.low

    # A rail must span its travel plus the carriage plus end margin.
    carriage_length = 0.045
    end_margin = 0.04
    rail_x = _round_up(travel_x + carriage_length + end_margin, 0.05)
    rail_y = _round_up(travel_y + carriage_length + end_margin, 0.05)
    rail_z = _round_up(travel_z + carriage_length + end_margin, 0.05)

    # A closed belt loop is two runs plus the pulley wraps, with tail for the
    # clamp. Pitch radius of a 20-tooth GT2 pulley is 20 * 2mm / 2pi.
    pitch_radius = 20 * 0.002 / (2 * math.pi)

    # Grip force from a friction model, not from the payload weight. Two pads
    # oppose gravity through friction, so each needs
    #   N >= m * g * safety / (2 * mu)
    # Both mu and the safety factor are assumptions, named here so they can be
    # argued with or measured later.
    gravity = 9.81
    pad_friction_coefficient = 0.7  # estimated: nitrile pad on rigid plastic
    grip_safety_factor = 3.0
    grip_force_n = (
        resolved.block_mass_kg * gravity * grip_safety_factor
    ) / (2 * pad_friction_coefficient)
    belt_x = _round_up(2 * rail_x + 2 * math.pi * pitch_radius + 0.15, 0.1)
    belt_y = _round_up(2 * rail_y + 2 * math.pi * pitch_radius + 0.15, 0.1)

    # Frame: a rectangular base sized to the table, plus uprights carrying the
    # bridge above the work area.
    table_x = 2 * resolved.table_half_x_m
    table_y = 2 * resolved.table_half_y_m
    upright = _round_up(resolved.slide_z_range_m.high + 0.15, 0.05)
    base_rails = _round_up(2 * (table_x + 0.10) + 2 * (table_y + 0.10), 0.05)
    extrusion_total = _round_up(
        base_rails + 4 * upright + 2 * (table_x + 0.10), 0.05
    )

    parts: list[Part] = [
        # -- structure --------------------------------------------------- #
        Part(
            id="extrusion_2020",
            category="structure",
            description="2020 T-slot aluminium extrusion",
            specification="20 x 20 mm, 6 mm slot, 6063-T5",
            quantity=extrusion_total,
            unit="m",
            derivation="derived_from_scene",
            derivation_note=(
                f"base perimeter for a {table_x:.2f} x {table_y:.2f} m table, "
                f"four {upright:.2f} m uprights, and two bridge rails"
            ),
        ),
        Part(
            id="corner_bracket_2020",
            category="structure",
            description="Corner bracket for 2020 extrusion",
            specification="20 x 20 mm inside corner bracket, with gussets",
            quantity=16,
            unit="ea",
            derivation="estimated",
            derivation_note="four per upright joint; not solved structurally",
        ),
        Part(
            id="baseplate",
            category="structure",
            description="Work surface / table top",
            specification=(
                f"rigid flat panel, {table_x:.2f} x {table_y:.2f} m, "
                "12-18 mm MDF or 6 mm aluminium tooling plate"
            ),
            quantity=1,
            derivation="derived_from_scene",
            derivation_note="matches the simulated table extents",
        ),
        # -- linear motion ------------------------------------------------ #
        Part(
            id="rail_x",
            category="linear_motion",
            description="Linear guide rail, X axis",
            specification=f"MGN12, {rail_x:.2f} m, drilled and counterbored",
            quantity=1,
            derivation="derived_from_scene",
            derivation_note=(
                f"{travel_x:.2f} m travel + {carriage_length:.3f} m carriage "
                f"+ {end_margin:.2f} m end margin, rounded to stock"
            ),
        ),
        Part(
            id="rail_y",
            category="linear_motion",
            description="Linear guide rail, Y axis",
            specification=f"MGN12, {rail_y:.2f} m, drilled and counterbored",
            quantity=2,
            derivation="derived_from_scene",
            derivation_note="two parallel rails carry the bridge in Y",
        ),
        Part(
            id="rail_z",
            category="linear_motion",
            description="Linear guide rail, Z axis",
            specification=f"MGN12, {rail_z:.2f} m",
            quantity=1,
            derivation="derived_from_scene",
        ),
        Part(
            id="carriage_mgn12h",
            category="linear_motion",
            description="Linear guide carriage",
            specification="MGN12H, long body, preload Z1",
            quantity=6,
            derivation="estimated",
            derivation_note="two per axis for moment stiffness",
        ),
        # -- transmission -------------------------------------------------- #
        Part(
            id="belt_gt2",
            category="transmission",
            description="GT2 timing belt, 6 mm",
            specification="GT2 profile, 2 mm pitch, 6 mm wide, fibreglass core",
            quantity=belt_x + belt_y,
            unit="m",
            derivation="derived_from_scene",
            derivation_note=(
                f"X loop {belt_x:.1f} m + Y loops {belt_y:.1f} m, each two runs "
                "plus wrap plus clamp tail"
            ),
        ),
        Part(
            id="pulley_gt2_20t",
            category="transmission",
            description="GT2 drive pulley, 20 tooth",
            specification="20 T, 5 mm bore, 6 mm belt, two set screws",
            quantity=2,
            derivation="standard_designation",
            derivation_note="one each for the X and Y drive motors",
        ),
        Part(
            id="idler_gt2",
            category="transmission",
            description="GT2 toothed idler pulley",
            specification="20 T idler, 3 mm bore, 625 bearing",
            quantity=4,
            derivation="estimated",
        ),
        Part(
            id="belt_clamp",
            category="transmission",
            description="Belt clamp / tensioner block",
            specification="GT2 6 mm belt clamp, printed or machined",
            quantity=4,
            derivation="estimated",
        ),
        Part(
            id="leadscrew_t8",
            category="transmission",
            description="Z axis lead screw and anti-backlash nut",
            specification=(
                f"T8, 8 mm diameter, 2 mm lead, {_round_up(travel_z + 0.10, 0.05):.2f} m, "
                "with POM anti-backlash nut"
            ),
            quantity=1,
            derivation="derived_from_scene",
            derivation_note=(
                "screw drive on Z so the axis holds position without power"
            ),
        ),
        Part(
            id="bearing_625",
            category="transmission",
            description="Ball bearing, 625-2RS",
            specification="5 x 16 x 5 mm, sealed",
            quantity=8,
            derivation="estimated",
        ),
        Part(
            id="coupler_flex",
            category="transmission",
            description="Flexible shaft coupler",
            specification="5 mm to 8 mm, clamping, aluminium",
            quantity=1,
            derivation="standard_designation",
            derivation_note="motor shaft to Z lead screw",
        ),
        # -- actuation ------------------------------------------------------ #
        Part(
            id="stepper_nema17",
            category="actuation",
            description="Stepper motor, NEMA 17",
            specification=(
                "NEMA 17, 1.8 deg, 42 x 42 x 48 mm, ~0.45 Nm holding, "
                "5 mm shaft"
            ),
            quantity=3,
            derivation="derived_from_scene",
            derivation_note="one per gantry axis (X, Y, Z)",
        ),
        Part(
            id="motor_mount_nema17",
            category="actuation",
            description="NEMA 17 motor mount bracket",
            specification="L bracket, 31 mm bolt circle, M3",
            quantity=3,
            derivation="derived_from_scene",
        ),
        # -- end effector ---------------------------------------------------- #
        Part(
            id="gripper_servo",
            category="end_effector",
            description="Parallel gripper with servo drive",
            specification=(
                f"parallel jaw, {resolved.finger_open_m * 1000:.0f} mm maximum "
                f"opening, >= {grip_force_n:.1f} N clamping force per pad"
            ),
            quantity=1,
            derivation="derived_from_scene",
            derivation_note=(
                f"opening from finger_open_m. Force from "
                f"N >= m*g*S/(2*mu) with m={resolved.block_mass_kg:.3f} kg, "
                f"S={grip_safety_factor:g}, mu={pad_friction_coefficient:g} "
                "(estimated, not measured). Re-derive if the payload or pad "
                "material changes."
            ),
        ),
        Part(
            id="gripper_pads",
            category="end_effector",
            description="High-friction gripper pads",
            specification="nitrile or urethane facing, adhesive backed",
            quantity=1,
            unit="pack",
            derivation="estimated",
            derivation_note=(
                "the simulated grasp relies on pad friction; real pad material "
                "is uncalibrated"
            ),
        ),
        # -- electronics ------------------------------------------------------ #
        Part(
            id="controller_board",
            category="electronics",
            description="Stepper controller board",
            specification=(
                "32-bit motion controller, >= 4 stepper driver sockets, "
                "endstop and servo headers"
            ),
            quantity=1,
            derivation="derived_from_scene",
            derivation_note="three axes plus one spare channel",
        ),
        Part(
            id="stepper_driver",
            category="electronics",
            description="Stepper driver module",
            specification="TMC2209 or A4988 class, with heatsink",
            quantity=3,
            derivation="derived_from_scene",
        ),
        Part(
            id="psu_24v",
            category="electronics",
            description="Power supply",
            specification="24 V DC, >= 150 W, enclosed frame",
            quantity=1,
            derivation="estimated",
            derivation_note="three steppers plus logic; not load-analysed",
        ),
        Part(
            id="limit_switch",
            category="electronics",
            description="Endstop / limit switch",
            specification="SPDT lever microswitch, ~1.5 mm pretravel",
            quantity=3,
            derivation="derived_from_scene",
            derivation_note="one homing switch per axis",
        ),
        Part(
            id="estop",
            category="electronics",
            description="Emergency stop switch",
            specification=(
                "latching mushroom head, normally closed, in series with "
                "motor supply"
            ),
            quantity=1,
            derivation="estimated",
            substitutable=False,
            derivation_note=(
                "cuts motor power independently of the controller; must not be "
                "software-defeatable"
            ),
        ),
        Part(
            id="wiring_loom",
            category="electronics",
            description="Motor and signal wiring",
            specification="4-core shielded 22 AWG for steppers, 2-core for endstops",
            quantity=15,
            unit="m",
            derivation="estimated",
        ),
        Part(
            id="drag_chain",
            category="electronics",
            description="Cable drag chain",
            specification="10 x 20 mm inner, with mounting brackets",
            quantity=2,
            unit="m",
            derivation="estimated",
        ),
        # -- fasteners --------------------------------------------------------- #
        Part(
            id="screw_m3",
            category="fasteners",
            description="M3 socket head cap screws, assorted",
            specification="M3 x 6/8/10/16 mm, stainless A2",
            quantity=1,
            unit="pack",
            derivation="estimated",
            derivation_note="rail, motor, and carriage mounting",
        ),
        Part(
            id="screw_m5",
            category="fasteners",
            description="M5 socket head cap screws for extrusion",
            specification="M5 x 10/12/20 mm, stainless A2",
            quantity=1,
            unit="pack",
            derivation="estimated",
        ),
        Part(
            id="tnut_m5",
            category="fasteners",
            description="M5 T-nuts for 2020 slot",
            specification="drop-in or slide-in, 6 mm slot",
            quantity=80,
            derivation="estimated",
            derivation_note="roughly two per bracket face; not itemised",
        ),
        Part(
            id="heatset_insert_m3",
            category="fasteners",
            description="M3 heat-set inserts",
            specification="brass, 4.0 mm outside diameter, 5 mm long",
            quantity=40,
            derivation="estimated",
            derivation_note="for printed brackets, clamps, and the gripper",
        ),
        # -- consumables --------------------------------------------------------- #
        Part(
            id="filament",
            category="consumables",
            description="Filament for printed brackets and clamps",
            specification="PETG or ASA, 1.75 mm",
            quantity=1,
            unit="ea",
            derivation="estimated",
            derivation_note="belt clamps, gripper body, cable mounts",
        ),
        Part(
            id="threadlocker",
            category="consumables",
            description="Medium-strength threadlocker",
            specification="anaerobic, removable grade",
            quantity=1,
            derivation="estimated",
            derivation_note="pulley set screws and motor fasteners",
        ),
    ]

    from .grounded_catalogue import BOM_LINE_TO_BUILDER, examples_for_bom_line

    enriched: list[Part] = []
    for part in parts:
        enriched.append(
            part.model_copy(
                update={
                    "catalogue_builder": BOM_LINE_TO_BUILDER.get(part.id),
                    "catalogue_examples": examples_for_bom_line(part.id),
                }
            )
        )

    return GantryBom(
        scene_parameters_sha256=resolved.content_sha256,
        derived_travels_m={
            "x": travel_x,
            "y": travel_y,
            "z": travel_z,
        },
        payload_kg=resolved.block_mass_kg,
        parts=enriched,
    )


__all__ = [
    "Category",
    "GantryBom",
    "Part",
    "Sourcing",
    "build_gantry_bom",
]
