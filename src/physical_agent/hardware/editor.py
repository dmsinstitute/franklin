"""Editable design sessions: the state behind an interactive editor.

The design layer could always build assemblies from Python. This module makes
that state *mutable from outside* — add a catalogue part, move it, rotate it,
mate it to another part's port, delete it — which is what an editor needs and
what a read-only report viewer never provided.

A session owns one ``Assembly`` and a revision counter. Every mutation is
validated (unknown builder, bad parameter, missing port, duplicate id) and
either applies cleanly or raises with a message meant to be shown to a person.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
import secrets
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .analysis import analyse
from .assembly import _SCENE_DIGEST_CACHE, Assembly
from .cad_formats import IMPORTABLE_CAD_EXTENSIONS
from .catalogue import _COLLISION_MESH_CACHE, CATALOGUE, CatalogPart, build
from .printed import PRINTED_PARTS, build_printed
from .samples import SAMPLES, build_sample
from .sequence import plan_build
from .solids import Mesh, Transform


def _paint_display_mesh(
    mesh: Mesh,
    solids: list[Any],
    *,
    fallback_color: str,
    fallback_material: str,
) -> list[dict[str, Any]]:
    """Split a display BREP into per-material scene solids.

    Catalogue collision solids already carry the right colours (cap vs stack,
    head vs shank). A single BREP used to paint everything from ``solids[0]``,
    which turned a NEMA motor into a black brick. Triangles are assigned to the
    nearest solid AABB — no new engineering data, just the colours we already
    had.
    """

    if not mesh.triangles:
        return []
    if not solids:
        return [
            {
                "color_hex": fallback_color,
                "material": fallback_material,
                "vertices": mesh.vertices,
                "normals": mesh.normals,
                "triangles": mesh.triangles,
            }
        ]
    unique = {(solid.color_hex, solid.material) for solid in solids}
    if len(unique) == 1:
        color, material = next(iter(unique))
        return [
            {
                "color_hex": color,
                "material": material,
                "vertices": mesh.vertices,
                "normals": mesh.normals,
                "triangles": mesh.triangles,
            }
        ]

    regions: list[tuple[Any, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]] = []
    for solid in solids:
        solid_mesh = solid.mesh()
        if not solid_mesh.triangles:
            continue
        low, high = solid_mesh.bounds()
        centre = (
            0.5 * (low[0] + high[0]),
            0.5 * (low[1] + high[1]),
            0.5 * (low[2] + high[2]),
        )
        regions.append((solid, centre, low, high))
    if not regions:
        color, material = solids[0].color_hex, solids[0].material
        return [
            {
                "color_hex": color,
                "material": material,
                "vertices": mesh.vertices,
                "normals": mesh.normals,
                "triangles": mesh.triangles,
            }
        ]

    buckets: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
    pad = 0.0015
    for tri in mesh.triangles:
        ax, ay, az = mesh.vertices[tri[0]]
        bx, by, bz = mesh.vertices[tri[1]]
        cx, cy, cz = mesh.vertices[tri[2]]
        centroid = ((ax + bx + cx) / 3.0, (ay + by + cy) / 3.0, (az + bz + cz) / 3.0)

        def score(
            region: tuple[Any, tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]],
        ) -> tuple[int, float]:
            _solid, centre, low, high = region
            inside = (
                low[0] - pad <= centroid[0] <= high[0] + pad
                and low[1] - pad <= centroid[1] <= high[1] + pad
                and low[2] - pad <= centroid[2] <= high[2] + pad
            )
            dist = (
                (centroid[0] - centre[0]) ** 2
                + (centroid[1] - centre[1]) ** 2
                + (centroid[2] - centre[2]) ** 2
            )
            return (0 if inside else 1, dist)

        solid, _centre, _low, _high = min(regions, key=score)
        buckets.setdefault((solid.color_hex, solid.material), []).append(tri)

    painted: list[dict[str, Any]] = []
    has_normals = bool(mesh.normals) and len(mesh.normals) == len(mesh.vertices)
    for (color, material), tris in buckets.items():
        vertices: list[tuple[float, float, float]] = []
        normals: list[tuple[float, float, float]] = []
        remapped: list[tuple[int, int, int]] = []
        for a, b, c in tris:
            base = len(vertices)
            for index in (a, b, c):
                vertices.append(mesh.vertices[index])
                if has_normals:
                    normals.append(mesh.normals[index])
            remapped.append((base, base + 1, base + 2))
        painted.append(
            {
                "color_hex": color,
                "material": material,
                "vertices": vertices,
                "normals": normals,
                "triangles": remapped,
            }
        )
    return painted or [
        {
            "color_hex": solids[0].color_hex,
            "material": solids[0].material,
            "vertices": mesh.vertices,
            "normals": mesh.normals,
            "triangles": mesh.triangles,
        }
    ]


class EditorError(ValueError):
    """A mutation a person should see explained rather than a traceback."""


class ParameterSpec(BaseModel):
    """One editable input for a catalogue builder."""

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: str  # "number" | "choice" | "boolean"
    default: Any = None
    choices: list[str] = Field(default_factory=list)
    minimum: float | None = None
    maximum: float | None = None
    step: float | None = None
    unit: str = ""


class BuilderSpec(BaseModel):
    """A catalogue entry the palette can offer, with its inputs."""

    model_config = ConfigDict(extra="forbid")

    builder: str
    label: str
    category: str
    standard: str
    source: str = "catalogue"  # or "printed"
    parameters: list[ParameterSpec] = Field(default_factory=list)
    envelope_mm: list[float] | None = None
    mass_kg_estimated: float | None = None


def _length(name: str, default: float, unit: str = "m") -> ParameterSpec:
    return ParameterSpec(
        name=name, kind="number", default=default,
        minimum=0.005, maximum=3.0, step=0.005, unit=unit,
    )


def _choice(name: str, choices: list[str], default: str) -> ParameterSpec:
    return ParameterSpec(
        name=name, kind="choice", default=default, choices=choices
    )


def _neutral_pose(joint: str, limits: tuple[float, float]) -> float:
    """Where a joint sits when nothing has driven it yet.

    Zero when the range spans it -- the usual case, and what "undriven" means
    for a symmetric axis. Otherwise the middle of the range, which is the
    nearest thing to neutral a one-sided joint has.
    """

    if joint == "fixed":
        return 0.0
    low, high = float(limits[0]), float(limits[1])
    if low <= 0.0 <= high:
        return 0.0
    return (low + high) / 2.0


#: Built once. The palette is a pure function of the catalogue and the bundled
#: dimension tables, neither of which changes while the process runs, and
#: rebuilding it is expensive: every entry has to be instantiated to be
#: measured. It was being rebuilt on *every part placement* -- ``make_part``
#: consults it to find which parameters are booleans -- which cost 3.1 s per
#: click once the tables pushed the palette past two hundred entries.
#:
#: Treat the result as read-only; callers share one list.
_PALETTE: list[BuilderSpec] | None = None
_BOOLEAN_PARAMETERS: dict[str, set[str]] | None = None


@gated("physical_agent.hardware.editor.builder_specs")
def builder_specs() -> list[BuilderSpec]:
    """Everything the palette can place, with the inputs each one takes."""

    global _PALETTE
    if _PALETTE is None:
        _PALETTE = _collect_builder_specs()
    return _PALETTE


@gated("physical_agent.hardware.editor.boolean_parameters")
def boolean_parameters(builder: str) -> set[str]:
    """Which of a builder's parameters are checkboxes.

    Indexed once rather than scanned out of the palette per call, so resolving
    a checkbox costs a dict lookup instead of a catalogue rebuild.
    """

    global _BOOLEAN_PARAMETERS
    if _BOOLEAN_PARAMETERS is None:
        _BOOLEAN_PARAMETERS = {
            spec.builder: {
                item.name for item in spec.parameters if item.kind == "boolean"
            }
            for spec in builder_specs()
        }
    return _BOOLEAN_PARAMETERS.get(builder, set())


def _collect_builder_specs() -> list[BuilderSpec]:

    from .catalogue import (
        ANGULAR_CONTACT_BEARINGS,
        BALL_SCREWS,
        BATTERY_CELLS,
        BEARINGS,
        CONNECTOR_SERIES,
        CONTROLLER_BOARDS,
        CROSSED_ROLLER_BEARINGS,
        ENCODER_ENVELOPES,
        FLANGE_UNITS,
        FT_SENSOR_ENVELOPES,
        GEAR_MOTOR_FRAMES,
        HEAT_SET_INSERT,
        HEX_NUT,
        IMU_ENVELOPES,
        CAMERA_ENVELOPES,
        LIDAR_ENVELOPES,
        BRAKE_ENVELOPES,
        CABLE_CARRIER_ENVELOPES,
        ORING_ENVELOPES,
        LINEAR_BUSHINGS,
        LINEAR_GUIDES,
        NEEDLE_BEARINGS,
        NEMA_FRAMES,
        PILLOW_BLOCKS,
        PLAIN_BUSHINGS,
        ROD_ENDS,
        ROLLER_CHAINS,
        SERVO_FRAMES,
        SOCKET_HEAD_CAP_SCREW,
        STRAIN_WAVE_SIZES,
        TAPERED_ROLLER_BEARINGS,
        THRUST_BEARINGS,
        TSLOT_PROFILES,
    )
    from .plates import CLEARANCE_M, NEMA_HOLE_SPACING_M  # registers custom_plate

    screw_sizes = sorted(SOCKET_HEAD_CAP_SCREW)
    parameters: dict[str, list[ParameterSpec]] = {
        "tslot_extrusion": [
            _length("length_m", 0.300),
            _choice("profile", sorted(TSLOT_PROFILES), "2020"),
        ],
        "corner_bracket": [_length("size_m", 0.020)],
        # -- real B-rep geometry -------------------------------------------- #
        "machined_link": [
            _length("length_m", 0.200),
            _length("bore_m", 0.008),
            _length("width_m", 0.030),
            _length("thickness_m", 0.010),
        ],
        "bored_bearing": [_choice("designation", sorted(BEARINGS), "6001-2RS")],
        # -- bearings and rotary joints ------------------------------------ #
        "tapered_roller_bearing": [
            _choice("designation", sorted(TAPERED_ROLLER_BEARINGS), "30204"),
        ],
        "thrust_bearing": [
            _choice("designation", sorted(THRUST_BEARINGS), "51105"),
        ],
        "needle_roller_bearing": [
            _choice("designation", sorted(NEEDLE_BEARINGS), "HK0810"),
        ],
        "angular_contact_bearing": [
            _choice("designation", sorted(ANGULAR_CONTACT_BEARINGS), "7204B"),
        ],
        "crossed_roller_bearing": [
            _choice("designation", sorted(CROSSED_ROLLER_BEARINGS), "CRB4010"),
        ],
        "plain_bushing": [
            _choice("designation", sorted(PLAIN_BUSHINGS), "8x12x12"),
            _choice("material", ["brass", "POM acetal", "bearing steel"], "brass"),
        ],
        "pillow_block": [
            _choice("designation", sorted(PILLOW_BLOCKS), "UCP205"),
        ],
        "flange_bearing_unit": [
            _choice("designation", sorted(FLANGE_UNITS), "UCF205"),
        ],
        "rod_end": [_choice("designation", sorted(ROD_ENDS), "SA8")],
        "clevis": [
            _length("bore_m", 0.008),
            _length("thread_d_m", 0.008),
            _length("gap_m", 0.012),
        ],
        "shaft_collar": [
            _length("bore_m", 0.008),
            ParameterSpec(name="clamping", kind="boolean", default=True),
        ],
        # -- reduction and transmission ------------------------------------ #
        "planetary_gearhead": [
            _choice("frame", sorted(NEMA_FRAMES), "NEMA17"),
            ParameterSpec(
                name="ratio", kind="number", default=5.0,
                minimum=1.0, maximum=200.0, step=1.0,
            ),
        ],
        "strain_wave_gearset": [
            _choice("size", sorted(STRAIN_WAVE_SIZES), "size-17"),
            ParameterSpec(
                name="ratio", kind="number", default=100,
                minimum=50, maximum=160, step=10,
            ),
        ],
        "bevel_gear": [
            _length("module_m", 0.001),
            ParameterSpec(
                name="teeth", kind="number", default=20,
                minimum=8, maximum=90, step=1,
            ),
        ],
        "gear_rack": [_length("length_m", 0.300), _length("module_m", 0.001)],
        "chain_sprocket": [
            _choice("chain", sorted(ROLLER_CHAINS), "08B-1"),
            ParameterSpec(
                name="teeth", kind="number", default=17,
                minimum=9, maximum=90, step=1,
            ),
        ],
        "roller_chain": [
            _length("length_m", 0.500),
            _choice("chain", sorted(ROLLER_CHAINS), "08B-1"),
        ],
        "linkage_bar": [
            _length("length_m", 0.100),
            _length("width_m", 0.016),
            _length("thickness_m", 0.008),
        ],
        "panel": [
            _length("width_m", 0.400),
            _length("depth_m", 0.300),
            _length("thickness_m", 0.018),
            _choice(
                "material",
                ["birch plywood", "MDF", "6061-T6 aluminium"],
                "birch plywood",
            ),
        ],
        "socket_head_screw": [
            _choice("size", screw_sizes, "M5"),
            _length("length_m", 0.012),
        ],
        "hex_nut": [_choice("size", sorted(HEX_NUT), "M5")],
        "tee_nut": [
            _choice("size", sorted(HEX_NUT), "M5"),
            _choice("profile", sorted(TSLOT_PROFILES), "2020"),
        ],
        "washer": [_choice("size", screw_sizes, "M5")],
        "ball_bearing": [_choice("designation", sorted(BEARINGS), "608-2RS")],
        "linear_rail": [
            _length("length_m", 0.300),
            _choice("series", sorted(LINEAR_GUIDES), "MGN12"),
        ],
        "linear_carriage": [_choice("series", sorted(LINEAR_GUIDES), "MGN12")],
        "gt2_pulley": [
            ParameterSpec(
                name="teeth", kind="number", default=20,
                minimum=8, maximum=80, step=1,
            ),
            _length("bore_m", 0.005),
        ],
        "lead_screw": [_length("length_m", 0.300), _length("diameter_m", 0.008)],
        "stepper_motor": [_choice("frame", sorted(NEMA_FRAMES), "NEMA17")],
        "caster": [_length("diameter_m", 0.050)],
        "levelling_foot": [_choice("thread", screw_sizes, "M8")],
        "custom_plate": [
            _length("width_m", 0.100),
            _length("depth_m", 0.080),
            _length("thickness_m", 0.006),
            _choice(
                "material",
                ["6061-T6 aluminium", "mild steel", "birch plywood", "MDF"],
                "6061-T6 aluminium",
            ),
            _choice("fastener", sorted(CLEARANCE_M), "M5"),
            _choice(
                "pattern",
                ["grid", "corners", "bolt_circle", "nema"],
                "grid",
            ),
            ParameterSpec(
                name="rows", kind="number", default=2, minimum=1, maximum=20, step=1
            ),
            ParameterSpec(
                name="cols", kind="number", default=2, minimum=1, maximum=20, step=1
            ),
            _length("margin_m", 0.010),
            _choice("nema_frame", sorted(NEMA_HOLE_SPACING_M), "NEMA17"),
            ParameterSpec(
                name="bolt_circle_count",
                kind="number",
                default=4,
                minimum=2,
                maximum=24,
                step=1,
            ),
            ParameterSpec(
                name="slot_count",
                kind="number",
                default=0,
                minimum=0,
                maximum=12,
                step=1,
            ),
        ],
        # -- structural stock --------------------------------------------- #
        "angle_profile": [
            _length("length_m", 0.300),
            _length("leg_m", 0.025),
            _length("thickness_m", 0.003),
        ],
        "round_tube": [
            _length("length_m", 0.300),
            _length("outer_diameter_m", 0.025),
            _length("wall_m", 0.002),
        ],
        "square_tube": [
            _length("length_m", 0.300),
            _length("size_m", 0.025),
            _length("wall_m", 0.002),
        ],
        "corner_cube": [_choice("profile", sorted(TSLOT_PROFILES), "2020")],
        "joining_plate": [
            _choice("shape", ["L", "T", "straight"], "L"),
            _choice("profile", sorted(TSLOT_PROFILES), "2020"),
            _length("thickness_m", 0.004),
        ],
        "din_rail": [_length("length_m", 0.300)],
        # -- fasteners ------------------------------------------------------ #
        "button_head_screw": [
            _choice("size", screw_sizes, "M5"), _length("length_m", 0.012),
        ],
        "countersunk_screw": [
            _choice("size", screw_sizes, "M5"), _length("length_m", 0.016),
        ],
        "set_screw": [
            _choice("size", screw_sizes, "M5"), _length("length_m", 0.008),
        ],
        "threaded_rod": [
            _length("length_m", 0.200), _choice("size", screw_sizes, "M8"),
        ],
        "nyloc_nut": [_choice("size", sorted(HEX_NUT), "M5")],
        "dowel_pin": [
            _length("diameter_m", 0.006), _length("length_m", 0.016),
        ],
        "hex_standoff": [
            _choice("size", sorted(HEX_NUT), "M3"), _length("length_m", 0.020),
        ],
        "heat_set_insert": [
            _choice("size", sorted(HEAT_SET_INSERT), "M3"),
        ],
        # -- shafting and linear motion ------------------------------------- #
        "linear_shaft": [
            _length("length_m", 0.300), _length("diameter_m", 0.008),
        ],
        "linear_bushing": [
            _choice("series", sorted(LINEAR_BUSHINGS), "LM8UU"),
        ],
        "shaft_support": [_length("bore_m", 0.008)],
        "ball_screw": [
            _length("length_m", 0.300),
            _choice("designation", sorted(BALL_SCREWS), "SFU1204"),
        ],
        "ball_screw_nut": [
            _choice("designation", sorted(BALL_SCREWS), "SFU1204"),
        ],
        "lead_screw_nut": [_length("diameter_m", 0.008)],
        "flexible_coupling": [
            _length("bore_a_m", 0.005), _length("bore_b_m", 0.008),
        ],
        "idler_pulley": [
            _length("bore_m", 0.003),
            ParameterSpec(name="toothed", kind="boolean", default=False),
            ParameterSpec(name="teeth", kind="number", default=20,
                          minimum=8, maximum=80, step=1),
        ],
        "spur_gear": [
            ParameterSpec(name="teeth", kind="number", default=20,
                          minimum=6, maximum=200, step=1),
            _length("module_m", 0.001),
            _length("face_width_m", 0.008),
            _length("bore_m", 0.005),
        ],
        "timing_belt": [
            _length("length_m", 0.500), _length("width_m", 0.006),
        ],
        # -- actuation, control, end effectors ------------------------------ #
        "hobby_servo": [_choice("frame", sorted(SERVO_FRAMES), "standard")],
        "electrical_connector": [
            ParameterSpec(
                name="series",
                kind="choice",
                default="generic_2pin",
                choices=sorted(CONNECTOR_SERIES),
            ),
            ParameterSpec(
                name="gender",
                kind="choice",
                default="plug",
                choices=["plug", "receptacle"],
            ),
            ParameterSpec(
                name="pin_count",
                kind="number",
                default=2,
                minimum=1,
                maximum=24,
                step=1,
            ),
        ],
        "gear_motor": [
            _choice("frame", sorted(GEAR_MOTOR_FRAMES), "d25x50"),
        ],
        "rotary_encoder": [
            _choice("envelope", sorted(ENCODER_ENVELOPES), "d38x12"),
        ],
        "imu_module": [
            _choice("envelope", sorted(IMU_ENVELOPES), "20x15x5"),
        ],
        "camera_module": [
            _choice("envelope", sorted(CAMERA_ENVELOPES), "25x25x20"),
        ],
        "lidar_module": [
            _choice("envelope", sorted(LIDAR_ENVELOPES), "d70x40"),
        ],
        "holding_brake": [
            _choice("envelope", sorted(BRAKE_ENVELOPES), "d40x25"),
        ],
        "cable_carrier": [
            _choice("envelope", sorted(CABLE_CARRIER_ENVELOPES), "15x20"),
        ],
        "o_ring": [
            _choice("envelope", sorted(ORING_ENVELOPES), "2x20"),
        ],
        "force_torque_sensor": [
            _choice("envelope", sorted(FT_SENSOR_ENVELOPES), "d45x30"),
        ],
        "controller_board": [
            _choice("board", sorted(CONTROLLER_BOARDS), "raspberry_pi_b"),
        ],
        "limit_switch": [],
        "stepper_driver": [
            ParameterSpec(
                name="current_a", kind="number", default=2.0,
                minimum=0.5, maximum=5.0, step=0.1, unit="A",
            ),
        ],
        "power_supply": [
            ParameterSpec(
                name="voltage_v", kind="number", default=24.0,
                minimum=5.0, maximum=48.0, step=1.0, unit="V",
            ),
            ParameterSpec(
                name="watts", kind="number", default=350.0,
                minimum=50.0, maximum=1000.0, step=50.0, unit="W",
            ),
        ],
        "battery_cell": [
            _choice("designation", sorted(BATTERY_CELLS), "18650"),
        ],
        "suction_cup": [_length("diameter_m", 0.020)],
        "wheel": [
            _length("diameter_m", 0.065),
            _length("width_m", 0.026),
            _length("bore_m", 0.006),
        ],
    }
    printed_parameters: dict[str, list[ParameterSpec]] = {
        "corner_gusset": [_length("leg_m", 0.040), _length("thickness_m", 0.006)],
        "cable_clip": [_length("bore_m", 0.008)],
        "motor_mount_plate": [_choice("frame", sorted(NEMA_FRAMES), "NEMA17")],
        "foot_pad": [_length("diameter_m", 0.036), _length("height_m", 0.010)],
    }

    from . import detail
    from .machined import MACHINED

    # The palette needs each entry's envelope and mass, not its shape. Building
    # the modelled geometry for every builder just to measure a bounding box
    # put ~17 s in front of the first frame; the primitives give the same
    # envelope for free, and the real geometry is built when a part is placed.
    detailed = detail.ENABLED
    detail.ENABLED = False
    try:
        return _builder_specs(parameters, printed_parameters, MACHINED)
    finally:
        detail.ENABLED = detailed


def _builder_specs(
    parameters: dict[str, list[ParameterSpec]],
    printed_parameters: dict[str, list[ParameterSpec]],
    MACHINED: dict[str, Any],
) -> list[BuilderSpec]:
    from .catalogue import SAMPLE_ARGUMENTS

    specs: list[BuilderSpec] = []
    for name in sorted(MACHINED):
        try:
            example = MACHINED[name]()
        except Exception:
            continue  # no CAD backend: the palette simply omits these
        low, high = example.mesh().bounds()
        specs.append(
            BuilderSpec(
                builder=name,
                label=example.name.split(",")[0],
                category=example.category,
                standard=example.standard,
                source="machined",
                parameters=parameters.get(name, []),
                envelope_mm=[(high[i] - low[i]) * 1000.0 for i in range(3)],
                mass_kg_estimated=example.estimated_mass_kg(),
            )
        )
    for name in sorted(CATALOGUE):
        example = CATALOGUE[name](**SAMPLE_ARGUMENTS.get(name, {}))
        low, high = example.mesh().bounds()
        size_mm = [(high[i] - low[i]) * 1000.0 for i in range(3)]
        specs.append(
            BuilderSpec(
                builder=name,
                label=example.name.split(",")[0],
                category=example.category,
                standard=example.standard,
                source="catalogue",
                parameters=parameters.get(name, []),
                envelope_mm=[round(v, 2) for v in size_mm],
                mass_kg_estimated=example.estimated_mass_kg(),
            )
        )
    for name in sorted(PRINTED_PARTS):
        example = PRINTED_PARTS[name]().part
        low, high = example.mesh().bounds()
        size_mm = [(high[i] - low[i]) * 1000.0 for i in range(3)]
        specs.append(
            BuilderSpec(
                builder=name,
                label=example.name.split(",")[0],
                category="printed",
                standard=example.standard,
                source="printed",
                parameters=printed_parameters.get(name, []),
                envelope_mm=[round(v, 2) for v in size_mm],
                mass_kg_estimated=example.estimated_mass_kg(),
            )
        )

    # Parts that are dimension-table rows rather than code. The envelope comes
    # from the dimensions themselves, not from building the part: the palette
    # lists a few hundred sizes and building each one to measure it would put a
    # two-minute kernel run in front of the first frame. Geometry is built when
    # a part is actually placed, and cached from then on.
    from .partspec import _envelope
    from .partspec import specs as part_specs

    for spec_id, spec in sorted(part_specs().items()):
        size = _envelope(spec)
        editable = [
            ParameterSpec(
                name=key, kind="number", default=float(value),
                minimum=float(value) * 0.25, maximum=float(value) * 4.0,
                step=max(float(value) / 50.0, 1e-5), unit="m",
            )
            for key, value in spec.dimensions.items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            and float(value) > 0
        ]
        specs.append(
            BuilderSpec(
                builder=f"spec:{spec_id}",
                label=spec.name,
                category=spec.category,
                standard=spec.standard or spec.designation,
                source="dimension_table",
                parameters=editable,
                envelope_mm=[round(v * 1000.0, 2) for v in size],
                mass_kg_estimated=None,
            )
        )
    return specs


@gated("physical_agent.hardware.editor.make_part")
def make_part(builder: str, parameters: dict[str, Any]) -> CatalogPart:
    """Instantiate a catalogue or printed part, reporting bad input clearly."""

    import physical_agent.hardware.plates  # noqa: F401 — register custom_plate

    cleaned = {
        key: value for key, value in parameters.items() if value not in (None, "")
    }
    # A checkbox arriving over JSON or a form is often the string "false", which
    # is truthy in Python. Resolve it against the declared parameter kind rather
    # than letting a switched-off option silently switch itself on.
    booleans = boolean_parameters(builder)
    for key in booleans & set(cleaned):
        value = cleaned[key]
        if isinstance(value, str):
            cleaned[key] = value.strip().lower() in {"true", "1", "yes", "on"}
        else:
            cleaned[key] = bool(value)
    try:
        from .machined import MACHINED

        if builder.startswith("spec:"):
            from .partspec import build as build_from_spec

            # Dimension overrides arrive as strings from the form; the spec's
            # own keys say which are numbers.
            numeric = {
                key: float(value) for key, value in cleaned.items()
                if isinstance(value, (int, float, str))
                and str(value).replace(".", "", 1).replace("-", "", 1).isdigit()
            }
            part = build_from_spec(builder[5:], **numeric)
        elif builder in MACHINED:
            part = MACHINED[builder](**cleaned)
        elif builder in CATALOGUE:
            part = build(builder, **cleaned)
        elif builder in PRINTED_PARTS:
            part = build_printed(builder, **cleaned).part
        else:
            part = None
    except (TypeError, ValueError) as exc:
        raise EditorError(f"cannot build {builder!r}: {exc}") from exc
    if part is not None:
        # Remember how this part was made. Without it a saved design is a bag
        # of geometry that can never be re-driven from a parameter.
        part.parameters["builder"] = builder
        return part
    raise EditorError(
        f"unknown part {builder!r}; expected one of "
        f"{sorted(set(CATALOGUE) | set(PRINTED_PARTS))}"
    )


class EditSession:
    """One design being edited."""

    def __init__(self, assembly: Assembly | None = None) -> None:
        self.assembly = assembly or Assembly(
            id="untitled", name="Untitled design",
            description="Created in Franklin Design Studio.",
        )
        self.revision = 0
        #: Distinguishes this session's revision numbers from any other's.
        #:
        #: Scene assets are served `immutable` for a year, keyed by
        #: (instance_id, revision). Revision restarts at zero on every server
        #: start, so a browser that had cached revision 6 of `world_gravel_0`
        #: served that geometry to a completely different design at the same
        #: revision — silently, and for any part, not only terrain. It was
        #: caught because a material rename made the stale copy visible; a pure
        #: geometry change would not have shown up at all.
        #:
        #: A per-session token in the URL cannot collide across restarts, which
        #: is the whole failure. It does not make the key content-addressed —
        #: two identical designs still miss each other's cache — and that is
        #: the right trade for a per-user editor.
        self.asset_epoch = secrets.token_hex(6)
        self._counter = 0
        # Undo history of whole-assembly snapshots. An editor without undo is
        # not usable for real work, and a design is small enough that snapshots
        # are simpler and safer than an inverse-operation log.
        self._history: list[Assembly] = [self.assembly.model_copy(deep=True)]
        self._cursor = 0
        self._history_limit = 60
        # Encoded display assets are keyed by editor revision, so an edit can
        # never reuse geometry from an older design. The HTTP layer owns the
        # binary format; this cache only provides a session-local storage slot.
        self._scene_asset_cache: dict[tuple[int, str], bytes] = {}
        # (host_instance_id, host_assembly) while editing a live nested module.
        self._nest_stack: list[tuple[str, Assembly]] = []

    # -- lifecycle ------------------------------------------------------- #

    @classmethod
    def from_sample(cls, name: str) -> EditSession:
        if name not in SAMPLES:
            raise EditorError(
                f"unknown sample {name!r}; expected {sorted(SAMPLES)}"
            )
        return cls(build_sample(name))

    def _snapshot(self) -> Assembly:
        """A deep copy for the undo stack, without the derived caches.

        Parts memoise their tessellated collision proxy and the assembly
        memoises the scene digest. Both are pure functions of the design, and
        both live in ``__dict__``, which ``model_copy(deep=True)`` duplicates —
        so an undo snapshot was carrying a full tessellation of every part and
        deep-copying millions of vertex tuples to preserve something it can
        recompute.

        Profiling a build put 13.5 of 15 seconds in ``deepcopy``, called 12.9
        million times. The caches are removed from the live objects for the
        duration of the copy and put straight back, so the working design keeps
        its memo and the snapshot starts cold.
        """

        stashed: list[tuple[dict, str, object]] = []
        for holder, key in [(self.assembly.__dict__, _SCENE_DIGEST_CACHE)] + [
                (instance.part.__dict__, _COLLISION_MESH_CACHE)
                for instance in self.assembly.instances]:
            if key in holder:
                stashed.append((holder, key, holder.pop(key)))
        try:
            return self.assembly.model_copy(deep=True)
        finally:
            for holder, key, value in stashed:
                holder[key] = value

    def _touch(self) -> None:
        self.revision += 1
        # A new edit discards any redo branch, as every editor does.
        del self._history[self._cursor + 1:]
        self._history.append(self._snapshot())
        if len(self._history) > self._history_limit:
            self._history.pop(0)
        self._cursor = len(self._history) - 1

    @property
    def can_undo(self) -> bool:
        return self._cursor > 0

    @property
    def can_redo(self) -> bool:
        return self._cursor < len(self._history) - 1

    @gated("physical_agent.hardware.editor.EditSession.undo")
    def undo(self) -> None:
        if not self.can_undo:
            raise EditorError("nothing to undo")
        self._cursor -= 1
        self.assembly = self._history[self._cursor].model_copy(deep=True)
        self.revision += 1

    @gated("physical_agent.hardware.editor.EditSession.redo")
    def redo(self) -> None:
        if not self.can_redo:
            raise EditorError("nothing to redo")
        self._cursor += 1
        self.assembly = self._history[self._cursor].model_copy(deep=True)
        self.revision += 1

    def _reset_history(self) -> None:
        self._history = [self.assembly.model_copy(deep=True)]
        self._cursor = 0
        self._scene_asset_cache.clear()

    def _unique_id(self, stem: str) -> str:
        existing = {item.instance_id for item in self.assembly.instances}
        self._counter += 1
        candidate = f"{stem}_{self._counter}"
        while candidate in existing:
            self._counter += 1
            candidate = f"{stem}_{self._counter}"
        return candidate

    # -- mutations -------------------------------------------------------- #

    @gated("physical_agent.hardware.editor.EditSession.replace_assembly")
    def replace_assembly(self, assembly: Assembly) -> None:
        """Replace the design with an already-validated assembly, undoably."""

        if assembly.instances:
            assembly.solve()
        self.assembly = assembly.model_copy(deep=True)
        self._touch()

    @gated("physical_agent.hardware.editor.EditSession.add")
    def add(
        self,
        builder: str,
        parameters: dict[str, Any] | None = None,
        *,
        instance_id: str | None = None,
        position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> str:
        part = make_part(builder, parameters or {})
        return self.add_imported(
            part,
            instance_id=instance_id,
            position_m=position_m,
            rotation_deg=rotation_deg,
            id_stem=builder,
        )

    @gated("physical_agent.hardware.editor.EditSession.rebuild_instance")
    def rebuild_instance(
        self, instance_id: str, parameters: dict[str, Any]
    ) -> dict[str, Any]:
        """Rebuild one placed part from new builder parameters, in place.

        The instance keeps its id, its placement and its mates: a 300 mm
        extrusion retyped to 250 mm is the same member of the design, not a new
        one. Mates are re-solved rather than dropped, so a shorter member pulls
        whatever hangs off it along with it — and if a port the new geometry no
        longer has was mated, that surfaces as an error instead of a silently
        detached part.
        """

        instance = self._instance(instance_id)
        builder = instance.part.parameters.get("builder")
        if not builder:
            raise EditorError(
                f"{instance_id!r} was imported rather than built from the "
                "catalogue, so it has no parameters to change"
            )
        merged = {
            key: value
            for key, value in instance.part.parameters.items()
            if key != "builder"
        }
        merged.update(parameters)
        known = {
            spec.name
            for spec in next(
                (s.parameters for s in builder_specs() if s.builder == builder),
                [],
            )
        }
        cleaned = {k: v for k, v in merged.items() if k in known}
        part = make_part(builder, cleaned)

        needed = {
            mate.child_port for mate in self.assembly.mates
            if mate.child == instance_id
        } | {
            mate.parent_port for mate in self.assembly.mates
            if mate.parent == instance_id
        }
        available = {port.id for port in part.ports}
        missing = sorted(needed - available)
        if missing:
            raise EditorError(
                f"the rebuilt {builder!r} has no port {missing[0]!r}, which is "
                "mated; change the mate before changing this parameter"
            )

        instance.part = part
        try:
            self.assembly.solve()
        except ValueError as exc:
            raise EditorError(f"rebuild left the design unsolvable: {exc}") from exc
        self._touch()
        return {
            "instance_id": instance_id,
            "builder": builder,
            "parameters": cleaned,
            "part_id": part.id,
        }

    @gated("physical_agent.hardware.editor.EditSession.add_imported")
    def add_imported(
        self,
        part: CatalogPart,
        *,
        instance_id: str | None = None,
        position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        id_stem: str | None = None,
    ) -> str:
        """Place an already-built catalogue part (including STEP imports)."""

        stem = id_stem or part.id
        name = instance_id or self._unique_id(stem)
        if any(item.instance_id == name for item in self.assembly.instances):
            raise EditorError(f"instance {name!r} already exists")
        self.assembly.add(
            name,
            part,
            world_transform=Transform(
                position_m=tuple(float(v) for v in position_m),
                rotation_euler_xyz_rad=tuple(
                    math.radians(float(v)) for v in rotation_deg
                ),
            ),
        )
        self._touch()
        return name

    #: Suffixes ``import_geometry`` knows how to read.
    GEOMETRY_SUFFIXES = IMPORTABLE_CAD_EXTENSIONS

    @gated("physical_agent.hardware.editor.EditSession.import_geometry")
    def import_geometry(
        self,
        path: str,
        *,
        instance_id: str | None = None,
        part_id: str | None = None,
        position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        units: str = "mm",
        material: str = "PLA",
    ) -> str:
        """Place geometry from a file, choosing the reader by its suffix.

        STEP arrives as a B-rep with exact surfaces; STL arrives as a triangle
        soup that may not even be closed; DXF arrives as a millimetre XY
        profile that is padded into a thin custom part. Each records which it
        was, because the three support very different claims.
        """

        import pathlib

        suffix = pathlib.Path(path).suffix.lower()
        try:
            if suffix == ".stl":
                from .stl_import import import_stl_part

                part = import_stl_part(
                    path, part_id=part_id, units=units, material=material
                )
            elif suffix in {".step", ".stp"}:
                from .cad_import import import_step_part

                part = import_step_part(path, part_id=part_id)
            elif suffix == ".dxf":
                from .dxf_import import import_dxf_part

                part = import_dxf_part(
                    path, part_id=part_id, material=material
                )
            else:
                raise EditorError(
                    f"cannot import {suffix or 'a file with no suffix'!r}; "
                    f"expected one of {', '.join(self.GEOMETRY_SUFFIXES)}"
                )
        except EditorError:
            raise
        except FileNotFoundError as exc:
            raise EditorError(str(exc)) from exc
        except ValueError as exc:
            raise EditorError(str(exc)) from exc
        except Exception as exc:
            # CadBackendUnavailable and kernel errors surface as editor messages.
            raise EditorError(str(exc)) from exc
        return self.add_imported(
            part,
            instance_id=instance_id,
            position_m=position_m,
            rotation_deg=rotation_deg,
        )

    @gated("physical_agent.hardware.editor.EditSession.import_step")
    def import_step(
        self,
        path: str,
        *,
        instance_id: str | None = None,
        part_id: str | None = None,
        position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> str:
        """Load a STEP file through the CadQuery CAD backend and place it."""

        return self.import_geometry(
            path,
            instance_id=instance_id,
            part_id=part_id,
            position_m=position_m,
            rotation_deg=rotation_deg,
        )

    @gated("physical_agent.hardware.editor.EditSession.place")
    def place(
        self,
        instance_id: str,
        *,
        position_m: tuple[float, float, float] | None = None,
        rotation_deg: tuple[float, float, float] | None = None,
    ) -> None:
        instance = self._instance(instance_id)
        current = instance.world_transform or Transform()
        instance.world_transform = Transform(
            position_m=(
                tuple(float(v) for v in position_m)
                if position_m is not None
                else current.position_m
            ),
            rotation_euler_xyz_rad=(
                tuple(math.radians(float(v)) for v in rotation_deg)
                if rotation_deg is not None
                else current.rotation_euler_xyz_rad
            ),
        )
        # A placed part is no longer driven by a mate.
        self.assembly.mates = [
            item for item in self.assembly.mates if item.child != instance_id
        ]
        self._touch()

    @gated("physical_agent.hardware.editor.EditSession.mate")
    def mate(
        self,
        child: str,
        child_port: str,
        parent: str,
        parent_port: str,
        *,
        offset_m: float = 0.0,
        roll_deg: float = 0.0,
        slide_m: tuple[float, float] = (0.0, 0.0),
        joint: str = "fixed",
        joint_axis: str = "z",
        limits: tuple[float, float] = (0.0, 0.0),
        role: str = "tree",
    ) -> None:
        if child == parent:
            raise EditorError("a part cannot be mated to itself")
        child_instance = self._instance(child)
        self._instance(parent)
        try:
            child_instance.part.port(child_port)
            self._instance(parent).part.port(parent_port)
        except KeyError as exc:
            raise EditorError(str(exc)) from exc

        if role not in {"tree", "closure"}:
            raise EditorError(
                f"unknown mate role {role!r}; expected tree or closure"
            )
        if role == "tree":
            self.assembly.mates = [
                item
                for item in self.assembly.mates
                if not (item.child == child and item.role == "tree")
            ]
            child_instance.world_transform = None
        if joint not in {"fixed", "prismatic", "revolute"}:
            raise EditorError(
                f"unknown joint {joint!r}; expected fixed, prismatic, or "
                "revolute"
            )
        if joint != "fixed" and limits[0] == limits[1]:
            raise EditorError(
                f"a {joint} joint needs travel limits; (0, 0) is a fixed mate"
            )
        try:
            self.assembly.mate(
                child, child_port, parent, parent_port,
                offset_m=float(offset_m),
                roll_rad=math.radians(float(roll_deg)),
                slide_m=(float(slide_m[0]), float(slide_m[1])),
                joint=joint,  # type: ignore[arg-type]
                joint_axis=joint_axis,  # type: ignore[arg-type]
                limits=(float(limits[0]), float(limits[1])),
                # A new joint rests at neutral, not against its lower stop.
                # Starting at the limit put every fresh mechanism in its most
                # extreme configuration, so a carriage with +/-90 mm of travel
                # appeared already driven hard into one end -- which reads as a
                # collision in any check run straight after the mate, and is
                # not what anyone means by "I have just added this joint".
                pose=_neutral_pose(joint, limits),
                role=role,  # type: ignore[arg-type]
            )
        except ValueError as exc:
            if role == "tree":
                child_instance.world_transform = Transform()
            raise EditorError(str(exc)) from exc
        try:
            self.assembly.solve()
        except ValueError as exc:
            # Roll back rather than leaving the design unsolvable.
            self.assembly.mates = [
                item
                for item in self.assembly.mates
                if not (
                    item.child == child
                    and item.parent == parent
                    and item.child_port == child_port
                    and item.parent_port == parent_port
                    and item.role == role
                )
            ]
            if role == "tree":
                child_instance.world_transform = Transform()
            raise EditorError(f"that mate cannot be solved: {exc}") from exc
        self._touch()

    @gated("physical_agent.hardware.editor.EditSession.unmate")
    def unmate(self, instance_id: str) -> None:
        instance = self._instance(instance_id)
        placements = self.assembly.solve()
        self.assembly.mates = [
            item for item in self.assembly.mates if item.child != instance_id
        ]
        instance.world_transform = placements[instance_id]
        self._touch()

    # ---------------------------------------------------------------- #
    # generated test environment
    # ---------------------------------------------------------------- #

    @gated("physical_agent.hardware.editor.EditSession.set_environment")
    def set_environment(self, kind: str | None, *, seed: int = 0,
                        difficulty: float = 0.5,
                        extent_m: float | None = None) -> dict[str, Any]:
        """Put a generated world into the scene, or take it out again.

        The terrain enters as ordinary instances with ``category="environment"``
        and a display mesh, so it goes through the renderer, the scene manifest
        and the asset cache that already exist. Nothing about drawing ground
        needed to be special — the only thing that had been missing was anyone
        putting a world into a document.

        Environment instances are replaced wholesale rather than added to. Two
        worlds in one scene is two ground surfaces, and the machine stands on
        whichever the solver reaches first.
        """

        from .world import generate_world, world_display_summary, world_instances

        existing = [item.instance_id for item in self.assembly.instances
                    if getattr(item.part, "category", "") == "environment"]
        for instance_id in existing:
            self.assembly.instances = [
                item for item in self.assembly.instances
                if item.instance_id != instance_id]
            self.assembly.mates = [
                item for item in self.assembly.mates
                if item.child != instance_id and item.parent != instance_id]

        if not kind:
            self._touch()
            return {"schema": "franklin.editor.environment.v1",
                    "kind": None, "removed": len(existing),
                    "removed_ids": existing, "manifest": [],
                    "revision": self.revision,
                    "detail": "environment cleared; the scene is back on the "
                              "default plane"}

        world = generate_world(kind, seed=seed, difficulty=difficulty,
                               extent_m=extent_m)
        added = world_instances(world)
        self.assembly.instances.extend(added)
        self._touch()
        return {
            "schema": "franklin.editor.environment.v1",
            "kind": world.kind, "seed": world.seed,
            "difficulty": world.difficulty,
            "world": world.summary(),
            "notes": world.notes,
            "spawn_m": list(world.spawn_m),
            "heading_rad": world.heading_rad,
            "instances": [item.instance_id for item in added],
            "removed": len(existing),
            "removed_ids": existing,
            # The manifest entries for exactly what changed, so the browser can
            # splice rather than reload. Returned from the mutating call
            # because that call already knows which instances it touched, and a
            # second request would have to be told again.
            "manifest": self.scene_manifest(
                only={item.instance_id for item in added})["instances"],
            "revision": self.revision,
            "display": world_display_summary(world),
            "detail": (f"{world.kind}#{world.seed} placed as "
                       f"{len(added)} environment instance(s)"),
        }

    @gated("physical_agent.hardware.editor.EditSession.remove")
    def remove(self, instance_id: str) -> None:
        self._instance(instance_id)
        dependants = [
            item.child
            for item in self.assembly.mates
            if item.parent == instance_id
        ]
        if dependants:
            # Free the children instead of orphaning them.
            placements = self.assembly.solve()
            for child in dependants:
                self._instance(child).world_transform = placements[child]
            self.assembly.mates = [
                item
                for item in self.assembly.mates
                if item.parent != instance_id
            ]
        self.assembly.mates = [
            item for item in self.assembly.mates if item.child != instance_id
        ]
        self.assembly.instances = [
            item
            for item in self.assembly.instances
            if item.instance_id != instance_id
        ]
        self._touch()

    @gated("physical_agent.hardware.editor.EditSession.duplicate")
    def duplicate(self, instance_id: str) -> str:
        source = self._instance(instance_id)
        placements = self.assembly.solve()
        origin = placements[instance_id]
        name = self._unique_id(source.part.id)
        self.assembly.add(
            name,
            source.part.model_copy(deep=True),
            world_transform=Transform(
                position_m=(
                    origin.position_m[0] + 0.05,
                    origin.position_m[1],
                    origin.position_m[2],
                ),
                rotation_euler_xyz_rad=origin.rotation_euler_xyz_rad,
            ),
        )
        self._touch()
        return name

    @gated("physical_agent.hardware.editor.EditSession.rename")
    def rename(self, name: str) -> None:
        self.assembly.name = name or self.assembly.name
        self._touch()

    @gated("physical_agent.hardware.editor.EditSession.clear")
    def clear(self) -> None:
        self.assembly.instances = []
        self.assembly.mates = []
        self.assembly.constraint_records = []
        self._touch()

    @gated("physical_agent.hardware.editor.EditSession.add_subassembly")
    def add_subassembly(
        self,
        path: str,
        *,
        instance_id: str | None = None,
        module_id: str | None = None,
        position_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        rotation_deg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        keep_nested: bool = True,
    ) -> str:
        """Promote a saved design document and place it as one module."""

        from .subassembly import promote_document, rebase_nested_to_local

        try:
            part, _manifest, document = promote_document(
                path, module_id=module_id
            )
        except (OSError, ValueError, KeyError) as exc:
            raise EditorError(str(exc)) from exc
        name = self.add_imported(
            part,
            instance_id=instance_id,
            position_m=position_m,
            rotation_deg=rotation_deg,
            id_stem=part.id,
        )
        if keep_nested:
            self._instance(name).nested_assembly = rebase_nested_to_local(
                document.assembly
            )
            # add_imported already touched; refresh snapshot with nested payload.
            self._history[self._cursor] = self.assembly.model_copy(deep=True)
        return name

    @gated("physical_agent.hardware.editor.EditSession.enter_subassembly")
    def enter_subassembly(self, instance_id: str) -> dict[str, Any]:
        """Switch the live editor to a nested module's internals."""

        instance = self._instance(instance_id)
        if instance.nested_assembly is None:
            raise EditorError(
                f"instance {instance_id!r} has no live nested_assembly; "
                "re-add the subassembly with keep_nested or open its source "
                "document"
            )
        self._nest_stack.append(
            (instance_id, self.assembly.model_copy(deep=True))
        )
        self.assembly = instance.nested_assembly.model_copy(deep=True)
        self._reset_history()
        self.revision += 1
        return {
            "ok": True,
            "editing": instance_id,
            "nest_depth": len(self._nest_stack),
            "instance_count": len(self.assembly.instances),
        }

    @gated("physical_agent.hardware.editor.EditSession.exit_subassembly")
    def exit_subassembly(self) -> dict[str, Any]:
        """Write nested edits back into the host and restore it."""

        from .subassembly import (
            rebase_nested_to_local,
            refresh_envelope_from_nested,
        )

        if not self._nest_stack:
            raise EditorError("not inside a nested subassembly")
        instance_id, host = self._nest_stack.pop()
        nested = rebase_nested_to_local(self.assembly)
        target = None
        for item in host.instances:
            if item.instance_id == instance_id:
                item.nested_assembly = nested
                refresh_envelope_from_nested(item)
                target = item
                break
        if target is None:
            raise EditorError(
                f"host no longer has instance {instance_id!r} to receive "
                "nested edits"
            )
        self.assembly = host
        self._reset_history()
        self.revision += 1
        return {
            "ok": True,
            "restored": instance_id,
            "nest_depth": len(self._nest_stack),
            "envelope_m": target.part.parameters.get("envelope_m"),
        }

    @property
    def nest_depth(self) -> int:
        return len(self._nest_stack)

    @gated("physical_agent.hardware.editor.EditSession.flatten")
    def flatten(self) -> dict[str, Any]:
        """Return a flattened view report without mutating the editor."""

        from .subassembly import flatten_assembly

        report = flatten_assembly(self.assembly)
        return report.as_dict()

    @gated("physical_agent.hardware.editor.EditSession.solve_closures")
    def solve_closures(
        self,
        *,
        driven: dict[str, float] | None = None,
        free_joints: list[str] | None = None,
        iterations: int = 40,
        tolerance_m: float = 1e-5,
    ) -> dict[str, Any]:
        """Close loop mates by adjusting free tree joints."""

        from .loop_closure import solve_closures

        try:
            report = solve_closures(
                self.assembly,
                driven=driven,
                free_joints=free_joints,
                iterations=iterations,
                tolerance_m=tolerance_m,
                write_poses=True,
            )
        except ValueError as exc:
            raise EditorError(str(exc)) from exc
        if report.passed:
            self._touch()
        return report.as_dict()

    @gated("physical_agent.hardware.editor.EditSession.add_constraint")
    def add_constraint(
        self,
        kind: str,
        a: str,
        *,
        b: str | None = None,
        value_m: float | None = None,
        tolerance_m: float = 1e-4,
        constraint_id: str | None = None,
        solve: bool = True,
    ) -> dict[str, Any]:
        """Record a geometric constraint and optionally solve it now."""

        from .constraints import (
            Constraint,
            get_constraint_set,
            set_constraint_set,
            solve_constraints,
        )

        self._instance(a)
        if b is not None:
            self._instance(b)
        constraint_set = get_constraint_set(self.assembly)
        cid = constraint_id or self._unique_id(f"c_{kind}")
        try:
            constraint = Constraint(
                id=cid,
                kind=kind,  # type: ignore[arg-type]
                a=a,
                b=b,
                value_m=value_m,
                tolerance_m=tolerance_m,
            )
        except Exception as exc:
            raise EditorError(str(exc)) from exc
        constraint_set.add(constraint)
        set_constraint_set(self.assembly, constraint_set)
        report = None
        if solve:
            report = solve_constraints(
                self.assembly, constraint_set.constraints
            )
        self._touch()
        return {
            "ok": True,
            "constraint": constraint.as_dict(),
            "report": None if report is None else report.as_dict(),
        }

    @gated("physical_agent.hardware.editor.EditSession.solve_all_constraints")
    def solve_all_constraints(self, *, iterations: int = 8) -> dict[str, Any]:
        from .constraints import (
            get_constraint_set,
            set_constraint_set,
            solve_constraints,
        )

        constraint_set = get_constraint_set(self.assembly)
        report = solve_constraints(
            self.assembly,
            constraint_set.constraints,
            iterations=iterations,
        )
        set_constraint_set(self.assembly, constraint_set)
        self._touch()
        return report.as_dict()

    def list_constraints(self) -> list[dict[str, Any]]:
        from .constraints import get_constraint_set

        return get_constraint_set(self.assembly).as_dict()["constraints"]

    @gated("physical_agent.hardware.editor.EditSession.remove_constraint")
    def remove_constraint(self, constraint_id: str) -> None:
        from .constraints import get_constraint_set, set_constraint_set

        constraint_set = get_constraint_set(self.assembly)
        before = len(constraint_set.constraints)
        constraint_set.remove(constraint_id)
        if len(constraint_set.constraints) == before:
            raise EditorError(f"unknown constraint {constraint_id!r}")
        set_constraint_set(self.assembly, constraint_set)
        self._touch()

    # -- reads -------------------------------------------------------------- #

    def _instance(self, instance_id: str):
        try:
            return self.assembly.instance(instance_id)
        except KeyError as exc:
            raise EditorError(str(exc)) from exc

    @gated("physical_agent.hardware.editor.EditSession.scene")
    def scene(self) -> dict[str, Any]:
        """Tessellated scene plus per-instance metadata for picking."""

        if not self.assembly.instances:
            return {
                "revision": self.revision,
                "asset_epoch": self.asset_epoch,
                "name": self.assembly.name,
                "can_undo": self.can_undo,
                "can_redo": self.can_redo,
                "empty": True,
                "instances": [],
                "display_fidelity": "empty",
                "bounds_m": {
                    "minimum": [-0.2, -0.2, 0.0], "maximum": [0.2, 0.2, 0.2]
                },
            }

        placements = self.assembly.solve()
        mated = {item.child: item for item in self.assembly.mates}
        instances = []
        display_count = 0
        proxy_count = 0
        for instance in self.assembly.instances:
            world = placements[instance.instance_id]
            solids = []
            low = [float("inf")] * 3
            high = [float("-inf")] * 3
            display = instance.part.display_mesh
            using_display = display is not None and bool(display.triangles)
            if using_display:
                # Paint in the part frame, then lift into world — so multi-material
                # catalogue colours (caps, shaft, stack) survive BREP upgrade.
                for chunk in _paint_display_mesh(
                    display,
                    list(instance.part.solids),
                    fallback_color="#7EB6FF",
                    fallback_material=instance.part.material,
                ):
                    local = Mesh(
                        vertices=chunk["vertices"],
                        triangles=chunk["triangles"],
                        normals=chunk.get("normals") or [],
                    )
                    mesh = local.transformed(world)
                    solids.append(
                        {
                            "color_hex": chunk["color_hex"],
                            "material": chunk["material"],
                            "vertices": mesh.vertices,
                            "normals": mesh.normals,
                            "triangles": mesh.triangles,
                        }
                    )
                mesh_low, mesh_high = display.transformed(world).bounds()
                low = [min(a, b) for a, b in zip(low, mesh_low, strict=True)]
                high = [max(a, b) for a, b in zip(high, mesh_high, strict=True)]
                display_count += 1
            else:
                proxy_count += 1
                for solid in instance.part.solids:
                    mesh = solid.mesh().transformed(world)
                    if not mesh.triangles:
                        continue
                    solids.append(
                        {
                            "color_hex": solid.color_hex,
                            "material": solid.material,
                            "vertices": mesh.vertices,
                            "normals": mesh.normals,
                            "triangles": mesh.triangles,
                        }
                    )
                    mesh_low, mesh_high = mesh.bounds()
                    low = [min(a, b) for a, b in zip(low, mesh_low, strict=True)]
                    high = [max(a, b) for a, b in zip(high, mesh_high, strict=True)]
            # Geometry-missing parts (payload / wiring allowances) have no
            # triangles — keep a finite degenerate AABB at the instance origin
            # so browser JSON.parse never sees Infinity.
            if not all(math.isfinite(v) for v in (*low, *high)):
                pos = [float(v) for v in world.position_m]
                low = list(pos)
                high = list(pos)
            link = mated.get(instance.instance_id)
            display_status = instance.part.parameters.get("display_status")
            if display_status is None:
                display_status = "tessellated" if using_display else "aabb"
            instances.append(
                {
                    "instance_id": instance.instance_id,
                    "part_id": instance.part.id,
                    "part_name": instance.part.name,
                    "category": instance.part.category,
                    "standard": instance.part.standard,
                    "material": instance.part.material,
                    "curve_color": (
                        instance.part.solids[0].color_hex
                        if instance.part.solids
                        else "#7EB6FF"
                    ),
                    "order_as": str(
                        instance.part.parameters.get("order_as", "") or ""
                    ),
                    "designation": str(
                        instance.part.parameters.get("designation", "") or ""
                    ),
                    "position_m": list(world.position_m),
                    "rotation_deg": [
                        round(math.degrees(value), 3)
                        for value in world.rotation_euler_xyz_rad
                    ],
                    "ports": [
                        {
                            "id": item.id,
                            "kind": item.kind,
                            "designation": item.designation,
                            "origin_m": list(
                                world.compose(item.transform).position_m
                            ),
                            "z_axis": [
                                float(v)
                                for v in world.compose(item.transform).matrix[:3, 2]
                            ],
                        }
                        for item in instance.part.ports
                    ],
                    # The builder and its arguments, so the inspector can offer
                    # the same inputs the palette did and rebuild in place.
                    "builder": instance.part.parameters.get("builder"),
                    "parameters": {
                        key: value
                        for key, value in instance.part.parameters.items()
                        if key != "builder"
                        and isinstance(value, (int, float, str, bool))
                    },
                    "mated_to": None if link is None else
                    f"{link.parent}.{link.parent_port}",
                    "parent_instance_id": None if link is None else link.parent,
                    "bounds_m": {"minimum": low, "maximum": high},
                    "display_status": display_status,
                    "display_source": (
                        "display_mesh" if using_display else "collision_proxy"
                    ),
                    "solids": solids,
                }
            )

        if display_count and proxy_count:
            fidelity = "mixed"
        elif display_count:
            fidelity = "display_mesh"
        elif proxy_count:
            fidelity = "collision_proxy"
        else:
            fidelity = "empty"

        mesh_low, mesh_high = self.assembly.mesh().bounds()
        return {
            "revision": self.revision,
            "asset_epoch": self.asset_epoch,
            "name": self.assembly.name,
            "can_undo": self.can_undo,
            "can_redo": self.can_redo,
            "empty": False,
            "instances": instances,
            "display_fidelity": fidelity,
            "cable_polylines": self._cable_polylines(placements),
            "display_mesh_count": display_count,
            "collision_proxy_count": proxy_count,
            "bounds_m": {"minimum": list(mesh_low), "maximum": list(mesh_high)},
        }

    def _cable_polylines(self, placements: dict[str, Transform]) -> list[dict[str, Any]]:
        from .routing import get_routes

        return [
            {
                "id": route.id,
                "outside_diameter_m": route.outside_diameter_m,
                "points_m": [
                    placements[point.instance_id].compose(
                        Transform(position_m=point.position_m)
                    ).position_m
                    for point in route.waypoints
                ],
            }
            for route in get_routes(self.assembly)
            if all(point.instance_id in placements for point in route.waypoints)
        ]

    @gated("physical_agent.hardware.editor.EditSession.scene_manifest")
    def scene_manifest(self, *, only: set[str] | None = None) -> dict[str, Any]:
        """Return a cheap proxy scene manifest for progressive mesh loading.

        Unlike :meth:`scene`, this method never walks a display BREP. It emits
        collision-proxy solids immediately; the browser can draw those while
        requesting high-fidelity per-instance binary assets in parallel.

        ``only`` restricts the walk to named instances. Changing the generated
        environment changes exactly one instance, and rebuilding the manifest
        for all seventy-six to deliver it costs 25 MB and three seconds — which
        is the difference between a difficulty slider that responds and one
        that appears to have hung.
        """

        if not self.assembly.instances:
            return {
                "revision": self.revision,
                "asset_epoch": self.asset_epoch,
                "name": self.assembly.name,
                "can_undo": self.can_undo,
                "can_redo": self.can_redo,
                "empty": True,
                "instances": [],
                "display_fidelity": "empty",
                "bounds_m": {
                    "minimum": [-0.2, -0.2, 0.0],
                    "maximum": [0.2, 0.2, 0.2],
                },
            }
        placements = self.assembly.solve()
        mated = {item.child: item for item in self.assembly.mates}
        instances: list[dict[str, Any]] = []
        pending = 0
        low_all = [float("inf")] * 3
        high_all = [float("-inf")] * 3
        for instance in self.assembly.instances:
            if only is not None and instance.instance_id not in only:
                continue
            world = placements[instance.instance_id]
            proxy_solids: list[dict[str, Any]] = []
            low = [float("inf")] * 3
            high = [float("-inf")] * 3
            for solid in instance.part.solids:
                mesh = solid.mesh().transformed(world)
                if not mesh.triangles:
                    continue
                proxy_solids.append(
                    {
                        "color_hex": solid.color_hex,
                        "material": solid.material,
                        "vertices": mesh.vertices,
                        "normals": mesh.normals,
                        "triangles": mesh.triangles,
                    }
                )
                mesh_low, mesh_high = mesh.bounds()
                low = [min(a, b) for a, b in zip(low, mesh_low, strict=True)]
                high = [max(a, b) for a, b in zip(high, mesh_high, strict=True)]
            if not all(math.isfinite(value) for value in (*low, *high)):
                low = list(world.position_m)
                high = list(world.position_m)
            low_all = [min(a, b) for a, b in zip(low_all, low, strict=True)]
            high_all = [max(a, b) for a, b in zip(high_all, high, strict=True)]
            link = mated.get(instance.instance_id)
            has_display = bool(
                instance.part.display_mesh is not None
                and instance.part.display_mesh.triangles
            )
            recipe = instance.part.parameters.get("loft_recipe")
            curve_surface = None
            if isinstance(recipe, dict) and len(recipe.get("sections") or []) >= 2:
                curve_surface = {
                    "axis": recipe.get("axis") or "z",
                    "sections": list(recipe["sections"]),
                    "render_mode": "analytic_elliptic_loft",
                    "source": "kernel_features.loft_body",
                }
            # The cached BREP remains the default visual fallback. The
            # procedural curve shader can opt in later, but must not suppress a
            # correct display mesh on a browser whose GLSL path is imperfect.
            asset_pending = has_display
            pending += int(asset_pending)
            instances.append(
                {
                    "instance_id": instance.instance_id,
                    "part_id": instance.part.id,
                    "part_name": instance.part.name,
                    "category": instance.part.category,
                    "standard": instance.part.standard,
                    "material": instance.part.material,
                    "curve_color": (
                        instance.part.solids[0].color_hex
                        if instance.part.solids
                        else "#7EB6FF"
                    ),
                    "order_as": str(instance.part.parameters.get("order_as", "") or ""),
                    "designation": str(instance.part.parameters.get("designation", "") or ""),
                    "position_m": list(world.position_m),
                    "rotation_deg": [
                        round(math.degrees(value), 3)
                        for value in world.rotation_euler_xyz_rad
                    ],
                    "ports": [
                        {
                            "id": port.id,
                            "kind": port.kind,
                            "designation": port.designation,
                            "origin_m": list(world.compose(port.transform).position_m),
                            "z_axis": [
                                float(value)
                                for value in world.compose(port.transform).matrix[:3, 2]
                            ],
                        }
                        for port in instance.part.ports
                    ],
                    "builder": instance.part.parameters.get("builder"),
                    "parameters": {
                        key: value
                        for key, value in instance.part.parameters.items()
                        if key != "builder" and isinstance(value, (int, float, str, bool))
                    },
                    "mated_to": (
                        None if link is None else f"{link.parent}.{link.parent_port}"
                    ),
                    "parent_instance_id": None if link is None else link.parent,
                    "bounds_m": {"minimum": low, "maximum": high},
                    "display_status": instance.part.parameters.get(
                        "display_status", "display_mesh" if has_display else "aabb"
                    ),
                    "display_source": (
                        "curve_surface" if curve_surface is not None
                        else "binary_asset" if has_display else "collision_proxy"
                    ),
                    "asset_pending": asset_pending,
                    "curve_surface": curve_surface,
                    "solids": proxy_solids,
                }
            )
        if not all(math.isfinite(value) for value in (*low_all, *high_all)):
            low_all = [0.0, 0.0, 0.0]
            high_all = [0.0, 0.0, 0.0]
        return {
            "revision": self.revision,
            "asset_epoch": self.asset_epoch,
            "name": self.assembly.name,
            "can_undo": self.can_undo,
            "can_redo": self.can_redo,
            "empty": False,
            "instances": instances,
            "display_fidelity": "progressive" if pending else "collision_proxy",
            "cable_polylines": self._cable_polylines(placements),
            "display_mesh_count": pending,
            "collision_proxy_count": len(instances),
            "bounds_m": {"minimum": low_all, "maximum": high_all},
        }

    @gated("physical_agent.hardware.editor.EditSession.scene_asset")
    def scene_asset(self, instance_id: str) -> dict[str, Any]:
        """Build one high-fidelity scene asset for progressive browser loading."""

        instance = self.assembly.instance(instance_id)
        world = self.assembly.solve()[instance_id]
        display = instance.part.display_mesh
        solids: list[dict[str, Any]] = []
        if display is not None and display.triangles:
            for chunk in _paint_display_mesh(
                display,
                list(instance.part.solids),
                fallback_color="#7EB6FF",
                fallback_material=instance.part.material,
            ):
                mesh = Mesh(
                    vertices=chunk["vertices"],
                    triangles=chunk["triangles"],
                    normals=chunk.get("normals") or [],
                ).transformed(world)
                solids.append(
                    {
                        "color_hex": chunk["color_hex"],
                        "material": chunk["material"],
                        "vertices": mesh.vertices,
                        "normals": mesh.normals,
                        "triangles": mesh.triangles,
                    }
                )
        else:
            for solid in instance.part.solids:
                mesh = solid.mesh().transformed(world)
                solids.append(
                    {
                        "color_hex": solid.color_hex,
                        "material": solid.material,
                        "vertices": mesh.vertices,
                        "normals": mesh.normals,
                        "triangles": mesh.triangles,
                    }
                )
        return {
            "instance_id": instance_id,
            "revision": self.revision,
            "asset_epoch": self.asset_epoch,
            "display_source": "display_mesh" if display is not None else "collision_proxy",
            "solids": solids,
        }

    def report(self) -> dict[str, Any]:
        """Design rules and build plan for the current state.

        Interference + build-access planning takes minutes on 100-part assemblies, and
        Studio asks for it after every refresh (and again inside validation-summary).
        Cache the result for exactly this assembly object at this revision: every edit,
        undo, redo, load or import either bumps ``revision`` or replaces ``assembly``,
        so a hit can never describe a different design. The cache holds a strong
        reference to the assembly, so ``is`` cannot match a recycled object. A lock makes
        a concurrent request for the same state wait for the first instead of recomputing.
        """

        lock = self.__dict__.get("_report_lock")
        if lock is None:
            import threading

            lock = self.__dict__.setdefault("_report_lock", threading.Lock())
        with lock:
            cached = self.__dict__.get("_report_cache")
            if cached is not None and cached[0] is self.assembly and cached[1] == self.revision:
                return cached[2]
            assembly, revision = self.assembly, self.revision
            result = self._compute_report()
            self.__dict__["_report_cache"] = (assembly, revision, result)
            return result

    def _compute_report(self) -> dict[str, Any]:
        if not self.assembly.instances:
            return {"empty": True, "revision": self.revision}
        rules = analyse(self.assembly)
        plan = plan_build(self.assembly)
        worst = max(
            (item["deflection_m"] for item in rules["deflection"]["findings"]),
            default=0.0,
        )
        return {
            "empty": False,
            "revision": self.revision,
            "asset_epoch": self.asset_epoch,
            "passed": rules["passed"] and plan.passed,
            "interference": {
                "passed": rules["interference"]["passed"],
                "failing": [
                    f"{item['instance_a']} / {item['instance_b']}"
                    for item in rules["interference"]["findings"]
                    if not item["passed"]
                ],
                "checked_pairs": rules["interference"]["checked_pairs"],
            },
            "stability": {
                "passed": rules["stability"]["passed"],
                "margin_m": rules["stability"]["margin_m"],
                "tipping_angle_deg": rules["stability"]["tipping_angle_deg"],
                "detail": rules["stability"]["detail"],
            },
            "deflection": {
                "passed": rules["deflection"]["passed"],
                "worst_m": worst,
                "limit_ratio": rules["deflection"]["limit_ratio"],
            },
            "access": {
                "passed": plan.passed,
                "blocked": [item.instance_id for item in plan.blocked],
                "checked": len(plan.access_findings),
            },
            "mass_kg": rules["stability"]["mass_kg"],
            "parts": self.assembly.rollup(),
            "steps": [
                {"step": item.step, "title": item.title,
                 "instances": item.instances, "notes": item.notes}
                for item in plan.steps
            ],
        }


__all__ = [
    "BuilderSpec",
    "EditSession",
    "EditorError",
    "ParameterSpec",
    "builder_specs",
    "make_part",
]
