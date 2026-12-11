"""A standard-parts catalogue with real dimensions and mating ports.

Every entry is grounded in a published standard or a standard product family —
ISO 4762 socket head cap screws, DIN 934 hex nuts, 608/625 deep-groove bearings,
20x20 T-slot profile, MGN linear guides, NEMA 17 motor mounting. Those are
*specifications*, so they are asserted here with their nominal dimensions.

Vendor, price, stock, and product URLs remain absent by design: a standard tells
you what a part is, not who sells it or what it costs today. See
``hardware/bom.py`` for the same discipline applied to a whole machine.

Each part carries solids that look like the real thing (a screw has a head, a
socket, and a shank; an extrusion has T-slots and a centre bore) and ports that
say where it can attach to something else.
"""

from __future__ import annotations

import hashlib
import math
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .materials import (
    DENSITY_KG_M3,
    MATERIALS,
    MaterialProperties,
    density_provenance,
    material_density_kg_m3,
    resolve_material,
)
from .solids import Mesh, Solid, Transform, combine

#: Non-field ``__dict__`` key holding one part's last tessellated collision
#: proxy, paired with the fingerprint it was built from. Pydantic filters
#: non-field keys out of equality and serialisation, so nothing else sees it.
_COLLISION_MESH_CACHE = "_collision_mesh_cache"

Category = Literal[
    "structure",
    "fastener",
    "bearing",
    "linear_motion",
    "transmission",
    "actuation",
    "panel",
    "hardware",
    "printed",
    "imported",
    # Connectors and wiring: geometry and mating faces like any other part,
    # but sourced and checked against the electrical net rather than a fit.
    "electrical",
    # Generated ground the machine is tested ON, not built FROM. Its own
    # category because everything downstream asks "what is this part" to decide
    # what to do with it, and terrain must never reach a bill of materials, a
    # fabrication record or a shopping list — nobody buys a hillside.
    "environment",
    # Modelled here from a sketch and a feature tree, rather than instantiated
    # from a catalogue builder.
    "custom",
]

PortKind = Literal[
    "tslot",
    "clearance_hole",
    "tapped_hole",
    "bore",
    "shaft",
    "face",
    "bolt_pattern",
    # Electrical terminals. A machine is not assembled until it is also wired,
    # and the wire has to be as long as the geometry says.
    "power_in",
    "power_out",
    "signal_in",
    "signal_out",
    #: Declared cable egress from an actuator / cover (not a wired terminal).
    "cable_exit",
]

# Colours are display only; material is the engineering claim.
STEEL = "#9AA3AD"
BLACK_OXIDE = "#2C3136"
ALUMINIUM = "#B8C0C9"
BRASS = "#A8905C"
POLYMER = "#8F7A62"
RUBBER = "#24282C"
WOOD = "#9A7550"
BEARING_STEEL = "#868E96"
COPPER = "#B87333"
CARBON_FIBRE = "#252A2E"

#: ISO 4762 / DIN 912 socket head cap screw head geometry, in metres.
SOCKET_HEAD_CAP_SCREW: dict[str, dict[str, float]] = {
    # ISO 4762 M2: dk 3.8 mm, k 2.0 mm, s 1.5 mm. Small-airframe builds used to
    # patch this in at runtime, so their screws could not be rebuilt on reload
    # and came back as proxies that read as interference.
    "M2": {"shank": 0.002, "head_d": 0.0038, "head_h": 0.002, "socket": 0.0015},
    # ISO 4762 M2.5: dk 4.5 mm, k 2.5 mm, s 2.0 mm (SIYI gimbal mounting screws).
    "M2.5": {"shank": 0.0025, "head_d": 0.0045, "head_h": 0.0025, "socket": 0.0020},
    "M3": {"shank": 0.003, "head_d": 0.0055, "head_h": 0.003, "socket": 0.0025},
    "M4": {"shank": 0.004, "head_d": 0.0070, "head_h": 0.004, "socket": 0.0030},
    "M5": {"shank": 0.005, "head_d": 0.0085, "head_h": 0.005, "socket": 0.0040},
    "M6": {"shank": 0.006, "head_d": 0.0100, "head_h": 0.006, "socket": 0.0050},
    "M8": {"shank": 0.008, "head_d": 0.0130, "head_h": 0.008, "socket": 0.0060},
}

#: DIN 934 hex nut: width across flats and height, in metres.
HEX_NUT: dict[str, dict[str, float]] = {
    "M3": {"across_flats": 0.0055, "height": 0.0024},
    "M4": {"across_flats": 0.0070, "height": 0.0032},
    "M5": {"across_flats": 0.0080, "height": 0.0040},
    "M6": {"across_flats": 0.0100, "height": 0.0050},
    "M8": {"across_flats": 0.0130, "height": 0.0065},
}

#: Deep-groove ball bearings: bore, outside diameter, width, in metres.
BEARINGS: dict[str, dict[str, float]] = {
    "623-2RS": {"bore": 0.003, "outer": 0.010, "width": 0.004},
    "625-2RS": {"bore": 0.005, "outer": 0.016, "width": 0.005},
    "608-2RS": {"bore": 0.008, "outer": 0.022, "width": 0.007},
    "6001-2RS": {"bore": 0.012, "outer": 0.028, "width": 0.008},
    "6802-2RS": {"bore": 0.015, "outer": 0.024, "width": 0.005},
}

#: MGN linear guide family: rail width/height, carriage envelope, in metres.
LINEAR_GUIDES: dict[str, dict[str, float]] = {
    "MGN9": {
        "rail_w": 0.009,
        "rail_h": 0.0065,
        "car_w": 0.020,
        "car_l": 0.0386,
        "car_h": 0.010,
        "screw": 0.003,
    },
    "MGN12": {
        "rail_w": 0.012,
        "rail_h": 0.008,
        "car_w": 0.027,
        "car_l": 0.0454,
        "car_h": 0.013,
        "screw": 0.003,
    },
    "MGN15": {
        "rail_w": 0.015,
        "rail_h": 0.010,
        "car_w": 0.032,
        "car_l": 0.0550,
        "car_h": 0.016,
        "screw": 0.004,
    },
}

#: NEMA stepper frames: frame square, bolt circle, boss, shaft, in metres.
#: ``holding_nm`` is the frame's usual rated holding torque. It is what sizes a
#: drive, so it is carried with the geometry rather than left for the designer
#: to remember.
NEMA_FRAMES: dict[str, dict[str, float]] = {
    "NEMA11": {
        "frame": 0.0280,
        "bolt": 0.0230,
        "boss_d": 0.0220,
        "shaft_d": 0.0050,
        "shaft_l": 0.0180,
        "holding_nm": 0.06,
    },
    "NEMA14": {
        "frame": 0.0352,
        "bolt": 0.026,
        "boss_d": 0.022,
        "shaft_d": 0.005,
        "shaft_l": 0.020,
        "holding_nm": 0.14,
    },
    "NEMA17": {
        "frame": 0.0423,
        "bolt": 0.031,
        "boss_d": 0.022,
        "shaft_d": 0.005,
        "shaft_l": 0.024,
        "holding_nm": 0.45,
    },
    "NEMA23": {
        "frame": 0.0564,
        "bolt": 0.0472,
        "boss_d": 0.0381,
        "shaft_d": 0.00635,
        "shaft_l": 0.021,
        "holding_nm": 1.90,
    },
    "NEMA34": {
        "frame": 0.0860,
        "bolt": 0.0696,
        "boss_d": 0.0730,
        "shaft_d": 0.0140,
        "shaft_l": 0.0320,
        "holding_nm": 3.50,
    },
}

#: T-slot profile family: outside square and slot opening, in metres.
#: Rectangular multi-slot profiles (2040/2060/2080) use ``size`` as the short
#: face; PartSpec cut-length rows carry the long-face ``width`` for envelopes.
TSLOT_PROFILES: dict[str, dict[str, float]] = {
    "2020": {"size": 0.020, "slot": 0.0062, "bore": 0.0042, "wall": 0.002},
    "2040": {"size": 0.020, "slot": 0.0062, "bore": 0.0042, "wall": 0.002, "width": 0.040},
    "2060": {"size": 0.020, "slot": 0.0062, "bore": 0.0042, "wall": 0.002, "width": 0.060},
    "2080": {"size": 0.020, "slot": 0.0062, "bore": 0.0042, "wall": 0.002, "width": 0.080},
    "3030": {"size": 0.030, "slot": 0.0080, "bore": 0.0068, "wall": 0.0025},
    "4040": {"size": 0.040, "slot": 0.0080, "bore": 0.0068, "wall": 0.0025},
    "4080": {"size": 0.040, "slot": 0.0080, "bore": 0.0068, "wall": 0.0025, "width": 0.080},
    "6060": {"size": 0.060, "slot": 0.0080, "bore": 0.0100, "wall": 0.003},
}

#: ISO 7380 button head socket screw: head diameter and height, in metres.
BUTTON_HEAD_SCREW: dict[str, dict[str, float]] = {
    "M3": {"shank": 0.003, "head_d": 0.0057, "head_h": 0.00165, "socket": 0.0020},
    "M4": {"shank": 0.004, "head_d": 0.0076, "head_h": 0.00220, "socket": 0.0025},
    "M5": {"shank": 0.005, "head_d": 0.0095, "head_h": 0.00275, "socket": 0.0030},
    "M6": {"shank": 0.006, "head_d": 0.0105, "head_h": 0.00330, "socket": 0.0040},
    "M8": {"shank": 0.008, "head_d": 0.0140, "head_h": 0.00440, "socket": 0.0050},
}

#: ISO 10642 (DIN 7991) countersunk socket screw: 90 degree head.
COUNTERSUNK_SCREW: dict[str, dict[str, float]] = {
    "M3": {"shank": 0.003, "head_d": 0.00672, "head_h": 0.00186, "socket": 0.0020},
    "M4": {"shank": 0.004, "head_d": 0.00896, "head_h": 0.00248, "socket": 0.0025},
    "M5": {"shank": 0.005, "head_d": 0.01120, "head_h": 0.00310, "socket": 0.0030},
    "M6": {"shank": 0.006, "head_d": 0.01344, "head_h": 0.00372, "socket": 0.0040},
    "M8": {"shank": 0.008, "head_d": 0.01792, "head_h": 0.00465, "socket": 0.0050},
}

#: DIN 985 nyloc nut overall height. Across-flats follows DIN 934.
NYLOC_NUT_HEIGHT: dict[str, float] = {
    "M3": 0.0040,
    "M4": 0.0050,
    "M5": 0.0050,
    "M6": 0.0060,
    "M8": 0.0080,
}

#: Knurled brass heat-set inserts for thermoplastic: knurl diameter, length.
HEAT_SET_INSERT: dict[str, dict[str, float]] = {
    "M3": {"outer": 0.0046, "length": 0.0057},
    "M4": {"outer": 0.0056, "length": 0.0080},
    "M5": {"outer": 0.0069, "length": 0.0095},
}

#: LM..UU linear ball bushings: shaft bore, housing outside diameter, length.
LINEAR_BUSHINGS: dict[str, dict[str, float]] = {
    "LM6UU": {"bore": 0.006, "outer": 0.012, "length": 0.019},
    "LM8UU": {"bore": 0.008, "outer": 0.015, "length": 0.024},
    "LM10UU": {"bore": 0.010, "outer": 0.019, "length": 0.029},
    "LM12UU": {"bore": 0.012, "outer": 0.021, "length": 0.030},
    "LM16UU": {"bore": 0.016, "outer": 0.028, "length": 0.037},
    "LM20UU": {"bore": 0.020, "outer": 0.032, "length": 0.042},
    "LM25UU": {"bore": 0.025, "outer": 0.040, "length": 0.058},
}

#: SFU rolled ball screws: shaft diameter, lead, and single-nut envelope.
BALL_SCREWS: dict[str, dict[str, float]] = {
    "SFU1204": {
        "shaft": 0.012,
        "lead": 0.004,
        "nut_d": 0.022,
        "nut_l": 0.035,
        "flange_d": 0.042,
        "flange_t": 0.010,
    },
    "SFU1605": {
        "shaft": 0.016,
        "lead": 0.005,
        "nut_d": 0.028,
        "nut_l": 0.042,
        "flange_d": 0.048,
        "flange_t": 0.010,
    },
    "SFU2005": {
        "shaft": 0.020,
        "lead": 0.005,
        "nut_d": 0.036,
        "nut_l": 0.044,
        "flange_d": 0.058,
        "flange_t": 0.012,
    },
}

#: De-facto standard hobby-servo envelopes: body, lug span, output boss.
SERVO_FRAMES: dict[str, dict[str, Any]] = {
    "micro": {
        "body": (0.0228, 0.0122, 0.0225),
        "lug_span": 0.0320,
        "lug_t": 0.0025,
        "lug_w": 0.0122,
        "horn_d": 0.0045,
        "boss_h": 0.0045,
    },
    "standard": {
        "body": (0.0405, 0.0200, 0.0365),
        "lug_span": 0.0495,
        "lug_t": 0.0025,
        "lug_w": 0.0200,
        "horn_d": 0.0057,
        "boss_h": 0.0055,
    },
    "giant": {
        "body": (0.0590, 0.0290, 0.0520),
        "lug_span": 0.0730,
        "lug_t": 0.0030,
        "lug_w": 0.0290,
        "horn_d": 0.0080,
        "boss_h": 0.0070,
    },
}

#: Common inline gear-motor envelopes (diameter × length), metres.
GEAR_MOTOR_FRAMES: dict[str, dict[str, float]] = {
    "d20x40": {"diameter_m": 0.020, "length_m": 0.040, "shaft_diameter_m": 0.003},
    "d25x50": {"diameter_m": 0.025, "length_m": 0.050, "shaft_diameter_m": 0.004},
    "d28x60": {"diameter_m": 0.028, "length_m": 0.060, "shaft_diameter_m": 0.004},
    "d32x70": {"diameter_m": 0.032, "length_m": 0.070, "shaft_diameter_m": 0.005},
    "d37x70": {"diameter_m": 0.037, "length_m": 0.070, "shaft_diameter_m": 0.006},
}

#: Published connector series names (not vendor SKUs). Pin grids expand in
#: PartSpec; builders accept any listed series.
CONNECTOR_SERIES: dict[str, dict[str, Any]] = {
    "generic_2pin": {"default_pins": 2, "pins": (2,)},
    "xt30": {"default_pins": 2, "pins": (2,)},
    "xt60": {"default_pins": 2, "pins": (2,)},
    "xt90": {"default_pins": 2, "pins": (2,)},
    "ec3": {"default_pins": 2, "pins": (2,)},
    "ec5": {"default_pins": 2, "pins": (2,)},
    "deans_t": {"default_pins": 2, "pins": (2,)},
    "anderson_pp45": {"default_pins": 2, "pins": (2,)},
    "servo_jr": {"default_pins": 3, "pins": (3,)},
    "jst_ph": {"default_pins": 2, "pins": (2, 3, 4, 5, 6)},
    "jst_xh": {"default_pins": 2, "pins": (2, 3, 4, 5, 6, 7, 8)},
    "molex_kk": {"default_pins": 2, "pins": (2, 3, 4, 5, 6, 8)},
    "molex_mini_fit_jr": {"default_pins": 2, "pins": (2, 4, 6, 8)},
    "dupont_254": {"default_pins": 1, "pins": (1, 2, 3, 4, 5, 6, 8)},
}

#: Common planetary reduction ratios offered against NEMA frames.
PLANETARY_RATIOS: tuple[float, ...] = (
    3.0, 4.0, 5.0, 10.0, 16.0, 19.0, 27.0, 50.0, 71.0, 100.0,
)

#: Metric coil-spring designations: wire diameter x outside diameter x free
#: length (mm), from the published DIN 2098 / customary spring stock grids.
#: ``pitch`` is derived at ``1.25 x wire`` so coils never interpenetrate, and
#: ``coils`` is derived from the free length. These are engineering facts about
#: commonly stocked spring sizes, not vendor listings.
COIL_SPRING_MM: dict[str, tuple[float, float, float]] = {
    "0.5x6x20": (0.5, 6.0, 20.0),
    "0.5x8x25": (0.5, 8.0, 25.0),
    "0.6x6x15": (0.6, 6.0, 15.0),
    "0.6x8x20": (0.6, 8.0, 20.0),
    "0.8x10x25": (0.8, 10.0, 25.0),
    "0.8x12x30": (0.8, 12.0, 30.0),
    "1.0x8x20": (1.0, 8.0, 20.0),
    "1.0x10x25": (1.0, 10.0, 25.0),
    "1.0x12x30": (1.0, 12.0, 30.0),
    "1.2x10x25": (1.2, 10.0, 25.0),
    "1.2x15x40": (1.2, 15.0, 40.0),
    "1.5x12x30": (1.5, 12.0, 30.0),
    "1.5x15x40": (1.5, 15.0, 40.0),
    "1.5x20x50": (1.5, 20.0, 50.0),
    "2.0x16x40": (2.0, 16.0, 40.0),
    "2.0x20x50": (2.0, 20.0, 50.0),
    "2.5x25x60": (2.5, 25.0, 60.0),
    "3.0x30x80": (3.0, 30.0, 80.0),
}

#: Pneumatic cylinder envelopes: bore x rod x stroke (mm), from the ISO 6432 /
#: ISO 15552 compact and tie-rod cylinder series. The barrel wall follows the
#: published series wall for each bore.
CYLINDER_MM: dict[str, dict[str, float]] = {
    "iso6432_16x100": {"bore": 16.0, "rod": 4.0, "stroke": 100.0, "wall": 2.0},
    "iso6432_20x100": {"bore": 20.0, "rod": 8.0, "stroke": 100.0, "wall": 2.5},
    "iso6432_25x150": {"bore": 25.0, "rod": 10.0, "stroke": 150.0, "wall": 2.5},
    "iso6432_32x150": {"bore": 32.0, "rod": 12.0, "stroke": 150.0, "wall": 3.0},
    "iso15552_40x200": {"bore": 40.0, "rod": 16.0, "stroke": 200.0, "wall": 3.5},
    "iso15552_50x250": {"bore": 50.0, "rod": 20.0, "stroke": 250.0, "wall": 4.0},
    "iso15552_63x300": {"bore": 63.0, "rod": 20.0, "stroke": 300.0, "wall": 4.5},
    "iso15552_80x400": {"bore": 80.0, "rod": 25.0, "stroke": 400.0, "wall": 5.0},
}

#: External retaining rings (circlips / snap rings), DIN 471: shaft diameter,
#: ring OD, ring ID, thickness (mm).
RETAINING_RING_EXT_MM: dict[str, dict[str, float]] = {
    "3": {"shaft": 3.0, "outer": 3.9, "bore": 2.2, "width": 0.4},
    "4": {"shaft": 4.0, "outer": 5.2, "bore": 3.0, "width": 0.5},
    "5": {"shaft": 5.0, "outer": 6.5, "bore": 3.8, "width": 0.5},
    "6": {"shaft": 6.0, "outer": 7.6, "bore": 4.5, "width": 0.6},
    "7": {"shaft": 7.0, "outer": 8.7, "bore": 5.3, "width": 0.6},
    "8": {"shaft": 8.0, "outer": 9.8, "bore": 6.0, "width": 0.7},
    "10": {"shaft": 10.0, "outer": 12.2, "bore": 7.5, "width": 0.8},
    "12": {"shaft": 12.0, "outer": 14.4, "bore": 9.0, "width": 0.9},
    "15": {"shaft": 15.0, "outer": 17.7, "bore": 11.2, "width": 1.0},
    "20": {"shaft": 20.0, "outer": 23.4, "bore": 15.0, "width": 1.2},
    "25": {"shaft": 25.0, "outer": 29.0, "bore": 18.8, "width": 1.4},
    "30": {"shaft": 30.0, "outer": 34.4, "bore": 22.5, "width": 1.5},
    "35": {"shaft": 35.0, "outer": 39.8, "bore": 26.2, "width": 1.7},
    "40": {"shaft": 40.0, "outer": 45.4, "bore": 30.0, "width": 1.8},
    "50": {"shaft": 50.0, "outer": 56.4, "bore": 37.5, "width": 2.2},
}

#: Internal retaining rings (circlips), DIN 472: bore diameter, ring OD,
#: ring ID, thickness (mm).
RETAINING_RING_INT_MM: dict[str, dict[str, float]] = {
    "8": {"bore": 8.0, "outer": 8.8, "inner": 5.5, "width": 0.6},
    "10": {"bore": 10.0, "outer": 11.0, "inner": 7.0, "width": 0.7},
    "12": {"bore": 12.0, "outer": 13.2, "inner": 8.5, "width": 0.8},
    "15": {"bore": 15.0, "outer": 16.4, "inner": 10.5, "width": 0.9},
    "20": {"bore": 20.0, "outer": 21.6, "inner": 14.0, "width": 1.1},
    "25": {"bore": 25.0, "outer": 27.0, "inner": 17.5, "width": 1.2},
    "30": {"bore": 30.0, "outer": 32.4, "inner": 21.0, "width": 1.4},
    "35": {"bore": 35.0, "outer": 37.6, "inner": 24.5, "width": 1.5},
    "40": {"bore": 40.0, "outer": 42.8, "inner": 28.0, "width": 1.6},
    "47": {"bore": 47.0, "outer": 50.4, "inner": 33.0, "width": 1.8},
    "52": {"bore": 52.0, "outer": 56.0, "inner": 36.5, "width": 1.9},
    "62": {"bore": 62.0, "outer": 66.6, "inner": 43.5, "width": 2.2},
}

#: AS568 standard O-ring dash sizes: ID, cross-section diameter (mm).
ORING_AS568_MM: dict[str, tuple[float, float]] = {
    "003": (1.07, 0.74),
    "004": (1.42, 0.74),
    "005": (1.78, 0.74),
    "006": (2.13, 0.74),
    "007": (2.49, 0.74),
    "008": (2.84, 0.74),
    "009": (3.20, 0.74),
    "010": (3.53, 1.02),
    "011": (4.27, 1.02),
    "012": (5.02, 1.02),
    "013": (5.77, 1.02),
    "014": (6.52, 1.02),
    "015": (7.26, 1.02),
    "016": (8.01, 1.02),
    "017": (8.76, 1.02),
    "018": (9.50, 1.02),
    "019": (10.26, 1.02),
    "020": (11.00, 1.02),
    "021": (12.52, 1.27),
    "022": (14.02, 1.27),
    "024": (17.02, 1.27),
    "026": (20.02, 1.27),
    "028": (23.02, 1.27),
    "030": (26.02, 1.27),
    "032": (29.02, 1.27),
    "034": (32.02, 1.27),
    "036": (35.02, 1.27),
    "038": (38.02, 1.27),
    "040": (41.02, 1.27),
    "042": (44.02, 1.27),
    "044": (47.02, 1.27),
    "046": (50.02, 1.27),
    "048": (53.02, 1.27),
    "050": (56.02, 1.27),
    "110": (7.65, 1.78),
    "111": (9.25, 1.78),
    "112": (10.82, 1.78),
    "113": (12.42, 1.78),
    "114": (14.00, 1.78),
    "115": (15.60, 1.78),
    "116": (17.17, 1.78),
    "117": (18.77, 1.78),
    "118": (20.35, 1.78),
    "119": (21.95, 1.78),
    "120": (24.53, 1.78),
    "121": (27.13, 1.78),
    "122": (29.72, 1.78),
    "123": (32.32, 1.78),
    "124": (34.90, 1.78),
    "125": (37.52, 1.78),
    "126": (40.10, 1.78),
    "127": (42.70, 1.78),
    "128": (45.28, 1.78),
    "129": (47.88, 1.78),
    "130": (50.47, 1.78),
}

#: Solid bar stock diameters (mm) for round bar.
ROUND_BAR_MM: tuple[int, ...] = (3, 4, 5, 6, 8, 10, 12, 14, 16, 18, 20, 25, 30, 35, 40, 45, 50)

#: Solid bar stock sizes (mm) for square and flat bar: (width, height).
SQUARE_BAR_MM: tuple[int, ...] = (3, 4, 5, 6, 8, 10, 12, 16, 20, 25, 30, 40, 50)
FLAT_BAR_MM: tuple[tuple[int, int], ...] = (
    (10, 3), (12, 3), (15, 3), (20, 3), (25, 3), (30, 3), (40, 3), (50, 3),
    (10, 4), (12, 4), (15, 4), (20, 4), (25, 4), (30, 4), (40, 4), (50, 4),
    (10, 5), (12, 5), (15, 5), (20, 5), (25, 5), (30, 5), (40, 5), (50, 5),
    (12, 6), (15, 6), (20, 6), (25, 6), (30, 6), (40, 6), (50, 6),
    (15, 8), (20, 8), (25, 8), (30, 8), (40, 8), (50, 8),
    (20, 10), (25, 10), (30, 10), (40, 10), (50, 10),
    (25, 12), (30, 12), (40, 12), (50, 12),
    (30, 15), (40, 15), (50, 15),
    (40, 20), (50, 20),
)

#: Hex bar stock across-flats sizes (mm).
HEX_BAR_MM: tuple[int, ...] = (3, 4, 5, 6, 8, 10, 12, 14, 17, 19, 22, 24, 27, 30, 36, 41, 46, 50)

#: Extension spring designations: wire x OD x free length (mm), DIN 2097 stock.
EXTENSION_SPRING_MM: dict[str, tuple[float, float, float]] = {
    "0.5x6x25": (0.5, 6.0, 25.0),
    "0.5x8x30": (0.5, 8.0, 30.0),
    "0.6x6x20": (0.6, 6.0, 20.0),
    "0.6x8x25": (0.6, 8.0, 25.0),
    "0.8x10x30": (0.8, 10.0, 30.0),
    "0.8x12x40": (0.8, 12.0, 40.0),
    "1.0x8x25": (1.0, 8.0, 25.0),
    "1.0x10x30": (1.0, 10.0, 30.0),
    "1.0x12x40": (1.0, 12.0, 40.0),
    "1.2x10x30": (1.2, 10.0, 30.0),
    "1.2x15x50": (1.2, 15.0, 50.0),
    "1.5x12x40": (1.5, 12.0, 40.0),
    "1.5x15x50": (1.5, 15.0, 50.0),
    "1.5x20x60": (1.5, 20.0, 60.0),
    "2.0x16x50": (2.0, 16.0, 50.0),
    "2.0x20x60": (2.0, 20.0, 60.0),
    "2.5x25x80": (2.5, 25.0, 80.0),
    "3.0x30x100": (3.0, 30.0, 100.0),
}

#: Industrial sensor envelopes: proximity, temperature, pressure, load cell.
#: Key → (width/diameter, depth/height, height) in mm; cylindrical sensors use
#: (diameter, length, 0).
SENSOR_ENVELOPES_MM: dict[str, dict[str, float]] = {
    # Inductive proximity sensors, M8/M12/M18 threaded barrel.
    "prox_m8_30": {"diameter": 8.0, "length": 30.0, "shape": "cylinder"},
    "prox_m8_50": {"diameter": 8.0, "length": 50.0, "shape": "cylinder"},
    "prox_m12_40": {"diameter": 12.0, "length": 40.0, "shape": "cylinder"},
    "prox_m12_60": {"diameter": 12.0, "length": 60.0, "shape": "cylinder"},
    "prox_m18_50": {"diameter": 18.0, "length": 50.0, "shape": "cylinder"},
    "prox_m18_80": {"diameter": 18.0, "length": 80.0, "shape": "cylinder"},
    "prox_m30_60": {"diameter": 30.0, "length": 60.0, "shape": "cylinder"},
    "prox_m30_100": {"diameter": 30.0, "length": 100.0, "shape": "cylinder"},
    # Capacitive proximity sensors.
    "prox_cap_m12_50": {"diameter": 12.0, "length": 50.0, "shape": "cylinder"},
    "prox_cap_m18_70": {"diameter": 18.0, "length": 70.0, "shape": "cylinder"},
    "prox_cap_m30_80": {"diameter": 30.0, "length": 80.0, "shape": "cylinder"},
    # Photoelectric sensors (rectangular).
    "photo_15x40x15": {"width": 15.0, "depth": 40.0, "height": 15.0, "shape": "box"},
    "photo_20x50x20": {"width": 20.0, "depth": 50.0, "height": 20.0, "shape": "box"},
    "photo_25x60x25": {"width": 25.0, "depth": 60.0, "height": 25.0, "shape": "box"},
    # Temperature sensors (thermocouple/RTD probes).
    "temp_m6_50": {"diameter": 6.0, "length": 50.0, "shape": "cylinder"},
    "temp_m6_100": {"diameter": 6.0, "length": 100.0, "shape": "cylinder"},
    "temp_m8_100": {"diameter": 8.0, "length": 100.0, "shape": "cylinder"},
    # Pressure sensors (transducers).
    "press_m10_30": {"diameter": 10.0, "length": 30.0, "shape": "cylinder"},
    "press_m12_40": {"diameter": 12.0, "length": 40.0, "shape": "cylinder"},
    "press_m14_50": {"diameter": 14.0, "length": 50.0, "shape": "cylinder"},
    # Load cells (single-point, beam).
    "load_75x12x12": {"width": 75.0, "depth": 12.0, "height": 12.0, "shape": "box"},
    "load_100x20x20": {"width": 100.0, "depth": 20.0, "height": 20.0, "shape": "box"},
    "load_150x25x25": {"width": 150.0, "depth": 25.0, "height": 25.0, "shape": "box"},
    # Ultrasonic distance sensors.
    "ultrasonic_20x45x15": {"width": 20.0, "depth": 45.0, "height": 15.0, "shape": "box"},
    "ultrasonic_30x50x20": {"width": 30.0, "depth": 50.0, "height": 20.0, "shape": "box"},
}

#: Pneumatic solenoid valve envelopes: body width x height x depth (mm).
SOLENOID_VALVE_MM: dict[str, dict[str, float]] = {
    "2pos_5_2_m5": {"width": 18.0, "height": 42.0, "depth": 11.0, "port": "M5"},
    "2pos_5_2_g18": {"width": 26.0, "height": 65.0, "depth": 18.0, "port": "G1/8"},
    "2pos_5_2_g14": {"width": 32.0, "height": 80.0, "depth": 22.0, "port": "G1/4"},
    "3pos_5_3_g18": {"width": 26.0, "height": 80.0, "depth": 18.0, "port": "G1/8"},
    "3pos_5_3_g14": {"width": 32.0, "height": 95.0, "depth": 22.0, "port": "G1/4"},
}

#: Pneumatic fitting envelopes: push-to-connect, threaded. Body dimensions (mm).
PNEUMATIC_FITTING_MM: dict[str, dict[str, float]] = {
    "straight_ptc_4mm_m5": {"tube_od": 4.0, "thread": "M5", "body_d": 8.0, "body_l": 25.0},
    "straight_ptc_6mm_m5": {"tube_od": 6.0, "thread": "M5", "body_d": 10.0, "body_l": 28.0},
    "straight_ptc_6mm_g18": {"tube_od": 6.0, "thread": "G1/8", "body_d": 10.0, "body_l": 30.0},
    "straight_ptc_8mm_g18": {"tube_od": 8.0, "thread": "G1/8", "body_d": 12.0, "body_l": 32.0},
    "straight_ptc_8mm_g14": {"tube_od": 8.0, "thread": "G1/4", "body_d": 12.0, "body_l": 34.0},
    "straight_ptc_10mm_g14": {"tube_od": 10.0, "thread": "G1/4", "body_d": 14.0, "body_l": 36.0},
    "straight_ptc_12mm_g14": {"tube_od": 12.0, "thread": "G1/4", "body_d": 16.0, "body_l": 38.0},
    "straight_ptc_12mm_g38": {"tube_od": 12.0, "thread": "G3/8", "body_d": 16.0, "body_l": 40.0},
    "elbow_ptc_6mm_g18": {"tube_od": 6.0, "thread": "G1/8", "body_d": 10.0, "body_l": 28.0},
    "elbow_ptc_8mm_g14": {"tube_od": 8.0, "thread": "G1/4", "body_d": 12.0, "body_l": 30.0},
    "tee_ptc_6mm": {"tube_od": 6.0, "thread": "", "body_d": 10.0, "body_l": 28.0},
    "tee_ptc_8mm": {"tube_od": 8.0, "thread": "", "body_d": 12.0, "body_l": 30.0},
}

#: Pneumatic tubing: OD x ID (mm), PU/PA/PE materials.
PNEUMATIC_TUBING_MM: dict[str, tuple[float, float]] = {
    "4x2.5": (4.0, 2.5),
    "6x4": (6.0, 4.0),
    "8x5": (8.0, 5.0),
    "8x6": (8.0, 6.0),
    "10x6.5": (10.0, 6.5),
    "10x8": (10.0, 8.0),
    "12x8": (12.0, 8.0),
    "12x10": (12.0, 10.0),
    "14x10": (14.0, 10.0),
    "16x12": (16.0, 12.0),
}

#: Electrical component envelopes: relays, terminal blocks, fuses, switches.
ELECTRICAL_COMPONENT_MM: dict[str, dict[str, float]] = {
    # Terminal blocks (DIN rail, screw type).
    "terminal_15x35_1.5mm2": {"width": 5.0, "depth": 35.0, "height": 15.0},
    "terminal_15x42_2.5mm2": {"width": 6.0, "depth": 42.0, "height": 15.0},
    "terminal_15x45_4mm2": {"width": 7.0, "depth": 45.0, "height": 15.0},
    "terminal_15x50_6mm2": {"width": 8.0, "depth": 50.0, "height": 15.0},
    # Relays (ice cube / plug-in).
    "relay_15x28x25": {"width": 15.0, "depth": 28.0, "height": 25.0},
    "relay_20x30x30": {"width": 20.0, "depth": 30.0, "height": 30.0},
    "relay_28x35x35": {"width": 28.0, "depth": 35.0, "height": 35.0},
    # Fuses (5x20 glass, 6x30 ceramic).
    "fuse_5x20": {"width": 5.0, "depth": 20.0, "height": 5.0},
    "fuse_6x30": {"width": 6.0, "depth": 30.0, "height": 6.0},
    "fuse_10x38": {"width": 10.0, "depth": 38.0, "height": 10.0},
    # Toggle/rocker switches.
    "switch_toggle_12x20": {"width": 12.0, "depth": 20.0, "height": 15.0},
    "switch_rocker_20x30": {"width": 20.0, "depth": 30.0, "height": 15.0},
    "switch_pushbutton_16x20": {"width": 16.0, "depth": 20.0, "height": 16.0},
    # Cable glands (M-series).
    "gland_m12_3_6mm": {"width": 12.0, "depth": 8.0, "height": 12.0},
    "gland_m16_5_10mm": {"width": 16.0, "depth": 10.0, "height": 16.0},
    "gland_m20_10_14mm": {"width": 20.0, "depth": 12.0, "height": 20.0},
    "gland_m25_13_18mm": {"width": 25.0, "depth": 14.0, "height": 25.0},
}

#: Rigid coupling / flywheel / vibration isolator dimensions (mm).
RIGID_COUPLING_MM: dict[str, dict[str, float]] = {
    "rigid_5x5_15": {"bore_a": 5.0, "bore_b": 5.0, "outer": 15.0, "length": 15.0},
    "rigid_6x6_18": {"bore_a": 6.0, "bore_b": 6.0, "outer": 18.0, "length": 18.0},
    "rigid_8x8_22": {"bore_a": 8.0, "bore_b": 8.0, "outer": 22.0, "length": 22.0},
    "rigid_5x8_18": {"bore_a": 5.0, "bore_b": 8.0, "outer": 18.0, "length": 18.0},
    "rigid_6x8_20": {"bore_a": 6.0, "bore_b": 8.0, "outer": 20.0, "length": 20.0},
    "rigid_8x10_25": {"bore_a": 8.0, "bore_b": 10.0, "outer": 25.0, "length": 25.0},
}

FLYWHEEL_MM: dict[str, dict[str, float]] = {
    "fw_30x10_6": {"outer": 30.0, "width": 10.0, "bore": 6.0},
    "fw_50x15_8": {"outer": 50.0, "width": 15.0, "bore": 8.0},
    "fw_80x20_10": {"outer": 80.0, "width": 20.0, "bore": 10.0},
    "fw_100x25_12": {"outer": 100.0, "width": 25.0, "bore": 12.0},
    "fw_150x30_16": {"outer": 150.0, "width": 30.0, "bore": 16.0},
}

VIBRATION_ISOLATOR_MM: dict[str, dict[str, float]] = {
    "iso_m6_18x10": {"bore": 6.0, "outer": 18.0, "width": 10.0},
    "iso_m8_25x12": {"bore": 8.0, "outer": 25.0, "width": 12.0},
    "iso_m10_30x15": {"bore": 10.0, "outer": 30.0, "width": 15.0},
    "iso_m12_40x20": {"bore": 12.0, "outer": 40.0, "width": 20.0},
    "iso_m16_50x25": {"bore": 16.0, "outer": 50.0, "width": 25.0},
}

#: Knob and handle envelopes (mm).
KNOB_MM: dict[str, dict[str, float]] = {
    "knob_d15_15": {"diameter": 15.0, "height": 15.0, "bore": 6.0},
    "knob_d20_20": {"diameter": 20.0, "height": 20.0, "bore": 6.0},
    "knob_d25_25": {"diameter": 25.0, "height": 25.0, "bore": 8.0},
    "knob_d30_25": {"diameter": 30.0, "height": 25.0, "bore": 8.0},
    "knob_d40_30": {"diameter": 40.0, "height": 30.0, "bore": 10.0},
    "knob_d50_30": {"diameter": 50.0, "height": 30.0, "bore": 10.0},
}

#: Rivet sizes: diameter x length (mm), pop/blind rivets.
RIVET_MM: dict[str, tuple[int, int]] = {
    (3, 6): (3, 6), (3, 8): (3, 8), (3, 10): (3, 10), (3, 12): (3, 12),
    (4, 6): (4, 6), (4, 8): (4, 8), (4, 10): (4, 10), (4, 12): (4, 12),
    (4, 14): (4, 14), (4, 16): (4, 16), (4, 18): (4, 18), (4, 20): (4, 20),
    (5, 8): (5, 8), (5, 10): (5, 10), (5, 12): (5, 12), (5, 14): (5, 14),
    (5, 16): (5, 16), (5, 18): (5, 18), (5, 20): (5, 20), (5, 25): (5, 25),
    (6, 10): (6, 10), (6, 12): (6, 12), (6, 14): (6, 14), (6, 16): (6, 16),
    (6, 18): (6, 18), (6, 20): (6, 20), (6, 25): (6, 25), (6, 30): (6, 30),
}

#: Rotary-encoder envelope keys → diameter / thickness (metres).
ENCODER_ENVELOPES: dict[str, dict[str, float]] = {
    "d30x12": {"diameter_m": 0.030, "thickness_m": 0.012},
    "d38x12": {"diameter_m": 0.038, "thickness_m": 0.012},
    "d50x20": {"diameter_m": 0.050, "thickness_m": 0.020},
    "d58x15": {"diameter_m": 0.058, "thickness_m": 0.015},
}

#: IMU board envelopes (width × depth × height), metres.
IMU_ENVELOPES: dict[str, dict[str, float]] = {
    "15x15x4": {"width_m": 0.015, "depth_m": 0.015, "height_m": 0.004},
    "20x15x5": {"width_m": 0.020, "depth_m": 0.015, "height_m": 0.005},
    "25x20x6": {"width_m": 0.025, "depth_m": 0.020, "height_m": 0.006},
}

#: Force/torque sensor cylindrical envelopes.
FT_SENSOR_ENVELOPES: dict[str, dict[str, float]] = {
    "d45x30": {"diameter_m": 0.045, "height_m": 0.030},
    "d60x40": {"diameter_m": 0.060, "height_m": 0.040},
    "d85x50": {"diameter_m": 0.085, "height_m": 0.050},
}

#: Board-camera envelopes. Optical MTF/distortion stay missing.
CAMERA_ENVELOPES: dict[str, dict[str, float]] = {
    "25x25x20": {"width_m": 0.025, "depth_m": 0.025, "height_m": 0.020},
    "30x30x25": {"width_m": 0.030, "depth_m": 0.030, "height_m": 0.025},
    "38x38x30": {"width_m": 0.038, "depth_m": 0.038, "height_m": 0.030},
}

#: Spinning LiDAR envelopes (diameter × height). Range/noise stay missing.
LIDAR_ENVELOPES: dict[str, dict[str, float]] = {
    "d70x40": {"diameter_m": 0.070, "height_m": 0.040},
    "d80x60": {"diameter_m": 0.080, "height_m": 0.060},
}

#: Holding-brake envelopes (diameter × length along the shaft).
BRAKE_ENVELOPES: dict[str, dict[str, float]] = {
    "d40x25": {"diameter_m": 0.040, "length_m": 0.025},
    "d60x30": {"diameter_m": 0.060, "length_m": 0.030},
}

#: Cable-carrier (drag-chain) section envelopes, width × height × pitch.
CABLE_CARRIER_ENVELOPES: dict[str, dict[str, float]] = {
    "15x20": {"width_m": 0.015, "height_m": 0.020, "pitch_m": 0.020, "length_m": 0.200},
    "20x30": {"width_m": 0.020, "height_m": 0.030, "pitch_m": 0.025, "length_m": 0.300},
}

#: ISO 3601 metric O-ring envelopes: cross-section × inside diameter (mm keys).
ORING_ENVELOPES: dict[str, dict[str, float]] = {
    "2x10": {"section_m": 0.002, "id_m": 0.010},
    "2x20": {"section_m": 0.002, "id_m": 0.020},
    "3x30": {"section_m": 0.003, "id_m": 0.030},
    "5x50": {"section_m": 0.005, "id_m": 0.050},
}

#: Published board outlines and mounting-hole patterns, in metres from the
#: board's minimum corner. These are mechanical specifications, not products.
CONTROLLER_BOARDS: dict[str, dict[str, Any]] = {
    "raspberry_pi_b": {
        "size": (0.0850, 0.0560, 0.0016),
        "holes": [(0.0035, 0.0035), (0.0615, 0.0035), (0.0035, 0.0525), (0.0615, 0.0525)],
        "hole_d": 0.0027,
        "standard": "Raspberry Pi Model B outline, 58 x 49 mm hole pattern",
    },
    "arduino_uno": {
        "size": (0.0686, 0.0534, 0.0016),
        "holes": [(0.01397, 0.00254), (0.01524, 0.05080), (0.06604, 0.03556), (0.06604, 0.00762)],
        "hole_d": 0.0032,
        "standard": "Arduino Uno R3 outline and hole pattern",
    },
    "arduino_mega": {
        "size": (0.1016, 0.0534, 0.0016),
        "holes": [
            (0.01397, 0.00254),
            (0.01524, 0.05080),
            (0.06604, 0.03556),
            (0.06604, 0.00762),
            (0.09017, 0.05080),
            (0.09652, 0.00254),
        ],
        "hole_d": 0.0032,
        "standard": "Arduino Mega 2560 outline and hole pattern",
    },
}

#: Cylindrical secondary cells, by IEC-style size designation.
BATTERY_CELLS: dict[str, dict[str, float]] = {
    "10440": {"diameter": 0.0105, "length": 0.0440, "mass": 0.0095},
    "14500": {"diameter": 0.0142, "length": 0.0505, "mass": 0.0200},
    "16340": {"diameter": 0.0165, "length": 0.0340, "mass": 0.0170},
    "18350": {"diameter": 0.0184, "length": 0.0350, "mass": 0.0260},
    "18650": {"diameter": 0.0184, "length": 0.0650, "mass": 0.0470},
    "20700": {"diameter": 0.0204, "length": 0.0702, "mass": 0.0630},
    "21700": {"diameter": 0.0211, "length": 0.0700, "mass": 0.0700},
    "26650": {"diameter": 0.0262, "length": 0.0654, "mass": 0.0930},
}

#: Named pack envelopes for ``battery_pack`` builder presets (SI). Smaller
#: packs first — the previous default was a 10 Ah UAV pack that forced every
#: light craft heavy.
BATTERY_PACK_PRESETS: dict[str, dict[str, float | int | str]] = {
    "3s_085ah": {
        "length_m": 0.072,
        "width_m": 0.034,
        "height_m": 0.024,
        "mass_kg": 0.072,
        "nominal_voltage_v": 11.1,
        "capacity_ah": 0.85,
        "discharge_rate_c": 30.0,
        "series_cells": 3,
        "connector": "XT30",
    },
    "3s_22ah": {
        "length_m": 0.105,
        "width_m": 0.034,
        "height_m": 0.028,
        "mass_kg": 0.178,
        "nominal_voltage_v": 11.1,
        "capacity_ah": 2.2,
        "discharge_rate_c": 30.0,
        "series_cells": 3,
        "connector": "XT60",
    },
    "4s_155ah": {
        "length_m": 0.095,
        "width_m": 0.038,
        "height_m": 0.030,
        "mass_kg": 0.175,
        "nominal_voltage_v": 14.8,
        "capacity_ah": 1.55,
        "discharge_rate_c": 45.0,
        "series_cells": 4,
        "connector": "XT60",
    },
    "6s_135ah": {
        "length_m": 0.110,
        "width_m": 0.040,
        "height_m": 0.036,
        "mass_kg": 0.225,
        "nominal_voltage_v": 22.2,
        "capacity_ah": 1.35,
        "discharge_rate_c": 45.0,
        "series_cells": 6,
        "connector": "XT60",
    },
    "6s_5ah": {
        "length_m": 0.155,
        "width_m": 0.048,
        "height_m": 0.048,
        "mass_kg": 0.780,
        "nominal_voltage_v": 22.2,
        "capacity_ah": 5.0,
        "discharge_rate_c": 30.0,
        "series_cells": 6,
        "connector": "XT90",
    },
    "6s_10ah": {
        "length_m": 0.176,
        "width_m": 0.066,
        "height_m": 0.058,
        "mass_kg": 1.35,
        "nominal_voltage_v": 22.2,
        "capacity_ah": 10.0,
        "discharge_rate_c": 30.0,
        "series_cells": 6,
        "connector": "XT90",
    },
    "12s_5ah": {
        "length_m": 0.200,
        "width_m": 0.090,
        "height_m": 0.060,
        "mass_kg": 1.70,
        "nominal_voltage_v": 44.4,
        "capacity_ah": 5.0,
        "discharge_rate_c": 20.0,
        "series_cells": 12,
        "connector": "XT90-S",
    },
    "13s_5ah": {
        "length_m": 0.200,
        "width_m": 0.100,
        "height_m": 0.065,
        "mass_kg": 1.75,
        "nominal_voltage_v": 48.1,
        "capacity_ah": 5.0,
        "discharge_rate_c": 8.0,
        "series_cells": 13,
        "connector": "XT90-S",
    },
    "13s_10ah": {
        "length_m": 0.250,
        "width_m": 0.120,
        "height_m": 0.075,
        "mass_kg": 3.40,
        "nominal_voltage_v": 48.1,
        "capacity_ah": 10.0,
        "discharge_rate_c": 8.0,
        "series_cells": 13,
        "connector": "XT90-S",
    },
}

#: Densities used for mass estimates, kg/m^3, re-exported from the material
#: table so there is exactly one place a density can come from. Prefer
#: :func:`material_density_kg_m3`, which also follows exact material aliases
#: and can say *where* the number came from.


class Port(BaseModel):
    """A mating feature. Local ``+Z`` points out of the part."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: PortKind
    transform: Transform = Field(default_factory=Transform)
    designation: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class CatalogPart(BaseModel):
    """One catalogue item: standard, material, geometry, and mating ports."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    category: Category
    standard: str
    material: str
    solids: list[Solid] = Field(default_factory=list)
    ports: list[Port] = Field(default_factory=list)
    parameters: dict[str, Any] = Field(default_factory=dict)
    mass_kg: float | None = None
    #: Optional high-resolution display mesh (e.g. OCCT tessellation of an
    #: imported STEP). Excluded from serialisation so documents stay small and
    #: content hashes stay independent of kernel tessellation; rehydrate from
    #: ``parameters["source_path"]`` after load.
    display_mesh: Mesh | None = Field(default=None, exclude=True)

    def collision_mesh(self) -> Mesh:
        """Convex-proxy geometry used for collision, mass estimate, and digests.

        Deliberately ignores ``display_mesh``: episode hashes and MuJoCo must
        stay stable when a B-rep display is attached or a kernel tessellates
        differently.

        Subtractive primitives are also ignored, because a union of primitive
        surfaces cannot represent a void. That keeps the proxy conservative —
        it claims material the part does not have, which over-reports
        interference rather than under-reporting it. Mass properties do honour
        the cuts; see :func:`physical_agent.hardware.massprops.part_mass_properties`.

        Propellers may declare ``parameters["collision_proxy"] =
        "propeller_swept_disk"`` so the rotating swept volume stays the
        collision authority while blade solids remain the persistent viewer
        geometry (``display_mesh`` is excluded from document JSON).
        """

        # Memoised on this part's own collision fingerprint.
        #
        # The fingerprint below was written to be this cache's key — "deciding
        # whether the last tessellation is still valid must not be expensive" —
        # and then nothing used it that way. Every scene digest re-tessellated
        # every solid of every instance, so moving one part of a 75-instance
        # machine by a millimetre re-meshed the other 74 exactly as they were:
        # 2.4 s per tool call, almost all of it recomputing unchanged geometry.
        #
        # Kept in ``__dict__`` rather than a PrivateAttr for the reason
        # ``Assembly`` records: pydantic compares private attributes in
        # ``__eq__``, so a part that had been meshed would stop being equal to
        # an identical one that had not.
        key = self.collision_fingerprint()
        cached = self.__dict__.get(_COLLISION_MESH_CACHE)
        if cached is not None and cached[0] == key:
            return cached[1]
        mesh = self._build_collision_mesh()
        # Re-key after building: a solid holding a recipe tessellates itself on
        # first use and stores the result, so the fingerprint taken before the
        # build describes a state that no longer exists.
        self.__dict__[_COLLISION_MESH_CACHE] = (self.collision_fingerprint(),
                                                mesh)
        return mesh

    def _build_collision_mesh(self) -> Mesh:
        proxy = self.parameters.get("collision_proxy")
        if proxy == "propeller_swept_disk":
            performance = self.parameters.get("performance") or {}
            bbox = self.parameters.get("bounding_box_m") or [0.0, 0.0, 0.004]
            diameter_m = float(performance.get("diameter_m") or bbox[0] or 0.0)
            height_m = float(
                self.parameters.get("collision_height_m") or bbox[2] or 0.004
            )
            if diameter_m <= 0 or height_m <= 0:
                raise ValueError(
                    f"part {self.id!r} propeller_swept_disk proxy needs "
                    "positive diameter_m and collision_height_m"
                )
            disk = Solid(
                shape="cylinder",
                radius_m=diameter_m / 2.0,
                height_m=height_m,
                color_hex="#2A2E32",
                material="propeller swept-volume proxy",
            )
            return disk.mesh()
        return combine(item.mesh() for item in self.solids if not item.subtractive)

    def collision_fingerprint(self) -> str:
        """A cheap digest of every input :meth:`collision_mesh` reads.

        Tessellating this part is expensive; deciding whether the last
        tessellation is still valid must not be. This covers the same inputs
        the method above consumes and nothing else, so it changes exactly when
        the collision geometry changes — including when a tool mutates a solid
        in place without telling anyone, which a revision counter would miss.

        Anything new that ``collision_mesh`` reads has to be added here too.
        That is the reason the two sit together: a cache key that is a little
        behind the geometry it guards hands back a hash for a design that no
        longer exists, and nothing downstream could tell.

        Deliberately excludes ``display_mesh``, exactly as ``collision_mesh``
        does — attaching a kernel tessellation must not move a digest.
        """

        hasher = hashlib.sha256()
        proxy = self.parameters.get("collision_proxy")
        if proxy is not None:
            hasher.update(repr(proxy).encode())
        if proxy == "propeller_swept_disk":
            for key in ("performance", "bounding_box_m", "collision_height_m"):
                hasher.update(repr(self.parameters.get(key)).encode())
            return hasher.hexdigest()
        for solid in self.solids:
            if solid.subtractive:
                continue
            # Everything but the triangles, which are hashed as data below:
            # dumping a sculpted mesh to JSON costs more than tessellating it.
            hasher.update(
                repr(solid.model_dump(mode="python", exclude={"faceted"})).encode()
            )
            faceted = solid.faceted
            if faceted is not None:
                hasher.update(pickle.dumps(faceted.vertices, protocol=5))
                hasher.update(pickle.dumps(faceted.triangles, protocol=5))
                hasher.update(pickle.dumps(faceted.normals, protocol=5))
        return hasher.hexdigest()

    @property
    def has_subtractive_geometry(self) -> bool:
        """Whether any primitive removes material rather than adding it."""

        return any(item.subtractive for item in self.solids)

    def mesh(self) -> Mesh:
        if self.display_mesh is not None and self.display_mesh.triangles:
            return self.display_mesh
        return self.collision_mesh()

    def port(self, port_id: str) -> Port:
        for item in self.ports:
            if item.id == port_id:
                return item
        raise KeyError(
            f"part {self.id!r} has no port {port_id!r}; "
            f"available: {[item.id for item in self.ports]}"
        )

    def estimated_mass_kg(self) -> float | None:
        """Mass from collision-proxy volume and material density.

        Estimated, not measured. Volume comes from the simplified solids, so a
        part modelled more solidly than it really is reads heavy; overlapping
        solids would also be counted twice. Display BREP does not change this
        number — that gap is reported separately as ``modelled_volume_m3``.

        A declared ``mass_kg`` always wins. When the part carries subtractive
        primitives the union volume is sampled instead, because the collision
        proxy deliberately leaves voids filled and would report the mass of
        uncut stock.
        """

        if self.mass_kg is not None:
            return self.mass_kg
        density = material_density_kg_m3(self.material)
        if density is None:
            return None
        if self.has_subtractive_geometry:
            from .massprops import union_volume_m3

            try:
                return union_volume_m3(self.solids) * density
            except ValueError:
                return None
        return self.collision_mesh().volume_m3() * density


def _t(
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Transform:
    return Transform(position_m=position, rotation_euler_xyz_rad=rotation)


HALF_PI = math.pi / 2


# ------------------------------------------------------------------ #
# Structure
# ------------------------------------------------------------------ #


def tslot_extrusion(
    length_m: float, profile: str = "2020", *, part_id: str | None = None
) -> CatalogPart:
    """A T-slot extrusion cut to length, built additively from its profile.

    Four corner posts, four slot floors, and a central bored tube — which is
    what the profile physically is — so the T-slots are real openings rather
    than a texture.
    """

    if profile not in TSLOT_PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected {sorted(TSLOT_PROFILES)}")
    if length_m <= 0:
        raise ValueError("extrusion length must be positive")

    spec = TSLOT_PROFILES[profile]
    size = spec["size"]
    slot = spec["slot"]
    wall = spec["wall"]
    half = size / 2.0
    lip = (size - slot) / 2.0  # corner post width
    post_centre = half - lip / 2.0
    floor_inner = slot / 2.0  # slot floor sits behind the lips
    floor_thickness = wall

    # Each corner is an L of two thin walls, not a solid block: a real
    # extrusion is mostly cavity, and modelling it solid put the section at
    # ~320 mm2 against a true ~160 mm2. The two plates overlap at the corner,
    # which the union mass integrator de-duplicates.
    solids: list[Solid] = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            solids.append(
                Solid(
                    shape="box",
                    size_m=(lip, wall, length_m),
                    transform=_t((sx * post_centre, sy * (half - wall / 2.0), 0.0)),
                    color_hex=ALUMINIUM,
                    material="6063-T5 aluminium",
                )
            )
            solids.append(
                Solid(
                    shape="box",
                    size_m=(wall, lip, length_m),
                    transform=_t((sx * (half - wall / 2.0), sy * post_centre, 0.0)),
                    color_hex=ALUMINIUM,
                    material="6063-T5 aluminium",
                )
            )
    for axis in range(2):
        for sign in (-1, 1):
            offset = sign * (floor_inner + floor_thickness / 2.0)
            span = slot
            size_vector = (
                (floor_thickness, span, length_m)
                if axis == 0
                else (span, floor_thickness, length_m)
            )
            position = (offset, 0.0, 0.0) if axis == 0 else (0.0, offset, 0.0)
            solids.append(
                Solid(
                    shape="box",
                    size_m=size_vector,
                    transform=_t(position),
                    color_hex=ALUMINIUM,
                    material="6063-T5 aluminium",
                )
            )
    solids.append(
        Solid(
            shape="tube",
            radius_m=floor_inner,
            inner_radius_m=spec["bore"] / 2.0,
            height_m=length_m,
            color_hex=ALUMINIUM,
            material="6063-T5 aluminium",
        )
    )

    # Every slot port: local +Z is the outward face normal and local +X runs
    # along the extrusion in the part's +Z direction. Keeping +X consistent
    # across all four faces means a slide offset means the same thing on each.
    ports: list[Port] = []
    for name, normal in (
        ("slot_xp", (1.0, 0.0, 0.0)),
        ("slot_xn", (-1.0, 0.0, 0.0)),
        ("slot_yp", (0.0, 1.0, 0.0)),
        ("slot_yn", (0.0, -1.0, 0.0)),
    ):
        ports.append(
            Port(
                id=name,
                kind="tslot",
                transform=Transform.from_basis(
                    x_axis=(0.0, 0.0, 1.0),
                    z_axis=normal,
                    position=tuple(value * half for value in normal),
                ),
                designation=f"{profile} T-slot",
                parameters={"slot_width_m": slot, "length_m": length_m},
            )
        )
    for name, sign in (("end_a", -1), ("end_b", 1)):
        ports.append(
            Port(
                id=name,
                kind="tapped_hole",
                transform=_t(
                    (0.0, 0.0, sign * length_m / 2.0),
                    (0.0, 0.0, 0.0) if sign > 0 else (math.pi, 0.0, 0.0),
                ),
                designation="M5",
                parameters={"depth_m": 0.012},
            )
        )

    part = CatalogPart(
        id=part_id or f"extrusion_{profile}_{int(round(length_m * 1000))}mm",
        name=f"{profile} T-slot extrusion, {length_m * 1000:.0f} mm",
        category="structure",
        standard=f"{profile} T-slot profile, 6 mm slot",
        material="6063-T5 aluminium",
        solids=solids,
        ports=ports,
        parameters={"profile": profile, "length_m": length_m, "slot_width_m": slot},
    )

    from .detail import modelled
    from .features import Feature, PartDesign
    from .profiles import tslot_section
    from .sketch import Sketch

    section = tslot_section(size, slot, spec["bore"], wall_m=wall)
    # The extrusion is drawn along +Z and centred, matching the primitives it
    # replaces, so a mate that worked against those still lands in the slot.
    section = Sketch(
        id=section.id,
        outer=section.outer,
        inner=section.inner,
        offset_m=-length_m / 2.0,
    )
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="6063-T5 aluminium",
        colour_hex=ALUMINIUM,
        sketches=[section],
        features=[Feature(id="pad", kind="pad", sketch=section.id, depth_m=length_m)],
    )
    return modelled(
        part,
        design,
        builder="tslot_extrusion",
        parameters={
            "section_area_m2": section.area_m2(),
            "linear_mass_kg_m": section.area_m2() * DENSITY_KG_M3["6063-T5 aluminium"],
        },
    )


def corner_bracket(size_m: float = 0.020, *, part_id: str | None = None) -> CatalogPart:
    """A right-angle gusset bracket for T-slot extrusion."""

    thickness = 0.004
    solids = [
        Solid(
            shape="box",
            size_m=(size_m, size_m, thickness),
            transform=_t((0.0, 0.0, thickness / 2.0)),
            color_hex=ALUMINIUM,
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="box",
            size_m=(size_m, thickness, size_m),
            transform=_t((0.0, thickness / 2.0, size_m / 2.0)),
            color_hex=ALUMINIUM,
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="wedge",
            size_m=(thickness, size_m * 0.8, size_m * 0.8),
            transform=_t((0.0, 0.0, thickness), (0.0, 0.0, 0.0)),
            color_hex=ALUMINIUM,
            material="6061-T6 aluminium",
        ),
    ]
    ports = [
        Port(
            id="face_bottom",
            kind="face",
            transform=_t((0.0, 0.0, 0.0), (math.pi, 0.0, 0.0)),
            designation="M5 clearance",
        ),
        Port(
            id="face_side",
            kind="face",
            transform=_t((0.0, 0.0, size_m / 2.0), (-HALF_PI, 0.0, 0.0)),
            designation="M5 clearance",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"corner_bracket_{int(round(size_m * 1000))}mm",
        name=f"Corner bracket, {size_m * 1000:.0f} mm",
        category="structure",
        standard="T-slot inside corner bracket with gusset",
        material="6061-T6 aluminium",
        solids=solids,
        ports=ports,
        parameters={"size_m": size_m, "thickness_m": thickness},
    )

    # L from the same size/thickness the collision proxies use. Gusset and
    # clearance holes are not cut here — hole layout is not a catalogue number.
    from .detail import modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, rectangle

    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="6061-T6 aluminium",
        colour_hex=ALUMINIUM,
        sketches=[
            Sketch(
                id="bottom",
                plane="XY",
                outer=rectangle(size_m, size_m),
                offset_m=0.0,
            ),
            Sketch(
                id="side",
                plane="XZ",
                outer=rectangle(size_m, size_m),
                offset_m=0.0,
            ),
        ],
        features=[
            Feature(id="bottom", kind="pad", sketch="bottom", depth_m=thickness),
            Feature(id="side", kind="pad", sketch="side", depth_m=thickness),
        ],
    )
    return modelled(part, design, builder="corner_bracket")


def panel(
    width_m: float,
    depth_m: float,
    thickness_m: float = 0.018,
    *,
    material: str = "birch plywood",
    part_id: str | None = None,
) -> CatalogPart:
    """A flat sheet panel: table top, shelf, or seat."""

    solids = [
        Solid(
            shape="box",
            size_m=(width_m, depth_m, thickness_m),
            color_hex=WOOD if "ply" in material or "MDF" in material else ALUMINIUM,
            material=material,
        )
    ]
    ports = [
        Port(
            id="top",
            kind="face",
            transform=_t((0.0, 0.0, thickness_m / 2.0)),
            designation="flat face",
        ),
        Port(
            id="bottom",
            kind="face",
            transform=_t((0.0, 0.0, -thickness_m / 2.0), (math.pi, 0.0, 0.0)),
            designation="flat face",
        ),
    ]
    return CatalogPart(
        id=part_id or f"panel_{int(round(width_m * 1000))}x{int(round(depth_m * 1000))}",
        name=f"Panel {width_m * 1000:.0f} x {depth_m * 1000:.0f} x {thickness_m * 1000:.0f} mm",
        category="panel",
        standard="flat sheet stock",
        material=material,
        solids=solids,
        ports=ports,
        parameters={
            "width_m": width_m,
            "depth_m": depth_m,
            "thickness_m": thickness_m,
        },
    )


def linkage_bar(
    length_m: float,
    *,
    width_m: float = 0.016,
    thickness_m: float = 0.008,
    part_id: str | None = None,
) -> CatalogPart:
    """A planar linkage link: bar along +X with hinge faces at each end.

    Port ``+Z`` is the revolute axis (out of the XY plane). Length is centre
    distance between pivot ports.
    """

    if length_m <= 0:
        raise ValueError("linkage bar length must be positive")
    half = length_m / 2.0
    solids = [
        Solid(
            shape="box",
            size_m=(length_m, width_m, thickness_m),
            color_hex=ALUMINIUM,
            material="6061-T6 aluminium",
        )
    ]
    ports = [
        Port(
            id="pivot_a",
            kind="face",
            transform=_t((-half, 0.0, 0.0)),
            designation="hinge A",
        ),
        Port(
            id="pivot_b",
            kind="face",
            transform=_t((half, 0.0, 0.0)),
            designation="hinge B",
        ),
    ]
    return CatalogPart(
        id=part_id or f"linkage_bar_{int(round(length_m * 1000))}mm",
        name=f"Linkage bar {length_m * 1000:.0f} mm",
        category="structure",
        standard="planar linkage link",
        material="6061-T6 aluminium",
        solids=solids,
        ports=ports,
        parameters={
            "length_m": length_m,
            "width_m": width_m,
            "thickness_m": thickness_m,
        },
    )


# ------------------------------------------------------------------ #
# Fasteners
# ------------------------------------------------------------------ #


def socket_head_screw(
    size: str = "M5", length_m: float = 0.012, *, part_id: str | None = None
) -> CatalogPart:
    """ISO 4762 / DIN 912 socket head cap screw."""

    if size not in SOCKET_HEAD_CAP_SCREW:
        raise ValueError(f"unknown screw size {size!r}; expected {sorted(SOCKET_HEAD_CAP_SCREW)}")
    spec = SOCKET_HEAD_CAP_SCREW[size]
    head_h = spec["head_h"]
    solids = [
        Solid(
            shape="cylinder",
            radius_m=spec["head_d"] / 2.0,
            height_m=head_h,
            transform=_t((0.0, 0.0, head_h / 2.0)),
            color_hex=BLACK_OXIDE,
            material="carbon steel",
        ),
        # The hex socket, sunk into the head.
        Solid(
            shape="cylinder",
            radius_m=spec["socket"] / 2.0,
            height_m=head_h * 0.6,
            segments=6,
            transform=_t((0.0, 0.0, head_h - head_h * 0.28)),
            color_hex="#1B1E21",
            material="carbon steel",
        ),
        Solid(
            shape="cylinder",
            radius_m=spec["shank"] / 2.0,
            height_m=length_m,
            transform=_t((0.0, 0.0, -length_m / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    ports = [
        Port(
            id="head",
            kind="face",
            transform=_t((0.0, 0.0, head_h)),
            designation=size,
        ),
        Port(
            id="thread",
            kind="clearance_hole",
            transform=_t((0.0, 0.0, 0.0), (math.pi, 0.0, 0.0)),
            designation=size,
            parameters={"length_m": length_m},
        ),
    ]
    part = CatalogPart(
        id=part_id or f"screw_{size.lower()}x{int(round(length_m * 1000))}",
        name=f"Socket head cap screw {size} x {length_m * 1000:.0f} mm",
        category="fastener",
        standard="ISO 4762 (DIN 912)",
        material="carbon steel",
        solids=solids,
        ports=ports,
        parameters={"size": size, "length_m": length_m, **spec},
    )

    # Head + shank + hex pocket from ISO 4762 numbers already in the table.
    # Thread helix is not drawn.
    from .detail import modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, Segment, Loop, circle

    socket_r = spec["socket"] / 2.0
    hex_pts = [
        (
            socket_r * math.cos(index * math.pi / 3.0 + math.pi / 6.0),
            socket_r * math.sin(index * math.pi / 3.0 + math.pi / 6.0),
        )
        for index in range(6)
    ]
    hex_loop = Loop(
        start=hex_pts[0],
        segments=[Segment(to=hex_pts[(index + 1) % 6]) for index in range(6)],
    )
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="carbon steel",
        colour_hex=BLACK_OXIDE,
        sketches=[
            Sketch(
                id="head",
                outer=circle(spec["head_d"] / 2.0),
                offset_m=0.0,
            ),
            Sketch(
                id="socket",
                outer=hex_loop,
                offset_m=head_h * 0.45,
            ),
            Sketch(
                id="shank",
                outer=circle(spec["shank"] / 2.0),
                offset_m=-length_m,
            ),
        ],
        features=[
            Feature(id="head", kind="pad", sketch="head", depth_m=head_h),
            Feature(
                id="socket",
                kind="pocket",
                sketch="socket",
                depth_m=head_h * 0.6,
            ),
            Feature(id="shank", kind="pad", sketch="shank", depth_m=length_m),
        ],
    )
    return modelled(part, design, builder="socket_head_screw")


def hex_nut(size: str = "M5", *, part_id: str | None = None) -> CatalogPart:
    """DIN 934 hex nut. A six-segment cylinder is exactly a hex prism."""

    if size not in HEX_NUT:
        raise ValueError(f"unknown nut size {size!r}; expected {sorted(HEX_NUT)}")
    spec = HEX_NUT[size]
    across_corners = spec["across_flats"] / math.cos(math.pi / 6)
    bore = SOCKET_HEAD_CAP_SCREW[size]["shank"] / 2.0
    solids = [
        Solid(
            shape="cylinder",
            radius_m=across_corners / 2.0,
            height_m=spec["height"],
            segments=6,
            color_hex=STEEL,
            material="carbon steel",
        ),
        Solid(
            shape="cylinder",
            radius_m=bore,
            height_m=spec["height"] * 1.02,
            color_hex="#1B1E21",
            material="carbon steel",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"nut_{size.lower()}",
        name=f"Hex nut {size}",
        category="fastener",
        standard="DIN 934",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="face",
                kind="tapped_hole",
                transform=_t((0.0, 0.0, spec["height"] / 2.0)),
                designation=size,
            )
        ],
        parameters={"size": size, **spec},
    )

    # Hex prism + bore from DIN 934 across-flats / height. Thread form is not
    # drawn — only the published envelope.
    from .detail import modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, Segment, Loop, circle

    hex_r = across_corners / 2.0
    hex_pts = [
        (hex_r * math.cos(index * math.pi / 3.0), hex_r * math.sin(index * math.pi / 3.0))
        for index in range(6)
    ]
    hex_loop = Loop(
        start=hex_pts[0],
        segments=[Segment(to=hex_pts[(index + 1) % 6]) for index in range(6)],
    )
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="carbon steel",
        colour_hex=STEEL,
        sketches=[
            Sketch(
                id="nut",
                outer=hex_loop,
                inner=[circle(bore)],
                offset_m=-spec["height"] / 2.0,
            )
        ],
        features=[
            Feature(id="body", kind="pad", sketch="nut", depth_m=spec["height"]),
        ],
    )
    return modelled(part, design, builder="hex_nut")


def tee_nut(size: str = "M5", profile: str = "2020", *, part_id: str | None = None) -> CatalogPart:
    """A drop-in T-nut for a T-slot profile."""

    spec = TSLOT_PROFILES[profile]
    slot = spec["slot"]
    body_w = slot * 1.75
    solids = [
        Solid(
            shape="box",
            size_m=(body_w, 0.010, 0.0025),
            color_hex=STEEL,
            material="carbon steel",
        ),
        Solid(
            shape="box",
            size_m=(slot * 0.92, 0.006, 0.003),
            transform=_t((0.0, 0.0, 0.0027)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"tee_nut_{size.lower()}_{profile}",
        name=f"T-nut {size} for {profile}",
        category="fastener",
        standard=f"drop-in T-nut, {slot * 1000:.1f} mm slot",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="thread",
                kind="tapped_hole",
                transform=_t((0.0, 0.0, 0.0045)),
                designation=size,
            )
        ],
        parameters={"size": size, "profile": profile},
    )

    # Cross-section from the same slot-derived widths the collision proxies use.
    # Tapped hole is a cylindrical cut from the designation shank, not a thread.
    from .detail import modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, rectangle

    shank = SOCKET_HEAD_CAP_SCREW.get(size, {"shank": 0.005})["shank"]
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="carbon steel",
        colour_hex=STEEL,
        sketches=[
            Sketch(
                id="flange",
                outer=rectangle(body_w, 0.010),
                offset_m=-0.00125,
            ),
            Sketch(
                id="stem",
                outer=rectangle(slot * 0.92, 0.006),
                offset_m=0.00125,
            ),
        ],
        features=[
            Feature(id="flange", kind="pad", sketch="flange", depth_m=0.0025),
            Feature(id="stem", kind="pad", sketch="stem", depth_m=0.003),
            Feature(
                id="thread",
                kind="hole",
                holes=[
                    {
                        "diameter_m": shank,
                        "x_m": 0.0,
                        "y_m": 0.0,
                        "designation": size,
                    }
                ],
            ),
        ],
    )
    return modelled(part, design, builder="tee_nut")


def washer(size: str = "M5", *, part_id: str | None = None) -> CatalogPart:
    """DIN 125 flat washer."""

    shank = SOCKET_HEAD_CAP_SCREW[size]["shank"]
    outer = shank * 2.2
    solids = [
        Solid(
            shape="tube",
            radius_m=outer / 2.0,
            inner_radius_m=shank / 2.0 * 1.08,
            height_m=0.001,
            color_hex=STEEL,
            material="stainless A2",
        )
    ]
    part = CatalogPart(
        id=part_id or f"washer_{size.lower()}",
        name=f"Flat washer {size}",
        category="fastener",
        standard="DIN 125",
        material="stainless A2",
        solids=solids,
        parameters={"size": size},
    )

    from .detail import modelled, turned_design

    design = turned_design(
        f"{part.id}_brep",
        part.name,
        outer_m=outer,
        bore_m=shank * 1.08,
        length_m=0.001,
        material="stainless A2",
        colour_hex=STEEL,
    )
    design.sketches[0].offset_m = -0.0005
    return modelled(part, design, builder="washer")


# ------------------------------------------------------------------ #
# Bearings and motion
# ------------------------------------------------------------------ #


def ball_bearing(designation: str = "608-2RS", *, part_id: str | None = None) -> CatalogPart:
    """A sealed deep-groove ball bearing."""

    if designation not in BEARINGS:
        raise ValueError(f"unknown bearing {designation!r}; expected {sorted(BEARINGS)}")
    spec = BEARINGS[designation]
    outer_r = spec["outer"] / 2.0
    bore_r = spec["bore"] / 2.0
    width = spec["width"]
    # Race thickness must come from the radial section, not a fixed fraction
    # of the outside diameter: thin-section bearings (6802 is 15 x 24) would
    # otherwise have their inner and outer races overlap.
    section = outer_r - bore_r
    race = section * 0.22
    solids = [
        Solid(
            shape="tube",
            radius_m=outer_r,
            inner_radius_m=outer_r - race,
            height_m=width,
            segments=28,
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
        Solid(
            shape="tube",
            radius_m=bore_r + race,
            inner_radius_m=bore_r,
            height_m=width,
            segments=24,
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
        Solid(
            shape="tube",
            radius_m=outer_r - race,
            inner_radius_m=bore_r + race,
            height_m=width * 0.72,
            segments=28,
            color_hex=RUBBER,
            material="NBR rubber",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"bearing_{designation.split('-')[0]}",
        name=f"Ball bearing {designation}",
        category="bearing",
        standard=f"{designation} deep-groove, "
        f"{spec['bore'] * 1000:.0f} x {spec['outer'] * 1000:.0f} x "
        f"{spec['width'] * 1000:.0f} mm",
        material="bearing steel",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                designation=f"{spec['bore'] * 1000:.0f} mm",
                parameters={"diameter_m": spec["bore"]},
            )
        ],
        parameters={"designation": designation, **spec},
    )

    # Envelope ring from published OD / bore / width only. Race section and
    # ball count are not catalogue numbers here, so they are not drawn.
    from .detail import modelled, turned_design

    design = turned_design(
        f"{part.id}_brep",
        part.name,
        outer_m=spec["outer"],
        bore_m=spec["bore"],
        length_m=spec["width"],
        material="bearing steel",
        colour_hex=BEARING_STEEL,
        chamfer_m=min(0.0003, spec["width"] * 0.08),
    )
    design.sketches[0].offset_m = -spec["width"] / 2.0
    return modelled(part, design, builder="ball_bearing")


def linear_rail(
    length_m: float, series: str = "MGN12", *, part_id: str | None = None
) -> CatalogPart:
    """A profiled linear guide rail with counterbored mounting holes."""

    if series not in LINEAR_GUIDES:
        raise ValueError(f"unknown guide series {series!r}; expected {sorted(LINEAR_GUIDES)}")
    spec = LINEAR_GUIDES[series]
    width, height = spec["rail_w"], spec["rail_h"]
    pitch = 0.025
    count = max(2, int(length_m // pitch))
    solids = [
        Solid(
            shape="box",
            size_m=(length_m, width, height * 0.72),
            transform=_t((0.0, 0.0, -height * 0.14)),
            color_hex=STEEL,
            material="carbon steel",
        ),
        Solid(
            shape="box",
            size_m=(length_m, width * 0.78, height * 0.32),
            transform=_t((0.0, 0.0, height * 0.34)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    start = -(count - 1) * pitch / 2.0
    for index in range(count):
        solids.append(
            Solid(
                shape="cylinder",
                radius_m=spec["screw"] * 0.9,
                height_m=height * 0.4,
                transform=_t((start + index * pitch, 0.0, height * 0.34)),
                color_hex="#22262A",
                material="carbon steel",
            )
        )
    part = CatalogPart(
        id=part_id or f"rail_{series.lower()}_{int(round(length_m * 1000))}mm",
        name=f"{series} linear rail, {length_m * 1000:.0f} mm",
        category="linear_motion",
        standard=f"{series} profiled rail, {width * 1000:.0f} mm wide",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=_t((0.0, 0.0, -height / 2.0), (math.pi, 0.0, 0.0)),
                designation=series,
            ),
            Port(
                id="running",
                kind="face",
                transform=_t((0.0, 0.0, height / 2.0)),
                designation=series,
            ),
        ],
        parameters={"series": series, "length_m": length_m, "hole_count": count},
    )

    # Display BREP from published envelope + the same mounting pitch the
    # collision proxies already use. Raceway section is not in LINEAR_GUIDES,
    # so it is not invented here.
    from .detail import modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, rectangle

    holes = [
        {
            "diameter_m": spec["screw"] * 1.8,
            "x_m": start + index * pitch,
            "y_m": 0.0,
            "designation": f"M{int(spec['screw'] * 1000)} counterbore",
        }
        for index in range(count)
    ]
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="carbon steel",
        colour_hex=STEEL,
        sketches=[
            Sketch(
                id="rail",
                outer=rectangle(length_m, width),
                offset_m=-height / 2.0,
            )
        ],
        features=[
            Feature(id="pad", kind="pad", sketch="rail", depth_m=height),
            Feature(id="mount_holes", kind="hole", holes=holes),
        ],
    )
    return modelled(part, design, builder="linear_rail")


def linear_carriage(series: str = "MGN12", *, part_id: str | None = None) -> CatalogPart:
    """A linear guide carriage block with end seals and tapped top holes."""

    spec = LINEAR_GUIDES[series]
    width, length, height = spec["car_w"], spec["car_l"], spec["car_h"]
    solids = [
        Solid(
            shape="box",
            size_m=(length * 0.78, width, height),
            color_hex="#C9D0D8",
            material="carbon steel",
        ),
        Solid(
            shape="box",
            size_m=(length * 0.11, width * 0.98, height * 0.9),
            transform=_t((length * 0.445, 0.0, 0.0)),
            color_hex=BLACK_OXIDE,
            material="NBR rubber",
        ),
        Solid(
            shape="box",
            size_m=(length * 0.11, width * 0.98, height * 0.9),
            transform=_t((-length * 0.445, 0.0, 0.0)),
            color_hex=BLACK_OXIDE,
            material="NBR rubber",
        ),
    ]
    for sx in (-1, 1):
        for sy in (-1, 1):
            solids.append(
                Solid(
                    shape="cylinder",
                    radius_m=spec["screw"] / 2.0,
                    height_m=0.002,
                    segments=12,
                    transform=_t((sx * length * 0.22, sy * width * 0.29, height / 2.0)),
                    color_hex="#22262A",
                    material="carbon steel",
                )
            )
    part = CatalogPart(
        id=part_id or f"carriage_{series.lower()}h",
        name=f"{series}H linear carriage",
        category="linear_motion",
        standard=f"{series}H long-body carriage",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="top",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, height / 2.0)),
                designation=f"{series}H top pattern",
                parameters={"thread": f"M{int(spec['screw'] * 1000)}"},
            )
        ],
        parameters={"series": series, **spec},
    )

    from .detail import hole_grid, modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, rectangle

    # Top hole spacing matches the collision-proxy pattern already drawn.
    pitch_x, pitch_y = length * 0.44, width * 0.58
    holes = hole_grid(
        [(sx * pitch_x / 2.0, sy * pitch_y / 2.0) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)],
        spec["screw"],
    )
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="carbon steel",
        colour_hex="#C9D0D8",
        sketches=[
            Sketch(
                id="body",
                outer=rectangle(length, width),
                offset_m=-height / 2.0,
            )
        ],
        features=[
            Feature(id="pad", kind="pad", sketch="body", depth_m=height),
            Feature(id="top_holes", kind="hole", holes=holes),
        ],
    )
    return modelled(part, design, builder="linear_carriage")


def gt2_pulley(
    teeth: int = 20, bore_m: float = 0.005, *, part_id: str | None = None
) -> CatalogPart:
    """A GT2 timing pulley with flanges. Pitch radius = teeth * 2 mm / 2 pi."""

    pitch_radius = teeth * 0.002 / (2 * math.pi)
    flange_radius = pitch_radius + 0.0018
    solids = [
        Solid(
            shape="cylinder",
            radius_m=pitch_radius,
            height_m=0.0075,
            segments=teeth,
            color_hex="#B9BFC6",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="cylinder",
            radius_m=flange_radius,
            height_m=0.001,
            segments=28,
            transform=_t((0.0, 0.0, 0.0043)),
            color_hex="#B9BFC6",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="cylinder",
            radius_m=flange_radius,
            height_m=0.001,
            segments=28,
            transform=_t((0.0, 0.0, -0.0043)),
            color_hex="#B9BFC6",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="tube",
            radius_m=bore_m / 2.0 + 0.0025,
            inner_radius_m=bore_m / 2.0,
            height_m=0.013,
            segments=20,
            transform=_t((0.0, 0.0, -0.0035)),
            color_hex="#A2A9B1",
            material="6061-T6 aluminium",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"pulley_gt2_{teeth}t",
        name=f"GT2 pulley, {teeth} tooth, {bore_m * 1000:.0f} mm bore",
        category="transmission",
        standard=f"GT2 2 mm pitch, {teeth} T, 6 mm belt",
        material="6061-T6 aluminium",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                designation=f"{bore_m * 1000:.0f} mm",
                parameters={"diameter_m": bore_m},
            )
        ],
        parameters={
            "teeth": teeth,
            "pitch_diameter_m": 2 * pitch_radius,
            "bore_m": bore_m,
        },
    )

    from .detail import modelled
    from .features import Feature, PartDesign
    from .profiles import gt2_pulley_loop
    from .sketch import Sketch, circle

    # Belt land between two flanges: three pads stacked, so the flanges are
    # geometry the belt is actually retained by rather than discs floating
    # alongside it.
    land = 0.0075
    flange = 0.001
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="6061-T6 aluminium",
        colour_hex="#B9BFC6",
        sketches=[
            # Stacked by sketch offset -- a pad grows from its own plane, so
            # the plane is where the stacking happens.
            Sketch(id="lower", outer=circle(flange_radius), inner=[circle(bore_m / 2.0)]),
            Sketch(
                id="teeth",
                offset_m=flange,
                outer=gt2_pulley_loop(teeth),
                inner=[circle(bore_m / 2.0)],
            ),
            Sketch(
                id="upper",
                offset_m=flange + land,
                outer=circle(flange_radius),
                inner=[circle(bore_m / 2.0)],
            ),
        ],
        features=[
            Feature(id="lower_flange", kind="pad", sketch="lower", depth_m=flange),
            Feature(id="belt_land", kind="pad", sketch="teeth", depth_m=land),
            Feature(id="upper_flange", kind="pad", sketch="upper", depth_m=flange),
        ],
    )
    return modelled(
        part,
        design,
        builder="gt2_pulley",
        parameters={"flange_diameter_m": 2 * flange_radius, "belt_width_m": 0.006},
    )


def lead_screw(
    length_m: float,
    diameter_m: float = 0.008,
    lead_m: float = 0.002,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A trapezoidal lead screw (T8 by default)."""

    solids = [
        Solid(
            shape="cylinder",
            radius_m=diameter_m / 2.0,
            height_m=length_m,
            segments=20,
            transform=_t((0.0, 0.0, 0.0), (0.0, HALF_PI, 0.0)),
            color_hex=STEEL,
            material="stainless A2",
        )
    ]
    return CatalogPart(
        id=part_id or f"leadscrew_t{int(diameter_m * 1000)}_{int(round(length_m * 1000))}mm",
        name=f"T{int(diameter_m * 1000)} lead screw, {length_m * 1000:.0f} mm",
        category="transmission",
        standard=f"T{int(diameter_m * 1000)} trapezoidal, {lead_m * 1000:.0f} mm lead",
        material="stainless A2",
        solids=solids,
        parameters={"length_m": length_m, "diameter_m": diameter_m, "lead_m": lead_m},
    )


# ------------------------------------------------------------------ #
# Actuation
# ------------------------------------------------------------------ #


def stepper_motor(
    frame: str = "NEMA17",
    body_length_m: float = 0.048,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A stepper motor with its pilot boss and output shaft."""

    if frame not in NEMA_FRAMES:
        raise ValueError(f"unknown motor frame {frame!r}; expected {sorted(NEMA_FRAMES)}")
    spec = NEMA_FRAMES[frame]
    size = spec["frame"]
    half = size / 2.0
    stack = body_length_m * 0.82
    # The lamination stack is a square with its corners cut away — that chamfer
    # is what stops a stepper reading as a black cube, and every real NEMA
    # frame has it because the stator is round inside a square envelope. Drawn
    # as a cylinder just larger than the half-width so the flats show through
    # at the sides and the corners are relieved.
    # One solid, not three overlapping ones. An eight-segment cylinder *is* an
    # octagonal prism, and the circumradius that puts its flats at +/- half is
    # half / cos(pi/8). Overlapping a cylinder with two crossed boxes gives the
    # same silhouette and triple-counts the volume: it took the estimated mass
    # of a NEMA17 from 556 g to 1365 g against a real 350.
    solids = [
        Solid(
            shape="cylinder",
            radius_m=half / math.cos(math.pi / 8.0),
            height_m=stack,
            segments=8,
            transform=_t((0.0, 0.0, 0.0), (0.0, 0.0, math.pi / 8.0)),
            color_hex="#2E3439",
            material="electrical steel",
        ),
        Solid(
            shape="box",
            size_m=(size, size, body_length_m * 0.09),
            transform=_t((0.0, 0.0, body_length_m * 0.455)),
            color_hex="#8E959D",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="box",
            size_m=(size, size, body_length_m * 0.09),
            transform=_t((0.0, 0.0, -body_length_m * 0.455)),
            color_hex="#8E959D",
            material="6061-T6 aluminium",
        ),
        # Cable gland stub on the rear cap: small, but it is the feature that
        # tells you which end is which at a glance.
        Solid(
            shape="cylinder",
            radius_m=size * 0.075,
            height_m=size * 0.16,
            segments=12,
            transform=_t(
                (half * 0.55, 0.0, -body_length_m * 0.5 - size * 0.08),
            ),
            color_hex="#1A1D20",
            material="nylon",
        ),
        Solid(
            shape="cylinder",
            radius_m=spec["boss_d"] / 2.0,
            height_m=0.002,
            transform=_t((0.0, 0.0, body_length_m / 2.0 + 0.001)),
            color_hex="#8E959D",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="cylinder",
            radius_m=spec["shaft_d"] / 2.0,
            height_m=spec["shaft_l"],
            segments=18,
            transform=_t((0.0, 0.0, body_length_m / 2.0 + 0.002 + spec["shaft_l"] / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    bolt = spec["bolt"] / 2.0
    for x_sign in (-1.0, 1.0):
        for y_sign in (-1.0, 1.0):
            solids.append(
                Solid(
                    shape="cylinder",
                    radius_m=size * 0.055,
                    height_m=body_length_m * 0.05,
                    segments=10,
                    transform=_t(
                        (bolt * x_sign, bolt * y_sign, body_length_m * 0.5 + body_length_m * 0.025)
                    ),
                    color_hex="#8E959D",
                    material="6061-T6 aluminium",
                )
            )
    ports = [
        Port(
            id="mount",
            kind="bolt_pattern",
            transform=_t((0.0, 0.0, body_length_m / 2.0)),
            designation=frame,
            parameters={
                "square_spacing_m": spec["bolt"],
                "thread": "M3" if frame != "NEMA23" else "M5",
                "pilot_diameter_m": spec["boss_d"],
            },
        ),
        Port(
            id="shaft",
            kind="shaft",
            transform=_t((0.0, 0.0, body_length_m / 2.0 + 0.002 + spec["shaft_l"])),
            designation=f"{spec['shaft_d'] * 1000:.2f} mm",
            parameters={"diameter_m": spec["shaft_d"], "fit": "H7/k6"},
        ),
        Port(
            id="leads",
            kind="power_in",
            transform=_t((0.0, size / 2.0, -body_length_m / 2.0)),
            designation="4-wire bipolar",
        ),
    ]
    # Rated phase current by frame, which is what sizes the driver and the
    # supply. These are the usual ratings for the frame, not a product claim.
    rated = {
        "NEMA11": 0.7,
        "NEMA14": 1.0,
        "NEMA17": 1.5,
        "NEMA23": 2.8,
        "NEMA34": 4.0,
    }[frame]
    part = CatalogPart(
        id=part_id or f"stepper_{frame.lower()}",
        name=f"{frame} stepper motor, {body_length_m * 1000:.0f} mm body",
        category="actuation",
        standard=f"{frame} mounting, {spec['bolt'] * 1000:.1f} mm bolt circle",
        material="electrical steel",
        solids=solids,
        ports=ports,
        parameters={
            "frame": frame,
            "body_length_m": body_length_m,
            "holding_nm": spec["holding_nm"],
            # Holding torque is not a continuous thermal rating.
            "continuous_torque_nm": None,
            "continuous_torque_status": "missing",
            "electrical": {
                "role": "load",
                "current_a": rated,
                "voltage_v": 24.0,
                "needs_driver": True,
            },
            # Spec uses key ``frame`` for the square size in metres — rename so
            # it cannot overwrite the NEMA designation the builder needs.
            "frame_size_m": spec["frame"],
            "bolt": spec["bolt"],
            "boss_d": spec["boss_d"],
            "shaft_d": spec["shaft_d"],
            "shaft_l": spec["shaft_l"],
        },
    )

    # Display from NEMA_FRAMES numbers only: rounded stack, end caps, pilot,
    # shaft, face bolt holes. No windings or connector inventing.
    from .detail import bolt_circle, modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, circle, rectangle, rounded_rectangle

    cap_h = body_length_m * 0.09
    stack_h = body_length_m * 0.82
    corner = size * 0.12
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="electrical steel",
        colour_hex="#2E3439",
        sketches=[
            Sketch(
                id="stack",
                outer=rounded_rectangle(size, size, corner),
                offset_m=-stack_h / 2.0,
            ),
            Sketch(
                id="front_cap",
                outer=rectangle(size, size),
                offset_m=body_length_m * 0.455 - cap_h / 2.0,
            ),
            Sketch(
                id="rear_cap",
                outer=rectangle(size, size),
                offset_m=-body_length_m * 0.455 - cap_h / 2.0,
            ),
            Sketch(
                id="boss",
                outer=circle(spec["boss_d"] / 2.0),
                offset_m=body_length_m / 2.0,
            ),
            Sketch(
                id="shaft",
                outer=circle(spec["shaft_d"] / 2.0),
                offset_m=body_length_m / 2.0 + 0.002,
            ),
        ],
        features=[
            Feature(id="stack", kind="pad", sketch="stack", depth_m=stack_h),
            Feature(id="front", kind="pad", sketch="front_cap", depth_m=cap_h),
            Feature(id="rear", kind="pad", sketch="rear_cap", depth_m=cap_h),
            Feature(id="boss", kind="pad", sketch="boss", depth_m=0.002),
            Feature(id="shaft", kind="pad", sketch="shaft", depth_m=spec["shaft_l"]),
            Feature(
                id="face_bolts",
                kind="hole",
                holes=bolt_circle(
                    4,
                    spec["bolt"] * math.sqrt(2.0),
                    0.0035 if frame != "NEMA23" else 0.0055,
                ),
            ),
        ],
    )
    return modelled(part, design, builder="stepper_motor")


def stepper_driver(current_a: float = 2.0, *, part_id: str | None = None) -> CatalogPart:
    """A stepper driver module on the common 20 x 15 mm pin-header footprint."""

    body = (0.020, 0.015, 0.0016)
    solids = [
        Solid(shape="box", size_m=body, color_hex="#3A5A45", material="FR-4"),
        Solid(
            shape="box",
            size_m=(0.009, 0.009, 0.005),
            transform=_t((0.0, 0.0, 0.0033)),
            color_hex="#2E3439",
            material="ABS",
        ),
        Solid(
            shape="box",
            size_m=(0.010, 0.010, 0.006),
            transform=_t((0.0, 0.0, -0.0038)),
            color_hex="#8E959D",
            material="6061-T6 aluminium",
        ),
    ]
    return CatalogPart(
        id=part_id or f"stepper_driver_{current_a:g}a",
        name=f"Stepper driver module, {current_a:g} A",
        category="hardware",
        standard="20 x 15 mm stepper driver module, 16-pin header",
        material="FR-4",
        solids=solids,
        ports=[
            Port(
                id="power",
                kind="power_in",
                transform=_t((-0.008, 0.0, 0.001)),
                designation="motor supply",
            ),
            Port(
                id="motor",
                kind="power_out",
                transform=_t((0.008, 0.0, 0.001)),
                designation="4-wire bipolar",
            ),
            Port(
                id="step_dir",
                kind="signal_in",
                transform=_t((0.0, 0.006, 0.001)),
                designation="step/dir",
            ),
        ],
        parameters={
            "current_a": current_a,
            "electrical": {
                "role": "driver",
                "current_a": 0.05,
                "voltage_v": 24.0,
                "switched_a": current_a,
            },
        },
    )


def power_supply(
    voltage_v: float = 24.0, watts: float = 350.0, *, part_id: str | None = None
) -> CatalogPart:
    """An enclosed switching supply, in the usual perforated steel case."""

    # A perforated steel shell around mostly air, not a billet: modelled solid
    # it weighed 5.8 kg against a real 350 W supply's ~1 kg, and dominated the
    # mass of anything it was bolted to.
    length, width, height = 0.215, 0.115, 0.030
    wall = 0.0012
    solids = [
        Solid(
            shape="box",
            size_m=(length, width, wall),
            transform=_t((0.0, 0.0, (height - wall) / 2.0)),
            color_hex="#B9BFC6",
            material="carbon steel",
        ),
        Solid(
            shape="box",
            size_m=(length, width, wall),
            transform=_t((0.0, 0.0, -(height - wall) / 2.0)),
            color_hex="#B9BFC6",
            material="carbon steel",
        ),
        Solid(
            shape="box",
            size_m=(length, wall, height),
            transform=_t((0.0, (width - wall) / 2.0, 0.0)),
            color_hex="#B9BFC6",
            material="carbon steel",
        ),
        Solid(
            shape="box",
            size_m=(length, wall, height),
            transform=_t((0.0, -(width - wall) / 2.0, 0.0)),
            color_hex="#B9BFC6",
            material="carbon steel",
        ),
        Solid(
            shape="box",
            size_m=(wall, width, height),
            transform=_t((-(length - wall) / 2.0, 0.0, 0.0)),
            color_hex="#B9BFC6",
            material="carbon steel",
        ),
        # The transformer and heatsinks, lumped.
        Solid(
            shape="box",
            size_m=(0.070, 0.070, 0.022),
            transform=_t((-0.040, 0.0, 0.0)),
            color_hex="#4A4038",
            material="electrical steel",
        ),
        Solid(
            shape="box",
            size_m=(0.012, 0.100, 0.014),
            transform=_t((0.1035, 0.0, 0.0)),
            color_hex="#2E3439",
            material="ABS",
        ),
    ]
    return CatalogPart(
        id=part_id or f"psu_{int(voltage_v)}v_{int(watts)}w",
        name=f"Switching power supply, {voltage_v:g} V {watts:g} W",
        category="hardware",
        standard=f"enclosed switching supply, {voltage_v:g} V DC, {watts:g} W class",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="dc_out",
                kind="power_out",
                transform=_t((0.1035, 0.02, 0.0)),
                designation=f"{voltage_v:g} V DC",
            ),
            Port(
                id="ac_in", kind="power_in", transform=_t((0.1035, -0.03, 0.0)), designation="mains"
            ),
            Port(
                id="mount",
                kind="clearance_hole",
                transform=_t((0.0, -0.0575, 0.0), (HALF_PI, 0.0, 0.0)),
                designation="M4",
                parameters={"diameter_m": 0.0045},
            ),
        ],
        parameters={
            "voltage_v": voltage_v,
            "watts": watts,
            "electrical": {
                "role": "source",
                "voltage_v": voltage_v,
                "capacity_a": round(watts / voltage_v, 3),
            },
        },
    )


def caster(diameter_m: float = 0.050, *, part_id: str | None = None) -> CatalogPart:
    """A swivel caster with a mounting plate."""

    plate = 0.004
    solids = [
        Solid(
            shape="box",
            size_m=(0.040, 0.040, plate),
            transform=_t((0.0, 0.0, -plate / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
        Solid(
            shape="box",
            size_m=(0.020, 0.030, diameter_m * 0.6),
            transform=_t((0.0, 0.0, -plate - diameter_m * 0.3)),
            color_hex=STEEL,
            material="carbon steel",
        ),
        Solid(
            shape="cylinder",
            radius_m=diameter_m / 2.0,
            height_m=0.018,
            transform=_t(
                (0.0, 0.0, -plate - diameter_m * 0.6 - diameter_m / 2.0 + 0.008),
                (HALF_PI, 0.0, 0.0),
            ),
            color_hex=RUBBER,
            material="NBR rubber",
        ),
    ]
    return CatalogPart(
        id=part_id or f"caster_{int(round(diameter_m * 1000))}mm",
        name=f"Swivel caster, {diameter_m * 1000:.0f} mm wheel",
        category="hardware",
        standard="top-plate swivel caster",
        material="carbon steel",
        solids=solids,
        ports=[Port(id="plate", kind="face", designation="40 x 40 mm top plate")],
        parameters={"wheel_diameter_m": diameter_m},
    )


def levelling_foot(thread: str = "M8", *, part_id: str | None = None) -> CatalogPart:
    """An adjustable levelling foot."""

    solids = [
        Solid(
            shape="cone",
            radius_m=0.018,
            top_radius_m=0.015,
            height_m=0.008,
            segments=24,
            transform=_t((0.0, 0.0, 0.004)),
            color_hex=RUBBER,
            material="NBR rubber",
        ),
        Solid(
            shape="cylinder",
            radius_m=SOCKET_HEAD_CAP_SCREW[thread]["shank"] / 2.0,
            height_m=0.030,
            segments=16,
            transform=_t((0.0, 0.0, 0.023)),
            color_hex=STEEL,
            material="stainless A2",
        ),
    ]
    return CatalogPart(
        id=part_id or f"foot_{thread.lower()}",
        name=f"Levelling foot {thread}",
        category="hardware",
        standard=f"{thread} adjustable foot with rubber pad",
        material="stainless A2",
        solids=solids,
        ports=[
            Port(
                id="stud",
                kind="clearance_hole",
                transform=_t((0.0, 0.0, 0.038)),
                designation=thread,
            )
        ],
        parameters={"thread": thread},
    )


# ------------------------------------------------------------------ #
# Structural stock beyond T-slot
# ------------------------------------------------------------------ #


def _hex(
    across_flats: float, height: float, transform: Transform, colour: str, material: str
) -> Solid:
    """A hex prism. Six segments of a cylinder *is* a hexagon, exactly."""

    return Solid(
        shape="cylinder",
        radius_m=across_flats / 2.0 / math.cos(math.pi / 6),
        height_m=height,
        segments=6,
        transform=transform,
        color_hex=colour,
        material=material,
    )


def _ends(length_m: float, designation: str = "M5", depth_m: float = 0.012) -> list[Port]:
    """The two cut ends of a length of stock, running along local +Z."""

    return [
        Port(
            id=name,
            kind="tapped_hole",
            transform=_t(
                (0.0, 0.0, sign * length_m / 2.0),
                (0.0, 0.0, 0.0) if sign > 0 else (math.pi, 0.0, 0.0),
            ),
            designation=designation,
            parameters={"depth_m": depth_m},
        )
        for name, sign in (("end_a", -1), ("end_b", 1))
    ]


def angle_profile(
    length_m: float,
    leg_m: float = 0.025,
    thickness_m: float = 0.003,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """Equal-leg aluminium angle, cut to length and run along local +Z.

    The corner is where the two legs overlap; the union mass integrator
    de-duplicates it rather than counting the corner twice.
    """

    solids = [
        Solid(
            shape="box",
            size_m=(leg_m, thickness_m, length_m),
            transform=_t((leg_m / 2.0, thickness_m / 2.0, 0.0)),
            color_hex=ALUMINIUM,
            material="6063-T5 aluminium",
        ),
        Solid(
            shape="box",
            size_m=(thickness_m, leg_m, length_m),
            transform=_t((thickness_m / 2.0, leg_m / 2.0, 0.0)),
            color_hex=ALUMINIUM,
            material="6063-T5 aluminium",
        ),
    ]
    ports = [
        Port(
            id="face_x",
            kind="face",
            transform=Transform.from_basis(
                x_axis=(0.0, 0.0, 1.0),
                z_axis=(0.0, -1.0, 0.0),
                position=(leg_m / 2.0, 0.0, 0.0),
            ),
            designation="outer face",
        ),
        Port(
            id="face_y",
            kind="face",
            transform=Transform.from_basis(
                x_axis=(0.0, 0.0, 1.0),
                z_axis=(-1.0, 0.0, 0.0),
                position=(0.0, leg_m / 2.0, 0.0),
            ),
            designation="outer face",
        ),
        *_ends(length_m),
    ]
    return CatalogPart(
        id=part_id
        or f"angle_{int(round(leg_m * 1000))}x"
        f"{int(round(thickness_m * 1000))}_{int(round(length_m * 1000))}mm",
        name=f"Aluminium angle {leg_m * 1000:.0f} x {leg_m * 1000:.0f} x "
        f"{thickness_m * 1000:.0f} mm, {length_m * 1000:.0f} mm",
        category="structure",
        standard=f"equal-leg angle, {leg_m * 1000:.0f} mm legs",
        material="6063-T5 aluminium",
        solids=solids,
        ports=ports,
        parameters={
            "profile": f"angle{int(round(leg_m * 1000))}",
            "length_m": length_m,
            "leg_m": leg_m,
            "thickness_m": thickness_m,
        },
    )


def round_tube(
    length_m: float,
    outer_diameter_m: float = 0.025,
    wall_m: float = 0.002,
    *,
    material: str = "6063-T5 aluminium",
    part_id: str | None = None,
) -> CatalogPart:
    """Round tube stock, run along local +Z."""

    outer = outer_diameter_m / 2.0
    inner = outer - wall_m
    if inner <= 0:
        raise ValueError("wall_m must be less than the tube radius")
    return CatalogPart(
        id=part_id
        or f"tube_{int(round(outer_diameter_m * 1000))}x"
        f"{int(round(wall_m * 1000))}_{int(round(length_m * 1000))}mm",
        name=f"Round tube {outer_diameter_m * 1000:.0f} x {wall_m * 1000:.0f} "
        f"mm, {length_m * 1000:.0f} mm",
        category="structure",
        standard=f"round tube, {outer_diameter_m * 1000:.0f} mm outside "
        f"diameter, {wall_m * 1000:.1f} mm wall",
        material=material,
        solids=[
            Solid(
                shape="tube",
                radius_m=outer,
                inner_radius_m=inner,
                height_m=length_m,
                color_hex=ALUMINIUM,
                material=material,
            )
        ],
        ports=_ends(length_m),
        parameters={
            "profile": f"tube{int(round(outer_diameter_m * 1000))}",
            "length_m": length_m,
            "outer_diameter_m": outer_diameter_m,
            "wall_m": wall_m,
        },
    )


def square_tube(
    length_m: float,
    size_m: float = 0.025,
    wall_m: float = 0.002,
    *,
    material: str = "6063-T5 aluminium",
    part_id: str | None = None,
) -> CatalogPart:
    """Square tube stock: four walls, hollow, run along local +Z."""

    half = size_m / 2.0
    if wall_m * 2 >= size_m:
        raise ValueError("wall_m must be less than half the section")
    solids = []
    for axis in range(2):
        for sign in (-1, 1):
            offset = sign * (half - wall_m / 2.0)
            size = (wall_m, size_m, length_m) if axis == 0 else (size_m, wall_m, length_m)
            position = (offset, 0.0, 0.0) if axis == 0 else (0.0, offset, 0.0)
            solids.append(
                Solid(
                    shape="box",
                    size_m=size,
                    transform=_t(position),
                    color_hex=ALUMINIUM,
                    material=material,
                )
            )
    ports = [
        Port(
            id=name,
            kind="face",
            transform=Transform.from_basis(
                x_axis=(0.0, 0.0, 1.0),
                z_axis=normal,
                position=tuple(value * half for value in normal),
            ),
            designation="flat face",
        )
        for name, normal in (
            ("face_xp", (1.0, 0.0, 0.0)),
            ("face_xn", (-1.0, 0.0, 0.0)),
            ("face_yp", (0.0, 1.0, 0.0)),
            ("face_yn", (0.0, -1.0, 0.0)),
        )
    ]
    return CatalogPart(
        id=part_id
        or f"sqtube_{int(round(size_m * 1000))}x"
        f"{int(round(wall_m * 1000))}_{int(round(length_m * 1000))}mm",
        name=f"Square tube {size_m * 1000:.0f} x {size_m * 1000:.0f} x "
        f"{wall_m * 1000:.0f} mm, {length_m * 1000:.0f} mm",
        category="structure",
        standard=f"square hollow section, {size_m * 1000:.0f} mm, {wall_m * 1000:.1f} mm wall",
        material=material,
        solids=solids,
        ports=[*ports, *_ends(length_m)],
        parameters={
            "profile": f"shs{int(round(size_m * 1000))}",
            "length_m": length_m,
            "size_m": size_m,
            "wall_m": wall_m,
        },
    )


def corner_cube(profile: str = "2020", *, part_id: str | None = None) -> CatalogPart:
    """A three-way cube connector for T-slot extrusion."""

    size = TSLOT_PROFILES[profile]["size"]
    solids = [
        Solid(
            shape="box",
            size_m=(size, size, size),
            color_hex="#9099A3",
            material="cast zinc",
        )
    ]
    ports = [
        Port(
            id=name,
            kind="face",
            transform=Transform.from_basis(
                x_axis=x_axis,
                z_axis=normal,
                position=tuple(value * size / 2.0 for value in normal),
            ),
            designation=f"{profile} face",
        )
        for name, normal, x_axis in (
            ("face_xp", (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
            ("face_yp", (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            ("face_zp", (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
        )
    ]
    return CatalogPart(
        id=part_id or f"corner_cube_{profile}",
        name=f"Three-way corner cube, {profile}",
        category="structure",
        standard=f"{profile} three-way cube connector",
        material="cast zinc",
        solids=solids,
        ports=ports,
        parameters={"profile": profile, "size_m": size},
    )


def joining_plate(
    shape: str = "L",
    profile: str = "2020",
    thickness_m: float = 0.004,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A flat L, T, or straight joining plate for T-slot extrusion."""

    shapes = {"L", "T", "straight"}
    if shape not in shapes:
        raise ValueError(f"unknown plate shape {shape!r}; expected {sorted(shapes)}")
    size = TSLOT_PROFILES[profile]["size"]
    arm = size * 2.0
    solids: list[Solid] = []
    if shape == "straight":
        solids.append(
            Solid(
                shape="box",
                size_m=(arm * 2, size, thickness_m),
                color_hex=ALUMINIUM,
                material="6061-T6 aluminium",
            )
        )
    elif shape == "L":
        solids += [
            Solid(
                shape="box",
                size_m=(arm, size, thickness_m),
                transform=_t((arm / 2.0 - size / 2.0, 0.0, 0.0)),
                color_hex=ALUMINIUM,
                material="6061-T6 aluminium",
            ),
            Solid(
                shape="box",
                size_m=(size, arm, thickness_m),
                transform=_t((0.0, arm / 2.0 - size / 2.0, 0.0)),
                color_hex=ALUMINIUM,
                material="6061-T6 aluminium",
            ),
        ]
    else:
        solids += [
            Solid(
                shape="box",
                size_m=(arm * 2, size, thickness_m),
                color_hex=ALUMINIUM,
                material="6061-T6 aluminium",
            ),
            Solid(
                shape="box",
                size_m=(size, arm, thickness_m),
                transform=_t((0.0, arm / 2.0 - size / 2.0, 0.0)),
                color_hex=ALUMINIUM,
                material="6061-T6 aluminium",
            ),
        ]
    ports = [
        Port(
            id="front",
            kind="face",
            transform=_t((0.0, 0.0, thickness_m / 2.0)),
            designation="M5 clearance",
        ),
        Port(
            id="back",
            kind="face",
            transform=_t((0.0, 0.0, -thickness_m / 2.0), (math.pi, 0.0, 0.0)),
            designation="M5 clearance",
        ),
    ]
    # The bolt pattern is the part. A joining plate with no holes is a strip of
    # aluminium, and which holes it has is fixed by the profile it joins: one
    # per slot centre, at the profile's own pitch.
    step = size
    if shape == "straight":
        centres = [(-1.5 * step, 0.0), (-0.5 * step, 0.0), (0.5 * step, 0.0), (1.5 * step, 0.0)]
    elif shape == "L":
        centres = [(0.0, 0.0), (step, 0.0), (0.0, step)]
    else:
        centres = [
            (-1.5 * step, 0.0),
            (-0.5 * step, 0.0),
            (0.5 * step, 0.0),
            (1.5 * step, 0.0),
            (0.0, step),
        ]
    clearance = 0.0055 if size <= 0.025 else 0.0068

    part = CatalogPart(
        id=part_id or f"plate_{shape.lower()}_{profile}",
        name=f"{shape}-plate joining bracket, {profile}",
        category="structure",
        standard=f"{profile} flat {shape} joining plate",
        material="6061-T6 aluminium",
        solids=solids,
        ports=ports,
        parameters={
            "shape": shape,
            "profile": profile,
            "thickness_m": thickness_m,
            "hole_count": len(centres),
            "hole_diameter_m": clearance,
        },
    )

    from .detail import hole_grid, modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, polygon

    half = size / 2.0
    reach = arm - half
    if shape == "straight":
        outline = [
            (2 * half + reach, -half),
            (2 * half + reach, half),
            (-(2 * half + reach), half),
            (-(2 * half + reach), -half),
        ]
    elif shape == "L":
        outline = [
            (reach, -half),
            (reach, half),
            (half, half),
            (half, reach),
            (-half, reach),
            (-half, -half),
        ]
    else:
        span = 2 * half + reach
        outline = [
            (span, -half),
            (span, half),
            (half, half),
            (half, reach),
            (-half, reach),
            (-half, half),
            (-span, half),
            (-span, -half),
        ]

    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="6061-T6 aluminium",
        colour_hex=ALUMINIUM,
        sketches=[Sketch(id="plate", offset_m=-thickness_m / 2.0, outer=polygon(outline))],
        features=[
            Feature(id="pad", kind="pad", sketch="plate", depth_m=thickness_m),
            Feature(id="bolts", kind="hole", holes=hole_grid(centres, clearance)),
            Feature(id="break_edges", kind="chamfer", radius_m=0.0005),
        ],
    )
    return modelled(part, design, builder="joining_plate")


def motor_mount_plate(
    frame: str = "NEMA17",
    profile: str = "2020",
    thickness_m: float = 0.006,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A plate that bolts a stepper to an extrusion.

    Every dimension here is read, not chosen. The bolt pattern is the NEMA
    frame's own square; the central relief is its pilot boss plus clearance;
    the slots are on the extrusion's slot pitch. That is the point -- the part
    that says *which motor fits* is the hole pattern, so a mount plate drawn as
    a rectangle has thrown away the only information it carries.

    NEMA bolt patterns are squares, not bolt circles. Placing the holes on a
    circle of the same diameter would put all four in the wrong place, and it
    would look plausible.
    """

    if frame not in NEMA_FRAMES:
        raise ValueError(f"unknown frame {frame!r}; expected {sorted(NEMA_FRAMES)}")
    if profile not in TSLOT_PROFILES:
        raise ValueError(f"unknown profile {profile!r}; expected {sorted(TSLOT_PROFILES)}")

    spec = NEMA_FRAMES[frame]
    pitch = spec["bolt"] / 2.0
    # M3 for the small frames, M5 once the frame is a NEMA23.
    screw = 0.0034 if spec["frame"] < 0.050 else 0.0055
    relief = spec["boss_d"] + 0.001
    size = TSLOT_PROFILES[profile]["size"]
    width = spec["frame"] + size * 1.6
    height = spec["frame"] + size * 0.8

    motor_holes = [(-pitch, -pitch), (pitch, -pitch), (pitch, pitch), (-pitch, pitch)]
    # Slots, not holes, on the extrusion side: an extrusion is adjustable along
    # its slot and a fixed hole throws that away.
    slot_x = width / 2.0 - size / 2.0
    slot_length = size * 0.9

    solids = [
        Solid(
            shape="box",
            size_m=(width, height, thickness_m),
            color_hex=ALUMINIUM,
            material="6061-T6 aluminium",
        )
    ]
    ports = [
        Port(
            id="motor_face",
            kind="face",
            transform=_t((0.0, 0.0, thickness_m / 2.0)),
            designation=f"{frame} mounting face",
            parameters={"bolt_square_m": spec["bolt"], "pilot_m": spec["boss_d"]},
        ),
        Port(
            id="back",
            kind="face",
            transform=_t((0.0, 0.0, -thickness_m / 2.0), (math.pi, 0.0, 0.0)),
            designation=f"{profile} mounting face",
        ),
    ]
    ports += [
        Port(
            id=f"bolt_{index}",
            kind="clearance_hole",
            transform=_t((x, y, thickness_m / 2.0)),
            designation=f"{'M3' if screw < 0.005 else 'M5'} clearance",
            parameters={"diameter_m": screw},
        )
        for index, (x, y) in enumerate(motor_holes)
    ]

    part = CatalogPart(
        id=part_id or f"mount_{frame.lower()}_{profile}",
        name=f"{frame} motor mount plate for {profile}",
        category="structure",
        standard=(
            f"{frame} mount, {spec['bolt'] * 1000:.0f} mm bolt square, "
            f"{spec['boss_d'] * 1000:.0f} mm pilot relief, "
            f"{profile} slot pitch"
        ),
        material="6061-T6 aluminium",
        solids=solids,
        ports=ports,
        parameters={
            "frame": frame,
            "profile": profile,
            "thickness_m": thickness_m,
            "bolt_square_m": spec["bolt"],
            "pilot_diameter_m": relief,
            "screw_clearance_m": screw,
            "width_m": width,
            "height_m": height,
        },
    )

    from .detail import hole_grid, modelled, slot_loop
    from .features import Feature, PartDesign
    from .sketch import Sketch, circle, rounded_rectangle

    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="6061-T6 aluminium",
        colour_hex=ALUMINIUM,
        sketches=[
            Sketch(
                id="plate",
                offset_m=-thickness_m / 2.0,
                outer=rounded_rectangle(width, height, size * 0.25),
                inner=[
                    circle(relief / 2.0),
                    slot_loop(slot_length, screw, centre=(-slot_x, 0.0)),
                    slot_loop(slot_length, screw, centre=(slot_x, 0.0)),
                ],
            )
        ],
        features=[
            Feature(id="pad", kind="pad", sketch="plate", depth_m=thickness_m),
            Feature(id="motor_bolts", kind="hole", holes=hole_grid(motor_holes, screw)),
            Feature(id="break_edges", kind="chamfer", radius_m=0.0006),
        ],
    )
    return modelled(part, design, builder="motor_mount_plate")


def din_rail(length_m: float, *, part_id: str | None = None) -> CatalogPart:
    """EN 60715 TS35 top-hat rail: 35 mm wide, 7.5 mm deep, 1 mm thick.

    Run along local +Z, hat opening downwards, so mounted devices face +Z.
    """

    wall = 0.001
    depth = 0.0075
    web = 0.027
    solids = [
        Solid(
            shape="box",
            size_m=(web, wall, length_m),
            transform=_t((0.0, depth - wall / 2.0, 0.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    for sign in (-1, 1):
        solids += [
            Solid(
                shape="box",
                size_m=(wall, depth, length_m),
                transform=_t((sign * (web / 2.0 - wall / 2.0), depth / 2.0, 0.0)),
                color_hex=STEEL,
                material="carbon steel",
            ),
            # The lips carry the rail out to its full 35 mm width.
            Solid(
                shape="box",
                size_m=(0.005, wall, length_m),
                transform=_t((sign * 0.015, wall / 2.0, 0.0)),
                color_hex=STEEL,
                material="carbon steel",
            ),
        ]
    return CatalogPart(
        id=part_id or f"din_rail_{int(round(length_m * 1000))}mm",
        name=f"DIN rail TS35, {length_m * 1000:.0f} mm",
        category="structure",
        standard="EN 60715 TS35 top-hat rail, 35 x 7.5 x 1 mm",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=_t((0.0, 0.0, 0.0), (math.pi, 0.0, 0.0)),
                designation="rail back",
            ),
            Port(
                id="devices",
                kind="face",
                transform=_t((0.0, depth, 0.0), (-HALF_PI, 0.0, 0.0)),
                designation="TS35 clip",
            ),
        ],
        parameters={"profile": "TS35", "length_m": length_m, "width_m": 0.035, "depth_m": depth},
    )


# ------------------------------------------------------------------ #
# More fasteners
# ------------------------------------------------------------------ #


def _screw_ports(size: str, length_m: float, head_h: float) -> list[Port]:
    return [
        Port(id="head", kind="face", transform=_t((0.0, 0.0, head_h)), designation=size),
        Port(
            id="thread",
            kind="clearance_hole",
            transform=_t((0.0, 0.0, 0.0), (math.pi, 0.0, 0.0)),
            designation=size,
            parameters={"length_m": length_m},
        ),
    ]


def button_head_screw(
    size: str = "M5", length_m: float = 0.012, *, part_id: str | None = None
) -> CatalogPart:
    """ISO 7380 button head socket screw: a low dome instead of a cylinder."""

    if size not in BUTTON_HEAD_SCREW:
        raise ValueError(f"unknown screw size {size!r}; expected {sorted(BUTTON_HEAD_SCREW)}")
    spec = BUTTON_HEAD_SCREW[size]
    head_h = spec["head_h"]
    head_r = spec["head_d"] / 2.0
    solids = [
        Solid(
            shape="cone",
            radius_m=head_r,
            top_radius_m=head_r * 0.62,
            height_m=head_h,
            transform=_t((0.0, 0.0, head_h / 2.0)),
            color_hex=BLACK_OXIDE,
            material="carbon steel",
        ),
        Solid(
            shape="cylinder",
            radius_m=spec["socket"] / 2.0,
            height_m=head_h * 0.55,
            segments=6,
            transform=_t((0.0, 0.0, head_h - head_h * 0.22)),
            color_hex="#1B1E21",
            material="carbon steel",
        ),
        Solid(
            shape="cylinder",
            radius_m=spec["shank"] / 2.0,
            height_m=length_m,
            transform=_t((0.0, 0.0, -length_m / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    return CatalogPart(
        id=part_id or f"button_screw_{size.lower()}x{int(round(length_m * 1000))}",
        name=f"Button head screw {size} x {length_m * 1000:.0f} mm",
        category="fastener",
        standard="ISO 7380",
        material="carbon steel",
        solids=solids,
        ports=_screw_ports(size, length_m, head_h),
        parameters={"size": size, "length_m": length_m, **spec},
    )


def countersunk_screw(
    size: str = "M5", length_m: float = 0.016, *, part_id: str | None = None
) -> CatalogPart:
    """ISO 10642 (DIN 7991) countersunk socket screw, 90 degree head."""

    if size not in COUNTERSUNK_SCREW:
        raise ValueError(f"unknown screw size {size!r}; expected {sorted(COUNTERSUNK_SCREW)}")
    spec = COUNTERSUNK_SCREW[size]
    head_h = spec["head_h"]
    solids = [
        # The cone tapers down to the shank: a countersunk head sits flush, so
        # its widest point is the top face.
        Solid(
            shape="cone",
            radius_m=spec["shank"] / 2.0,
            top_radius_m=spec["head_d"] / 2.0,
            height_m=head_h,
            transform=_t((0.0, 0.0, head_h / 2.0)),
            color_hex=BLACK_OXIDE,
            material="carbon steel",
        ),
        Solid(
            shape="cylinder",
            radius_m=spec["socket"] / 2.0,
            height_m=head_h * 0.6,
            segments=6,
            transform=_t((0.0, 0.0, head_h - head_h * 0.25)),
            color_hex="#1B1E21",
            material="carbon steel",
        ),
        Solid(
            shape="cylinder",
            radius_m=spec["shank"] / 2.0,
            height_m=length_m,
            transform=_t((0.0, 0.0, -length_m / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    return CatalogPart(
        id=part_id or f"csk_screw_{size.lower()}x{int(round(length_m * 1000))}",
        name=f"Countersunk screw {size} x {length_m * 1000:.0f} mm",
        category="fastener",
        standard="ISO 10642 (DIN 7991)",
        material="carbon steel",
        solids=solids,
        ports=_screw_ports(size, length_m, head_h),
        parameters={"size": size, "length_m": length_m, **spec},
    )


def set_screw(
    size: str = "M5", length_m: float = 0.008, *, part_id: str | None = None
) -> CatalogPart:
    """ISO 4029 socket set screw, cup point. All thread, no head."""

    if size not in SOCKET_HEAD_CAP_SCREW:
        raise ValueError(f"unknown screw size {size!r}; expected {sorted(SOCKET_HEAD_CAP_SCREW)}")
    spec = SOCKET_HEAD_CAP_SCREW[size]
    solids = [
        Solid(
            shape="cylinder",
            radius_m=spec["shank"] / 2.0,
            height_m=length_m,
            color_hex=BLACK_OXIDE,
            material="carbon steel",
        ),
        Solid(
            shape="cylinder",
            radius_m=spec["socket"] / 2.0,
            height_m=length_m * 0.5,
            segments=6,
            transform=_t((0.0, 0.0, length_m * 0.26)),
            color_hex="#1B1E21",
            material="carbon steel",
        ),
    ]
    return CatalogPart(
        id=part_id or f"set_screw_{size.lower()}x{int(round(length_m * 1000))}",
        name=f"Set screw {size} x {length_m * 1000:.0f} mm",
        category="fastener",
        standard="ISO 4029 cup point",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="thread",
                kind="clearance_hole",
                transform=_t((0.0, 0.0, -length_m / 2.0), (math.pi, 0.0, 0.0)),
                designation=size,
                parameters={"length_m": length_m},
            )
        ],
        parameters={"size": size, "length_m": length_m},
    )


def threaded_rod(length_m: float, size: str = "M8", *, part_id: str | None = None) -> CatalogPart:
    """DIN 975 threaded rod, cut to length and run along local +Z."""

    spec = SOCKET_HEAD_CAP_SCREW[size]
    return CatalogPart(
        id=part_id or f"rod_{size.lower()}_{int(round(length_m * 1000))}mm",
        name=f"Threaded rod {size} x {length_m * 1000:.0f} mm",
        category="fastener",
        standard="DIN 975",
        material="stainless A2",
        solids=[
            Solid(
                shape="cylinder",
                radius_m=spec["shank"] / 2.0,
                height_m=length_m,
                color_hex=STEEL,
                material="stainless A2",
            )
        ],
        ports=_ends(length_m, designation=size, depth_m=length_m / 2.0),
        parameters={"profile": f"rod_{size.lower()}", "size": size, "length_m": length_m},
    )


def nyloc_nut(size: str = "M5", *, part_id: str | None = None) -> CatalogPart:
    """DIN 985 prevailing-torque nut with a nylon insert."""

    if size not in HEX_NUT:
        raise ValueError(f"unknown nut size {size!r}; expected {sorted(HEX_NUT)}")
    across = HEX_NUT[size]["across_flats"]
    height = NYLOC_NUT_HEIGHT[size]
    bore = SOCKET_HEAD_CAP_SCREW[size]["shank"] / 2.0
    insert = height * 0.28
    solids = [
        _hex(across, height - insert, _t((0.0, 0.0, -insert / 2.0)), STEEL, "carbon steel"),
        _hex(across * 0.97, insert, _t((0.0, 0.0, (height - insert) / 2.0)), "#6A7380", "nylon"),
        Solid(
            shape="cylinder",
            radius_m=bore,
            height_m=height * 1.02,
            color_hex="#1B1E21",
            material="carbon steel",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"nyloc_{size.lower()}",
        name=f"Nyloc nut {size}",
        category="fastener",
        standard="DIN 985",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="face",
                kind="tapped_hole",
                transform=_t((0.0, 0.0, -height / 2.0), (math.pi, 0.0, 0.0)),
                designation=size,
            )
        ],
        parameters={"size": size, "height_m": height, "across_flats": across},
    )

    # Steel hex + nylon collar from DIN 985 height / DIN 934 across-flats.
    from .detail import modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, Segment, Loop, circle

    hex_r = (across / math.cos(math.pi / 6)) / 2.0
    hex_pts = [
        (hex_r * math.cos(index * math.pi / 3.0), hex_r * math.sin(index * math.pi / 3.0))
        for index in range(6)
    ]
    hex_loop = Loop(
        start=hex_pts[0],
        segments=[Segment(to=hex_pts[(index + 1) % 6]) for index in range(6)],
    )
    steel_h = height - insert
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="carbon steel",
        colour_hex=STEEL,
        sketches=[
            Sketch(
                id="steel",
                outer=hex_loop,
                inner=[circle(bore)],
                offset_m=-height / 2.0,
            ),
            Sketch(
                id="nylon",
                outer=hex_loop,
                inner=[circle(bore)],
                offset_m=-height / 2.0 + steel_h,
            ),
        ],
        features=[
            Feature(id="steel", kind="pad", sketch="steel", depth_m=steel_h),
            Feature(id="nylon", kind="pad", sketch="nylon", depth_m=insert),
        ],
    )
    return modelled(part, design, builder="nyloc_nut")


def dowel_pin(
    diameter_m: float = 0.006,
    length_m: float = 0.016,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """ISO 2338 parallel dowel pin, m6 tolerance. Locates, does not clamp."""

    return CatalogPart(
        id=part_id or f"dowel_{int(round(diameter_m * 1000))}x{int(round(length_m * 1000))}",
        name=f"Dowel pin {diameter_m * 1000:.0f} x {length_m * 1000:.0f} mm",
        category="fastener",
        standard="ISO 2338 m6",
        material="carbon steel",
        solids=[
            Solid(
                shape="cylinder",
                radius_m=diameter_m / 2.0,
                height_m=length_m,
                color_hex=STEEL,
                material="carbon steel",
            )
        ],
        ports=[
            Port(
                id="shaft",
                kind="shaft",
                designation=f"{diameter_m * 1000:.0f} mm",
                parameters={"diameter_m": diameter_m},
            )
        ],
        parameters={"diameter_m": diameter_m, "length_m": length_m},
    )


def hex_standoff(
    size: str = "M3", length_m: float = 0.020, *, part_id: str | None = None
) -> CatalogPart:
    """A female-female hex spacer for stacking boards and plates."""

    if size not in HEX_NUT:
        raise ValueError(f"unknown thread {size!r}; expected {sorted(HEX_NUT)}")
    across = HEX_NUT[size]["across_flats"]
    bore = SOCKET_HEAD_CAP_SCREW[size]["shank"] / 2.0
    return CatalogPart(
        id=part_id or f"standoff_{size.lower()}_{int(round(length_m * 1000))}mm",
        name=f"Hex standoff {size} x {length_m * 1000:.0f} mm, F-F",
        category="fastener",
        standard=f"hex spacer, {across * 1000:.1f} mm across flats",
        material="brass",
        solids=[
            _hex(across, length_m, Transform(), BRASS, "brass"),
            Solid(
                shape="cylinder",
                radius_m=bore,
                height_m=length_m * 1.02,
                color_hex="#1B1E21",
                material="brass",
            ),
        ],
        ports=[
            Port(
                id="end_a",
                kind="tapped_hole",
                transform=_t((0.0, 0.0, -length_m / 2.0), (math.pi, 0.0, 0.0)),
                designation=size,
            ),
            Port(
                id="end_b",
                kind="tapped_hole",
                transform=_t((0.0, 0.0, length_m / 2.0)),
                designation=size,
            ),
        ],
        parameters={"size": size, "length_m": length_m},
    )


def heat_set_insert(size: str = "M3", *, part_id: str | None = None) -> CatalogPart:
    """A knurled brass insert melted into a printed part to give it a thread."""

    if size not in HEAT_SET_INSERT:
        raise ValueError(f"no heat-set insert for {size!r}; expected {sorted(HEAT_SET_INSERT)}")
    spec = HEAT_SET_INSERT[size]
    bore = SOCKET_HEAD_CAP_SCREW[size]["shank"] / 2.0
    part = CatalogPart(
        id=part_id or f"insert_{size.lower()}",
        name=f"Heat-set insert {size}, {spec['length'] * 1000:.1f} mm",
        category="fastener",
        standard=f"knurled brass insert for thermoplastic, {spec['outer'] * 1000:.1f} mm knurl",
        material="brass",
        solids=[
            Solid(
                shape="tube",
                radius_m=spec["outer"] / 2.0,
                inner_radius_m=bore,
                height_m=spec["length"],
                color_hex=BRASS,
                material="brass",
            )
        ],
        ports=[
            Port(
                id="thread",
                kind="tapped_hole",
                transform=_t((0.0, 0.0, spec["length"] / 2.0)),
                designation=size,
            )
        ],
        parameters={"size": size, **spec},
    )

    # Envelope ring from published knurl OD / length. Knurl helix is not drawn.
    from .detail import modelled, turned_design

    design = turned_design(
        f"{part.id}_brep",
        part.name,
        outer_m=spec["outer"],
        bore_m=bore * 2.0,
        length_m=spec["length"],
        material="brass",
        colour_hex=BRASS,
        chamfer_m=min(0.0003, spec["length"] * 0.08),
    )
    design.sketches[0].offset_m = -spec["length"] / 2.0
    return modelled(part, design, builder="heat_set_insert")


# ------------------------------------------------------------------ #
# Shafting and linear motion
# ------------------------------------------------------------------ #


def linear_shaft(
    length_m: float, diameter_m: float = 0.008, *, part_id: str | None = None
) -> CatalogPart:
    """Hardened, ground and chrome-plated shafting, h6, along local +Z."""

    part = CatalogPart(
        id=part_id or f"shaft_{int(round(diameter_m * 1000))}x{int(round(length_m * 1000))}mm",
        name=f"Linear shaft {diameter_m * 1000:.0f} mm x {length_m * 1000:.0f} mm",
        category="linear_motion",
        standard=f"hardened ground shaft, {diameter_m * 1000:.0f} mm h6",
        material="chrome-plated steel",
        solids=[
            Solid(
                shape="cylinder",
                radius_m=diameter_m / 2.0,
                height_m=length_m,
                color_hex="#D5DAE0",
                material="chrome-plated steel",
            )
        ],
        ports=[
            Port(
                id="shaft",
                kind="shaft",
                designation=f"{diameter_m * 1000:.0f} mm",
                parameters={"diameter_m": diameter_m},
            ),
            *_ends(length_m, designation="M4", depth_m=0.010),
        ],
        parameters={
            "profile": f"shaft{int(round(diameter_m * 1000))}",
            "length_m": length_m,
            "diameter_m": diameter_m,
        },
    )

    from .detail import modelled, turned_design

    design = turned_design(
        f"{part.id}_brep",
        part.name,
        outer_m=diameter_m,
        bore_m=0.0,
        length_m=length_m,
        material="chrome-plated steel",
        colour_hex="#D5DAE0",
        chamfer_m=min(0.0004, diameter_m * 0.06),
    )
    design.sketches[0].offset_m = -length_m / 2.0
    return modelled(part, design, builder="linear_shaft")


def linear_bushing(series: str = "LM8UU", *, part_id: str | None = None) -> CatalogPart:
    """An LM..UU linear ball bushing: steel shell, sealed, plastic cage."""

    if series not in LINEAR_BUSHINGS:
        raise ValueError(f"unknown bushing {series!r}; expected {sorted(LINEAR_BUSHINGS)}")
    spec = LINEAR_BUSHINGS[series]
    outer_r = spec["outer"] / 2.0
    bore_r = spec["bore"] / 2.0
    shell = (outer_r - bore_r) * 0.30
    solids = [
        Solid(
            shape="tube",
            radius_m=outer_r,
            inner_radius_m=outer_r - shell,
            height_m=spec["length"],
            color_hex=STEEL,
            material="carbon steel",
        ),
        Solid(
            shape="tube",
            radius_m=outer_r - shell,
            inner_radius_m=bore_r,
            height_m=spec["length"] * 0.86,
            color_hex="#2B2F33",
            material="POM acetal",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"bushing_{series.lower()}",
        name=f"Linear bushing {series}",
        category="linear_motion",
        standard=f"{series}, {spec['bore'] * 1000:.0f} x "
        f"{spec['outer'] * 1000:.0f} x {spec['length'] * 1000:.0f} mm",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                designation=f"{spec['bore'] * 1000:.0f} mm",
                parameters={"diameter_m": spec["bore"]},
            ),
            Port(
                id="outside",
                kind="face",
                transform=Transform.from_basis(
                    x_axis=(0.0, 0.0, 1.0), z_axis=(1.0, 0.0, 0.0), position=(outer_r, 0.0, 0.0)
                ),
                designation="housing bore",
            ),
        ],
        parameters={"series": series, **spec},
    )

    # Shell from published OD / bore / length. Ball tracks are not in the
    # LINEAR_BUSHINGS table, so they are not invented.
    from .detail import modelled, turned_design

    design = turned_design(
        f"{part.id}_brep",
        part.name,
        outer_m=spec["outer"],
        bore_m=spec["bore"],
        length_m=spec["length"],
        material="carbon steel",
        colour_hex=STEEL,
        chamfer_m=min(0.0004, spec["length"] * 0.05),
    )
    design.sketches[0].offset_m = -spec["length"] / 2.0
    return modelled(part, design, builder="linear_bushing")


def shaft_support(bore_m: float = 0.008, *, part_id: str | None = None) -> CatalogPart:
    """An SK-style shaft support block: clamps a shaft end to a base plate."""

    body_w = bore_m * 4.3
    body_h = bore_m * 3.2
    thickness = bore_m * 1.6
    base_t = bore_m * 0.9
    centre_z = body_h * 0.62
    solids = [
        Solid(
            shape="box",
            size_m=(body_w * 1.65, thickness, base_t),
            transform=_t((0.0, 0.0, base_t / 2.0)),
            color_hex="#B9BFC6",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="box",
            size_m=(body_w, thickness, body_h),
            transform=_t((0.0, 0.0, body_h / 2.0)),
            color_hex="#B9BFC6",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="cylinder",
            radius_m=bore_m / 2.0,
            height_m=thickness * 1.05,
            transform=_t((0.0, 0.0, centre_z), (HALF_PI, 0.0, 0.0)),
            color_hex="#1B1E21",
            material="6061-T6 aluminium",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"shaft_support_sk{int(round(bore_m * 1000))}",
        name=f"Shaft support SK{bore_m * 1000:.0f}",
        category="linear_motion",
        standard=f"SK-style shaft support, {bore_m * 1000:.0f} mm bore",
        material="6061-T6 aluminium",
        solids=solids,
        ports=[
            Port(
                id="base",
                kind="face",
                transform=_t((0.0, 0.0, 0.0), (math.pi, 0.0, 0.0)),
                designation="M5 clearance",
            ),
            Port(
                id="bore",
                kind="bore",
                transform=_t((0.0, 0.0, centre_z), (-HALF_PI, 0.0, 0.0)),
                designation=f"{bore_m * 1000:.0f} mm",
                parameters={"diameter_m": bore_m},
            ),
        ],
        parameters={"bore_m": bore_m, "centre_height_m": centre_z},
    )

    # Base + upright from the same ratios the collision proxies use. Mounting
    # hole pattern is not a published SK table here, so only the bore is cut.
    from .detail import modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, rectangle

    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="6061-T6 aluminium",
        colour_hex="#B9BFC6",
        sketches=[
            Sketch(
                id="base",
                outer=rectangle(body_w * 1.65, thickness),
                offset_m=0.0,
            ),
            Sketch(
                id="upright",
                outer=rectangle(body_w, thickness),
                offset_m=base_t,
            ),
        ],
        features=[
            Feature(id="base", kind="pad", sketch="base", depth_m=base_t),
            Feature(id="upright", kind="pad", sketch="upright", depth_m=body_h - base_t),
            Feature(
                id="bore",
                kind="hole",
                holes=[
                    {
                        "diameter_m": bore_m,
                        "x_m": 0.0,
                        "y_m": 0.0,
                        "designation": f"{bore_m * 1000:.0f} mm bore",
                    }
                ],
            ),
        ],
    )
    return modelled(part, design, builder="shaft_support")


def ball_screw(
    length_m: float,
    designation: str = "SFU1204",
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A rolled ball-screw shaft, along local +Z. The nut is a separate part."""

    if designation not in BALL_SCREWS:
        raise ValueError(f"unknown ball screw {designation!r}; expected {sorted(BALL_SCREWS)}")
    spec = BALL_SCREWS[designation]
    part = CatalogPart(
        id=part_id or f"ballscrew_{designation.lower()}_{int(round(length_m * 1000))}mm",
        name=f"Ball screw {designation}, {length_m * 1000:.0f} mm",
        category="transmission",
        standard=f"{designation} rolled ball screw, "
        f"{spec['shaft'] * 1000:.0f} mm diameter, "
        f"{spec['lead'] * 1000:.0f} mm lead",
        material="carbon steel",
        solids=[
            Solid(
                shape="cylinder",
                radius_m=spec["shaft"] / 2.0,
                height_m=length_m,
                color_hex="#CBD1D8",
                material="carbon steel",
            )
        ],
        ports=[
            Port(
                id="shaft",
                kind="shaft",
                designation=f"{spec['shaft'] * 1000:.0f} mm",
                parameters={"diameter_m": spec["shaft"]},
            ),
            *_ends(length_m, designation="M6", depth_m=0.015),
        ],
        parameters={
            "profile": designation,
            "designation": designation,
            "length_m": length_m,
            **spec,
        },
    )

    # Plain turned shaft from published diameter/length. Thread helix is not
    # in the catalogue, so it is not drawn.
    from .detail import modelled, turned_design

    design = turned_design(
        f"{part.id}_brep",
        part.name,
        outer_m=spec["shaft"],
        bore_m=0.0,
        length_m=length_m,
        material="carbon steel",
        colour_hex="#CBD1D8",
        chamfer_m=min(0.0005, spec["shaft"] * 0.08),
    )
    # Centre the pad on the shaft the way the collision cylinder is.
    design.sketches[0].offset_m = -length_m / 2.0
    return modelled(part, design, builder="ball_screw")


def ball_screw_nut(designation: str = "SFU1204", *, part_id: str | None = None) -> CatalogPart:
    """The single ball nut with its mounting flange."""

    spec = BALL_SCREWS[designation]
    body_r = spec["nut_d"] / 2.0
    bore_r = spec["shaft"] / 2.0
    solids = [
        Solid(
            shape="tube",
            radius_m=body_r,
            inner_radius_m=bore_r,
            height_m=spec["nut_l"],
            color_hex="#B4BAC1",
            material="carbon steel",
        ),
        Solid(
            shape="tube",
            radius_m=spec["flange_d"] / 2.0,
            inner_radius_m=bore_r,
            height_m=spec["flange_t"],
            transform=_t((0.0, 0.0, -(spec["nut_l"] - spec["flange_t"]) / 2.0)),
            color_hex="#B4BAC1",
            material="carbon steel",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"ballnut_{designation.lower()}",
        name=f"Ball nut {designation}, single flanged",
        category="transmission",
        standard=f"{designation} single ball nut, {spec['flange_d'] * 1000:.0f} mm flange",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                designation=f"{spec['shaft'] * 1000:.0f} mm",
                parameters={"diameter_m": spec["shaft"]},
            ),
            Port(
                id="flange",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, -spec["nut_l"] / 2.0), (math.pi, 0.0, 0.0)),
                designation=f"{designation} flange",
                parameters={"thread": "M6"},
            ),
            # A radial face, so the nut can be bolted to a carriage with its
            # bore left running along the screw. Mating through the flange
            # would stand the nut on end and point the screw at the ceiling.
            Port(
                id="saddle",
                kind="face",
                transform=Transform.from_basis(
                    x_axis=(0.0, 0.0, 1.0),
                    z_axis=(0.0, 1.0, 0.0),
                    position=(0.0, spec["flange_d"] / 2.0, 0.0),
                ),
                designation="radial mounting face",
            ),
        ],
        parameters={"designation": designation, **spec},
    )

    from .detail import modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, circle

    # Body + flange pads from published diameters only. No ball recirculation.
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="carbon steel",
        colour_hex="#B4BAC1",
        sketches=[
            Sketch(
                id="flange",
                outer=circle(spec["flange_d"] / 2.0),
                inner=[circle(bore_r)],
                offset_m=-spec["nut_l"] / 2.0,
            ),
            Sketch(
                id="body",
                outer=circle(body_r),
                inner=[circle(bore_r)],
                offset_m=-spec["nut_l"] / 2.0 + spec["flange_t"] * 0.95,
            ),
        ],
        features=[
            Feature(
                id="flange",
                kind="pad",
                sketch="flange",
                depth_m=spec["flange_t"],
            ),
            Feature(
                id="body",
                kind="pad",
                sketch="body",
                depth_m=max(spec["nut_l"] - spec["flange_t"], 0.001),
            ),
        ],
    )
    return modelled(part, design, builder="ball_screw_nut")


def lead_screw_nut(diameter_m: float = 0.008, *, part_id: str | None = None) -> CatalogPart:
    """A flanged brass nut for a trapezoidal lead screw."""

    body_r = diameter_m * 0.65
    flange_r = diameter_m * 1.4
    return CatalogPart(
        id=part_id or f"leadnut_t{int(round(diameter_m * 1000))}",
        name=f"T{diameter_m * 1000:.0f} lead screw nut, flanged",
        category="transmission",
        standard=f"T{diameter_m * 1000:.0f} trapezoidal brass nut",
        material="brass",
        solids=[
            Solid(
                shape="tube",
                radius_m=body_r,
                inner_radius_m=diameter_m / 2.0,
                height_m=0.015,
                color_hex=BRASS,
                material="brass",
            ),
            Solid(
                shape="tube",
                radius_m=flange_r,
                inner_radius_m=diameter_m / 2.0,
                height_m=0.0035,
                transform=_t((0.0, 0.0, -0.00575)),
                color_hex=BRASS,
                material="brass",
            ),
        ],
        ports=[
            Port(
                id="bore",
                kind="bore",
                designation=f"{diameter_m * 1000:.0f} mm",
                parameters={"diameter_m": diameter_m},
            ),
            Port(
                id="flange",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, -0.0075), (math.pi, 0.0, 0.0)),
                designation="M3 flange",
                parameters={"thread": "M3"},
            ),
        ],
        parameters={"diameter_m": diameter_m},
    )


def flexible_coupling(
    bore_a_m: float = 0.005,
    bore_b_m: float = 0.008,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A helical-cut aluminium shaft coupling, D19 L25 class."""

    outer = 0.019
    length = 0.025
    solids = [
        Solid(
            shape="tube",
            radius_m=outer / 2.0,
            inner_radius_m=max(bore_a_m, 0.002) / 2.0,
            height_m=length * 0.36,
            transform=_t((0.0, 0.0, -length * 0.32)),
            color_hex="#AFB6BE",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="tube",
            radius_m=outer / 2.0,
            inner_radius_m=max(bore_b_m, 0.002) / 2.0,
            height_m=length * 0.36,
            transform=_t((0.0, 0.0, length * 0.32)),
            color_hex="#AFB6BE",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="tube",
            radius_m=outer / 2.0 * 0.94,
            inner_radius_m=max(bore_a_m, bore_b_m) / 2.0,
            height_m=length * 0.30,
            color_hex="#8F969E",
            material="6061-T6 aluminium",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"coupling_{int(round(bore_a_m * 1000))}x{int(round(bore_b_m * 1000))}",
        name=f"Flexible coupling {bore_a_m * 1000:.0f} to {bore_b_m * 1000:.0f} mm",
        category="transmission",
        standard=f"helical beam coupling, {outer * 1000:.0f} x {length * 1000:.0f} mm",
        material="6061-T6 aluminium",
        solids=solids,
        ports=[
            Port(
                id="bore_a",
                kind="bore",
                transform=_t((0.0, 0.0, -length / 2.0), (math.pi, 0.0, 0.0)),
                designation=f"{bore_a_m * 1000:.0f} mm",
                parameters={"diameter_m": bore_a_m},
            ),
            Port(
                id="bore_b",
                kind="bore",
                transform=_t((0.0, 0.0, length / 2.0)),
                designation=f"{bore_b_m * 1000:.0f} mm",
                parameters={"diameter_m": bore_b_m},
            ),
        ],
        parameters={
            "bore_a_m": bore_a_m,
            "bore_b_m": bore_b_m,
            "outer_diameter_m": outer,
            "length_m": length,
        },
    )

    # Tube stack from the stated D19×L25 envelope and bores. Helical cut path
    # is not a catalogue number, so it is not invented.
    from .detail import modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, circle

    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="6061-T6 aluminium",
        colour_hex="#AFB6BE",
        sketches=[
            Sketch(
                id="hub_a",
                outer=circle(outer / 2.0),
                inner=[circle(max(bore_a_m, 0.002) / 2.0)],
                offset_m=-length * 0.5,
            ),
            Sketch(
                id="hub_b",
                outer=circle(outer / 2.0),
                inner=[circle(max(bore_b_m, 0.002) / 2.0)],
                offset_m=length * 0.14,
            ),
            Sketch(
                id="beam",
                outer=circle(outer / 2.0 * 0.94),
                inner=[circle(max(bore_a_m, bore_b_m) / 2.0)],
                offset_m=-length * 0.15,
            ),
        ],
        features=[
            Feature(id="hub_a", kind="pad", sketch="hub_a", depth_m=length * 0.36),
            Feature(id="hub_b", kind="pad", sketch="hub_b", depth_m=length * 0.36),
            Feature(id="beam", kind="pad", sketch="beam", depth_m=length * 0.30),
        ],
    )
    return modelled(part, design, builder="flexible_coupling")


def idler_pulley(
    bore_m: float = 0.003,
    toothed: bool = False,
    teeth: int = 20,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A GT2 idler running on a bearing: smooth by default, toothed on request."""

    pitch_radius = teeth * 0.002 / (2 * math.pi)
    flange_radius = pitch_radius + 0.0018
    solids = [
        Solid(
            shape="tube",
            radius_m=pitch_radius,
            inner_radius_m=bore_m / 2.0 + 0.0022,
            height_m=0.0072,
            segments=teeth if toothed else 0,
            color_hex="#B9BFC6",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="tube",
            radius_m=flange_radius,
            inner_radius_m=bore_m / 2.0 + 0.0022,
            height_m=0.001,
            transform=_t((0.0, 0.0, 0.0041)),
            color_hex="#B9BFC6",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="tube",
            radius_m=flange_radius,
            inner_radius_m=bore_m / 2.0 + 0.0022,
            height_m=0.001,
            transform=_t((0.0, 0.0, -0.0041)),
            color_hex="#B9BFC6",
            material="6061-T6 aluminium",
        ),
        # The bore is a bearing, not a plain hole.
        Solid(
            shape="tube",
            radius_m=bore_m / 2.0 + 0.0022,
            inner_radius_m=bore_m / 2.0,
            height_m=0.0072,
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"idler_{'gt2' if toothed else 'smooth'}_{int(round(bore_m * 1000))}mm",
        name=f"{'Toothed' if toothed else 'Smooth'} GT2 idler, {bore_m * 1000:.0f} mm bore",
        category="transmission",
        standard=f"GT2 6 mm belt idler, {'toothed' if toothed else 'flat'}",
        material="6061-T6 aluminium",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                designation=f"{bore_m * 1000:.0f} mm",
                parameters={"diameter_m": bore_m},
            )
        ],
        parameters={"bore_m": bore_m, "toothed": toothed, "teeth": teeth},
    )

    # Flanged blank from pitch radius (teeth × 2 mm GT2) and bore. Tooth
    # profile is only drawn when the catalogue already asked for a toothed
    # idler — still a circular envelope, not an invented GT2 tooth form.
    from .detail import modelled
    from .features import Feature, PartDesign
    from .sketch import Sketch, circle

    hub_r = pitch_radius
    flange_r = flange_radius
    bearing_r = bore_m / 2.0 + 0.0022
    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="6061-T6 aluminium",
        colour_hex="#B9BFC6",
        sketches=[
            Sketch(
                id="hub",
                outer=circle(hub_r),
                inner=[circle(bearing_r)],
                offset_m=-0.0036,
            ),
            Sketch(
                id="flange_a",
                outer=circle(flange_r),
                inner=[circle(bearing_r)],
                offset_m=0.0036,
            ),
            Sketch(
                id="flange_b",
                outer=circle(flange_r),
                inner=[circle(bearing_r)],
                offset_m=-0.0046,
            ),
            Sketch(
                id="bearing",
                outer=circle(bearing_r),
                inner=[circle(bore_m / 2.0)],
                offset_m=-0.0036,
            ),
        ],
        features=[
            Feature(id="hub", kind="pad", sketch="hub", depth_m=0.0072),
            Feature(id="flange_a", kind="pad", sketch="flange_a", depth_m=0.001),
            Feature(id="flange_b", kind="pad", sketch="flange_b", depth_m=0.001),
            Feature(id="bearing", kind="pad", sketch="bearing", depth_m=0.0072),
        ],
    )
    return modelled(part, design, builder="idler_pulley")


def spur_gear(
    teeth: int = 20,
    module_m: float = 0.001,
    face_width_m: float = 0.008,
    bore_m: float = 0.005,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """An involute spur gear. Pitch diameter is module x teeth, by definition.

    The display geometry is the real involute, generated from the base circle
    that the module and tooth count already imply -- so the flank is the curve
    the gear is specified by rather than a facet standing in for it. The
    collision solids stay a hub and a rim: teeth matter for meshing and for
    looking at, and forty tooth-flanks of contact geometry cost far more than
    they return when the part's job is to sit on a shaft.
    """

    if teeth < 6:
        raise ValueError("a spur gear needs at least 6 teeth")
    pitch_r = module_m * teeth / 2.0
    tip_r = pitch_r + module_m
    root_r = pitch_r - 1.25 * module_m
    hub_r = max(bore_m / 2.0 + 0.003, root_r * 0.55)
    solids = [
        Solid(
            shape="tube",
            radius_m=tip_r,
            inner_radius_m=root_r * 0.98,
            height_m=face_width_m,
            segments=teeth,
            color_hex="#9FA7B0",
            material="POM acetal",
        ),
        Solid(
            shape="tube",
            radius_m=root_r,
            inner_radius_m=bore_m / 2.0,
            height_m=face_width_m,
            color_hex="#9FA7B0",
            material="POM acetal",
        ),
        Solid(
            shape="tube",
            radius_m=hub_r,
            inner_radius_m=bore_m / 2.0,
            height_m=face_width_m * 1.6,
            color_hex="#8F979F",
            material="POM acetal",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"gear_m{module_m * 1000:g}_{teeth}t",
        name=f"Spur gear, module {module_m * 1000:g}, {teeth} tooth",
        category="transmission",
        standard=f"ISO 53 profile, module {module_m * 1000:g} mm, "
        f"{teeth} teeth, {pitch_r * 2000:.1f} mm pitch diameter",
        material="POM acetal",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                designation=f"{bore_m * 1000:.0f} mm",
                parameters={"diameter_m": bore_m},
            )
        ],
        parameters={
            "teeth": teeth,
            "module_m": module_m,
            "pitch_diameter_m": 2 * pitch_r,
            "tip_diameter_m": 2 * tip_r,
            "face_width_m": face_width_m,
            "bore_m": bore_m,
        },
    )

    # Imported inside the builder: ``features`` needs ``CatalogPart`` from this
    # module, so a top-level import would close the cycle.
    from .detail import modelled
    from .features import Feature, PartDesign
    from .profiles import gear_metrics, involute_gear_loop
    from .sketch import Sketch, circle

    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="POM acetal",
        colour_hex="#9FA7B0",
        sketches=[
            Sketch(
                id="gear",
                outer=involute_gear_loop(module_m, teeth),
                inner=[circle(bore_m / 2.0)],
            )
        ],
        features=[Feature(id="pad", kind="pad", sketch="gear", depth_m=face_width_m)],
    )
    return modelled(part, design, builder="spur_gear", parameters=gear_metrics(module_m, teeth))


def timing_belt(
    length_m: float, width_m: float = 0.006, *, part_id: str | None = None
) -> CatalogPart:
    """A length of open-ended GT2 belt, laid along local +Z."""

    thickness = 0.00138
    return CatalogPart(
        id=part_id or f"belt_gt2_{int(round(width_m * 1000))}mm_{int(round(length_m * 1000))}mm",
        name=f"GT2 belt, {width_m * 1000:.0f} mm wide, {length_m * 1000:.0f} mm",
        category="transmission",
        # The length belongs in the order text. Without it two different belts
        # order as the same string, and open stock is sold by the metre.
        standard=(
            f"GT2 2 mm pitch, {width_m * 1000:.0f} mm wide, fibreglass cord, "
            f"cut to {length_m * 1000:.0f} mm"
        ),
        material="NBR rubber",
        solids=[
            Solid(
                shape="box",
                size_m=(thickness, width_m, length_m),
                color_hex="#1E2124",
                material="NBR rubber",
            )
        ],
        ports=_ends(length_m, designation="belt end", depth_m=0.0),
        parameters={
            "profile": f"gt2_{int(round(width_m * 1000))}",
            "length_m": length_m,
            "width_m": width_m,
            "pitch_m": 0.002,
        },
    )


def timing_belt_loop(
    small_teeth: int = 20,
    large_teeth: int = 36,
    centre_distance_m: float = 0.120,
    width_m: float = 0.006,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """The same belt, wrapped on its pulleys instead of lying in a straight bar.

    A length of stock is what you buy; a loop is what is in the machine. Placing
    the stock form in an assembly puts a bar through whatever is behind it, so a
    drive that has both pulleys placed uses this: the loop is measured from the
    centre distance the structure actually produced, and its cut length comes
    out of the same geometry rather than a tooth-count rule of thumb.
    """

    from .belt_path import belt_path, belt_solids

    path = belt_path(small_teeth, large_teeth, centre_distance_m, width_m=width_m)
    millimetres = int(round(path.pitch_length_m * 1000))
    return CatalogPart(
        id=part_id or f"belt_gt2_{int(round(width_m * 1000))}mm_{millimetres}mm",
        name=(
            f"GT2 belt, {width_m * 1000:.0f} mm wide, {millimetres} mm "
            f"({path.belt_teeth} teeth), installed"
        ),
        category="transmission",
        standard=(
            f"GT2 2 mm pitch, {width_m * 1000:.0f} mm wide, fibreglass cord, "
            f"cut to {millimetres} mm ({path.belt_teeth} teeth)"
        ),
        material="NBR rubber",
        solids=belt_solids(small_teeth, large_teeth, centre_distance_m, width_m=width_m),
        ports=[
            Port(
                id="bore",
                kind="bore",
                transform=_t((0.0, 0.0, 0.0)),
                designation="driving pulley axis",
                parameters={"diameter_m": 0.0},
            )
        ],
        parameters={
            "profile": f"gt2_{int(round(width_m * 1000))}",
            "length_m": round(path.pitch_length_m, 6),
            "width_m": width_m,
            "pitch_m": 0.002,
            "installed": True,
            **path.as_dict(),
        },
    )


# ------------------------------------------------------------------ #
# Actuation, control, and end effectors
# ------------------------------------------------------------------ #


def hobby_servo(frame: str = "standard", *, part_id: str | None = None) -> CatalogPart:
    """A hobby servo in one of the two de-facto standard envelopes.

    The mounting lugs and their span are the interface that matters: any
    "standard size" servo drops into the same 49.5 mm lug pattern.
    """

    if frame not in SERVO_FRAMES:
        raise ValueError(f"unknown servo frame {frame!r}; expected {sorted(SERVO_FRAMES)}")
    spec = SERVO_FRAMES[frame]
    bx, by, bz = spec["body"]
    lug_z = bz * 0.72
    solids = [
        Solid(shape="box", size_m=(bx, by, bz), color_hex="#26292D", material="ABS"),
        Solid(
            shape="box",
            size_m=(spec["lug_span"], spec["lug_w"], spec["lug_t"]),
            transform=_t((0.0, 0.0, lug_z - bz / 2.0)),
            color_hex="#26292D",
            material="ABS",
        ),
        # The output boss has to sit inside the body width, not overhang it.
        Solid(
            shape="cylinder",
            radius_m=by * 0.30,
            height_m=spec["boss_h"],
            transform=_t((bx * 0.25, 0.0, bz / 2.0 + spec["boss_h"] / 2.0)),
            color_hex="#33373C",
            material="ABS",
        ),
        Solid(
            shape="cylinder",
            radius_m=spec["horn_d"] / 2.0,
            height_m=0.004,
            transform=_t((bx * 0.25, 0.0, bz / 2.0 + spec["boss_h"] + 0.002)),
            color_hex="#E8EDF2",
            material="nylon",
        ),
    ]
    return CatalogPart(
        id=part_id or f"servo_{frame}",
        name=f"Hobby servo, {frame} size",
        category="actuation",
        standard=f"{frame}-size servo envelope, {spec['lug_span'] * 1000:.1f} mm lug span",
        material="ABS",
        solids=solids,
        ports=[
            Port(
                id="lugs",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, lug_z - bz / 2.0 + spec["lug_t"] / 2.0)),
                designation=f"{frame} servo lugs",
                parameters={
                    "span_m": spec["lug_span"],
                    "thread": "M3" if frame == "standard" else "M2",
                },
            ),
            Port(
                id="output",
                kind="shaft",
                transform=_t((bx * 0.25, 0.0, bz / 2.0 + spec["boss_h"] + 0.004)),
                designation=f"{spec['horn_d'] * 1000:.1f} mm spline",
                parameters={"diameter_m": spec["horn_d"]},
            ),
            Port(
                id="lead",
                kind="signal_in",
                transform=_t((-bx / 2.0, 0.0, 0.0)),
                designation="3-wire servo lead",
            ),
        ],
        parameters={
            "frame": frame,
            "lug_span_m": spec["lug_span"],
            "body_m": list(spec["body"]),
            # Stall-class evidence only for this envelope; continuous duty is
            # not published on the common hobby-servo datasheets we ground.
            "continuous_torque_nm": None,
            "continuous_torque_status": "missing",
            # A servo carries its own driver, so it needs power and a pulse,
            # not a separate driver module.
            "electrical": {
                "role": "load",
                "current_a": (
                    1.5 if frame == "giant" else (0.7 if frame == "standard" else 0.25)
                ),
                "voltage_v": 6.0 if frame != "giant" else 7.4,
                "needs_driver": False,
            },
        },
    )


def gear_motor(
    diameter_m: float = 0.025,
    length_m: float = 0.050,
    shaft_diameter_m: float = 0.004,
    *,
    frame: str | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """A brushed DC motor with a round in-line gearbox."""

    if frame is not None:
        if frame not in GEAR_MOTOR_FRAMES:
            raise ValueError(
                f"unknown gear-motor frame {frame!r}; expected {sorted(GEAR_MOTOR_FRAMES)}"
            )
        env = GEAR_MOTOR_FRAMES[frame]
        diameter_m = float(env["diameter_m"])
        length_m = float(env["length_m"])
        shaft_diameter_m = float(env["shaft_diameter_m"])

    shaft_l = 0.012
    solids = [
        Solid(
            shape="cylinder",
            radius_m=diameter_m / 2.0,
            height_m=length_m * 0.55,
            transform=_t((0.0, 0.0, -length_m * 0.225)),
            color_hex="#3B4045",
            material="carbon steel",
        ),
        Solid(
            shape="cylinder",
            radius_m=diameter_m / 2.0 * 0.98,
            height_m=length_m * 0.45,
            transform=_t((0.0, 0.0, length_m * 0.275)),
            color_hex="#8E959D",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="cylinder",
            radius_m=shaft_diameter_m / 2.0,
            height_m=shaft_l,
            transform=_t((0.0, 0.0, length_m / 2.0 + shaft_l / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    return CatalogPart(
        id=part_id or f"gearmotor_{int(round(diameter_m * 1000))}mm",
        name=f"DC gear motor, {diameter_m * 1000:.0f} mm body",
        category="actuation",
        standard=f"round-body gearmotor, {diameter_m * 1000:.0f} mm diameter, "
        f"{shaft_diameter_m * 1000:.0f} mm output shaft",
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="face",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, length_m / 2.0)),
                designation="gearbox face",
                parameters={"thread": "M3"},
            ),
            Port(
                id="shaft",
                kind="shaft",
                transform=_t((0.0, 0.0, length_m / 2.0 + shaft_l)),
                designation=f"{shaft_diameter_m * 1000:.0f} mm",
                parameters={"diameter_m": shaft_diameter_m},
            ),
        ],
        parameters={
            "diameter_m": diameter_m,
            "length_m": length_m,
            "shaft_diameter_m": shaft_diameter_m,
            "frame": frame,
        },
    )


def controller_board(board: str = "raspberry_pi_b", *, part_id: str | None = None) -> CatalogPart:
    """A control board modelled by its published outline and hole pattern.

    Only the mechanical interface is asserted — outline, thickness, and where
    the mounting holes are. Nothing here claims anything electrical.
    """

    if board not in CONTROLLER_BOARDS:
        raise ValueError(f"unknown board {board!r}; expected {sorted(CONTROLLER_BOARDS)}")
    spec = CONTROLLER_BOARDS[board]
    width, depth, thickness = spec["size"]
    solids = [
        Solid(shape="box", size_m=(width, depth, thickness), color_hex="#3A5A45", material="FR-4"),
        # A representative connector bank, so the board is not a bare rectangle.
        Solid(
            shape="box",
            size_m=(width * 0.30, depth * 0.22, 0.011),
            transform=_t((width * 0.26, -depth * 0.30, thickness / 2.0 + 0.0055)),
            color_hex="#5A6068",
            material="ABS",
        ),
    ]
    ports = []
    for index, (hx, hy) in enumerate(spec["holes"], start=1):
        ports.append(
            Port(
                id=f"hole_{index}",
                kind="clearance_hole",
                transform=_t((hx - width / 2.0, hy - depth / 2.0, thickness / 2.0)),
                designation="M2.5" if board == "raspberry_pi_b" else "M3",
                parameters={"diameter_m": spec["hole_d"]},
            )
        )
    ports.append(
        Port(
            id="top",
            kind="face",
            transform=_t((0.0, 0.0, thickness / 2.0)),
            designation="board top",
        )
    )
    ports.append(
        Port(
            id="power",
            kind="power_in",
            transform=_t((-width / 2.0, 0.0, thickness / 2.0)),
            designation="5 V DC",
        )
    )
    ports.append(
        Port(
            id="gpio",
            kind="signal_out",
            transform=_t((0.0, depth / 2.0, thickness / 2.0)),
            designation="header",
        )
    )
    return CatalogPart(
        id=part_id or f"board_{board}",
        name=spec["standard"].split(",")[0],
        category="hardware",
        standard=spec["standard"],
        material="FR-4",
        solids=solids,
        ports=ports,
        parameters={
            "board": board,
            "size_m": list(spec["size"]),
            "hole_count": len(spec["holes"]),
            "electrical": {
                "role": "controller",
                "current_a": 1.2 if board == "raspberry_pi_b" else 0.25,
                "voltage_v": 5.0,
            },
        },
    )


def limit_switch(*, part_id: str | None = None) -> CatalogPart:
    """A subminiature basic switch with a lever, 12.8 x 6.5 x 5.8 mm body."""

    bx, by, bz = 0.0128, 0.0058, 0.0065
    solids = [
        Solid(shape="box", size_m=(bx, by, bz), color_hex="#101317", material="ABS"),
        Solid(
            shape="box",
            size_m=(bx * 0.92, by * 0.35, 0.0004),
            transform=_t((bx * 0.04, 0.0, bz / 2.0 + 0.0006), (0.0, -0.12, 0.0)),
            color_hex="#C9CFD6",
            material="carbon steel",
        ),
        Solid(
            shape="box",
            size_m=(0.0006, by * 0.5, 0.004),
            transform=_t((-bx * 0.3, 0.0, -bz / 2.0 - 0.002)),
            color_hex=BRASS,
            material="brass",
        ),
        Solid(
            shape="box",
            size_m=(0.0006, by * 0.5, 0.004),
            transform=_t((bx * 0.3, 0.0, -bz / 2.0 - 0.002)),
            color_hex=BRASS,
            material="brass",
        ),
    ]
    return CatalogPart(
        id=part_id or "limit_switch_subminiature",
        name="Limit switch, subminiature lever",
        category="hardware",
        standard="subminiature basic switch, 12.8 x 6.5 x 5.8 mm, 9.5 mm hole pitch",
        material="ABS",
        solids=solids,
        ports=[
            Port(
                id="hole_a",
                kind="clearance_hole",
                transform=_t((-0.00475, 0.0, by / 2.0), (-HALF_PI, 0.0, 0.0)),
                designation="M2",
                parameters={"diameter_m": 0.0021},
            ),
            Port(
                id="hole_b",
                kind="clearance_hole",
                transform=_t((0.00475, 0.0, by / 2.0), (-HALF_PI, 0.0, 0.0)),
                designation="M2",
                parameters={"diameter_m": 0.0021},
            ),
        ],
        parameters={
            "body_m": [bx, by, bz],
            "hole_pitch_m": 0.0095,
            "sensing": {
                "kind": "limit_switch",
                "capability_status": "missing",
                "note": "geometry only until trip_pose is declared on the instance",
            },
        },
    )


def rotary_encoder(
    diameter_m: float = 0.038,
    thickness_m: float = 0.012,
    *,
    envelope: str | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """Incremental rotary encoder envelope: geometry + signal port, no counts."""

    if envelope is not None:
        if envelope not in ENCODER_ENVELOPES:
            raise ValueError(
                f"unknown encoder envelope {envelope!r}; expected {sorted(ENCODER_ENVELOPES)}"
            )
        diameter_m = float(ENCODER_ENVELOPES[envelope]["diameter_m"])
        thickness_m = float(ENCODER_ENVELOPES[envelope]["thickness_m"])

    solids = [
        Solid(
            shape="cylinder",
            radius_m=diameter_m / 2.0,
            height_m=thickness_m,
            color_hex="#2A2E33",
            material="ABS",
        ),
        Solid(
            shape="cylinder",
            radius_m=0.003,
            height_m=0.01,
            transform=_t((0.0, 0.0, thickness_m / 2.0 + 0.005)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    return CatalogPart(
        id=part_id or (f"rotary_encoder_{envelope}" if envelope else "rotary_encoder"),
        name="Rotary encoder envelope",
        category="hardware",
        standard=f"encoder envelope Ø{diameter_m * 1000:.0f} x {thickness_m * 1000:.0f} mm",
        material="ABS",
        solids=solids,
        ports=[
            Port(
                id="shaft",
                kind="shaft",
                transform=_t((0.0, 0.0, thickness_m / 2.0 + 0.01)),
                designation="encoder shaft",
                parameters={"diameter_m": 0.006},
            ),
            Port(
                id="signal",
                kind="signal_out",
                transform=_t((-diameter_m / 2.0, 0.0, 0.0)),
                designation="A/B/Z channels",
            ),
            Port(
                id="mount",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, -thickness_m / 2.0)),
                designation="encoder flange",
                parameters={"spacing_m": diameter_m * 0.7, "count": 3, "hole_diameter_m": 0.003},
            ),
        ],
        parameters={
            "envelope": envelope,
            "diameter_m": diameter_m,
            "thickness_m": thickness_m,
            "sensing": {
                "kind": "rotary_encoder",
                "capability_status": "missing",
                "axes": ["angle"],
                "note": "geometry + ports only; calibration missing",
            },
            "electrical": {
                "role": "passive",
                "current_a": 0.05,
                "voltage_v": 5.0,
            },
        },
    )


def imu_module(
    size_m: tuple[float, float, float] = (0.020, 0.015, 0.004),
    *,
    envelope: str | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """IMU board envelope: geometry + signal port; no calibrated noise model."""

    if envelope is not None:
        if envelope not in IMU_ENVELOPES:
            raise ValueError(
                f"unknown IMU envelope {envelope!r}; expected {sorted(IMU_ENVELOPES)}"
            )
        env = IMU_ENVELOPES[envelope]
        size_m = (float(env["width_m"]), float(env["depth_m"]), float(env["height_m"]))

    sx, sy, sz = size_m
    solids = [
        Solid(shape="box", size_m=(sx, sy, sz), color_hex="#1B5E20", material="ABS"),
    ]
    return CatalogPart(
        id=part_id or (f"imu_module_{envelope}" if envelope else "imu_module"),
        name="IMU module envelope",
        category="hardware",
        standard=f"IMU envelope {sx * 1000:.0f}x{sy * 1000:.0f}x{sz * 1000:.0f} mm",
        material="ABS",
        solids=solids,
        ports=[
            Port(
                id="signal",
                kind="signal_out",
                transform=_t((-sx / 2.0, 0.0, 0.0)),
                designation="SPI/I2C",
            ),
            Port(
                id="mount",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, -sz / 2.0)),
                designation="board mounts",
                parameters={"spacing_m": min(sx, sy) * 0.7, "count": 4, "hole_diameter_m": 0.002},
            ),
        ],
        parameters={
            "envelope": envelope,
            "size_m": [sx, sy, sz],
            "sensing": {
                "kind": "imu",
                "capability_status": "missing",
                "axes": ["accel", "gyro"],
                "note": "geometry + ports only; bias/noise calibration missing",
            },
            "electrical": {
                "role": "passive",
                "current_a": 0.02,
                "voltage_v": 3.3,
            },
        },
    )


def camera_module(
    size_m: tuple[float, float, float] = (0.025, 0.025, 0.020),
    *,
    envelope: str | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """Board-camera envelope. FOV/MTF/distortion remain missing."""

    if envelope is not None:
        if envelope not in CAMERA_ENVELOPES:
            raise ValueError(
                f"unknown camera envelope {envelope!r}; expected {sorted(CAMERA_ENVELOPES)}"
            )
        env = CAMERA_ENVELOPES[envelope]
        size_m = (float(env["width_m"]), float(env["depth_m"]), float(env["height_m"]))
    sx, sy, sz = size_m
    return CatalogPart(
        id=part_id or (f"camera_module_{envelope}" if envelope else "camera_module"),
        name="Board camera envelope",
        category="hardware",
        standard=f"camera envelope {sx * 1000:.0f}x{sy * 1000:.0f}x{sz * 1000:.0f} mm",
        material="ABS",
        solids=[Solid(shape="box", size_m=(sx, sy, sz), color_hex="#1A1A1A", material="ABS")],
        ports=[
            Port(
                id="optical",
                kind="face",
                transform=_t((0.0, 0.0, sz / 2.0)),
                designation="optical axis",
            ),
            Port(
                id="mount",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, -sz / 2.0)),
                designation="board mounts",
                parameters={"spacing_m": min(sx, sy) * 0.7, "count": 4, "hole_diameter_m": 0.002},
            ),
            Port(
                id="signal",
                kind="signal_out",
                transform=_t((-sx / 2.0, 0.0, 0.0)),
                designation="CSI/USB",
            ),
        ],
        parameters={
            "envelope": envelope,
            "size_m": [sx, sy, sz],
            "sensing": {
                "kind": "camera",
                "capability_status": "missing",
                "fov_deg": "missing",
                "mtf": "missing",
                "note": "geometry + ports only; optical calibration missing",
            },
        },
    )


def lidar_module(
    diameter_m: float = 0.070,
    height_m: float = 0.040,
    *,
    envelope: str | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """Spinning LiDAR envelope. Range, angular resolution, and noise stay missing."""

    if envelope is not None:
        if envelope not in LIDAR_ENVELOPES:
            raise ValueError(
                f"unknown LiDAR envelope {envelope!r}; expected {sorted(LIDAR_ENVELOPES)}"
            )
        diameter_m = float(LIDAR_ENVELOPES[envelope]["diameter_m"])
        height_m = float(LIDAR_ENVELOPES[envelope]["height_m"])
    return CatalogPart(
        id=part_id or (f"lidar_module_{envelope}" if envelope else "lidar_module"),
        name="LiDAR envelope",
        category="hardware",
        standard=f"LiDAR envelope Ø{diameter_m * 1000:.0f} x {height_m * 1000:.0f} mm",
        material="ABS",
        solids=[
            Solid(
                shape="cylinder",
                radius_m=diameter_m / 2.0,
                height_m=height_m,
                color_hex="#263238",
                material="ABS",
            )
        ],
        ports=[
            Port(
                id="scan",
                kind="face",
                transform=_t((0.0, 0.0, 0.0)),
                designation="scan plane",
            ),
            Port(
                id="mount",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, -height_m / 2.0)),
                designation="base mounts",
                parameters={"spacing_m": diameter_m * 0.5, "count": 4, "hole_diameter_m": 0.003},
            ),
        ],
        parameters={
            "envelope": envelope,
            "diameter_m": diameter_m,
            "height_m": height_m,
            "sensing": {
                "kind": "lidar",
                "capability_status": "missing",
                "range_m": "missing",
                "note": "geometry + ports only; ranging calibration missing",
            },
        },
    )


def holding_brake(
    diameter_m: float = 0.040,
    length_m: float = 0.025,
    *,
    envelope: str | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """Spring-applied holding-brake envelope. Holding torque remains missing."""

    if envelope is not None:
        if envelope not in BRAKE_ENVELOPES:
            raise ValueError(
                f"unknown brake envelope {envelope!r}; expected {sorted(BRAKE_ENVELOPES)}"
            )
        diameter_m = float(BRAKE_ENVELOPES[envelope]["diameter_m"])
        length_m = float(BRAKE_ENVELOPES[envelope]["length_m"])
    bore = diameter_m * 0.3
    return CatalogPart(
        id=part_id or (f"holding_brake_{envelope}" if envelope else "holding_brake"),
        name="Holding brake envelope",
        category="hardware",
        standard=f"holding brake envelope Ø{diameter_m * 1000:.0f} x {length_m * 1000:.0f} mm",
        material="carbon steel",
        solids=[
            Solid(
                shape="tube",
                radius_m=diameter_m / 2.0,
                inner_radius_m=bore / 2.0,
                height_m=length_m,
                color_hex="#37474F",
                material="carbon steel",
            )
        ],
        ports=[
            Port(
                id="shaft",
                kind="bore",
                transform=_t((0.0, 0.0, 0.0)),
                designation=f"Ø{bore * 1000:.0f} mm",
                parameters={"diameter_m": bore},
            ),
            Port(
                id="housing",
                kind="face",
                transform=_t((0.0, 0.0, -length_m / 2.0)),
                designation="stator face",
            ),
        ],
        parameters={
            "envelope": envelope,
            "diameter_m": diameter_m,
            "length_m": length_m,
            "holding_torque_nm": "missing",
            "actuation": {
                "kind": "holding_brake",
                "capability_status": "missing",
                "note": "geometry + ports only; holding torque not claimed",
            },
        },
    )


def cable_carrier(
    width_m: float = 0.015,
    height_m: float = 0.020,
    length_m: float = 0.200,
    *,
    envelope: str | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """Drag-chain envelope. Bend radius of the *cables* is a separate screen."""

    pitch_m = 0.020
    if envelope is not None:
        if envelope not in CABLE_CARRIER_ENVELOPES:
            raise ValueError(
                f"unknown cable-carrier envelope {envelope!r}; "
                f"expected {sorted(CABLE_CARRIER_ENVELOPES)}"
            )
        env = CABLE_CARRIER_ENVELOPES[envelope]
        width_m = float(env["width_m"])
        height_m = float(env["height_m"])
        length_m = float(env["length_m"])
        pitch_m = float(env["pitch_m"])
    return CatalogPart(
        id=part_id or (f"cable_carrier_{envelope}" if envelope else "cable_carrier"),
        name="Cable carrier envelope",
        category="hardware",
        standard=(
            f"cable carrier envelope {width_m * 1000:.0f}x{height_m * 1000:.0f} mm"
        ),
        material="ABS",
        solids=[
            Solid(
                shape="box",
                size_m=(length_m, width_m, height_m),
                color_hex="#546E7A",
                material="ABS",
            )
        ],
        ports=[
            Port(
                id="fixed",
                kind="face",
                transform=_t((-length_m / 2.0, 0.0, 0.0), (0.0, HALF_PI, 0.0)),
                designation="fixed end",
            ),
            Port(
                id="moving",
                kind="face",
                transform=_t((length_m / 2.0, 0.0, 0.0), (0.0, -HALF_PI, 0.0)),
                designation="moving end",
            ),
        ],
        parameters={
            "envelope": envelope,
            "width_m": width_m,
            "height_m": height_m,
            "length_m": length_m,
            "pitch_m": pitch_m,
            "inner_bend_radius_m": "missing",
            "note": "geometry envelope; cable bend radius is screened separately",
        },
    )


def o_ring(
    section_m: float = 0.002,
    id_m: float = 0.020,
    *,
    envelope: str | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """ISO 3601 metric O-ring envelope. Squeeze/gland design stays missing."""

    if envelope is not None:
        if envelope not in ORING_ENVELOPES:
            raise ValueError(
                f"unknown O-ring envelope {envelope!r}; expected {sorted(ORING_ENVELOPES)}"
            )
        section_m = float(ORING_ENVELOPES[envelope]["section_m"])
        id_m = float(ORING_ENVELOPES[envelope]["id_m"])
    mean = id_m + section_m
    return CatalogPart(
        id=part_id or (f"o_ring_{envelope}" if envelope else "o_ring"),
        name="O-ring",
        category="hardware",
        standard=f"ISO 3601 envelope {section_m * 1000:.0f} x {id_m * 1000:.0f} mm",
        material="NBR rubber",
        solids=[
            Solid(
                shape="tube",
                radius_m=(mean + section_m) / 2.0,
                inner_radius_m=(mean - section_m) / 2.0,
                height_m=section_m,
                color_hex="#24282C",
                material="NBR rubber",
            )
        ],
        ports=[
            Port(
                id="gland",
                kind="face",
                transform=_t((0.0, 0.0, 0.0)),
                designation="gland plane",
            )
        ],
        parameters={
            "envelope": envelope,
            "section_m": section_m,
            "id_m": id_m,
            "standard": "ISO 3601 envelope",
            "squeeze": "missing",
            "ip_rating": "missing",
            "note": "geometry only; gland and IP claims stay missing",
        },
    )


def force_torque_sensor(
    diameter_m: float = 0.045,
    height_m: float = 0.028,
    *,
    envelope: str | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """Six-axis F-T sensor envelope; calibration matrix not claimed."""

    if envelope is not None:
        if envelope not in FT_SENSOR_ENVELOPES:
            raise ValueError(
                f"unknown F-T envelope {envelope!r}; expected {sorted(FT_SENSOR_ENVELOPES)}"
            )
        diameter_m = float(FT_SENSOR_ENVELOPES[envelope]["diameter_m"])
        height_m = float(FT_SENSOR_ENVELOPES[envelope]["height_m"])

    solids = [
        Solid(
            shape="cylinder",
            radius_m=diameter_m / 2.0,
            height_m=height_m,
            color_hex="#455A64",
            material="6061-T6 aluminium",
        ),
    ]
    return CatalogPart(
        id=part_id or (f"force_torque_sensor_{envelope}" if envelope else "force_torque_sensor"),
        name="Force-torque sensor envelope",
        category="hardware",
        standard=f"F-T envelope Ø{diameter_m * 1000:.0f} x {height_m * 1000:.0f} mm",
        material="6061-T6 aluminium",
        solids=solids,
        ports=[
            Port(
                id="tool_side",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, height_m / 2.0)),
                designation="tool flange",
                parameters={"spacing_m": diameter_m * 0.7, "count": 6, "hole_diameter_m": 0.003},
            ),
            Port(
                id="robot_side",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, -height_m / 2.0), (math.pi, 0.0, 0.0)),
                designation="robot flange",
                parameters={"spacing_m": diameter_m * 0.7, "count": 6, "hole_diameter_m": 0.003},
            ),
            Port(
                id="signal",
                kind="signal_out",
                transform=_t((-diameter_m / 2.0, 0.0, 0.0)),
                designation="F/T channels",
            ),
        ],
        parameters={
            "envelope": envelope,
            "diameter_m": diameter_m,
            "height_m": height_m,
            "sensing": {
                "kind": "force_torque",
                "capability_status": "missing",
                "axes": ["fx", "fy", "fz", "tx", "ty", "tz"],
                "note": "geometry + ports only; calibration matrix missing",
            },
            "electrical": {
                "role": "passive",
                "current_a": 0.1,
                "voltage_v": 24.0,
            },
        },
    )


def battery_cell(designation: str = "18650", *, part_id: str | None = None) -> CatalogPart:
    """A cylindrical lithium-ion cell, by size designation."""

    if designation not in BATTERY_CELLS:
        raise ValueError(f"unknown cell {designation!r}; expected {sorted(BATTERY_CELLS)}")
    spec = BATTERY_CELLS[designation]
    radius = spec["diameter"] / 2.0
    solids = [
        Solid(
            shape="cylinder",
            radius_m=radius,
            height_m=spec["length"],
            color_hex="#4A5560",
            material="lithium-ion cell",
        ),
        Solid(
            shape="cylinder",
            radius_m=radius * 0.36,
            height_m=0.0012,
            transform=_t((0.0, 0.0, spec["length"] / 2.0 + 0.0006)),
            color_hex="#C9CFD6",
            material="lithium-ion cell",
        ),
    ]
    return CatalogPart(
        id=part_id or f"cell_{designation}",
        name=f"Cylindrical cell {designation}",
        category="hardware",
        standard=f"{designation} cell, {spec['diameter'] * 1000:.1f} x "
        f"{spec['length'] * 1000:.0f} mm",
        material="lithium-ion cell",
        # Mass is a published cell property, not a volume estimate.
        mass_kg=spec["mass"],
        solids=solids,
        ports=[
            Port(
                id="positive",
                kind="face",
                transform=_t((0.0, 0.0, spec["length"] / 2.0 + 0.0012)),
                designation="positive terminal",
            ),
            Port(
                id="negative",
                kind="face",
                transform=_t((0.0, 0.0, -spec["length"] / 2.0), (math.pi, 0.0, 0.0)),
                designation="negative terminal",
            ),
        ],
        parameters={"designation": designation, **spec},
    )


def battery_pack(
    length_m: float = 0.110,
    width_m: float = 0.040,
    height_m: float = 0.036,
    *,
    mass_kg: float = 0.225,
    nominal_voltage_v: float = 22.2,
    capacity_ah: float = 1.35,
    discharge_rate_c: float = 45.0,
    series_cells: int = 6,
    connector: str = "XT60",
    part_id: str | None = None,
    manufacturer: str = "",
    part_number: str = "",
    preset: str | None = None,
) -> CatalogPart:
    """A grounded battery-pack envelope with terminals and electrical limits.

    The solid is deliberately an envelope, not invented internal cell geometry.
    Published pack dimensions and mass can be passed directly from a grounded
    component record. Electrical values remain parameters so the aerial
    verifier can distinguish a geometric fit from a usable power source.

    ``preset`` selects a named envelope from ``BATTERY_PACK_PRESETS`` (smaller
    packs first). Explicit keyword dimensions override the preset.
    """

    if preset is not None:
        if preset not in BATTERY_PACK_PRESETS:
            raise ValueError(
                f"unknown battery pack preset {preset!r}; "
                f"expected {sorted(BATTERY_PACK_PRESETS)}"
            )
        values = dict(BATTERY_PACK_PRESETS[preset])
        length_m = float(values["length_m"])
        width_m = float(values["width_m"])
        height_m = float(values["height_m"])
        mass_kg = float(values["mass_kg"])
        nominal_voltage_v = float(values["nominal_voltage_v"])
        capacity_ah = float(values["capacity_ah"])
        discharge_rate_c = float(values["discharge_rate_c"])
        series_cells = int(values["series_cells"])
        connector = str(values.get("connector") or connector)
        part_id = part_id or f"battery_pack_{preset}"

    values = {
        "length_m": length_m,
        "width_m": width_m,
        "height_m": height_m,
        "mass_kg": mass_kg,
        "nominal_voltage_v": nominal_voltage_v,
        "capacity_ah": capacity_ah,
        "discharge_rate_c": discharge_rate_c,
    }
    if any(float(value) <= 0 for value in values.values()):
        raise ValueError(f"battery pack values must be positive: {values}")
    if series_cells < 1:
        raise ValueError("battery pack series_cells must be positive")

    lead_length = min(0.045, max(0.018, length_m * 0.22))
    lead_radius = min(width_m, height_m) * 0.035
    x_end = length_m / 2.0
    solids = [
        Solid(
            shape="box",
            size_m=(length_m, width_m, height_m),
            color_hex="#2D3135",
            material="lithium-polymer battery pack",
        ),
        Solid(
            shape="box",
            size_m=(length_m * 0.96, width_m * 1.01, height_m * 0.045),
            transform=_t((0.0, 0.0, height_m * 0.42)),
            color_hex="#C6A43A",
            material="polyimide",
        ),
        Solid(
            shape="cylinder",
            radius_m=lead_radius,
            height_m=lead_length,
            transform=_t(
                (x_end + lead_length / 2.0, -width_m * 0.16, height_m * 0.1),
                (0.0, HALF_PI, 0.0),
            ),
            color_hex="#B52A2A",
            material="copper wire",
        ),
        Solid(
            shape="cylinder",
            radius_m=lead_radius,
            height_m=lead_length,
            transform=_t(
                (x_end + lead_length / 2.0, width_m * 0.16, height_m * 0.1),
                (0.0, HALF_PI, 0.0),
            ),
            color_hex="#17191B",
            material="copper wire",
        ),
    ]
    designation = (
        " ".join(item for item in (manufacturer, part_number) if item).strip()
        or f"{series_cells}S {capacity_ah:g} Ah battery pack"
    )
    return CatalogPart(
        id=part_id or (f"battery_pack_{series_cells}s_{int(round(capacity_ah * 1000))}mah"),
        name=designation,
        category="hardware",
        standard=designation,
        material="lithium-polymer battery pack",
        mass_kg=mass_kg,
        solids=solids,
        ports=[
            Port(
                id="power",
                kind="power_out",
                transform=_t((x_end + lead_length, 0.0, height_m * 0.1), (0.0, HALF_PI, 0.0)),
                designation=connector,
                parameters={
                    "nominal_voltage_v": nominal_voltage_v,
                    "series_cells": series_cells,
                },
            ),
            Port(
                id="mount",
                kind="face",
                transform=_t((0.0, 0.0, -height_m / 2.0), (math.pi, 0.0, 0.0)),
                designation="pack mounting face",
            ),
        ],
        parameters={
            "designation": designation,
            "manufacturer": manufacturer,
            "part_number": part_number,
            "bounding_box_m": [length_m, width_m, height_m],
            "nominal_voltage_v": nominal_voltage_v,
            "capacity_ah": capacity_ah,
            "nominal_energy_wh": nominal_voltage_v * capacity_ah,
            "discharge_rate_c": discharge_rate_c,
            "series_cells": series_cells,
            "connector": connector,
            "electrical": {
                "role": "source",
                "capacity_a": capacity_ah * discharge_rate_c,
                "voltage_v": nominal_voltage_v,
            },
            "geometry_fidelity": "published_envelope",
        },
    )


def electrical_connector(
    series: str = "generic_2pin",
    gender: str = "plug",
    pin_count: int = 2,
    *,
    mating_cycles: int | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """A connector envelope with gender and optional mating-cycle evidence.

    Pins are power/signal ports for net endpoints. Mating cycles stay
    ``missing`` unless a manufacturer figure is supplied — never invented.
    """

    if series not in CONNECTOR_SERIES:
        raise ValueError(
            f"unknown connector series {series!r}; expected {sorted(CONNECTOR_SERIES)}"
        )
    if gender not in {"plug", "receptacle"}:
        raise ValueError(f"gender must be plug or receptacle, not {gender!r}")
    allowed_pins = CONNECTOR_SERIES[series]["pins"]
    if pin_count not in allowed_pins:
        # Still allow any pin in [1,24] for forward-compat harness scaffolding,
        # but prefer the published series pin grid when known.
        if pin_count < 1 or pin_count > 24:
            raise ValueError(f"pin_count out of supported range [1, 24]: {pin_count}")
    body = (0.012 + 0.002 * pin_count, 0.010, 0.008)
    ports = [
        Port(
            id="mate",
            kind="face",
            transform=_t((body[0] / 2.0, 0.0, 0.0), (0.0, HALF_PI, 0.0)),
            designation=f"{series} {gender} mating face",
            parameters={"series": series, "gender": gender},
        )
    ]
    for index in range(1, pin_count + 1):
        y = (index - (pin_count + 1) / 2.0) * 0.0025
        ports.append(
            Port(
                id=f"pin_{index}",
                kind="power_in" if index == 1 else "signal_in",
                transform=_t((-body[0] / 2.0, y, 0.0), (0.0, -HALF_PI, 0.0)),
                designation=f"{series} pin {index}",
                parameters={"pin": str(index)},
            )
        )
    return CatalogPart(
        id=part_id or f"connector_{series}_{gender}_{pin_count}p",
        name=f"Connector {series} {gender}, {pin_count} pin",
        category="electrical",
        standard=f"{series} {gender} connector envelope, {pin_count} pins",
        material="nylon",
        solids=[
            Solid(
                shape="box",
                size_m=body,
                color_hex="#2B2F33" if gender == "plug" else "#4A5560",
                material="nylon",
            )
        ],
        ports=ports,
        parameters={
            "builder": "electrical_connector",
            "procurement": "standard",
            "order_as": f"{series} {gender} {pin_count}-pin connector",
            "series": series,
            "gender": gender,
            "pin_count": pin_count,
            "mating_cycles": mating_cycles,
            "mating_cycles_status": ("declared" if mating_cycles is not None else "missing"),
            "connector": {
                "series": series,
                "gender": gender,
                "pin_count": pin_count,
                "mating_cycles": mating_cycles,
                "mating_cycles_status": ("declared" if mating_cycles is not None else "missing"),
            },
        },
    )


def brushless_motor(
    diameter_m: float = 0.043,
    length_m: float = 0.075,
    *,
    mass_kg: float = 0.298,
    kv_rpm_per_v: float | None = None,
    max_power_w: float | None = None,
    peak_current_a: float | None = None,
    max_thrust_n: float | None = None,
    battery_series_cells_min: int | None = None,
    battery_series_cells_max: int | None = None,
    shaft_diameter_m: float | None = None,
    part_id: str | None = None,
    manufacturer: str = "",
    part_number: str = "",
) -> CatalogPart:
    """An outrunner brushless motor using a grounded overall envelope."""

    if diameter_m <= 0 or length_m <= 0 or mass_kg <= 0:
        raise ValueError("motor diameter, length, and mass must be positive")
    shaft_diameter_m = shaft_diameter_m or max(0.003, diameter_m * 0.09)
    if shaft_diameter_m <= 0 or shaft_diameter_m >= diameter_m:
        raise ValueError("motor shaft diameter must be positive and below body diameter")
    bell_h = length_m * 0.58
    base_h = length_m * 0.14
    shaft_h = length_m * 0.25
    lead_r = max(0.0007, diameter_m * 0.022)
    lead_l = max(0.018, diameter_m * 0.55)
    radius = diameter_m / 2.0
    solids = [
        Solid(
            shape="cylinder",
            radius_m=radius,
            height_m=bell_h,
            transform=_t((0.0, 0.0, length_m * 0.08)),
            color_hex="#343A40",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="cylinder",
            radius_m=radius * 0.83,
            height_m=length_m * 0.22,
            transform=_t((0.0, 0.0, -length_m * 0.30)),
            color_hex=COPPER,
            material="copper winding",
        ),
        Solid(
            shape="cylinder",
            radius_m=radius * 0.96,
            height_m=base_h,
            transform=_t((0.0, 0.0, -length_m / 2.0 + base_h / 2.0)),
            color_hex="#717981",
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="cylinder",
            radius_m=shaft_diameter_m / 2.0,
            height_m=shaft_h,
            transform=_t((0.0, 0.0, length_m / 2.0 + shaft_h / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    for index, color in enumerate(("#D2B21F", "#222428", "#B03B32")):
        y = (index - 1) * lead_r * 2.8
        solids.append(
            Solid(
                shape="cylinder",
                radius_m=lead_r,
                height_m=lead_l,
                transform=_t(
                    (-lead_l / 2.0, y, -length_m * 0.34),
                    (0.0, HALF_PI, 0.0),
                ),
                color_hex=color,
                material="copper wire",
            )
        )

    designation = (
        " ".join(item for item in (manufacturer, part_number) if item).strip()
        or f"{diameter_m * 1000:.0f} mm brushless outrunner"
    )
    performance = {
        key: value
        for key, value in {
            "kv_rpm_per_v": kv_rpm_per_v,
            "max_power_w": max_power_w,
            "peak_current_a": peak_current_a,
            "max_thrust_n": max_thrust_n,
            "battery_series_cells_min": battery_series_cells_min,
            "battery_series_cells_max": battery_series_cells_max,
        }.items()
        if value is not None
    }
    electrical: dict[str, Any] = {
        "role": "load",
        "needs_driver": True,
    }
    if peak_current_a is not None:
        electrical["current_a"] = peak_current_a
    return CatalogPart(
        id=part_id
        or (f"brushless_motor_{int(round(diameter_m * 1000))}x{int(round(length_m * 1000))}mm"),
        name=designation,
        category="actuation",
        standard=designation,
        material="6061-T6 aluminium",
        mass_kg=mass_kg,
        solids=solids,
        ports=[
            Port(
                id="mount",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, -length_m / 2.0), (math.pi, 0.0, 0.0)),
                designation="multirotor motor mount",
                parameters={"outside_diameter_m": diameter_m},
            ),
            Port(
                id="shaft",
                kind="shaft",
                transform=_t((0.0, 0.0, length_m / 2.0 + shaft_h)),
                designation=f"{shaft_diameter_m * 1000:.1f} mm shaft",
                parameters={"diameter_m": shaft_diameter_m},
            ),
            Port(
                id="phases",
                kind="power_in",
                transform=_t((-lead_l, 0.0, -length_m * 0.34), (0.0, -HALF_PI, 0.0)),
                designation="three-phase motor",
            ),
        ],
        parameters={
            "designation": designation,
            "manufacturer": manufacturer,
            "part_number": part_number,
            "bounding_box_m": [diameter_m, diameter_m, length_m],
            "performance": performance,
            "electrical": electrical,
            "geometry_fidelity": "published_envelope_with_parametric_features",
        },
    )


def electronic_speed_controller(
    length_m: float = 0.115,
    width_m: float = 0.057,
    height_m: float = 0.0265,
    *,
    mass_kg: float = 0.2835,
    continuous_current_a: float = 35.0,
    peak_current_a: float = 65.0,
    max_series_cells: int | None = None,
    part_id: str | None = None,
    manufacturer: str = "",
    part_number: str = "",
) -> CatalogPart:
    """A grounded electronic speed controller envelope and typed terminals."""

    values = (
        length_m,
        width_m,
        height_m,
        mass_kg,
        continuous_current_a,
        peak_current_a,
    )
    if any(float(value) <= 0 for value in values):
        raise ValueError("ESC dimensions, mass, and current ratings must be positive")
    if peak_current_a < continuous_current_a:
        raise ValueError("ESC peak current must not be below continuous current")

    cable_l = min(0.055, max(0.025, length_m * 0.32))
    cable_r = max(0.0008, min(width_m, height_m) * 0.045)
    solids = [
        Solid(
            shape="box",
            size_m=(length_m, width_m, height_m),
            color_hex="#25292D",
            material="potted electronics",
        ),
        Solid(
            shape="box",
            size_m=(length_m * 0.72, width_m * 0.72, height_m * 0.08),
            transform=_t((0.0, 0.0, height_m * 0.52)),
            color_hex="#606970",
            material="6061-T6 aluminium",
        ),
    ]
    for side, color in ((-1.0, "#B52A2A"), (1.0, "#17191B")):
        solids.append(
            Solid(
                shape="cylinder",
                radius_m=cable_r,
                height_m=cable_l,
                transform=_t(
                    (-length_m / 2.0 - cable_l / 2.0, side * width_m * 0.16, 0.0),
                    (0.0, HALF_PI, 0.0),
                ),
                color_hex=color,
                material="copper wire",
            )
        )
    for index, color in enumerate(("#D2B21F", "#222428", "#B03B32")):
        solids.append(
            Solid(
                shape="cylinder",
                radius_m=cable_r * 0.8,
                height_m=cable_l,
                transform=_t(
                    (length_m / 2.0 + cable_l / 2.0, (index - 1) * cable_r * 2.7, 0.0),
                    (0.0, HALF_PI, 0.0),
                ),
                color_hex=color,
                material="copper wire",
            )
        )
    designation = (
        " ".join(item for item in (manufacturer, part_number) if item).strip()
        or f"{continuous_current_a:g} A brushless ESC"
    )
    performance: dict[str, Any] = {
        "continuous_current_a": continuous_current_a,
        "peak_current_a": peak_current_a,
    }
    if max_series_cells is not None:
        performance["max_series_cells"] = max_series_cells
    return CatalogPart(
        id=part_id or f"esc_{int(round(continuous_current_a))}a",
        name=designation,
        category="hardware",
        standard=designation,
        material="potted electronics",
        mass_kg=mass_kg,
        solids=solids,
        ports=[
            Port(
                id="dc_in",
                kind="power_in",
                transform=_t((-length_m / 2.0 - cable_l, 0.0, 0.0), (0.0, -HALF_PI, 0.0)),
                designation="DC battery input",
            ),
            Port(
                id="motor_out",
                kind="power_out",
                transform=_t((length_m / 2.0 + cable_l, 0.0, 0.0), (0.0, HALF_PI, 0.0)),
                designation="three-phase motor",
            ),
            Port(
                id="control",
                kind="signal_in",
                transform=_t((0.0, -width_m / 2.0, 0.0), (HALF_PI, 0.0, 0.0)),
                designation="motor control",
            ),
            Port(
                id="mount",
                kind="face",
                transform=_t((0.0, 0.0, -height_m / 2.0), (math.pi, 0.0, 0.0)),
                designation="ESC mounting face",
            ),
        ],
        parameters={
            "designation": designation,
            "manufacturer": manufacturer,
            "part_number": part_number,
            "bounding_box_m": [length_m, width_m, height_m],
            "performance": performance,
            "electrical": {
                "role": "driver",
                "current_a": 0.0,
                "switched_a": continuous_current_a,
            },
            "geometry_fidelity": "published_envelope_with_parametric_features",
        },
    )


def propeller(
    diameter_m: float = 0.4572,
    pitch_m: float = 0.17018,
    *,
    mass_kg: float = 0.034,
    blade_count: int = 2,
    max_thrust_n: float | None = None,
    hub_diameter_m: float | None = None,
    part_id: str | None = None,
    manufacturer: str = "",
    part_number: str = "",
) -> CatalogPart:
    """A twisted multi-segment propeller in its published swept diameter."""

    if diameter_m <= 0 or pitch_m <= 0 or mass_kg <= 0:
        raise ValueError("propeller diameter, pitch, and mass must be positive")
    if blade_count < 2 or blade_count > 6:
        raise ValueError("propeller blade_count must be between 2 and 6")
    hub_diameter_m = hub_diameter_m or min(0.060, diameter_m * 0.10)
    if hub_diameter_m <= 0 or hub_diameter_m >= diameter_m:
        raise ValueError("propeller hub diameter must be inside swept diameter")
    hub_r = hub_diameter_m / 2.0
    outer_r = diameter_m / 2.0
    blade_length = outer_r - hub_r * 0.75
    thickness = max(0.0022, diameter_m * 0.006)
    visual_solids = [
        Solid(
            shape="cylinder",
            radius_m=hub_r,
            height_m=thickness * 2.2,
            color_hex="#191C1F",
            material="carbon-fibre composite",
        ),
        Solid(
            shape="cylinder",
            radius_m=hub_r * 0.24,
            height_m=thickness * 2.6,
            color_hex=STEEL,
            material="stainless A2",
        ),
    ]
    # Blade planform. The previous version stepped a constant-taper chord across
    # six square-ended boxes, which is defensible as a mass and swept-volume
    # stand-in and reads on screen as a stack of planks — every silhouette cue
    # that says "propeller" rather than "paddle" lives in the planform.
    #
    # Three things are added, all cheap and all visible: chord peaks near 30%
    # span and falls away to a narrow tip instead of tapering linearly from the
    # root; the blade sweeps aft with the square of span, the way a multirotor
    # blade does to move the centre of pressure behind the pitch axis; and the
    # segments overlap so the twist reads as a continuous surface. The pitch
    # angle is unchanged — it is the one part of this that was already derived
    # from published geometry rather than drawn.
    segments = 16
    chord_max = diameter_m * 0.088
    radial_start = hub_r * 0.72
    segment_length = blade_length / segments
    for blade in range(blade_count):
        azimuth = 2.0 * math.pi * blade / blade_count
        for index in range(segments):
            fraction = (index + 0.5) / segments
            radius = radial_start + (index + 0.5) * segment_length
            # Elliptical-ish loading: wide at the working station, narrow at the
            # root fairing and at the tip.
            if fraction < 0.30:
                shape_factor = 0.55 + 0.45 * (fraction / 0.30)
            else:
                shape_factor = 1.0 - 0.80 * ((fraction - 0.30) / 0.70) ** 1.7
            chord = max(chord_max * shape_factor, chord_max * 0.14)
            local_thickness = max(0.0016, chord * 0.085)
            pitch_angle = math.atan2(
                pitch_m,
                max(1e-9, 2.0 * math.pi * radius),
            )
            # Aft sweep, tangential to the blade axis.
            sweep = 0.42 * chord_max * fraction ** 2
            x = radius * math.cos(azimuth) - sweep * math.sin(azimuth)
            y = radius * math.sin(azimuth) + sweep * math.cos(azimuth)
            visual_solids.append(
                Solid(
                    shape="box",
                    size_m=(segment_length * 1.35, chord, local_thickness),
                    transform=_t(
                        (x, y, 0.0),
                        (pitch_angle, 0.0, azimuth),
                    ),
                    color_hex=CARBON_FIBRE,
                    material="carbon-fibre composite",
                )
            )
        # Rounded tip cap, so the blade ends in a curve rather than a cut face.
        tip_radius = radial_start + blade_length
        tip_chord = max(chord_max * 0.14, 0.004)
        tip_sweep = 0.42 * chord_max
        visual_solids.append(
            Solid(
                shape="cylinder",
                radius_m=tip_chord / 2.0,
                height_m=max(0.0016, tip_chord * 0.085),
                transform=_t(
                    (tip_radius * math.cos(azimuth) - tip_sweep * math.sin(azimuth),
                     tip_radius * math.sin(azimuth) + tip_sweep * math.cos(azimuth),
                     0.0),
                    (0.0, 0.0, azimuth),
                ),
                color_hex=CARBON_FIBRE,
                material="carbon-fibre composite",
            )
        )
    designation = " ".join(item for item in (manufacturer, part_number) if item).strip() or (
        f"{diameter_m / 0.0254:g} x {pitch_m / 0.0254:g} in {blade_count}-blade propeller"
    )
    performance = {
        "diameter_m": diameter_m,
        "pitch_m": pitch_m,
        **({"max_thrust_n": max_thrust_n} if max_thrust_n is not None else {}),
    }
    swept_height = max(0.004, diameter_m * 0.025)
    # Blade solids persist in documents. Collision stays the swept disk via
    # ``collision_proxy`` so tip-clearance checks do not depend on display_mesh
    # (which is excluded from JSON serialization).
    return CatalogPart(
        id=part_id or (f"propeller_{int(round(diameter_m * 1000))}x{int(round(pitch_m * 1000))}mm"),
        name=designation,
        category="transmission",
        standard=designation,
        material="carbon-fibre composite",
        mass_kg=mass_kg,
        solids=list(visual_solids),
        display_mesh=combine(item.mesh() for item in visual_solids),
        ports=[
            Port(
                id="hub",
                kind="bore",
                transform=_t((0.0, 0.0, -thickness * 1.1), (math.pi, 0.0, 0.0)),
                designation="propeller hub",
                parameters={"estimated_hub_diameter_m": hub_diameter_m},
            ),
        ],
        parameters={
            "designation": designation,
            "manufacturer": manufacturer,
            "part_number": part_number,
            "blade_count": blade_count,
            "performance": performance,
            "bounding_box_m": [
                diameter_m,
                diameter_m,
                swept_height,
            ],
            "collision_proxy": "propeller_swept_disk",
            "collision_height_m": swept_height,
            "geometry_fidelity": "published_swept_diameter_parametric_blades",
            "geometry_estimated": True,
            "builder": "propeller",
        },
    )


def flight_controller(
    length_m: float = 0.094,
    width_m: float = 0.044,
    height_m: float = 0.030,
    *,
    mass_kg: float = 0.073,
    part_id: str | None = None,
    manufacturer: str = "",
    part_number: str = "",
) -> CatalogPart:
    """Avionics flight controller envelope with power and PWM ports."""

    if min(length_m, width_m, height_m, mass_kg) <= 0:
        raise ValueError("flight controller dimensions and mass must be positive")
    designation = (
        " ".join(item for item in (manufacturer, part_number) if item).strip()
        or "flight controller"
    )
    return CatalogPart(
        id=part_id or "flight_controller",
        name=designation,
        category="hardware",
        standard=designation,
        material="potted electronics",
        mass_kg=mass_kg,
        solids=[
            Solid(
                shape="box",
                size_m=(length_m, width_m, height_m),
                color_hex="#C45C26",
                material="potted electronics",
            )
        ],
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=_t((0.0, 0.0, -height_m / 2.0), (math.pi, 0.0, 0.0)),
            ),
            Port(id="power_in", kind="power_in", transform=_t((-length_m / 2.0, 0.0, 0.0))),
            Port(id="pwm_out", kind="signal_out", transform=_t((length_m / 2.0, 0.0, 0.0))),
        ],
        parameters={
            "builder": "flight_controller",
            # Declared so the rail it sits on has a current to check. A
            # component with no draw makes its supply net sum to zero,
            # and a voltage-drop check on zero amps always passes.
            # autopilot: MCU, IMUs, SD, USB housekeeping.
            "electrical": {"role": "load", "current_a": 0.55,
                           "voltage_v": 5.0},
        },
    )


def radio_receiver(
    length_m: float = 0.056,
    width_m: float = 0.033,
    height_m: float = 0.013,
    *,
    mass_kg: float = 0.035,
    part_id: str | None = None,
    manufacturer: str = "",
    part_number: str = "",
) -> CatalogPart:
    if min(length_m, width_m, height_m, mass_kg) <= 0:
        raise ValueError("radio dimensions and mass must be positive")
    designation = (
        " ".join(item for item in (manufacturer, part_number) if item).strip() or "radio receiver"
    )
    return CatalogPart(
        id=part_id or "radio_receiver",
        name=designation,
        category="hardware",
        standard=designation,
        material="potted electronics",
        mass_kg=mass_kg,
        solids=[
            Solid(
                shape="box",
                size_m=(length_m, width_m, height_m),
                color_hex="#2F6F4E",
                material="potted electronics",
            )
        ],
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=_t((0.0, 0.0, -height_m / 2.0), (math.pi, 0.0, 0.0)),
            ),
            Port(id="uart", kind="signal_out", transform=_t((length_m / 2.0, 0.0, 0.0))),
            Port(id="power_in", kind="power_in", transform=_t((-length_m / 2.0, 0.0, 0.0))),
        ],
        parameters={
            "builder": "radio_receiver",
            # Declared so the rail it sits on has a current to check. A
            # component with no draw makes its supply net sum to zero,
            # and a voltage-drop check on zero amps always passes.
            # telemetry radio, continuous; TX bursts are higher.
            "electrical": {"role": "load", "current_a": 0.25,
                           "voltage_v": 5.0},
        },
    )


def gnss_module(
    length_m: float = 0.068,
    width_m: float = 0.068,
    height_m: float = 0.016,
    *,
    mass_kg: float = 0.0502,
    part_id: str | None = None,
    manufacturer: str = "",
    part_number: str = "",
) -> CatalogPart:
    if min(length_m, width_m, height_m, mass_kg) <= 0:
        raise ValueError("GNSS dimensions and mass must be positive")
    designation = (
        " ".join(item for item in (manufacturer, part_number) if item).strip() or "GNSS module"
    )
    return CatalogPart(
        id=part_id or "gnss_module",
        name=designation,
        category="hardware",
        standard=designation,
        material="potted electronics",
        mass_kg=mass_kg,
        solids=[
            Solid(
                shape="box",
                size_m=(length_m, width_m, height_m),
                color_hex="#E8E2D0",
                material="potted electronics",
            )
        ],
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=_t((0.0, 0.0, -height_m / 2.0), (math.pi, 0.0, 0.0)),
            ),
            Port(id="can", kind="signal_out", transform=_t((length_m / 2.0, 0.0, 0.0))),
            Port(id="power_in", kind="power_in", transform=_t((-length_m / 2.0, 0.0, 0.0))),
        ],
        parameters={
            "builder": "gnss_module",
            # Declared so the rail it sits on has a current to check. A
            # component with no draw makes its supply net sum to zero,
            # and a voltage-drop check on zero amps always passes.
            # GNSS receiver with compass and LED.
            "electrical": {"role": "load", "current_a": 0.15,
                           "voltage_v": 5.0},
        },
    )


def power_module(
    length_m: float = 0.035,
    width_m: float = 0.030,
    height_m: float = 0.012,
    *,
    mass_kg: float = 0.028,
    part_id: str | None = None,
    manufacturer: str = "",
    part_number: str = "",
) -> CatalogPart:
    if min(length_m, width_m, height_m, mass_kg) <= 0:
        raise ValueError("power module dimensions and mass must be positive")
    designation = (
        " ".join(item for item in (manufacturer, part_number) if item).strip() or "power module"
    )
    return CatalogPart(
        id=part_id or "power_module",
        name=designation,
        category="hardware",
        standard=designation,
        material="potted electronics",
        mass_kg=mass_kg,
        solids=[
            Solid(
                shape="box",
                size_m=(length_m, width_m, height_m),
                color_hex="#4A5560",
                material="potted electronics",
            )
        ],
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=_t((0.0, 0.0, -height_m / 2.0), (math.pi, 0.0, 0.0)),
            ),
            Port(id="battery_in", kind="power_in", transform=_t((-length_m / 2.0, 0.0, 0.0))),
            Port(id="5v_out", kind="power_out", transform=_t((length_m / 2.0, 0.0, 0.0))),
        ],
        parameters={
            "builder": "power_module",
            # Source on the 5 V side: without a declared supply the rail
            # has loads and nothing feeding them, which is a different
            # fault from an undersized wire and should read as one.
            "electrical": {"role": "source", "capacity_a": 3.0,
                           "voltage_v": 5.0},
        },
    )


def multirotor_frame_geometry(
    *,
    rotor_count: int = 4,
    motor_radius_m: float = 0.36,
    arm_width_m: float = 0.022,
    arm_height_m: float = 0.012,
    centre_diameter_m: float = 0.18,
) -> dict[str, float]:
    """Every dimension the frame is built from, derived once.

    The cut list a shop works from and the solids the drawing is
    projected from have to be the same frame. They were computed separately, so changing the
    centre from one thick billet to two thin decks moved the geometry and left
    the cut list quoting 21.6 mm plate that no longer existed anywhere in the
    design. Both now read this.
    """

    deck_thickness_m = max(0.002, arm_height_m * 0.17)
    if rotor_count == 1:
        # Central mast: no arm length; pad sits on the centre deck.
        return {
            "deck_thickness_m": deck_thickness_m,
            "deck_count": 2.0,
            "deck_offset_m": (arm_height_m + deck_thickness_m) / 2.0,
            "deck_top_m": arm_height_m / 2.0 + deck_thickness_m,
            "deck_diameter_m": centre_diameter_m,
            "arm_length_m": 0.0,
            "arm_centre_m": 0.0,
            "pad_diameter_m": arm_width_m * 2.1,
            "pad_thickness_m": arm_height_m,
        }
    return {
        "deck_thickness_m": deck_thickness_m,
        "deck_count": 2.0,
        "deck_offset_m": (arm_height_m + deck_thickness_m) / 2.0,
        "deck_top_m": arm_height_m / 2.0 + deck_thickness_m,
        "deck_diameter_m": centre_diameter_m,
        "arm_length_m": motor_radius_m - centre_diameter_m * 0.22,
        "arm_centre_m": (motor_radius_m + centre_diameter_m * 0.22) / 2.0,
        "pad_diameter_m": arm_width_m * 2.1,
        "pad_thickness_m": arm_height_m,
    }


def multirotor_frame(
    rotor_count: int = 4,
    motor_radius_m: float = 0.36,
    *,
    arm_width_m: float = 0.022,
    arm_height_m: float = 0.012,
    centre_diameter_m: float = 0.18,
    mass_kg: float = 0.62,
    motor_bolt: str = "M3",
    motor_bolt_circle_m: float = 0.025,
    motor_bolt_count: int = 4,
    controller_bolt: str = "M3",
    controller_pattern_m: float = 0.0305,
    part_id: str | None = None,
) -> CatalogPart:
    """A parameterised, fabricable multirotor frame with real mounting holes.

    The mounting features are ``cut`` primitives carrying thread designations,
    not just named faces. That is the whole difference between a frame you can
    place and a frame you can have made: holes that exist in the geometry flow
    into the fastener schedule, the drill schedule and the drawing on their own,
    because those subsystems read hole features rather than knowing anything
    about aircraft.

    Before this the frame had mount *ports* and no holes at all, so a complete
    quadcopter design produced zero fastener patterns and zero drilled holes —
    forty-odd screws that nobody had specified and a fabricated part with no
    features to quote.

    ``motor_bolt_circle_m`` should come from the motor actually selected; the
    default is the common 25 mm pattern for 35xx-class outrunners.
    """

    if rotor_count not in {1, 4, 6, 8}:
        raise ValueError("multirotor frame supports 1, 4, 6, or 8 rotors")
    values = (
        motor_radius_m if rotor_count > 1 else centre_diameter_m,
        arm_width_m,
        arm_height_m,
        centre_diameter_m,
        mass_kg,
    )
    if any(value <= 0 for value in values):
        raise ValueError("multirotor frame dimensions and mass must be positive")
    if rotor_count > 1 and motor_radius_m <= centre_diameter_m / 2.0:
        raise ValueError("motor radius must extend beyond the centre plate")
    if motor_bolt_count < 2:
        raise ValueError("a motor mount needs at least two bolts")
    from .fasteners import THREADS

    for thread in (motor_bolt, controller_bolt):
        if thread not in THREADS:
            raise ValueError(
                f"unknown thread {thread!r}; expected {sorted(THREADS)}"
            )
    # Clearance holes, not tapped: a motor bolts down through the arm.
    motor_hole_r = THREADS[motor_bolt].clearance_m["normal"] / 2.0
    controller_hole_r = THREADS[controller_bolt].clearance_m["normal"] / 2.0
    hole_depth = arm_height_m * 6.0
    holes: list[Solid] = []
    hole_ports: list[Port] = []

    def _drill(x: float, y: float, radius: float, thread: str, note: str) -> None:
        index = len(hole_ports) + 1
        holes.append(
            Solid(
                shape="cylinder", radius_m=radius, height_m=hole_depth,
                transform=_t((x, y, 0.0)), operation="cut",
                color_hex=CARBON_FIBRE, material="carbon-fibre composite",
            )
        )
        hole_ports.append(
            Port(
                id=f"hole_{index}", kind="clearance_hole",
                transform=_t((x, y, 0.0)), designation=thread,
                parameters={
                    "diameter_m": radius * 2.0,
                    "depth_m": hole_depth,
                    "hole_status": "modelled",
                    "note": note,
                },
            )
        )

    geometry = multirotor_frame_geometry(
        rotor_count=rotor_count,
        motor_radius_m=motor_radius_m,
        arm_width_m=arm_width_m,
        arm_height_m=arm_height_m,
        centre_diameter_m=centre_diameter_m,
    )
    deck_thickness_m = geometry["deck_thickness_m"]
    deck_offset_m = geometry["deck_offset_m"]
    deck_top_m = geometry["deck_top_m"]
    solids = [
        Solid(
            shape="cylinder",
            radius_m=centre_diameter_m / 2.0,
            height_m=deck_thickness_m,
            transform=_t((0.0, 0.0, sign * deck_offset_m)),
            color_hex=CARBON_FIBRE,
            material="carbon-fibre composite",
        )
        for sign in (-1.0, 1.0)
    ]
    ports = [
        Port(
            id="battery",
            kind="face",
            transform=_t((0.0, 0.0, -deck_top_m), (math.pi, 0.0, 0.0)),
            designation="battery tray",
        )
    ]
    # Landing gear. The frame had none, so a complete aircraft rested on its
    # own motor bells and the propellers swept below the lowest point on the
    # vehicle — which is both wrong to look at and wrong as geometry, because
    # ground clearance is what decides whether a blade strikes on touchdown.
    # Two skids on inverted-V legs, splayed outboard for tip-over margin.
    gear_height = max(0.075, centre_diameter_m * 0.62)
    gear_spread = centre_diameter_m * 0.72
    skid_length = centre_diameter_m * 1.45
    leg_thickness = arm_width_m * 0.55
    for side in (-1.0, 1.0):
        skid_y = side * gear_spread
        solids.append(
            Solid(
                shape="cylinder",
                radius_m=leg_thickness * 0.62,
                height_m=skid_length,
                # Lying along X, at the bottom of the legs.
                transform=_t((0.0, skid_y, -gear_height),
                             (0.0, math.pi / 2.0, 0.0)),
                color_hex="#23272B",
                material="carbon-fibre composite",
            )
        )
        for end in (-1.0, 1.0):
            # Splayed leg: top at the deck, foot outboard on the skid.
            # Attached at the deck rim, not inboard of it. A leg rooted near the
            # centreline runs straight through wherever the battery hangs, and
            # on an endurance airframe the pack occupies most of that volume.
            top = (0.0, side * centre_diameter_m * 0.47, -deck_offset_m)
            foot = (end * skid_length * 0.34, skid_y, -gear_height)
            span = tuple(foot[k] - top[k] for k in range(3))
            length = math.sqrt(sum(v * v for v in span)) or 1e-6
            centre = tuple((foot[k] + top[k]) / 2.0 for k in range(3))
            # Orient the leg along its own span.
            tilt = math.acos(max(-1.0, min(1.0, -span[2] / length)))
            yaw = math.atan2(span[1], span[0])
            solids.append(
                Solid(
                    shape="cylinder",
                    radius_m=leg_thickness * 0.5,
                    height_m=length,
                    transform=_t(centre, (0.0, math.pi - tilt, yaw)),
                    color_hex="#23272B",
                    material="carbon-fibre composite",
                )
            )

    arm_length = geometry["arm_length_m"]
    arm_centre = geometry["arm_centre_m"]
    for index in range(rotor_count):
        if rotor_count == 1:
            angle = 0.0
            motor_x = 0.0
            motor_y = 0.0
            esc_x = centre_diameter_m * 0.22
            esc_y = 0.0
            x = 0.0
            y = 0.0
        else:
            angle = math.pi / 4.0 + 2.0 * math.pi * index / rotor_count
            x = arm_centre * math.cos(angle)
            y = arm_centre * math.sin(angle)
            motor_x = motor_radius_m * math.cos(angle)
            motor_y = motor_radius_m * math.sin(angle)
            esc_radius = motor_radius_m * 0.56
            esc_x = esc_radius * math.cos(angle)
            esc_y = esc_radius * math.sin(angle)
        solids_to_add = []
        if rotor_count > 1:
            solids_to_add.extend(
                [
                    # A tapered tube, not a rectangular stick. Multirotor arms are
                    # drawn or rolled tube because bending load falls off toward the
                    # motor: the section can shrink outboard, and it does. A cone
                    # carries that taper directly, and the cone's own axis is Z, so
                    # it is laid down along the arm and then swung to its azimuth.
                    # Sized from the arm's *height*, not its width, and left on the
                    # original centreline. A round section as wide as the old box
                    # stands 10 mm taller and 10 mm lower than the flat one it
                    # replaced, and both ends of that matter: raising it pushed the
                    # tube up through four motors and four ESCs, and dropping it to
                    # fix that clipped the battery near the hub. Matching the height
                    # keeps every mounting datum exactly where it was, and the
                    # section is still round, which is the part that was wrong.
                    Solid(
                        shape="cone",
                        radius_m=arm_height_m / 2.0,
                        top_radius_m=arm_height_m * 0.36,
                        height_m=arm_length,
                        transform=_t((x, y, 0.0), (0.0, math.pi / 2.0, angle)),
                        color_hex=CARBON_FIBRE,
                        material="carbon-fibre composite",
                    ),
                ]
            )
        solids_to_add.append(
            # The motor pad is the widened end of the arm, coplanar with
            # it. Standing it proud of the arm added height a bolt has to
            # cross without adding anything a motor sits on.
            Solid(
                shape="cylinder",
                radius_m=geometry["pad_diameter_m"] / 2.0,
                height_m=geometry["pad_thickness_m"],
                transform=_t((motor_x, motor_y, 0.0)),
                color_hex=CARBON_FIBRE,
                material="carbon-fibre composite",
            ),
        )
        solids.extend(solids_to_add)
        # The motor's own bolt circle, drilled through the arm boss.
        for bolt in range(motor_bolt_count):
            bolt_angle = 2.0 * math.pi * bolt / motor_bolt_count + math.pi / 4.0
            _drill(
                motor_x + motor_bolt_circle_m / 2.0 * math.cos(bolt_angle),
                motor_y + motor_bolt_circle_m / 2.0 * math.sin(bolt_angle),
                motor_hole_r,
                motor_bolt,
                f"motor {index + 1} mount",
            )
        ports.append(
            Port(
                id=f"motor_{index + 1}",
                kind="bolt_pattern",
                transform=_t((motor_x, motor_y, arm_height_m / 2.0)),
                designation="multirotor motor mount",
                parameters={"rotor_index": index},
            )
        )
        ports.append(
            Port(
                id=f"esc_{index + 1}",
                kind="face",
                transform=_t(
                    (esc_x, esc_y, arm_height_m / 2.0),
                    (0.0, 0.0, angle),
                ),
                designation="arm-top ESC mount",
                parameters={"rotor_index": index},
            )
        )
    # Flight-controller deck: the 30.5 mm square pattern every Pixhawk-class
    # board uses.
    half = controller_pattern_m / 2.0
    for dx, dy in ((half, half), (-half, half), (half, -half), (-half, -half)):
        _drill(
            dx, -centre_diameter_m * 0.22 + dy, controller_hole_r,
            controller_bolt, "flight controller deck",
        )
    ports.extend(
        [
            Port(
                id="flight_controller",
                kind="face",
                transform=_t((0.0, -centre_diameter_m * 0.22, deck_top_m)),
                designation="flight controller deck",
            ),
            Port(
                id="power_module",
                kind="face",
                transform=_t(
                    (centre_diameter_m * 0.28, centre_diameter_m * 0.12, deck_top_m)
                ),
                designation="power module pad",
            ),
            Port(
                id="radio",
                kind="face",
                transform=_t(
                    (-centre_diameter_m * 0.28, centre_diameter_m * 0.12, deck_top_m)
                ),
                designation="radio / telemetry pad",
            ),
            Port(
                id="gnss",
                kind="face",
                transform=_t(
                    (0.0, centre_diameter_m * 0.30, deck_top_m + arm_height_m * 1.25)
                ),
                designation="GNSS mast pad",
            ),
        ]
    )
    # Cuts go last: a subtractive primitive removes from everything declared
    # before it, so the arms and bosses must already exist.
    solids.extend(holes)
    ports.extend(hole_ports)
    return CatalogPart(
        id=part_id or (f"multirotor_frame_{rotor_count}x{int(round(motor_radius_m * 2000))}mm"),
        name=(f"{rotor_count}-rotor frame, {motor_radius_m * 2000:.0f} mm motor span"),
        category="custom",
        standard="parameterised multirotor frame",
        material="carbon-fibre composite",
        mass_kg=mass_kg,
        solids=solids,
        ports=ports,
        parameters={
            "rotor_count": rotor_count,
            "motor_radius_m": motor_radius_m,
            "motor_span_m": motor_radius_m * 2.0,
            "arm_width_m": arm_width_m,
            "arm_height_m": arm_height_m,
            "centre_diameter_m": centre_diameter_m,
            "mass_status": "estimated",
            "geometry_fidelity": "parametric_fabrication_concept",
        },
    )


def suction_cup(
    diameter_m: float = 0.020,
    thread: str = "M6",
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A bellows vacuum cup on a threaded stem."""

    lip = diameter_m / 2.0
    solids = [
        Solid(
            shape="cone",
            radius_m=lip,
            top_radius_m=lip * 0.45,
            height_m=diameter_m * 0.42,
            transform=_t((0.0, 0.0, diameter_m * 0.21)),
            color_hex="#3A2F2C",
            material="silicone rubber",
        ),
        Solid(
            shape="tube",
            radius_m=lip * 0.5,
            inner_radius_m=lip * 0.24,
            height_m=diameter_m * 0.30,
            transform=_t((0.0, 0.0, diameter_m * 0.57)),
            color_hex="#3A2F2C",
            material="silicone rubber",
        ),
        Solid(
            shape="cylinder",
            radius_m=0.003,
            height_m=0.010,
            transform=_t((0.0, 0.0, diameter_m * 0.72 + 0.005)),
            color_hex=STEEL,
            material="stainless A2",
        ),
    ]
    return CatalogPart(
        id=part_id or f"suction_cup_{int(round(diameter_m * 1000))}mm",
        name=f"Vacuum cup, {diameter_m * 1000:.0f} mm bellows",
        category="hardware",
        standard=f"bellows vacuum cup, {diameter_m * 1000:.0f} mm lip, {thread} stem",
        material="silicone rubber",
        solids=solids,
        ports=[
            Port(
                id="stem",
                kind="clearance_hole",
                transform=_t((0.0, 0.0, diameter_m * 0.72 + 0.010)),
                designation=thread,
            ),
            Port(
                id="lip",
                kind="face",
                transform=_t((0.0, 0.0, 0.0), (math.pi, 0.0, 0.0)),
                designation="sealing lip",
            ),
        ],
        parameters={"diameter_m": diameter_m, "thread": thread},
    )


def wheel(
    diameter_m: float = 0.065,
    width_m: float = 0.026,
    bore_m: float = 0.006,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A rubber-tyred wheel on a moulded hub, rotating about local +Z."""

    radius = diameter_m / 2.0
    tyre = radius * 0.18
    solids = [
        Solid(
            shape="tube",
            radius_m=radius,
            inner_radius_m=radius - tyre,
            height_m=width_m,
            color_hex=RUBBER,
            material="NBR rubber",
        ),
        Solid(
            shape="tube",
            radius_m=radius - tyre,
            inner_radius_m=bore_m / 2.0,
            height_m=width_m * 0.55,
            color_hex="#C6CCD3",
            material="POM acetal",
        ),
        Solid(
            shape="tube",
            radius_m=bore_m / 2.0 + 0.004,
            inner_radius_m=bore_m / 2.0,
            height_m=width_m,
            color_hex="#B4BAC1",
            material="POM acetal",
        ),
    ]
    return CatalogPart(
        id=part_id or f"wheel_{int(round(diameter_m * 1000))}mm",
        name=f"Wheel, {diameter_m * 1000:.0f} mm diameter",
        category="hardware",
        standard=f"rubber-tyred wheel, {diameter_m * 1000:.0f} x "
        f"{width_m * 1000:.0f} mm, {bore_m * 1000:.0f} mm bore",
        material="NBR rubber",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                designation=f"{bore_m * 1000:.0f} mm",
                parameters={"diameter_m": bore_m},
            )
        ],
        parameters={"diameter_m": diameter_m, "width_m": width_m, "bore_m": bore_m},
    )


# ------------------------------------------------------------------ #
# Bearings and rotary joints
#
# A serial machine is a chain of links joined by rotary joints, and until
# these existed Franklin could not express one: a T-slot side port sits at
# the centre of its face, so a link built from extrusion pivots about its
# own middle. A shaft carried in a pillow block, a rod end on a threaded
# stem, or a gearhead output flange all put the axis where a designer
# actually wants it — at the end of the link.
# ------------------------------------------------------------------ #

#: Metric tapered roller bearings, ISO 355 / 302xx and 322xx: bore, outside
#: diameter, and overall width T, in metres.
TAPERED_ROLLER_BEARINGS: dict[str, dict[str, float]] = {
    "30203": {"bore": 0.017, "outer": 0.040, "width": 0.01325},
    "30204": {"bore": 0.020, "outer": 0.047, "width": 0.01525},
    "30205": {"bore": 0.025, "outer": 0.052, "width": 0.01625},
    "30206": {"bore": 0.030, "outer": 0.062, "width": 0.01775},
    "32008": {"bore": 0.040, "outer": 0.068, "width": 0.019},
}

#: Single-direction thrust ball bearings, ISO 104 / 511xx: bore, outside
#: diameter, and height.
THRUST_BEARINGS: dict[str, dict[str, float]] = {
    "51100": {"bore": 0.010, "outer": 0.024, "width": 0.009},
    "51103": {"bore": 0.017, "outer": 0.030, "width": 0.009},
    "51105": {"bore": 0.025, "outer": 0.042, "width": 0.011},
    "51106": {"bore": 0.030, "outer": 0.047, "width": 0.011},
    "51108": {"bore": 0.040, "outer": 0.060, "width": 0.013},
}

#: Drawn-cup needle roller bearings, ISO 3245 / HK series: bore, outside
#: diameter, width. Thin section for their load rating, which is why they turn
#: up wherever a joint has to fit inside a link rather than beside it.
NEEDLE_BEARINGS: dict[str, dict[str, float]] = {
    "HK0608": {"bore": 0.006, "outer": 0.010, "width": 0.008},
    "HK0810": {"bore": 0.008, "outer": 0.012, "width": 0.010},
    "HK1210": {"bore": 0.012, "outer": 0.016, "width": 0.010},
    "HK1512": {"bore": 0.015, "outer": 0.021, "width": 0.012},
    "HK2016": {"bore": 0.020, "outer": 0.026, "width": 0.016},
}

#: Single-row angular contact ball bearings, ISO 15 / 72xx B (40 degree
#: contact angle): bore, outside diameter, width.
ANGULAR_CONTACT_BEARINGS: dict[str, dict[str, float]] = {
    "7200B": {"bore": 0.010, "outer": 0.030, "width": 0.009},
    "7201B": {"bore": 0.012, "outer": 0.032, "width": 0.010},
    "7202B": {"bore": 0.015, "outer": 0.035, "width": 0.011},
    "7204B": {"bore": 0.020, "outer": 0.047, "width": 0.014},
    "7206B": {"bore": 0.030, "outer": 0.062, "width": 0.016},
}

#: Crossed roller bearings: bore, outside diameter, width. One bearing takes
#: radial load, both thrust directions and overturning moment at once, which is
#: why a robot joint usually has exactly one instead of an opposed pair.
CROSSED_ROLLER_BEARINGS: dict[str, dict[str, float]] = {
    "CRB3010": {"bore": 0.030, "outer": 0.055, "width": 0.010},
    "CRB4010": {"bore": 0.040, "outer": 0.065, "width": 0.010},
    "CRB6013": {"bore": 0.060, "outer": 0.090, "width": 0.013},
    "CRB8016": {"bore": 0.080, "outer": 0.120, "width": 0.016},
    "CRB10020": {"bore": 0.100, "outer": 0.150, "width": 0.020},
}

#: Cylindrical plain bearings, ISO 4379 / DIN 1850: bore, outside diameter,
#: length. Wrapped bronze or moulded acetal; no rolling elements.
PLAIN_BUSHINGS: dict[str, dict[str, float]] = {
    "6x10x10": {"bore": 0.006, "outer": 0.010, "width": 0.010},
    "8x12x12": {"bore": 0.008, "outer": 0.012, "width": 0.012},
    "10x14x15": {"bore": 0.010, "outer": 0.014, "width": 0.015},
    "12x18x20": {"bore": 0.012, "outer": 0.018, "width": 0.020},
    "16x22x25": {"bore": 0.016, "outer": 0.022, "width": 0.025},
    "20x26x30": {"bore": 0.020, "outer": 0.026, "width": 0.030},
}

#: Spherical plain rod ends, ISO 12240-4, SA (male) series: thread, ball bore,
#: head outside diameter, head width, and centre-to-thread-end length.
ROD_ENDS: dict[str, dict[str, float]] = {
    "SA6": {"thread_d": 0.006, "bore": 0.006, "head_d": 0.020, "head_w": 0.009, "length": 0.043},
    "SA8": {"thread_d": 0.008, "bore": 0.008, "head_d": 0.024, "head_w": 0.012, "length": 0.052},
    "SA10": {"thread_d": 0.010, "bore": 0.010, "head_d": 0.028, "head_w": 0.014, "length": 0.060},
    "SA12": {"thread_d": 0.012, "bore": 0.012, "head_d": 0.032, "head_w": 0.016, "length": 0.068},
    "SA16": {"thread_d": 0.016, "bore": 0.016, "head_d": 0.042, "head_w": 0.021, "length": 0.086},
}

#: Insert-bearing housed units, UC series. ``bolt_span`` is the base hole
#: centre distance, ``height`` the shaft centre above the mounting face.
PILLOW_BLOCKS: dict[str, dict[str, float]] = {
    "UCP204": {
        "bore": 0.020,
        "bolt_span": 0.095,
        "height": 0.033,
        "bolt_d": 0.012,
        "body_w": 0.038,
        "body_l": 0.127,
    },
    "UCP205": {
        "bore": 0.025,
        "bolt_span": 0.105,
        "height": 0.036,
        "bolt_d": 0.012,
        "body_w": 0.038,
        "body_l": 0.140,
    },
    "UCP206": {
        "bore": 0.030,
        "bolt_span": 0.117,
        "height": 0.040,
        "bolt_d": 0.014,
        "body_w": 0.043,
        "body_l": 0.156,
    },
    "UCP208": {
        "bore": 0.040,
        "bolt_span": 0.137,
        "height": 0.049,
        "bolt_d": 0.016,
        "body_w": 0.049,
        "body_l": 0.184,
    },
}

#: Square-flange insert-bearing units, UCF series: bore, bolt-hole pitch on the
#: square, flange across flats, and flange thickness.
FLANGE_UNITS: dict[str, dict[str, float]] = {
    "UCF204": {
        "bore": 0.020,
        "bolt_pitch": 0.064,
        "flange": 0.086,
        "bolt_d": 0.012,
        "thickness": 0.014,
        "boss_w": 0.031,
    },
    "UCF205": {
        "bore": 0.025,
        "bolt_pitch": 0.070,
        "flange": 0.095,
        "bolt_d": 0.012,
        "thickness": 0.014,
        "boss_w": 0.034,
    },
    "UCF206": {
        "bore": 0.030,
        "bolt_pitch": 0.083,
        "flange": 0.108,
        "bolt_d": 0.014,
        "thickness": 0.016,
        "boss_w": 0.038,
    },
    "UCF208": {
        "bore": 0.040,
        "bolt_pitch": 0.098,
        "flange": 0.130,
        "bolt_d": 0.016,
        "thickness": 0.019,
        "boss_w": 0.045,
    },
}


def _ring_stack(
    outer_r: float,
    bore_r: float,
    width: float,
    *,
    element_colour: str = BEARING_STEEL,
    element_material: str = "bearing steel",
    element_fraction: float = 0.72,
) -> list[Solid]:
    """Outer race, inner race, and the rolling-element band between them.

    Race thickness comes from the radial section rather than a fraction of the
    outside diameter, so a thin-section bearing does not end up with its races
    overlapping.
    """

    section = outer_r - bore_r
    race = max(section * 0.22, 1e-4)
    return [
        Solid(
            shape="tube",
            radius_m=outer_r,
            inner_radius_m=outer_r - race,
            height_m=width,
            segments=28,
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
        Solid(
            shape="tube",
            radius_m=bore_r + race,
            inner_radius_m=bore_r,
            height_m=width,
            segments=24,
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
        Solid(
            shape="tube",
            radius_m=outer_r - race,
            inner_radius_m=bore_r + race,
            height_m=width * element_fraction,
            segments=28,
            color_hex=element_colour,
            material=element_material,
        ),
    ]


def _bearing_ports(spec: dict[str, float]) -> list[Port]:
    """The bore, and the two faces a retaining shoulder bears against."""

    half = spec["width"] / 2.0
    return [
        Port(
            id="bore",
            kind="bore",
            designation=f"{spec['bore'] * 1000:.0f} mm",
            parameters={"diameter_m": spec["bore"]},
        ),
        Port(
            id="face_a",
            kind="face",
            transform=_t((0.0, 0.0, half)),
            designation=f"{spec['outer'] * 1000:.0f} mm OD",
        ),
        Port(
            id="face_b",
            kind="face",
            transform=_t((0.0, 0.0, -half), (math.pi, 0.0, 0.0)),
            designation=f"{spec['outer'] * 1000:.0f} mm OD",
        ),
    ]


def _rolling_bearing(
    designation: str,
    table: dict[str, dict[str, float]],
    *,
    kind_label: str,
    standard_note: str,
    part_prefix: str,
    part_id: str | None,
    element_colour: str = BEARING_STEEL,
    element_material: str = "bearing steel",
) -> CatalogPart:
    if designation not in table:
        raise ValueError(f"unknown {kind_label} {designation!r}; expected {sorted(table)}")
    spec = table[designation]
    return CatalogPart(
        id=part_id or f"{part_prefix}_{designation.lower()}",
        name=f"{kind_label.capitalize()} {designation}",
        category="bearing",
        standard=(
            f"{designation} {standard_note}, "
            f"{spec['bore'] * 1000:.0f} x {spec['outer'] * 1000:.0f} x "
            f"{spec['width'] * 1000:.2f} mm".replace(".00 mm", " mm")
        ),
        material="bearing steel",
        solids=_ring_stack(
            spec["outer"] / 2.0,
            spec["bore"] / 2.0,
            spec["width"],
            element_colour=element_colour,
            element_material=element_material,
        ),
        ports=_bearing_ports(spec),
        parameters={"designation": designation, **spec},
    )


def tapered_roller_bearing(
    designation: str = "30204", *, part_id: str | None = None
) -> CatalogPart:
    """A tapered roller bearing: radial and one-directional thrust together."""

    return _rolling_bearing(
        designation,
        TAPERED_ROLLER_BEARINGS,
        kind_label="tapered roller bearing",
        standard_note="ISO 355 tapered roller",
        part_prefix="bearing_taper",
        part_id=part_id,
    )


def thrust_bearing(designation: str = "51105", *, part_id: str | None = None) -> CatalogPart:
    """A single-direction thrust ball bearing: axial load, no radial capacity."""

    return _rolling_bearing(
        designation,
        THRUST_BEARINGS,
        kind_label="thrust bearing",
        standard_note="ISO 104 thrust ball",
        part_prefix="bearing_thrust",
        part_id=part_id,
    )


def needle_roller_bearing(
    designation: str = "HK0810", *, part_id: str | None = None
) -> CatalogPart:
    """A drawn-cup needle roller bearing: high radial load in a thin section."""

    return _rolling_bearing(
        designation,
        NEEDLE_BEARINGS,
        kind_label="needle roller bearing",
        standard_note="ISO 3245 drawn cup",
        part_prefix="bearing_needle",
        part_id=part_id,
    )


def angular_contact_bearing(
    designation: str = "7204B", *, part_id: str | None = None
) -> CatalogPart:
    """An angular contact ball bearing: combined load in one direction."""

    return _rolling_bearing(
        designation,
        ANGULAR_CONTACT_BEARINGS,
        kind_label="angular contact bearing",
        standard_note="ISO 15 angular contact, 40 deg",
        part_prefix="bearing_angular",
        part_id=part_id,
    )


def crossed_roller_bearing(
    designation: str = "CRB4010", *, part_id: str | None = None
) -> CatalogPart:
    """A crossed roller bearing: the single-bearing robot joint.

    Rollers alternate at right angles, so one ring set carries radial load,
    thrust in both directions, and overturning moment. That is what lets a
    joint be one bearing deep instead of an opposed pair with a spacer.
    """

    return _rolling_bearing(
        designation,
        CROSSED_ROLLER_BEARINGS,
        kind_label="crossed roller bearing",
        standard_note="crossed roller, thin section",
        part_prefix="bearing_crossed",
        part_id=part_id,
    )


def plain_bushing(
    designation: str = "8x12x12",
    *,
    material: str = "brass",
    part_id: str | None = None,
) -> CatalogPart:
    """A cylindrical plain bearing — a bush, with no rolling elements."""

    if designation not in PLAIN_BUSHINGS:
        raise ValueError(f"unknown bushing {designation!r}; expected {sorted(PLAIN_BUSHINGS)}")
    if material not in {"brass", "POM acetal", "bearing steel"}:
        raise ValueError(
            f"unknown bushing material {material!r}; expected brass, POM acetal, or bearing steel"
        )
    spec = PLAIN_BUSHINGS[designation]
    colour = {"brass": BRASS, "POM acetal": POLYMER}.get(material, BEARING_STEEL)
    return CatalogPart(
        id=part_id or f"bushing_{designation.replace('x', '_')}",
        name=f"Plain bushing {designation}",
        category="bearing",
        standard=f"ISO 4379 cylindrical plain bearing, {designation} mm",
        material=material,
        solids=[
            Solid(
                shape="tube",
                radius_m=spec["outer"] / 2.0,
                inner_radius_m=spec["bore"] / 2.0,
                height_m=spec["width"],
                segments=28,
                color_hex=colour,
                material=material,
            )
        ],
        ports=_bearing_ports(spec),
        parameters={"designation": designation, "material": material, **spec},
    )


def pillow_block(designation: str = "UCP205", *, part_id: str | None = None) -> CatalogPart:
    """A housed insert bearing on a foot: shaft axis parallel to the mount face.

    The bore runs along local +X and the feet bolt down through -Z, so bolting
    one to the end of a link puts a revolute axis across that link — the
    arrangement a T-slot side port cannot express.
    """

    if designation not in PILLOW_BLOCKS:
        raise ValueError(f"unknown pillow block {designation!r}; expected {sorted(PILLOW_BLOCKS)}")
    spec = PILLOW_BLOCKS[designation]
    bore_r = spec["bore"] / 2.0
    height = spec["height"]
    body_w, body_l = spec["body_w"], spec["body_l"]
    base_t = height * 0.36
    boss_r = bore_r + max(spec["bore"] * 0.55, 0.008)

    solids = [
        Solid(
            shape="box",
            size_m=(body_l, body_w, base_t),
            transform=_t((0.0, 0.0, base_t / 2.0)),
            color_hex=STEEL,
            material="cast zinc",
        ),
        # Housing boss, bored along X for the shaft.
        Solid(
            shape="tube",
            radius_m=boss_r,
            inner_radius_m=bore_r,
            height_m=body_w,
            segments=28,
            transform=_t((0.0, 0.0, height), (0.0, HALF_PI, 0.0)),
            color_hex=STEEL,
            material="cast zinc",
        ),
        # Web tying the boss to the base.
        Solid(
            shape="box",
            size_m=(boss_r * 2.0, body_w * 0.55, height),
            transform=_t((0.0, 0.0, height / 2.0)),
            color_hex=STEEL,
            material="cast zinc",
        ),
        Solid(
            shape="tube",
            radius_m=bore_r + (boss_r - bore_r) * 0.45,
            inner_radius_m=bore_r,
            height_m=body_w * 1.18,
            segments=24,
            transform=_t((0.0, 0.0, height), (0.0, HALF_PI, 0.0)),
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
    ]
    half_span = spec["bolt_span"] / 2.0
    return CatalogPart(
        id=part_id or f"pillow_block_{designation.lower()}",
        name=f"Pillow block {designation}",
        category="bearing",
        standard=(
            f"{designation} insert bearing unit, {spec['bore'] * 1000:.0f} mm "
            f"bore, {spec['height'] * 1000:.0f} mm shaft height"
        ),
        material="cast zinc",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                transform=_t((0.0, 0.0, height), (0.0, HALF_PI, 0.0)),
                designation=f"{spec['bore'] * 1000:.0f} mm",
                parameters={"diameter_m": spec["bore"]},
            ),
            Port(
                id="base",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, 0.0), (math.pi, 0.0, 0.0)),
                designation=f"2 x M{spec['bolt_d'] * 1000:.0f} at "
                f"{spec['bolt_span'] * 1000:.0f} mm",
                parameters={
                    "hole_diameter_m": spec["bolt_d"],
                    "spacing_m": spec["bolt_span"],
                    "count": 2,
                },
            ),
            Port(
                id="bolt_a",
                kind="clearance_hole",
                transform=_t((-half_span, 0.0, 0.0), (math.pi, 0.0, 0.0)),
                designation=f"M{spec['bolt_d'] * 1000:.0f}",
                parameters={"diameter_m": spec["bolt_d"]},
            ),
            Port(
                id="bolt_b",
                kind="clearance_hole",
                transform=_t((half_span, 0.0, 0.0), (math.pi, 0.0, 0.0)),
                designation=f"M{spec['bolt_d'] * 1000:.0f}",
                parameters={"diameter_m": spec["bolt_d"]},
            ),
        ],
        parameters={"designation": designation, **spec},
    )


def flange_bearing_unit(designation: str = "UCF205", *, part_id: str | None = None) -> CatalogPart:
    """A square-flange housed bearing: shaft axis normal to the mount face."""

    if designation not in FLANGE_UNITS:
        raise ValueError(f"unknown flange unit {designation!r}; expected {sorted(FLANGE_UNITS)}")
    spec = FLANGE_UNITS[designation]
    bore_r = spec["bore"] / 2.0
    flange, thickness = spec["flange"], spec["thickness"]
    boss_w = spec["boss_w"]
    boss_r = bore_r + max(spec["bore"] * 0.55, 0.009)
    pitch = spec["bolt_pitch"] / 2.0

    solids = [
        Solid(
            shape="box",
            size_m=(flange, flange, thickness),
            transform=_t((0.0, 0.0, thickness / 2.0)),
            color_hex=STEEL,
            material="cast zinc",
        ),
        Solid(
            shape="tube",
            radius_m=boss_r,
            inner_radius_m=bore_r,
            height_m=boss_w,
            segments=28,
            transform=_t((0.0, 0.0, boss_w / 2.0)),
            color_hex=STEEL,
            material="cast zinc",
        ),
        Solid(
            shape="tube",
            radius_m=bore_r + (boss_r - bore_r) * 0.45,
            inner_radius_m=bore_r,
            height_m=boss_w * 0.92,
            segments=24,
            transform=_t((0.0, 0.0, boss_w / 2.0)),
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
    ]
    ports = [
        Port(
            id="bore",
            kind="bore",
            designation=f"{spec['bore'] * 1000:.0f} mm",
            parameters={"diameter_m": spec["bore"]},
        ),
        Port(
            id="mount",
            kind="bolt_pattern",
            transform=_t((0.0, 0.0, 0.0), (math.pi, 0.0, 0.0)),
            designation=f"4 x M{spec['bolt_d'] * 1000:.0f} on "
            f"{spec['bolt_pitch'] * 1000:.0f} mm square",
            parameters={
                "hole_diameter_m": spec["bolt_d"],
                "spacing_m": spec["bolt_pitch"],
                "count": 4,
            },
        ),
    ]
    for index, (x, y) in enumerate(
        ((-pitch, -pitch), (pitch, -pitch), (pitch, pitch), (-pitch, pitch))
    ):
        ports.append(
            Port(
                id=f"bolt_{index + 1}",
                kind="clearance_hole",
                transform=_t((x, y, 0.0), (math.pi, 0.0, 0.0)),
                designation=f"M{spec['bolt_d'] * 1000:.0f}",
                parameters={"diameter_m": spec["bolt_d"]},
            )
        )
    return CatalogPart(
        id=part_id or f"flange_unit_{designation.lower()}",
        name=f"Flange bearing unit {designation}",
        category="bearing",
        standard=(
            f"{designation} square flange insert bearing unit, {spec['bore'] * 1000:.0f} mm bore"
        ),
        material="cast zinc",
        solids=solids,
        ports=ports,
        parameters={"designation": designation, **spec},
    )


def rod_end(
    designation: str = "SA8",
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A spherical plain rod end: a self-aligning pivot on a threaded stem.

    The stem screws into the end of a link and the ball bore is the pivot, so
    the joint sits at the link's end and tolerates a few degrees of misalignment
    — which is what makes a linkage buildable without perfectly parallel axes.
    """

    if designation not in ROD_ENDS:
        raise ValueError(f"unknown rod end {designation!r}; expected {sorted(ROD_ENDS)}")
    spec = ROD_ENDS[designation]
    head_r = spec["head_d"] / 2.0
    bore_r = spec["bore"] / 2.0
    stem_r = spec["thread_d"] / 2.0
    shank = spec["length"] - head_r

    solids = [
        # Head, bored across the stem axis.
        Solid(
            shape="tube",
            radius_m=head_r,
            inner_radius_m=bore_r,
            height_m=spec["head_w"],
            segments=28,
            transform=_t((0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
        # Spherical race inside the head.
        Solid(
            shape="tube",
            radius_m=bore_r + (head_r - bore_r) * 0.3,
            inner_radius_m=bore_r,
            height_m=spec["head_w"] * 0.75,
            segments=24,
            transform=_t((0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0)),
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
        # Threaded stem along -Z.
        Solid(
            shape="cylinder",
            radius_m=stem_r,
            height_m=shank,
            segments=20,
            transform=_t((0.0, 0.0, -head_r - shank / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    return CatalogPart(
        id=part_id or f"rod_end_{designation.lower()}",
        name=f"Rod end {designation}",
        category="bearing",
        standard=(
            f"ISO 12240-4 {designation} male rod end, "
            f"M{spec['thread_d'] * 1000:.0f} thread, "
            f"{spec['bore'] * 1000:.0f} mm bore"
        ),
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                transform=_t((0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0)),
                designation=f"{spec['bore'] * 1000:.0f} mm",
                parameters={"diameter_m": spec["bore"]},
            ),
            Port(
                id="stem",
                kind="shaft",
                transform=_t((0.0, 0.0, -spec["length"]), (math.pi, 0.0, 0.0)),
                designation=f"M{spec['thread_d'] * 1000:.0f}",
                parameters={"diameter_m": spec["thread_d"]},
            ),
        ],
        parameters={"designation": designation, **spec},
    )


def clevis(
    bore_m: float = 0.008,
    *,
    thread_d_m: float = 0.008,
    gap_m: float = 0.012,
    part_id: str | None = None,
) -> CatalogPart:
    """A forked end with a cross-bore: the other half of a pinned joint.

    A rod end goes inside the fork and a pin through both, which is the
    standard way to end a link in a revolute joint that carries load in shear
    rather than in bending.
    """

    for name, value in (("bore_m", bore_m), ("gap_m", gap_m), ("thread_d_m", thread_d_m)):
        if value <= 0:
            raise ValueError(f"{name} must be positive")
    cheek = max(bore_m * 0.6, 0.003)
    height = bore_m * 2.6
    arm = bore_m * 2.2
    stem = bore_m * 2.4

    solids = []
    for sign in (-1.0, 1.0):
        solids.append(
            Solid(
                shape="box",
                size_m=(arm, cheek, height),
                transform=_t((0.0, sign * (gap_m + cheek) / 2.0, 0.0)),
                color_hex=ALUMINIUM,
                material="6061-T6 aluminium",
            )
        )
    solids.append(
        Solid(
            shape="box",
            size_m=(arm, gap_m + 2 * cheek, height * 0.5),
            transform=_t((0.0, 0.0, -height * 0.75)),
            color_hex=ALUMINIUM,
            material="6061-T6 aluminium",
        )
    )
    solids.append(
        Solid(
            shape="cylinder",
            radius_m=thread_d_m / 2.0,
            height_m=stem,
            segments=20,
            transform=_t((0.0, 0.0, -height - stem / 2.0)),
            color_hex=ALUMINIUM,
            material="6061-T6 aluminium",
        )
    )
    return CatalogPart(
        id=part_id or f"clevis_{int(round(bore_m * 1000))}mm",
        name=f"Clevis {bore_m * 1000:.0f} mm bore",
        category="hardware",
        standard=(
            f"forked pin joint, {bore_m * 1000:.0f} mm bore, "
            f"{gap_m * 1000:.0f} mm gap, M{thread_d_m * 1000:.0f} stem"
        ),
        material="6061-T6 aluminium",
        solids=solids,
        ports=[
            Port(
                id="pin",
                kind="bore",
                transform=_t((0.0, 0.0, 0.0), (HALF_PI, 0.0, 0.0)),
                designation=f"{bore_m * 1000:.0f} mm",
                parameters={"diameter_m": bore_m},
            ),
            Port(
                id="stem",
                kind="shaft",
                transform=_t((0.0, 0.0, -height - stem), (math.pi, 0.0, 0.0)),
                designation=f"M{thread_d_m * 1000:.0f}",
                parameters={"diameter_m": thread_d_m},
            ),
        ],
        parameters={
            "bore_m": bore_m,
            "gap_m": gap_m,
            "thread_d_m": thread_d_m,
        },
    )


def shaft_collar(
    bore_m: float = 0.008,
    *,
    clamping: bool = True,
    part_id: str | None = None,
) -> CatalogPart:
    """A collar that locates something axially on a shaft."""

    if bore_m <= 0:
        raise ValueError("bore_m must be positive")
    outer_r = bore_m * 0.95 + 0.004
    width = max(bore_m * 0.75, 0.006)
    solids = [
        Solid(
            shape="tube",
            radius_m=outer_r,
            inner_radius_m=bore_m / 2.0,
            height_m=width,
            segments=28,
            color_hex=STEEL,
            material="carbon steel",
        )
    ]
    if clamping:
        # Clamp screw boss on a one-piece collar.
        solids.append(
            Solid(
                shape="box",
                size_m=(outer_r * 0.7, outer_r * 1.9, width * 0.8),
                transform=_t((outer_r * 0.9, 0.0, 0.0)),
                color_hex=STEEL,
                material="carbon steel",
            )
        )
    return CatalogPart(
        id=part_id or f"shaft_collar_{int(round(bore_m * 1000))}mm",
        name=f"Shaft collar {bore_m * 1000:.0f} mm",
        category="hardware",
        standard=(
            f"{'clamping' if clamping else 'set-screw'} shaft collar, {bore_m * 1000:.0f} mm bore"
        ),
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                designation=f"{bore_m * 1000:.0f} mm",
                parameters={"diameter_m": bore_m},
            ),
            Port(
                id="face_a",
                kind="face",
                transform=_t((0.0, 0.0, width / 2.0)),
            ),
            Port(
                id="face_b",
                kind="face",
                transform=_t((0.0, 0.0, -width / 2.0), (math.pi, 0.0, 0.0)),
            ),
        ],
        parameters={"bore_m": bore_m, "clamping": clamping},
    )


# ------------------------------------------------------------------ #
# Reduction and actuation
#
# Sizing said the arm's motors were 20x oversized, which was true and useless:
# the links were pivoted about their own centres so there was nothing to hold.
# A real joint is a motor through a reduction onto an output flange, and the
# reduction is where the torque and the backlash both come from — so it is a
# part with a ratio, an efficiency, and a mounting interface, not a number in
# a spreadsheet.
# ------------------------------------------------------------------ #

#: Strain wave (harmonic) gear component sets, CSF/CSG size designations:
#: circular spline outside diameter, axial width, wave generator bore, and the
#: reduction ratios the size is made in.
STRAIN_WAVE_SIZES: dict[str, dict[str, Any]] = {
    "size-11": {
        "outer": 0.040,
        "width": 0.0258,
        "bore": 0.005,
        "ratios": (50,),
        "rated_nm": 3.5,
    },
    "size-14": {
        "outer": 0.050,
        "width": 0.020,
        "bore": 0.014,
        "ratios": (50, 80, 100),
        "rated_nm": 7.8,
    },
    "size-17": {
        "outer": 0.062,
        "width": 0.024,
        "bore": 0.017,
        "ratios": (50, 80, 100),
        "rated_nm": 12.0,
    },
    "size-20": {
        "outer": 0.070,
        "width": 0.028,
        "bore": 0.020,
        "ratios": (50, 80, 100, 120),
        "rated_nm": 20.0,
    },
    "size-25": {
        "outer": 0.085,
        "width": 0.033,
        "bore": 0.025,
        "ratios": (50, 80, 100, 120, 160),
        "rated_nm": 34.0,
    },
    "size-32": {
        "outer": 0.110,
        "width": 0.040,
        "bore": 0.032,
        "ratios": (50, 80, 100, 120, 160),
        "rated_nm": 76.0,
    },
}

#: Roller chain, ISO 606 British series: pitch, roller diameter, inner width,
#: and plate height.
ROLLER_CHAINS: dict[str, dict[str, float]] = {
    "05B-1": {"pitch": 0.008, "roller": 0.005, "inner_w": 0.003, "plate_h": 0.0074},
    "06B-1": {"pitch": 0.009525, "roller": 0.00635, "inner_w": 0.00568, "plate_h": 0.0081},
    "08B-1": {"pitch": 0.0127, "roller": 0.00851, "inner_w": 0.00751, "plate_h": 0.0121},
    "10B-1": {"pitch": 0.01588, "roller": 0.01016, "inner_w": 0.00955, "plate_h": 0.0148},
    "12B-1": {"pitch": 0.01905, "roller": 0.01207, "inner_w": 0.01127, "plate_h": 0.0161},
}


def planetary_gearhead(
    frame: str = "NEMA17",
    ratio: float = 5.0,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """An inline planetary reduction with a motor face and an output flange.

    The output flange is the point: it gives a driven rotary axis with a
    mounting interface, so a link can be bolted to it and pivot about the
    gearhead's centreline instead of about the middle of an extrusion.
    """

    if frame not in NEMA_FRAMES:
        raise ValueError(f"unknown motor frame {frame!r}; expected {sorted(NEMA_FRAMES)}")
    if ratio < 1.0:
        raise ValueError("ratio must be at least 1")
    motor = NEMA_FRAMES[frame]
    size = motor["frame"]
    # Stage count sets the body length; each planetary stage is about 4:1 to
    # 10:1, so a 100:1 gearhead is physically longer than a 5:1 one.
    stages = 1 if ratio <= 10 else (2 if ratio <= 100 else 3)
    body_l = size * 0.55 + stages * size * 0.42
    body_r = size * 0.49
    out_shaft_d = max(size * 0.19, 0.006)
    out_shaft_l = size * 0.55
    flange_t = size * 0.14
    bolt_circle = body_r * 1.55

    solids = [
        Solid(
            shape="cylinder",
            radius_m=body_r,
            height_m=body_l,
            segments=32,
            transform=_t((0.0, 0.0, body_l / 2.0)),
            color_hex=ALUMINIUM,
            material="6061-T6 aluminium",
        ),
        # Output flange.
        Solid(
            shape="cylinder",
            radius_m=bolt_circle / 2.0 + size * 0.09,
            height_m=flange_t,
            segments=32,
            transform=_t((0.0, 0.0, body_l + flange_t / 2.0)),
            color_hex=ALUMINIUM,
            material="6061-T6 aluminium",
        ),
        Solid(
            shape="cylinder",
            radius_m=out_shaft_d / 2.0,
            height_m=out_shaft_l,
            segments=20,
            transform=_t((0.0, 0.0, body_l + flange_t + out_shaft_l / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
        # Motor mounting plate at the input end.
        Solid(
            shape="box",
            size_m=(size, size, size * 0.12),
            transform=_t((0.0, 0.0, -size * 0.06)),
            color_hex=ALUMINIUM,
            material="6061-T6 aluminium",
        ),
    ]
    return CatalogPart(
        id=part_id or (f"planetary_{frame.lower()}_{int(round(ratio))}to1"),
        name=f"Planetary gearhead {frame} {ratio:g}:1",
        category="transmission",
        standard=(
            f"inline planetary reduction, {ratio:g}:1 in {stages} "
            f"{'stage' if stages == 1 else 'stages'}, {frame} input face, "
            f"{out_shaft_d * 1000:.0f} mm output shaft"
        ),
        material="6061-T6 aluminium",
        solids=solids,
        ports=[
            Port(
                id="motor_face",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, -size * 0.12), (math.pi, 0.0, 0.0)),
                designation=f"{frame} 4 x M3 on {motor['bolt'] * 1000:.0f} mm",
                parameters={
                    "spacing_m": motor["bolt"],
                    "count": 4,
                    "hole_diameter_m": 0.003,
                    "frame": frame,
                },
            ),
            Port(
                id="output_flange",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, body_l + flange_t)),
                designation=f"4 x M4 on {bolt_circle * 1000:.0f} mm circle",
                parameters={
                    "spacing_m": bolt_circle,
                    "count": 4,
                    "hole_diameter_m": 0.004,
                },
            ),
            Port(
                id="output_shaft",
                kind="shaft",
                transform=_t((0.0, 0.0, body_l + flange_t + out_shaft_l)),
                designation=f"{out_shaft_d * 1000:.0f} mm",
                parameters={"diameter_m": out_shaft_d},
            ),
        ],
        parameters={
            "frame": frame,
            "ratio": ratio,
            "stages": stages,
            "output_shaft_d_m": out_shaft_d,
            # Typical inline planetary efficiency per stage; a designer sizing
            # a drive needs this and it is a property of the part.
            "efficiency": round(0.97**stages, 3),
            "rated_torque_nm": round(motor["holding_nm"] * ratio * 0.97**stages, 2),
        },
    )


def strain_wave_gearset(
    size: str = "size-17",
    ratio: int = 100,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A strain wave (harmonic) gear component set: high ratio, zero backlash.

    Three pieces — wave generator, flexspline, circular spline — supplied as a
    set and built into the joint housing rather than bolted on. Modelled as one
    part because that is how it is selected and how it occupies space.
    """

    if size not in STRAIN_WAVE_SIZES:
        raise ValueError(f"unknown strain wave size {size!r}; expected {sorted(STRAIN_WAVE_SIZES)}")
    spec = STRAIN_WAVE_SIZES[size]
    if ratio not in spec["ratios"]:
        raise ValueError(f"{size} is not made in {ratio}:1; expected {list(spec['ratios'])}")
    outer_r = spec["outer"] / 2.0
    bore_r = spec["bore"] / 2.0
    width = spec["width"]

    solids = [
        Solid(
            shape="tube",
            radius_m=outer_r,
            inner_radius_m=outer_r * 0.80,
            height_m=width,
            segments=36,
            color_hex=STEEL,
            material="carbon steel",
        ),
        Solid(
            shape="tube",
            radius_m=outer_r * 0.78,
            inner_radius_m=outer_r * 0.66,
            height_m=width * 0.92,
            segments=32,
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
        # Wave generator: an elliptical bearing on a hub, not a solid disc.
        # Drawn solid it put a size-20 set at 661 g against a real ~350 g.
        Solid(
            shape="tube",
            radius_m=outer_r * 0.64,
            inner_radius_m=outer_r * 0.44,
            height_m=width * 0.78,
            segments=28,
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
        Solid(
            shape="tube",
            radius_m=bore_r * 1.45,
            inner_radius_m=bore_r,
            height_m=width * 0.78,
            segments=24,
            color_hex=BEARING_STEEL,
            material="bearing steel",
        ),
    ]
    return CatalogPart(
        id=part_id or f"strain_wave_{size.replace('-', '')}_{ratio}to1",
        name=f"Strain wave gearset {size} {ratio}:1",
        category="transmission",
        standard=(
            f"strain wave component set {size}, {ratio}:1, "
            f"{spec['outer'] * 1000:.0f} mm circular spline OD, "
            f"{spec['rated_nm']:g} N.m rated"
        ),
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="input_bore",
                kind="bore",
                designation=f"{spec['bore'] * 1000:.0f} mm",
                parameters={"diameter_m": spec["bore"]},
            ),
            Port(
                id="circular_spline",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, width / 2.0)),
                designation=f"housing bore {spec['outer'] * 1000:.0f} mm",
                parameters={
                    "spacing_m": spec["outer"] * 0.9,
                    "count": 6,
                    "hole_diameter_m": 0.003,
                },
            ),
            Port(
                id="output_flange",
                kind="bolt_pattern",
                transform=_t((0.0, 0.0, -width / 2.0), (math.pi, 0.0, 0.0)),
                designation=f"flexspline output, {ratio}:1",
                parameters={
                    "spacing_m": spec["outer"] * 0.62,
                    "count": 6,
                    "hole_diameter_m": 0.003,
                },
            ),
        ],
        parameters={
            "size": size,
            "ratio": ratio,
            "rated_torque_nm": spec["rated_nm"],
            # Manufacturer continuous-class rating for the component set.
            "continuous_torque_nm": spec["rated_nm"],
            "continuous_torque_status": "manufacturer",
            # Strain wave sets are selected precisely because this is ~zero.
            "backlash_arcmin": 0.0,
            "efficiency": 0.8,
            **{k: v for k, v in spec.items() if k != "ratios"},
        },
    )


def bevel_gear(
    module_m: float = 0.001,
    teeth: int = 20,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A straight bevel gear: takes drive around a right angle."""

    if module_m <= 0:
        raise ValueError("module_m must be positive")
    if teeth < 8:
        raise ValueError("a bevel gear needs at least 8 teeth")
    pitch_d = module_m * teeth
    face_w = module_m * 8.0
    bore_d = max(pitch_d * 0.22, 0.004)
    hub_l = module_m * 10.0

    solids = [
        Solid(
            shape="cone",
            radius_m=pitch_d / 2.0 + module_m,
            top_radius_m=pitch_d / 2.0 - face_w * 0.5,
            height_m=face_w,
            segments=max(24, min(teeth * 2, 72)),
            transform=_t((0.0, 0.0, face_w / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
        Solid(
            shape="tube",
            radius_m=bore_d / 2.0 + module_m * 2.5,
            inner_radius_m=bore_d / 2.0,
            height_m=hub_l,
            segments=24,
            transform=_t((0.0, 0.0, -hub_l / 2.0)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    return CatalogPart(
        id=part_id or f"bevel_gear_m{module_m * 1000:g}_z{teeth}",
        name=f"Bevel gear m{module_m * 1000:g} z{teeth}",
        category="transmission",
        standard=(
            f"ISO 53 straight bevel, module {module_m * 1000:g} mm, "
            f"{teeth} teeth, {pitch_d * 1000:.1f} mm pitch diameter"
        ),
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                transform=_t((0.0, 0.0, -hub_l)),
                designation=f"{bore_d * 1000:.0f} mm",
                parameters={"diameter_m": bore_d},
            )
        ],
        parameters={
            "module_m": module_m,
            "teeth": teeth,
            "pitch_diameter_m": pitch_d,
            "bore_m": bore_d,
        },
    )


def gear_rack(
    length_m: float = 0.300,
    module_m: float = 0.001,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A toothed rack: rotation into a straight line with no length limit."""

    if length_m <= 0:
        raise ValueError("length_m must be positive")
    if module_m <= 0:
        raise ValueError("module_m must be positive")
    height = module_m * 10.0
    width = module_m * 10.0
    teeth = max(1, int(length_m / (math.pi * module_m)))

    solids = [
        Solid(
            shape="box",
            size_m=(length_m, width, height * 0.78),
            transform=_t((0.0, 0.0, -height * 0.11)),
            color_hex=STEEL,
            material="carbon steel",
        ),
        Solid(
            shape="box",
            size_m=(length_m, width, height * 0.22),
            transform=_t((0.0, 0.0, height * 0.39)),
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    return CatalogPart(
        id=part_id or (f"gear_rack_m{module_m * 1000:g}_{int(round(length_m * 1000))}mm"),
        name=f"Gear rack m{module_m * 1000:g}, {length_m * 1000:.0f} mm",
        category="transmission",
        standard=(
            f"ISO 53 spur rack, module {module_m * 1000:g} mm, "
            f"{teeth} teeth over {length_m * 1000:.0f} mm"
        ),
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=_t((0.0, 0.0, -height * 0.5), (math.pi, 0.0, 0.0)),
                designation=f"{length_m * 1000:.0f} mm mounting face",
            ),
            Port(
                id="end_a",
                kind="face",
                transform=_t((-length_m / 2.0, 0.0, 0.0), (0.0, -HALF_PI, 0.0)),
            ),
            Port(
                id="end_b",
                kind="face",
                transform=_t((length_m / 2.0, 0.0, 0.0), (0.0, HALF_PI, 0.0)),
            ),
        ],
        parameters={
            "length_m": length_m,
            "module_m": module_m,
            "teeth": teeth,
        },
    )


def chain_sprocket(
    chain: str = "08B-1",
    teeth: int = 17,
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A roller chain sprocket, sized from its chain's pitch."""

    if chain not in ROLLER_CHAINS:
        raise ValueError(f"unknown chain {chain!r}; expected {sorted(ROLLER_CHAINS)}")
    if teeth < 9:
        raise ValueError("a sprocket needs at least 9 teeth")
    spec = ROLLER_CHAINS[chain]
    pitch = spec["pitch"]
    # Pitch circle diameter, ISO 606: p / sin(pi/z).
    pitch_d = pitch / math.sin(math.pi / teeth)
    plate_t = spec["inner_w"] * 0.85
    bore_d = max(pitch_d * 0.25, 0.006)
    hub_d = bore_d + pitch * 1.6
    hub_l = pitch * 1.2

    solids = [
        Solid(
            shape="tube",
            radius_m=pitch_d / 2.0 + spec["roller"] * 0.35,
            inner_radius_m=hub_d / 2.0,
            height_m=plate_t,
            segments=max(24, min(teeth * 2, 80)),
            color_hex=STEEL,
            material="carbon steel",
        ),
        Solid(
            shape="tube",
            radius_m=hub_d / 2.0,
            inner_radius_m=bore_d / 2.0,
            height_m=hub_l,
            segments=24,
            color_hex=STEEL,
            material="carbon steel",
        ),
    ]
    part = CatalogPart(
        id=part_id or f"sprocket_{chain.replace('-', '')}_z{teeth}",
        name=f"Sprocket {chain} z{teeth}",
        category="transmission",
        standard=(
            f"ISO 606 {chain} sprocket, {teeth} teeth, "
            f"{pitch * 1000:.2f} mm pitch, "
            f"{pitch_d * 1000:.1f} mm pitch circle"
        ),
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="bore",
                kind="bore",
                designation=f"{bore_d * 1000:.0f} mm",
                parameters={"diameter_m": bore_d},
            )
        ],
        parameters={
            "chain": chain,
            "teeth": teeth,
            "pitch_m": pitch,
            "pitch_diameter_m": pitch_d,
            "bore_m": bore_d,
        },
    )

    from .detail import modelled
    from .features import Feature, PartDesign
    from .profiles import sprocket_loop
    from .sketch import Sketch, circle

    design = PartDesign(
        id=f"{part.id}_brep",
        name=part.name,
        material="carbon steel",
        colour_hex=STEEL,
        sketches=[
            Sketch(
                id="teeth",
                offset_m=-plate_t / 2.0,
                outer=sprocket_loop(pitch, teeth, spec["roller"]),
                inner=[circle(bore_d / 2.0)],
            ),
            Sketch(
                id="hub",
                offset_m=-hub_l / 2.0,
                outer=circle(hub_d / 2.0),
                inner=[circle(bore_d / 2.0)],
            ),
        ],
        features=[
            Feature(id="plate", kind="pad", sketch="teeth", depth_m=plate_t),
            Feature(id="boss", kind="pad", sketch="hub", depth_m=hub_l),
        ],
    )
    return modelled(part, design, builder="chain_sprocket")


def roller_chain(
    length_m: float = 0.500,
    chain: str = "08B-1",
    *,
    part_id: str | None = None,
) -> CatalogPart:
    """A length of roller chain, modelled as its envelope along +X."""

    if chain not in ROLLER_CHAINS:
        raise ValueError(f"unknown chain {chain!r}; expected {sorted(ROLLER_CHAINS)}")
    if length_m <= 0:
        raise ValueError("length_m must be positive")
    spec = ROLLER_CHAINS[chain]
    links = int(round(length_m / spec["pitch"]))
    width = spec["inner_w"] * 2.6
    # A chain is mostly air. Modelled as its envelope an 08B-1 strip weighed
    # 927 g/500 mm against a real 0.70 kg/m, so the plates and rollers are
    # drawn instead: side plates carry the tension, rollers carry the tooth
    # load, and the gaps between them are what a chain mostly is.
    plate_t = spec["pitch"] * 0.13
    roller_r = spec["roller"] / 2.0
    solids: list[Solid] = []
    for sign in (-1.0, 1.0):
        for offset, height in (
            ((width / 2.0 - plate_t / 2.0), spec["plate_h"]),
            ((spec["inner_w"] / 2.0 + plate_t / 2.0), spec["plate_h"] * 0.86),
        ):
            solids.append(
                Solid(
                    shape="box",
                    size_m=(length_m, plate_t, height),
                    transform=_t((0.0, sign * offset, 0.0)),
                    color_hex=BLACK_OXIDE,
                    material="carbon steel",
                )
            )
    # One roller per pitch, capped so a long chain does not turn into tens of
    # thousands of triangles. Beyond the cap the pitch is stretched to keep the
    # count honest against the length.
    drawn = min(links, 120)
    step = length_m / max(drawn, 1)
    scale = links / drawn if drawn else 1.0
    for index in range(drawn):
        x = -length_m / 2.0 + step * (index + 0.5)
        solids.append(
            Solid(
                shape="cylinder",
                radius_m=roller_r * math.sqrt(scale),
                height_m=spec["inner_w"],
                segments=10,
                transform=_t((x, 0.0, 0.0), (HALF_PI, 0.0, 0.0)),
                color_hex=STEEL,
                material="carbon steel",
            )
        )

    return CatalogPart(
        id=part_id or (f"chain_{chain.replace('-', '')}_{int(round(length_m * 1000))}mm"),
        name=f"Roller chain {chain}, {length_m * 1000:.0f} mm",
        category="transmission",
        standard=(
            f"ISO 606 {chain}, {spec['pitch'] * 1000:.2f} mm pitch, "
            f"{links} links over {length_m * 1000:.0f} mm"
        ),
        material="carbon steel",
        solids=solids,
        ports=[
            Port(
                id="end_a",
                kind="face",
                transform=_t((-length_m / 2.0, 0.0, 0.0), (0.0, -HALF_PI, 0.0)),
            ),
            Port(
                id="end_b",
                kind="face",
                transform=_t((length_m / 2.0, 0.0, 0.0), (0.0, HALF_PI, 0.0)),
            ),
        ],
        parameters={
            "chain": chain,
            "length_m": length_m,
            "links": links,
            "pitch_m": spec["pitch"],
            "width_m": width,
        },
    )


#: Custom geometry authored here: export STEP/STL and FFF-print or upload to a
#: metal print service. Not a purchased catalogue item.
FABRICATE_BUILDERS: frozenset[str] = frozenset(
    {
        "joining_plate",
        "motor_mount_plate",
        "linkage_bar",
        "panel",
        "custom_plate",
        "multirotor_frame",
        "generated_joint_output_carrier",
        "generated_shaft_adapter",
    }
)

#: Published designation is the purchase specification — what you type into
#: McMaster / MISUMI / etc. Vendor SKUs from ``components/catalogue`` are
#: preferred when present; these builders are still obtainable by standard.
STANDARD_BUILDERS: frozenset[str] = frozenset(
    {
        # Fasteners
        "socket_head_screw",
        "button_head_screw",
        "countersunk_screw",
        "set_screw",
        "threaded_rod",
        "hex_nut",
        "nyloc_nut",
        "tee_nut",
        "washer",
        "dowel_pin",
        "hex_standoff",
        "heat_set_insert",
        # Bearings / bushings with ISO or industry designations
        "ball_bearing",
        "angular_contact_bearing",
        "crossed_roller_bearing",
        "needle_roller_bearing",
        "tapered_roller_bearing",
        "thrust_bearing",
        "plain_bushing",
        "pillow_block",
        "flange_bearing_unit",
        "rod_end",
        "shaft_collar",
        # Structure / cut stock
        "tslot_extrusion",
        "corner_bracket",
        "corner_cube",
        "angle_profile",
        "round_tube",
        "square_tube",
        "din_rail",
        # Linear / transmission
        "linear_rail",
        "linear_carriage",
        "linear_shaft",
        "linear_bushing",
        "shaft_support",
        "ball_screw",
        "ball_screw_nut",
        "lead_screw",
        "lead_screw_nut",
        "gt2_pulley",
        "idler_pulley",
        "timing_belt",
        "timing_belt_loop",
        "spur_gear",
        "bevel_gear",
        "gear_rack",
        "chain_sprocket",
        "roller_chain",
        "flexible_coupling",
        # Actuation / control with a typed designation or grounded SKU
        "stepper_motor",
        "stepper_driver",
        "power_supply",
        "controller_board",
        "limit_switch",
        "rotary_encoder",
        "imu_module",
        "camera_module",
        "lidar_module",
        "holding_brake",
        "cable_carrier",
        "o_ring",
        "force_torque_sensor",
        "battery_cell",
        "battery_pack",
        "electrical_connector",
        "brushless_motor",
        "electronic_speed_controller",
        "propeller",
        "flight_controller",
        "radio_receiver",
        "gnss_module",
        "power_module",
        "strain_wave_gearset",
        "planetary_gearhead",
        "hobby_servo",
        "gear_motor",
    }
)

#: Envelope-only COTS without a grounded SKU and not honestly printable.
#: Kept as callables for experiments; not in the placeable catalogue.
WITHDRAWN_UNTIL_SKU: frozenset[str] = frozenset(
    {
        "clevis",
        "caster",
        "levelling_foot",
        "suction_cup",
        "wheel",
    }
)


def stamp_obtainability(builder: str, part: CatalogPart) -> CatalogPart:
    """Stamp how a placeable part is obtained — buy designation or fabricate.

    Every catalogue builder must be one of: grounded SKU examples, a published
    standard you can type into a distributor search, or fabricate (FFF / metal
    print upload). Envelope-only COTS without SKUs are not placeable.
    """

    part.parameters.setdefault("builder", builder)
    if builder in FABRICATE_BUILDERS or part.category in {
        "printed",
        "custom",
        "imported",
    }:
        part.parameters["procurement"] = "fabricate"
        part.parameters.setdefault(
            "fabrication",
            "export STEP or STL; FFF print or upload to a metal print service",
        )
        return part
    if builder in STANDARD_BUILDERS:
        part.parameters.setdefault("procurement", "standard")
        if not str(part.parameters.get("order_as") or "").strip():
            part.parameters["order_as"] = (
                str(part.parameters.get("designation") or "").strip() or part.standard or part.name
            )
        return part
    raise ValueError(
        f"catalogue builder {builder!r} has no obtainability path "
        f"(SKU, published standard, or fabricate); add a grounded SKU, "
        f"stamp it standard/fabricate, or withdraw it"
    )


#: Every placeable catalogue builder. Envelope-only COTS without SKUs are
#: withheld until grounded — see ``WITHDRAWN_UNTIL_SKU``.
CATALOGUE: dict[str, Callable[..., CatalogPart]] = {
    "tapered_roller_bearing": tapered_roller_bearing,
    "thrust_bearing": thrust_bearing,
    "needle_roller_bearing": needle_roller_bearing,
    "angular_contact_bearing": angular_contact_bearing,
    "crossed_roller_bearing": crossed_roller_bearing,
    "plain_bushing": plain_bushing,
    "pillow_block": pillow_block,
    "flange_bearing_unit": flange_bearing_unit,
    "rod_end": rod_end,
    "shaft_collar": shaft_collar,
    "planetary_gearhead": planetary_gearhead,
    "strain_wave_gearset": strain_wave_gearset,
    "bevel_gear": bevel_gear,
    "gear_rack": gear_rack,
    "chain_sprocket": chain_sprocket,
    "roller_chain": roller_chain,
    "tslot_extrusion": tslot_extrusion,
    "corner_bracket": corner_bracket,
    "panel": panel,
    "linkage_bar": linkage_bar,
    "socket_head_screw": socket_head_screw,
    "hex_nut": hex_nut,
    "tee_nut": tee_nut,
    "washer": washer,
    "ball_bearing": ball_bearing,
    "linear_rail": linear_rail,
    "linear_carriage": linear_carriage,
    "gt2_pulley": gt2_pulley,
    "lead_screw": lead_screw,
    "stepper_motor": stepper_motor,
    "stepper_driver": stepper_driver,
    "power_supply": power_supply,
    # -- structural stock ------------------------------------------------ #
    "angle_profile": angle_profile,
    "round_tube": round_tube,
    "square_tube": square_tube,
    "corner_cube": corner_cube,
    "joining_plate": joining_plate,
    "motor_mount_plate": motor_mount_plate,
    "din_rail": din_rail,
    # -- fasteners -------------------------------------------------------- #
    "button_head_screw": button_head_screw,
    "countersunk_screw": countersunk_screw,
    "set_screw": set_screw,
    "threaded_rod": threaded_rod,
    "nyloc_nut": nyloc_nut,
    "dowel_pin": dowel_pin,
    "hex_standoff": hex_standoff,
    "heat_set_insert": heat_set_insert,
    # -- shafting and linear motion --------------------------------------- #
    "linear_shaft": linear_shaft,
    "linear_bushing": linear_bushing,
    "shaft_support": shaft_support,
    "ball_screw": ball_screw,
    "ball_screw_nut": ball_screw_nut,
    "lead_screw_nut": lead_screw_nut,
    "flexible_coupling": flexible_coupling,
    "idler_pulley": idler_pulley,
    "spur_gear": spur_gear,
    "timing_belt": timing_belt,
    "timing_belt_loop": timing_belt_loop,
    # -- actuation / control ---------------------------------------------- #
    "hobby_servo": hobby_servo,
    "gear_motor": gear_motor,
    "controller_board": controller_board,
    "limit_switch": limit_switch,
    "rotary_encoder": rotary_encoder,
    "imu_module": imu_module,
    "camera_module": camera_module,
    "lidar_module": lidar_module,
    "holding_brake": holding_brake,
    "cable_carrier": cable_carrier,
    "o_ring": o_ring,
    "force_torque_sensor": force_torque_sensor,
    "battery_cell": battery_cell,
    "battery_pack": battery_pack,
    "electrical_connector": electrical_connector,
    "brushless_motor": brushless_motor,
    "electronic_speed_controller": electronic_speed_controller,
    "propeller": propeller,
    "flight_controller": flight_controller,
    "radio_receiver": radio_receiver,
    "gnss_module": gnss_module,
    "power_module": power_module,
    "multirotor_frame": multirotor_frame,
}

#: Arguments needed to instantiate a builder that has no useful default — a
#: length of stock describes nothing until it has been cut. One table, used by
#: both the catalogue index and the editor palette: two copies drifted apart.
SAMPLE_ARGUMENTS: dict[str, dict[str, Any]] = {
    "tslot_extrusion": {"length_m": 0.300},
    "panel": {"width_m": 0.600, "depth_m": 0.400},
    "linkage_bar": {"length_m": 0.100},
    "linear_rail": {"length_m": 0.300},
    "lead_screw": {"length_m": 0.300},
    "angle_profile": {"length_m": 0.300},
    "round_tube": {"length_m": 0.300},
    "square_tube": {"length_m": 0.300},
    "din_rail": {"length_m": 0.300},
    "threaded_rod": {"length_m": 0.200},
    "linear_shaft": {"length_m": 0.300},
    "ball_screw": {"length_m": 0.300},
    "timing_belt": {"length_m": 0.500},
    "timing_belt_loop": {"small_teeth": 20, "large_teeth": 36, "centre_distance_m": 0.120},
    "gear_motor": {"frame": "d25x50"},
    "rotary_encoder": {"envelope": "d38x12"},
    "imu_module": {"envelope": "20x15x5"},
    "camera_module": {"envelope": "25x25x20"},
    "lidar_module": {"envelope": "d70x40"},
    "holding_brake": {"envelope": "d40x25"},
    "cable_carrier": {"envelope": "15x20"},
    "o_ring": {"envelope": "2x20"},
    "force_torque_sensor": {"envelope": "d45x30"},
}

#: The variant families a builder accepts, for the palette and the index.
VARIANT_FAMILIES: dict[str, list[str]] = {
    "tapered_roller_bearing": sorted(TAPERED_ROLLER_BEARINGS),
    "thrust_bearing": sorted(THRUST_BEARINGS),
    "needle_roller_bearing": sorted(NEEDLE_BEARINGS),
    "angular_contact_bearing": sorted(ANGULAR_CONTACT_BEARINGS),
    "crossed_roller_bearing": sorted(CROSSED_ROLLER_BEARINGS),
    "plain_bushing": sorted(PLAIN_BUSHINGS),
    "pillow_block": sorted(PILLOW_BLOCKS),
    "flange_bearing_unit": sorted(FLANGE_UNITS),
    "rod_end": sorted(ROD_ENDS),
    "strain_wave_gearset": sorted(STRAIN_WAVE_SIZES),
    "planetary_gearhead": sorted(NEMA_FRAMES),
    "chain_sprocket": sorted(ROLLER_CHAINS),
    "roller_chain": sorted(ROLLER_CHAINS),
    "socket_head_screw": sorted(SOCKET_HEAD_CAP_SCREW),
    "button_head_screw": sorted(BUTTON_HEAD_SCREW),
    "countersunk_screw": sorted(COUNTERSUNK_SCREW),
    "set_screw": sorted(SOCKET_HEAD_CAP_SCREW),
    "threaded_rod": sorted(SOCKET_HEAD_CAP_SCREW),
    "hex_nut": sorted(HEX_NUT),
    "nyloc_nut": sorted(HEX_NUT),
    "tee_nut": sorted(HEX_NUT),
    "hex_standoff": sorted(HEX_NUT),
    "heat_set_insert": sorted(HEAT_SET_INSERT),
    "washer": sorted(SOCKET_HEAD_CAP_SCREW),
    "ball_bearing": sorted(BEARINGS),
    "linear_rail": sorted(LINEAR_GUIDES),
    "linear_carriage": sorted(LINEAR_GUIDES),
    "linear_bushing": sorted(LINEAR_BUSHINGS),
    "ball_screw": sorted(BALL_SCREWS),
    "ball_screw_nut": sorted(BALL_SCREWS),
    "stepper_motor": sorted(NEMA_FRAMES),
    "hobby_servo": sorted(SERVO_FRAMES),
    "gear_motor": sorted(GEAR_MOTOR_FRAMES),
    "electrical_connector": sorted(CONNECTOR_SERIES),
    "rotary_encoder": sorted(ENCODER_ENVELOPES),
    "imu_module": sorted(IMU_ENVELOPES),
    "camera_module": sorted(CAMERA_ENVELOPES),
    "lidar_module": sorted(LIDAR_ENVELOPES),
    "holding_brake": sorted(BRAKE_ENVELOPES),
    "cable_carrier": sorted(CABLE_CARRIER_ENVELOPES),
    "o_ring": sorted(ORING_ENVELOPES),
    "force_torque_sensor": sorted(FT_SENSOR_ENVELOPES),
    "controller_board": sorted(CONTROLLER_BOARDS),
    "battery_cell": sorted(BATTERY_CELLS),
    "battery_pack": sorted(BATTERY_PACK_PRESETS),
    "tslot_extrusion": sorted(TSLOT_PROFILES),
    "corner_cube": sorted(TSLOT_PROFILES),
    "joining_plate": ["L", "T", "straight"],
    "motor_mount_plate": sorted(NEMA_FRAMES),
}


def catalogue_index(*, workspace: str | Path | None = None) -> list[dict[str, Any]]:
    """A machine-readable index of the catalogue and its standards.

    Each entry includes the engineering fields needed to pick a part (envelope,
    estimated mass, defaults, variants, ports) plus grounded examples from
    ``components/printer_axis`` and ``components/catalogue`` where a benchmark
    record maps to the builder.

    This index is the *sourcing* view, and it is the only place a manufacturer
    designation appears. The parts library an agent picks from
    (``editor.builder_specs`` and the MCP ``list_parts``) deliberately carries
    none: choosing a part is an engineering decision made against a standard,
    and naming a supplier there would make it look like a purchase.

    Every entry is obtainable: grounded SKU, published standard designation, or
    fabricate (FFF / metal print upload). Envelope-only COTS stay withdrawn.
    """

    from .grounded_catalogue import examples_for_builder

    entries = []
    for name in sorted(CATALOGUE):
        sample = build(name, workspace=workspace, **SAMPLE_ARGUMENTS.get(name, {}))
        low, high = sample.mesh().bounds()
        size_m = [high[i] - low[i] for i in range(3)]
        mass = sample.estimated_mass_kg()
        examples = examples_for_builder(name, workspace=workspace)
        procurement = str(sample.parameters.get("procurement") or "")
        if examples:
            obtain = "sku"
        elif procurement == "fabricate":
            obtain = "fabricate"
        else:
            obtain = "standard"
        entries.append(
            {
                "builder": name,
                "name": sample.name,
                "category": sample.category,
                "standard": sample.standard,
                "material": sample.material,
                "variants": VARIANT_FAMILIES.get(name, []),
                "default_parameters": dict(SAMPLE_ARGUMENTS.get(name, {})),
                "parameters": dict(sample.parameters),
                "envelope_m": {
                    "size_m": size_m,
                    "minimum_m": list(low),
                    "maximum_m": list(high),
                },
                "mass_kg_estimated": mass,
                "ports": [
                    {
                        "id": item.id,
                        "kind": item.kind,
                        "designation": item.designation,
                    }
                    for item in sample.ports
                ],
                "catalogue_examples": examples,
                "obtainability": obtain,
                "sourcing": {
                    "status": "unsourced",
                    "note": (
                        "designation or fabricate path only; no vendor, price, "
                        "or availability asserted"
                    ),
                },
            }
        )
    return entries


def build(name: str, *, workspace: str | Path | None = None, **kwargs: Any) -> CatalogPart:
    """Instantiate a catalogue part by builder name.

    If the workspace has a mesh in ``components/meshes`` for this builder, it is
    attached as the display geometry. The composed primitives stay as the
    collision and mass model, so a real bearing mesh makes the picture right
    without quietly changing what the simulator is told.
    """

    if name not in CATALOGUE:
        hint = ""
        if name in WITHDRAWN_UNTIL_SKU:
            hint = (
                f" ({name!r} is withdrawn until a grounded manufacturer SKU "
                "exists; it is not 3D-printable or a metal-print upload)"
            )
        raise ValueError(f"unknown catalogue part {name!r}; expected {sorted(CATALOGUE)}{hint}")
    part = CATALOGUE[name](**kwargs)
    stamp_obtainability(name, part)
    try:
        from .stl_import import attach_part_mesh

        attach_part_mesh(part, workspace=workspace or ".")
    except Exception:
        # A malformed mesh must not stop a catalogue part being placed.
        pass
    return part


__all__ = [
    "ANGULAR_CONTACT_BEARINGS",
    "BALL_SCREWS",
    "BATTERY_CELLS",
    "BATTERY_PACK_PRESETS",
    "BEARINGS",
    "DENSITY_KG_M3",
    "MATERIALS",
    "MaterialProperties",
    "density_provenance",
    "material_density_kg_m3",
    "resolve_material",
    "CONNECTOR_SERIES",
    "CROSSED_ROLLER_BEARINGS",
    "ENCODER_ENVELOPES",
    "CAMERA_ENVELOPES",
    "LIDAR_ENVELOPES",
    "BRAKE_ENVELOPES",
    "CABLE_CARRIER_ENVELOPES",
    "ORING_ENVELOPES",
    "FABRICATE_BUILDERS",
    "FLANGE_UNITS",
    "FT_SENSOR_ENVELOPES",
    "GEAR_MOTOR_FRAMES",
    "IMU_ENVELOPES",
    "NEEDLE_BEARINGS",
    "PILLOW_BLOCKS",
    "PLAIN_BUSHINGS",
    "PLANETARY_RATIOS",
    "ROD_ENDS",
    "ROLLER_CHAINS",
    "SERVO_FRAMES",
    "STANDARD_BUILDERS",
    "STRAIN_WAVE_SIZES",
    "TAPERED_ROLLER_BEARINGS",
    "THRUST_BEARINGS",
    "WITHDRAWN_UNTIL_SKU",
    "CATALOGUE",
    "HEX_NUT",
    "LINEAR_GUIDES",
    "NEMA_FRAMES",
    "SOCKET_HEAD_CAP_SCREW",
    "TSLOT_PROFILES",
    "CatalogPart",
    "Category",
    "Port",
    "PortKind",
    "build",
    "catalogue_index",
    "stamp_obtainability",
]


def _register_extension_libraries() -> None:
    """Pull in the catalogue's extension modules, exactly once, right here.

    The electrical and actuator libraries register themselves on import. Left
    to whoever happened to import them first, the contents of ``CATALOGUE``
    would depend on import order — which is how a test suite passes one file at
    a time and fails as a whole. Importing them at the foot of this module,
    after every name they need is bound, makes the registry the same set no
    matter what the caller touched first.
    """

    from . import actuators, electronics, plates  # noqa: F401

    del actuators, electronics, plates


_register_extension_libraries()
