"""Electrical components with the parameters that decide whether a design works.

Franklin's electrical *rules* were already good — every load reaches a source,
every load that needs one reaches a driver, demand fits inside supply, voltage
drop and ampacity come off harness length. What they had nothing to eat was
components. The catalogue offered an encoder that was a disc of the right
diameter and a "controller board" that was a rectangle: no counts, no
interface, no supply rail, no current, no bus. Checkers that ask real questions
of parts that answer none of them can only ever return "unevaluated".

This module supplies the answers. Every part here declares, in SI:

* what it draws or can deliver, and over what voltage range;
* what it *is* electrically — ``source``, ``driver``, ``load``, ``controller``;
* how it is talked to — the bus, the protocol, and how many devices share it;
* what it physically connects with — terminal ports the net model can see.

The numbers are representative of real, currently purchasable parts and are
marked ``catalogue`` rather than ``manufacturer``: they describe a class
accurately enough to size a system and are not a substitute for the datasheet
of the exact SKU. Where a figure is genuinely unavailable it is absent, not
approximated — an encoder with no declared accuracy says so.

Nothing here is morphology. A driver is a driver whether it commands a leg or a
conveyor.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

from .catalogue import CATALOGUE, CatalogPart, Port
from .solids import Solid, Transform

BLACK = "#23272B"
GREEN = "#1F6F43"
BLUE = "#2C4C7C"
SILVER = "#B7C0CA"
COPPER = "#B87333"


def _t(
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Transform:
    return Transform(position_m=position, rotation_euler_xyz_rad=rotation)


def _board(
    width_m: float, depth_m: float, height_m: float, colour: str = GREEN
) -> list[Solid]:
    """A PCB with a component mass on it, as a two-primitive envelope."""

    return [
        Solid(
            shape="box",
            size_m=(width_m, depth_m, 0.0016),
            transform=_t((0.0, 0.0, -height_m / 2.0 + 0.0008)),
            color_hex=colour,
            material="FR-4",
        ),
        Solid(
            shape="box",
            size_m=(width_m * 0.8, depth_m * 0.8, max(height_m - 0.0016, 0.0005)),
            transform=_t((0.0, 0.0, 0.0008)),
            color_hex=BLACK,
            material="FR-4",
        ),
    ]


# --------------------------------------------------------------- drivers --- #
#
# A driver is the part that turns a command into motor current. Sizing one is
# the single most common electrical mistake in a robot: the continuous phase
# current, not the peak, is what a joint can hold against gravity all day.

#: Representative motor drivers, keyed by designation.
MOTOR_DRIVERS: dict[str, dict[str, Any]] = {
    "bldc_can_20a": {
        "name": "BLDC field-oriented driver, CAN, 20 A",
        "motor_kind": "bldc",
        "continuous_current_a": 20.0,
        "peak_current_a": 60.0,
        "voltage_min_v": 12.0,
        "voltage_max_v": 58.0,
        "bus": "can",
        "protocol": "can_2_0b",
        "max_devices_on_bus": 32,
        "quiescent_current_a": 0.12,
        "efficiency": 0.97,
        "encoder_interfaces": ("abz", "spi", "hall"),
        "closed_loop": True,
        "size_m": (0.060, 0.050, 0.016),
        "mass_kg": 0.055,
    },
    "bldc_can_40a": {
        "name": "BLDC field-oriented driver, CAN, 40 A",
        "motor_kind": "bldc",
        "continuous_current_a": 40.0,
        "peak_current_a": 120.0,
        "voltage_min_v": 12.0,
        "voltage_max_v": 58.0,
        "bus": "can",
        "protocol": "can_fd",
        "max_devices_on_bus": 32,
        "quiescent_current_a": 0.15,
        "efficiency": 0.97,
        "encoder_interfaces": ("abz", "spi", "biss", "hall"),
        "closed_loop": True,
        "size_m": (0.075, 0.060, 0.020),
        "mass_kg": 0.095,
    },
    "stepper_step_dir_3a": {
        "name": "Stepper driver, step/dir, 3 A",
        "motor_kind": "stepper",
        "continuous_current_a": 3.0,
        "peak_current_a": 4.2,
        "voltage_min_v": 12.0,
        "voltage_max_v": 48.0,
        "bus": "step_dir",
        "protocol": "step_direction",
        "max_devices_on_bus": 1,
        "quiescent_current_a": 0.05,
        "efficiency": 0.85,
        "encoder_interfaces": (),
        "closed_loop": False,
        "size_m": (0.045, 0.035, 0.020),
        "mass_kg": 0.030,
        "note": "open loop: it commands steps and never learns whether they happened",
    },
    "stepper_closed_loop_6a": {
        "name": "Stepper driver, closed loop, RS485, 6 A",
        "motor_kind": "stepper",
        "continuous_current_a": 6.0,
        "peak_current_a": 7.0,
        "voltage_min_v": 20.0,
        "voltage_max_v": 80.0,
        "bus": "rs485",
        "protocol": "modbus_rtu",
        "max_devices_on_bus": 32,
        "quiescent_current_a": 0.08,
        "efficiency": 0.88,
        "encoder_interfaces": ("abz",),
        "closed_loop": True,
        "size_m": (0.086, 0.056, 0.024),
        "mass_kg": 0.115,
    },
    "brushed_dc_10a": {
        "name": "Brushed DC H-bridge driver, 10 A",
        "motor_kind": "brushed_dc",
        "continuous_current_a": 10.0,
        "peak_current_a": 30.0,
        "voltage_min_v": 6.0,
        "voltage_max_v": 28.0,
        "bus": "pwm",
        "protocol": "pwm_direction",
        "max_devices_on_bus": 1,
        "quiescent_current_a": 0.02,
        "efficiency": 0.94,
        "encoder_interfaces": ("abz",),
        "closed_loop": False,
        "size_m": (0.043, 0.043, 0.018),
        "mass_kg": 0.028,
    },
    "servo_pwm_channel": {
        "name": "Hobby servo PWM channel",
        "motor_kind": "hobby_servo",
        "continuous_current_a": 3.0,
        "peak_current_a": 6.0,
        "voltage_min_v": 4.8,
        "voltage_max_v": 8.4,
        "bus": "pwm",
        "protocol": "rc_pwm_50hz",
        "max_devices_on_bus": 1,
        "quiescent_current_a": 0.005,
        "efficiency": 0.90,
        "encoder_interfaces": (),
        "closed_loop": False,
        "size_m": (0.020, 0.015, 0.006),
        "mass_kg": 0.004,
        "note": "the servo closes its own loop internally and reports nothing out",
    },
}


def motor_driver(
    designation: str = "bldc_can_20a", *, part_id: str | None = None
) -> CatalogPart:
    """A motor driver with real current, voltage, bus and encoder interfaces."""

    if designation not in MOTOR_DRIVERS:
        raise ValueError(
            f"unknown motor driver {designation!r}; expected "
            f"{sorted(MOTOR_DRIVERS)}"
        )
    spec = MOTOR_DRIVERS[designation]
    width, depth, height = spec["size_m"]
    return CatalogPart(
        id=part_id or f"motor_driver_{designation}",
        name=spec["name"],
        category="electrical",
        standard=spec["name"],
        material="FR-4",
        mass_kg=spec["mass_kg"],
        solids=_board(width, depth, height, BLUE),
        ports=[
            Port(
                id="dc_in",
                kind="power_in",
                transform=_t((-width / 2.0, 0.0, 0.0), (0.0, -math.pi / 2, 0.0)),
                designation=f"{spec['voltage_min_v']}-{spec['voltage_max_v']} V DC bus",
                parameters={"current_a": spec["continuous_current_a"]},
            ),
            Port(
                id="phase_out",
                kind="power_out",
                transform=_t((width / 2.0, 0.0, 0.0), (0.0, math.pi / 2, 0.0)),
                designation=f"{spec['motor_kind']} phases",
                parameters={"current_a": spec["continuous_current_a"]},
            ),
            Port(
                id="bus",
                kind="signal_in",
                transform=_t((0.0, depth / 2.0, 0.0), (-math.pi / 2, 0.0, 0.0)),
                designation=spec["protocol"],
            ),
            Port(
                id="feedback",
                kind="signal_in",
                transform=_t((0.0, -depth / 2.0, 0.0), (math.pi / 2, 0.0, 0.0)),
                designation="/".join(spec["encoder_interfaces"]) or "none",
            ),
        ],
        parameters={
            "role": "driver",
            "designation": designation,
            "motor_kind": spec["motor_kind"],
            "continuous_current_a": spec["continuous_current_a"],
            "peak_current_a": spec["peak_current_a"],
            "voltage_min_v": spec["voltage_min_v"],
            "voltage_max_v": spec["voltage_max_v"],
            "bus": spec["bus"],
            "protocol": spec["protocol"],
            "max_devices_on_bus": spec["max_devices_on_bus"],
            "efficiency": spec["efficiency"],
            "encoder_interfaces": list(spec["encoder_interfaces"]),
            "closed_loop": spec["closed_loop"],
            "note": spec.get("note", ""),
            "evidence_status": "catalogue",
            "procurement": "standard",
            "electrical": {
                "role": "driver",
                "current_a": spec["quiescent_current_a"],
                "drives": spec["motor_kind"],
                "voltage_min_v": spec["voltage_min_v"],
                "voltage_max_v": spec["voltage_max_v"],
            },
        },
    )


# -------------------------------------------------------------- encoders --- #

#: Position feedback devices. ``absolute`` is the field that decides whether a
#: joint needs a homing move at power-on, which is why it is here and not
#: implied by the name.
ENCODERS: dict[str, dict[str, Any]] = {
    "magnetic_abs_14bit": {
        "name": "On-axis magnetic absolute encoder, 14-bit",
        "technology": "magnetic",
        "absolute": True,
        "bits": 14,
        "counts_per_rev": 16384,
        "accuracy_deg": 0.3,
        "interface": "spi",
        "supply_v": 3.3,
        "current_a": 0.017,
        "max_speed_rpm": 28000,
        "size_m": (0.022, 0.022, 0.004),
        "mass_kg": 0.003,
        "needs_magnet": True,
    },
    "magnetic_abs_17bit": {
        "name": "On-axis magnetic absolute encoder, 17-bit",
        "technology": "magnetic",
        "absolute": True,
        "bits": 17,
        "counts_per_rev": 131072,
        "accuracy_deg": 0.1,
        "interface": "biss_c",
        "supply_v": 5.0,
        "current_a": 0.030,
        "max_speed_rpm": 12000,
        "size_m": (0.030, 0.030, 0.006),
        "mass_kg": 0.006,
        "needs_magnet": True,
    },
    "optical_inc_2500ppr": {
        "name": "Optical incremental encoder, 2500 PPR",
        "technology": "optical",
        "absolute": False,
        "bits": None,
        "counts_per_rev": 10000,
        "accuracy_deg": 0.02,
        "interface": "abz",
        "supply_v": 5.0,
        "current_a": 0.060,
        "max_speed_rpm": 6000,
        "size_m": (0.038, 0.038, 0.012),
        "mass_kg": 0.030,
        "needs_magnet": False,
        "note": "incremental: absolute position is undefined until it is homed",
    },
    "hall_commutation": {
        "name": "Hall-effect commutation sensor set",
        "technology": "hall",
        "absolute": False,
        "bits": None,
        "counts_per_rev": 6,
        "accuracy_deg": 30.0,
        "interface": "hall",
        "supply_v": 5.0,
        "current_a": 0.020,
        "max_speed_rpm": 30000,
        "size_m": (0.020, 0.010, 0.003),
        "mass_kg": 0.002,
        "needs_magnet": False,
        "note": (
            "six states per electrical revolution: enough to commutate, far "
            "too coarse to close a position loop on"
        ),
    },
}


def encoder(
    designation: str = "magnetic_abs_14bit", *, part_id: str | None = None
) -> CatalogPart:
    """Position feedback with resolution, interface, and absoluteness declared."""

    if designation not in ENCODERS:
        raise ValueError(
            f"unknown encoder {designation!r}; expected {sorted(ENCODERS)}"
        )
    spec = ENCODERS[designation]
    width, depth, height = spec["size_m"]
    return CatalogPart(
        id=part_id or f"encoder_{designation}",
        name=spec["name"],
        category="electrical",
        standard=spec["name"],
        material="FR-4",
        mass_kg=spec["mass_kg"],
        solids=_board(width, depth, height),
        ports=[
            Port(
                id="supply",
                kind="power_in",
                transform=_t((-width / 2.0, 0.0, 0.0), (0.0, -math.pi / 2, 0.0)),
                designation=f"{spec['supply_v']} V",
                parameters={"current_a": spec["current_a"]},
            ),
            Port(
                id="data",
                kind="signal_out",
                transform=_t((width / 2.0, 0.0, 0.0), (0.0, math.pi / 2, 0.0)),
                designation=spec["interface"],
            ),
            Port(
                id="shaft_face",
                kind="face",
                transform=_t((0.0, 0.0, -height / 2.0), (math.pi, 0.0, 0.0)),
                designation="rotor / magnet face",
            ),
        ],
        parameters={
            "role": "encoder",
            "designation": designation,
            "technology": spec["technology"],
            "absolute": spec["absolute"],
            "bits": spec["bits"],
            "counts_per_rev": spec["counts_per_rev"],
            "resolution_deg": 360.0 / spec["counts_per_rev"],
            "accuracy_deg": spec["accuracy_deg"],
            "interface": spec["interface"],
            "supply_v": spec["supply_v"],
            "max_speed_rpm": spec["max_speed_rpm"],
            "needs_magnet": spec["needs_magnet"],
            "note": spec.get("note", ""),
            "evidence_status": "catalogue",
            "procurement": "standard",
            "electrical": {
                "role": "load",
                "current_a": spec["current_a"],
                "needs_driver": False,
                "voltage_min_v": spec["supply_v"] * 0.9,
                "voltage_max_v": spec["supply_v"] * 1.1,
            },
        },
    )


# ------------------------------------------------------- bus controllers --- #

BUS_CONTROLLERS: dict[str, dict[str, Any]] = {
    "mcu_can_dual": {
        "name": "MCU board, dual CAN, USB host link",
        "kind": "mcu",
        "buses": ("can", "can"),
        "protocol": "can_fd",
        "devices_per_bus": 32,
        "supply_v": 5.0,
        "current_a": 0.35,
        "compute": "480 MHz Cortex-M7",
        "realtime": True,
        "size_m": (0.070, 0.050, 0.014),
        "mass_kg": 0.040,
    },
    "mcu_rs485_step": {
        "name": "Motion controller, RS485 + 6-axis step/dir",
        "kind": "motion_controller",
        "buses": ("rs485", "step_dir"),
        "protocol": "modbus_rtu",
        "devices_per_bus": 32,
        "supply_v": 24.0,
        "current_a": 0.25,
        "compute": "168 MHz Cortex-M4",
        "realtime": True,
        "size_m": (0.100, 0.075, 0.018),
        "mass_kg": 0.090,
    },
    "sbc_linux_can": {
        "name": "Single-board computer, Linux, CAN HAT",
        "kind": "sbc",
        "buses": ("can", "ethernet", "usb"),
        "protocol": "can_2_0b",
        "devices_per_bus": 32,
        "supply_v": 5.0,
        "current_a": 3.0,
        "compute": "quad-core 2.4 GHz application processor",
        "realtime": False,
        "size_m": (0.085, 0.056, 0.020),
        "mass_kg": 0.055,
        "note": (
            "not realtime: a Linux userspace loop misses deadlines, so the "
            "servo loop belongs on the drivers, not here"
        ),
    },
    "ethercat_master": {
        "name": "EtherCAT master interface",
        "kind": "fieldbus_master",
        "buses": ("ethercat",),
        "protocol": "ethercat",
        "devices_per_bus": 65535,
        "supply_v": 24.0,
        "current_a": 0.20,
        "compute": "dedicated fieldbus ASIC",
        "realtime": True,
        "size_m": (0.090, 0.060, 0.022),
        "mass_kg": 0.110,
    },
}


def bus_controller(
    designation: str = "mcu_can_dual", *, part_id: str | None = None
) -> CatalogPart:
    """The thing that commands the drivers, with its buses and capacity named."""

    if designation not in BUS_CONTROLLERS:
        raise ValueError(
            f"unknown bus controller {designation!r}; expected "
            f"{sorted(BUS_CONTROLLERS)}"
        )
    spec = BUS_CONTROLLERS[designation]
    width, depth, height = spec["size_m"]
    ports = [
        Port(
            id="supply",
            kind="power_in",
            transform=_t((-width / 2.0, 0.0, 0.0), (0.0, -math.pi / 2, 0.0)),
            designation=f"{spec['supply_v']} V",
            parameters={"current_a": spec["current_a"]},
        )
    ]
    for index, bus in enumerate(spec["buses"]):
        offset = (index + 1) / (len(spec["buses"]) + 1) - 0.5
        ports.append(
            Port(
                id=f"bus_{index + 1}_{bus}",
                kind="signal_out",
                transform=_t(
                    (width * offset, depth / 2.0, 0.0), (-math.pi / 2, 0.0, 0.0)
                ),
                designation=bus,
                parameters={"devices": spec["devices_per_bus"]},
            )
        )
    return CatalogPart(
        id=part_id or f"bus_controller_{designation}",
        name=spec["name"],
        category="electrical",
        standard=spec["name"],
        material="FR-4",
        mass_kg=spec["mass_kg"],
        solids=_board(width, depth, height),
        ports=ports,
        parameters={
            "role": "controller",
            "designation": designation,
            "kind": spec["kind"],
            "buses": list(spec["buses"]),
            "protocol": spec["protocol"],
            "devices_per_bus": spec["devices_per_bus"],
            "bus_capacity": spec["devices_per_bus"] * len(spec["buses"]),
            "supply_v": spec["supply_v"],
            "compute": spec["compute"],
            "realtime": spec["realtime"],
            "note": spec.get("note", ""),
            "evidence_status": "catalogue",
            "procurement": "standard",
            "electrical": {
                "role": "controller",
                "current_a": spec["current_a"],
                "needs_driver": False,
                "voltage_min_v": spec["supply_v"] * 0.9,
                "voltage_max_v": spec["supply_v"] * 1.1,
            },
        },
    )


# ------------------------------------------------------------------ wire --- #
#
# Wire is a component with mass, cost, and a current limit, and a humanoid
# carries a surprising amount of it. Treating it as a line item rather than as
# a zero-mass abstraction is the difference between a mass budget that closes
# and one that is quietly two kilograms light.

#: Copper stranded hookup wire by AWG: cross-section, resistance, mass, and a
#: chassis-wiring ampacity estimate. Ampacity is an engineering estimate for
#: free-air chassis wiring, not a UL or IEC table claim.
WIRE_GAUGES: dict[int, dict[str, float]] = {
    8: {"area_mm2": 8.37, "ohm_per_m": 0.00206, "kg_per_m": 0.0890, "ampacity_a": 73.0,
        "outside_diameter_m": 0.0055},
    10: {"area_mm2": 5.26, "ohm_per_m": 0.00328, "kg_per_m": 0.0560, "ampacity_a": 55.0,
         "outside_diameter_m": 0.0045},
    12: {"area_mm2": 3.31, "ohm_per_m": 0.00521, "kg_per_m": 0.0355, "ampacity_a": 41.0,
         "outside_diameter_m": 0.0037},
    14: {"area_mm2": 2.08, "ohm_per_m": 0.00829, "kg_per_m": 0.0225, "ampacity_a": 32.0,
         "outside_diameter_m": 0.0031},
    16: {"area_mm2": 1.31, "ohm_per_m": 0.01318, "kg_per_m": 0.0142, "ampacity_a": 22.0,
         "outside_diameter_m": 0.0026},
    18: {"area_mm2": 0.823, "ohm_per_m": 0.02095, "kg_per_m": 0.0089, "ampacity_a": 16.0,
         "outside_diameter_m": 0.0021},
    20: {"area_mm2": 0.518, "ohm_per_m": 0.03331, "kg_per_m": 0.0056, "ampacity_a": 11.0,
         "outside_diameter_m": 0.0018},
    22: {"area_mm2": 0.326, "ohm_per_m": 0.05296, "kg_per_m": 0.0035, "ampacity_a": 7.0,
         "outside_diameter_m": 0.0015},
    24: {"area_mm2": 0.205, "ohm_per_m": 0.08422, "kg_per_m": 0.0022, "ampacity_a": 3.5,
         "outside_diameter_m": 0.0013},
    26: {"area_mm2": 0.129, "ohm_per_m": 0.13390, "kg_per_m": 0.0014, "ampacity_a": 2.2,
         "outside_diameter_m": 0.0011},
}


def wire(
    awg: int = 18,
    length_m: float = 1.0,
    *,
    conductors: int = 2,
    shielded: bool = False,
    part_id: str | None = None,
) -> CatalogPart:
    """A cut length of multi-conductor hookup wire, with mass and ampacity."""

    if awg not in WIRE_GAUGES:
        raise ValueError(
            f"unknown gauge {awg} AWG; expected {sorted(WIRE_GAUGES, reverse=True)}"
        )
    if length_m <= 0:
        raise ValueError("wire length must be positive")
    if conductors < 1:
        raise ValueError("a cable has at least one conductor")
    spec = WIRE_GAUGES[awg]
    bundle_d = spec["outside_diameter_m"] * math.sqrt(conductors) * (
        1.25 if shielded else 1.0
    )
    mass = spec["kg_per_m"] * length_m * conductors * (1.3 if shielded else 1.0)
    return CatalogPart(
        id=part_id or f"wire_{awg}awg_{conductors}c_{length_m * 1000:.0f}mm",
        name=(
            f"{awg} AWG {conductors}-conductor "
            f"{'shielded ' if shielded else ''}cable, {length_m * 1000:.0f} mm"
        ),
        category="electrical",
        standard=f"{awg} AWG stranded copper, {conductors} conductor",
        material="copper wire",
        mass_kg=round(mass, 6),
        solids=[
            Solid(
                shape="cylinder",
                radius_m=bundle_d / 2.0,
                height_m=length_m,
                transform=_t((0.0, 0.0, 0.0), (0.0, math.pi / 2, 0.0)),
                color_hex=BLACK,
                material="copper wire",
            )
        ],
        ports=[
            Port(
                id="end_a",
                kind="power_out",
                transform=_t((-length_m / 2.0, 0.0, 0.0), (0.0, -math.pi / 2, 0.0)),
                designation=f"{awg} AWG",
            ),
            Port(
                id="end_b",
                kind="power_in",
                transform=_t((length_m / 2.0, 0.0, 0.0), (0.0, math.pi / 2, 0.0)),
                designation=f"{awg} AWG",
            ),
        ],
        parameters={
            "role": "conductor",
            "awg": awg,
            "conductors": conductors,
            "shielded": shielded,
            "length_m": length_m,
            "area_mm2": spec["area_mm2"],
            "ohm_per_m": spec["ohm_per_m"],
            "resistance_ohm": spec["ohm_per_m"] * length_m,
            "ampacity_a": spec["ampacity_a"],
            "ampacity_status": "estimated",
            "ampacity_scope": (
                "free-air chassis wiring estimate; not a UL/IEC table claim and "
                "not derated for bundling or ambient temperature"
            ),
            "kg_per_m": spec["kg_per_m"],
            "outside_diameter_m": bundle_d,
            "evidence_status": "catalogue",
            "procurement": "standard",
            "order_as": (
                f"{awg} AWG {conductors}-core "
                f"{'shielded ' if shielded else ''}cable, "
                f"{length_m:.2f} m"
            ),
        },
    )


# ------------------------------------------------------------ connectors --- #

CONNECTORS: dict[str, dict[str, Any]] = {
    "xt60": {"name": "XT60 power connector", "circuits": 2, "current_a": 60.0,
             "voltage_v": 500.0, "awg_min": 16, "awg_max": 10, "keyed": True,
             "locking": False, "size_m": (0.016, 0.008, 0.008), "mass_kg": 0.0095},
    "xt30": {"name": "XT30 power connector", "circuits": 2, "current_a": 30.0,
             "voltage_v": 500.0, "awg_min": 20, "awg_max": 14, "keyed": True,
             "locking": False, "size_m": (0.012, 0.006, 0.006), "mass_kg": 0.0025},
    "jst_gh_4": {"name": "JST-GH 4-circuit signal connector", "circuits": 4,
                 "current_a": 1.0, "voltage_v": 50.0, "awg_min": 30, "awg_max": 26,
                 "keyed": True, "locking": True, "size_m": (0.008, 0.005, 0.004),
                 "mass_kg": 0.0004},
    "molex_microfit_6": {"name": "Micro-Fit 3.0 6-circuit connector", "circuits": 6,
                         "current_a": 8.5, "voltage_v": 250.0, "awg_min": 26,
                         "awg_max": 20, "keyed": True, "locking": True,
                         "size_m": (0.020, 0.010, 0.008), "mass_kg": 0.0021},
    "m12_a_5": {"name": "M12 A-coded 5-pin industrial connector", "circuits": 5,
                "current_a": 4.0, "voltage_v": 60.0, "awg_min": 24, "awg_max": 18,
                "keyed": True, "locking": True, "size_m": (0.012, 0.012, 0.040),
                "mass_kg": 0.0180},
}


def connector(
    designation: str = "xt60", *, part_id: str | None = None
) -> CatalogPart:
    """A mating connector with a current rating and an accepted wire range."""

    if designation not in CONNECTORS:
        raise ValueError(
            f"unknown connector {designation!r}; expected {sorted(CONNECTORS)}"
        )
    spec = CONNECTORS[designation]
    width, depth, height = spec["size_m"]
    return CatalogPart(
        id=part_id or f"connector_{designation}",
        name=spec["name"],
        category="electrical",
        standard=spec["name"],
        material="nylon",
        mass_kg=spec["mass_kg"],
        solids=[
            Solid(
                shape="box", size_m=(width, depth, height),
                color_hex=BLACK, material="nylon",
            ),
            Solid(
                shape="box",
                size_m=(width * 0.5, depth * 0.6, height * 0.4),
                transform=_t((width * 0.35, 0.0, 0.0)),
                color_hex=COPPER, material="copper",
            ),
        ],
        ports=[
            Port(
                id="wire_side", kind="power_in",
                transform=_t((-width / 2.0, 0.0, 0.0), (0.0, -math.pi / 2, 0.0)),
                designation=f"{spec['awg_max']}-{spec['awg_min']} AWG",
                parameters={"current_a": spec["current_a"]},
            ),
            Port(
                id="mate_side", kind="power_out",
                transform=_t((width / 2.0, 0.0, 0.0), (0.0, math.pi / 2, 0.0)),
                designation=spec["name"],
                parameters={"current_a": spec["current_a"]},
            ),
        ],
        parameters={
            "role": "passive",
            "designation": designation,
            "circuits": spec["circuits"],
            "rated_current_a": spec["current_a"],
            "rated_voltage_v": spec["voltage_v"],
            "accepts_awg_min": spec["awg_min"],
            "accepts_awg_max": spec["awg_max"],
            "keyed": spec["keyed"],
            "locking": spec["locking"],
            "evidence_status": "catalogue",
            "procurement": "standard",
            "electrical": {"role": "passive", "current_a": 0.0},
        },
    )


# ----------------------------------------------------------------- cells --- #
#
# Specific energy is the number that decides whether a legged robot runs for
# eight minutes or forty, and it was not representable at all.

CELL_CHEMISTRIES: dict[str, dict[str, Any]] = {
    "li_ion_21700_high_energy": {
        "name": "Li-ion 21700 high-energy cell",
        "chemistry": "li_ion_nmc",
        "nominal_v": 3.6, "min_v": 2.5, "max_v": 4.2,
        # Samsung INR21700-50E datasheet: 4.9 Ah at 0.2C, 69 g, 9.8 A
        # continuous = 2.0C. The 3.0C previously here would have let a design
        # draw 15 A from a cell rated for 9.8 A — a 53% overdraw, and the
        # unconservative direction on the one component that vents when abused.
        "capacity_ah": 4.9, "mass_kg": 0.069,
        "max_continuous_discharge_c": 2.0, "max_pulse_c": 4.0,
        "internal_resistance_ohm": 0.018,
        "cycles_to_80_percent": 500,
        "diameter_m": 0.0211, "length_m": 0.0700,
    },
    "li_ion_21700_high_power": {
        "name": "Li-ion 21700 high-power cell",
        "chemistry": "li_ion_nmc",
        "nominal_v": 3.6, "min_v": 2.5, "max_v": 4.2,
        # High-power 21700 class (Samsung 30T): 3.0 Ah, 35 A continuous
        # = 11.7C. 15C was above anything on the market.
        "capacity_ah": 3.0, "mass_kg": 0.069,
        "max_continuous_discharge_c": 11.0, "max_pulse_c": 20.0,
        "internal_resistance_ohm": 0.010,
        "cycles_to_80_percent": 800,
        "diameter_m": 0.0211, "length_m": 0.0700,
    },
    "lipo_pouch_5ah": {
        "name": "LiPo pouch cell, 5 Ah",
        "chemistry": "li_po",
        "nominal_v": 3.7, "min_v": 3.0, "max_v": 4.2,
        "capacity_ah": 5.0, "mass_kg": 0.095,
        "max_continuous_discharge_c": 25.0, "max_pulse_c": 50.0,
        "internal_resistance_ohm": 0.004,
        "cycles_to_80_percent": 300,
        "diameter_m": 0.0, "length_m": 0.0,
        "size_m": (0.105, 0.034, 0.017),
    },
    "lifepo4_26650": {
        "name": "LiFePO4 26650 cell",
        "chemistry": "lifepo4",
        "nominal_v": 3.2, "min_v": 2.5, "max_v": 3.65,
        "capacity_ah": 3.3, "mass_kg": 0.086,
        "max_continuous_discharge_c": 3.0, "max_pulse_c": 10.0,
        "internal_resistance_ohm": 0.012,
        "cycles_to_80_percent": 2000,
        "diameter_m": 0.0262, "length_m": 0.0654,
    },
}


def cell(
    designation: str = "li_ion_21700_high_energy", *, part_id: str | None = None
) -> CatalogPart:
    """One secondary cell, with the specific energy that sets your run time."""

    if designation not in CELL_CHEMISTRIES:
        raise ValueError(
            f"unknown cell {designation!r}; expected {sorted(CELL_CHEMISTRIES)}"
        )
    spec = CELL_CHEMISTRIES[designation]
    energy_wh = spec["nominal_v"] * spec["capacity_ah"]
    material = (
        "lithium-polymer cell" if spec["chemistry"] == "li_po" else "lithium-ion cell"
    )
    if spec.get("size_m"):
        solids = [
            Solid(
                shape="box", size_m=spec["size_m"], color_hex=SILVER, material=material
            )
        ]
    else:
        solids = [
            Solid(
                shape="cylinder",
                radius_m=spec["diameter_m"] / 2.0,
                height_m=spec["length_m"],
                color_hex=SILVER,
                material=material,
            )
        ]
    return CatalogPart(
        id=part_id or f"cell_{designation}",
        name=spec["name"],
        category="electrical",
        standard=spec["name"],
        material=material,
        mass_kg=spec["mass_kg"],
        solids=solids,
        ports=[
            Port(
                id="positive", kind="power_out",
                transform=_t((0.0, 0.0, spec["length_m"] / 2.0 or 0.01)),
                designation=f"+{spec['nominal_v']} V nominal",
                parameters={"current_a": spec["capacity_ah"] * spec["max_continuous_discharge_c"]},
            ),
            Port(
                id="negative", kind="power_in",
                transform=_t((0.0, 0.0, -(spec["length_m"] / 2.0 or 0.01)), (math.pi, 0.0, 0.0)),
                designation="-",
            ),
        ],
        parameters={
            "role": "source",
            "designation": designation,
            "chemistry": spec["chemistry"],
            "nominal_voltage_v": spec["nominal_v"],
            "minimum_voltage_v": spec["min_v"],
            "maximum_voltage_v": spec["max_v"],
            "capacity_ah": spec["capacity_ah"],
            "energy_wh": round(energy_wh, 3),
            "specific_energy_wh_per_kg": round(energy_wh / spec["mass_kg"], 1),
            "max_continuous_current_a": round(
                spec["capacity_ah"] * spec["max_continuous_discharge_c"], 2
            ),
            "max_pulse_current_a": round(
                spec["capacity_ah"] * spec["max_pulse_c"], 2
            ),
            "internal_resistance_ohm": spec["internal_resistance_ohm"],
            "cycles_to_80_percent": spec["cycles_to_80_percent"],
            "evidence_status": "catalogue",
            "procurement": "standard",
            "electrical": {
                "role": "source",
                # capacity_a is what analyse_electrical / power gates read.
                "capacity_a": round(
                    spec["capacity_ah"] * spec["max_continuous_discharge_c"], 2
                ),
                "voltage_v": spec["nominal_v"],
                "nominal_voltage_v": spec["nominal_v"],
            },
        },
    )


def pack_energy(
    designation: str = "li_ion_21700_high_energy",
    *,
    series: int = 12,
    parallel: int = 4,
) -> dict[str, Any]:
    """What a series/parallel arrangement of one cell delivers.

    Reports the pack's own mass separately from the cells', because the
    interconnects, BMS, holder and case of a real pack are 15-25% on top and a
    budget built from cell mass alone always comes out light.
    """

    if designation not in CELL_CHEMISTRIES:
        raise ValueError(f"unknown cell {designation!r}")
    if series < 1 or parallel < 1:
        raise ValueError("series and parallel counts must be at least one")
    spec = CELL_CHEMISTRIES[designation]
    count = series * parallel
    cell_mass = spec["mass_kg"] * count
    energy_wh = spec["nominal_v"] * spec["capacity_ah"] * count
    # 18% overhead for BMS, holders, busbars and case: the low end of what a
    # built pack actually costs in mass, so the figure does not flatter itself.
    overhead = 0.18
    return {
        "designation": designation,
        "series": series,
        "parallel": parallel,
        "cell_count": count,
        "nominal_voltage_v": round(spec["nominal_v"] * series, 2),
        "minimum_voltage_v": round(spec["min_v"] * series, 2),
        "maximum_voltage_v": round(spec["max_v"] * series, 2),
        "capacity_ah": round(spec["capacity_ah"] * parallel, 3),
        "energy_wh": round(energy_wh, 2),
        "max_continuous_current_a": round(
            spec["capacity_ah"] * spec["max_continuous_discharge_c"] * parallel, 2
        ),
        "internal_resistance_ohm": round(
            spec["internal_resistance_ohm"] * series / parallel, 5
        ),
        "cell_mass_kg": round(cell_mass, 4),
        "pack_mass_kg": round(cell_mass * (1.0 + overhead), 4),
        "pack_overhead_fraction": overhead,
        "specific_energy_wh_per_kg": round(energy_wh / (cell_mass * (1.0 + overhead)), 1),
        "overhead_note": (
            "pack mass includes an 18% allowance for BMS, holders, busbars and "
            "case; cell mass alone always under-reports a built pack"
        ),
        "evidence_status": "catalogue",
        "physical_validation": False,
    }


# --------------------------------------------------------------- summary --- #


def electronics_index() -> dict[str, Any]:
    """Everything in the electrical library, for palettes and agents."""

    return {
        "motor_drivers": {
            key: {
                "name": value["name"],
                "motor_kind": value["motor_kind"],
                "continuous_current_a": value["continuous_current_a"],
                "peak_current_a": value["peak_current_a"],
                "voltage_range_v": [value["voltage_min_v"], value["voltage_max_v"]],
                "bus": value["bus"],
                "closed_loop": value["closed_loop"],
            }
            for key, value in MOTOR_DRIVERS.items()
        },
        "encoders": {
            key: {
                "name": value["name"],
                "absolute": value["absolute"],
                "counts_per_rev": value["counts_per_rev"],
                "interface": value["interface"],
                "accuracy_deg": value["accuracy_deg"],
            }
            for key, value in ENCODERS.items()
        },
        "bus_controllers": {
            key: {
                "name": value["name"],
                "buses": list(value["buses"]),
                "devices_per_bus": value["devices_per_bus"],
                "realtime": value["realtime"],
            }
            for key, value in BUS_CONTROLLERS.items()
        },
        "connectors": {
            key: {
                "name": value["name"],
                "circuits": value["circuits"],
                "rated_current_a": value["current_a"],
            }
            for key, value in CONNECTORS.items()
        },
        "wire_gauges": {
            str(key): {
                "area_mm2": value["area_mm2"],
                "ampacity_a": value["ampacity_a"],
                "kg_per_m": value["kg_per_m"],
            }
            for key, value in WIRE_GAUGES.items()
        },
        "cells": {
            key: {
                "name": value["name"],
                "chemistry": value["chemistry"],
                "energy_wh": round(value["nominal_v"] * value["capacity_ah"], 2),
                "specific_energy_wh_per_kg": round(
                    value["nominal_v"] * value["capacity_ah"] / value["mass_kg"], 1
                ),
                "max_continuous_current_a": round(
                    value["capacity_ah"] * value["max_continuous_discharge_c"], 1
                ),
            }
            for key, value in CELL_CHEMISTRIES.items()
        },
        "builders": {
            "motor_driver": "place with add_part builder=motor_driver",
            "encoder": "place with add_part builder=encoder",
            "bus_controller": "place with add_part builder=bus_controller",
            "wire": "place with add_part builder=wire",
            "connector": (
                "envelope connector (electronics.connector); for harness "
                "pin maps prefer catalogue builder electrical_connector"
            ),
            "electrical_connector": (
                "harness-grade gendered connector with pin ports — use this "
                "for scaffold_harness / set_pin_map"
            ),
            "cell": "place with add_part builder=cell",
            "power_supply": "place with add_part builder=power_supply",
            "battery_pack": "place with add_part builder=battery_pack",
        },
        "authoring_tools": [
            "set_electrical_role",
            "set_bus_address",
            "set_io_map",
            "connect_net",
            "scaffold_harness",
            "set_pin_map",
            "set_homing",
            "set_duty_schedule",
            "set_converters",
            "bind_control_hdl",
            "check_electrical",
            "check_completeness",
            "check_io_maps",
            "check_control_hdl_binding",
            "evaluate_electronics",
            "write_electronics_package",
        ],
        "evidence_status": "catalogue",
        "scope": (
            "representative of currently purchasable parts, accurate enough to "
            "size a system; not a substitute for the datasheet of a chosen SKU. "
            "System electronics authoring only — not PCB schematic/Gerber."
        ),
    }


#: Sample arguments for builders whose default alone does not describe a part.
_SAMPLES: dict[str, dict[str, Any]] = {
    "wire": {"awg": 18, "length_m": 0.5},
}


def register_electronics_builders() -> None:
    """Install the electrical library into the live catalogue registry.

    Each builder also joins ``STANDARD_BUILDERS``: every part here is specified
    by a designation you can type into a distributor search, which is the
    obtainability path the catalogue requires. None is a grounded SKU and none
    claims to be — ``evidence_status`` stays ``catalogue`` throughout.
    """

    from . import catalogue as _catalogue

    builders = {
        "motor_driver": motor_driver,
        "encoder": encoder,
        "bus_controller": bus_controller,
        "wire": wire,
        "connector": connector,
        "cell": cell,
    }
    CATALOGUE.update(builders)
    _catalogue.STANDARD_BUILDERS = frozenset(
        _catalogue.STANDARD_BUILDERS | set(builders)
    )
    _catalogue.SAMPLE_ARGUMENTS.update(_SAMPLES)


register_electronics_builders()


__all__ = [
    "BUS_CONTROLLERS",
    "CELL_CHEMISTRIES",
    "CONNECTORS",
    "ENCODERS",
    "MOTOR_DRIVERS",
    "WIRE_GAUGES",
    "bus_controller",
    "cell",
    "connector",
    "electronics_index",
    "encoder",
    "motor_driver",
    "pack_energy",
    "register_electronics_builders",
    "wire",
]
