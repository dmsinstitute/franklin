"""What an actuator can really do: envelope, regeneration, transparency, springs.

The catalogue knows a motor's torque constant and winding resistance. On their
own those are trivia. Put them together with the bus voltage and the driver's
current limit and they become the four numbers that decide whether a joint
works, none of which Franklin could state:

**The torque-speed envelope.** A motor does not have "a" torque. It has a
torque at every speed, bounded below the corner by the driver's current limit
and above it by back-EMF running out of voltage headroom: ``τ = Kt(V − Ktω)/R``.
A joint sized on stall torque and asked to move fast finds this out on the
bench.

**Regeneration.** A knee lowering a body is a generator. That power goes
somewhere — into the pack, into a brake resistor, or into the bus capacitors,
where it raises the rail until something fails. A humanoid does substantial
negative work every step and the energy is not small.

**Transparency.** Reflected inertia is ``J_rotor·N²``, so a 100:1 reduction on a
150 g·cm² rotor puts 1.5 kg·m² at the joint — vastly more than the limb itself.
That, not gear strength, is why high-ratio joints shatter on impact, and it is
the entire argument for direct-drive and quasi-direct-drive legs. Back-driving
efficiency follows ``η_back = 2 − 1/η_fwd``, which goes to zero at 50% forward
efficiency: below that the joint cannot be back-driven at all, at any torque.

**Series elasticity.** A spring between motor and load trades bandwidth for
force fidelity and impact survival. ``ω_n = √(k/J)`` is the bandwidth it costs;
``k·Δθ`` is the torque resolution it buys; and during an impact it decouples the
reflected inertia, which is what it is really for.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

from pydantic import BaseModel, ConfigDict

#: Efficiency below which a reduction cannot be back-driven at all. Comes out of
#: ``eta_back = 2 - 1/eta_fwd`` reaching zero, not from a rule of thumb.
NON_BACKDRIVABLE_EFFICIENCY = 0.5

#: Typical forward efficiencies. Real values move with load, speed, temperature
#: and run-in, so these size a joint rather than certify one.
REDUCTION_EFFICIENCY: dict[str, float] = {
    "direct_drive": 1.00,
    "belt": 0.95,
    "planetary_single": 0.90,
    "planetary_double": 0.81,
    "cycloidal": 0.82,
    "strain_wave": 0.75,
    "worm": 0.45,
}


class OperatingPoint(BaseModel):
    """One point on the torque-speed envelope."""

    model_config = ConfigDict(extra="forbid")

    speed_rad_s: float
    #: Torque available at this speed, N·m at the motor shaft.
    torque_nm: float
    current_a: float
    #: Which limit is binding here.
    limited_by: str


def torque_speed_envelope(
    *,
    torque_constant_nm_per_a: float,
    resistance_ohm: float,
    bus_voltage_v: float,
    current_limit_a: float,
    continuous_current_a: float | None = None,
    points: int = 24,
) -> dict[str, Any]:
    """The envelope a motor and its driver actually have, at this bus voltage.

    Below the corner speed the driver's current limit binds and torque is flat.
    Above it, back-EMF has eaten the voltage headroom and torque falls linearly
    to zero at no-load speed. Both branches come from the same equation.
    """

    for value, name in (
        (torque_constant_nm_per_a, "torque_constant_nm_per_a"),
        (resistance_ohm, "resistance_ohm"),
        (bus_voltage_v, "bus_voltage_v"),
        (current_limit_a, "current_limit_a"),
    ):
        if value <= 0 or not math.isfinite(value):
            raise ValueError(f"{name} must be positive and finite")

    constant = torque_constant_nm_per_a
    # In SI the back-EMF constant equals the torque constant, so one number
    # sets both the torque per amp and the volts per rad/s.
    no_load_speed = bus_voltage_v / constant
    corner_speed = (bus_voltage_v - current_limit_a * resistance_ohm) / constant
    corner_speed = max(corner_speed, 0.0)

    envelope: list[OperatingPoint] = []
    for index in range(points + 1):
        speed = no_load_speed * index / points
        voltage_limited = (
            constant * (bus_voltage_v - constant * speed) / resistance_ohm
        )
        current_limited = constant * current_limit_a
        torque = max(min(voltage_limited, current_limited), 0.0)
        envelope.append(
            OperatingPoint(
                speed_rad_s=round(speed, 5),
                torque_nm=round(torque, 5),
                current_a=round(torque / constant, 4),
                limited_by=(
                    "driver_current" if voltage_limited > current_limited else "bus_voltage"
                ),
            )
        )

    continuous = (
        constant * continuous_current_a if continuous_current_a else None
    )
    peak_power = max(
        item.torque_nm * item.speed_rad_s for item in envelope
    )
    return {
        "schema": "franklin.torque_speed.v1",
        "bus_voltage_v": bus_voltage_v,
        "torque_constant_nm_per_a": constant,
        "resistance_ohm": resistance_ohm,
        "current_limit_a": current_limit_a,
        "stall_torque_nm": round(constant * current_limit_a, 5),
        "no_load_speed_rad_s": round(no_load_speed, 4),
        "no_load_speed_rpm": round(no_load_speed * 60.0 / (2 * math.pi), 1),
        "corner_speed_rad_s": round(corner_speed, 4),
        "corner_speed_rpm": round(corner_speed * 60.0 / (2 * math.pi), 1),
        "continuous_torque_nm": None if continuous is None else round(continuous, 5),
        "peak_mechanical_power_w": round(peak_power, 2),
        "envelope": [item.model_dump(mode="json") for item in envelope],
        "note": (
            "torque is flat at the driver's current limit up to the corner "
            "speed, then falls as back-EMF eats the voltage headroom. A joint "
            "sized on stall torque has not been sized for the speed it runs at."
        ),
        "not_included": [
            "field weakening, which extends speed at the cost of torque",
            "inductance and commutation losses",
            "temperature: resistance rises about 0.39% per kelvin, shrinking "
            "the envelope as the motor warms",
        ],
        "fidelity": "estimated",
        "physical_validation": False,
    }


@gated("actuator_physics.check_operating_point")
def check_operating_point(
    envelope: dict[str, Any], torque_nm: float, speed_rad_s: float
) -> dict[str, Any]:
    """Whether a demanded torque and speed sit inside the envelope."""

    constant = envelope["torque_constant_nm_per_a"]
    resistance = envelope["resistance_ohm"]
    bus = envelope["bus_voltage_v"]
    limit = envelope["current_limit_a"]

    voltage_limited = constant * (bus - constant * abs(speed_rad_s)) / resistance
    available = max(min(voltage_limited, constant * limit), 0.0)
    feasible = abs(torque_nm) <= available + 1e-9
    required_bus = abs(torque_nm) * resistance / constant + constant * abs(speed_rad_s)
    return {
        "torque_nm": torque_nm,
        "speed_rad_s": speed_rad_s,
        "available_torque_nm": round(available, 5),
        "feasible": feasible,
        "utilisation": round(abs(torque_nm) / available, 4) if available > 0 else None,
        "limited_by": (
            "driver_current" if voltage_limited > constant * limit else "bus_voltage"
        ),
        "required_bus_voltage_v": round(required_bus, 3),
        "detail": (
            f"{abs(torque_nm):.2f} N·m at {speed_rad_s:.1f} rad/s needs "
            f"{required_bus:.1f} V; the bus is {bus:.1f} V"
            if not feasible
            else f"inside the envelope: {available:.2f} N·m available"
        ),
    }


def regeneration(
    *,
    joint_torque_nm: list[float],
    joint_speed_rad_s: list[float],
    timestep_s: float,
    drivetrain_efficiency: float = 0.85,
    pack_voltage_v: float = 43.2,
    pack_capacity_ah: float = 20.0,
    pack_max_charge_c: float = 0.7,
) -> dict[str, Any]:
    """Where the energy goes when a joint does negative work.

    A knee lowering a mass is a generator, and the power has to be absorbed. If
    the pack cannot take the charge current, the bus rises until the driver
    faults or something breaks — so this reports what a brake resistor would
    have to dissipate rather than assuming the problem away.
    """

    if len(joint_torque_nm) != len(joint_speed_rad_s):
        raise ValueError("torque and speed histories must be the same length")
    if timestep_s <= 0:
        raise ValueError("timestep must be positive")

    motoring = 0.0
    regenerating = 0.0
    peak_regen_w = 0.0
    for torque, speed in zip(joint_torque_nm, joint_speed_rad_s, strict=True):
        power = torque * speed
        if power >= 0:
            # Motoring: losses make the electrical draw larger than the
            # mechanical output.
            motoring += power / drivetrain_efficiency * timestep_s
        else:
            # Regenerating: losses make the electrical return smaller than the
            # mechanical input. The asymmetry is why a duty cycle never breaks
            # even.
            recovered = -power * drivetrain_efficiency
            regenerating += recovered * timestep_s
            peak_regen_w = max(peak_regen_w, recovered)

    charge_limit_a = pack_capacity_ah * pack_max_charge_c
    peak_charge_a = peak_regen_w / max(pack_voltage_v, 1e-6)
    absorbed = peak_charge_a <= charge_limit_a
    net = motoring - regenerating
    return {
        "schema": "franklin.regeneration.v1",
        "motoring_energy_j": round(motoring, 4),
        "regenerated_energy_j": round(regenerating, 4),
        "net_energy_j": round(net, 4),
        "regeneration_fraction": (
            round(regenerating / motoring, 4) if motoring > 0 else None
        ),
        "peak_regeneration_w": round(peak_regen_w, 3),
        "peak_charge_current_a": round(peak_charge_a, 3),
        "pack_charge_limit_a": round(charge_limit_a, 3),
        "pack_can_absorb": absorbed,
        "brake_resistor_required": not absorbed,
        "brake_resistor_w": (
            0.0
            if absorbed
            else round((peak_charge_a - charge_limit_a) * pack_voltage_v, 2)
        ),
        "brake_resistor_ohm": (
            None
            if absorbed
            else round(pack_voltage_v**2 / max(peak_regen_w, 1e-6), 3)
        ),
        "drivetrain_efficiency": drivetrain_efficiency,
        "detail": (
            f"recovers {regenerating:.1f} J of the {motoring:.1f} J spent"
            + (
                ""
                if absorbed
                else f"; the {peak_charge_a:.1f} A peak exceeds the pack's "
                f"{charge_limit_a:.1f} A charge limit, so a brake resistor is "
                "needed or the bus voltage will climb"
            )
        ),
        "not_included": [
            "bus capacitance, which absorbs short transients before the pack does",
            "cell temperature, which lowers the charge limit when cold — a cold "
            "pack may accept no charge at all",
            "driver over-voltage trip thresholds",
        ],
        "fidelity": "estimated",
        "physical_validation": False,
    }


def transparency(
    *,
    rotor_inertia_kg_m2: float,
    ratio: float,
    forward_efficiency: float,
    link_inertia_kg_m2: float | None = None,
    friction_nm: float = 0.0,
    topology: str = "",
) -> dict[str, Any]:
    """Reflected inertia and back-drivability — the proprioceptive question.

    ``J_reflected = J_rotor · N²`` is the term that dominates a legged robot's
    impact behaviour, and it grows as the *square* of the ratio while torque
    grows only linearly. That trade is the whole direct-drive argument, and it
    was not expressible.
    """

    if ratio <= 0 or rotor_inertia_kg_m2 < 0:
        raise ValueError("ratio must be positive and inertia non-negative")
    if not 0 < forward_efficiency <= 1.0:
        raise ValueError("forward efficiency is a fraction above zero")

    reflected = rotor_inertia_kg_m2 * ratio**2
    # Back-driving efficiency from the standard relation; it reaches zero at
    # 50% forward efficiency, below which the reduction self-locks.
    back_efficiency = 2.0 - 1.0 / forward_efficiency
    backdrivable = back_efficiency > 0.0
    breakaway = friction_nm * ratio / max(back_efficiency, 1e-9) if backdrivable else None

    dominance = (
        reflected / link_inertia_kg_m2 if link_inertia_kg_m2 else None
    )
    return {
        "schema": "franklin.transparency.v1",
        "topology": topology,
        "ratio": ratio,
        "rotor_inertia_kg_m2": rotor_inertia_kg_m2,
        "reflected_inertia_kg_m2": round(reflected, 8),
        "link_inertia_kg_m2": link_inertia_kg_m2,
        "inertia_dominance": None if dominance is None else round(dominance, 3),
        "forward_efficiency": forward_efficiency,
        "back_driving_efficiency": round(max(back_efficiency, 0.0), 4),
        "backdrivable": backdrivable,
        "breakaway_torque_nm": (
            None if breakaway is None else round(breakaway, 4)
        ),
        "detail": (
            (
                f"{reflected:.4g} kg·m² reflected at the joint from a "
                f"{ratio:g}:1 reduction"
                + (
                    f", {dominance:.1f}x the limb's own inertia — the joint's "
                    "apparent mass is the motor, not the leg"
                    if dominance and dominance > 1
                    else ""
                )
            )
            if backdrivable
            else (
                f"not back-drivable: {forward_efficiency:.0%} forward efficiency "
                "self-locks, so the joint cannot yield to an external force at "
                "any torque. Safe for holding a load, unusable for force control "
                "or impact absorption."
            )
        ),
        "note": (
            "reflected inertia grows as the square of the ratio while torque "
            "grows linearly; that asymmetry is the argument for direct and "
            "quasi-direct drive in legged machines"
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }


class SeriesElasticSpec(BaseModel):
    """A compliant element between the actuator and the load."""

    model_config = ConfigDict(extra="forbid")

    id: str
    #: Torsional stiffness at the joint, N·m/rad.
    stiffness_nm_per_rad: float
    #: Deflection the spring can take before it bottoms out, radians.
    travel_rad: float = 0.35
    #: Resolution of the encoder that reads the deflection, radians.
    deflection_resolution_rad: float = 2 * math.pi / 16384
    damping_nms_per_rad: float = 0.0


def series_elasticity(
    spec: SeriesElasticSpec | dict[str, Any],
    *,
    link_inertia_kg_m2: float,
    reflected_inertia_kg_m2: float,
    peak_torque_nm: float,
) -> dict[str, Any]:
    """What a series spring costs in bandwidth and buys in force fidelity.

    The spring is the plant's dominant pole: ``ω_n = √(k/J)`` caps the closed
    loop no matter how good the controller is. In exchange, deflection becomes
    a torque measurement with a resolution of ``k·Δθ``, and during an impact
    the spring decouples the reflected inertia — which is what it is actually
    there for on a leg.
    """

    resolved = (
        spec if isinstance(spec, SeriesElasticSpec)
        else SeriesElasticSpec.model_validate(spec)
    )
    stiffness = resolved.stiffness_nm_per_rad
    if stiffness <= 0 or link_inertia_kg_m2 <= 0:
        raise ValueError("stiffness and link inertia must be positive")

    natural = math.sqrt(stiffness / link_inertia_kg_m2)
    # The actuator side sees the spring against the reflected inertia, and that
    # is the resonance the controller has to stay under.
    actuator_natural = (
        math.sqrt(stiffness / reflected_inertia_kg_m2)
        if reflected_inertia_kg_m2 > 0
        else float("inf")
    )
    torque_resolution = stiffness * resolved.deflection_resolution_rad
    deflection_at_peak = peak_torque_nm / stiffness
    bottoms_out = deflection_at_peak > resolved.travel_rad
    stored = 0.5 * stiffness * min(deflection_at_peak, resolved.travel_rad) ** 2

    return {
        "schema": "franklin.series_elastic.v1",
        "id": resolved.id,
        "stiffness_nm_per_rad": stiffness,
        "load_natural_frequency_hz": round(natural / (2 * math.pi), 3),
        "actuator_natural_frequency_hz": (
            None
            if math.isinf(actuator_natural)
            else round(actuator_natural / (2 * math.pi), 3)
        ),
        "control_bandwidth_limit_hz": round(natural / (2 * math.pi) / 3.0, 3),
        "torque_resolution_nm": round(torque_resolution, 5),
        "deflection_at_peak_rad": round(deflection_at_peak, 5),
        "deflection_at_peak_deg": round(math.degrees(deflection_at_peak), 3),
        "travel_rad": resolved.travel_rad,
        "bottoms_out": bottoms_out,
        "stored_energy_j": round(stored, 4),
        "ok": not bottoms_out,
        "detail": (
            f"the spring resonates at {natural / (2 * math.pi):.1f} Hz against "
            f"the link, capping useful control bandwidth near "
            f"{natural / (2 * math.pi) / 3.0:.1f} Hz, and reads torque to "
            f"{torque_resolution:.3f} N·m"
            + (
                f". At peak torque it deflects {math.degrees(deflection_at_peak):.1f}° "
                f"and bottoms out at {math.degrees(resolved.travel_rad):.1f}° — "
                "past that the spring is a solid link and the impact goes "
                "straight into the gearbox."
                if bottoms_out
                else ""
            )
        ),
        "not_included": [
            "spring fatigue, which is the usual failure of a series element",
            "hysteresis and set in the spring material",
            "the extra mass and length the spring adds to the limb",
        ],
        "fidelity": "estimated",
        "physical_validation": False,
    }


@gated("actuator_physics.analyse_actuator")
def analyse_actuator(
    part: Any,
    *,
    bus_voltage_v: float,
    current_limit_a: float,
    ratio: float = 1.0,
    reduction: str = "direct_drive",
    link_inertia_kg_m2: float | None = None,
) -> dict[str, Any]:
    """Envelope and transparency for a placed actuator, from what it declares."""

    parameters = getattr(part, "parameters", {}) or {}
    constant = parameters.get("torque_constant_nm_per_a")
    resistance = parameters.get("resistance_ohm")
    if not constant or not resistance:
        return {
            "ok": False,
            "status": "missing",
            "detail": (
                f"{getattr(part, 'name', 'this actuator')} declares no torque "
                "constant or winding resistance, so no envelope can be derived. "
                "Nothing here will invent one."
            ),
        }
    efficiency = REDUCTION_EFFICIENCY.get(reduction)
    if efficiency is None:
        raise ValueError(
            f"unknown reduction {reduction!r}; expected "
            f"{sorted(REDUCTION_EFFICIENCY)}"
        )

    envelope = torque_speed_envelope(
        torque_constant_nm_per_a=float(constant),
        resistance_ohm=float(resistance),
        bus_voltage_v=bus_voltage_v,
        current_limit_a=current_limit_a,
        continuous_current_a=parameters.get("continuous_current_a"),
    )
    trans = transparency(
        rotor_inertia_kg_m2=float(parameters.get("rotor_inertia_kg_m2") or 0.0),
        ratio=ratio,
        forward_efficiency=efficiency,
        link_inertia_kg_m2=link_inertia_kg_m2,
        friction_nm=float(parameters.get("friction_nm") or 0.0),
        topology=reduction,
    )
    payload = {
        "schema": "franklin.actuator_physics.v1",
        "ok": True,
        "part_id": getattr(part, "id", ""),
        "reduction": reduction,
        "ratio": ratio,
        "joint_stall_torque_nm": round(
            envelope["stall_torque_nm"] * ratio * efficiency, 4
        ),
        "joint_no_load_speed_rad_s": round(
            envelope["no_load_speed_rad_s"] / ratio, 4
        ),
        "envelope": envelope,
        "transparency": trans,
        "fidelity": "estimated",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


__all__ = [
    "NON_BACKDRIVABLE_EFFICIENCY",
    "REDUCTION_EFFICIENCY",
    "OperatingPoint",
    "SeriesElasticSpec",
    "analyse_actuator",
    "check_operating_point",
    "regeneration",
    "series_elasticity",
    "torque_speed_envelope",
    "transparency",
]
