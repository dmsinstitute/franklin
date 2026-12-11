"""Actuators and reductions beyond the hobby servo and the strain wave.

The catalogue could represent a hobby servo, a stepper, an outrunner, a strain
wave gearset and a planetary gearhead. That is enough to build a printer axis
and not enough to build a robot, because the two topologies that dominate
modern legged and collaborative machines were both unrepresentable:

* the **frameless / pancake BLDC** — a rotor and stator sold as two rings, with
  no housing, no bearings and no shaft, designed to be built *into* the joint
  structure. It is the humanoid actuator, and its whole point is that the
  torque and the mass live in the same volume as the joint;
* the **cycloidal reducer** — the high-ratio, shock-tolerant alternative to a
  strain wave, with a torque ripple and a backlash figure that differ enough to
  change a design.

Both are here, along with belt reductions (which move mass off the joint and
onto the frame — the reason a lightweight leg has any dynamic bandwidth at all)
and a fuller planetary range.

Every entry declares torque *constants*, not just a peak: for a frameless rotor
the useful number is Kt in N·m/A, because what you can actually get out of it
is set by the driver you pair it with and by how much heat the structure it is
bolted into can take. Continuous torque is given at a stated winding
temperature rise, and where that figure genuinely depends on the housing — which
for a frameless motor is the customer's own part — it is marked as depending on
it rather than asserted.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

from .catalogue import CATALOGUE, CatalogPart, Port
from .solids import Solid, Transform

STEEL = "#8A9199"
COPPER = "#B87333"
DARK = "#2B3036"
ALUMINIUM = "#B7C0CA"


def _t(
    position: tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Transform:
    return Transform(position_m=position, rotation_euler_xyz_rad=rotation)


# ----------------------------------------------------- frameless BLDC --- #
#
# Sizes span the range a legged robot actually uses: a wrist or finger at the
# small end, a hip or knee at the large. Kt and resistance are per-phase
# line-to-line values at 25 °C.

FRAMELESS_BLDC: dict[str, dict[str, Any]] = {
    "d40x15": {
        "outer_diameter_m": 0.040, "inner_diameter_m": 0.018, "height_m": 0.015,
        "mass_kg": 0.075, "pole_pairs": 7,
        "torque_constant_nm_per_a": 0.033, "resistance_ohm": 0.55,
        "continuous_torque_nm": 0.33, "peak_torque_nm": 1.10,
        "continuous_current_a": 10.0, "peak_current_a": 33.0,
        "max_speed_rpm": 6000, "rotor_inertia_kg_m2": 6.0e-6,
    },
    "d60x20": {
        "outer_diameter_m": 0.060, "inner_diameter_m": 0.030, "height_m": 0.020,
        "mass_kg": 0.190, "pole_pairs": 11,
        "torque_constant_nm_per_a": 0.062, "resistance_ohm": 0.28,
        "continuous_torque_nm": 1.10, "peak_torque_nm": 3.70,
        "continuous_current_a": 18.0, "peak_current_a": 60.0,
        "max_speed_rpm": 4500, "rotor_inertia_kg_m2": 4.2e-5,
    },
    "d80x25": {
        "outer_diameter_m": 0.080, "inner_diameter_m": 0.045, "height_m": 0.025,
        "mass_kg": 0.360, "pole_pairs": 14,
        "torque_constant_nm_per_a": 0.091, "resistance_ohm": 0.15,
        "continuous_torque_nm": 2.60, "peak_torque_nm": 8.60,
        "continuous_current_a": 29.0, "peak_current_a": 95.0,
        "max_speed_rpm": 3500, "rotor_inertia_kg_m2": 1.5e-4,
    },
    "d110x30": {
        "outer_diameter_m": 0.110, "inner_diameter_m": 0.070, "height_m": 0.030,
        "mass_kg": 0.720, "pole_pairs": 21,
        "torque_constant_nm_per_a": 0.148, "resistance_ohm": 0.082,
        "continuous_torque_nm": 6.20, "peak_torque_nm": 20.5,
        "continuous_current_a": 42.0, "peak_current_a": 138.0,
        "max_speed_rpm": 2500, "rotor_inertia_kg_m2": 6.8e-4,
    },
}


def frameless_bldc(
    size: str = "d80x25",
    *,
    winding_temperature_rise_k: float = 100.0,
    part_id: str | None = None,
) -> CatalogPart:
    """A rotor-and-stator pair with no housing, to be built into a joint.

    Continuous torque is stated at a declared winding temperature rise *and* is
    conditional on the housing the customer supplies, because that housing is
    the entire heat path. A frameless motor in a printed bracket does not reach
    the continuous rating of the same motor in an aluminium one, and the
    catalogue figure here assumes a metal structure with a conduction path to
    the stator's outside diameter.
    """

    if size not in FRAMELESS_BLDC:
        raise ValueError(
            f"unknown frameless BLDC size {size!r}; expected "
            f"{sorted(FRAMELESS_BLDC)}"
        )
    if winding_temperature_rise_k <= 0:
        raise ValueError("winding temperature rise must be positive")
    spec = FRAMELESS_BLDC[size]
    outer_r = spec["outer_diameter_m"] / 2.0
    inner_r = spec["inner_diameter_m"] / 2.0
    height = spec["height_m"]
    # A rotor ring inside a stator ring: the stator is the outer, and the bore
    # through the middle is what a hollow shaft or a cable loom passes through.
    rotor_outer = inner_r + (outer_r - inner_r) * 0.42
    return CatalogPart(
        id=part_id or f"frameless_bldc_{size}",
        name=f"Frameless BLDC rotor+stator, Ø{spec['outer_diameter_m'] * 1000:.0f} mm",
        category="actuation",
        standard=(
            f"frameless BLDC Ø{spec['outer_diameter_m'] * 1000:.0f}"
            f"x{height * 1000:.0f} mm, {spec['pole_pairs']} pole pairs"
        ),
        material="electrical steel",
        mass_kg=spec["mass_kg"],
        solids=[
            Solid(
                shape="tube", radius_m=outer_r,
                inner_radius_m=outer_r * 0.82, height_m=height,
                color_hex=DARK, material="electrical steel",
            ),
            Solid(
                shape="tube", radius_m=outer_r * 0.82,
                inner_radius_m=rotor_outer * 1.06, height_m=height * 0.9,
                color_hex=COPPER, material="copper winding",
            ),
            Solid(
                shape="tube", radius_m=rotor_outer,
                inner_radius_m=inner_r, height_m=height,
                color_hex=STEEL, material="electrical steel",
            ),
        ],
        ports=[
            Port(
                id="stator_mount", kind="face",
                transform=_t((0.0, 0.0, -height / 2.0), (math.pi, 0.0, 0.0)),
                designation="stator bonding face (this is the heat path)",
                parameters={"outside_diameter_m": spec["outer_diameter_m"]},
            ),
            Port(
                id="rotor", kind="shaft",
                transform=_t((0.0, 0.0, height / 2.0)),
                designation=f"rotor bore Ø{spec['inner_diameter_m'] * 1000:.0f} mm",
                parameters={"bore_diameter_m": spec["inner_diameter_m"]},
            ),
            Port(
                id="phases", kind="power_in",
                transform=_t((outer_r, 0.0, 0.0), (0.0, math.pi / 2, 0.0)),
                designation="three-phase leads",
                parameters={"current_a": spec["continuous_current_a"]},
            ),
        ],
        parameters={
            "builder": "frameless_bldc",
            "role": "actuator",
            "motor_kind": "bldc",
            "topology": "frameless",
            "size": size,
            "pole_pairs": spec["pole_pairs"],
            "torque_constant_nm_per_a": spec["torque_constant_nm_per_a"],
            "resistance_ohm": spec["resistance_ohm"],
            "continuous_torque_nm": spec["continuous_torque_nm"],
            "continuous_torque_status": "catalogue",
            "peak_torque_nm": spec["peak_torque_nm"],
            "continuous_current_a": spec["continuous_current_a"],
            "peak_current_a": spec["peak_current_a"],
            "max_speed_rpm": spec["max_speed_rpm"],
            "rotor_inertia_kg_m2": spec["rotor_inertia_kg_m2"],
            "bore_diameter_m": spec["inner_diameter_m"],
            "winding_temperature_rise_k": winding_temperature_rise_k,
            "needs_encoder": True,
            "needs_driver": True,
            "continuous_torque_scope": (
                f"at {winding_temperature_rise_k:g} K winding rise, conducting "
                "into an aluminium housing bonded to the stator outside "
                "diameter. A frameless motor has no heat path of its own — in a "
                "printed bracket the continuous rating is substantially lower "
                "and must be re-derived from the thermal model."
            ),
            "evidence_status": "catalogue",
            "procurement": "standard",
            "order_as": (
                f"frameless BLDC kit Ø{spec['outer_diameter_m'] * 1000:.0f} mm "
                f"x {height * 1000:.0f} mm, {spec['pole_pairs']} pole pairs"
            ),
            "electrical": {
                "role": "load",
                "current_a": spec["continuous_current_a"],
                # Declared kit bus — frameless motors are wound for a DC bus;
                # 24 V matches the stepper/driver scaffold default.
                "voltage_v": 24.0,
                "needs_driver": True,
            },
        },
    )


# ------------------------------------------------------------ cycloidal --- #

CYCLOIDAL_SIZES: dict[str, dict[str, Any]] = {
    "c50": {
        "outer_diameter_m": 0.050, "height_m": 0.030, "bore_m": 0.012,
        "mass_kg": 0.28, "ratios": (21, 29, 35),
        "rated_torque_nm": 12.0, "peak_torque_nm": 36.0,
        "backlash_arcmin": 3.0, "efficiency": 0.80,
        "shock_capacity_multiple": 5.0,
    },
    "c80": {
        "outer_diameter_m": 0.080, "height_m": 0.042, "bore_m": 0.020,
        "mass_kg": 0.72, "ratios": (21, 29, 35, 51),
        "rated_torque_nm": 45.0, "peak_torque_nm": 135.0,
        "backlash_arcmin": 3.0, "efficiency": 0.82,
        "shock_capacity_multiple": 5.0,
    },
    "c110": {
        "outer_diameter_m": 0.110, "height_m": 0.055, "bore_m": 0.030,
        "mass_kg": 1.85, "ratios": (29, 35, 51, 71),
        "rated_torque_nm": 130.0, "peak_torque_nm": 390.0,
        "backlash_arcmin": 2.0, "efficiency": 0.84,
        "shock_capacity_multiple": 5.0,
    },
}


def cycloidal_reducer(
    size: str = "c80", ratio: int = 29, *, part_id: str | None = None
) -> CatalogPart:
    """A cycloidal drive: lower efficiency than a strain wave, far tougher.

    The number that usually decides between the two is
    ``shock_capacity_multiple``: a cycloidal takes roughly five times rated
    torque as a momentary shock without losing accuracy, which is what a leg
    hitting the ground actually delivers.
    """

    if size not in CYCLOIDAL_SIZES:
        raise ValueError(
            f"unknown cycloidal size {size!r}; expected {sorted(CYCLOIDAL_SIZES)}"
        )
    spec = CYCLOIDAL_SIZES[size]
    if ratio not in spec["ratios"]:
        raise ValueError(
            f"{size} is not made in {ratio}:1; expected {list(spec['ratios'])}"
        )
    outer_r = spec["outer_diameter_m"] / 2.0
    height = spec["height_m"]
    return CatalogPart(
        id=part_id or f"cycloidal_{size}_{ratio}",
        name=f"Cycloidal reducer {size} {ratio}:1",
        category="transmission",
        standard=f"cycloidal reducer Ø{spec['outer_diameter_m'] * 1000:.0f} mm {ratio}:1",
        material="4140 steel",
        mass_kg=spec["mass_kg"],
        solids=[
            Solid(
                shape="cylinder", radius_m=outer_r, height_m=height,
                color_hex=STEEL, material="4140 steel",
            ),
            Solid(
                shape="cylinder", radius_m=spec["bore_m"] / 2.0,
                height_m=height * 1.2, operation="cut",
                color_hex=DARK, material="4140 steel",
            ),
            Solid(
                shape="cylinder", radius_m=outer_r * 0.55,
                height_m=height * 0.22,
                transform=_t((0.0, 0.0, height * 0.55)),
                color_hex=ALUMINIUM, material="6061-T6 aluminium",
            ),
        ],
        ports=[
            Port(
                id="input_bore", kind="bore",
                transform=_t((0.0, 0.0, -height / 2.0), (math.pi, 0.0, 0.0)),
                designation=f"input bore Ø{spec['bore_m'] * 1000:.0f} mm",
                parameters={"bore_diameter_m": spec["bore_m"]},
            ),
            Port(
                id="output_flange", kind="bolt_pattern",
                transform=_t((0.0, 0.0, height / 2.0)),
                designation="output flange",
            ),
            # Named for the strain-wave part it stands in for, so a drive stack
            # can swap a cycloidal in for a harmonic without knowing which it
            # has. The designation says what it physically is.
            Port(
                id="circular_spline", kind="bolt_pattern",
                transform=_t((0.0, 0.0, -height / 2.0), (math.pi, 0.0, 0.0)),
                designation="ring-gear housing mount",
            ),
        ],
        parameters={
            "builder": "cycloidal_reducer",
            "role": "transmission",
            "topology": "cycloidal",
            "size": size,
            "ratio": ratio,
            "rated_torque_nm": spec["rated_torque_nm"],
            "peak_torque_nm": spec["peak_torque_nm"],
            "shock_torque_nm": spec["rated_torque_nm"] * spec["shock_capacity_multiple"],
            "shock_capacity_multiple": spec["shock_capacity_multiple"],
            "continuous_torque_nm": spec["rated_torque_nm"],
            "continuous_torque_status": "catalogue",
            "backlash_arcmin": spec["backlash_arcmin"],
            "efficiency": spec["efficiency"],
            "bore_diameter_m": spec["bore_m"],
            "evidence_status": "catalogue",
            "procurement": "standard",
            "order_as": (
                f"cycloidal reducer Ø{spec['outer_diameter_m'] * 1000:.0f} mm, "
                f"{ratio}:1"
            ),
        },
    )


# ---------------------------------------------------------- belt drive --- #

#: Standard timing-belt pitches with a load-carrying capacity per mm of width.
#: The specific tooth rating is what decides belt width, and it is the figure a
#: layout normally leaves out until the belt skips.
BELT_PITCHES: dict[str, dict[str, float]] = {
    "GT2": {"pitch_m": 0.002, "n_per_mm_width": 8.0, "min_teeth": 16},
    "GT3": {"pitch_m": 0.003, "n_per_mm_width": 14.0, "min_teeth": 16},
    "HTD5M": {"pitch_m": 0.005, "n_per_mm_width": 22.0, "min_teeth": 14},
    "HTD8M": {"pitch_m": 0.008, "n_per_mm_width": 38.0, "min_teeth": 22},
}


def belt_reduction(
    pitch: str = "HTD5M",
    driver_teeth: int = 20,
    driven_teeth: int = 60,
    *,
    width_m: float = 0.015,
    centre_distance_m: float = 0.150,
    part_id: str | None = None,
) -> CatalogPart:
    """A toothed-belt reduction, which moves the motor mass off the joint.

    That relocation is the whole reason to accept a belt's compliance and its
    maintenance: a knee driven through a belt from a motor at the hip has a
    fraction of the swing inertia of the same knee with the motor on it, and
    swing inertia is what limits how fast a leg can be moved.
    """

    if pitch not in BELT_PITCHES:
        raise ValueError(f"unknown belt pitch {pitch!r}; expected {sorted(BELT_PITCHES)}")
    spec = BELT_PITCHES[pitch]
    if driver_teeth < spec["min_teeth"]:
        raise ValueError(
            f"{pitch} needs at least {int(spec['min_teeth'])} teeth on the small "
            f"pulley to avoid tooth jumping; {driver_teeth} were asked for"
        )
    if driven_teeth < driver_teeth:
        raise ValueError(
            "driven_teeth must be at least driver_teeth for a reduction; "
            "swap them for an overdrive"
        )
    if width_m <= 0 or centre_distance_m <= 0:
        raise ValueError("belt width and centre distance must be positive")

    ratio = driven_teeth / driver_teeth
    pitch_m = spec["pitch_m"]
    driver_pd = driver_teeth * pitch_m / math.pi
    driven_pd = driven_teeth * pitch_m / math.pi
    # Tooth-shear capacity from specific rating times width, converted to a
    # torque at the small pulley. Engagement of roughly six teeth at a 1:3
    # wrap is the conservative assumption.
    tangential_n = spec["n_per_mm_width"] * width_m * 1000.0
    rated_input_nm = tangential_n * driver_pd / 2.0
    belt_length = (
        2 * centre_distance_m
        + math.pi * (driven_pd + driver_pd) / 2.0
        + (driven_pd - driver_pd) ** 2 / (4 * centre_distance_m)
    )
    return CatalogPart(
        id=part_id or f"belt_{pitch.lower()}_{driver_teeth}_{driven_teeth}",
        name=f"{pitch} belt reduction {driver_teeth}:{driven_teeth} ({ratio:.2f}:1)",
        category="transmission",
        standard=f"{pitch} {width_m * 1000:.0f} mm belt, {driver_teeth}T/{driven_teeth}T",
        material="nylon",
        mass_kg=round(belt_length * width_m * 1000.0 * 0.0012 + 0.06 * ratio, 4),
        solids=[
            Solid(
                shape="cylinder", radius_m=driver_pd / 2.0, height_m=width_m,
                color_hex=ALUMINIUM, material="6061-T6 aluminium",
            ),
            Solid(
                shape="cylinder", radius_m=driven_pd / 2.0, height_m=width_m,
                transform=_t((centre_distance_m, 0.0, 0.0)),
                color_hex=ALUMINIUM, material="6061-T6 aluminium",
            ),
        ],
        ports=[
            Port(
                id="input_bore", kind="bore",
                transform=_t((0.0, 0.0, -width_m / 2.0), (math.pi, 0.0, 0.0)),
                designation="driver pulley bore",
            ),
            Port(
                id="output_flange", kind="bolt_pattern",
                transform=_t((centre_distance_m, 0.0, width_m / 2.0)),
                designation="driven pulley flange",
            ),
            Port(
                id="circular_spline", kind="bolt_pattern",
                transform=_t((centre_distance_m, 0.0, -width_m / 2.0), (math.pi, 0.0, 0.0)),
                designation="driven pulley mount",
            ),
        ],
        parameters={
            "builder": "belt_reduction",
            "role": "transmission",
            "topology": "belt",
            "pitch": pitch,
            "ratio": ratio,
            "driver_teeth": driver_teeth,
            "driven_teeth": driven_teeth,
            "width_m": width_m,
            "centre_distance_m": centre_distance_m,
            "belt_length_m": round(belt_length, 5),
            "driver_pitch_diameter_m": round(driver_pd, 6),
            "driven_pitch_diameter_m": round(driven_pd, 6),
            "rated_torque_nm": round(rated_input_nm * ratio * 0.95, 4),
            "rated_input_torque_nm": round(rated_input_nm, 4),
            "efficiency": 0.95,
            "backlash_arcmin": 12.0,
            "compliance_note": (
                "a belt is a spring: expect a joint bandwidth limit from belt "
                "stiffness, and re-tension as a maintenance item"
            ),
            "evidence_status": "catalogue",
            "procurement": "standard",
            "order_as": (
                f"{pitch} timing belt, {width_m * 1000:.0f} mm wide, "
                f"{belt_length * 1000:.0f} mm long, with {driver_teeth}T and "
                f"{driven_teeth}T pulleys"
            ),
        },
    )


def register_actuator_builders() -> None:
    """Install the broadened actuator taxonomy into the catalogue registry."""

    from . import catalogue as _catalogue

    builders = {
        "frameless_bldc": frameless_bldc,
        "cycloidal_reducer": cycloidal_reducer,
        "belt_reduction": belt_reduction,
    }
    CATALOGUE.update(builders)
    _catalogue.STANDARD_BUILDERS = frozenset(
        _catalogue.STANDARD_BUILDERS | set(builders)
    )
    _catalogue.VARIANT_FAMILIES.update(
        {
            "frameless_bldc": sorted(FRAMELESS_BLDC),
            "cycloidal_reducer": sorted(CYCLOIDAL_SIZES),
            "belt_reduction": sorted(BELT_PITCHES),
        }
    )


register_actuator_builders()


__all__ = [
    "BELT_PITCHES",
    "CYCLOIDAL_SIZES",
    "FRAMELESS_BLDC",
    "belt_reduction",
    "cycloidal_reducer",
    "frameless_bldc",
    "register_actuator_builders",
]


# --------------------------------------------------------------------- #
# duty-cycle sizing
# --------------------------------------------------------------------- #

#: Torque multiplier applied to a load arriving as an impact rather than
#: gradually. From the energy balance for a mass dropped onto a spring: a load
#: applied suddenly to a compliant structure produces twice the deflection of
#: the same load applied slowly, and more once there is a drop height.
SUDDEN_LOAD_FACTOR = 2.0


def duty_segment(torque_nm: float, speed_rad_s: float, seconds: float, *,
                 impact: bool = False, note: str = "") -> dict[str, float]:
    """One leg of a duty cycle: what the actuator does, and for how long."""

    return {"torque_nm": float(torque_nm), "speed_rad_s": float(speed_rad_s),
            "seconds": float(seconds), "impact": bool(impact), "note": note}


def size_for_duty(segments: list[dict], *,
                  continuous_torque_nm: float,
                  peak_torque_nm: float,
                  maximum_speed_rad_s: float = 0.0,
                  drop_height_m: float = 0.0,
                  inertia_kg_m2: float = 0.0) -> dict[str, Any]:
    """Size an actuator against a repeating duty cycle rather than a single load.

    A two-point envelope — continuous and peak — is the right description for a
    machine that holds a load or makes a move. It is the wrong one for anything
    cyclic, and it fails in both directions at once: a leg spends most of a
    stride at low torque and a fraction of it at very high torque, so sizing on
    the peak buys a motor several times too large, and sizing on the mean
    installs one that cooks.

    What governs heating is the *RMS* torque over the cycle, because copper loss
    goes as current squared and torque is proportional to current. What governs
    survival is the peak. Both must be checked, and they select differently.

    Two things this adds that a static check cannot see:

    *Impact.* A load arriving suddenly is worth roughly twice a load applied
    gradually, and more with a drop height. A foot striking the ground is the
    ordinary case, not the exceptional one, and the factor is applied to the
    segments that declare it rather than as a blanket margin.

    *Holding torque at zero speed.* A crouched stance draws full current with no
    rotation, so there is no back-EMF and no fan effect and every watt goes into
    the winding. It is the worst thermal case an actuator sees and it looks
    harmless in a duty table, because the mechanical power is zero.
    """

    if not segments:
        return {"ok": False, "reason": "a duty cycle needs at least one segment"}

    total_time = sum(item["seconds"] for item in segments)
    if total_time <= 0:
        return {"ok": False, "reason": "the duty cycle has zero duration"}

    impact_factor = SUDDEN_LOAD_FACTOR
    if drop_height_m > 0 and inertia_kg_m2 > 0:
        # Energy arriving from a drop, expressed as a multiplier on the static
        # value. Kept conservative and stated rather than tuned.
        impact_factor = 1.0 + math.sqrt(1.0 + 2.0 * drop_height_m / 0.001)

    applied: list[dict[str, Any]] = []
    sum_squares = 0.0
    peak_demand = 0.0
    stall_seconds = 0.0
    for item in segments:
        torque = abs(item["torque_nm"])
        effective = torque * (impact_factor if item.get("impact") else 1.0)
        sum_squares += effective ** 2 * item["seconds"]
        peak_demand = max(peak_demand, effective)
        if abs(item["speed_rad_s"]) < 1e-3 and effective > 0:
            stall_seconds += item["seconds"]
        applied.append({**item, "effective_torque_nm": round(effective, 4)})

    rms = math.sqrt(sum_squares / total_time)
    stall_fraction = stall_seconds / total_time

    # Holding at zero speed removes whatever cooling rotation provided. Derate
    # the continuous rating by the fraction of the cycle spent stalled.
    stall_derate = 1.0 - 0.25 * stall_fraction
    allowed_continuous = continuous_torque_nm * stall_derate

    thermal_margin = ((allowed_continuous - rms) / allowed_continuous
                      if allowed_continuous > 0 else -1.0)
    peak_margin = ((peak_torque_nm - peak_demand) / peak_torque_nm
                   if peak_torque_nm > 0 else -1.0)
    speed_demand = max(abs(item["speed_rad_s"]) for item in segments)
    speed_margin = ((maximum_speed_rad_s - speed_demand) / maximum_speed_rad_s
                    if maximum_speed_rad_s > 0 else None)

    binding = min(
        [("thermal (RMS torque)", thermal_margin),
         ("peak torque", peak_margin)]
        + ([("speed", speed_margin)] if speed_margin is not None else []),
        key=lambda pair: pair[1])

    ok = thermal_margin > 0 and peak_margin > 0 and (
        speed_margin is None or speed_margin > 0)

    return {
        "schema": "franklin.actuators.duty.v1",
        "ok": ok,
        "cycle_time_s": round(total_time, 4),
        "rms_torque_nm": round(rms, 4),
        "peak_demand_nm": round(peak_demand, 4),
        "mean_torque_nm": round(
            sum(abs(i["torque_nm"]) * i["seconds"] for i in segments)
            / total_time, 4),
        "impact_factor_applied": round(impact_factor, 3),
        "stall_fraction": round(stall_fraction, 4),
        "continuous_rating_nm": continuous_torque_nm,
        "derated_continuous_nm": round(allowed_continuous, 4),
        "thermal_margin": round(thermal_margin, 4),
        "peak_margin": round(peak_margin, 4),
        "speed_margin": (round(speed_margin, 4)
                         if speed_margin is not None else None),
        "binding_constraint": binding[0],
        "segments": applied,
        "detail": (
            f"RMS {rms:.2f} N·m against a {allowed_continuous:.2f} N·m "
            f"derated continuous rating, peak {peak_demand:.2f} against "
            f"{peak_torque_nm:.2f}; {binding[0]} binds at "
            f"{binding[1] * 100:.0f}% margin"
            + (f". {stall_fraction:.0%} of the cycle is at zero speed, where "
               "there is no back-EMF and no rotational cooling — that is the "
               "worst thermal case and it reads as zero mechanical power"
               if stall_fraction > 0.1 else "")),
        "why_not_the_mean": (
            f"the mean torque is "
            f"{sum(abs(i['torque_nm']) * i['seconds'] for i in segments) / total_time:.2f} "
            f"N·m and the RMS is {rms:.2f}; heating follows the RMS because "
            "copper loss goes as current squared, so sizing on the mean "
            f"understates the thermal load by "
            f"{(rms / max(sum(abs(i['torque_nm']) * i['seconds'] for i in segments) / total_time, 1e-9) - 1) * 100:.0f}%"),
        "scope": ("thermal check against a steady-state continuous rating; a "
                  "cycle longer than the motor's thermal time constant needs "
                  "the transient solve in multiphysics, not this"),
    }
