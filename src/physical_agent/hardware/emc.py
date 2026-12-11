"""Electromagnetic compatibility: emission, coupling, and separation.

A multirotor puts a 260 A switched bus, four PWM inverters, a GNSS receiver
listening at −130 dBm, and a telemetry radio inside the same airframe, and
Franklin had nothing to say about any of it. The failure mode is specific and
common: the machine flies, and the GNSS never gets a fix, or the compass reads
the current instead of the field.

Everything here is a closed-form screen against published relations. That is
what EMC prediction is at design stage — nobody solves Maxwell's equations to
decide where a wire goes — and the numbers are order-of-magnitude, which is
enough because the failures are order-of-magnitude too.

**Radiated emission** from a current loop, at a distance, in free space. The
loop area is the design variable and the one people get wrong: a supply and
return separated by 40 mm over 300 mm radiates a hundred times more than the
same pair twisted.

**Crosstalk** between parallel conductors, capacitive and inductive. Sets how
far a signal run must stay from a power run and for how long they may share a
route.

**Shielding** effectiveness of a conductive enclosure, by absorption and
reflection, with the aperture penalty that usually dominates: a shield with a
slot is a slot antenna.

**Magnetic interference** at a magnetometer from a nearby DC conductor — the
compass problem, which is the one that actually grounds multirotors.

What this is not: a solver. There is no method of moments, no FDTD, no
resonance search, and no substitute for a chamber. Every function reports what
would settle it.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

from pydantic import BaseModel, ConfigDict

#: Free-space impedance, ohms.
FREE_SPACE_IMPEDANCE = 376.73

#: Permeability of free space, H/m.
MU_0 = 4.0e-7 * math.pi

#: Speed of light, m/s.
C = 2.99792458e8

#: Conductivity relative to copper, and relative permeability, for shields.
SHIELD_MATERIALS: dict[str, tuple[float, float]] = {
    "copper": (1.00, 1.0),
    "aluminium": (0.61, 1.0),
    "steel": (0.10, 300.0),
    "mu_metal": (0.03, 20000.0),
    "nickel_plated_abs": (0.001, 1.0),
}

#: Radiated-emission limits, dBµV/m at 3 m, quasi-peak, 30–230 MHz.
#: The class matters: B is the domestic limit and is 10 dB tighter.
EMISSION_LIMITS_DBUV_M: dict[str, float] = {
    "cispr_class_a_3m": 50.0,
    "cispr_class_b_3m": 40.0,
}


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _to_dbuv_m(volts_per_metre: float) -> float:
    return 20.0 * math.log10(max(volts_per_metre, 1e-18) / 1e-6)


class LoopEmission(BaseModel):
    """Radiated field from a current loop, and the limit it is judged against."""

    model_config = ConfigDict(extra="forbid")

    subject: str
    current_a: float
    loop_area_m2: float
    frequency_hz: float
    distance_m: float
    field_v_per_m: float
    field_dbuv_per_m: float
    limit_dbuv_per_m: float
    limit_name: str
    #: Loop area that would just meet the limit. The actionable number.
    permitted_area_m2: float

    @property
    def passed(self) -> bool:
        return self.field_dbuv_per_m <= self.limit_dbuv_per_m

    @property
    def margin_db(self) -> float:
        return self.limit_dbuv_per_m - self.field_dbuv_per_m

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.update({"passed": self.passed, "margin_db": self.margin_db})
        payload["not_included"] = [
            "cable-borne common-mode current, which usually dominates in "
            "practice and needs a measurement",
            "enclosure and ground-plane effects",
            "resonances: this is the far-field small-loop relation only",
        ]
        return payload


def loop_emission(
    *,
    subject: str,
    current_a: float,
    loop_area_m2: float,
    frequency_hz: float,
    distance_m: float = 3.0,
    limit: str = "cispr_class_a_3m",
) -> LoopEmission:
    """Far-field radiated emission from a small current loop.

    ``E = 131.6e-16 * f^2 * I * A / r`` volts per metre, the standard
    small-loop relation with frequency in hertz, area in square metres and
    distance in metres.

    The loop *area* is what a designer controls. Reporting the area that would
    just meet the limit turns a pass/fail into an instruction.
    """

    if frequency_hz <= 0 or distance_m <= 0:
        raise ValueError("frequency and distance must be positive")
    if loop_area_m2 < 0 or current_a < 0:
        raise ValueError("current and loop area must be non-negative")
    if limit not in EMISSION_LIMITS_DBUV_M:
        raise ValueError(
            f"unknown limit {limit!r}; known: {sorted(EMISSION_LIMITS_DBUV_M)}"
        )

    field = 131.6e-16 * frequency_hz**2 * current_a * loop_area_m2 / distance_m
    allowed = EMISSION_LIMITS_DBUV_M[limit]
    allowed_v = 1e-6 * 10.0 ** (allowed / 20.0)
    denominator = 131.6e-16 * frequency_hz**2 * max(current_a, 1e-9) / distance_m
    return LoopEmission(
        subject=subject,
        current_a=current_a,
        loop_area_m2=loop_area_m2,
        frequency_hz=frequency_hz,
        distance_m=distance_m,
        field_v_per_m=field,
        field_dbuv_per_m=_to_dbuv_m(field),
        limit_dbuv_per_m=allowed,
        limit_name=limit,
        permitted_area_m2=allowed_v / denominator if denominator > 0 else math.inf,
    )


class Crosstalk(BaseModel):
    """Coupled voltage between two parallel runs."""

    model_config = ConfigDict(extra="forbid")

    aggressor: str
    victim: str
    separation_m: float
    parallel_length_m: float
    inductive_v: float
    capacitive_v: float

    @property
    def total_v(self) -> float:
        """Worst case: the two mechanisms adding rather than cancelling."""

        return self.inductive_v + self.capacitive_v

    @property
    def dominant(self) -> str:
        return "inductive" if self.inductive_v >= self.capacitive_v else "capacitive"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.update({"total_v": self.total_v, "dominant": self.dominant})
        return payload


def crosstalk(
    *,
    aggressor: str,
    victim: str,
    separation_m: float,
    parallel_length_m: float,
    height_above_ground_m: float,
    aggressor_current_a: float,
    aggressor_voltage_v: float,
    rise_time_s: float,
    victim_impedance_ohm: float = 1000.0,
) -> Crosstalk:
    """Inductive and capacitive coupling between parallel conductors.

    Both mechanisms scale with the parallel length and fall with separation.
    Which dominates depends on the victim's impedance: a low-impedance victim
    picks up magnetic coupling, a high-impedance one picks up electric — and a
    high-impedance sensor line next to a motor phase is the case that bites.
    """

    for name, value in (
        ("separation", separation_m),
        ("parallel length", parallel_length_m),
        ("height above ground", height_above_ground_m),
        ("rise time", rise_time_s),
    ):
        if value <= 0:
            raise ValueError(f"{name} must be positive")

    # Mutual inductance of two wires over a ground plane, per unit length.
    ratio = 1.0 + (2.0 * height_above_ground_m / separation_m) ** 2
    mutual_h_per_m = (MU_0 / (4.0 * math.pi)) * math.log(ratio)
    mutual = mutual_h_per_m * parallel_length_m

    # di/dt from the current and its rise time.
    di_dt = aggressor_current_a / rise_time_s
    inductive = mutual * di_dt

    # Capacitive coupling through the mutual capacitance, into the victim's
    # impedance. Mutual capacitance follows the same geometry inverted.
    mutual_c = (
        2.0 * math.pi * 8.854e-12 * parallel_length_m / math.log(max(ratio, 1.0001))
    ) * 0.5
    dv_dt = aggressor_voltage_v / rise_time_s
    capacitive = mutual_c * dv_dt * victim_impedance_ohm

    return Crosstalk(
        aggressor=aggressor,
        victim=victim,
        separation_m=separation_m,
        parallel_length_m=parallel_length_m,
        inductive_v=inductive,
        capacitive_v=capacitive,
    )


def shielding_effectiveness(
    *,
    material: str,
    thickness_m: float,
    frequency_hz: float,
    aperture_largest_m: float = 0.0,
) -> dict[str, Any]:
    """How much a conductive enclosure attenuates, apertures included.

    Absorption and reflection are the textbook terms. The aperture term is the
    one that decides real enclosures: a shield with a slot half a wavelength
    long is not a shield, it is an antenna, and no amount of copper thickness
    elsewhere compensates.
    """

    if material not in SHIELD_MATERIALS:
        raise ValueError(
            f"unknown shield material {material!r}; known: {sorted(SHIELD_MATERIALS)}"
        )
    if thickness_m <= 0 or frequency_hz <= 0:
        raise ValueError("thickness and frequency must be positive")

    conductivity, permeability = SHIELD_MATERIALS[material]

    # Skin depth relative to copper at this frequency.
    skin_depth = 0.0661 / math.sqrt(
        frequency_hz * conductivity * permeability
    )
    absorption_db = 8.686 * thickness_m / skin_depth
    reflection_db = (
        168.0
        - 10.0 * math.log10(permeability * frequency_hz / max(conductivity, 1e-9))
    )

    # The barrier terms are unbounded — a millimetre of aluminium at 100 MHz
    # computes to over a thousand decibels — and that number is meaningless.
    # Real enclosures top out near 120 dB because seams, gaskets and cable
    # penetrations take over long before the metal does. Reporting the
    # arithmetic without this cap invites somebody to believe it.
    PRACTICAL_CEILING_DB = 120.0

    aperture_db = 0.0
    detail = "no aperture declared"
    if aperture_largest_m > 0:
        wavelength = C / frequency_hz
        if aperture_largest_m >= wavelength / 2.0:
            aperture_db = 0.0
            detail = (
                f"the {aperture_largest_m * 1000:.0f} mm aperture is at least "
                "half a wavelength: the enclosure provides no shielding at "
                "this frequency whatever it is made of"
            )
        else:
            aperture_db = 20.0 * math.log10(
                wavelength / (2.0 * aperture_largest_m)
            )
            detail = (
                f"largest aperture {aperture_largest_m * 1000:.0f} mm caps "
                f"shielding at {aperture_db:.0f} dB"
            )

    barrier = max(0.0, absorption_db + reflection_db)
    capped = min(barrier, PRACTICAL_CEILING_DB)
    total = min(capped, aperture_db) if aperture_largest_m > 0 else capped
    payload = {
        "material": material,
        "thickness_m": thickness_m,
        "frequency_hz": frequency_hz,
        "skin_depth_m": skin_depth,
        "absorption_db": absorption_db,
        "reflection_db": reflection_db,
        "aperture_limit_db": aperture_db if aperture_largest_m > 0 else None,
        "shielding_db": total,
        "barrier_uncapped_db": barrier,
        "practical_ceiling_db": PRACTICAL_CEILING_DB,
        "detail": detail,
        "not_included": [
            "seams and gaskets, which behave like apertures",
            "near-field magnetic shielding, where reflection does not apply",
            "cable penetrations, which defeat an enclosure entirely",
            f"the barrier terms alone compute to {barrier:.0f} dB; the result "
            f"is capped at {PRACTICAL_CEILING_DB:.0f} dB because seams and "
            "penetrations dominate long before the metal does",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


def magnetometer_interference(
    *,
    conductor_current_a: float,
    distance_m: float,
    pair_separation_m: float = 0.010,
    earth_field_nt: float = 50000.0,
    heading_error_limit_deg: float = 2.0,
) -> dict[str, Any]:
    """Field at a compass from a nearby DC conductor, and the heading error.

    This is the multirotor failure that grounds aircraft: a battery lead
    carrying 60 A a hand's width from the magnetometer produces a field
    comparable to the Earth's, the compass follows throttle instead of north,
    and the machine flies in circles. The separation needed scales linearly
    with current, which is why it is a layout decision rather than a
    calibration one.
    """

    if distance_m <= 0:
        raise ValueError("distance must be positive")

    # A supply and its return, not one wire in isolation. Current goes out and
    # comes back, and their fields largely cancel: the pair falls as 1/r^2 with
    # the conductor spacing as the numerator, where a single conductor falls as
    # 1/r. Modelling one conductor alone demanded almost seven metres of
    # separation for a 60 A lead, which would condemn every multirotor ever
    # flown — real machines run compasses a hand's width from power precisely
    # because the return cancels the field.
    #
    # ``pair_separation_m`` is therefore the design variable that matters:
    # twisting a pair tighter buys more than moving it away.
    if pair_separation_m <= 0:
        raise ValueError("pair separation must be positive")
    field_t = (
        MU_0 * abs(conductor_current_a) * pair_separation_m
        / (2.0 * math.pi * distance_m**2)
    )
    field_nt = field_t * 1e9
    # Worst case: the interfering field perpendicular to the Earth's horizontal
    # component, so the heading error is the arctangent of the ratio.
    error_deg = math.degrees(math.atan2(field_nt, max(earth_field_nt, 1.0)))

    allowed_ratio = math.tan(math.radians(heading_error_limit_deg))
    allowed_nt = allowed_ratio * earth_field_nt
    required_m = (
        math.sqrt(
            MU_0 * abs(conductor_current_a) * pair_separation_m
            / (2.0 * math.pi * allowed_nt * 1e-9)
        )
        if allowed_nt > 0 and conductor_current_a
        else 0.0
    )

    payload = {
        "conductor_current_a": conductor_current_a,
        "distance_m": distance_m,
        "pair_separation_m": pair_separation_m,
        "field_nt": field_nt,
        "earth_field_nt": earth_field_nt,
        "heading_error_deg": error_deg,
        "heading_error_limit_deg": heading_error_limit_deg,
        "passed": error_deg <= heading_error_limit_deg,
        "required_separation_m": required_m,
        "detail": (
            f"{conductor_current_a:.0f} A at {distance_m * 1000:.0f} mm gives "
            f"{field_nt:.0f} nT against Earth's {earth_field_nt:.0f} nT, a "
            f"{error_deg:.1f} deg heading error; "
            f"{required_m * 1000:.0f} mm would be needed for "
            f"{heading_error_limit_deg:.0f} deg"
        ),
        "recovery": [
            "move the magnetometer away from the battery and ESC leads",
            "twist the supply and return so their fields cancel",
            "put the compass on a mast, which is why they are on masts",
        ],
        "not_included": [
            "hard and soft iron effects from nearby ferrous parts",
            "the time-varying field from PWM switching, which calibration "
            "cannot remove",
        ],
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "C",
    "EMISSION_LIMITS_DBUV_M",
    "FREE_SPACE_IMPEDANCE",
    "MU_0",
    "SHIELD_MATERIALS",
    "Crosstalk",
    "LoopEmission",
    "crosstalk",
    "loop_emission",
    "magnetometer_interference",
    "shielding_effectiveness",
]
