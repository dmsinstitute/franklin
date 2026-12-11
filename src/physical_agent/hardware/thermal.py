"""What the motor actually gets to, running the duty you gave it.

A continuous torque rating is not a property of a motor. It is a property of a
motor *in a housing*, at an ambient, at a duty cycle — and the catalogue number
assumes a test fixture nobody's robot resembles. The frameless motors Franklin
can now place make this unavoidable rather than merely true: a frameless rotor
and stator have no thermal path of their own at all, so the continuous rating
depends entirely on the structure the designer bolts them into. Quoting the
datasheet figure for a motor in a printed bracket is not conservative, it is
wrong by a factor of two or more.

The model here is a first-order lumped one, which is the right size for a design
tool:

    P_copper = I²R,  and  ΔT = P · R_th,  with  τ = R_th · C_th

Two masses would be better (winding and housing) and a finite-element run better
still, but the number that matters at design time is whether the *steady-state*
rise from the RMS current of a declared duty schedule fits inside the winding's
insulation class. That is a one-line calculation, and Franklin was not doing it.

Copper's resistance rises about 0.393% per kelvin, so a hot winding draws more
loss at the same current, which makes it hotter. The iteration converges quickly
and is the difference between "70 K rise" and "runs away" for a motor near its
limit — so it is done rather than linearised away.

Everything absent is named: no iron loss, no forced convection, no duty-cycle
transient beneath the thermal time constant, no bearing drag.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

#: Temperature coefficient of resistance for copper, per kelvin.
COPPER_ALPHA_PER_K = 0.00393

#: The temperature a catalogue winding resistance is quoted at, °C. Datasheets
#: state resistance at a bench temperature, not at whatever ambient the machine
#: will run in, and the difference is not cosmetic: at a 45 °C ambient copper is
#: nearly 10% more resistive than at 20 °C, so treating the catalogue figure as
#: the resistance at ambient understated the loss, the rise, and — worst — it
#: overstated the current the mounting could sustain.
REFERENCE_RESISTANCE_C = 20.0

#: Maximum winding temperature by insulation class, °C (IEC 60085).
INSULATION_CLASS_C: dict[str, float] = {
    "A": 105.0,
    "E": 120.0,
    "B": 130.0,
    "F": 155.0,
    "H": 180.0,
    "N": 200.0,
}

#: Thermal resistance from winding to ambient, K/W, by how the motor is mounted.
#: These are the numbers that decide a frameless motor's real rating, and they
#: vary by nearly an order of magnitude across mountings a designer will
#: genuinely choose between.
MOUNTING_THERMAL_RESISTANCE: dict[str, dict[str, Any]] = {
    "free_air": {
        "k_per_w": 3.2,
        "note": "no conduction path; only the motor's own surface convects",
    },
    "printed_bracket": {
        "k_per_w": 2.6,
        "note": (
            "a polymer bracket is an insulator: it conducts about a hundredth "
            "as well as aluminium and adds almost nothing to the heat path"
        ),
    },
    "aluminium_bracket": {
        "k_per_w": 1.1,
        "note": "bolted to an aluminium bracket with an ordinary machined face",
    },
    "aluminium_housing_bonded": {
        "k_per_w": 0.55,
        "note": (
            "stator bonded into an aluminium housing with thermal compound; "
            "the mounting a frameless motor's catalogue rating assumes"
        ),
    },
    "aluminium_housing_finned": {
        "k_per_w": 0.35,
        "note": "bonded into a finned housing with a real convecting area",
    },
    "liquid_cooled": {
        "k_per_w": 0.12,
        "note": "coolant passage in the housing; needs a pump in the BOM",
    },
}

#: Ambient the machine is expected to run in, °C, when nothing says otherwise.
DEFAULT_AMBIENT_C = 25.0

#: Lumped thermal capacity per kilogram of motor, J/(kg·K). Copper is 385 and
#: electrical steel 460; a wound motor is mostly steel with copper in it.
SPECIFIC_HEAT_J_PER_KG_K = 430.0


class ThermalResult(BaseModel):
    """What one actuator reaches, and whether that is inside its class."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    part_id: str
    mounting: str
    thermal_resistance_k_per_w: float
    ambient_c: float
    insulation_class: str
    limit_c: float
    #: RMS current from the duty schedule, A.
    rms_current_a: float
    #: Winding resistance as catalogued (at ``REFERENCE_RESISTANCE_C``) and at
    #: the settled winding temperature, ohm.
    resistance_cold_ohm: float
    resistance_hot_ohm: float
    copper_loss_w: float
    temperature_rise_k: float
    winding_temperature_c: float
    #: Thermal time constant, seconds. Duty cycles much faster than this are
    #: averaged by the mass and do not need to be resolved.
    time_constant_s: float | None = None
    #: Continuous current the mounting will actually support, A.
    sustainable_current_a: float
    #: Continuous torque that follows from it, N·m at the motor shaft.
    sustainable_torque_nm: float | None = None
    #: Catalogue continuous torque, for comparison.
    catalogue_torque_nm: float | None = None
    converged: bool = True
    passed: bool = True
    problems: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["headroom_k"] = round(self.limit_c - self.winding_temperature_c, 2)
        if self.catalogue_torque_nm and self.sustainable_torque_nm:
            payload["catalogue_derate"] = round(
                self.sustainable_torque_nm / self.catalogue_torque_nm, 3
            )
        return payload


def settle_temperature(
    rms_current_a: float,
    resistance_cold_ohm: float,
    thermal_resistance_k_per_w: float,
    ambient_c: float = DEFAULT_AMBIENT_C,
    *,
    reference_c: float = REFERENCE_RESISTANCE_C,
    max_iterations: int = 60,
    tolerance_k: float = 0.01,
) -> tuple[float, float, float, bool]:
    """Steady-state winding temperature, with copper's resistance rising with it.

    ``resistance_cold_ohm`` is the catalogue figure, quoted at ``reference_c``.
    Copper is referenced to *absolute* winding temperature, so a hot ambient
    raises the resistance before any current flows. ``ambient_c`` was previously
    accepted and ignored here, which silently assumed every motor's datasheet
    resistance had been measured at that ambient.

    Returns ``(rise_k, hot_resistance_ohm, loss_w, converged)``. Not converging
    is itself the answer: it means the loss grows faster than the heat path can
    remove it, which is thermal runaway and must not be reported as a number.
    """

    rise = 0.0
    offset = ambient_c - reference_c
    hot = resistance_cold_ohm * (1.0 + COPPER_ALPHA_PER_K * offset)
    loss = 0.0
    for _ in range(max_iterations):
        hot = resistance_cold_ohm * (1.0 + COPPER_ALPHA_PER_K * (offset + rise))
        loss = rms_current_a**2 * hot
        updated = loss * thermal_resistance_k_per_w
        if not math.isfinite(updated) or updated > 5000.0:
            return updated, hot, loss, False
        if abs(updated - rise) < tolerance_k:
            return updated, hot, loss, True
        rise = updated
    return rise, hot, loss, False


def sustainable_current_a(
    resistance_cold_ohm: float,
    thermal_resistance_k_per_w: float,
    limit_c: float,
    ambient_c: float = DEFAULT_AMBIENT_C,
    *,
    reference_c: float = REFERENCE_RESISTANCE_C,
) -> float:
    """The current whose settled rise exactly reaches the insulation limit.

    Closed form: at the limit the winding temperature is known, so the hot
    resistance is too, and ``I = sqrt(ΔT / (R_th · R_hot))``. No search needed.

    ``R_hot`` is taken at ``limit_c`` relative to the reference the catalogue
    resistance was quoted at — not relative to ambient. Using the rise alone
    made the winding look less resistive than it is at temperature, and this
    number is a rating, so the error ran the wrong way.
    """

    rise = limit_c - ambient_c
    if rise <= 0 or thermal_resistance_k_per_w <= 0 or resistance_cold_ohm <= 0:
        return 0.0
    hot = resistance_cold_ohm * (
        1.0 + COPPER_ALPHA_PER_K * (limit_c - reference_c)
    )
    return math.sqrt(rise / (thermal_resistance_k_per_w * hot))


def duty_rms_fraction(schedule: Any) -> tuple[float, float]:
    """RMS and mean of a duty schedule's current fractions, weighted by time.

    RMS is the right average for heating because loss goes as the square of
    current: a motor at full current a quarter of the time is not a quarter as
    hot as one at full current continuously, it is half.
    """

    phases = getattr(schedule, "phases", None) or []
    total = sum(float(getattr(item, "duration_s", 0.0)) for item in phases)
    if total <= 0:
        return 0.0, 0.0
    squared = sum(
        float(getattr(item, "duration_s", 0.0))
        * float(getattr(item, "current_fraction", 0.0)) ** 2
        for item in phases
    )
    mean = sum(
        float(getattr(item, "duration_s", 0.0))
        * float(getattr(item, "current_fraction", 0.0))
        for item in phases
    )
    return math.sqrt(squared / total), mean / total


def _actuators(assembly: Assembly) -> list[Any]:
    found = []
    for instance in assembly.instances:
        parameters = instance.part.parameters
        if parameters.get("resistance_ohm") and parameters.get(
            "continuous_current_a"
        ):
            found.append(instance)
    return found


@gated("thermal.check_thermal")
def check_thermal(
    assembly: Assembly,
    *,
    mounting: str = "aluminium_bracket",
    ambient_c: float = DEFAULT_AMBIENT_C,
    insulation_class: str = "F",
    thermal_resistance_k_per_w: float | None = None,
) -> dict[str, Any]:
    """Run every actuator's winding against the declared duty schedule.

    Refuses to guess a duty schedule. Without one there is no RMS current, and
    a thermal verdict computed from a peak current the machine spends one
    percent of its time at would be worse than no verdict at all.
    """

    from .power_architecture import get_duty_schedule

    if mounting not in MOUNTING_THERMAL_RESISTANCE and thermal_resistance_k_per_w is None:
        raise ValueError(
            f"unknown mounting {mounting!r}; expected "
            f"{sorted(MOUNTING_THERMAL_RESISTANCE)}, or give "
            "thermal_resistance_k_per_w directly"
        )
    if insulation_class not in INSULATION_CLASS_C:
        raise ValueError(
            f"unknown insulation class {insulation_class!r}; expected "
            f"{sorted(INSULATION_CLASS_C)}"
        )

    mounting_entry = MOUNTING_THERMAL_RESISTANCE.get(mounting, {})
    resistance_k_per_w = (
        thermal_resistance_k_per_w
        if thermal_resistance_k_per_w is not None
        else float(mounting_entry["k_per_w"])
    )
    limit_c = INSULATION_CLASS_C[insulation_class]

    schedule = get_duty_schedule(assembly)
    if schedule is None:
        return {
            "schema": "franklin.thermal.v1",
            "assembly_id": assembly.id,
            "ok": False,
            "applicable": False,
            "reason": (
                "no duty schedule, so there is no RMS current to heat anything "
                "with. Call set_duty_schedule with the phases the machine "
                "actually runs; a thermal verdict from peak current would "
                "describe a machine that never stops."
            ),
            "results": [],
        }

    rms_fraction, mean_fraction = duty_rms_fraction(schedule)
    results: list[ThermalResult] = []
    for instance in _actuators(assembly):
        parameters = instance.part.parameters
        cold = float(parameters["resistance_ohm"])
        continuous = float(parameters["continuous_current_a"])
        current = continuous * rms_fraction
        rise, hot, loss, converged = settle_temperature(
            current, cold, resistance_k_per_w, ambient_c
        )
        sustainable = sustainable_current_a(
            cold, resistance_k_per_w, limit_c, ambient_c
        )
        constant = parameters.get("torque_constant_nm_per_a")
        mass = instance.part.estimated_mass_kg()
        problems: list[str] = []
        if not converged:
            problems.append(
                f"the winding does not settle: at {current:.1f} A through "
                f"{resistance_k_per_w:g} K/W the loss grows faster than the "
                "heat path removes it. This is thermal runaway, not a high "
                "temperature."
            )
        winding_c = ambient_c + rise
        if converged and winding_c > limit_c:
            problems.append(
                f"the winding settles at {winding_c:.0f} °C against a class "
                f"{insulation_class} limit of {limit_c:.0f} °C. It will hold "
                f"{sustainable:.1f} A continuous on this mounting, not "
                f"{current:.1f} A."
            )
        results.append(
            ThermalResult(
                instance_id=instance.instance_id,
                part_id=instance.part.id,
                mounting=mounting,
                thermal_resistance_k_per_w=resistance_k_per_w,
                ambient_c=ambient_c,
                insulation_class=insulation_class,
                limit_c=limit_c,
                rms_current_a=round(current, 4),
                resistance_cold_ohm=cold,
                resistance_hot_ohm=round(hot, 6),
                copper_loss_w=round(loss, 3),
                temperature_rise_k=round(rise, 2),
                winding_temperature_c=round(winding_c, 2),
                time_constant_s=(
                    round(resistance_k_per_w * mass * SPECIFIC_HEAT_J_PER_KG_K, 1)
                    if mass
                    else None
                ),
                sustainable_current_a=round(sustainable, 3),
                sustainable_torque_nm=(
                    round(sustainable * float(constant), 4) if constant else None
                ),
                catalogue_torque_nm=(
                    float(parameters["continuous_torque_nm"])
                    if parameters.get("continuous_torque_nm")
                    else None
                ),
                converged=converged,
                passed=converged and winding_c <= limit_c,
                problems=problems,
            )
        )

    failed = [item for item in results if not item.passed]
    payload: dict[str, Any] = {
        "schema": "franklin.thermal.v1",
        "assembly_id": assembly.id,
        "ok": bool(results) and not failed,
        "applicable": True,
        "actuator_count": len(results),
        "failed_count": len(failed),
        "mounting": mounting,
        "mounting_note": mounting_entry.get("note", "supplied directly"),
        "thermal_resistance_k_per_w": resistance_k_per_w,
        "ambient_c": ambient_c,
        "insulation_class": insulation_class,
        "limit_c": limit_c,
        "duty_rms_fraction": round(rms_fraction, 4),
        "duty_mean_fraction": round(mean_fraction, 4),
        "duty_status": getattr(schedule, "status", "declared"),
        "results": [item.as_dict() for item in results],
        "model": "lumped single-mass, I^2R with copper temperature coefficient",
        "not_included": [
            "iron loss, which grows with speed and is absent here",
            "forced convection or airflow from the machine's own motion",
            "transients faster than the thermal time constant",
            "bearing and seal drag",
            "a second mass for the housing, which sets the real time constant",
        ],
        "scope": (
            "steady-state winding rise from the RMS current of the declared "
            "duty schedule. A continuous torque rating is a property of the "
            "motor in *this* housing at *this* duty, not of the motor."
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


__all__ = [
    "COPPER_ALPHA_PER_K",
    "REFERENCE_RESISTANCE_C",
    "DEFAULT_AMBIENT_C",
    "INSULATION_CLASS_C",
    "MOUNTING_THERMAL_RESISTANCE",
    "ThermalResult",
    "check_thermal",
    "duty_rms_fraction",
    "settle_temperature",
    "sustainable_current_a",
]
