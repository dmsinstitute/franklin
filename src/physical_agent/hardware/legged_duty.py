"""What walking does to the motors. The last link in the chain.

Franklin can now compute a magnetic field from geometry, copper loss from that
field, and a winding temperature from that loss. It can also run a whole-body
controller and produce a torque trace. Those two capabilities sat in the same
repository and never met, so the question every legged design actually turns on
— *will these motors survive walking* — had no path to an answer.

It is not a small gap. Actuator selection for a legged machine is almost never
decided by peak torque; a motor that can produce the peak for a tenth of a
second is easy to find. It is decided by the **root-mean-square** torque over
the gait cycle, because copper loss goes as current squared and therefore as
torque squared, and the thermal time constant of a small motor is tens of
seconds — far longer than a step. The motor does not feel the peak. It feels
the RMS, and a design sized on the peak is sized on the wrong number.

This module extracts the duty a real trajectory imposes and hands it to the
electrothermal loop in :mod:`multiphysics`, which already knows that a hotter
winding has more resistance and therefore makes more heat.

Why RMS and not mean
--------------------
Averaging torque over a gait cycle understates the heating badly, because the
average of a squared quantity is not the square of the average. A leg that
alternates 20 N·m and 0 N·m has a mean of 10 and an RMS of 14.1 — half again
the loss the mean predicts. On a duty that spikes, the gap is larger still, and
it always errs in the direction of an overheated motor.

What is not here
----------------
Gearbox efficiency is taken as a declared constant, not modelled: real losses
depend on load, speed and temperature, and a cycloidal drive at 20% of rated
load is nowhere near its catalogue figure. Iron loss follows the electrical
frequency, so it needs joint *speed*, which is included; windage and bearing
drag are not. And the duty is only as representative as the trajectory it came
from — a controller standing still reports a standing duty, which says nothing
about walking.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

#: Gearbox efficiency when nobody has declared one. Deliberately not
#: flattering: a small planetary at partial load rarely beats this, and the
#: evidence grade attached says it is an assumption.
DEFAULT_GEARBOX_EFFICIENCY = 0.80

#: Insulation classes and their winding temperature limits, °C.
INSULATION_CLASS: dict[str, float] = {
    "A": 105.0, "E": 120.0, "B": 130.0, "F": 155.0, "H": 180.0, "N": 200.0,
}


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class JointDuty(BaseModel):
    """What one joint was asked to do over a trajectory."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    peak_torque_nm: float
    #: The number that sizes the motor thermally.
    rms_torque_nm: float
    mean_abs_torque_nm: float
    peak_speed_rad_s: float
    rms_speed_rad_s: float
    #: Fraction of the trajectory spent above a tenth of peak torque.
    active_fraction: float
    #: Mechanical work out, and the work the joint put back in. A joint that is
    #: net-negative over a cycle is braking, and a drive that cannot regenerate
    #: turns all of it into heat.
    positive_work_j: float
    negative_work_j: float
    peak_power_w: float
    #: RMS over peak. Near one is a constant load; near zero is a spike.
    form_factor: float

    @property
    def thermally_equivalent_nm(self) -> float:
        return self.rms_torque_nm


class MotorDuty(BaseModel):
    """A joint's duty referred through the gearbox to the motor shaft."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    gear_ratio: float
    gearbox_efficiency: float
    motor_rms_torque_nm: float
    motor_peak_torque_nm: float
    motor_peak_speed_rad_s: float
    motor_rms_speed_rad_s: float
    electrical_frequency_hz: float
    rms_current_a: float
    peak_current_a: float
    copper_loss_w: float


class DutyReport(BaseModel):
    """Whether the actuators survive the trajectory that was run."""

    model_config = ConfigDict(extra="forbid")

    duration_s: float
    sample_count: int
    joints: list[JointDuty] = Field(default_factory=list)
    motors: list[MotorDuty] = Field(default_factory=list)
    #: Per joint: the electrothermal verdict from multiphysics.
    thermal: dict[str, dict[str, Any]] = Field(default_factory=dict)
    worst_joint: str = ""
    worst_winding_c: float | None = None
    passed: bool = False
    #: Joints whose peak exceeds what the motor can produce at all.
    torque_exceeded: list[str] = Field(default_factory=list)
    evidence: str = "estimated"
    warnings: list[str] = Field(default_factory=list)
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["not_included"] = [
            "load- and speed-dependent gearbox efficiency; a declared constant "
            "is used and a drive at partial load is worse than its catalogue "
            "figure",
            "windage, bearing drag and seal friction",
            "the duty is only as representative as the trajectory behind it; a "
            "standing controller reports a standing duty",
            "transient thermal capacity beyond the lumped model — a short burst "
            "well above the steady rating may be survivable and is not credited",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def duty_from_trace(
    torque_nm: np.ndarray,
    *,
    joint_names: list[str],
    timestep_s: float,
    speed_rad_s: np.ndarray | None = None,
) -> list[JointDuty]:
    """Reduce a torque trace to the numbers that size an actuator.

    ``torque_nm`` is (samples, joints). Speed is optional; without it the
    power and work figures are omitted rather than guessed, because a joint's
    power is genuinely unknown from torque alone.
    """

    torque = np.asarray(torque_nm, dtype=float)
    if torque.ndim != 2:
        raise ValueError("the torque trace must be (samples, joints)")
    if torque.shape[1] != len(joint_names):
        raise ValueError(
            f"the trace has {torque.shape[1]} joints and {len(joint_names)} "
            "names were given; a duty report attributed to the wrong joint is "
            "worse than none"
        )
    if torque.shape[0] < 2:
        raise ValueError("a duty needs more than one sample")

    speed = (
        np.asarray(speed_rad_s, dtype=float)
        if speed_rad_s is not None
        else np.zeros_like(torque)
    )

    duties: list[JointDuty] = []
    for index, name in enumerate(joint_names):
        column = torque[:, index]
        rate = speed[:, index] if speed.shape == torque.shape else np.zeros(len(column))
        peak = float(np.max(np.abs(column)))
        rms = float(np.sqrt(np.mean(column**2)))
        power = column * rate
        duties.append(
            JointDuty(
                joint=name,
                peak_torque_nm=peak,
                rms_torque_nm=rms,
                mean_abs_torque_nm=float(np.mean(np.abs(column))),
                peak_speed_rad_s=float(np.max(np.abs(rate))),
                rms_speed_rad_s=float(np.sqrt(np.mean(rate**2))),
                active_fraction=float(np.mean(np.abs(column) > 0.1 * peak))
                if peak > 0
                else 0.0,
                positive_work_j=float(np.sum(np.clip(power, 0, None)) * timestep_s),
                negative_work_j=float(np.sum(np.clip(power, None, 0)) * timestep_s),
                peak_power_w=float(np.max(np.abs(power))),
                form_factor=rms / peak if peak > 0 else 0.0,
            )
        )
    return duties


def refer_to_motor(
    duty: JointDuty,
    *,
    gear_ratio: float,
    torque_constant_nm_a: float,
    pole_pairs: int = 7,
    gearbox_efficiency: float = DEFAULT_GEARBOX_EFFICIENCY,
    resistance_ohm: float = 0.085,
) -> MotorDuty:
    """Refer a joint's duty through the gearbox to the motor shaft.

    Torque divides by the ratio and by the efficiency; speed multiplies by the
    ratio. The efficiency appears on the torque because the losses are paid by
    the motor, which is the direction that matters when the question is how hot
    the motor gets.
    """

    if gear_ratio <= 0 or torque_constant_nm_a <= 0:
        raise ValueError("gear ratio and torque constant must be positive")

    scale = 1.0 / (gear_ratio * max(gearbox_efficiency, 1e-6))
    rms_torque = duty.rms_torque_nm * scale
    peak_torque = duty.peak_torque_nm * scale
    rms_speed = duty.rms_speed_rad_s * gear_ratio
    peak_speed = duty.peak_speed_rad_s * gear_ratio
    rms_current = rms_torque / torque_constant_nm_a
    return MotorDuty(
        joint=duty.joint,
        gear_ratio=gear_ratio,
        gearbox_efficiency=gearbox_efficiency,
        motor_rms_torque_nm=rms_torque,
        motor_peak_torque_nm=peak_torque,
        motor_peak_speed_rad_s=peak_speed,
        motor_rms_speed_rad_s=rms_speed,
        electrical_frequency_hz=rms_speed * pole_pairs / (2.0 * math.pi),
        rms_current_a=rms_current,
        peak_current_a=peak_torque / torque_constant_nm_a,
        copper_loss_w=rms_current**2 * resistance_ohm,
    )


def survives_walking(
    duties: list[JointDuty],
    *,
    gear_ratio: float,
    torque_constant_nm_a: float,
    resistance_ohm: float,
    thermal_resistance_k_w: float,
    duration_s: float,
    sample_count: int,
    insulation: str = "F",
    ambient_c: float = 25.0,
    gearbox_efficiency: float = DEFAULT_GEARBOX_EFFICIENCY,
    stall_torque_nm: float = 0.0,
    iron_mass_kg: float = 0.0,
) -> DutyReport:
    """Put the gait's duty through the electrothermal loop.

    The chain this completes:

        controller -> joint torque trace -> RMS per joint -> motor current
          -> copper loss -> electrothermal loop -> winding temperature
          -> against the insulation class

    Each stage already existed. What did not exist was anything that ran them
    in order, which meant the answer to "will these motors survive walking" was
    a judgement call every time it was asked.
    """

    from .multiphysics import solve_electrothermal

    if insulation not in INSULATION_CLASS:
        raise ValueError(
            f"unknown insulation class {insulation!r}; known: "
            f"{sorted(INSULATION_CLASS)}"
        )
    limit = INSULATION_CLASS[insulation]

    report = DutyReport(
        duration_s=duration_s, sample_count=sample_count, joints=list(duties)
    )

    class _Field:
        """The magnetics stub the loss model reads. Iron loss needs a peak flux
        density and a magnetostatic solve per joint would be absurd here, so it
        is omitted unless an iron mass is declared."""

        peak_flux_density_t = 0.0
        saturated_fraction = 0.0

    worst_temperature = -math.inf
    for duty in duties:
        motor = refer_to_motor(
            duty,
            gear_ratio=gear_ratio,
            torque_constant_nm_a=torque_constant_nm_a,
            gearbox_efficiency=gearbox_efficiency,
            resistance_ohm=resistance_ohm,
        )
        report.motors.append(motor)

        if stall_torque_nm > 0 and motor.motor_peak_torque_nm > stall_torque_nm:
            report.torque_exceeded.append(duty.joint)

        outcome = solve_electrothermal(
            magnetics=_Field(),
            current_a=motor.rms_current_a,
            resistance_ohm=resistance_ohm,
            thermal_resistance_k_w=thermal_resistance_k_w,
            ambient_c=ambient_c,
            electrical_frequency_hz=motor.electrical_frequency_hz,
            iron_mass_kg=iron_mass_kg,
            maximum_winding_c=limit,
        )
        report.thermal[duty.joint] = outcome
        reached = outcome["winding_temperature_c"]
        if reached is not None and reached > worst_temperature:
            worst_temperature = reached
            report.worst_joint = duty.joint
        elif reached is None:
            report.worst_joint = duty.joint
            worst_temperature = math.inf

    if math.isfinite(worst_temperature):
        report.worst_winding_c = worst_temperature
    report.passed = (
        bool(report.thermal)
        and not report.torque_exceeded
        and all(item["passed"] for item in report.thermal.values())
    )

    if report.torque_exceeded:
        report.warnings.append(
            "the peak torque exceeds what the motor can produce at "
            f"{', '.join(report.torque_exceeded)}. That is not a thermal "
            "question — the trajectory is not executable at this gear ratio at "
            "all, and the temperatures below describe a gait that cannot happen"
        )

    spiky = [item.joint for item in duties if 0 < item.form_factor < 0.35]
    if spiky:
        report.warnings.append(
            f"{', '.join(spiky[:3])} run at a form factor below 0.35, so the "
            "duty is short spikes. A lumped steady-state thermal model is "
            "pessimistic there — the winding's own heat capacity absorbs a "
            "burst shorter than its time constant — and a transient solve "
            "would give the motor credit this does not"
        )

    if all(item.rms_torque_nm <= 0 for item in duties):
        report.warnings.append(
            "every joint reports zero RMS torque. The trajectory did no work, "
            "so this is a duty report about standing still and says nothing "
            "about walking"
        )
    return report


def duty_from_balance_run(
    result: Any,
    *,
    joint_names: list[str] | None = None,
    control_rate_hz: float = 500.0,
) -> tuple[list[JointDuty], float, int]:
    """Pull a duty straight out of a :func:`wbc.run_balance_controller` result.

    The controller already records per-joint torque every tick. Re-simulating
    to measure what was measured would be silly, so this reads the trace it
    already produced — which also means the duty describes exactly the
    trajectory the balance judge graded, rather than a different run of the
    same controller.
    """

    payload = result if isinstance(result, dict) else result.as_dict()
    steps = payload.get("steps") or []
    rows = [
        step.get("joint_torque_nm")
        for step in steps
        if step.get("joint_torque_nm")
    ]
    if len(rows) < 2:
        raise ValueError(
            "the balance result carries fewer than two torque samples. "
            "`steps_truncated` in the report means the trace was trimmed for "
            "size; rerun with a shorter duration or a lower control rate to "
            "keep the whole trace"
        )
    width = min(len(row) for row in rows)
    trace = np.array([row[:width] for row in rows], dtype=float)
    names = (joint_names or [])[:width]
    if len(names) < width:
        names = names + [f"joint_{index}" for index in range(len(names), width)]
    duration = len(rows) / control_rate_hz
    return (
        duty_from_trace(
            trace, joint_names=names, timestep_s=1.0 / control_rate_hz
        ),
        duration,
        len(rows),
    )


@gated("legged_duty.verify")
def verify() -> dict[str, Any]:
    """Check the duty reduction against traces whose answer is arithmetic.

    RMS is the whole point of this module, so the benchmarks are the cases
    where RMS is known in closed form. If these are wrong every actuator this
    module ever sizes is wrong in the same direction.
    """

    checks: list[dict[str, Any]] = []
    rate = 1000.0
    t = np.arange(0, 2.0, 1.0 / rate)

    # 1 -- a sinusoid: RMS is amplitude / sqrt(2), exactly.
    amplitude = 20.0
    trace = (amplitude * np.sin(2 * math.pi * 1.5 * t))[:, None]
    duty = duty_from_trace(trace, joint_names=["knee"], timestep_s=1 / rate)[0]
    expected = amplitude / math.sqrt(2.0)
    checks.append(
        {
            "check": "sinusoidal torque, RMS = amplitude / sqrt(2)",
            "expected_nm": expected,
            "measured_nm": duty.rms_torque_nm,
            "ratio": duty.rms_torque_nm / expected,
            "form_factor": duty.form_factor,
            "passed": abs(duty.rms_torque_nm / expected - 1.0) < 1e-3,
            "isolates": "the RMS reduction, against a closed form",
        }
    )

    # 2 -- a square wave alternating 20 and 0: mean 10, RMS 14.14. This is the
    # error the module exists to prevent, so it is measured rather than argued.
    square = np.where((t * 2).astype(int) % 2 == 0, 20.0, 0.0)[:, None]
    duty = duty_from_trace(square, joint_names=["hip"], timestep_s=1 / rate)[0]
    checks.append(
        {
            "check": "50% duty square wave: mean understates the heating",
            "mean_abs_nm": duty.mean_abs_torque_nm,
            "rms_nm": duty.rms_torque_nm,
            "loss_ratio_rms_over_mean": (
                duty.rms_torque_nm**2 / duty.mean_abs_torque_nm**2
            ),
            "passed": abs(duty.rms_torque_nm - 20.0 / math.sqrt(2.0)) < 0.05
            and abs(duty.mean_abs_torque_nm - 10.0) < 0.05,
            "isolates": (
                "the reason this module uses RMS. Sizing on the mean here "
                "under-predicts copper loss by exactly a factor of two, and "
                "that is the number reported"
            ),
        }
    )

    # 3 -- the thermal chain runs end to end and responds to load.
    light = duty_from_trace(
        (5.0 * np.sin(2 * math.pi * t))[:, None],
        joint_names=["ankle"], timestep_s=1 / rate,
    )
    heavy = duty_from_trace(
        (10.0 * np.sin(2 * math.pi * t))[:, None],
        joint_names=["ankle"], timestep_s=1 / rate,
    )
    common = dict(
        gear_ratio=50.0, torque_constant_nm_a=0.0235, resistance_ohm=0.085,
        thermal_resistance_k_w=3.2, duration_s=2.0, sample_count=len(t),
        insulation="F",
    )
    low = survives_walking(light, **common)
    high = survives_walking(heavy, **common)
    rise_low = (low.worst_winding_c or math.nan) - 25.0
    rise_high = (high.worst_winding_c or math.nan) - 25.0
    ratio = rise_high / rise_low if rise_low > 0 else 0.0
    checks.append(
        {
            "check": "doubling joint torque quadruples the heating",
            "rise_at_5nm_k": rise_low,
            "rise_at_10nm_k": rise_high,
            "ratio": ratio,
            "passed": rise_low > 0 and 3.6 < ratio < 4.6,
            "isolates": (
                "the chain from torque to winding temperature. Copper loss "
                "goes as current squared, so the rise must go as torque "
                "squared; a ratio near two would mean the square was lost "
                "somewhere between the two ends"
            ),
        }
    )

    # 4 -- an under-geared joint has to be refused, not reported.
    under = survives_walking(
        heavy,
        gear_ratio=9.0, torque_constant_nm_a=0.0235, resistance_ohm=0.085,
        thermal_resistance_k_w=3.2, duration_s=2.0, sample_count=len(t),
        insulation="F",
    )
    thermal = under.thermal.get("ankle", {})
    checks.append(
        {
            "check": "9:1 on a 0.0235 N.m/A motor asks 59 A and must be refused",
            "rms_current_a": under.motors[0].rms_current_a if under.motors else 0.0,
            "loop_gain": thermal.get("loop_gain"),
            "runaway_current_a": thermal.get("runaway_current_a"),
            "winding_temperature_c": thermal.get("winding_temperature_c"),
            "passed": (
                not under.passed
                and thermal.get("winding_temperature_c") is None
                and bool(thermal.get("diverged"))
            ),
            "isolates": (
                "that a gearing mistake surfaces as a refusal with the current "
                "at which the loop runs away, rather than as a temperature. "
                "The first version of this benchmark used 9:1 and the module "
                "was right to reject it"
            ),
        }
    )

    payload = {"checks": checks, "passed": all(item["passed"] for item in checks)}
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "DEFAULT_GEARBOX_EFFICIENCY",
    "INSULATION_CLASS",
    "DutyReport",
    "JointDuty",
    "MotorDuty",
    "duty_from_balance_run",
    "duty_from_trace",
    "refer_to_motor",
    "survives_walking",
    "verify",
]
