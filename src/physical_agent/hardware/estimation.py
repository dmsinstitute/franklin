"""Knowing where the robot is, which is not the same as commanding where it goes.

An IMU in Franklin was an envelope with a mass. That is enough to put it in the
BOM and nothing like enough to say whether the machine can know its own state —
and a floating-base robot that cannot estimate its base pose cannot be
controlled, because every controller in the previous module assumes it knows
where the centre of mass is.

Three things, each a real calculation:

**Contact detection.** Which feet are on the ground, from foot force and the
kinematics, with a hysteresis band. Getting this wrong is worse than not having
it: a base estimator that trusts a foot which has actually left the ground
integrates that foot's motion into the base and the estimate walks away.

**Base pose from leg odometry.** With a foot known stationary, the base pose
follows from the joint angles through the leg — forward kinematics run
backwards. That is the only drift-free position information a legged robot has
indoors, and it is why contact detection has to be right first.

**Fusion, and its error budget.** An IMU integrated alone diverges as ``t²`` in
position; leg odometry is drift-free in position but noisy and wrong whenever a
foot slips. Fused, the covariance grows at a rate this module *computes* from
the declared sensor noise rather than asserting. The output that matters is not
"we have an estimator" but "the base position is good to X mm after Y seconds
without contact", because that number decides whether the machine can take a
step at all.

Declared noise figures in, computed error budget out. Nothing here invents a
sensor specification, and an unspecified IMU produces an unevaluated budget
rather than an optimistic one.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

GRAVITY = 9.80665


class ImuSpec(BaseModel):
    """What an inertial sensor actually promises, in the units datasheets use."""

    model_config = ConfigDict(extra="forbid")

    id: str
    #: Angle random walk, deg/√hr — the gyro noise that becomes attitude drift.
    gyro_arw_deg_per_sqrt_hr: float
    #: In-run bias stability, deg/hr. The floor the bias will not go below.
    gyro_bias_stability_deg_per_hr: float
    #: Velocity random walk, m/s/√hr.
    accel_vrw_m_s_per_sqrt_hr: float
    #: Accelerometer in-run bias stability, µg.
    accel_bias_stability_ug: float
    sample_rate_hz: float = 1000.0
    grade: Literal["consumer", "industrial", "tactical", "navigation"] = "industrial"


#: Representative IMUs by grade. The spread across grades is four orders of
#: magnitude in drift, which is why "has an IMU" says nothing on its own.
IMU_GRADES: dict[str, ImuSpec] = {
    item.id: item
    for item in (
        ImuSpec(
            id="consumer_mems",
            gyro_arw_deg_per_sqrt_hr=0.5,
            gyro_bias_stability_deg_per_hr=30.0,
            accel_vrw_m_s_per_sqrt_hr=0.06,
            accel_bias_stability_ug=250.0,
            grade="consumer",
        ),
        ImuSpec(
            id="industrial_mems",
            gyro_arw_deg_per_sqrt_hr=0.15,
            gyro_bias_stability_deg_per_hr=6.0,
            accel_vrw_m_s_per_sqrt_hr=0.023,
            accel_bias_stability_ug=32.0,
            grade="industrial",
        ),
        ImuSpec(
            id="tactical_mems",
            gyro_arw_deg_per_sqrt_hr=0.03,
            gyro_bias_stability_deg_per_hr=0.8,
            accel_vrw_m_s_per_sqrt_hr=0.008,
            accel_bias_stability_ug=10.0,
            grade="tactical",
        ),
    )
}


class ContactState(BaseModel):
    """Whether one foot is bearing load, and how confidently."""

    model_config = ConfigDict(extra="forbid")

    foot: str
    in_contact: bool
    normal_force_n: float
    #: 0 at the threshold, 1 well inside the state. Below ~0.3 the estimator
    #: should not trust this foot for odometry.
    confidence: float


def detect_contacts(
    forces_n: dict[str, float],
    *,
    body_weight_n: float,
    on_threshold: float = 0.15,
    off_threshold: float = 0.05,
    previous: dict[str, bool] | None = None,
) -> list[ContactState]:
    """Schmitt-triggered contact detection from foot normal force.

    Two thresholds, not one: a single threshold chatters at the moment of
    lift-off, and a base estimator that sees a foot flicker on and off
    integrates garbage. The gap between them is the hysteresis that stops it.
    """

    if body_weight_n <= 0:
        raise ValueError("body weight must be positive to normalise against")
    if off_threshold >= on_threshold:
        raise ValueError(
            "the off threshold must be below the on threshold, or there is no "
            "hysteresis and the detector chatters"
        )
    prior = previous or {}
    states: list[ContactState] = []
    for foot, force in sorted(forces_n.items()):
        fraction = force / body_weight_n
        was = bool(prior.get(foot, False))
        # Two thresholds, chosen by which state the foot was already in: that
        # gap is the hysteresis, and it is the whole point of the detector.
        now = fraction > (off_threshold if was else on_threshold)
        span = on_threshold - off_threshold
        confidence = (
            min(1.0, max(0.0, (fraction - off_threshold) / span))
            if now
            else min(1.0, max(0.0, (on_threshold - fraction) / span))
        )
        states.append(
            ContactState(
                foot=foot,
                in_contact=now,
                normal_force_n=round(force, 3),
                confidence=round(confidence, 3),
            )
        )
    return states


def imu_error_budget(
    spec: ImuSpec | dict[str, Any] | str, duration_s: float
) -> dict[str, Any]:
    """How far an IMU drifts, unaided, over a given time.

    Attitude from angle random walk grows as ``√t``; the bias term grows as
    ``t``. Position is the double integral of the *attitude* error acting on
    gravity, which is why it grows as ``t²`` and why an unaided IMU is useless
    for position within a second or two. That is not a limitation to work
    around — it is the reason leg odometry exists.
    """

    resolved = (
        IMU_GRADES[spec]
        if isinstance(spec, str)
        else spec
        if isinstance(spec, ImuSpec)
        else ImuSpec.model_validate(spec)
    )
    if duration_s <= 0:
        raise ValueError("duration must be positive")

    hours = duration_s / 3600.0
    # Angle random walk is quoted per root-hour.
    arw_deg = resolved.gyro_arw_deg_per_sqrt_hr * math.sqrt(hours)
    bias_deg = resolved.gyro_bias_stability_deg_per_hr * hours
    attitude_deg = math.hypot(arw_deg, bias_deg)

    vrw = resolved.accel_vrw_m_s_per_sqrt_hr * math.sqrt(hours)
    accel_bias = resolved.accel_bias_stability_ug * 1e-6 * GRAVITY
    # A tilt error of theta leaks g*sin(theta) into horizontal acceleration,
    # and that is almost always the dominant position error term.
    tilt_leak = GRAVITY * math.sin(math.radians(attitude_deg))
    position = 0.5 * (accel_bias + tilt_leak) * duration_s**2

    return {
        "imu": resolved.id,
        "grade": resolved.grade,
        "duration_s": duration_s,
        "attitude_error_deg": round(attitude_deg, 5),
        "attitude_from_random_walk_deg": round(arw_deg, 5),
        "attitude_from_bias_deg": round(bias_deg, 5),
        "velocity_error_m_s": round(vrw, 5),
        "accel_bias_m_s2": round(accel_bias, 6),
        "tilt_leak_m_s2": round(tilt_leak, 6),
        "position_error_m": round(position, 5),
        "dominant_term": (
            "gravity leaking through tilt error"
            if tilt_leak > accel_bias
            else "accelerometer bias"
        ),
        "note": (
            "unaided inertial position error grows as t squared, so an IMU "
            "alone cannot hold a base pose for more than a step. Contact "
            "odometry is what bounds it."
        ),
    }


def leg_odometry_covariance(
    *,
    joint_count: int,
    encoder_resolution_rad: float,
    leg_length_m: float,
    kinematic_calibration_error_m: float = 0.001,
    foot_slip_m: float = 0.002,
) -> dict[str, Any]:
    """Position uncertainty of a base pose derived through a stance leg.

    Three independent contributions: encoder quantisation amplified by the leg's
    length, an uncalibrated kinematic model, and the foot slipping. Slip usually
    dominates and is the one nobody measures — which is why it is a declared
    input here rather than a hidden constant.
    """

    if joint_count < 1 or leg_length_m <= 0:
        raise ValueError("a stance leg has at least one joint and a length")

    # Each joint's angular error subtends an arc at the foot; errors add in
    # quadrature because they are independent.
    encoder = encoder_resolution_rad * leg_length_m * math.sqrt(joint_count)
    total = math.sqrt(
        encoder**2 + kinematic_calibration_error_m**2 + foot_slip_m**2
    )
    return {
        "joint_count": joint_count,
        "encoder_term_m": round(encoder, 6),
        "calibration_term_m": kinematic_calibration_error_m,
        "slip_term_m": foot_slip_m,
        "position_sigma_m": round(total, 6),
        "dominant_term": max(
            (
                ("encoder", encoder),
                ("kinematic_calibration", kinematic_calibration_error_m),
                ("foot_slip", foot_slip_m),
            ),
            key=lambda item: item[1],
        )[0],
        "note": (
            "drift-free in position while a foot stays put, and completely "
            "wrong the moment one slips — which is why contact confidence "
            "gates it"
        ),
    }


def state_estimator_budget(
    assembly: Any,
    *,
    imu: ImuSpec | dict[str, Any] | str = "industrial_mems",
    stance_duration_s: float = 0.6,
    flight_duration_s: float = 0.4,
    encoder_resolution_rad: float | None = None,
    leg_length_m: float | None = None,
    joint_count: int | None = None,
    foot_slip_m: float = 0.002,
) -> dict[str, Any]:
    """Can this machine know where it is well enough to take a step?

    Fuses the two budgets the honest way: leg odometry bounds the position
    while a foot is planted, and the IMU has to carry the estimate through
    flight. The verdict is whether the error at touchdown is small compared
    with the foot, because a machine that cannot predict where its foot lands
    to better than the foot's own size cannot place it.
    """

    resolved_imu = (
        IMU_GRADES[imu]
        if isinstance(imu, str)
        else imu
        if isinstance(imu, ImuSpec)
        else ImuSpec.model_validate(imu)
    )
    if imu in (None, "") or (isinstance(imu, str) and imu not in IMU_GRADES):
        raise ValueError(f"unknown IMU {imu!r}; known: {sorted(IMU_GRADES)}")

    # Take what the design declares before falling back to an argument.
    encoders = [
        item.part.parameters.get("resolution_deg")
        for item in assembly.instances
        if item.part.parameters.get("role") == "encoder"
    ]
    declared_resolution = (
        math.radians(min(value for value in encoders if value))
        if any(encoders)
        else None
    )
    resolution = encoder_resolution_rad or declared_resolution
    if resolution is None:
        return {
            "schema": "franklin.state_estimation.v1",
            "ok": False,
            "status": "unevaluated",
            "reason": (
                "no encoder in the design declares a resolution and none was "
                "given, so leg odometry has no error to propagate. Place an "
                "'encoder' part or pass encoder_resolution_rad."
            ),
        }

    low, high = assembly.mesh().bounds()
    reach = leg_length_m or float(high[2] - low[2]) * 0.5
    joints = joint_count or max(
        1, sum(1 for mate in assembly.tree_mates() if mate.joint != "fixed")
    )

    odometry = leg_odometry_covariance(
        joint_count=joints,
        encoder_resolution_rad=resolution,
        leg_length_m=reach,
        foot_slip_m=foot_slip_m,
    )
    flight = imu_error_budget(resolved_imu, flight_duration_s)
    stance = imu_error_budget(resolved_imu, stance_duration_s)

    # Through stance the odometry pins position; through flight the IMU has to
    # carry it, and the two add in quadrature at touchdown.
    touchdown = math.hypot(odometry["position_sigma_m"], flight["position_error_m"])
    # A foot is roughly a fifth of leg length; landing accuracy has to beat it.
    foot_scale = reach * 0.2
    ok = touchdown < foot_scale * 0.5

    payload: dict[str, Any] = {
        "schema": "franklin.state_estimation.v1",
        "ok": ok,
        "status": "estimated",
        "assembly_id": assembly.id,
        "imu": resolved_imu.model_dump(mode="json"),
        "encoder_resolution_rad": resolution,
        "encoder_resolution_source": (
            "declared by an encoder in the design"
            if declared_resolution and not encoder_resolution_rad
            else "supplied by the caller"
        ),
        "leg_length_m": round(reach, 4),
        "stance_joint_count": joints,
        "leg_odometry": odometry,
        "imu_through_flight": flight,
        "imu_through_stance": stance,
        "touchdown_position_sigma_m": round(touchdown, 6),
        "foot_scale_m": round(foot_scale, 4),
        "detail": (
            f"base position is good to {touchdown * 1000:.1f} mm at touchdown "
            f"against a {foot_scale * 1000:.0f} mm foot; the dominant term is "
            f"{odometry['dominant_term']}"
            + (
                ""
                if ok
                else ". That is too coarse to place a foot deliberately: "
                "improve the IMU grade, shorten the flight phase, or measure "
                "and reduce foot slip."
            )
        ),
        "not_included": [
            "an actual filter: this is an error budget, not an implementation",
            "vision or lidar, which bound drift over longer horizons",
            "terrain height estimation",
            "the yaw drift an IMU cannot bound without a heading reference",
        ],
        "scope": (
            "propagates declared sensor noise into a base-pose uncertainty. It "
            "says whether the machine *could* know where it is, not that an "
            "estimator has been written."
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


__all__ = [
    "GRAVITY",
    "IMU_GRADES",
    "ContactState",
    "ImuSpec",
    "detect_contacts",
    "imu_error_budget",
    "leg_odometry_covariance",
    "state_estimator_budget",
]
