"""Measured and declared curves that feed actuator sizing.

Drive friction, acceleration effort, and speed derating used to be bare
scalars added after a MuJoCo hold. This module is the evidence layer:

* effort-vs-speed and effort-vs-accel curves come from inverse dynamics on the
  articulated model (fidelity ``measured_from_sim``);
* torque-speed availability is still an authored / catalogue claim unless an
  electrical model exists (fidelity ``declared``), never a silent vendor table.

Missing curves stay missing — sizing reports them rather than inventing zeros.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

CurveFidelity = Literal[
    "measured_from_sim",
    "estimated_curve_fit",
    "declared",
    "missing",
]


class EffortSpeedPoint(BaseModel):
    """Joint effort resisting motion at one speed (SI)."""

    model_config = ConfigDict(extra="forbid")

    speed: float
    effort: float
    speed_unit: str  # "m/s" or "rad/s"
    effort_unit: str  # "N" or "N·m"


class EffortAccelPoint(BaseModel):
    """Inertial joint effort at one acceleration (SI)."""

    model_config = ConfigDict(extra="forbid")

    acceleration: float
    effort: float
    acceleration_unit: str
    effort_unit: str


class TorqueSpeedPoint(BaseModel):
    """Available motor torque (or fraction of holding) at one motor speed."""

    model_config = ConfigDict(extra="forbid")

    speed_rad_s: float
    #: Fraction of holding torque still available. Ignored when available_nm set.
    available_fraction: float | None = None
    available_nm: float | None = None

    def available(self, holding_nm: float) -> float:
        if self.available_nm is not None:
            return float(self.available_nm)
        if self.available_fraction is None:
            raise ValueError("torque-speed point needs available_nm or fraction")
        return holding_nm * float(self.available_fraction)


class EffortSpeedCurve(BaseModel):
    model_config = ConfigDict(extra="forbid")

    joint: str
    points: list[EffortSpeedPoint] = Field(default_factory=list)
    coulomb: float = 0.0
    viscous: float = 0.0
    fidelity: CurveFidelity = "missing"
    source: str = ""
    content_sha256: str = ""

    def effort_at(self, speed: float) -> float:
        if not self.points:
            return abs(self.coulomb) + abs(self.viscous) * abs(speed)
        ordered = sorted(self.points, key=lambda item: item.speed)
        speeds = [item.speed for item in ordered]
        efforts = [item.effort for item in ordered]
        if speed <= speeds[0]:
            return float(efforts[0])
        if speed >= speeds[-1]:
            return float(efforts[-1])
        return float(np.interp(speed, speeds, efforts))

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class EffortAccelCurve(BaseModel):
    model_config = ConfigDict(extra="forbid")

    joint: str
    points: list[EffortAccelPoint] = Field(default_factory=list)
    joint_inertia: float = 0.0
    fidelity: CurveFidelity = "missing"
    source: str = ""
    content_sha256: str = ""

    def effort_at(self, acceleration: float) -> float:
        if not self.points:
            return abs(self.joint_inertia * acceleration)
        ordered = sorted(self.points, key=lambda item: item.acceleration)
        accels = [item.acceleration for item in ordered]
        efforts = [item.effort for item in ordered]
        if acceleration <= accels[0]:
            return float(efforts[0])
        if acceleration >= accels[-1]:
            return float(efforts[-1])
        return float(np.interp(acceleration, accels, efforts))

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class TorqueSpeedCurve(BaseModel):
    model_config = ConfigDict(extra="forbid")

    motor: str
    points: list[TorqueSpeedPoint] = Field(default_factory=list)
    fidelity: CurveFidelity = "missing"
    source: str = ""
    content_sha256: str = ""

    def available_at(self, speed_rad_s: float, holding_nm: float) -> float:
        if not self.points:
            raise ValueError("torque-speed curve has no points")
        ordered = sorted(self.points, key=lambda item: item.speed_rad_s)
        speeds = [item.speed_rad_s for item in ordered]
        values = [item.available(holding_nm) for item in ordered]
        if speed_rad_s <= speeds[0]:
            return float(values[0])
        if speed_rad_s >= speeds[-1]:
            return float(values[-1])
        return float(np.interp(speed_rad_s, speeds, values))

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class JointDynamicsEvidence(BaseModel):
    """Per-joint measured curves used by ``size_drives``."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    gravity_effort: float = 0.0
    effort_unit: str = ""
    speed_curve: EffortSpeedCurve | None = None
    accel_curve: EffortAccelCurve | None = None
    torque_speed: TorqueSpeedCurve | None = None
    working_speed: float = 0.0
    operating_acceleration: float = 0.0
    motor_speed_rad_s: float = 0.0
    poses_used: int = 0

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def hash_curve_payload(payload: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def declared_torque_speed_curve(
    motor: str,
    *,
    speed_derating: float,
    working_motor_rad_s: float,
    holding_nm: float | None = None,
    explicit: list[TorqueSpeedPoint] | None = None,
) -> TorqueSpeedCurve:
    """Build a torque-speed curve from explicit points or a scalar derating.

    A scalar becomes a two-point declared curve (full holding at rest, derated
    at the working motor speed). That is still ``declared`` — not measured.
    """

    if explicit:
        points = list(explicit)
        source = "drive.torque_speed_curve"
    else:
        derate = max(min(float(speed_derating), 1.0), 0.05)
        omega = max(float(working_motor_rad_s), 0.0)
        points = [
            TorqueSpeedPoint(speed_rad_s=0.0, available_fraction=1.0),
            TorqueSpeedPoint(
                speed_rad_s=omega if omega > 0 else 1.0,
                available_fraction=derate,
            ),
        ]
        source = f"declared speed_derating={derate:.4g} expanded to two-point curve"
    digest = hash_curve_payload(
        {
            "motor": motor,
            "points": [item.model_dump(mode="json") for item in points],
            "holding_nm": holding_nm,
        }
    )
    return TorqueSpeedCurve(
        motor=motor,
        points=points,
        fidelity="declared",
        source=source,
        content_sha256=digest,
    )


@gated("drive_curves.fit_coulomb_viscous")
def fit_coulomb_viscous(speeds: list[float], efforts: list[float]) -> tuple[float, float]:
    """Least-squares Fc + B·|v| against measured |effort| at speeds."""

    if not speeds:
        return 0.0, 0.0
    abs_v = np.asarray([abs(v) for v in speeds], dtype=float)
    abs_e = np.asarray([abs(e) for e in efforts], dtype=float)
    if abs_v.size == 1:
        return float(abs_e[0]), 0.0
    # effort ≈ Fc + B * |v|
    a = np.column_stack([np.ones_like(abs_v), abs_v])
    try:
        coeffs, _, _, _ = np.linalg.lstsq(a, abs_e, rcond=None)
    except np.linalg.LinAlgError:
        return float(abs_e.mean()), 0.0
    coulomb = max(float(coeffs[0]), 0.0)
    viscous = max(float(coeffs[1]), 0.0)
    return coulomb, viscous


def joint_motor_speed_rad_s(
    *,
    joint_speed: float,
    transmission: str,
    lead_m: float,
    ratio: float,
    pulley_pitch_diameter_m: float,
    linear_m_per_motor_rad: float = 0.0,
) -> float:
    """Convert joint speed (m/s or rad/s) to motor shaft rad/s."""

    if transmission in {"ball_screw", "lead_screw"}:
        if lead_m <= 0:
            return 0.0
        # rev/s = v / lead; rad/s = 2π v / lead
        return abs(joint_speed) * 2.0 * math.pi / lead_m
    if transmission == "belt":
        if pulley_pitch_diameter_m <= 0:
            return 0.0
        return abs(joint_speed) * 2.0 / pulley_pitch_diameter_m
    if linear_m_per_motor_rad > 0.0:
        return abs(joint_speed) / linear_m_per_motor_rad
    return abs(joint_speed) * max(ratio, 1e-6)


__all__ = [
    "CurveFidelity",
    "EffortAccelCurve",
    "EffortAccelPoint",
    "EffortSpeedCurve",
    "EffortSpeedPoint",
    "JointDynamicsEvidence",
    "TorqueSpeedCurve",
    "TorqueSpeedPoint",
    "declared_torque_speed_curve",
    "fit_coulomb_viscous",
    "hash_curve_payload",
    "joint_motor_speed_rad_s",
]
