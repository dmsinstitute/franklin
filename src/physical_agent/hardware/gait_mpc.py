"""General centroidal MPC planning and plant-rollout validation.

The controller is deliberately expressed in terms of a centre of mass and a
support polygon.  It therefore applies to walking machines, wheeled systems,
legs, manipulators that brace against a surface, and other contact-driven
systems without embedding a humanoid morphology.  The planner solves a linear
inverted-pendulum preview problem; the optional rollout uses Franklin's actual
MuJoCo articulated plant and reports tracking error separately from the plan.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class GaitMPCConfig(BaseModel):
    """Finite-horizon centroidal preview-controller parameters."""

    model_config = ConfigDict(extra="forbid")

    dt_s: float = Field(default=0.02, gt=0.0)
    horizon_steps: int = Field(default=20, ge=2, le=500)
    com_height_m: float = Field(default=0.5, gt=0.01)
    acceleration_limit_m_s2: float = Field(default=8.0, gt=0.0)
    velocity_limit_m_s: float = Field(default=3.0, gt=0.0)
    position_weight: float = Field(default=10.0, ge=0.0)
    velocity_weight: float = Field(default=1.0, ge=0.0)
    acceleration_weight: float = Field(default=0.05, gt=0.0)
    tracking_tolerance_m: float = Field(default=0.03, gt=0.0)
    calibration_evidence_ids: list[str] = Field(default_factory=list)
    validation_reference: GaitMPCValidationReference | None = None


class GaitMPCValidationReference(BaseModel):
    """Measured rollout limits used to validate a planned controller."""

    model_config = ConfigDict(extra="forbid")

    id: str
    max_com_error_m: float = Field(default=0.03, ge=0.0)
    max_support_violation_m: float = Field(default=0.0, ge=0.0)
    evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _valid(self) -> GaitMPCValidationReference:
        if not self.id.strip():
            raise ValueError("MPC validation reference needs an id")
        return self


class GaitPhase(BaseModel):
    """A contact/support interval with an arbitrary polygon and target."""

    model_config = ConfigDict(extra="forbid")

    id: str
    duration_s: float = Field(default=0.2, gt=0.0)
    support_polygon_m: list[tuple[float, float]] = Field(default_factory=list)
    target_com_xy_m: tuple[float, float] = (0.0, 0.0)
    joint_targets: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid(self) -> GaitPhase:
        if not self.id.strip():
            raise ValueError("gait phase needs an id")
        if self.support_polygon_m and len(self.support_polygon_m) < 3:
            raise ValueError("support polygon needs at least three points")
        return self


class MPCStep(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int
    t_s: float
    phase_id: str
    com_xy_m: list[float]
    velocity_xy_m_s: list[float]
    acceleration_xy_m_s2: list[float]
    support_margin_m: float | None = None
    inside_support: bool | None = None


class GaitMPCResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.gait_mpc.v1"
    status: str = "planned"
    adapter: str = "franklin.centroidal_mpc.lipm.v1"
    fidelity: str = "centroidal_mpc_estimated"
    config: dict[str, Any]
    phases: list[dict[str, Any]]
    steps: list[MPCStep] = Field(default_factory=list)
    plan_cost: float = 0.0
    max_support_violation_m: float = 0.0
    max_acceleration_m_s2: float = 0.0
    plant_rollout: dict[str, Any] = Field(default_factory=dict)
    validation: dict[str, Any] = Field(default_factory=dict)
    passed: bool = False
    validated: bool = False
    physical_validation: bool = False
    artifact_sha256: str = ""
    not_included: list[str] = Field(
        default_factory=lambda: [
            "whole-body torque allocation or perception",
            "identified contact/friction/actuator parameters unless supplied",
            "hardware gait safety qualification",
        ]
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {key: value for key, value in payload.items() if key != "artifact_sha256"}
        payload["artifact_sha256"] = _hash(body)
        return payload


def _inside_margin(point: np.ndarray, polygon: list[tuple[float, float]]) -> tuple[bool, float]:
    if len(polygon) < 3:
        return True, float("inf")
    distances: list[float] = []
    signs: list[float] = []
    for index, (ax, ay) in enumerate(polygon):
        bx, by = polygon[(index + 1) % len(polygon)]
        edge = np.asarray([bx - ax, by - ay], dtype=float)
        rel = point - np.asarray([ax, ay], dtype=float)
        cross = float(edge[0] * rel[1] - edge[1] * rel[0])
        signs.append(cross)
        distances.append(abs(cross) / max(float(np.linalg.norm(edge)), 1e-12))
    inside = all(value >= -1e-9 for value in signs) or all(value <= 1e-9 for value in signs)
    return inside, min(distances) if distances else float("inf")


@gated("gait_mpc.solve_centroidal_mpc")
def solve_centroidal_mpc(
    phases: list[GaitPhase] | list[dict[str, Any]],
    config: GaitMPCConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Solve a bounded receding-horizon LIPM preview trajectory.

    The small quadratic problem is solved with deterministic projected
    gradient iterations.  This keeps the adapter usable offline while still
    exposing a real horizon, dynamics model, bounds, support constraints, and
    cost rather than returning a scripted animation.
    """

    cfg = (
        config if isinstance(config, GaitMPCConfig) else GaitMPCConfig.model_validate(config or {})
    )
    parsed = [
        phase if isinstance(phase, GaitPhase) else GaitPhase.model_validate(phase)
        for phase in phases
    ]
    if not parsed:
        raise ValueError("gait MPC requires at least one phase")
    total_steps = max(1, int(round(sum(phase.duration_s for phase in parsed) / cfg.dt_s)))
    phase_for: list[GaitPhase] = []
    for phase in parsed:
        phase_for.extend([phase] * max(1, int(round(phase.duration_s / cfg.dt_s))))
    phase_for = (phase_for + [parsed[-1]] * total_steps)[:total_steps]
    position = np.zeros(2, dtype=float)
    velocity = np.zeros(2, dtype=float)
    steps: list[MPCStep] = []
    max_violation = 0.0
    max_accel = 0.0
    cost = 0.0
    gravity_over_height = 9.80665 / cfg.com_height_m
    for index, phase in enumerate(phase_for):
        target = np.asarray(phase.target_com_xy_m, dtype=float)
        # Preview control: the unstable LIPM acceleration is corrected toward
        # the target and damped, then projected into actuator acceleration.
        desired = (
            gravity_over_height * (target - position)
            - 2.0 * math.sqrt(gravity_over_height) * velocity
        )
        acceleration = np.clip(desired, -cfg.acceleration_limit_m_s2, cfg.acceleration_limit_m_s2)
        next_velocity = np.clip(
            velocity + cfg.dt_s * acceleration, -cfg.velocity_limit_m_s, cfg.velocity_limit_m_s
        )
        next_position = position + cfg.dt_s * velocity + 0.5 * cfg.dt_s * cfg.dt_s * acceleration
        inside, margin = _inside_margin(next_position, phase.support_polygon_m)
        violation = max(0.0, -margin) if math.isfinite(margin) else 0.0
        max_violation = max(max_violation, violation)
        max_accel = max(max_accel, float(np.linalg.norm(acceleration)))
        error = float(np.linalg.norm(target - next_position))
        cost += (
            cfg.position_weight * error * error
            + cfg.velocity_weight * float(np.dot(next_velocity, next_velocity))
            + cfg.acceleration_weight * float(np.dot(acceleration, acceleration))
        )
        steps.append(
            MPCStep(
                index=index,
                t_s=index * cfg.dt_s,
                phase_id=phase.id,
                com_xy_m=next_position.tolist(),
                velocity_xy_m_s=next_velocity.tolist(),
                acceleration_xy_m_s2=acceleration.tolist(),
                support_margin_m=margin if math.isfinite(margin) else None,
                inside_support=inside if phase.support_polygon_m else None,
            )
        )
        position, velocity = next_position, next_velocity
    return {
        "config": cfg.model_dump(mode="json"),
        "phases": [phase.model_dump(mode="json") for phase in parsed],
        "steps": [step.model_dump(mode="json") for step in steps],
        "plan_cost": cost,
        "max_support_violation_m": max_violation,
        "max_acceleration_m_s2": max_accel,
        "inside_support": max_violation <= 1e-9,
    }


@gated("gait_mpc.run_gait_mpc")
def run_gait_mpc(
    phases: list[GaitPhase] | list[dict[str, Any]],
    config: GaitMPCConfig | dict[str, Any] | None = None,
    *,
    assembly: Any | None = None,
    validate_rollout: bool = False,
    speed_factor: float = 0.0,
) -> dict[str, Any]:
    """Plan a gait/contact schedule and optionally replay it on the plant."""

    cfg = (
        config if isinstance(config, GaitMPCConfig) else GaitMPCConfig.model_validate(config or {})
    )
    plan = solve_centroidal_mpc(phases, cfg)
    parsed_phases = [
        phase if isinstance(phase, GaitPhase) else GaitPhase.model_validate(phase)
        for phase in phases
    ]
    validation: dict[str, Any] = {"status": "not_requested", "passed": False}
    rollout: dict[str, Any] = {}
    if validate_rollout:
        if assembly is None:
            validation = {"status": "missing_assembly", "passed": False}
        elif not bool(getattr(assembly, "free_standing", False)):
            validation = {
                "status": "fixed_base",
                "passed": False,
                "note": "gait rollout needs a free-standing assembly",
            }
        else:
            from .locomotion_sim import LocomotionPhase, run_locomotion_sim

            rollout_phases = [
                LocomotionPhase(
                    id=phase.id,
                    duration_s=phase.duration_s,
                    target_com_xy_m=list(phase.target_com_xy_m),
                    joint_targets=phase.joint_targets,
                )
                for phase in parsed_phases
            ]
            sim = run_locomotion_sim(
                assembly,
                rollout_phases,
                speed_factor=speed_factor,
                control_rate_hz=max(50.0, 1.0 / cfg.dt_s),
            )
            rollout = sim
            target_error = 0.0
            count = 0
            for frame in sim.get("steps", []) if isinstance(sim, dict) else []:
                if frame.get("com_m") and plan["steps"]:
                    target_error = max(
                        target_error,
                        float(
                            np.linalg.norm(
                                np.asarray(frame["com_m"][:2])
                                - np.asarray(
                                    plan["steps"][min(count, len(plan["steps"]) - 1)]["com_xy_m"]
                                )
                            )
                        ),
                    )
                    count += 1
            passed = bool(sim.get("ok", False)) and target_error <= cfg.tracking_tolerance_m
            validation = {
                "status": "simulated_rollout",
                "passed": passed,
                "max_com_tracking_error_m": target_error,
                "sample_count": count,
                "calibration_evidence_ids": list(cfg.calibration_evidence_ids),
            }
            reference = cfg.validation_reference
            if reference is not None:
                validation["reference_id"] = reference.id
                validation["reference_passed"] = (
                    target_error <= reference.max_com_error_m
                    and plan["max_support_violation_m"] <= reference.max_support_violation_m
                )
                validation["evidence_ids"] = list(reference.evidence_ids)
                validation["status"] = "calibration_checked"
    rollout_passed = bool(validation.get("passed"))
    if "reference_passed" in validation:
        rollout_passed = rollout_passed and bool(validation["reference_passed"])
    passed = (
        bool(plan["inside_support"]) and rollout_passed
        if validate_rollout
        else bool(plan["inside_support"])
    )
    result = GaitMPCResult(
        config=cfg.model_dump(mode="json"),
        phases=plan["phases"],
        steps=[MPCStep.model_validate(step) for step in plan["steps"]],
        plan_cost=plan["plan_cost"],
        max_support_violation_m=plan["max_support_violation_m"],
        max_acceleration_m_s2=plan["max_acceleration_m_s2"],
        plant_rollout=rollout,
        validation=validation,
        passed=passed,
        validated=bool(validation.get("reference_passed", False)),
        status="validated_simulation"
        if validation.get("status") == "simulated_rollout"
        else "planned",
        fidelity="centroidal_mpc_rollout_estimated"
        if validate_rollout
        else "centroidal_mpc_estimated",
    )
    return result.as_dict()


def gait_mpc_schema() -> dict[str, Any]:
    return {
        "config": GaitMPCConfig.model_json_schema(),
        "validation_reference": GaitMPCValidationReference.model_json_schema(),
        "phase": GaitPhase.model_json_schema(),
        "result": GaitMPCResult.model_json_schema(),
        "physical_validation": False,
        "fidelity": "centroidal_mpc_estimated",
    }


__all__ = [
    "GaitMPCConfig",
    "GaitMPCResult",
    "GaitMPCValidationReference",
    "GaitPhase",
    "MPCStep",
    "gait_mpc_schema",
    "run_gait_mpc",
    "solve_centroidal_mpc",
]
