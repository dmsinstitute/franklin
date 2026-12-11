"""Contact-rich rigid-body simulation and calibration checks.

This is the general contact-dynamics seam used by system specifications.  It
uses the same articulated compiler as the ordinary motion path, but exposes
the contact solver settings, force traces, penetration, friction utilisation,
and disturbance response as a replayable artifact.  A MuJoCo result is still
an estimated plant result until a calibration reference is supplied and the
error bounds close; it never becomes physical validation by itself.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import re
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..sim.runtime import MuJoCoRuntime, SimulationTrace
from .assembly import Assembly


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class ContactCalibrationReference(BaseModel):
    """Measured contact quantities used to check a simulated contact plant."""

    model_config = ConfigDict(extra="forbid")

    id: str
    max_normal_force_n: float | None = None
    max_penetration_m: float | None = None
    max_force_error_fraction: float = Field(default=0.10, ge=0.0)
    max_penetration_error_m: float = Field(default=1e-4, ge=0.0)
    evidence_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _valid(self) -> ContactCalibrationReference:
        if not self.id.strip():
            raise ValueError("contact calibration reference needs an id")
        if self.max_normal_force_n is None and self.max_penetration_m is None:
            raise ValueError("contact calibration needs a force or penetration target")
        if self.max_normal_force_n is not None and self.max_normal_force_n <= 0:
            raise ValueError("max_normal_force_n must be positive")
        if self.max_penetration_m is not None and self.max_penetration_m < 0:
            raise ValueError("max_penetration_m cannot be negative")
        return self


class ContactDynamicsConfig(BaseModel):
    """Solver and disturbance configuration, with SI values at the boundary."""

    model_config = ConfigDict(extra="forbid")

    duration_s: float = Field(default=1.0, gt=0.0)
    frame_rate_hz: float = Field(default=100.0, gt=0.0)
    timestep_s: float = Field(default=0.002, gt=0.0)
    friction: float = Field(default=0.8, ge=0.0)
    torsional_friction: float = Field(default=0.02, ge=0.0)
    rolling_friction: float = Field(default=0.001, ge=0.0)
    restitution: float = Field(default=0.0, ge=0.0, le=1.0)
    solver_iterations: int = Field(default=100, ge=1, le=1000)
    solver_tolerance: float = Field(default=1e-8, gt=0.0)
    float_base: bool = True
    disturbance_force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    disturbance_at_s: float = Field(default=0.25, ge=0.0)
    disturbance_duration_s: float = Field(default=0.05, ge=0.0)
    calibration: ContactCalibrationReference | None = None
    seed: int = 0

    @model_validator(mode="after")
    def _disturbance_inside(self) -> ContactDynamicsConfig:
        if self.disturbance_at_s > self.duration_s:
            # Short regression runs are common; place the disturbance at the
            # midpoint rather than making a harmless duration change invalid.
            self.disturbance_at_s = max(0.0, self.duration_s * 0.5)
        return self


class ContactSample(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t: float
    body_a: str
    body_b: str
    position_m: list[float]
    distance_m: float
    normal_force_n: float
    tangential_force_n: float
    friction_utilisation: float
    ground: bool = False


class ContactDynamicsResult(BaseModel):
    """Contact simulation evidence and calibration comparison."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.contact_dynamics.v1"
    assembly_id: str
    backend: str = "mujoco"
    backend_version: str
    status: str = "simulated"
    fidelity: str = "contact_dynamics_estimated"
    solver: dict[str, Any] = Field(default_factory=dict)
    duration_s: float
    frame_count: int
    contact_count: int
    ground_contact_count: int
    max_normal_force_n: float
    max_penetration_m: float
    max_friction_utilisation: float
    peak_speed_m_s: float
    peak_disturbance_force_n: float
    samples: list[ContactSample] = Field(default_factory=list)
    calibration: dict[str, Any] = Field(default_factory=dict)
    passed: bool = False
    validated: bool = False
    physical_validation: bool = False
    simulation_trace: SimulationTrace | None = None
    artifact_sha256: str = ""
    not_included: list[str] = Field(
        default_factory=lambda: [
            "identified material/contact parameters unless calibration is supplied",
            "compliance, wear, contamination, and manufacturing variation",
            "hardware or safety qualification",
        ]
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {key: value for key, value in payload.items() if key != "artifact_sha256"}
        payload["artifact_sha256"] = _hash(body)
        return payload


def _configure_xml(xml: str, config: ContactDynamicsConfig) -> str:
    """Apply contact settings without changing the authoritative compiler."""

    friction = (
        f'friction="{config.friction:.9g} {config.torsional_friction:.9g} '
        f'{config.rolling_friction:.9g}"'
    )
    xml = xml.replace('friction="0.9 0.02 0.001"', friction)
    # MuJoCo expresses impact response through solref rather than a literal
    # coefficient of restitution.  Use a documented damping-ratio mapping and
    # report it as estimated solver configuration, never as measured material
    # restitution.
    damping_ratio = max(0.1, 1.0 - config.restitution)
    solref = f"{max(config.timestep_s * 2.0, 1e-4):.9g} {damping_ratio:.9g}"
    xml = xml.replace(
        '  <compiler angle="radian"/>',
        '  <compiler angle="radian"/>\n'
        f'  <default><geom solref="{solref}" solimp="0.9 0.95 0.001"/></default>',
        1,
    )
    xml = re.sub(
        r"<option\s+([^>]*?)/>",
        lambda match: (
            "<option "
            + re.sub(
                r"\s*(timestep|iterations|tolerance|cone|integrator)=\"[^\"]*\"", "", match.group(1)
            )
            + f' timestep="{config.timestep_s:.9g}" iterations="{config.solver_iterations}" '
            + f'tolerance="{config.solver_tolerance:.9g}" cone="elliptic" '
            + 'integrator="implicitfast"/>'
        ),
        xml,
        count=1,
        flags=re.DOTALL,
    )
    return xml


@gated("contact_dynamics.run_contact_dynamics")
def run_contact_dynamics(
    assembly: Assembly,
    config: ContactDynamicsConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run a deterministic contact-rich MuJoCo rollout.

    Contacts are read from MuJoCo's solver state, including normal and
    tangential force.  The result is useful for comparing candidates and for
    calibration, but remains estimated until the calibration reference closes.
    """

    import mujoco

    from .articulated import compile_articulated

    resolved = (
        config
        if isinstance(config, ContactDynamicsConfig)
        else ContactDynamicsConfig.model_validate(config or {})
    )
    np.random.seed(resolved.seed)
    xml, _compile_report, _local_frames = compile_articulated(
        assembly, float_base=resolved.float_base, with_floor=True
    )
    runtime = MuJoCoRuntime(
        _configure_xml(xml, resolved), adapter="mujoco_contact_dynamics_v1"
    )
    runtime.reset(seed=resolved.seed)
    model = runtime.model
    data = runtime.data
    runtime.forward()
    runtime.mark_initial_state()
    root_body = 1 if resolved.float_base and model.nbody > 1 else -1
    steps = max(1, int(round(resolved.duration_s / model.opt.timestep)))
    interval = max(1, int(round(1.0 / (resolved.frame_rate_hz * model.opt.timestep))))
    samples: list[ContactSample] = []
    contact_count = 0
    ground_count = 0
    max_force = 0.0
    max_penetration = 0.0
    max_friction_util = 0.0
    peak_speed = 0.0
    peak_disturbance = float(np.linalg.norm(np.asarray(resolved.disturbance_force_n, dtype=float)))

    for step in range(steps):
        t = step * float(model.opt.timestep)
        if (
            root_body >= 0
            and resolved.disturbance_at_s
            <= t
            < resolved.disturbance_at_s + resolved.disturbance_duration_s
        ):
            data.xfrc_applied[root_body, :3] = np.asarray(resolved.disturbance_force_n, dtype=float)
        elif root_body >= 0:
            data.xfrc_applied[root_body, :3] = 0.0
        if step % interval == 0:
            speed = (
                float(np.linalg.norm(np.asarray(data.qvel[:3], dtype=float)))
                if data.qvel.size >= 3
                else 0.0
            )
            peak_speed = max(peak_speed, speed)
            for index in range(int(data.ncon)):
                contact = data.contact[index]
                force = np.zeros(6, dtype=float)
                mujoco.mj_contactForce(model, data, index, force)
                normal = abs(float(force[0]))
                tangent = float(np.linalg.norm(force[1:3]))
                util = tangent / max(resolved.friction * normal, 1e-9)
                body_a = int(model.geom_bodyid[contact.geom1])
                body_b = int(model.geom_bodyid[contact.geom2])
                name_a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_a) or "world"
                name_b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_b) or "world"
                ground = name_a == "world" or name_b == "world"
                penetration = max(0.0, -float(contact.dist))
                sample = ContactSample(
                    t=round(t, 9),
                    body_a=name_a,
                    body_b=name_b,
                    position_m=[float(value) for value in contact.pos],
                    distance_m=float(contact.dist),
                    normal_force_n=normal,
                    tangential_force_n=tangent,
                    friction_utilisation=util,
                    ground=ground,
                )
                samples.append(sample)
                contact_count += 1
                ground_count += int(ground)
                max_force = max(max_force, normal)
                max_penetration = max(max_penetration, penetration)
                max_friction_util = max(max_friction_util, util)
        runtime.step()

    calibration: dict[str, Any] = {}
    passed = False
    fidelity = "contact_dynamics_estimated"
    if resolved.calibration is not None:
        reference = resolved.calibration
        force_ok = reference.max_normal_force_n is None or (
            abs(max_force - reference.max_normal_force_n) / max(reference.max_normal_force_n, 1e-9)
            <= reference.max_force_error_fraction
        )
        penetration_ok = reference.max_penetration_m is None or (
            abs(max_penetration - reference.max_penetration_m) <= reference.max_penetration_error_m
        )
        passed = force_ok and penetration_ok
        fidelity = "contact_dynamics_calibration_checked"
        calibration = {
            "reference_id": reference.id,
            "force_ok": force_ok,
            "penetration_ok": penetration_ok,
            "evidence_ids": list(reference.evidence_ids),
            "passed": passed,
        }

    result = ContactDynamicsResult(
        assembly_id=assembly.id,
        backend_version=str(mujoco.__version__),
        fidelity=fidelity,
        solver={
            "timestep_s": float(model.opt.timestep),
            "iterations": int(model.opt.iterations),
            "tolerance": float(model.opt.tolerance),
            "friction": resolved.friction,
            "restitution": resolved.restitution,
        },
        duration_s=resolved.duration_s,
        frame_count=max(1, steps // interval),
        contact_count=contact_count,
        ground_contact_count=ground_count,
        max_normal_force_n=max_force,
        max_penetration_m=max_penetration,
        max_friction_utilisation=max_friction_util,
        peak_speed_m_s=peak_speed,
        peak_disturbance_force_n=peak_disturbance,
        samples=samples[-2000:],
        calibration=calibration,
        passed=passed,
        validated=bool(calibration.get("passed", False)),
        simulation_trace=runtime.trace(),
    )
    return result.as_dict()


def contact_dynamics_schema() -> dict[str, Any]:
    return {
        "config": ContactDynamicsConfig.model_json_schema(),
        "calibration_reference": ContactCalibrationReference.model_json_schema(),
        "result": ContactDynamicsResult.model_json_schema(),
        "physical_validation": False,
        "fidelity": "contact_dynamics_estimated",
    }


__all__ = [
    "ContactCalibrationReference",
    "ContactDynamicsConfig",
    "ContactDynamicsResult",
    "ContactSample",
    "contact_dynamics_schema",
    "run_contact_dynamics",
]
