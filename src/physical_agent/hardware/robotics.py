"""Can the motor drive it, and can the machine you drew do the job?

Two questions stand between "a jointed assembly resolves" and "a robot you
would build", and neither can be answered from geometry alone.

**Sizing.** Gravity holding effort and joint inertia come from MuJoCo. Drive
coulomb / viscous scalars are compiled into the articulated model
(``frictionloss`` / ``damping``); inverse dynamics then measures
effort-vs-speed and effort-vs-accel curves. Torque-speed availability remains
a declared curve (scalar derating expands to two points) until an electrical
model exists — never a silent vendor table.

**Proof.** A placement task closes the design loop: name a part and a world
position, let the machine try to put it there, and judge from where the
simulator says it ended up.

Still absent, and the reports say so: thermal limits, resonance, hardware-
calibrated friction, and measured motor pull-out curves.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..sim.runtime import MuJoCoRuntime
from .assembly import Assembly
from .drive_curves import (
    CurveFidelity,
    EffortAccelCurve,
    EffortAccelPoint,
    EffortSpeedCurve,
    EffortSpeedPoint,
    JointDynamicsEvidence,
    TorqueSpeedPoint,
    declared_torque_speed_curve,
    fit_coulomb_viscous,
    hash_curve_payload,
    joint_motor_speed_rad_s,
)
from .motion import motion_axes, pose_grid

#: Assumed efficiency when a drive does not state one. Ball screws run high,
#: lead screws far lower; naming it in the report keeps the number arguable.
DEFAULT_EFFICIENCY = 0.90

#: Safety factor a drive should keep in hand over its measured peak.
DEFAULT_DESIGN_MARGIN = 1.5


class Drive(BaseModel):
    """What actuates a joint, and through what.

    ``coulomb_friction`` / ``viscous_friction`` are authoring inputs compiled
    into the MuJoCo joint so sizing can measure effort-speed curves.
    ``acceleration`` is the design operating acceleration used to read the
    measured effort-accel curve. ``speed_derating`` or ``torque_speed_curve``
    declare available torque vs motor speed (fidelity ``declared``).
    """

    model_config = ConfigDict(extra="forbid")

    joint: str
    motor: str
    #: ``ball_screw`` and ``lead_screw`` need a lead; ``direct`` and ``belt``
    #: use ``ratio`` and ``pulley_pitch_diameter_m``.
    transmission: str = "direct"
    lead_m: float = 0.0
    pulley_pitch_diameter_m: float = 0.0
    ratio: float = 1.0
    efficiency: float = DEFAULT_EFFICIENCY
    #: Constant resisting torque or force at the joint — seal drag, preload,
    #: way friction. Compiled into MJCF ``frictionloss``.
    coulomb_friction: float = 0.0
    #: Resisting effort per unit joint speed, N·s/m or N·m·s/rad. Compiled
    #: into MJCF joint ``damping`` when positive.
    viscous_friction: float = 0.0
    #: Fraction of the cycle the drive is working. Stepper torque falls with
    #: speed and windings heat, so a motor run continuously cannot be sized on
    #: its holding figure.
    duty_cycle: float = 1.0
    #: Fraction of holding torque still available at the working speed when no
    #: explicit ``torque_speed_curve`` is given. Expanded to a two-point
    #: declared curve at sizing time.
    speed_derating: float = 1.0
    #: Joint acceleration the drive must produce, rad/s^2 or m/s^2. Selects the
    #: operating point on the measured effort-accel curve.
    acceleration: float = 0.0
    #: Optional declared motor torque-speed points (SI rad/s on the shaft).
    torque_speed_curve: list[TorqueSpeedPoint] = Field(default_factory=list)
    #: Rated shaft torque supplied directly by an actuation program. When
    #: absent, sizing continues to read ``holding_nm`` from the placed motor.
    rated_torque_nm: float | None = None
    rated_torque_status: Literal["manufacturer", "measured", "estimated", "declared", "missing"] = (
        "missing"
    )
    #: Continuous / RMS shaft torque when manufacturer or measured evidence
    #: exists. Absent means continuous-duty checks stay ``missing``.
    continuous_torque_nm: float | None = None
    continuous_torque_status: Literal[
        "manufacturer", "measured", "estimated", "declared", "missing"
    ] = "missing"
    #: ``motor`` = continuous compared to motor-shaft RMS; ``joint_output`` =
    #: continuous compared to joint RMS (transmission manufacturer continuous).
    continuous_reference: Literal["motor", "joint_output"] = "motor"
    #: Metres of linear output per motor radian for a compiled rotary-to-linear
    #: transmission (screw, spool, rack, or an agent-defined equivalent).
    linear_m_per_motor_rad: float = 0.0
    #: Reflected actuator/transmission inertia at the joint coordinate.
    reflected_inertia: float = 0.0
    #: Per-drive simulated position loop. ``None`` retains the adapter default.
    position_gain: float | None = None
    effort_limit: float | None = None
    #: Equivalent joint-side series elasticity. These are estimates until the
    #: physical spring and damping curve are measured.
    series_stiffness: float | None = None
    series_damping: float | None = None
    actuation_program_id: str | None = None
    binding_id: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def available_torque_nm(
        self,
        holding_nm: float,
        *,
        motor_speed_rad_s: float = 0.0,
    ) -> float:
        """What the motor can deliver at a motor speed, after duty.

        Uses the declared torque-speed curve (or a two-point expansion of
        ``speed_derating``). Duty still scales intermittent capability.
        """

        curve = declared_torque_speed_curve(
            self.motor,
            speed_derating=self.speed_derating,
            working_motor_rad_s=motor_speed_rad_s,
            holding_nm=holding_nm,
            explicit=list(self.torque_speed_curve) or None,
        )
        continuous = curve.available_at(motor_speed_rad_s, holding_nm)
        duty = max(min(self.duty_cycle, 1.0), 0.05)
        intermittent = min(1.0 / math.sqrt(duty), 2.0)
        return continuous * intermittent

    def motor_torque_nm(self, joint_effort: float) -> float:
        """Motor torque needed for a joint force (N) or torque (N·m)."""

        efficiency = max(self.efficiency, 1e-3)
        if self.transmission in {"ball_screw", "lead_screw"}:
            if self.lead_m <= 0:
                raise ValueError(
                    f"drive on {self.joint!r} is a {self.transmission} and needs lead_m"
                )
            # A screw converts force to torque: T = F·L / (2·pi·eta).
            return abs(joint_effort) * self.lead_m / (2 * math.pi * efficiency)
        if self.transmission == "belt":
            if self.pulley_pitch_diameter_m <= 0:
                raise ValueError(
                    f"drive on {self.joint!r} is a belt and needs pulley_pitch_diameter_m"
                )
            return abs(joint_effort) * (self.pulley_pitch_diameter_m / 2.0) / efficiency
        if self.linear_m_per_motor_rad > 0.0:
            return abs(joint_effort) * self.linear_m_per_motor_rad / efficiency
        return abs(joint_effort) / (max(self.ratio, 1e-6) * efficiency)


class DriveSizing(BaseModel):
    """Measured demand on one drive against what its motor can give."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    motor: str
    transmission: str
    peak_joint_effort: float
    joint_effort_unit: str
    #: The three contributions, so a number can be argued with.
    gravity_effort: float = 0.0
    inertia_effort: float = 0.0
    joint_inertia: float = 0.0
    required_torque_nm: float
    #: Holding torque from the catalogue, before derating.
    rated_torque_nm: float
    #: What the motor can actually give at this speed and duty.
    available_torque_nm: float = 0.0
    friction_effort: float = 0.0
    utilisation: float
    margin: float
    passed: bool
    #: True when the joint followed the commanded hold. When it did not, the
    #: measured force is the servo's gain times a large error rather than a
    #: load, so the requirement below is a *lower bound* and nothing more.
    tracked: bool = True
    tracking_error: float = 0.0
    detail: str = ""
    friction_fidelity: CurveFidelity = "missing"
    accel_fidelity: CurveFidelity = "missing"
    torque_speed_fidelity: CurveFidelity = "missing"
    working_speed: float = 0.0
    motor_speed_rad_s: float = 0.0
    #: Duty-weighted RMS motor demand vs continuous rating (when present).
    rms_required_torque_nm: float | None = None
    continuous_torque_nm: float | None = None
    continuous_torque_status: str = "missing"
    continuous_margin: float | None = None
    continuous_passed: bool | None = None
    #: Hashes and curve summaries so a sizing number can be re-checked.
    evidence: dict[str, Any] = Field(default_factory=dict)

    @property
    def bound(self) -> str:
        return "measured" if self.tracked else "lower bound (joint stalled)"

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SizingReport(BaseModel):
    """Actuator sizing across a design."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    passed: bool = True
    design_margin: float = DEFAULT_DESIGN_MARGIN
    drives: list[DriveSizing] = Field(default_factory=list)
    undeclared_joints: list[str] = Field(default_factory=list)
    poses_evaluated: int = 0
    poses_skipped_in_contact: int = 0
    #: Contact-free Christoffel inverse dynamics at the probe pose (estimated).
    #: Does not replace MuJoCo hold/effort-curve sizing; informational only.
    geometric_oracle: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["method"] = "hold_gravity_plus_inverse_dynamics_effort_curves"
        payload["not_included"] = [
            "declared torque-speed (not measured pull-out)",
            "nonlinear I²t and winding-temperature rise",
            "microstepping losses",
            "belt stretch, backlash, and windup",
            "shock and resonance bounds",
            "hardware-calibrated friction (sim joint model only)",
        ]
        if any(
            item.continuous_torque_status == "missing" for item in self.drives
        ):
            payload["not_included"].insert(
                1,
                "continuous-duty limit (missing evidence on one or more drives)",
            )
        payload["physical_validation"] = False
        return payload

    def to_markdown(self) -> str:
        lines = [
            f"# Actuator sizing — {self.assembly_id}",
            "",
            "| | Joint | Motor | Peak | Required | Available | Use |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: |",
        ]
        for item in self.drives:
            lines.append(
                f"| {'PASS' if item.passed else 'FAIL'} | {item.joint} | "
                f"{item.motor} | {item.peak_joint_effort:.2f} "
                f"{item.joint_effort_unit} | {item.required_torque_nm:.3f} N·m | "
                f"{item.available_torque_nm:.3f} N·m | "
                f"{item.utilisation * 100:.0f}% |"
            )
        lines += [
            "",
            f"Design margin {self.design_margin:g}x. Gravity is held across "
            "reachable poses; friction and acceleration effort come from "
            "inverse-dynamics curves on the articulated model. Available torque "
            "uses a declared torque-speed curve (or scalar derating expanded to "
            "two points), not a measured pull-out.",
            "",
        ]
        return "\n".join(lines)


class TaskAttempt(BaseModel):
    """One attempt by an authored machine to put a part somewhere."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    subject: str
    target_m: list[float]
    tolerance_m: float
    commanded: dict[str, float] = Field(default_factory=dict)
    reachable: bool = False
    achieved_m: list[float] = Field(default_factory=list)
    residual_m: float = math.inf
    passed: bool = False
    settled: bool = False
    self_collisions: int = 0
    backend: str = "mujoco"
    backend_version: str = ""
    failure: str = ""
    frames: int = 0
    path_checked: bool = False
    path_collision_free: bool = False
    path_samples: int = 0
    path_method: str = ""
    path_failure: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["physical_validation"] = False
        payload["scope_note"] = (
            "The verdict is the distance between the target and where the "
            "simulator put the part. Kinematic reachability is searched on the "
            "declared joint limits; the connecting geodesic is sampled under "
            "the mass-matrix metric before dynamics run. Continuous path "
            "clearance is unproven — sample count is reported."
        )
        return payload


def get_drives(assembly: Assembly) -> list[Drive]:
    return [Drive.model_validate(item) for item in assembly.parameter_records.get("drives", [])]


@gated("robotics.set_drives")
def set_drives(assembly: Assembly, drives: list[Drive]) -> None:
    assembly.parameter_records["drives"] = [item.as_dict() for item in drives]


@gated("robotics.add_drive")
def add_drive(assembly: Assembly, drive: Drive) -> None:
    existing = [item for item in get_drives(assembly) if item.joint != drive.joint]
    set_drives(assembly, [*existing, drive])


def _rated_torque(assembly: Assembly, drive: Drive) -> tuple[float, str]:
    if drive.rated_torque_nm is not None:
        return (
            float(drive.rated_torque_nm),
            f"{drive.motor} ({drive.rated_torque_status})",
        )
    try:
        part = assembly.instance(drive.motor).part
    except KeyError:
        return 0.0, f"no instance {drive.motor!r}"
    rated = part.parameters.get("holding_nm")
    if rated:
        return float(rated), part.name
    return 0.0, f"{part.name} declares no holding torque"


def _apply_pose(
    data: Any,
    pose: dict[str, float],
    qpos_address: dict[str, int],
) -> None:
    for name, address in qpos_address.items():
        data.qpos[address] = pose.get(name, 0.0)
    data.qvel[:] = 0.0
    data.qacc[:] = 0.0


def _measure_effort_curves(
    model: Any,
    data: Any,
    *,
    joint_id: str,
    dof: int,
    pose: dict[str, float],
    qpos_address: dict[str, int],
    working_speed: float,
    operating_accel: float,
    mass_matrix_inertia: float,
    effort_unit: str,
    speed_unit: str,
) -> tuple[EffortSpeedCurve, EffortAccelCurve]:
    """Inverse-dynamics effort-vs-speed and effort-vs-accel at one pose."""

    import mujoco

    _apply_pose(data, pose, qpos_address)
    mujoco.mj_inverse(model, data)
    gravity_effort = float(data.qfrc_inverse[dof])

    speed_span = max(abs(working_speed), 1e-3)
    speed_samples = [
        0.0,
        0.25 * speed_span,
        0.5 * speed_span,
        1.0 * speed_span,
        1.5 * speed_span,
    ]
    speed_points: list[EffortSpeedPoint] = []
    speed_efforts: list[float] = []
    for speed in speed_samples:
        _apply_pose(data, pose, qpos_address)
        data.qvel[dof] = speed
        mujoco.mj_inverse(model, data)
        # Subtract gravity at rest so the curve is friction / viscous only.
        effort = float(data.qfrc_inverse[dof]) - gravity_effort
        speed_efforts.append(effort)
        speed_points.append(
            EffortSpeedPoint(
                speed=float(speed),
                effort=float(abs(effort)),
                speed_unit=speed_unit,
                effort_unit=effort_unit,
            )
        )
    coulomb, viscous = fit_coulomb_viscous(speed_samples, speed_efforts)
    speed_payload = {
        "joint": joint_id,
        "points": [item.model_dump(mode="json") for item in speed_points],
        "coulomb": coulomb,
        "viscous": viscous,
    }
    speed_curve = EffortSpeedCurve(
        joint=joint_id,
        points=speed_points,
        coulomb=coulomb,
        viscous=viscous,
        fidelity="measured_from_sim",
        source="mujoco.mj_inverse effort-vs-speed (gravity subtracted)",
        content_sha256=hash_curve_payload(speed_payload),
    )

    accel_span = max(abs(operating_accel), 1e-3)
    accel_samples = [
        0.0,
        0.25 * accel_span,
        0.5 * accel_span,
        1.0 * accel_span,
        1.5 * accel_span,
    ]
    accel_points: list[EffortAccelPoint] = []
    for accel in accel_samples:
        _apply_pose(data, pose, qpos_address)
        data.qacc[dof] = accel
        mujoco.mj_inverse(model, data)
        effort = float(data.qfrc_inverse[dof]) - gravity_effort
        accel_points.append(
            EffortAccelPoint(
                acceleration=float(accel),
                effort=float(abs(effort)),
                acceleration_unit=f"{speed_unit}/s",
                effort_unit=effort_unit,
            )
        )
    # Prefer the engine mass matrix; fall back to a fit through the origin.
    joint_inertia = mass_matrix_inertia
    if joint_inertia <= 0.0 and operating_accel > 0.0:
        nonzero = [
            (item.acceleration, item.effort) for item in accel_points if item.acceleration > 1e-9
        ]
        if nonzero:
            joint_inertia = float(sum(e / a for a, e in nonzero) / len(nonzero))
    accel_payload = {
        "joint": joint_id,
        "points": [item.model_dump(mode="json") for item in accel_points],
        "joint_inertia": joint_inertia,
    }
    accel_curve = EffortAccelCurve(
        joint=joint_id,
        points=accel_points,
        joint_inertia=joint_inertia,
        fidelity="measured_from_sim",
        source="mujoco.mj_inverse effort-vs-accel (gravity subtracted)",
        content_sha256=hash_curve_payload(accel_payload),
    )
    return speed_curve, accel_curve


@gated("physical_agent.hardware.robotics.size_drives")
def size_drives(
    assembly: Assembly,
    *,
    design_margin: float = DEFAULT_DESIGN_MARGIN,
    duration_s: float = 1.5,
    hold_samples: int = 5,
    samples: int = 4000,
) -> SizingReport:
    """Hold poses for gravity, then measure friction/accel via inverse dynamics."""

    import mujoco

    from .articulated import compile_articulated

    report = SizingReport(assembly_id=assembly.id, design_margin=design_margin)
    drives = {item.joint: item for item in get_drives(assembly)}
    axes = motion_axes(assembly)
    report.undeclared_joints = sorted(
        axis.instance_id for axis in axes if axis.instance_id not in drives
    )
    if not drives:
        return report

    # Drives are already wired into MJCF frictionloss/damping by compile.
    model_xml, _, _ = compile_articulated(assembly, samples=samples)
    runtime = MuJoCoRuntime(model_xml, adapter="mujoco_drive_sizing_v1")
    model = runtime.model
    data = runtime.data

    # Worst-case *holding* torque across the reachable poses.
    #
    # Sweeping a joint limit to limit and reading the peak measures whatever
    # the machine ran into on the way: an arm's shoulder swings its own reach
    # through the floor near its lower stop, and the servo fighting that
    # contact reported 400 N·m for a 2 kg arm. Holding each pose instead gives
    # the gravity load, which is the number that sizes a drive — and poses the
    # design cannot occupy are skipped rather than silently included.
    actuator_ids: dict[str, int] = {}
    qpos_address: dict[str, int] = {}
    for axis in axes:
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{axis.instance_id}")
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"a_{axis.instance_id}")
        if joint < 0 or actuator < 0:
            continue
        actuator_ids[axis.instance_id] = actuator
        qpos_address[axis.instance_id] = int(model.jnt_qposadr[joint])

    peaks = dict.fromkeys(actuator_ids, 0.0)
    inertias = dict.fromkeys(actuator_ids, 0.0)
    lags = dict.fromkeys(actuator_ids, 0.0)
    dof_address = {
        name: int(
            model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{name}")]
        )
        for name in actuator_ids
    }
    full_mass = np.zeros((model.nv, model.nv))
    hold_steps = max(20, int(0.25 / model.opt.timestep))
    evaluated = 0
    skipped = 0
    probe_pose: dict[str, float] | None = None

    for pose in pose_grid(axes, hold_samples):
        for name, address in qpos_address.items():
            value = pose.get(name, 0.0)
            data.qpos[address] = value
            data.ctrl[actuator_ids[name]] = value
        data.qvel[:] = 0.0
        runtime.forward()
        if int(data.ncon) > 0:
            # Touching something at this pose, so any force read here is a
            # contact reaction rather than a load.
            skipped += 1
            continue
        for _ in range(hold_steps):
            runtime.step()
        if int(data.ncon) > 0:
            skipped += 1
            continue
        evaluated += 1
        if probe_pose is None:
            probe_pose = {name: float(pose.get(name, 0.0)) for name in qpos_address}
        # Joint-space inertia at this pose, from the engine's own mass matrix.
        mujoco.mj_fullM(model, data, full_mass)
        for name, actuator in actuator_ids.items():
            peaks[name] = max(peaks[name], abs(float(data.actuator_force[actuator])))
            index = dof_address[name]
            inertias[name] = max(inertias[name], float(full_mass[index, index]))
            lags[name] = max(
                lags[name],
                abs(float(data.qpos[qpos_address[name]]) - float(pose.get(name, 0.0))),
            )

    report.poses_evaluated = evaluated
    report.poses_skipped_in_contact = skipped
    if evaluated == 0 or probe_pose is None:
        report.passed = False
        return report

    by_id = {axis.instance_id: axis for axis in axes}
    for joint_id, drive in sorted(drives.items()):
        axis = by_id.get(joint_id)
        if axis is None:
            report.drives.append(
                DriveSizing(
                    joint=joint_id,
                    motor=drive.motor,
                    transmission=drive.transmission,
                    peak_joint_effort=0.0,
                    joint_effort_unit="",
                    required_torque_nm=0.0,
                    rated_torque_nm=0.0,
                    utilisation=0.0,
                    margin=0.0,
                    passed=False,
                    detail=f"{joint_id!r} is not a joint in this design",
                )
            )
            report.passed = False
            continue
        if joint_id not in dof_address:
            report.drives.append(
                DriveSizing(
                    joint=joint_id,
                    motor=drive.motor,
                    transmission=drive.transmission,
                    peak_joint_effort=0.0,
                    joint_effort_unit="",
                    required_torque_nm=0.0,
                    rated_torque_nm=0.0,
                    utilisation=0.0,
                    margin=0.0,
                    passed=False,
                    detail=f"{joint_id!r} has no articulated joint to measure",
                )
            )
            report.passed = False
            continue

        unit = "N" if axis.kind == "prismatic" else "N·m"
        speed_unit = "m/s" if axis.kind == "prismatic" else "rad/s"
        working_speed = axis.travel / max(duration_s, 1e-3)
        speed_curve, accel_curve = _measure_effort_curves(
            model,
            data,
            joint_id=joint_id,
            dof=dof_address[joint_id],
            pose=probe_pose,
            qpos_address=qpos_address,
            working_speed=working_speed,
            operating_accel=drive.acceleration,
            mass_matrix_inertia=inertias.get(joint_id, 0.0),
            effort_unit=unit,
            speed_unit=speed_unit,
        )

        gravity = peaks.get(joint_id, 0.0)
        # Read friction from the measured curve — do not also add Drive.coulomb
        # / viscous scalars (those are already in the MJCF joint model).
        friction = speed_curve.effort_at(working_speed)
        inertia_effort = accel_curve.effort_at(drive.acceleration)
        inertia = accel_curve.joint_inertia
        peak = gravity + inertia_effort + friction

        motor_speed = joint_motor_speed_rad_s(
            joint_speed=working_speed,
            transmission=drive.transmission,
            lead_m=drive.lead_m,
            ratio=drive.ratio,
            pulley_pitch_diameter_m=drive.pulley_pitch_diameter_m,
            linear_m_per_motor_rad=drive.linear_m_per_motor_rad,
        )
        torque_curve = declared_torque_speed_curve(
            drive.motor,
            speed_derating=drive.speed_derating,
            working_motor_rad_s=motor_speed,
            explicit=list(drive.torque_speed_curve) or None,
        )
        evidence = JointDynamicsEvidence(
            joint=joint_id,
            gravity_effort=gravity,
            effort_unit=unit,
            speed_curve=speed_curve,
            accel_curve=accel_curve,
            torque_speed=torque_curve,
            working_speed=working_speed,
            operating_acceleration=drive.acceleration,
            motor_speed_rad_s=motor_speed,
            poses_used=1,
        )

        try:
            required = drive.motor_torque_nm(peak)
        except ValueError as exc:
            report.drives.append(
                DriveSizing(
                    joint=joint_id,
                    motor=drive.motor,
                    transmission=drive.transmission,
                    peak_joint_effort=peak,
                    joint_effort_unit=unit,
                    required_torque_nm=0.0,
                    rated_torque_nm=0.0,
                    utilisation=0.0,
                    margin=0.0,
                    passed=False,
                    detail=str(exc),
                    friction_fidelity=speed_curve.fidelity,
                    accel_fidelity=accel_curve.fidelity,
                    torque_speed_fidelity=torque_curve.fidelity,
                    working_speed=round(working_speed, 6),
                    motor_speed_rad_s=round(motor_speed, 6),
                    evidence={
                        "speed_curve_sha256": speed_curve.content_sha256,
                        "accel_curve_sha256": accel_curve.content_sha256,
                        "torque_speed_sha256": torque_curve.content_sha256,
                    },
                )
            )
            report.passed = False
            continue

        rated, note = _rated_torque(assembly, drive)
        available = (
            drive.available_torque_nm(rated, motor_speed_rad_s=motor_speed) if rated > 0 else 0.0
        )
        utilisation = required / available if available > 0 else math.inf
        # A drive with near-zero demand can compute an absurd margin. Cap it:
        # past 100x the number says "the load is negligible", not anything more
        # precise.
        margin = min(available / required, 100.0) if required > 1e-9 else 100.0
        lag = lags.get(joint_id, 0.0)
        tracked = lag <= max(axis.travel * 0.05, 1e-4)
        passed = available > 0 and margin >= design_margin and tracked
        detail = note if rated > 0 else f"no rating: {note}"
        if rated > 0 and abs(available - rated) > 1e-9:
            detail = (
                f"{note}; {rated:.3f} N·m holding → {available:.3f} N·m "
                f"available at {motor_speed:.3g} rad/s motor "
                f"(declared torque-speed, {drive.duty_cycle:.0%} duty)"
            )
        if not tracked:
            detail = (
                f"joint lagged {lag * 1000:.1f} mm behind its command: the "
                "measured force is the servo limit, so the requirement is a "
                "lower bound"
            )

        continuous = drive.continuous_torque_nm
        continuous_status = drive.continuous_torque_status
        duty = max(min(drive.duty_cycle, 1.0), 0.05)
        # Joint-output continuous (e.g. strain-wave manufacturer rating) is
        # compared to joint RMS, not reflected motor-shaft effort.
        if drive.continuous_reference == "joint_output":
            rms_required = peak * math.sqrt(duty)
        else:
            rms_required = required * math.sqrt(duty)
        continuous_margin: float | None = None
        continuous_passed: bool | None = None
        if continuous is None or continuous_status == "missing":
            continuous_status = "missing"
            detail = (
                f"{detail}; continuous torque evidence missing "
                "(continuous-duty unevaluated)"
                if detail
                else "continuous torque evidence missing"
            )
        else:
            continuous_margin = (
                min(continuous / rms_required, 100.0) if rms_required > 1e-9 else 100.0
            )
            continuous_passed = continuous_margin >= design_margin
            ref = drive.continuous_reference
            detail = (
                f"{detail}; continuous {continuous:.3f} N·m ({ref}) vs RMS "
                f"{rms_required:.3f} N·m (duty {duty:.0%}, margin "
                f"{continuous_margin:.2f}x)"
            )
            if not continuous_passed:
                passed = False

        report.drives.append(
            DriveSizing(
                joint=joint_id,
                motor=drive.motor,
                transmission=drive.transmission,
                peak_joint_effort=round(peak, 4),
                joint_effort_unit=unit,
                gravity_effort=round(gravity, 5),
                inertia_effort=round(inertia_effort, 5),
                joint_inertia=round(inertia, 6),
                required_torque_nm=round(required, 5),
                rated_torque_nm=round(rated, 5),
                available_torque_nm=round(available, 5),
                friction_effort=round(friction, 5),
                utilisation=round(utilisation, 4) if rated > 0 else 0.0,
                margin=round(margin, 3) if math.isfinite(margin) else 0.0,
                passed=passed,
                tracked=tracked,
                tracking_error=round(lag, 6),
                detail=detail,
                friction_fidelity=speed_curve.fidelity,
                accel_fidelity=accel_curve.fidelity,
                torque_speed_fidelity=torque_curve.fidelity,
                working_speed=round(working_speed, 6),
                motor_speed_rad_s=round(motor_speed, 6),
                rms_required_torque_nm=round(rms_required, 5),
                continuous_torque_nm=(
                    None if continuous is None else round(float(continuous), 5)
                ),
                continuous_torque_status=continuous_status,
                continuous_margin=(
                    None
                    if continuous_margin is None
                    else round(continuous_margin, 3)
                ),
                continuous_passed=continuous_passed,
                evidence={
                    "speed_curve_sha256": speed_curve.content_sha256,
                    "accel_curve_sha256": accel_curve.content_sha256,
                    "torque_speed_sha256": torque_curve.content_sha256,
                    "fitted_coulomb": round(speed_curve.coulomb, 6),
                    "fitted_viscous": round(speed_curve.viscous, 6),
                    "dynamics": evidence.as_dict(),
                    "continuous_torque_status": continuous_status,
                },
            )
        )
        if not passed:
            report.passed = False

    # Second oracle: contact-free Lagrangian ID on the configuration manifold.
    # Labeled estimated; never overrides MuJoCo peaks for pass/fail.
    try:
        from .geometric_mechanics import inverse_dynamics
        from .mechanics import build_chain

        chain = build_chain(assembly, samples=min(samples, 4_000))
        zeros = {name: 0.0 for name in chain.joint_names}
        geometric = inverse_dynamics(chain, probe_pose, zeros, zeros)
        report.geometric_oracle = {
            "adapter": geometric["adapter"],
            "fidelity": geometric["fidelity"],
            "physical_validation": False,
            "probe_pose": dict(probe_pose),
            "at_rest_torques_nm": geometric["torques_nm"],
            "mujoco_hold_peaks": {name: float(peaks[name]) for name in peaks},
            "note": (
                "Christoffel inverse dynamics at rest (qd=qdd=0) equals gravity "
                "torque; informational cross-check only. MuJoCo hold peaks remain "
                "the sizing oracle."
            ),
            "not_included": geometric["not_included"],
        }
    except Exception as exc:  # pragma: no cover - defensive; sizing still valid
        report.geometric_oracle = {
            "adapter": "franklin.geometric_mechanics.inverse_dynamics.v1",
            "fidelity": "estimated",
            "physical_validation": False,
            "status": "unavailable",
            "detail": str(exc),
        }
    return report


@gated("physical_agent.hardware.robotics.inverse_pose")
def inverse_pose(
    assembly: Assembly,
    instance_id: str,
    target_m: tuple[float, float, float],
    *,
    port: str | None = None,
    tolerance_m: float = 1e-4,
) -> tuple[dict[str, float], float]:
    """Joint values that put an instance's origin nearest a world point.

    Damped least squares on a numerical Jacobian — see ``kinematics.solve_ik``.
    This was a grid search plus coordinate descent, which costs
    ``samples ** joints`` forward solves to start and stalls in the valleys a
    serial chain is full of. Fine for one prismatic axis, useless for an arm.
    """

    from .kinematics import solve_ik

    result = solve_ik(assembly, instance_id, target_m, port=port, tolerance_m=tolerance_m)
    return result.joints, result.position_error_m


@gated("physical_agent.hardware.robotics.reachable_pose")
def reachable_pose(
    assembly: Assembly,
    instance_id: str,
    target_m: tuple[float, float, float],
    *,
    tolerance_m: float = 0.002,
) -> Any:
    """An IK solution that is also collision-free, or the best explanation."""

    from .kinematics import solve_ik

    return solve_ik(
        assembly,
        instance_id,
        target_m,
        tolerance_m=tolerance_m,
        avoid_self_collision=True,
        restarts=8,
    )


@gated("robotics.run_placement_task")
def run_placement_task(
    assembly: Assembly,
    instance_id: str,
    target_m: tuple[float, float, float],
    *,
    tolerance_m: float = 0.002,
    duration_s: float = 2.5,
    samples: int = 4000,
    path_samples: int = 17,
    allow_contact: bool = False,
) -> TaskAttempt:
    """Ask the machine you designed to put one of its parts at a point.

    Kinematics choose the joint values; a mass-matrix geodesic between the
    current pose and that goal is collision-checked; MuJoCo performs the move;
    the verdict is the distance between the target and where the simulator
    left the part.
    """

    from .articulated import simulate_motion
    from .path_planning import current_configuration, plan_motion_path

    attempt = TaskAttempt(
        assembly_id=assembly.id,
        subject=instance_id,
        target_m=[float(v) for v in target_m],
        tolerance_m=tolerance_m,
    )

    try:
        solution = reachable_pose(assembly, instance_id, target_m, tolerance_m=tolerance_m)
    except (KeyError, ValueError) as exc:
        attempt.failure = str(exc)
        return attempt

    pose = solution.joints
    kinematic_residual = solution.position_error_m
    attempt.commanded = pose
    attempt.reachable = solution.converged
    if not attempt.reachable:
        attempt.residual_m = round(kinematic_residual, 6)
        if solution.colliding_pairs:
            # Reaching it is not the problem; the only pose that reaches it is
            # one the machine cannot occupy.
            attempt.failure = (
                f"the point is within reach, but every pose found for it puts "
                f"{solution.colliding_pairs[0]} into collision"
            )
        else:
            attempt.failure = (
                f"outside the workspace: the nearest reachable point is "
                f"{kinematic_residual * 1000:.1f} mm away, and the joints cannot "
                "do better"
            )
        return attempt

    path = plan_motion_path(
        assembly,
        current_configuration(assembly),
        pose,
        samples=path_samples,
    )
    attempt.path_checked = True
    attempt.path_collision_free = path.collision_free
    attempt.path_samples = path.sample_count
    attempt.path_method = path.method
    attempt.path_failure = path.failure
    if not path.collision_free:
        attempt.failure = path.failure or "the geodesic between the current pose and the goal fouls"
        return attempt

    simulation = simulate_motion(assembly, pose, duration_s=duration_s, samples=samples)
    attempt.backend_version = simulation.backend_version
    attempt.settled = simulation.settled
    attempt.self_collisions = simulation.self_collisions
    trajectory = simulation.trajectory
    attempt.frames = trajectory.frame_count if trajectory else 0
    if trajectory is None or not trajectory.frames:  # pragma: no cover
        attempt.failure = "the simulation produced no frames"
        return attempt

    final = trajectory.frames[-1].poses.get(instance_id)
    if final is None:  # pragma: no cover
        attempt.failure = f"{instance_id!r} was not present in the simulation"
        return attempt

    achieved = np.asarray(final[:3], dtype=float)
    attempt.achieved_m = [round(float(v), 6) for v in achieved]
    attempt.residual_m = round(
        float(np.linalg.norm(achieved - np.asarray(target_m, dtype=float))), 6
    )
    # The geodesic was pre-checked, but that check is sampled and quasi-static:
    # it asks whether a finite set of poses along the path is clear, not whether
    # the machine stayed clear while accelerating along it. The engine counts
    # contacts during the actual run, and a placement that reached the point
    # having driven the forearm through the column is not one the machine can
    # perform. Those contacts were already being recorded and then ignored.
    clear = attempt.self_collisions == 0 or allow_contact
    attempt.passed = attempt.residual_m <= tolerance_m and simulation.settled and clear
    if not attempt.passed:
        if attempt.residual_m > tolerance_m:
            attempt.failure = f"ended {attempt.residual_m * 1000:.2f} mm from the target"
        elif not simulation.settled:
            attempt.failure = "the machine had not settled when time ran out"
        else:
            attempt.failure = (
                f"reached the target, but the simulated move made contact "
                f"{attempt.self_collisions} times: the sampled path check "
                "cleared these poses and the dynamic run did not"
            )
    return attempt


__all__ = [
    "DEFAULT_DESIGN_MARGIN",
    "DEFAULT_EFFICIENCY",
    "Drive",
    "DriveSizing",
    "SizingReport",
    "TaskAttempt",
    "add_drive",
    "get_drives",
    "inverse_pose",
    "run_placement_task",
    "set_drives",
    "size_drives",
]
