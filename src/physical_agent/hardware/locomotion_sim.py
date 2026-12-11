"""Closed-loop locomotion simulation under a scripted CoM / support schedule.

Runs one continuous MuJoCo plant with the torque balance controller while a
schedule shifts the CoM target. Failures are measured (tilt, ZMP margin), not
asserted. Wall-clock pacing uses ``speed_factor``.

Not a gait generator, footstep planner, or locomotion certificate. Morphology-
neutral. ``physical_validation`` stays false.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import time
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .wbc import (
    DEFAULT_FRICTION,
    WbcGains,
    WbcStep,
    _angular_momentum,
    _com,
    _contacts,
    _tilt_deg,
    desired_centroidal_wrench,
    distribute_contact_forces,
    divergent_component,
)


class LocomotionPhase(BaseModel):
    """One closed-loop balance interval with an optional CoM target shift."""

    model_config = ConfigDict(extra="forbid")

    id: str = ""
    duration_s: float = 0.4
    target_com_xy_m: list[float] | None = None
    com_offset_m: list[float] = Field(default_factory=lambda: [0.0, 0.0])
    joint_targets: dict[str, float] = Field(default_factory=dict)
    push_n: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    push_at_s: float = 0.05
    push_duration_s: float = 0.05


def default_weight_shift_schedule(
    *,
    phase_duration_s: float = 0.35,
    lateral_m: float = 0.03,
) -> list[LocomotionPhase]:
    """Morphology-neutral CoM weight-shift schedule (not a gait pattern)."""

    return [
        LocomotionPhase(id="centre", duration_s=phase_duration_s, com_offset_m=[0.0, 0.0]),
        LocomotionPhase(
            id="shift_left",
            duration_s=phase_duration_s,
            com_offset_m=[0.0, lateral_m],
        ),
        LocomotionPhase(
            id="shift_right",
            duration_s=phase_duration_s,
            com_offset_m=[0.0, -lateral_m],
        ),
        LocomotionPhase(
            id="return_centre",
            duration_s=phase_duration_s,
            com_offset_m=[0.0, 0.0],
        ),
    ]


def _sha256(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


@gated("locomotion_sim.run_locomotion_sim")
def run_locomotion_sim(
    assembly: Assembly,
    phases: list[LocomotionPhase] | list[dict[str, Any]] | None = None,
    *,
    speed_factor: float = 0.0,
    control_rate_hz: float = 250.0,
    torque_limit_nm: float = 200.0,
    friction: float = DEFAULT_FRICTION,
    minimum_support_margin_m: float = 0.005,
    gains: WbcGains | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Continuous closed-loop balance across a CoM schedule; grade each phase.

    ``speed_factor``: ``0`` uncapped; ``1.0`` / ``0.5`` / ``0.25`` wall pacing.
    Default ``control_rate_hz=250`` suits laptop realtime better than 500.
    """

    import mujoco

    from ..sim.runtime import MuJoCoRuntime
    from .articulated import (
        FrameContact,
        MotionSimulation,
        Trajectory,
        TrajectoryFrame,
        compile_articulated,
    )
    from .zmp import judge_dynamic_balance

    if not assembly.free_standing:
        raise ValueError("locomotion sim needs a floating base; bolted assemblies do not fall")
    if speed_factor < 0:
        raise ValueError("speed_factor must be >= 0 (0 = uncapped)")

    parsed = [
        item if isinstance(item, LocomotionPhase) else LocomotionPhase.model_validate(item)
        for item in (phases if phases is not None else default_weight_shift_schedule())
    ]
    if not parsed:
        raise ValueError("locomotion schedule has no phases")

    resolved_gains = gains or WbcGains()
    xml, report, _meshes = compile_articulated(assembly, float_base=True)
    runtime = MuJoCoRuntime(xml, adapter="mujoco_locomotion_v1")
    runtime.reset(seed=seed)
    model = runtime.model
    data = runtime.data
    if model.nu:
        data.ctrl[:] = 0.0
    runtime.forward()
    runtime.mark_initial_state()

    total_mass = float(sum(model.body_mass[1:]))
    if total_mass <= 0:
        raise ValueError("the compiled model has no mass to balance")

    root_body = 1
    free_dofs: set[int] = set()
    posture_addresses: list[tuple[int, int]] = []
    for joint_index in range(int(model.njnt)):
        joint_type = int(model.jnt_type[joint_index])
        qpos_address = int(model.jnt_qposadr[joint_index])
        dof_address = int(model.jnt_dofadr[joint_index])
        if joint_type == int(mujoco.mjtJoint.mjJNT_FREE):
            free_dofs.update(range(dof_address, dof_address + 6))
        elif joint_type in {
            int(mujoco.mjtJoint.mjJNT_HINGE),
            int(mujoco.mjtJoint.mjJNT_SLIDE),
        }:
            posture_addresses.append((qpos_address, dof_address))
    steps_per_tick = max(1, int(round(1.0 / (control_rate_hz * model.opt.timestep))))
    control_dt = 1.0 / control_rate_hz
    start_com = _com(model, data)
    start_xy = start_com[:2].copy()
    posture_target = np.asarray([data.qpos[qpos] for qpos, _dof in posture_addresses], dtype=float)
    target_height = float(start_com[2])

    # Resolve absolute CoM targets per phase.
    phase_targets: list[tuple[str, LocomotionPhase, np.ndarray]] = []
    for index, phase in enumerate(parsed):
        phase_id = phase.id or f"phase_{index}"
        if phase.target_com_xy_m is not None and len(phase.target_com_xy_m) >= 2:
            target = np.asarray(phase.target_com_xy_m[:2], dtype=float)
        else:
            ox = float(phase.com_offset_m[0]) if phase.com_offset_m else 0.0
            oy = float(phase.com_offset_m[1]) if len(phase.com_offset_m) > 1 else 0.0
            target = start_xy + np.asarray([ox, oy], dtype=float)
        phase_targets.append((phase_id, phase, target))

    all_frames: list[TrajectoryFrame] = []
    all_steps: list[WbcStep] = []
    phase_reports: list[dict[str, Any]] = []
    jacobian_position = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))
    previous_com = start_com.copy()
    pace_missed_ticks = 0
    wall_start = time.perf_counter()
    t_abs = 0.0

    for phase_id, phase, target_xy in phase_targets:
        for name, value in phase.joint_targets.items():
            index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if index < 0:
                index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{name}")
            if index < 0:
                continue
            qpos_address = int(model.jnt_qposadr[index])
            for target_index, (candidate_qpos, _dof) in enumerate(posture_addresses):
                if candidate_qpos == qpos_address:
                    posture_target[target_index] = float(value)
                    break

        ticks = max(1, int(round(phase.duration_s * control_rate_hz)))
        phase_frames: list[TrajectoryFrame] = []
        phase_steps: list[WbcStep] = []
        push = np.asarray((phase.push_n + [0.0, 0.0, 0.0])[:3], dtype=float)
        t_phase0 = t_abs

        for tick in range(ticks):
            now_phase = tick / control_rate_hz
            com = _com(model, data)
            com_velocity = (com - previous_com) * control_rate_hz if all_steps else np.zeros(3)
            previous_com = com.copy()

            contacts = _contacts(model, data, mujoco, friction)
            angular_moments = _angular_momentum(model, data, com)
            wrench, _ = desired_centroidal_wrench(
                total_mass,
                com,
                com_velocity,
                angular_moments,
                target_xy,
                target_height,
                resolved_gains,
            )
            forces, achieved, residual = distribute_contact_forces(contacts, wrench, com)

            torque = np.asarray(data.qfrc_bias, dtype=float).copy()
            for cindex, contact in enumerate(contacts):
                body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, contact.body)
                if body < 0:
                    continue
                mujoco.mj_jac(
                    model,
                    data,
                    jacobian_position,
                    jacobian_rotation,
                    np.asarray(contact.position_m, dtype=float),
                    body,
                )
                torque -= jacobian_position.T @ forces[cindex]

            if posture_addresses:
                joint_q = np.asarray([data.qpos[qpos] for qpos, _dof in posture_addresses])
                joint_v = np.asarray([data.qvel[dof] for _qpos, dof in posture_addresses])
                error = posture_target - joint_q
                posture_torque = (
                    resolved_gains.posture_p * error - resolved_gains.posture_d * joint_v
                )
                for value, (_qpos, dof) in zip(posture_torque, posture_addresses, strict=True):
                    torque[dof] += value
            for dof in free_dofs:
                torque[dof] = 0.0
            peak = float(np.max(np.abs(torque))) if torque.size else 0.0
            torque = np.clip(torque, -torque_limit_nm, torque_limit_nm)
            for dof in free_dofs:
                torque[dof] = 0.0
            data.qfrc_applied[:] = torque

            if phase.push_at_s <= now_phase < phase.push_at_s + phase.push_duration_s:
                data.xfrc_applied[root_body, :3] = push
            else:
                data.xfrc_applied[root_body, :3] = 0.0

            step = WbcStep(
                t=round(t_abs, 6),
                com_m=[float(v) for v in com],
                com_velocity_m_s=[float(v) for v in com_velocity],
                dcm_m=[float(v) for v in divergent_component(com, com_velocity, target_height)[0]],
                capture_point_m=[
                    float(v) for v in divergent_component(com, com_velocity, target_height)[0]
                ],
                desired_wrench=[float(v) for v in wrench],
                achieved_wrench=[float(v) for v in achieved],
                wrench_residual=round(residual, 6),
                contact_count=len(contacts),
                peak_torque_nm=round(peak, 3),
                saturated=residual > 0.05 * max(float(np.linalg.norm(wrench)), 1e-6),
            )
            frame = TrajectoryFrame(
                t=round(t_abs, 6),
                com_m=[float(v) for v in com],
                ground_contacts=[
                    FrameContact(
                        body_a=item.body,
                        body_b="floor",
                        pos_m=[round(float(v), 5) for v in item.position_m],
                        normal_force_n=round(float(np.linalg.norm(forces[cindex])), 4),
                    )
                    for cindex, item in enumerate(contacts)
                ],
                tilt_deg=_tilt_deg(data, root_body),
            )
            phase_steps.append(step)
            phase_frames.append(frame)
            all_steps.append(step)
            all_frames.append(frame)

            for _ in range(steps_per_tick):
                runtime.step()

            if speed_factor > 0:
                target_wall = wall_start + (len(all_steps)) * control_dt / speed_factor
                remaining = target_wall - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                elif remaining < -0.001:
                    pace_missed_ticks += 1

            t_abs += control_dt

        # Grade this phase's window.
        phase_traj = Trajectory(
            assembly_id=assembly.id,
            backend_version=mujoco.__version__,
            timestep_s=float(model.opt.timestep),
            duration_s=phase.duration_s,
            frame_interval_s=control_dt,
            frames=phase_frames,
        )
        tilt = max((f.tilt_deg or 0.0) for f in phase_frames) if phase_frames else 0.0
        sim = MotionSimulation(
            assembly_id=assembly.id,
            backend_version=mujoco.__version__,
            duration_s=phase.duration_s,
            profile="locomotion_sim",
            settled=True,
            tracked=False,
            max_error=0.0,
            self_collisions=0,
            compile_report=report,
            float_base=True,
            trajectory=phase_traj,
            ground_contact_count=sum(1 for f in phase_frames if f.ground_contacts),
            max_tilt_deg=tilt,
            tipped=tilt >= 35.0,
        )
        balance = judge_dynamic_balance(sim)
        saturated = [s for s in phase_steps if s.saturated]
        fell = tilt >= 35.0
        held = (
            not fell
            and bool(balance.get("ok"))
            and balance.get("minimum_margin_m", -1.0) >= minimum_support_margin_m
        )
        phase_reports.append(
            {
                "id": phase_id,
                "t_start_s": round(t_phase0, 6),
                "duration_s": phase.duration_s,
                "target_com_xy_m": [float(v) for v in target_xy],
                "ok": held,
                "fell_over": fell,
                "maximum_tilt_deg": round(tilt, 3),
                "saturated_tick_count": len(saturated),
                "minimum_margin_m": balance.get("minimum_margin_m"),
                "detail": (
                    "held"
                    if held
                    else (
                        f"fell tilt={tilt:.1f}°"
                        if fell
                        else f"balance fail margin={balance.get('minimum_margin_m')}"
                    )
                ),
            }
        )

    wall_time_s = time.perf_counter() - wall_start
    sim_time_s = t_abs
    achieved = float(sim_time_s / wall_time_s) if wall_time_s > 1e-9 else None
    all_ok = all(item["ok"] for item in phase_reports)
    fell_any = any(item["fell_over"] for item in phase_reports)
    failed = [item["id"] for item in phase_reports if not item["ok"]]
    remedies: list[str] = []
    if failed:
        remedies = [
            "widen support / feet, raise torque_limit_nm, or reduce com_offset_m",
            "inspect failed phase detail and minimum_margin_m",
            "re-run with speed_factor=0 to separate physics fail from pace miss",
        ]

    # Full-run ZMP on concatenated trajectory.
    runtime_trace = runtime.trace()
    full_traj = Trajectory(
        assembly_id=assembly.id,
        backend_version=mujoco.__version__,
        timestep_s=float(model.opt.timestep),
        duration_s=sim_time_s,
        frame_interval_s=control_dt,
        frames=all_frames,
        simulation_trace=runtime_trace,
    )
    full_tilt = max((f.tilt_deg or 0.0) for f in all_frames) if all_frames else 0.0
    full_sim = MotionSimulation(
        assembly_id=assembly.id,
        backend_version=mujoco.__version__,
        duration_s=sim_time_s,
        profile="locomotion_sim",
        settled=True,
        tracked=False,
        max_error=0.0,
        self_collisions=0,
        compile_report=report,
        float_base=True,
        trajectory=full_traj,
        simulation_trace=runtime_trace,
        ground_contact_count=sum(1 for f in all_frames if f.ground_contacts),
        max_tilt_deg=full_tilt,
        tipped=full_tilt >= 35.0,
    )
    full_balance = judge_dynamic_balance(full_sim)

    payload: dict[str, Any] = {
        "schema": "franklin.locomotion_sim.v1",
        "ok": all_ok,
        "assembly_id": assembly.id,
        "seed": seed,
        "phase_count": len(phase_reports),
        "phases": phase_reports,
        "failed_phases": failed,
        "fell_over": fell_any,
        "sim_time_s": round(sim_time_s, 6),
        "wall_time_s": round(wall_time_s, 6),
        "speed_factor": speed_factor,
        "control_rate_hz": control_rate_hz,
        "achieved_realtime_factor": round(achieved, 4) if achieved is not None else None,
        "pace_missed_ticks": pace_missed_ticks,
        "pace_met": pace_missed_ticks == 0 if speed_factor > 0 else None,
        "maximum_tilt_deg": round(full_tilt, 3),
        "dynamic_balance": full_balance,
        "tick_count": len(all_steps),
        "steps": [item.model_dump(mode="json") for item in all_steps[:300]],
        "steps_truncated": max(0, len(all_steps) - 300),
        "recovery_options": remedies,
        "training_trace": {
            "usable_as_sim_rollout": True,
            "frame_count": len(all_frames),
            "note": (
                "continuous closed-loop CoM/tilt/contact frames from an "
                "estimated MuJoCo plant — not real-robot policy data without "
                "embodiment lock"
            ),
        },
        "simulation_trace": runtime_trace.as_dict(),
        "controller": "scripted CoM schedule + centroidal torque balance (continuous)",
        "not_included": [
            "gait generation / footstep planning / capture-point stepping",
            "locomotion qualification or physical_validation",
            "hardware realtime / HIL certification",
        ],
        "scope": (
            "closed-loop balance under a scripted CoM schedule on an "
            "uncalibrated MuJoCo plant. Shows whether the design holds while "
            "the CoM target moves — not that it walks safely in the world."
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = _sha256(
        {k: v for k, v in payload.items() if k not in {"steps", "artifact_sha256"}}
    )
    assembly.parameter_records["locomotion_sim"] = {
        "ok": payload["ok"],
        "artifact_sha256": payload["artifact_sha256"],
        "sim_time_s": payload["sim_time_s"],
        "achieved_realtime_factor": payload["achieved_realtime_factor"],
    }
    return payload


__all__ = [
    "LocomotionPhase",
    "default_weight_shift_schedule",
    "run_locomotion_sim",
]
