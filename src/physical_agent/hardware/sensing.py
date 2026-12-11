"""Sensing catalogue envelopes and estimated observation adapters.

Sensors are geometry + ports + evidence status. Observation samples MuJoCo
poses, body rates, and contacts into typed fields marked ``estimated`` /
``missing`` calibration — never a calibrated plant claim.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

from .assembly import Assembly
from .articulated import MotionSimulation, TrajectoryFrame


@gated("physical_agent.hardware.sensing.observe_assembly_state")
def observe_assembly_state(
    assembly: Assembly,
    *,
    simulation: MotionSimulation | None = None,
    frame: TrajectoryFrame | None = None,
) -> dict[str, Any]:
    """Typed observe fields from the design pose and optional sim snapshot.

    Does not replace geometric balance oracles. Calibration is always
    ``missing`` / ``estimated``.
    """

    placements = assembly.solve()
    sensors = _catalogue_sensors(assembly)
    joints = {
        mate.child: float(mate.pose)
        for mate in assembly.mates
        if mate.joint != "fixed"
    }
    if frame is not None and frame.joints:
        joints.update({k: float(v) for k, v in frame.joints.items()})
    elif simulation is not None and simulation.reached:
        joints.update({k: float(v) for k, v in simulation.reached.items()})

    body_poses: dict[str, dict[str, Any]] = {}
    for instance_id, transform in placements.items():
        matrix = transform.matrix
        body_poses[instance_id] = {
            "position_m": [round(float(v), 6) for v in matrix[:3, 3]],
            "rotation_matrix": [
                [round(float(v), 6) for v in row] for row in matrix[:3, :3]
            ],
            "fidelity": "estimated",
            "calibration": "missing",
        }

    encoder_readings = []
    imu_readings = []
    ft_readings = []
    limit_readings = []
    for sensor in sensors:
        kind = sensor["kind"]
        instance_id = sensor["instance_id"]
        if kind == "rotary_encoder":
            joint = sensor.get("joint") or _nearest_joint(assembly, instance_id)
            value = joints.get(joint) if joint else None
            encoder_readings.append(
                {
                    "instance_id": instance_id,
                    "joint": joint,
                    "angle_rad": value,
                    "counts": None,
                    "calibration": "missing",
                    "fidelity": "estimated",
                    "note": "joint pose proxy; encoder counts not simulated",
                }
            )
        elif kind == "imu":
            pose = body_poses.get(instance_id) or body_poses.get(
                sensor.get("host") or "", {}
            )
            tilt = None
            if frame is not None and frame.tilt_deg is not None:
                tilt = float(frame.tilt_deg)
            elif simulation is not None:
                tilt = float(simulation.max_tilt_deg)
            rate = None
            if frame is not None and frame.com_m is not None:
                # No body angular-rate channel yet — leave missing rather than invent.
                rate = None
            imu_readings.append(
                {
                    "instance_id": instance_id,
                    "position_m": (pose or {}).get("position_m"),
                    "tilt_deg": tilt,
                    "angular_rate_rad_s": rate,
                    "linear_accel_m_s2": None,
                    "calibration": "missing",
                    "fidelity": "estimated",
                    "note": "tilt from free-base sim when present; no calibrated IMU noise model",
                }
            )
        elif kind == "force_torque":
            contacts = []
            if frame is not None:
                contacts = list(frame.ground_contacts or []) + list(frame.contacts or [])
            normal = sum(float(item.normal_force_n or 0.0) for item in contacts)
            ft_readings.append(
                {
                    "instance_id": instance_id,
                    "force_n": [0.0, 0.0, round(normal, 4)] if contacts else None,
                    "torque_nm": None,
                    "contact_count": len(contacts),
                    "calibration": "missing",
                    "fidelity": "estimated",
                    "note": "contact normal sum proxy only; no calibrated F-T curve",
                }
            )
        elif kind == "limit_switch":
            joint = sensor.get("joint")
            trip = sensor.get("trip_pose")
            value = joints.get(joint) if joint else None
            tripped = None
            if value is not None and trip is not None:
                tripped = abs(float(value) - float(trip)) <= float(
                    sensor.get("trip_tolerance") or 1e-3
                )
            limit_readings.append(
                {
                    "instance_id": instance_id,
                    "joint": joint,
                    "trip_pose": trip,
                    "joint_pose": value,
                    "tripped": tripped,
                    "calibration": "missing",
                    "fidelity": "estimated",
                }
            )

    return {
        "adapter": "franklin.sensing.observe.v1",
        "fidelity": "estimated",
        "physical_validation": False,
        "calibration": "missing",
        "joints": joints,
        "body_poses": body_poses,
        "encoders": encoder_readings,
        "imus": imu_readings,
        "force_torque": ft_readings,
        "limit_switches": limit_readings,
        "ground_contacts": (
            [item.model_dump(mode="json") for item in (frame.ground_contacts or [])]
            if frame is not None
            else []
        ),
        "com_m": frame.com_m if frame is not None else None,
        "sensors_declared": sensors,
        "not_included": [
            "calibrated encoder counts / index pulses",
            "IMU bias, noise, and magnetometer",
            "F-T calibration matrix",
            "replacing geometric balance oracles with sensor claims",
        ],
        "note": (
            "Observation adapters sample design poses and optional MuJoCo "
            "frames into typed fields. All calibration evidence is missing."
        ),
    }


def _catalogue_sensors(assembly: Assembly) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for instance in assembly.instances:
        params = instance.part.parameters or {}
        sensing = params.get("sensing")
        if not isinstance(sensing, dict):
            continue
        kind = sensing.get("kind")
        if not kind:
            continue
        entry = {
            "instance_id": instance.instance_id,
            "kind": kind,
            "ports": [port.id for port in instance.part.ports],
            "capability_status": sensing.get("capability_status", "missing"),
            **{
                key: sensing[key]
                for key in ("joint", "trip_pose", "trip_tolerance", "host", "axes")
                if key in sensing
            },
        }
        found.append(entry)
    return found


def _nearest_joint(assembly: Assembly, instance_id: str) -> str | None:
    mates = [item for item in assembly.mates if item.joint != "fixed"]
    if not mates:
        return None
    for mate in mates:
        if mate.child == instance_id or mate.parent == instance_id:
            return mate.child
    return mates[0].child


__all__ = ["observe_assembly_state"]
