"""Monte Carlo of tool pose from declared joint tolerances. Not friction+payload.

Each sample draws joint values from a uniform range around the current pose
(or from full travel). Forward kinematics only. Friction, payload, and
calibrated plants stay missing unless the caller supplies them as declared
joint draws — they are not invented.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

import numpy as np

from .assembly import Assembly
from .kinematics import tool_frame
from .motion import motion_axes

SCHEMA_ID = "franklin.monte_carlo_pose.v1"


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


@gated("physical_agent.hardware.monte_carlo.monte_carlo_tool_pose")
def monte_carlo_tool_pose(
    assembly: Assembly,
    instance_id: str,
    *,
    samples: int = 200,
    seed: int = 20260820,
    sigma_rad: float | None = None,
    port: str | None = None,
) -> dict[str, Any]:
    """Scatter of tool position from joint samples. Estimated, not a spec."""

    if samples < 2:
        raise ValueError("monte carlo needs at least 2 samples")
    assembly.instance(instance_id)
    axes = motion_axes(assembly)
    if not axes:
        return {
            "ok": False,
            "schema": SCHEMA_ID,
            "status": "not_applicable",
            "reason": "no joints; nothing to sample",
            "physical_validation": False,
        }
    rng = np.random.default_rng(int(seed))
    points = []
    for _ in range(samples):
        joints: dict[str, float] = {}
        for axis in axes:
            if sigma_rad is None:
                joints[axis.instance_id] = float(rng.uniform(axis.lower, axis.upper))
            else:
                drawn = float(rng.normal(axis.pose, sigma_rad))
                joints[axis.instance_id] = max(axis.lower, min(axis.upper, drawn))
        frame = tool_frame(assembly, instance_id, joints, port=port)
        points.append([float(v) for v in frame.position_m])
    cloud = np.asarray(points, dtype=float)
    mean = cloud.mean(axis=0)
    std = cloud.std(axis=0)
    rms = float(np.sqrt(np.mean(np.sum((cloud - mean) ** 2, axis=1))))
    report = {
        "ok": True,
        "schema": SCHEMA_ID,
        "instance_id": instance_id,
        "samples": samples,
        "seed": int(seed),
        "sigma_rad": sigma_rad,
        "mean_m": [float(v) for v in mean],
        "std_m": [float(v) for v in std],
        "rms_m": rms,
        "joint_count": len(axes),
        "friction": "missing",
        "payload": "missing",
        "evidence": "computed",
        "fidelity": "estimated",
        "physical_validation": False,
        "citation": {
            "kind": "computed",
            "method": "forward kinematics over seeded joint draws",
            "assumptions": (
                "independent joint samples; rigid links; no friction, backlash "
                "dead-band, or payload unless encoded in the joint draw"
            ),
        },
        "note": (
            "Statistical scatter of FK. Not a validated tolerance stack and "
            "not a friction+payload Monte Carlo."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


__all__ = ["SCHEMA_ID", "monte_carlo_tool_pose"]
