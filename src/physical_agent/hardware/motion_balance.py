"""Estimated floating-base motion balance (ZMP / CoP proxy).

Uses MuJoCo foot–floor contacts and CoM projection during an articulated hold.
Not capture-point control, not validated push recovery, not walking.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

import numpy as np

from .articulated import MotionSimulation, TrajectoryFrame
from .mechanics import _convex_hull, _distance_inside


def _point_in_or_on_hull(point: np.ndarray, hull: np.ndarray, *, eps: float = 1e-9) -> bool:
    if len(hull) == 0:
        return False
    if len(hull) == 1:
        return float(np.linalg.norm(point - hull[0])) <= eps
    if len(hull) == 2:
        return _distance_inside(point, hull) >= -eps
    for index in range(len(hull)):
        a = hull[index]
        b = hull[(index + 1) % len(hull)]
        cross = (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])
        if cross < -eps:
            return False
    return True


def support_margin_from_contacts(
    com_xy: tuple[float, float] | list[float] | np.ndarray,
    contact_xy: list[list[float]] | np.ndarray,
) -> dict[str, Any]:
    """Signed distance from CoM xy to the contact convex hull (metres)."""

    points = np.asarray(contact_xy, dtype=float).reshape(-1, 2)
    com = np.asarray(com_xy, dtype=float).reshape(2)
    if len(points) == 0:
        return {
            "support_margin_m": float("-inf"),
            "balanced": False,
            "support_polygon_m": [],
            "reason": "no ground contacts",
        }
    hull = _convex_hull(points)
    margin = _distance_inside(com, hull)
    return {
        "support_margin_m": float(margin),
        "balanced": bool(margin > 0.0),
        "support_polygon_m": [[float(v) for v in point] for point in hull],
        "inside_support": _point_in_or_on_hull(com, hull),
    }


def frame_support_margin(frame: TrajectoryFrame) -> dict[str, Any] | None:
    """Balance snapshot for one trajectory frame that carries CoM + ground contacts."""

    if frame.com_m is None:
        return None
    contacts = frame.ground_contacts or []
    if not contacts:
        return {
            "t": frame.t,
            "support_margin_m": float("-inf"),
            "balanced": False,
            "reason": "no ground contacts",
            "com_m": list(frame.com_m),
        }
    contact_xy = [item.pos_m[:2] for item in contacts]
    # Prefer force-weighted CoP when normal forces are present.
    forces = [float(item.normal_force_n or 0.0) for item in contacts]
    if sum(forces) > 1e-6:
        weight = sum(forces)
        cop = [
            sum(forces[i] * contact_xy[i][0] for i in range(len(contacts))) / weight,
            sum(forces[i] * contact_xy[i][1] for i in range(len(contacts))) / weight,
        ]
        probe = cop
        probe_kind = "cop"
    else:
        probe = frame.com_m[:2]
        probe_kind = "com_projection"
    report = support_margin_from_contacts(probe, contact_xy)
    report.update(
        {
            "t": frame.t,
            "com_m": list(frame.com_m),
            "probe_xy_m": [float(probe[0]), float(probe[1])],
            "probe_kind": probe_kind,
        }
    )
    return report


@gated("motion_balance.judge_motion_balance")
def judge_motion_balance(
    simulation: MotionSimulation,
    *,
    tip_tilt_deg: float = 35.0,
    min_ground_contact_frames: int = 1,
    settle_fraction: float = 0.5,
) -> dict[str, Any]:
    """Aggregate estimated balance evidence from a floating-base motion run.

    Early frames often include drop-settle transients; by default only the last
    ``settle_fraction`` of the trajectory is judged for tip and support margin.
    """

    trajectory = simulation.trajectory
    frames = list(trajectory.frames) if trajectory is not None else []
    if frames and 0.0 < settle_fraction < 1.0:
        start = int(math.floor(len(frames) * (1.0 - settle_fraction)))
        judged_frames = frames[start:]
    else:
        judged_frames = frames

    margins: list[float] = []
    contact_frames = 0
    frame_reports: list[dict[str, Any]] = []
    max_tilt = 0.0
    for frame in judged_frames:
        if frame.ground_contacts:
            contact_frames += 1
        if frame.tilt_deg is not None:
            max_tilt = max(max_tilt, float(frame.tilt_deg))
        snap = frame_support_margin(frame)
        if snap is None:
            continue
        frame_reports.append(snap)
        if math.isfinite(snap.get("support_margin_m", float("nan"))):
            margins.append(float(snap["support_margin_m"]))

    min_margin = min(margins) if margins else float("-inf")
    # Numerical noise on a contact hull can report -1e-18; treat near-zero as
    # on the boundary rather than a tip.
    margin_eps_m = 1e-9
    tipped = bool(simulation.tipped and max_tilt >= tip_tilt_deg) or max_tilt >= tip_tilt_deg
    held = (
        bool(simulation.float_base)
        and not tipped
        and contact_frames >= min_ground_contact_frames
        and math.isfinite(min_margin)
        and min_margin >= -margin_eps_m
    )
    return {
        "adapter": "franklin.motion_balance.zmp_proxy.v1",
        "fidelity": "estimated",
        "physical_validation": False,
        "float_base": bool(simulation.float_base),
        "passed": held,
        "held": held,
        "tipped": tipped,
        "max_tilt_deg": float(max_tilt if judged_frames else simulation.max_tilt_deg),
        "min_support_margin_m": (
            float(min_margin) if math.isfinite(min_margin) else None
        ),
        "ground_contact_frames": contact_frames,
        "frame_count": len(frames),
        "judged_frame_count": len(judged_frames),
        "tip_tilt_limit_deg": tip_tilt_deg,
        "settle_fraction": settle_fraction,
        "samples": frame_reports[-8:],
        "not_included": [
            "capture-point / step recovery",
            "validated push recovery",
            "walking / WBC / gait",
            "calibrated contact friction",
        ],
        "note": (
            "CoM or force-weighted CoP vs foot–floor contact hull during a "
            "MuJoCo articulated hold. Estimated only."
        ),
    }


def free_base_failure_evidence(balance: dict[str, Any]) -> dict[str, Any]:
    """Morphology-agnostic failure codes from a motion-balance report."""

    causes: list[str] = []
    recovery: list[str] = []
    if not balance.get("float_base"):
        causes.append("fixed_base")
        recovery.append("run with float_base=True on a free-standing assembly")
    if int(balance.get("ground_contact_frames") or 0) < 1:
        causes.append("no_ground_contact")
        recovery.append("ensure the assembly rests on the floor plane")
    margin = balance.get("min_support_margin_m")
    if (
        margin is None
        or not math.isfinite(float(margin))
        or float(margin) < -1e-9
    ):
        causes.append("negative_support_margin")
        recovery.append("widen the support polygon or lower the centre of mass")
    if balance.get("tipped"):
        causes.append("tilt_exceeded")
        recovery.append("reduce commanded joint offset or tip mass")
    if balance.get("held"):
        causes = []
        recovery = []
    return {
        "passed": bool(balance.get("held")),
        "causes": causes,
        "recovery_options": recovery,
        "balance": balance,
        "fidelity": "estimated",
        "physical_validation": False,
    }


__all__ = [
    "frame_support_margin",
    "free_base_failure_evidence",
    "judge_motion_balance",
    "support_margin_from_contacts",
]
