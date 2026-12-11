"""Dynamic balance: where the pressure really is, not where the mass is.

Franklin's balance check projected the centre of mass onto the floor and asked
whether that point sat inside the support polygon. For a machine standing still
that is exactly right. For a machine *doing something* it is the wrong question,
and the direction of the error is the dangerous one: accelerating the body mass
moves the zero-moment point away from the CoM projection, so a robot that is
about to fall over reads as balanced right up until it does.

The zero-moment point is the point on the ground about which the horizontal
inertial moment vanishes:

    x_zmp = x_com − (z_com − z_floor) / (z̈_com + g) · ẍ_com

The correction term is the whole of the dynamics. At ``ẍ = 0`` it disappears and
this reduces to the CoM projection, which is why the old check was right for
standing and only for standing. A CoM one metre up accelerating at 2 m/s² moves
the ZMP about 200 mm — further than most feet are long.

Accelerations are differentiated from the recorded CoM trajectory rather than
asked for, because the trajectory is measured and an assumed acceleration is
not. Second differences amplify noise, so the series is smoothed first with a
short central window and the smoothing is reported: a margin computed from
noise is a margin nobody should act on.

What this is not: a walking controller, a capture-point analysis, or a claim
about push recovery. It measures whether a trajectory the machine already
executed stayed dynamically balanced. Angular momentum rate about the CoM is
neglected — for a robot swinging heavy limbs fast that term is real, and its
absence is stated in every report rather than assumed small.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

GRAVITY = 9.80665

#: Half-width of the central smoothing window applied before differentiating.
#: Two samples either side is enough to make a second difference usable without
#: flattening a real acceleration step.
SMOOTHING_HALF_WINDOW = 2

#: Below this vertical acceleration margin the ZMP formula's denominator
#: collapses — the machine is in free fall and there is no pressure point at all.
MIN_VERTICAL_ACCELERATION = 0.5


class ZmpFrame(BaseModel):
    """Balance at one instant, from measured motion."""

    model_config = ConfigDict(extra="forbid")

    t: float
    com_m: list[float]
    com_acceleration_m_s2: list[float]
    zmp_m: list[float]
    #: The static answer, for comparison: the CoM straight down.
    com_projection_m: list[float]
    #: How far the dynamics moved the pressure point. This is the number the
    #: static check was missing.
    dynamic_offset_m: float
    support_margin_m: float
    #: Margin the static check would have reported at this frame.
    static_margin_m: float
    balanced: bool
    contact_count: int
    in_free_fall: bool = False


class ZmpReport(BaseModel):
    """Whether a trajectory stayed balanced, judged dynamically."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str = ""
    passed: bool = False
    frame_count: int = 0
    judged_frame_count: int = 0
    minimum_margin_m: float = 0.0
    minimum_static_margin_m: float = 0.0
    #: The largest gap between the dynamic and static answers over the run.
    maximum_dynamic_offset_m: float = 0.0
    #: Frames the static check would have passed and the dynamic one does not.
    frames_static_would_have_missed: int = 0
    first_unbalanced_t: float | None = None
    free_fall_frames: int = 0
    frames: list[ZmpFrame] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload.update(
            {
                "adapter": "franklin.zmp.dynamic.v1",
                "fidelity": "measured",
                "physical_validation": False,
                "model": (
                    "cart-table ZMP from the measured CoM trajectory; angular "
                    "momentum rate about the CoM is neglected"
                ),
                "not_included": [
                    "rate of change of centroidal angular momentum, which "
                    "matters for fast swinging limbs",
                    "compliant or sloped ground",
                    "capture point and push recovery",
                    "any claim that a controller could keep this balanced",
                ],
                "scope": (
                    "judges a trajectory the machine already executed. It does "
                    "not say a controller exists that would produce it."
                ),
            }
        )
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = hashlib.sha256(
            json.dumps(body, sort_keys=True, default=str).encode()
        ).hexdigest()
        return payload


def _smooth(series: np.ndarray, half_window: int) -> np.ndarray:
    """Central moving average, with the ends left alone.

    Padding the ends would invent motion the machine did not make, so the first
    and last few samples keep their raw values and the frames that depend on
    them are reported as they are.
    """

    if half_window <= 0 or len(series) < 2 * half_window + 1:
        return series
    width = 2 * half_window + 1
    kernel = np.ones(width) / width
    smoothed = series.copy()
    for axis in range(series.shape[1]):
        smoothed[half_window:-half_window, axis] = np.convolve(
            series[:, axis], kernel, mode="valid"
        )
    return smoothed


def com_acceleration(
    times: np.ndarray, com: np.ndarray, *, half_window: int = SMOOTHING_HALF_WINDOW
) -> np.ndarray:
    """Second derivative of the CoM path, smoothed before differentiating.

    ``np.gradient`` twice on an unsmoothed series turns simulator jitter into
    tens of m/s², which would dominate the ZMP correction and make the whole
    calculation noise. Smoothing first is not cosmetic: it is what makes the
    second difference mean anything.
    """

    if len(times) < 3:
        return np.zeros_like(com)
    smoothed = _smooth(com, half_window)
    velocity = np.gradient(smoothed, times, axis=0)
    return np.gradient(velocity, times, axis=0)


def zmp_from_com(
    com: np.ndarray, acceleration: np.ndarray, floor_z: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-moment point on the floor plane, and whether each frame is free fall.

    ``x_zmp = x_com − (z_com − z_floor)/(z̈_com + g) · ẍ_com``. When the
    denominator approaches zero the machine is unloading the ground entirely and
    there is no pressure point to speak of — that frame is flagged rather than
    given a number that would be arbitrarily large.
    """

    height = com[:, 2] - floor_z
    denominator = acceleration[:, 2] + GRAVITY
    free_fall = denominator < MIN_VERTICAL_ACCELERATION
    safe = np.where(free_fall, MIN_VERTICAL_ACCELERATION, denominator)
    zmp = np.column_stack(
        [
            com[:, 0] - height / safe * acceleration[:, 0],
            com[:, 1] - height / safe * acceleration[:, 1],
        ]
    )
    return zmp, free_fall


@gated("zmp.judge_dynamic_balance")
def judge_dynamic_balance(
    simulation: Any,
    *,
    settle_fraction: float = 0.5,
    floor_z: float = 0.0,
    half_window: int = SMOOTHING_HALF_WINDOW,
) -> dict[str, Any]:
    """Judge a recorded trajectory at every frame, dynamically.

    The comparison against the static answer is deliberately kept in the report.
    A run where the two agree says the machine was effectively quasi-static and
    the old check was adequate; a run where they diverge is exactly the case the
    old check was silently wrong about, and the size of the divergence says how
    wrong.
    """

    from .motion_balance import support_margin_from_contacts

    trajectory = getattr(simulation, "trajectory", None)
    frames = list(getattr(trajectory, "frames", []) or [])
    report = ZmpReport(
        assembly_id=getattr(trajectory, "assembly_id", "") or "",
        frame_count=len(frames),
    )
    usable = [item for item in frames if item.com_m is not None]
    if len(usable) < 3:
        report.passed = False
        payload = report.as_dict()
        payload["reason"] = (
            "fewer than three frames carry a centre of mass, so there is "
            "nothing to differentiate and no dynamic answer to give"
        )
        payload["ok"] = False
        return payload

    times = np.asarray([item.t for item in usable], dtype=float)
    com = np.asarray([item.com_m for item in usable], dtype=float)
    acceleration = com_acceleration(times, com, half_window=half_window)
    zmp, free_fall = zmp_from_com(com, acceleration, floor_z)

    start = 0
    if 0.0 < settle_fraction < 1.0:
        # Early frames are the drop-settle transient of a free base being
        # placed; judging them would fail every design for a reason that is an
        # artefact of how the simulation starts.
        start = int(math.floor(len(usable) * (1.0 - settle_fraction)))

    judged: list[ZmpFrame] = []
    for index in range(start, len(usable)):
        frame = usable[index]
        contacts = frame.ground_contacts or []
        contact_xy = [item.pos_m[:2] for item in contacts]
        if contact_xy:
            dynamic = support_margin_from_contacts(
                [float(zmp[index][0]), float(zmp[index][1])], contact_xy
            )
            static = support_margin_from_contacts(
                [float(com[index][0]), float(com[index][1])], contact_xy
            )
            dynamic_margin = float(dynamic["support_margin_m"])
            static_margin = float(static["support_margin_m"])
        else:
            dynamic_margin = float("-inf")
            static_margin = float("-inf")
        offset = float(np.linalg.norm(zmp[index] - com[index][:2]))
        judged.append(
            ZmpFrame(
                t=float(frame.t),
                com_m=[float(value) for value in com[index]],
                com_acceleration_m_s2=[float(value) for value in acceleration[index]],
                zmp_m=[float(zmp[index][0]), float(zmp[index][1])],
                com_projection_m=[float(com[index][0]), float(com[index][1])],
                dynamic_offset_m=round(offset, 6),
                support_margin_m=dynamic_margin,
                static_margin_m=static_margin,
                balanced=math.isfinite(dynamic_margin) and dynamic_margin > 0.0,
                contact_count=len(contacts),
                in_free_fall=bool(free_fall[index]),
            )
        )

    report.frames = judged
    report.judged_frame_count = len(judged)
    finite = [item for item in judged if math.isfinite(item.support_margin_m)]
    report.minimum_margin_m = (
        min(item.support_margin_m for item in finite) if finite else float("-inf")
    )
    report.minimum_static_margin_m = (
        min(item.static_margin_m for item in finite) if finite else float("-inf")
    )
    report.maximum_dynamic_offset_m = max(
        (item.dynamic_offset_m for item in judged), default=0.0
    )
    report.frames_static_would_have_missed = sum(
        1
        for item in judged
        if not item.balanced and item.static_margin_m > 0.0
    )
    unbalanced = [item for item in judged if not item.balanced]
    report.first_unbalanced_t = unbalanced[0].t if unbalanced else None
    report.free_fall_frames = sum(1 for item in judged if item.in_free_fall)
    report.passed = bool(judged) and not unbalanced

    payload = report.as_dict()
    payload["ok"] = report.passed
    if report.frames_static_would_have_missed:
        payload["verdict_detail"] = (
            f"{report.frames_static_would_have_missed} frame(s) are balanced by "
            "centre-of-mass projection and not by the zero-moment point. The "
            "static check would have passed this trajectory; accelerating the "
            f"body moved the pressure point up to "
            f"{report.maximum_dynamic_offset_m * 1000:.0f} mm."
        )
    elif report.maximum_dynamic_offset_m < 0.005:
        payload["verdict_detail"] = (
            "the zero-moment point never moved more than 5 mm from the centre "
            "of mass projection, so this trajectory was effectively "
            "quasi-static and the static margin was an adequate answer"
        )
    # Keeping every frame is what makes 50 kB reports; the summary is above it.
    payload["frames"] = payload["frames"][:200]
    payload["frames_truncated"] = max(0, len(judged) - 200)
    return payload


__all__ = [
    "GRAVITY",
    "MIN_VERTICAL_ACCELERATION",
    "SMOOTHING_HALF_WINDOW",
    "ZmpFrame",
    "ZmpReport",
    "com_acceleration",
    "judge_dynamic_balance",
    "zmp_from_com",
]
