"""Geodesic path planning on the configuration manifold.

Endpoint clearance is not path clearance. A placement task that only checks
the IK goal can command a move that fouls halfway there. This module plans a
curve ``q(s)`` between two configurations under the kinetic-energy metric
``M(q)`` from geometric mechanics, samples it, and asks the MuJoCo contact
oracle at each sample.

The geodesic is the discrete energy minimiser

    E[q] = sum_i  (q_{i+1} - q_i)^T  M((q_i + q_{i+1})/2)  (q_{i+1} - q_i)

with fixed endpoints and joint limits. That is the standard finite-sample
approximation to the Riemannian geodesic of the mass matrix; it is *not* a
continuous proof of clearance — sample count and fidelity are always reported.

If the chord fouls, a short homotopy tries one interior waypoint (joint-space
mid-range, then a few random samples) and re-geodesics the two segments.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .mechanics import Chain, build_chain, mass_matrix
from .motion import MotionAxis, motion_axes

#: Samples along a geodesic segment (endpoints inclusive). Odd so the midpoint
#: is always visited.
DEFAULT_PATH_SAMPLES = 17

#: Interior Newton-ish smoothing passes for the discrete geodesic energy.
DEFAULT_REFINE_STEPS = 8

#: Random midpoints tried after the mid-range waypoint fails.
DEFAULT_WAYPOINT_TRIES = 6

MetricName = Literal["mass_matrix", "euclidean"]


class PathSample(BaseModel):
    """Collision state at one configuration on a planned path."""

    model_config = ConfigDict(extra="forbid")

    index: int
    joints: dict[str, float]
    collision_free: bool
    contacts: list[str] = Field(default_factory=list)
    metric_arc_m: float = 0.0


class PathPlan(BaseModel):
    """A start→goal curve in C-space, with clearance at the samples."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    joint_order: list[str] = Field(default_factory=list)
    q_start: dict[str, float] = Field(default_factory=dict)
    q_goal: dict[str, float] = Field(default_factory=dict)
    metric: MetricName = "mass_matrix"
    sample_count: int = 0
    collision_free: bool = False
    length_metric: float = 0.0
    length_euclidean: float = 0.0
    samples: list[PathSample] = Field(default_factory=list)
    blocked: list[PathSample] = Field(default_factory=list)
    waypoints: list[dict[str, float]] = Field(default_factory=list)
    method: str = "geodesic"
    fidelity: str = "estimated"
    failure: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["coverage_note"] = (
            f"Clearance checked at {self.sample_count} samples along a "
            f"discrete {self.metric} geodesic; continuous clearance is "
            "unproven. Fidelity is estimated."
        )
        return payload


def current_configuration(assembly: Assembly) -> dict[str, float]:
    return {axis.instance_id: axis.pose for axis in motion_axes(assembly)}


@gated("physical_agent.hardware.path_planning.collisions_at")
def collisions_at(assembly: Assembly, joints: dict[str, float]) -> list[str]:
    """Instance pairs in contact at a configuration, via the MuJoCo oracle."""

    from .mjcf import check_assembly_collisions

    original = {mate.child: mate.pose for mate in assembly.mates}
    try:
        for mate in assembly.mates:
            if mate.child in joints:
                mate.pose = mate.clamped(joints[mate.child])
        report = check_assembly_collisions(assembly)
    finally:
        for mate in assembly.mates:
            if mate.child in original:
                mate.pose = original[mate.child]
    seen: list[str] = []
    for contact in report.contacts:
        label = f"{contact.body_a}/{contact.body_b}"
        if label not in seen:
            seen.append(label)
    return seen


def configuration_vector(
    axes: list[MotionAxis], joints: dict[str, float]
) -> np.ndarray:
    return np.array(
        [float(joints.get(axis.instance_id, axis.pose)) for axis in axes],
        dtype=float,
    )


def configuration_dict(
    axes: list[MotionAxis], vector: np.ndarray
) -> dict[str, float]:
    return {
        axis.instance_id: float(axis_clamp(axis, float(vector[index])))
        for index, axis in enumerate(axes)
    }


def axis_clamp(axis: MotionAxis, value: float) -> float:
    return float(min(max(value, axis.lower), axis.upper))


def _metric_at(
    chain: Chain | None,
    axes: list[MotionAxis],
    q: np.ndarray,
    *,
    metric: MetricName,
) -> np.ndarray:
    dof = len(axes)
    if metric == "euclidean" or chain is None or dof == 0:
        return np.eye(dof)
    joints = configuration_dict(axes, q)
    matrix = mass_matrix(chain, joints)
    return matrix + 1e-9 * np.eye(dof)


def _segment_energy(
    chain: Chain | None,
    axes: list[MotionAxis],
    a: np.ndarray,
    b: np.ndarray,
    *,
    metric: MetricName,
) -> float:
    mid = 0.5 * (a + b)
    g = _metric_at(chain, axes, mid, metric=metric)
    delta = b - a
    return float(delta @ g @ delta)


def _path_length(
    chain: Chain | None,
    axes: list[MotionAxis],
    points: np.ndarray,
    *,
    metric: MetricName,
) -> float:
    total = 0.0
    for index in range(len(points) - 1):
        energy = _segment_energy(
            chain, axes, points[index], points[index + 1], metric=metric
        )
        total += math.sqrt(max(energy, 0.0))
    return total


def _euclidean_length(points: np.ndarray) -> float:
    total = 0.0
    for index in range(len(points) - 1):
        total += float(np.linalg.norm(points[index + 1] - points[index]))
    return total


def _clamp_vector(axes: list[MotionAxis], vector: np.ndarray) -> np.ndarray:
    return np.array(
        [
            axis_clamp(axis, float(vector[index]))
            for index, axis in enumerate(axes)
        ],
        dtype=float,
    )


def discrete_geodesic(
    chain: Chain | None,
    axes: list[MotionAxis],
    q_start: np.ndarray,
    q_goal: np.ndarray,
    *,
    samples: int = DEFAULT_PATH_SAMPLES,
    refine_steps: int = DEFAULT_REFINE_STEPS,
    metric: MetricName = "mass_matrix",
) -> np.ndarray:
    """Sample a discrete geodesic of ``M(q)`` between two configurations.

    Initialises as the ambient straight chord, then moves free interior points
    to reduce the discrete kinetic energy. One-DoF paths are already geodesics
    of any positive metric and skip refinement.
    """

    count = max(int(samples), 2)
    start = _clamp_vector(axes, q_start)
    goal = _clamp_vector(axes, q_goal)
    if count == 2 or len(axes) <= 1 or refine_steps <= 0:
        alphas = np.linspace(0.0, 1.0, count)
        return np.vstack([(1.0 - a) * start + a * goal for a in alphas])

    points = np.vstack(
        [(1.0 - a) * start + a * goal for a in np.linspace(0.0, 1.0, count)]
    )
    # Coordinate descent on interior samples: each free point is the metric
    # average of its neighbours (geodesic midpoint for locally constant M).
    for _ in range(refine_steps):
        previous = points.copy()
        for index in range(1, count - 1):
            left = points[index - 1]
            right = points[index + 1]
            g_left = _metric_at(
                chain, axes, 0.5 * (left + points[index]), metric=metric
            )
            g_right = _metric_at(
                chain, axes, 0.5 * (points[index] + right), metric=metric
            )
            gram = g_left + g_right
            try:
                midpoint = np.linalg.solve(
                    gram, g_left @ left + g_right @ right
                )
            except np.linalg.LinAlgError:
                midpoint = 0.5 * (left + right)
            points[index] = _clamp_vector(axes, midpoint)
        if float(np.linalg.norm(points - previous)) < 1e-9:
            break
    points[0] = start
    points[-1] = goal
    return points


def _annotate_samples(
    assembly: Assembly,
    axes: list[MotionAxis],
    chain: Chain | None,
    points: np.ndarray,
    *,
    metric: MetricName,
) -> list[PathSample]:
    samples: list[PathSample] = []
    arc = 0.0
    for index, point in enumerate(points):
        joints = configuration_dict(axes, point)
        contacts = collisions_at(assembly, joints)
        if index > 0:
            arc += math.sqrt(
                max(
                    _segment_energy(
                        chain,
                        axes,
                        points[index - 1],
                        point,
                        metric=metric,
                    ),
                    0.0,
                )
            )
        samples.append(
            PathSample(
                index=index,
                joints=joints,
                collision_free=not contacts,
                contacts=contacts,
                metric_arc_m=round(arc, 9),
            )
        )
    return samples


@gated("path_planning.check_path_clearance")
def check_path_clearance(
    assembly: Assembly,
    q_start: dict[str, float] | None = None,
    q_goal: dict[str, float] | None = None,
    *,
    samples: int = DEFAULT_PATH_SAMPLES,
    refine_steps: int = DEFAULT_REFINE_STEPS,
    metric: MetricName = "mass_matrix",
    chain: Chain | None = None,
) -> PathPlan:
    """Geodesic from start to goal, collision-checked at every sample."""

    axes = motion_axes(assembly)
    start = dict(q_start or current_configuration(assembly))
    goal = dict(q_goal or start)
    plan = PathPlan(
        assembly_id=assembly.id,
        joint_order=[axis.instance_id for axis in axes],
        q_start={
            axis.instance_id: float(start.get(axis.instance_id, axis.pose))
            for axis in axes
        },
        q_goal={
            axis.instance_id: float(goal.get(axis.instance_id, axis.pose))
            for axis in axes
        },
        metric=metric,
        method="geodesic",
        fidelity="estimated",
    )
    if not axes:
        plan.collision_free = True
        plan.sample_count = 0
        return plan

    owned_chain = chain
    if metric == "mass_matrix" and owned_chain is None:
        owned_chain = build_chain(assembly)

    q0 = configuration_vector(axes, plan.q_start)
    q1 = configuration_vector(axes, plan.q_goal)
    points = discrete_geodesic(
        owned_chain,
        axes,
        q0,
        q1,
        samples=samples,
        refine_steps=refine_steps,
        metric=metric,
    )
    annotated = _annotate_samples(
        assembly, axes, owned_chain, points, metric=metric
    )
    plan.samples = annotated
    plan.sample_count = len(annotated)
    plan.blocked = [item for item in annotated if not item.collision_free]
    plan.collision_free = not plan.blocked
    plan.length_metric = round(
        _path_length(owned_chain, axes, points, metric=metric), 9
    )
    plan.length_euclidean = round(_euclidean_length(points), 9)
    if plan.blocked:
        first = plan.blocked[0]
        plan.failure = (
            f"path fouls at sample {first.index}/{plan.sample_count - 1}: "
            f"{first.contacts[0] if first.contacts else 'contact'}"
        )
    return plan


def _mid_range_waypoint(axes: list[MotionAxis]) -> np.ndarray:
    return np.array(
        [0.5 * (axis.lower + axis.upper) for axis in axes], dtype=float
    )


@gated("path_planning.plan_motion_path")
def plan_motion_path(
    assembly: Assembly,
    q_start: dict[str, float] | None = None,
    q_goal: dict[str, float] | None = None,
    *,
    samples: int = DEFAULT_PATH_SAMPLES,
    refine_steps: int = DEFAULT_REFINE_STEPS,
    metric: MetricName = "mass_matrix",
    waypoint_tries: int = DEFAULT_WAYPOINT_TRIES,
    seed: int = 20260726,
) -> PathPlan:
    """Plan a collision-free geodesic, with a short waypoint homotopy if needed."""

    axes = motion_axes(assembly)
    chain = build_chain(assembly) if axes and metric == "mass_matrix" else None
    direct = check_path_clearance(
        assembly,
        q_start,
        q_goal,
        samples=samples,
        refine_steps=refine_steps,
        metric=metric,
        chain=chain,
    )
    if direct.collision_free or not axes:
        return direct

    start = configuration_vector(axes, direct.q_start)
    goal = configuration_vector(axes, direct.q_goal)
    rng = np.random.default_rng(seed)
    candidates: list[np.ndarray] = [_mid_range_waypoint(axes)]
    span = np.array([axis.travel for axis in axes], dtype=float)
    for _ in range(max(waypoint_tries, 0)):
        offset = rng.normal(0.0, 0.25, size=len(axes)) * span
        candidates.append(
            _clamp_vector(axes, 0.5 * (start + goal) + offset)
        )

    for waypoint in candidates:
        mid = configuration_dict(axes, waypoint)
        if collisions_at(assembly, mid):
            continue
        first = check_path_clearance(
            assembly,
            direct.q_start,
            mid,
            samples=max(samples // 2 + 1, 5),
            refine_steps=refine_steps,
            metric=metric,
            chain=chain,
        )
        if not first.collision_free:
            continue
        second = check_path_clearance(
            assembly,
            mid,
            direct.q_goal,
            samples=max(samples // 2 + 1, 5),
            refine_steps=refine_steps,
            metric=metric,
            chain=chain,
        )
        if not second.collision_free:
            continue
        combined_points = [
            configuration_vector(axes, item.joints) for item in first.samples
        ]
        combined_points.extend(
            configuration_vector(axes, item.joints)
            for item in second.samples[1:]
        )
        points = np.vstack(combined_points)
        annotated = _annotate_samples(
            assembly, axes, chain, points, metric=metric
        )
        return PathPlan(
            assembly_id=assembly.id,
            joint_order=direct.joint_order,
            q_start=direct.q_start,
            q_goal=direct.q_goal,
            metric=metric,
            sample_count=len(annotated),
            collision_free=True,
            length_metric=round(
                _path_length(chain, axes, points, metric=metric), 9
            ),
            length_euclidean=round(_euclidean_length(points), 9),
            samples=annotated,
            blocked=[],
            waypoints=[mid],
            method="geodesic_via_waypoint",
            fidelity="estimated",
        )

    return direct


__all__ = [
    "DEFAULT_PATH_SAMPLES",
    "DEFAULT_REFINE_STEPS",
    "DEFAULT_WAYPOINT_TRIES",
    "PathPlan",
    "PathSample",
    "axis_clamp",
    "check_path_clearance",
    "collisions_at",
    "configuration_dict",
    "configuration_vector",
    "current_configuration",
    "discrete_geodesic",
    "plan_motion_path",
]
