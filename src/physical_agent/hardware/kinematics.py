"""Inverse kinematics that scales past two axes.

``robotics.inverse_pose`` searched a grid and then walked downhill. That is
adequate for one prismatic axis and hopeless for an arm: the grid is
``samples ** joints`` and coordinate descent stalls in the valleys that a
serial chain is full of. A three-axis arm already costs 729 forward solves to
start, and a six-axis one is not worth attempting.

This is the standard answer — damped least squares on a numerically
differentiated Jacobian. The damping is what makes it usable near a
singularity, where the undamped pseudo-inverse asks for infinite joint speed
and the solver explodes. Joint limits are enforced during the iteration rather
than clipped afterwards, because a solution that only works if an axis winds
past its stop is not a solution.

Orientation is optional. Positioning a tool needs three numbers; pointing it
needs six, and a three-axis arm cannot do the second — so asking for
orientation on an under-actuated chain reports the residual it could not
remove instead of quietly returning a pose that misses.

Everything is measured through ``Assembly.solve``, so the IK sees exactly the
geometry the rest of Franklin does, joint limits and mate offsets included.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .motion import MotionAxis, motion_axes
from .solids import Transform

Objective = Literal["position", "pose"]

#: Finite-difference step per joint. Small enough to be local, large enough to
#: stay clear of the millimetre round-off in the solver.
JACOBIAN_STEP = 1e-6

#: Starting Levenberg-Marquardt damping, adapted per iteration.
INITIAL_DAMPING = 1e-3


class IKResult(BaseModel):
    """What the solver reached, and how honestly it got there."""

    model_config = ConfigDict(extra="forbid")

    converged: bool
    joints: dict[str, float] = Field(default_factory=dict)
    position_error_m: float = math.inf
    orientation_error_rad: float = 0.0
    iterations: int = 0
    objective: Objective = "position"
    achieved_position_m: list[float] = Field(default_factory=list)
    #: Axes sitting on a limit at the solution. A chain pinned against its
    #: stops has usually been asked for something just outside its workspace.
    at_limit: list[str] = Field(default_factory=list)
    #: Set when the solution was also checked against self-collision. A pose
    #: that reaches the point by putting the forearm through the column is
    #: arithmetically a solution and physically not one.
    collision_checked: bool = False
    collision_free: bool = True
    colliding_pairs: list[str] = Field(default_factory=list)
    detail: str = ""
    nullspace_applied: bool = False
    secondary_residual: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["method"] = (
            "damped_least_squares_nullspace"
            if self.nullspace_applied
            else "damped_least_squares"
        )
        return payload


def _rotation_vector(matrix: np.ndarray) -> np.ndarray:
    """Axis-angle of a rotation matrix, as a 3-vector."""

    trace = float(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(trace)
    if angle < 1e-9:
        return np.zeros(3)
    if angle > math.pi - 1e-6:
        # Near pi the skew part vanishes; recover the axis from the diagonal.
        diagonal = np.clip((np.diag(matrix) + 1.0) / 2.0, 0.0, None)
        axis = np.sqrt(diagonal)
        largest = int(np.argmax(axis))
        if axis[largest] > 1e-9:
            sign_row = matrix[largest]
            for index in range(3):
                if index != largest and axis[index] > 1e-9:
                    axis[index] = math.copysign(axis[index], sign_row[index])
        return axis / (np.linalg.norm(axis) or 1.0) * angle
    skew = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ]
    )
    return skew / (2.0 * math.sin(angle)) * angle


@gated("physical_agent.hardware.kinematics.tool_frame")
def tool_frame(
    assembly: Assembly,
    instance_id: str,
    poses: dict[str, float] | None = None,
    *,
    port: str | None = None,
) -> Transform:
    """Where the tool is, at a configuration. The forward kinematics."""

    world = assembly.solve(poses)[instance_id]
    if port is None:
        return world
    return world.compose(assembly.instance(instance_id).part.port(port).transform)


def _error(
    current: Transform, target_position: np.ndarray,
    target_rotation: np.ndarray | None,
) -> np.ndarray:
    position = target_position - np.asarray(current.position_m, dtype=float)
    if target_rotation is None:
        return position
    delta = target_rotation @ current.matrix[:3, :3].T
    return np.concatenate([position, _rotation_vector(delta)])


@gated("physical_agent.hardware.kinematics.jacobian")
def jacobian(
    assembly: Assembly,
    instance_id: str,
    axes: list[MotionAxis],
    joints: dict[str, float],
    *,
    port: str | None = None,
    with_orientation: bool = False,
) -> np.ndarray:
    """Numerical Jacobian of the tool frame with respect to the joints.

    Finite differences rather than an analytic derivation: a mate can insert an
    arbitrary offset and roll between links, so the chain is whatever the
    design says it is. Central differences would cost twice as much for
    accuracy the solver does not need.
    """

    rows = 6 if with_orientation else 3
    matrix = np.zeros((rows, len(axes)))
    base = tool_frame(assembly, instance_id, joints, port=port)
    base_position = np.asarray(base.position_m, dtype=float)
    base_rotation = base.matrix[:3, :3]

    for index, axis in enumerate(axes):
        step = JACOBIAN_STEP
        value = joints[axis.instance_id]
        # Step inward at a limit, so the derivative stays inside the workspace.
        if value + step > axis.upper:
            step = -step
        perturbed = dict(joints)
        perturbed[axis.instance_id] = axis_clamp(axis, value + step)
        actual = perturbed[axis.instance_id] - value
        if abs(actual) < 1e-12:
            continue
        moved = tool_frame(assembly, instance_id, perturbed, port=port)
        matrix[:3, index] = (
            np.asarray(moved.position_m, dtype=float) - base_position
        ) / actual
        if with_orientation:
            delta = moved.matrix[:3, :3] @ base_rotation.T
            matrix[3:, index] = _rotation_vector(delta) / actual
    return matrix


def axis_clamp(axis: MotionAxis, value: float) -> float:
    return max(axis.lower, min(axis.upper, float(value)))


@gated("kinematics.solve_ik")
def solve_ik(
    assembly: Assembly,
    instance_id: str,
    target_m: tuple[float, float, float],
    *,
    target_rotation_deg: tuple[float, float, float] | None = None,
    port: str | None = None,
    seed: dict[str, float] | None = None,
    tolerance_m: float = 1e-4,
    orientation_tolerance_deg: float = 0.5,
    max_iterations: int = 200,
    restarts: int = 4,
    avoid_self_collision: bool = False,
    preferred_joints: dict[str, float] | None = None,
) -> IKResult:
    """Joint values that put a tool at a point, and optionally an orientation.

    Damped least squares with adaptive damping and joint-limit projection.
    Restarts from scattered seeds because a serial chain has local minima, and
    a solver that reports the first one it finds will insist a reachable point
    is unreachable.
    """

    from .solids import rotation_matrix

    assembly.instance(instance_id)
    axes = motion_axes(assembly)
    objective: Objective = "position" if target_rotation_deg is None else "pose"

    target_position = np.asarray(target_m, dtype=float)
    target_rotation = (
        None
        if target_rotation_deg is None
        else rotation_matrix([math.radians(v) for v in target_rotation_deg])
    )
    with_orientation = target_rotation is not None

    if not axes:
        current = tool_frame(assembly, instance_id, None, port=port)
        error = _error(current, target_position, target_rotation)
        return IKResult(
            converged=bool(np.linalg.norm(error[:3]) <= tolerance_m),
            joints={},
            position_error_m=float(np.linalg.norm(error[:3])),
            orientation_error_rad=(
                float(np.linalg.norm(error[3:])) if with_orientation else 0.0
            ),
            objective=objective,
            achieved_position_m=[float(v) for v in current.position_m],
            detail="the design has no joints; the tool is where it is",
        )

    if with_orientation and len(axes) < 6:
        # Not fatal — a 3-axis arm can still be asked to point somewhere and
        # will do its best — but the caller should know why it will not close.
        shortfall = (
            f"{len(axes)} joints cannot generally satisfy a 6-degree-of-freedom "
            "pose; the orientation residual below is what is left over"
        )
    else:
        shortfall = ""

    rng = np.random.default_rng(20260726)
    best: IKResult | None = None

    for attempt in range(max(1, restarts)):
        if attempt == 0 and seed:
            joints = {
                axis.instance_id: axis_clamp(axis, seed.get(axis.instance_id, axis.pose))
                for axis in axes
            }
        elif attempt == 0:
            joints = {axis.instance_id: axis.pose for axis in axes}
        else:
            joints = {
                axis.instance_id: float(rng.uniform(axis.lower, axis.upper))
                for axis in axes
            }

        damping = INITIAL_DAMPING
        iterations = 0
        while iterations < max_iterations:
            iterations += 1
            current = tool_frame(assembly, instance_id, joints, port=port)
            error = _error(current, target_position, target_rotation)
            position_error = float(np.linalg.norm(error[:3]))
            orientation_error = (
                float(np.linalg.norm(error[3:])) if with_orientation else 0.0
            )
            if position_error <= tolerance_m and (
                not with_orientation
                or orientation_error <= math.radians(orientation_tolerance_deg)
            ):
                break

            matrix = jacobian(
                assembly, instance_id, axes, joints,
                port=port, with_orientation=with_orientation,
            )
            # Delta-q = J^T (J J^T + lambda^2 I)^-1 e. The damping term keeps
            # this finite when the chain is straight and the Jacobian loses
            # rank, which is exactly where an undamped solve blows up.
            square = matrix @ matrix.T
            regularised = square + (damping**2) * np.eye(square.shape[0])
            try:
                step = matrix.T @ np.linalg.solve(regularised, error)
            except np.linalg.LinAlgError:  # pragma: no cover - damping avoids it
                damping *= 10.0
                continue

            # Do not move further than the largest joint range in one go.
            longest = max((axis.travel for axis in axes), default=1.0)
            magnitude = float(np.linalg.norm(step))
            if magnitude > longest * 0.25:
                step *= (longest * 0.25) / magnitude

            candidate = {
                axis.instance_id: axis_clamp(
                    axis, joints[axis.instance_id] + float(step[index])
                )
                for index, axis in enumerate(axes)
            }
            trial = tool_frame(assembly, instance_id, candidate, port=port)
            trial_error = float(
                np.linalg.norm(_error(trial, target_position, target_rotation))
            )
            if trial_error < float(np.linalg.norm(error)):
                joints = candidate
                damping = max(damping * 0.5, 1e-6)
            else:
                # Rejected: damp harder, which shortens and straightens the
                # step toward plain gradient descent.
                damping = min(damping * 4.0, 1e3)
                if damping >= 1e3:
                    break

        nullspace_applied = False
        secondary_residual = 0.0
        if preferred_joints and len(axes) > (6 if with_orientation else 3):
            joints, secondary_residual = _nullspace_project(
                assembly,
                instance_id,
                axes,
                joints,
                preferred_joints,
                target_position,
                target_rotation,
                port=port,
                with_orientation=with_orientation,
            )
            nullspace_applied = True

        current = tool_frame(assembly, instance_id, joints, port=port)
        error = _error(current, target_position, target_rotation)
        position_error = float(np.linalg.norm(error[:3]))
        orientation_error = (
            float(np.linalg.norm(error[3:])) if with_orientation else 0.0
        )
        converged = position_error <= tolerance_m and (
            not with_orientation
            or orientation_error <= math.radians(orientation_tolerance_deg)
        )
        at_limit = [
            axis.instance_id
            for axis in axes
            if min(
                abs(joints[axis.instance_id] - axis.lower),
                abs(joints[axis.instance_id] - axis.upper),
            )
            < axis.travel * 1e-6
        ]
        colliding: list[str] = []
        if avoid_self_collision and converged:
            colliding = _collisions_at(assembly, joints)

        result = IKResult(
            converged=converged and not colliding,
            joints={k: round(v, 9) for k, v in joints.items()},
            position_error_m=position_error,
            orientation_error_rad=orientation_error,
            iterations=iterations,
            objective=objective,
            achieved_position_m=[float(v) for v in current.position_m],
            at_limit=at_limit,
            collision_checked=avoid_self_collision,
            collision_free=not colliding,
            colliding_pairs=colliding[:6],
            nullspace_applied=nullspace_applied,
            secondary_residual=secondary_residual,
            detail=(
                f"reaches the point, but the pose puts {colliding[0]} into "
                "contact; searching for another branch"
                if colliding
                else shortfall
                or (
                    ""
                    if converged
                    else f"stopped {position_error * 1000:.2f} mm short after "
                    f"{attempt + 1} attempt(s)"
                )
            ),
        )
        # A colliding solution is worse than a slightly worse clean one, so it
        # never becomes "best" unless nothing else was found.
        better = best is None or (
            (result.collision_free, -position_error)
            > (best.collision_free, -best.position_error_m)
        )
        if better:
            best = result
        if result.converged:
            return result

    assert best is not None
    return best


def _nullspace_project(
    assembly: Assembly,
    instance_id: str,
    axes: list[MotionAxis],
    joints: dict[str, float],
    preferred: dict[str, float],
    target_position: np.ndarray,
    target_rotation: np.ndarray | None,
    *,
    port: str | None,
    with_orientation: bool,
) -> tuple[dict[str, float], float]:
    """One damped null-space step toward preferred joints without growing task error."""

    matrix = jacobian(
        assembly,
        instance_id,
        axes,
        joints,
        port=port,
        with_orientation=with_orientation,
    )
    rows = matrix.shape[0]
    if len(axes) <= rows:
        residual = math.sqrt(
            sum(
                (joints[axis.instance_id] - preferred.get(axis.instance_id, joints[axis.instance_id]))
                ** 2
                for axis in axes
            )
        )
        return joints, residual
    damping = 1e-3
    square = matrix @ matrix.T + (damping**2) * np.eye(rows)
    pinv = matrix.T @ np.linalg.inv(square)
    projector = np.eye(len(axes)) - pinv @ matrix
    pref = np.array(
        [
            preferred.get(axis.instance_id, joints[axis.instance_id])
            - joints[axis.instance_id]
            for axis in axes
        ],
        dtype=float,
    )
    delta = 0.25 * (projector @ pref)
    current = tool_frame(assembly, instance_id, joints, port=port)
    baseline = float(np.linalg.norm(_error(current, target_position, target_rotation)))
    candidate = {
        axis.instance_id: axis_clamp(
            axis, joints[axis.instance_id] + float(delta[index])
        )
        for index, axis in enumerate(axes)
    }
    trial = tool_frame(assembly, instance_id, candidate, port=port)
    trial_err = float(np.linalg.norm(_error(trial, target_position, target_rotation)))
    chosen = candidate if trial_err <= baseline * 1.05 else joints
    residual = math.sqrt(
        sum(
            (chosen[axis.instance_id] - preferred.get(axis.instance_id, chosen[axis.instance_id]))
            ** 2
            for axis in axes
        )
    )
    return chosen, residual


def _collisions_at(assembly: Assembly, joints: dict[str, float]) -> list[str]:
    """Instance pairs in contact at a configuration, via the MuJoCo oracle."""

    from .path_planning import collisions_at

    return collisions_at(assembly, joints)


@gated("physical_agent.hardware.kinematics.workspace_samples")
def workspace_samples(
    assembly: Assembly,
    instance_id: str,
    *,
    count: int = 500,
    port: str | None = None,
    seed: int = 20260726,
) -> dict[str, Any]:
    """Random configurations, forward-solved, to outline what a chain reaches.

    Forward kinematics only: every point here is reachable by construction,
    which is the opposite failure mode from a swept bounding box.
    """

    axes = motion_axes(assembly)
    rng = np.random.default_rng(seed)
    points = []
    for _ in range(count):
        joints = {
            axis.instance_id: float(rng.uniform(axis.lower, axis.upper))
            for axis in axes
        }
        frame = tool_frame(assembly, instance_id, joints, port=port)
        points.append([round(float(v), 6) for v in frame.position_m])

    array = np.asarray(points, dtype=float).reshape(-1, 3)
    low, high = array.min(axis=0), array.max(axis=0)
    centre = array.mean(axis=0)
    radii = np.linalg.norm(array - centre, axis=1)
    return {
        "instance_id": instance_id,
        "sample_count": len(points),
        "joint_count": len(axes),
        "bounds_m": {
            "minimum": [float(v) for v in low],
            "maximum": [float(v) for v in high],
        },
        "centroid_m": [float(v) for v in centre],
        "max_radius_m": float(radii.max()) if len(radii) else 0.0,
        "points_m": points,
        "note": (
            "forward kinematics at random configurations; the outline is a "
            "sample of the workspace, not its boundary"
        ),
    }


__all__ = [
    "INITIAL_DAMPING",
    "JACOBIAN_STEP",
    "IKResult",
    "Objective",
    "jacobian",
    "solve_ik",
    "tool_frame",
    "workspace_samples",
]
