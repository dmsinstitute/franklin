"""Close kinematic loops on top of the spanning-tree mate graph.

``Assembly.solve`` places parts along a tree. A second attachment that would
make an instance have two parents is recorded as ``Mate.role == "closure"``.
This module measures how far those ports miss each other and projects free
tree-joint values with damped least squares until the residual is small.

Fidelity is ``estimated``: finite samples, planar-friendly position residuals,
no continuous uniqueness proof. Closing here is the kinematic precondition for
``compile_articulated(..., enforce_closures=True)``, which then emits MuJoCo
``connect`` equalities so dynamics respect the loop. An open residual refuses
that compile path rather than silently simulating a tree-only plant.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly, Mate, _flip_matrix
from .motion import motion_axes
from .solids import Transform

JACOBIAN_STEP = 1e-6
INITIAL_DAMPING = 1e-3


class ClosureViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    child: str
    parent: str
    residual_m: float
    detail: str


class LoopClosureReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    status: Literal["closed", "failed", "no_closures"] = "no_closures"
    iterations: int = 0
    residual_m: float = 0.0
    joints: dict[str, float] = Field(default_factory=dict)
    violations: list[ClosureViolation] = Field(default_factory=list)
    free_joint_count: int = 0
    closure_count: int = 0
    fidelity: str = "estimated"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["note"] = (
            "Damped least-squares on free tree joints against closure-mate "
            "port origins. Not a full loop-dynamics or parallel-mechanism "
            "solver."
        )
        return payload


@gated("physical_agent.hardware.loop_closure.desired_child_world")
def desired_child_world(
    assembly: Assembly,
    mate: Mate,
    placements: dict[str, Transform],
    *,
    joint_value: float = 0.0,
) -> Transform:
    """Where the closure mate would put the child if it were a tree mate."""

    parent_world = placements[mate.parent].matrix
    parent_port = assembly.instance(mate.parent).part.port(mate.parent_port)
    child_port = assembly.instance(mate.child).part.port(mate.child_port)
    roll = mate.roll_rad + (joint_value if mate.joint == "revolute" else 0.0)
    offset = mate.offset_m
    slide = list(mate.slide_m)
    if mate.joint == "prismatic":
        if mate.joint_axis == "x":
            slide[0] += joint_value
        elif mate.joint_axis == "y":
            slide[1] += joint_value
        else:
            offset += joint_value
    matrix = (
        parent_world
        @ parent_port.transform.matrix
        @ _flip_matrix(roll, offset, (slide[0], slide[1]))
        @ np.linalg.inv(child_port.transform.matrix)
    )
    return Transform.from_matrix(matrix)


@gated("physical_agent.hardware.loop_closure.closure_residuals")
def closure_residuals(
    assembly: Assembly,
    poses: dict[str, float] | None = None,
) -> list[ClosureViolation]:
    """Position miss at each closure mate (port-origin distance)."""

    closures = assembly.closure_mates()
    if not closures:
        return []
    placements = assembly.solve(poses)
    violations: list[ClosureViolation] = []
    for mate in closures:
        actual = placements[mate.child]
        desired = desired_child_world(assembly, mate, placements, joint_value=0.0)
        child_port = assembly.instance(mate.child).part.port(mate.child_port)
        actual_origin = actual.compose(child_port.transform).position_m
        desired_origin = desired.compose(child_port.transform).position_m
        delta = np.asarray(actual_origin, dtype=float) - np.asarray(
            desired_origin, dtype=float
        )
        residual = float(np.linalg.norm(delta))
        violations.append(
            ClosureViolation(
                child=mate.child,
                parent=mate.parent,
                residual_m=residual,
                detail=(
                    f"|{mate.child}.{mate.child_port}-"
                    f"{mate.parent}.{mate.parent_port}|={residual:.6g} m"
                ),
            )
        )
    return violations


def _residual_vector(
    assembly: Assembly, poses: dict[str, float]
) -> np.ndarray:
    closures = assembly.closure_mates()
    placements = assembly.solve(poses)
    chunks: list[np.ndarray] = []
    for mate in closures:
        child_port = assembly.instance(mate.child).part.port(mate.child_port)
        actual = placements[mate.child].compose(child_port.transform).position_m
        desired = (
            desired_child_world(assembly, mate, placements, joint_value=0.0)
            .compose(child_port.transform)
            .position_m
        )
        chunks.append(
            np.asarray(actual, dtype=float) - np.asarray(desired, dtype=float)
        )
    if not chunks:
        return np.zeros(0)
    return np.concatenate(chunks)


@gated("loop_closure.solve_closures")
def solve_closures(
    assembly: Assembly,
    *,
    driven: dict[str, float] | None = None,
    free_joints: list[str] | None = None,
    iterations: int = 40,
    tolerance_m: float = 1e-5,
    write_poses: bool = True,
) -> LoopClosureReport:
    """Adjust free tree joints until closure mates meet within tolerance.

    ``driven`` joint values stay fixed (e.g. crank angle). Remaining movable
    tree joints are the unknowns unless ``free_joints`` names them explicitly.
    """

    closures = assembly.closure_mates()
    if not closures:
        return LoopClosureReport(
            passed=True,
            status="no_closures",
            joints=dict(driven or {}),
        )

    axes = {axis.instance_id: axis for axis in motion_axes(assembly)}
    driven = dict(driven or {})
    if free_joints is None:
        free = [name for name in axes if name not in driven]
    else:
        free = [name for name in free_joints if name in axes]
        missing = [name for name in free_joints if name not in axes]
        if missing:
            raise ValueError(
                f"free_joints not tree joints: {missing}; "
                f"available {sorted(axes)}"
            )

    poses = {name: axis.pose for name, axis in axes.items()}
    poses.update(driven)
    for name in free:
        poses.setdefault(name, axes[name].pose)

    if not free:
        violations = closure_residuals(assembly, poses)
        residual = max((item.residual_m for item in violations), default=0.0)
        return LoopClosureReport(
            passed=residual <= tolerance_m,
            status="closed" if residual <= tolerance_m else "failed",
            residual_m=residual,
            joints=dict(poses),
            violations=violations,
            free_joint_count=0,
            closure_count=len(closures),
        )

    damping = INITIAL_DAMPING
    used = 0
    for used in range(1, max(iterations, 1) + 1):
        error = _residual_vector(assembly, poses)
        residual = float(np.linalg.norm(error))
        if residual <= tolerance_m:
            break
        columns: list[np.ndarray] = []
        for name in free:
            plus = dict(poses)
            minus = dict(poses)
            step = JACOBIAN_STEP
            plus[name] = poses[name] + step
            minus[name] = poses[name] - step
            plus[name] = max(axes[name].lower, min(axes[name].upper, plus[name]))
            minus[name] = max(
                axes[name].lower, min(axes[name].upper, minus[name])
            )
            denom = plus[name] - minus[name]
            if abs(denom) < 1e-15:
                columns.append(np.zeros_like(error))
                continue
            columns.append(
                (
                    _residual_vector(assembly, plus)
                    - _residual_vector(assembly, minus)
                )
                / denom
            )
        jacobian = np.column_stack(columns)
        gram = jacobian.T @ jacobian
        rhs = -jacobian.T @ error
        try:
            delta = np.linalg.solve(
                gram + damping * np.eye(len(free)), rhs
            )
        except np.linalg.LinAlgError:
            damping *= 10.0
            continue
        trial = dict(poses)
        for index, name in enumerate(free):
            trial[name] = max(
                axes[name].lower,
                min(axes[name].upper, poses[name] + float(delta[index])),
            )
        trial_error = float(np.linalg.norm(_residual_vector(assembly, trial)))
        if trial_error < residual:
            poses = trial
            damping = max(damping * 0.5, 1e-8)
        else:
            damping *= 4.0

    violations = closure_residuals(assembly, poses)
    residual = max((item.residual_m for item in violations), default=0.0)
    passed = residual <= tolerance_m
    if write_poses and passed:
        for mate in assembly.tree_mates():
            if mate.child in poses and mate.joint != "fixed":
                mate.pose = float(poses[mate.child])

    return LoopClosureReport(
        passed=passed,
        status="closed" if passed else "failed",
        iterations=used,
        residual_m=residual,
        joints={key: float(value) for key, value in poses.items()},
        violations=violations,
        free_joint_count=len(free),
        closure_count=len(closures),
    )


__all__ = [
    "ClosureViolation",
    "LoopClosureReport",
    "closure_residuals",
    "desired_child_world",
    "solve_closures",
]
