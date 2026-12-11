"""Geometric constraint mates — a thin layer above rigid port mates.

Port mates fully constrain a child to a parent. Real CAD also needs softer
relationships: keep two faces parallel, hold an axis distance, freeze a gap
along Z. This module records those constraints and applies a small iterative
solver that adjusts ``world_transform`` on free (unmated) instances.

This is not a general variational CAD kernel. It handles:

* ``parallel_z`` — instance local +Z parallel to another instance's +Z (or world)
* ``distance_xy`` — horizontal distance between instance origins
* ``clearance_z`` — minimum / exact gap between envelopes along world Z
* ``coplanar_z`` — align envelope bottoms (or tops) to the same Z

Failures are reported; nothing invents a solution when the system is over-
constrained against existing rigid mates.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .solids import Transform

ConstraintKind = Literal[
    "parallel_z",
    "distance_xy",
    "clearance_z",
    "coplanar_z",
]


class Constraint(BaseModel):
    """One geometric relationship between instances (or world)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: ConstraintKind
    a: str
    b: str | None = None  # None => world frame
    value_m: float | None = None
    tolerance_m: float = 1e-4
    enabled: bool = True
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ConstraintViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    constraint_id: str
    kind: ConstraintKind
    residual: float
    passed: bool
    detail: str


class ConstraintReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    iterations: int
    applied: int
    skipped_rigid: int
    violations: list[ConstraintViolation] = Field(default_factory=list)
    status: Literal["satisfied", "non_converged", "overconstrained"] = "satisfied"
    conflicts: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["note"] = (
            "Lite iterative solver. non_converged names constraints that "
            "still violate after the last pass; overconstrained is rigid "
            "mates blocking a residual."
        )
        return payload


class ConstraintSet(BaseModel):
    """Constraints attached to an assembly (stored beside mates in parameters)."""

    model_config = ConfigDict(extra="forbid")

    constraints: list[Constraint] = Field(default_factory=list)

    @gated("physical_agent.hardware.constraints.ConstraintSet.add")
    def add(self, constraint: Constraint) -> None:
        self.constraints = [
            item for item in self.constraints if item.id != constraint.id
        ]
        self.constraints.append(constraint)

    @gated("physical_agent.hardware.constraints.ConstraintSet.remove")
    def remove(self, constraint_id: str) -> None:
        self.constraints = [
            item for item in self.constraints if item.id != constraint_id
        ]

    def as_dict(self) -> dict[str, Any]:
        return {"constraints": [item.as_dict() for item in self.constraints]}


def _z_axis(transform: Transform) -> np.ndarray:
    matrix = transform.matrix
    axis = matrix[:3, 2]
    return axis / (np.linalg.norm(axis) + 1e-18)


def _origin(transform: Transform) -> np.ndarray:
    return np.asarray(transform.position_m, dtype=float)


def _envelope(assembly: Assembly, instance_id: str, placements: dict[str, Transform]):
    instance = assembly.instance(instance_id)
    mesh = instance.part.mesh().transformed(placements[instance_id])
    return mesh.bounds()


def _rigid_children(assembly: Assembly) -> set[str]:
    return {mate.child for mate in assembly.tree_mates()}


@gated("constraints.measure_constraint")
def measure_constraint(
    assembly: Assembly,
    constraint: Constraint,
    placements: dict[str, Transform] | None = None,
) -> ConstraintViolation:
    """Evaluate one constraint without modifying the assembly."""

    placements = placements or assembly.solve()
    if constraint.a not in placements:
        return ConstraintViolation(
            constraint_id=constraint.id,
            kind=constraint.kind,
            residual=float("inf"),
            passed=False,
            detail=f"unknown instance {constraint.a!r}",
        )
    if constraint.b is not None and constraint.b not in placements:
        return ConstraintViolation(
            constraint_id=constraint.id,
            kind=constraint.kind,
            residual=float("inf"),
            passed=False,
            detail=f"unknown instance {constraint.b!r}",
        )

    if constraint.kind == "parallel_z":
        axis_a = _z_axis(placements[constraint.a])
        axis_b = (
            np.array([0.0, 0.0, 1.0])
            if constraint.b is None
            else _z_axis(placements[constraint.b])
        )
        # 0 => parallel (same or opposite).
        residual = float(1.0 - abs(float(np.dot(axis_a, axis_b))))
        return ConstraintViolation(
            constraint_id=constraint.id,
            kind=constraint.kind,
            residual=residual,
            passed=residual <= max(constraint.tolerance_m, 1e-6),
            detail=f"|1 - |za·zb|| = {residual:.6f}",
        )

    if constraint.kind == "distance_xy":
        if constraint.value_m is None:
            return ConstraintViolation(
                constraint_id=constraint.id,
                kind=constraint.kind,
                residual=float("inf"),
                passed=False,
                detail="distance_xy requires value_m",
            )
        origin_a = _origin(placements[constraint.a])
        origin_b = (
            np.zeros(3)
            if constraint.b is None
            else _origin(placements[constraint.b])
        )
        measured = float(np.linalg.norm((origin_a - origin_b)[:2]))
        residual = abs(measured - float(constraint.value_m))
        return ConstraintViolation(
            constraint_id=constraint.id,
            kind=constraint.kind,
            residual=residual,
            passed=residual <= constraint.tolerance_m,
            detail=f"xy distance {measured:.6f} m vs {constraint.value_m:.6f} m",
        )

    if constraint.kind in {"clearance_z", "coplanar_z"}:
        low_a, high_a = _envelope(assembly, constraint.a, placements)
        if constraint.b is None:
            low_b = high_b = np.array([0.0, 0.0, 0.0])
        else:
            low_b, high_b = _envelope(assembly, constraint.b, placements)
        if constraint.kind == "coplanar_z":
            residual = abs(float(low_a[2] - low_b[2]))
            return ConstraintViolation(
                constraint_id=constraint.id,
                kind=constraint.kind,
                residual=residual,
                passed=residual <= constraint.tolerance_m,
                detail=f"bottom Δz = {residual:.6f} m",
            )
        # clearance_z: gap between envelopes along Z (positive => separated)
        gap = float(low_a[2] - high_b[2])
        target = float(constraint.value_m or 0.0)
        residual = abs(gap - target)
        return ConstraintViolation(
            constraint_id=constraint.id,
            kind=constraint.kind,
            residual=residual,
            passed=residual <= constraint.tolerance_m,
            detail=f"z clearance {gap:.6f} m vs {target:.6f} m",
        )

    return ConstraintViolation(
        constraint_id=constraint.id,
        kind=constraint.kind,
        residual=float("inf"),
        passed=False,
        detail=f"unsupported kind {constraint.kind!r}",
    )


def _set_position(assembly: Assembly, instance_id: str, position: np.ndarray) -> None:
    instance = assembly.instance(instance_id)
    current = instance.world_transform or Transform()
    instance.world_transform = Transform(
        position_m=(float(position[0]), float(position[1]), float(position[2])),
        rotation_euler_xyz_rad=current.rotation_euler_xyz_rad,
    )


def _set_rotation(
    assembly: Assembly, instance_id: str, rotation_euler_xyz_rad: tuple[float, float, float]
) -> None:
    instance = assembly.instance(instance_id)
    current = instance.world_transform or Transform()
    instance.world_transform = Transform(
        position_m=current.position_m,
        rotation_euler_xyz_rad=rotation_euler_xyz_rad,
    )


def _align_parallel_z(
    assembly: Assembly,
    constraint: Constraint,
    placements: dict[str, Transform],
    rigid: set[str],
) -> bool:
    """Rotate free instance a so its +Z matches b (or world)."""

    if constraint.a in rigid:
        if constraint.b is None or constraint.b in rigid:
            return False
        # Flip: move b instead.
        movable, reference = constraint.b, constraint.a
    else:
        movable, reference = constraint.a, constraint.b

    ref_axis = (
        np.array([0.0, 0.0, 1.0])
        if reference is None
        else _z_axis(placements[reference])
    )
    # Build a rotation that maps local +Z to ref_axis, preserving yaw roughly.
    # For the common case (align to world +Z), zero the X/Y euler angles.
    if reference is None or abs(float(ref_axis[2])) > 0.999:
        current = placements[movable]
        _set_rotation(
            assembly,
            movable,
            (0.0, 0.0, float(current.rotation_euler_xyz_rad[2])),
        )
        return True

    # General case: rotate around the axis perpendicular to za × zb.
    current = placements[movable]
    za = _z_axis(current)
    axis = np.cross(za, ref_axis)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return True
    axis = axis / norm
    angle = math.acos(max(-1.0, min(1.0, float(np.dot(za, ref_axis)))))
    # Rodrigues on the rotation matrix.
    matrix = current.matrix.copy()
    rotation = matrix[:3, :3]
    kx, ky, kz = axis
    k = np.array(
        [
            [0, -kz, ky],
            [kz, 0, -kx],
            [-ky, kx, 0],
        ],
        dtype=float,
    )
    rotated = (
        rotation
        + math.sin(angle) * (k @ rotation)
        + (1.0 - math.cos(angle)) * (k @ (k @ rotation))
    )
    matrix[:3, :3] = rotated
    new_transform = Transform.from_matrix(matrix)
    _set_rotation(assembly, movable, new_transform.rotation_euler_xyz_rad)
    return True


def _apply_distance_xy(
    assembly: Assembly,
    constraint: Constraint,
    placements: dict[str, Transform],
    rigid: set[str],
) -> bool:
    if constraint.value_m is None:
        return False
    if constraint.a in rigid and (constraint.b is None or constraint.b in rigid):
        return False
    movable = constraint.a if constraint.a not in rigid else constraint.b
    reference = constraint.b if movable == constraint.a else constraint.a
    assert movable is not None
    origin_m = _origin(placements[movable])
    origin_r = (
        np.zeros(3) if reference is None else _origin(placements[reference])
    )
    delta = origin_m - origin_r
    horizontal = delta.copy()
    horizontal[2] = 0.0
    length = float(np.linalg.norm(horizontal))
    target = float(constraint.value_m)
    if length < 1e-12:
        horizontal = np.array([1.0, 0.0, 0.0])
        length = 1.0
    scaled = origin_r + horizontal / length * target
    scaled[2] = origin_m[2]
    _set_position(assembly, movable, scaled)
    return True


def _apply_z_gap(
    assembly: Assembly,
    constraint: Constraint,
    placements: dict[str, Transform],
    rigid: set[str],
) -> bool:
    if constraint.a in rigid and (constraint.b is None or constraint.b in rigid):
        return False
    movable = constraint.a if constraint.a not in rigid else constraint.b
    assert movable is not None

    # Both constraints are defined in terms of a and b, not of whichever one
    # happens to be free. Resolving the envelopes by role first — rather than
    # by "movable" and "reference" — is what keeps the sign right when a is
    # rigidly mated and b is the one that has to move.
    low_a, high_a = _envelope(assembly, constraint.a, placements)
    if constraint.b is None:
        low_b = high_b = np.zeros(3)
    else:
        low_b, high_b = _envelope(assembly, constraint.b, placements)

    if constraint.kind == "coplanar_z":
        # low_a == low_b
        shift = (
            float(low_b[2]) - float(low_a[2])
            if movable == constraint.a
            else float(low_a[2]) - float(low_b[2])
        )
    else:
        # clearance_z: low_a - high_b == target
        target = float(constraint.value_m or 0.0)
        shift = (
            (float(high_b[2]) + target) - float(low_a[2])
            if movable == constraint.a
            else (float(low_a[2]) - target) - float(high_b[2])
        )

    origin = _origin(placements[movable])
    origin[2] += shift
    _set_position(assembly, movable, origin)
    return True


@gated("constraints.solve_constraints")
def solve_constraints(
    assembly: Assembly,
    constraints: list[Constraint],
    *,
    iterations: int = 8,
) -> ConstraintReport:
    """Iteratively apply enabled constraints to free instances."""

    rigid = _rigid_children(assembly)
    applied = 0
    skipped = 0
    enabled = [item for item in constraints if item.enabled]

    for _ in range(max(1, iterations)):
        placements = assembly.solve()
        progressed = False
        for constraint in enabled:
            if constraint.a in rigid and (
                constraint.b is None or constraint.b in rigid
            ):
                skipped += 1
                continue
            if constraint.kind == "parallel_z":
                ok = _align_parallel_z(assembly, constraint, placements, rigid)
            elif constraint.kind == "distance_xy":
                ok = _apply_distance_xy(assembly, constraint, placements, rigid)
            elif constraint.kind in {"clearance_z", "coplanar_z"}:
                ok = _apply_z_gap(assembly, constraint, placements, rigid)
            else:
                ok = False
            if ok:
                applied += 1
                progressed = True
                # Drop mates for moved instances so solve() keeps world_transform.
                moved = []
                if constraint.a not in rigid:
                    moved.append(constraint.a)
                if constraint.b is not None and constraint.b not in rigid:
                    moved.append(constraint.b)
                assembly.mates = [
                    mate for mate in assembly.mates if mate.child not in moved
                ]
                placements = assembly.solve()
        if not progressed:
            break

    placements = assembly.solve()
    violations = [
        measure_constraint(assembly, constraint, placements)
        for constraint in enabled
    ]
    passed = all(item.passed for item in violations)
    conflicts = [item.constraint_id for item in violations if not item.passed]
    if passed:
        status: Literal["satisfied", "non_converged", "overconstrained"] = "satisfied"
    elif skipped > 0 and conflicts:
        status = "overconstrained"
    else:
        status = "non_converged"
    return ConstraintReport(
        passed=passed,
        iterations=iterations,
        applied=applied,
        skipped_rigid=skipped,
        violations=violations,
        status=status,
        conflicts=conflicts,
    )


def get_constraint_set(assembly: Assembly) -> ConstraintSet:
    """Read constraints stored on the assembly."""

    return ConstraintSet(
        constraints=[
            Constraint.model_validate(item)
            for item in assembly.constraint_records
        ]
    )


@gated("constraints.set_constraint_set")
def set_constraint_set(assembly: Assembly, constraints: ConstraintSet) -> None:
    assembly.constraint_records = [
        item.as_dict() for item in constraints.constraints
    ]


__all__ = [
    "Constraint",
    "ConstraintKind",
    "ConstraintReport",
    "ConstraintSet",
    "ConstraintViolation",
    "get_constraint_set",
    "measure_constraint",
    "set_constraint_set",
    "solve_constraints",
]
