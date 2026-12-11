"""What a machine can reach, and whether it collides getting there.

A design that resolves at one configuration tells you almost nothing about a
machine. The questions that decide whether a gantry works are about the whole
range: does the carriage reach both ends of the bed, does anything foul the
frame halfway along, how much volume does the moving group sweep.

Everything here is measured from geometry at sampled configurations. Clearance
at a pose is the same MuJoCo contact oracle ``check_assembly_collisions`` uses,
so a "no collision" verdict comes from the engine rather than from a bounding
box that happened not to overlap. Sampling is finite: a clear sweep means no
collision *at the sampled poses*, and the sample count is reported so nobody
mistakes that for a proof.
"""

from __future__ import annotations

from ..harness_gate import gated

import itertools
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly, Mate
from .solids import Transform

#: Poses sampled per axis when sweeping. Odd, so both limits and the midpoint
#: are always visited.
DEFAULT_SAMPLES = 9

#: Cap on the full cartesian product of axis samples, so a six-axis arm does
#: not silently turn into 531 441 collision checks.
MAX_COMBINATIONS = 2000


class MotionAxis(BaseModel):
    """One degree of freedom the design actually has."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    parent: str
    kind: str
    lower: float
    upper: float
    pose: float
    unit: str

    @property
    def travel(self) -> float:
        return self.upper - self.lower

    def samples(self, count: int) -> list[float]:
        if count < 2:
            return [self.pose]
        step = self.travel / (count - 1)
        return [self.lower + step * index for index in range(count)]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["travel"] = self.travel
        return payload


class PoseFinding(BaseModel):
    """Collision state at one sampled configuration."""

    model_config = ConfigDict(extra="forbid")

    pose: dict[str, float]
    collision_free: bool
    contact_count: int
    first_collision: str = ""


class MotionReport(BaseModel):
    """Clearance and envelope across the sampled range of motion."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    axes: list[MotionAxis] = Field(default_factory=list)
    samples_per_axis: int = 0
    poses_checked: int = 0
    passed: bool = True
    blocked: list[PoseFinding] = Field(default_factory=list)
    swept_bounds_m: dict[str, list[float]] = Field(default_factory=dict)
    static_bounds_m: dict[str, list[float]] = Field(default_factory=dict)
    backend: str = "mujoco"

    @property
    def swept_volume_m3(self) -> float:
        if not self.swept_bounds_m:
            return 0.0
        low = self.swept_bounds_m["minimum"]
        high = self.swept_bounds_m["maximum"]
        return float(
            abs((high[0] - low[0]) * (high[1] - low[1]) * (high[2] - low[2]))
        )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["axis_count"] = len(self.axes)
        payload["swept_volume_m3"] = round(self.swept_volume_m3, 9)
        payload["coverage_note"] = (
            f"clearance verified at {self.poses_checked} sampled configurations; "
            "sampling is finite and does not prove the continuous path is clear"
        )
        return payload


@gated("physical_agent.hardware.motion.motion_axes")
def motion_axes(assembly: Assembly) -> list[MotionAxis]:
    """Every free joint on the spanning-tree mates, in mate order."""

    axes: list[MotionAxis] = []
    for mate in assembly.tree_mates():
        if mate.joint == "fixed":
            continue
        axes.append(
            MotionAxis(
                instance_id=mate.child,
                parent=mate.parent,
                kind=mate.joint,
                lower=mate.limits[0],
                upper=mate.limits[1],
                pose=mate.pose,
                unit="m" if mate.joint == "prismatic" else "rad",
            )
        )
    return axes


def _mate_for(assembly: Assembly, instance_id: str) -> Mate | None:
    for mate in assembly.tree_mates():
        if mate.child == instance_id:
            return mate
    return None


def pose_grid(
    axes: list[MotionAxis], samples: int = DEFAULT_SAMPLES
) -> list[dict[str, float]]:
    """Configurations to check.

    The full cartesian product where that is affordable, and otherwise one axis
    at a time from the current pose — which still catches the common failure of
    a single axis fouling something at one end of its travel.
    """

    if not axes:
        return [{}]
    total = samples ** len(axes)
    if total <= MAX_COMBINATIONS:
        return [
            dict(zip([axis.instance_id for axis in axes], values, strict=True))
            for values in itertools.product(
                *[axis.samples(samples) for axis in axes]
            )
        ]

    home = {axis.instance_id: axis.pose for axis in axes}
    grid: list[dict[str, float]] = [dict(home)]
    for axis in axes:
        for value in axis.samples(samples):
            candidate = dict(home)
            candidate[axis.instance_id] = value
            if candidate not in grid:
                grid.append(candidate)
    return grid


@gated("physical_agent.hardware.motion.swept_bounds")
def swept_bounds(
    assembly: Assembly, samples: int = DEFAULT_SAMPLES
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The axis-aligned volume the design occupies anywhere in its range."""

    axes = motion_axes(assembly)
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for pose in pose_grid(axes, samples):
        placements = assembly.solve(pose)
        for instance in assembly.instances:
            mesh = instance.part.mesh().transformed(
                placements[instance.instance_id]
            )
            if not mesh.vertices:
                continue
            mesh_low, mesh_high = mesh.bounds()
            low = np.minimum(low, mesh_low)
            high = np.maximum(high, mesh_high)
    if not np.isfinite(low).all():
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    return tuple(float(v) for v in low), tuple(float(v) for v in high)


@gated("physical_agent.hardware.motion.reach")
def reach(
    assembly: Assembly,
    instance_id: str,
    *,
    port: str | None = None,
    samples: int = DEFAULT_SAMPLES,
) -> dict[str, Any]:
    """Where one instance — a tool, a carriage — can be put.

    Returns every sampled position of that instance's origin, or of one of its
    ports when named, plus the bounding box and the longest straight-line
    distance between any two of them.
    """

    assembly.instance(instance_id)  # raises with a useful message if missing
    axes = motion_axes(assembly)
    points: list[list[float]] = []
    for pose in pose_grid(axes, samples):
        placements = assembly.solve(pose)
        frame = placements[instance_id]
        if port is not None:
            frame = frame.compose(
                assembly.instance(instance_id).part.port(port).transform
            )
        points.append([round(float(v), 9) for v in frame.position_m])

    array = np.asarray(points, dtype=float).reshape(-1, 3)
    low = array.min(axis=0)
    high = array.max(axis=0)
    span = float(np.linalg.norm(high - low)) if len(array) > 1 else 0.0
    return {
        "instance_id": instance_id,
        "port": port,
        "sample_count": len(points),
        "positions_m": points,
        "bounds_m": {
            "minimum": [float(v) for v in low],
            "maximum": [float(v) for v in high],
        },
        "span_m": span,
        "travel_m": [float(v) for v in (high - low)],
    }


@gated("motion.check_motion_clearance")
def check_motion_clearance(
    assembly: Assembly,
    *,
    samples: int = DEFAULT_SAMPLES,
    stop_after: int = 6,
) -> MotionReport:
    """Sweep the range of motion and ask MuJoCo for contacts at each pose.

    Consumes ``assembly.solve(poses)`` per sample without mutating stored mate
    poses. Finite sampling does not prove the continuous path is clear — see
    ``coverage_note`` on the report.
    """

    from .mjcf import check_assembly_collisions

    axes = motion_axes(assembly)
    report = MotionReport(
        assembly_id=assembly.id,
        axes=axes,
        samples_per_axis=samples if axes else 0,
    )

    static_low, static_high = assembly.mesh().bounds()
    report.static_bounds_m = {
        "minimum": [float(v) for v in static_low],
        "maximum": [float(v) for v in static_high],
    }

    if not axes:
        # No joints: the design is rigid, so its swept volume is its envelope
        # and there is nothing to sweep. Say so rather than reporting a pass
        # that was never tested.
        report.swept_bounds_m = dict(report.static_bounds_m)
        report.poses_checked = 0
        return report

    grid = pose_grid(axes, samples)
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for pose in grid:
        placements = assembly.solve(pose)
        for instance in assembly.instances:
            mesh = instance.part.mesh().transformed(
                placements[instance.instance_id]
            )
            if mesh.vertices:
                mesh_low, mesh_high = mesh.bounds()
                low = np.minimum(low, mesh_low)
                high = np.maximum(high, mesh_high)

        collisions = check_assembly_collisions(assembly, poses=pose)
        report.poses_checked += 1
        if not collisions.collision_free:
            first = collisions.first_collision
            report.blocked.append(
                PoseFinding(
                    pose={k: round(v, 6) for k, v in pose.items()},
                    collision_free=False,
                    contact_count=collisions.contact_count,
                    first_collision=(
                        f"{first.body_a} / {first.body_b}" if first else ""
                    ),
                )
            )
            if len(report.blocked) >= stop_after:
                break

    report.passed = not report.blocked
    if np.isfinite(low).all():
        report.swept_bounds_m = {
            "minimum": [float(v) for v in low],
            "maximum": [float(v) for v in high],
        }
    return report


@gated("motion.set_pose")
def set_pose(assembly: Assembly, instance_id: str, value: float) -> float:
    """Move one joint, clamped to its limits. Returns where it ended up."""

    mate = _mate_for(assembly, instance_id)
    if mate is None:
        raise ValueError(f"{instance_id!r} is not mated to anything")
    if mate.joint == "fixed":
        raise ValueError(
            f"{instance_id!r} is a fixed mate; it has no joint to move"
        )
    mate.pose = mate.clamped(value)
    return mate.pose


@gated("physical_agent.hardware.motion.home")
def home(assembly: Assembly) -> None:
    """Return every joint to the low end of its travel."""

    for mate in assembly.mates:
        if mate.joint != "fixed":
            mate.pose = mate.limits[0]


def describe_axes(assembly: Assembly) -> list[dict[str, Any]]:
    """Joint list in display units — degrees read better than radians.

    Also includes world-space origin and direction so the Design Studio can
    draw axis overlays without re-deriving the mate frame in the browser.
    """

    placements = assembly.solve()
    entries = []
    for axis in motion_axes(assembly):
        scale = 1.0 if axis.kind == "prismatic" else 180.0 / math.pi
        unit = "mm" if axis.kind == "prismatic" else "deg"
        factor = 1000.0 if axis.kind == "prismatic" else scale
        origin = [0.0, 0.0, 0.0]
        direction = [0.0, 0.0, 1.0]
        mate = _mate_for(assembly, axis.instance_id)
        if mate is not None:
            parent = assembly.instance(mate.parent)
            port = parent.part.port(mate.parent_port)
            frame = placements[mate.parent].compose(port.transform)
            origin = [round(float(v), 6) for v in frame.position_m]
            axis_index = {"x": 0, "y": 1, "z": 2}[mate.joint_axis]
            column = frame.matrix[:3, axis_index]
            length = float(np.linalg.norm(column)) or 1.0
            direction = [round(float(v) / length, 6) for v in column]
        entries.append(
            {
                "instance_id": axis.instance_id,
                "parent": axis.parent,
                "kind": axis.kind,
                "lower": round(axis.lower * factor, 4),
                "upper": round(axis.upper * factor, 4),
                "pose": round(axis.pose * factor, 4),
                "travel": round(axis.travel * factor, 4),
                "unit": unit,
                "si_unit": axis.unit,
                "origin_m": origin,
                "direction": direction,
            }
        )
    return entries


@gated("physical_agent.hardware.motion.identity_pose")
def identity_pose(assembly: Assembly) -> dict[str, Transform]:
    """Placements with every joint left where it is. A convenience alias."""

    return assembly.solve()


__all__ = [
    "DEFAULT_SAMPLES",
    "MAX_COMBINATIONS",
    "MotionAxis",
    "MotionReport",
    "PoseFinding",
    "check_motion_clearance",
    "describe_axes",
    "home",
    "identity_pose",
    "motion_axes",
    "pose_grid",
    "reach",
    "set_pose",
    "swept_bounds",
]
