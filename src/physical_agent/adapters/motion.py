"""Deterministic bounded reachability checks for early planning."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from .types import (
    ReachabilityQuery,
    ReachabilityResult,
    RobotWorkspace,
    Vector3,
)

if TYPE_CHECKING:
    from physical_agent.core.models import Robot


class DeterministicReachabilityAdapter:
    """Conservative spherical-workspace reachability approximation.

    This verifier is deliberately not an IK solver.  It is a deterministic,
    cheap pre-filter with explicit bounds and typed output; a future IK adapter
    can implement the same boundary.
    """

    def __init__(
        self,
        workspaces: Iterable[RobotWorkspace],
        *,
        seed: int,
    ) -> None:
        ordered = tuple(sorted(workspaces, key=lambda item: item.arm_id))
        if not ordered:
            raise ValueError("at least one robot workspace is required")
        if len({item.arm_id for item in ordered}) != len(ordered):
            raise ValueError("robot workspace arm IDs must be unique")
        self._workspaces = ordered
        self._seed = int(seed)

    @property
    def workspaces(self) -> tuple[RobotWorkspace, ...]:
        return self._workspaces

    @classmethod
    def from_robot_record(
        cls,
        robot: "Robot | Mapping[str, Any] | Any",
        *,
        seed: int,
    ) -> DeterministicReachabilityAdapter:
        if isinstance(robot, Mapping):
            record = robot
        elif hasattr(robot, "model_dump"):
            record = robot.model_dump(mode="python")
        elif is_dataclass(robot):
            record = asdict(robot)
        else:
            record = vars(robot)
        raw_workspaces = record.get("workspaces")
        if raw_workspaces is None and isinstance(record.get("kinematics"), Mapping):
            raw_workspaces = record["kinematics"].get("workspaces")
        if not isinstance(raw_workspaces, list):
            raise ValueError("robot record requires a workspaces list")
        parsed = []
        for item in raw_workspaces:
            if not isinstance(item, Mapping):
                raise ValueError("workspace entries must be mappings")
            shoulder = item.get("shoulder_position_m", item.get("origin_m"))
            if shoulder is None:
                raise ValueError("workspace requires shoulder_position_m")
            parsed.append(
                RobotWorkspace(
                    arm_id=str(item["arm_id"]),
                    shoulder_position_m=Vector3.from_value(shoulder),
                    minimum_reach_m=float(item.get("minimum_reach_m", 0.0)),
                    maximum_reach_m=float(item["maximum_reach_m"]),
                    minimum_z_m=float(item["minimum_z_m"]),
                    maximum_z_m=float(item["maximum_z_m"]),
                )
            )
        return cls(parsed, seed=seed)

    def check(self, query: ReachabilityQuery) -> ReachabilityResult:
        allowed = set(query.allowed_arms)
        candidates = tuple(
            item
            for item in self._workspaces
            if not allowed or item.arm_id in allowed
        )
        evaluated = tuple(item.arm_id for item in candidates)
        if not candidates:
            return ReachabilityResult(
                query_id=query.query_id,
                reachable=False,
                selected_arm=None,
                distance_m=None,
                evaluated_arms=evaluated,
                reason_code="no_allowed_arm",
                seed=self._seed,
            )

        feasible: list[tuple[float, str]] = []
        radial_only: list[tuple[float, str]] = []
        for workspace in candidates:
            distance = (query.target_m - workspace.shoulder_position_m).norm
            if workspace.minimum_reach_m <= distance <= workspace.maximum_reach_m:
                radial_only.append((distance, workspace.arm_id))
                if workspace.minimum_z_m <= query.target_m.z <= workspace.maximum_z_m:
                    feasible.append((distance, workspace.arm_id))
        feasible.sort(key=lambda item: (item[0], item[1]))
        if feasible:
            distance, arm_id = feasible[0]
            return ReachabilityResult(
                query_id=query.query_id,
                reachable=True,
                selected_arm=arm_id,
                distance_m=distance,
                evaluated_arms=evaluated,
                reason_code="reachable",
                seed=self._seed,
            )
        reason = "z_out_of_bounds" if radial_only else "outside_radial_workspace"
        return ReachabilityResult(
            query_id=query.query_id,
            reachable=False,
            selected_arm=None,
            distance_m=None,
            evaluated_arms=evaluated,
            reason_code=reason,
            seed=self._seed,
        )

