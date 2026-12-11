"""Typed objectives and geometric success predicates.

A success predicate is a pure function of :class:`ObservedState`.  It may not
consult the plan, the executor, the UI, or an agent's opinion — only measured
state.  Every threshold is explicit, SI, and recorded as evidence.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from physical_agent.sim.scene import BlockMoveScene
from physical_agent.sim.state import ObservedState


class CheckResult(BaseModel):
    """One machine-evaluated condition with its measurement."""

    model_config = ConfigDict(extra="forbid")

    name: str
    passed: bool
    detail: str = ""
    measured: Any = None
    expected: Any = None

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SuccessReport(BaseModel):
    """The judged outcome of a task, computed only from observed state."""

    model_config = ConfigDict(extra="forbid")

    objective_id: str
    passed: bool
    checks: list[CheckResult]
    evaluated_at_sim_time_s: float
    evidence: dict[str, Any] = Field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class BlockInContainerObjective(BaseModel):
    """"Move the red block from the table into the container."

    Pass condition: the block's centre lies inside the container's interior
    volume, the block is at rest, and the gripper is no longer holding it.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    objective_id: str = "move_block_into_container_v1"
    description: str = "Move the red block from the table into the container."
    target_body: str = "block"
    linear_rest_tolerance_m_s: float = Field(default=0.01, gt=0)
    angular_rest_tolerance_rad_s: float = Field(default=0.20, gt=0)
    interior_margin_m: float = Field(
        default=0.0,
        ge=0.0,
        description="Extra inset applied to the container interior bounds.",
    )

    def evaluate(
        self, scene: BlockMoveScene, observed: ObservedState
    ) -> SuccessReport:
        """Judge the objective from measured state alone."""

        body = observed.body(self.target_body)
        x, y, z = body.pose.position_m
        bound_x, bound_y, bound_z = scene.container_interior_bounds()
        margin = self.interior_margin_m

        inside_x = bound_x.contains(x, tolerance=-margin)
        inside_y = bound_y.contains(y, tolerance=-margin)
        inside_z = bound_z.contains(z, tolerance=-margin)
        at_rest = (
            body.speed_m_s <= self.linear_rest_tolerance_m_s
            and body.angular_speed_rad_s <= self.angular_rest_tolerance_rad_s
        )
        held = observed.touching("block_geom", "finger_left_pad") and observed.touching(
            "block_geom", "finger_right_pad"
        )

        checks = [
            CheckResult(
                name="block_inside_container_x",
                passed=inside_x,
                measured=x,
                expected=bound_x.as_dict(),
                detail="block centre x within container interior",
            ),
            CheckResult(
                name="block_inside_container_y",
                passed=inside_y,
                measured=y,
                expected=bound_y.as_dict(),
                detail="block centre y within container interior",
            ),
            CheckResult(
                name="block_inside_container_z",
                passed=inside_z,
                measured=z,
                expected=bound_z.as_dict(),
                detail="block centre z within container interior",
            ),
            CheckResult(
                name="block_at_rest",
                passed=at_rest,
                measured={
                    "linear_m_s": body.speed_m_s,
                    "angular_rad_s": body.angular_speed_rad_s,
                },
                expected={
                    "linear_m_s": self.linear_rest_tolerance_m_s,
                    "angular_rad_s": self.angular_rest_tolerance_rad_s,
                },
                detail="block has settled",
            ),
            CheckResult(
                name="block_released",
                passed=not held,
                measured={"grasped": held},
                expected={"grasped": False},
                detail="gripper is no longer holding the block",
            ),
        ]

        return SuccessReport(
            objective_id=self.objective_id,
            passed=all(item.passed for item in checks),
            checks=checks,
            evaluated_at_sim_time_s=observed.sim_time_s,
            evidence={
                "target_body": self.target_body,
                "block_position_m": [x, y, z],
                "container_interior_bounds_m": {
                    "x": bound_x.as_dict(),
                    "y": bound_y.as_dict(),
                    "z": bound_z.as_dict(),
                },
                "units": "SI",
            },
        )


__all__ = ["BlockInContainerObjective", "CheckResult", "SuccessReport"]
