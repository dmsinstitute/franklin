"""A second physical transformation on the same IR, which is Gate 2.

``NEXT_TASKS.md`` states the bar plainly: a second task reusing ``Operation``,
``TaskExecutor``, ``ExecutionTrace`` and the objective protocol *unchanged*, and
"if a second task needs new executor code, the abstraction is wrong". It was
never done, so every claim about general physical state transformations rested
on exactly one transformation.

This is the second one, and it is deliberately a different *shape* of problem
rather than a variation on the first. Containment asks whether a body ended up
inside a volume — a boolean about a region. Placement asks whether it ended up
at a commanded point within a tolerance — a continuous error against a target,
which is the predicate form most real tasks actually have. If the objective
protocol only fits region tests, that is worth discovering here.

What this exercise found, and it is the substantive result: **the operations
generalised and the executor did not.** No new ``Operation`` was needed —
placement is the existing move, grasp and place primitives with a different
destination. But ``TaskExecutor`` and ``run_task_session`` name
``BlockInContainerObjective`` in their signatures and construct one as a
default, so a second objective could not be passed without touching them. That
is precisely the coupling Gate 2 exists to detect: the abstraction was right at
the operation layer and wrong at the seam above it.

:class:`TaskObjective` is that seam, stated as a protocol so the executor can
depend on the shape rather than the class.
"""

from __future__ import annotations

import math
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from .objective import CheckResult, SuccessReport


@runtime_checkable
class TaskObjective(Protocol):
    """What the executor actually needs from an objective.

    Two attributes and one method. Writing it down is the fix: the executor
    previously depended on a concrete class, so a second task could not be
    judged without editing the thing that runs it.
    """

    objective_id: str
    description: str

    def evaluate(self, scene: Any, observed: Any) -> SuccessReport:
        """Judge the objective from measured state alone."""


class BlockAtTargetObjective(BaseModel):
    """"Place the block at a commanded position, within tolerance."

    Pass condition: the block's centre lies within ``tolerance_m`` of the
    commanded point, the block is at rest, and the gripper is no longer holding
    it.

    The rest and release conditions are deliberately identical to the
    containment objective. They are properties of *finishing a manipulation*,
    not of this particular goal, and duplicating them here rather than sharing
    them would let the two tasks drift into judging "done" differently.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    objective_id: str = "place_block_at_target_v1"
    description: str = "Place the block at a commanded position."
    target_body: str = "block"
    target_position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    tolerance_m: float = Field(default=0.02, gt=0)
    #: Judge in the horizontal plane only. A block resting on a surface sits at
    #: whatever height the surface puts it, so scoring z would fail a correct
    #: placement for a reason that has nothing to do with the task.
    planar: bool = True
    linear_rest_tolerance_m_s: float = Field(default=0.01, gt=0)
    angular_rest_tolerance_rad_s: float = Field(default=0.20, gt=0)

    def evaluate(self, scene: Any, observed: Any) -> SuccessReport:
        """Judge from measured state alone — no scene constants consulted."""

        body = observed.body(self.target_body)
        x, y, z = body.pose.position_m
        tx, ty, tz = self.target_position_m
        error = (
            math.hypot(x - tx, y - ty) if self.planar
            else math.dist((x, y, z), (tx, ty, tz))
        )

        linear = math.sqrt(sum(value * value for value in body.linear_velocity_m_s))
        angular = math.sqrt(
            sum(value * value for value in body.angular_velocity_rad_s)
        )
        holding = _is_holding(observed)

        checks = [
            CheckResult(
                name="within_tolerance_of_target",
                passed=error <= self.tolerance_m,
                detail=(
                    f"{error * 1000:.1f} mm from the commanded point; "
                    f"tolerance {self.tolerance_m * 1000:.1f} mm"
                ),
            ),
            CheckResult(
                name="block_at_rest",
                passed=linear <= self.linear_rest_tolerance_m_s
                and angular <= self.angular_rest_tolerance_rad_s,
                detail=(
                    f"{linear:.4f} m/s linear, {angular:.4f} rad/s angular"
                ),
            ),
            CheckResult(
                name="gripper_released",
                passed=not holding,
                detail="still holding the block" if holding else "released",
            ),
        ]
        return SuccessReport(
            objective_id=self.objective_id,
            passed=all(item.passed for item in checks),
            checks=checks,
            evaluated_at_sim_time_s=observed.sim_time_s,
            evidence={
                "target_body": self.target_body,
                "commanded_position_m": list(self.target_position_m),
                "measured_position_m": [x, y, z],
                "error_m": round(error, 6),
                "tolerance_m": self.tolerance_m,
                "planar": self.planar,
            },
        )


def _is_holding(observed: Any) -> bool:
    """Reuse the same contact test the first objective uses.

    Imported lazily so this module can be read without pulling the simulator
    in, and shared rather than reimplemented so "holding" cannot come to mean
    two different things in two tasks.
    """

    from .operations import is_holding

    return bool(is_holding(observed))
