"""Named scenarios for the block-move loop, including the failure fixtures.

Each fixture declares the scene, the seed policy, and the outcome it is meant to
produce.  ``expected_status`` and ``expected_failure_code`` are assertions about
behaviour, not switches that cause it: the simulator still decides.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from physical_agent.sim.scene import BlockMoveScene


class TaskFixture(BaseModel):
    """A reproducible scenario for the block-move objective."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    scene: BlockMoveScene
    seed: int
    block_position_jitter_m: float = 0.0
    use_stale_plan: bool = False
    interrupt_after: int | None = None
    expected_status: str
    expected_failure_code: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "seed": self.seed,
            "block_position_jitter_m": self.block_position_jitter_m,
            "interrupt_after": self.interrupt_after,
            "expected_status": self.expected_status,
            "expected_failure_code": self.expected_failure_code,
            "scene_sha256": self.scene.content_sha256,
        }


FIXTURES: dict[str, TaskFixture] = {
    "nominal": TaskFixture(
        name="nominal",
        description="Unobstructed pick and place; succeeds on the first plan.",
        scene=BlockMoveScene(),
        seed=7,
        expected_status="success",
    ),
    "blocked-grasp": TaskFixture(
        name="blocked-grasp",
        description=(
            "A fixed obstruction beside the block stalls the fully open gripper "
            "on descent; a narrower approach aperture clears it."
        ),
        scene=BlockMoveScene(obstacle_enabled=True),
        seed=5,
        expected_status="recovered",
        expected_failure_code="grasp_blocked_by_collision",
    ),
    "stale-pose": TaskFixture(
        name="stale-pose",
        description=(
            "The plan asserts the block's nominal pose but the block was reset "
            "elsewhere; execution is rejected before actuation and re-planned "
            "from measurement."
        ),
        scene=BlockMoveScene(),
        seed=11,
        block_position_jitter_m=0.03,
        use_stale_plan=True,
        expected_status="recovered",
        expected_failure_code="precondition_rejected",
    ),
    "interrupted": TaskFixture(
        name="interrupted",
        description=(
            "Execution halts after the grasp. Recovery resumes on the live "
            "simulator and, seeing the block already held, plans only the "
            "placement instead of re-grasping."
        ),
        scene=BlockMoveScene(),
        seed=9,
        interrupt_after=1,
        expected_status="recovered",
        expected_failure_code="execution_interrupted",
    ),
    "tall-obstacle": TaskFixture(
        name="tall-obstacle",
        description=(
            "A barrier stands between the block and the container, taller than "
            "the nominal transit height. The traverse is rejected before "
            "actuation; recovery searches for the lowest clear height and "
            "lifts over it."
        ),
        scene=BlockMoveScene(barrier_enabled=True),
        seed=17,
        expected_status="recovered",
        expected_failure_code="precondition_rejected",
    ),
    "unreachable": TaskFixture(
        name="unreachable",
        description=(
            "The container lies outside the gantry's y range; the plan is "
            "rejected in preflight and the robot never moves."
        ),
        scene=BlockMoveScene(container_center_xy_m=(0.34, -0.30)),
        seed=3,
        expected_status="blocked",
        expected_failure_code="plan_rejected_preflight",
    ),
}


def get_fixture(name: str) -> TaskFixture:
    if name not in FIXTURES:
        raise ValueError(
            f"unknown fixture {name!r}; expected one of {sorted(FIXTURES)}"
        )
    return FIXTURES[name]


__all__ = ["FIXTURES", "TaskFixture", "get_fixture"]
