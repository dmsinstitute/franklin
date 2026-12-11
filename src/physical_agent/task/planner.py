"""Plan generation and revision.

The planner turns an objective plus *measured* state into a typed operation
sequence.  It is deliberately small: the interesting work is that plans are
built from observation, validated before actuation, and revised from structured
failures rather than from prose.

``revise`` is the recovery entry point.  It reads the causal failure code out of
a trace and returns a different plan, or ``None`` when it has no strategy — it
never returns the same plan twice for the same cause.
"""

from __future__ import annotations

from typing import Any

from physical_agent.sim.planning import TransitHeightPlanner
from physical_agent.sim.scene import BlockMoveScene
from physical_agent.sim.state import ObservedState

from .operations import GraspBlock, Operation, PlaceBlock, is_holding
from .trace import ExecutionTrace


def plan_block_move(
    scene: BlockMoveScene,
    observed: ObservedState,
    *,
    squeeze_m: float = 0.006,
    approach_opening_m: float | None = None,
    transit_z_m: float | None = None,
) -> list[Operation]:
    """Build a plan from the block's measured pose and grasp state.

    If the object is already held — for example after an interrupted run — the
    plan resumes at placement instead of re-grasping something in the gripper.
    """

    place = PlaceBlock(
        operation_id="place_block",
        target_xy_m=scene.container_center_xy_m,
        transit_z_m=transit_z_m,
    )
    if is_holding(observed):
        return [place]

    position = observed.body("block").pose.position_m
    return [
        GraspBlock(
            operation_id="grasp_block",
            expected_position_m=(position[0], position[1], position[2]),
            squeeze_m=squeeze_m,
            approach_opening_m=approach_opening_m,
        ),
        place,
    ]


def clearance_approach_opening_m(scene: BlockMoveScene) -> float:
    """Narrowest aperture that still fits over the object, plus 4 mm."""

    return min(scene.finger_open_m, 2.0 * scene.block_half_extent_m + 0.004)


#: Preconditions that describe the scene rather than the plan. No amount of
#: re-planning makes an out-of-workspace pose reachable.
UNRECOVERABLE_PRECONDITIONS: frozenset[str] = frozenset(
    {
        "release_pose_inside_workspace",
        "object_inside_workspace",
        "target_inside_workspace",
        "opening_inside_gripper_range",
    }
)

#: Failure codes this planner knows how to respond to, and how.
REVISION_STRATEGIES: dict[str, str] = {
    "precondition_rejected": "re_plan_from_measured_state",
    "plan_rejected_preflight": "re_plan_from_measured_state",
    "object_not_at_expected_pose": "re_plan_from_measured_state",
    "grasp_failed_object_not_lifted": "increase_squeeze_and_regrasp",
    "grasp_blocked_by_collision": "narrow_approach_aperture",
    "grasp_block_check_failed": "increase_squeeze_and_regrasp",
    "execution_interrupted": "replan_from_observed_state",
}


def revise(
    scene: BlockMoveScene,
    trace: ExecutionTrace,
    *,
    observed: ObservedState | None = None,
) -> tuple[list[Operation], str] | None:
    """Return a revised plan and the strategy name, or ``None`` if blocked.

    The revision is driven by the trace's structured failure code and by
    measured state — never by re-reading the original plan.

    Pass ``observed`` when the caller knows the world the next attempt will
    start in. Drivers differ: :func:`run_task_session` resets between attempts,
    while an :class:`AgentSession` continues on the live world, and planning
    from the wrong one emits a plan that skips or repeats a grasp.
    """

    code = trace.failure_code
    if code is None:
        return None
    strategy = REVISION_STRATEGIES.get(code)
    if strategy is None:
        return None

    # A precondition failure is only recoverable if re-planning can change the
    # answer. A pose outside the workspace is a property of the scene, not of
    # the plan, so there is nothing to revise: report blocked instead of
    # burning a revision on an identical rejection.
    if code in {"precondition_rejected", "plan_rejected_preflight"}:
        failed = next(
            (item for item in trace.operations if item.status == "fail"), None
        )
        unmet = (
            {
                item.name
                for item in failed.precondition_results
                if not item.passed
            }
            if failed is not None
            else set()
        )
        if unmet & UNRECOVERABLE_PRECONDITIONS:
            return None
        if "transit_path_is_clear" in unmet:
            strategy = "raise_transit_height"

    # Two different states matter, and conflating them is a bug.
    #
    # `geometry_state` is the world at the moment of failure -- the block may
    # be held, which is exactly the geometry a traverse must be checked
    # against.
    #
    # `plan_state` is the world the *next attempt* will start in. Attempts
    # reset, so that is the post-reset state; only an interrupted run resumes
    # on the live world. Planning from the failure state after a reset would
    # emit a plan that skips the grasp because the block "was" already held.
    failed = next((item for item in trace.operations if item.status == "fail"), None)
    geometry_state = observed
    if geometry_state is None:
        geometry_state = (
            failed.observation_after or failed.observation_before
            if failed is not None
            else trace.final_observation
        )
    if observed is not None:
        # The caller supplied the live world; trust it for both roles.
        plan_state = observed
    else:
        plan_state = (
            geometry_state
            if code == "execution_interrupted"
            else trace.initial_observation
        )
    state = plan_state

    if strategy == "raise_transit_height":
        height, _ = TransitHeightPlanner(scene).lowest_clear_height(
            geometry_state.tcp_position_m,
            scene.container_center_xy_m,
            release_z_m=scene.release_tcp_z_m(),
            gripper_opening_m=geometry_state.gripper.opening_m,
            block_position_m=geometry_state.body("block").pose.position_m,
            carried=is_holding(geometry_state),
        )
        if height is None:
            # No height in the joint range clears the scene. That is a real
            # answer: this planner lifts over obstructions, it does not route
            # around them.
            return None
        return plan_block_move(scene, state, transit_z_m=height), strategy

    if strategy in {"re_plan_from_measured_state", "replan_from_observed_state"}:
        return plan_block_move(scene, state), strategy
    if strategy == "increase_squeeze_and_regrasp":
        return plan_block_move(scene, state, squeeze_m=0.010), strategy
    if strategy == "narrow_approach_aperture":
        # The pads stalled against something beside the object. Descend with
        # the narrowest aperture that still fits over it.
        return (
            plan_block_move(
                scene,
                state,
                approach_opening_m=clearance_approach_opening_m(scene),
            ),
            strategy,
        )
    return None


def plan_payload(plan: list[Operation]) -> list[dict[str, Any]]:
    return [item.model_dump(mode="json") for item in plan]


__all__ = [
    "REVISION_STRATEGIES",
    "clearance_approach_opening_m",
    "plan_block_move",
    "plan_payload",
    "revise",
]
