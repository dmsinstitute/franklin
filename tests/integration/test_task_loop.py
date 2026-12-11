"""The three acceptance questions, executed against the pinned simulator.

1. Can a plan affect real simulator state?
2. Is success computed from the resulting state?
3. Can a structured failure drive a revised, re-executed plan?

Every assertion here reads measured state out of MuJoCo. Nothing is stubbed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.sim import BlockMoveScene, MuJoCoEngine
from physical_agent.task import (
    GraspBlock,
    PlaceBlock,
    TaskExecutor,
    plan_block_move,
)
from physical_agent.task.session import run_task_session

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def nominal_session():
    return run_task_session(BlockMoveScene(), seed=7)


# --- Question 1: real state change ----------------------------------- #


def test_execution_moves_the_block_in_the_simulator(nominal_session) -> None:
    trace = nominal_session.attempts[-1].trace
    start = trace.initial_observation.body("block").pose.position_m
    end = trace.final_observation.body("block").pose.position_m
    travelled = sum((a - b) ** 2 for a, b in zip(start, end, strict=True)) ** 0.5
    assert travelled > 0.10, "the block must actually move in the engine"
    assert trace.backend["backend"] == "mujoco"
    assert trace.final_observation.sim_time_s > 0.0


def test_every_operation_was_actuated_and_measured(nominal_session) -> None:
    trace = nominal_session.attempts[-1].trace
    assert [item.kind for item in trace.operations] == ["grasp_block", "place_block"]
    for record in trace.operations:
        assert record.actuated is True
        assert record.observation_after is not None
        assert record.check_results, "each operation must be judged by measurement"


# --- Question 2: success computed from resulting state ---------------- #


def test_success_is_judged_from_the_final_observation(nominal_session) -> None:
    assert nominal_session.status == "success"
    trace = nominal_session.attempts[-1].trace
    report = trace.success_report
    assert report is not None and report.passed is True

    scene = BlockMoveScene()
    bound_x, bound_y, bound_z = scene.container_interior_bounds()
    x, y, z = trace.final_observation.body("block").pose.position_m
    assert bound_x.contains(x) and bound_y.contains(y) and bound_z.contains(z)
    assert report.evidence["block_position_m"] == pytest.approx([x, y, z])


def test_objective_fails_when_the_plan_never_touches_the_block() -> None:
    """A plan that does nothing useful must be judged a failure."""

    scene = BlockMoveScene()
    trace = TaskExecutor(scene).run(
        [{"kind": "move_tcp", "operation_id": "idle", "x_m": 0.2, "y_m": 0.0, "z_m": 0.2}],
        seed=7,
    )
    assert trace.status == "failure"
    assert trace.failure_code == "objective_not_satisfied"
    assert trace.success_report is not None
    assert not trace.success_report.passed


# --- Question 3: structured failure drives recovery ------------------- #


def test_blocked_grasp_recovers_with_a_narrower_approach() -> None:
    session = run_task_session(BlockMoveScene(obstacle_enabled=True), seed=5)
    assert session.status == "recovered"
    assert session.revision_count == 1

    first, second = session.attempts
    assert first.trace.failure_code == "grasp_blocked_by_collision"
    evidence = first.trace.operations[-1].failure_evidence
    assert "obstacle_geom" in evidence["obstructing_geoms"]
    assert second.strategy == "narrow_approach_aperture"
    assert second.trace.status == "success"


def test_stale_pose_is_rejected_before_actuation_then_replanned() -> None:
    scene = BlockMoveScene()
    stale = [
        GraspBlock(
            operation_id="grasp_block", expected_position_m=(0.14, 0.10, 0.015)
        ),
        PlaceBlock(
            operation_id="place_block", target_xy_m=scene.container_center_xy_m
        ),
    ]
    session = run_task_session(
        scene, seed=11, block_position_jitter_m=0.03, initial_plan=stale
    )
    assert session.status == "recovered"

    rejected = session.attempts[0].trace.operations[0]
    assert rejected.failure_code == "precondition_rejected"
    assert rejected.actuated is False, "an invalid plan must not move the robot"
    assert "object_at_expected_pose" in {
        item.name for item in rejected.precondition_results if not item.passed
    }
    assert session.attempts[1].strategy == "re_plan_from_measured_state"


def test_unreachable_container_fails_without_any_motion() -> None:
    scene = BlockMoveScene(container_center_xy_m=(0.34, -0.30))
    session = run_task_session(scene, seed=3)

    assert session.status == "blocked"
    assert session.revision_count == 0, "an unreachable scene must not be retried"
    trace = session.attempts[0].trace
    assert trace.failure_code == "plan_rejected_preflight"
    assert all(record.actuated is False for record in trace.operations)
    assert "release_pose_inside_workspace" in {
        item.name for item in trace.operations[0].precondition_results
    }
    # The block never left its start pose.
    start = trace.initial_observation.body("block").pose.position_m
    end = trace.final_observation.body("block").pose.position_m
    assert start == pytest.approx(end, abs=1e-6)


def test_interrupted_run_resumes_from_observed_state() -> None:
    """A halt mid-plan must resume on the live world, not a fresh reset."""

    scene = BlockMoveScene()
    session = run_task_session(scene, seed=9, interrupt_after=1)
    assert session.status == "recovered"

    first, second = session.attempts
    assert first.trace.failure_code == "execution_interrupted"
    assert [item.kind for item in first.trace.operations] == ["grasp_block"]
    assert first.trace.resumed is False

    # The recovery continued the same simulator: the block starts the second
    # attempt held in the air rather than back on the table.
    assert second.trace.resumed is True
    start_z = second.trace.initial_observation.body("block").pose.position_m[2]
    assert start_z > scene.block_rest_z_m + 0.01

    # Seeing the block already held, the planner skips the grasp entirely.
    assert [item["kind"] for item in second.trace.plan] == ["place_block"]
    assert second.trace.status == "success"


def test_planner_skips_the_grasp_when_the_object_is_already_held() -> None:
    scene = BlockMoveScene()
    engine = MuJoCoEngine(scene)
    observed = engine.reset(seed=9)
    assert [item.kind for item in plan_block_move(scene, observed)] == [
        "grasp_block",
        "place_block",
    ]


# --- Replay ------------------------------------------------------------ #


def test_traces_replay_identically_for_the_same_seed() -> None:
    scene = BlockMoveScene()
    probe = MuJoCoEngine(scene)
    plan = plan_block_move(scene, probe.reset(seed=13))
    first = TaskExecutor(scene).run(plan, seed=13)
    second = TaskExecutor(scene).run(plan, seed=13)

    assert first.observation_sha256 == second.observation_sha256
    assert first.trace_id == second.trace_id
    assert first.status == second.status == "success"


def test_trace_records_reproducibility_metadata(nominal_session) -> None:
    payload = nominal_session.attempts[-1].trace.as_dict()
    assert payload["backend"]["backend_version"]
    assert len(payload["backend"]["mjcf_sha256"]) == 64
    assert len(payload["plan_sha256"]) == 64
    assert len(payload["observation_sha256"]) == 64
    assert payload["scene_manifest"]["length_unit"] == "m"
    assert payload["seed"] == 7


# --- motion validation ------------------------------------------------ #


def test_blocked_transit_is_rejected_then_lifted_over() -> None:
    """A barrier on the route must be caught before actuation, then cleared."""

    scene = BlockMoveScene(barrier_enabled=True)
    session = run_task_session(scene, seed=17)
    assert session.status == "recovered"
    assert session.revision_count == 1

    first, second = session.attempts
    rejected = first.trace.operations[-1]
    assert rejected.kind == "place_block"
    assert rejected.failure_code == "precondition_rejected"
    assert rejected.actuated is False, "the traverse must not be attempted"

    unmet = {
        item.name for item in rejected.precondition_results if not item.passed
    }
    assert "transit_path_is_clear" in unmet
    evidence = next(
        item for item in rejected.precondition_results
        if item.name == "transit_path_is_clear"
    )
    assert "barrier_geom" in evidence.measured["blocking_geoms"]

    # The revision raises the traverse above the obstruction, and the block
    # actually ends up in the container.
    assert second.strategy == "raise_transit_height"
    place = next(item for item in second.trace.plan if item["kind"] == "place_block")
    assert place["transit_z_m"] is not None
    assert place["transit_z_m"] > scene.transit_tcp_z_m
    assert second.trace.status == "success"


def test_revision_after_a_mid_plan_failure_still_grasps() -> None:
    """A reset attempt must be planned from the reset state, not the failure.

    The block is held when the traverse is rejected. Planning the retry from
    that state would emit a placement with no grasp, which then fails its own
    precondition on the fresh attempt.
    """

    scene = BlockMoveScene(barrier_enabled=True)
    session = run_task_session(scene, seed=17)
    retry = session.attempts[1].trace

    assert retry.resumed is False
    assert [item["kind"] for item in retry.plan] == ["grasp_block", "place_block"]


def test_an_unclearable_barrier_reports_blocked_rather_than_retrying() -> None:
    """This planner lifts over obstructions; it cannot route around them."""

    scene = BlockMoveScene(
        barrier_enabled=True, barrier_half_extent_m=(0.006, 0.09, 0.30)
    )
    session = run_task_session(scene, seed=17)

    assert session.status == "blocked"
    assert session.revision_count == 0
    assert session.attempts[0].trace.operations[-1].actuated is False
