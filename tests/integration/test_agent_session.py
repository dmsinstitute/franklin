"""The tool surface an external agent drives, tested without a model.

An MCP client would make exactly these calls. Testing here rather than through
the transport keeps the rules under test and the transport thin.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.sim import BlockMoveScene
from physical_agent.task.agent_session import (
    SessionRegistry,
    SessionTranscript,
    replay_transcript,
)

pytestmark = pytest.mark.slow


@pytest.fixture()
def registry() -> SessionRegistry:
    return SessionRegistry()


def test_execute_does_not_reset_the_world_between_calls(
    registry: SessionRegistry,
) -> None:
    """State must persist across tool calls or there is no agent loop."""

    scene = BlockMoveScene()
    session = registry.create(scene, seed=7, fixture="nominal")
    start = session.observe()["bodies"]["block"]["position_m"]

    grasp = session.execute(
        [
            {
                "kind": "grasp_block",
                "operation_id": "g1",
                "expected_position_m": start,
            }
        ]
    )
    assert grasp["ok"] is True
    # A correct intermediate step is not a failure just because the task
    # is not finished yet.
    assert grasp["objective_complete"] is False
    assert grasp["failure_code"] is None

    lifted = session.observe()["bodies"]["block"]["position_m"]
    assert lifted[2] > start[2] + 0.01

    place = session.execute(
        [
            {
                "kind": "place_block",
                "operation_id": "p1",
                "target_xy_m": list(scene.container_center_xy_m),
            }
        ]
    )
    assert place["ok"] is True
    assert place["objective_complete"] is True
    assert session.judge()["passed"] is True


def test_an_agent_cannot_declare_success(registry: SessionRegistry) -> None:
    """No tool accepts an agent's opinion about the outcome."""

    session = registry.create(BlockMoveScene(), seed=7)
    assert session.judge()["passed"] is False
    # The only way the verdict changes is by changing simulator state.
    assert session.status == "incomplete"


def test_off_catalogue_plans_are_rejected_without_actuation(
    registry: SessionRegistry,
) -> None:
    session = registry.create(BlockMoveScene(), seed=7)
    before = session.observe()

    result = session.execute([{"kind": "teleport_block", "operation_id": "x"}])
    assert result["ok"] is False
    assert result["rejected"] is True
    assert "unknown operation kind" in result["error"]

    assert session.observe()["bodies"]["block"]["position_m"] == (
        before["bodies"]["block"]["position_m"]
    )


def test_unreachable_plan_is_rejected_before_the_robot_moves(
    registry: SessionRegistry,
) -> None:
    session = registry.create(BlockMoveScene(), seed=7)
    before = session.observe()["tcp_position_m"]

    result = session.execute(
        [
            {
                "kind": "move_tcp",
                "operation_id": "far",
                "x_m": 0.2,
                "y_m": -0.90,
                "z_m": 0.1,
            }
        ]
    )
    assert result["ok"] is False
    assert result["failure_code"] == "plan_rejected_preflight"
    assert all(item["actuated"] is False for item in result["operations"])
    assert session.observe()["tcp_position_m"] == before


def test_failure_returns_a_cause_with_evidence_and_recovery_options(
    registry: SessionRegistry,
) -> None:
    """The agent must be able to act on the failure, not just see it."""

    scene = BlockMoveScene(obstacle_enabled=True)
    session = registry.create(scene, seed=5, fixture="blocked-grasp")
    position = session.observe()["bodies"]["block"]["position_m"]

    blocked = session.execute(
        [
            {
                "kind": "grasp_block",
                "operation_id": "g1",
                "expected_position_m": position,
            }
        ]
    )
    assert blocked["ok"] is False
    assert blocked["failure_code"] == "grasp_blocked_by_collision"
    assert "obstacle_geom" in blocked["failure_evidence"]["obstructing_geoms"]
    assert blocked["recovery_options"]

    # Acting on the evidence resolves it.
    recovered = session.execute(
        [
            {
                "kind": "grasp_block",
                "operation_id": "g2",
                "expected_position_m": position,
                "approach_opening_m": 0.034,
            }
        ]
    )
    assert recovered["ok"] is True


def test_reset_returns_the_world_to_its_seeded_state(
    registry: SessionRegistry,
) -> None:
    scene = BlockMoveScene()
    session = registry.create(scene, seed=7)
    start = session.observe()["bodies"]["block"]["position_m"]
    session.execute(
        [
            {
                "kind": "grasp_block",
                "operation_id": "g1",
                "expected_position_m": start,
            }
        ]
    )
    assert session.observe()["bodies"]["block"]["position_m"][2] > start[2] + 0.01
    assert session.reset()["bodies"]["block"]["position_m"] == pytest.approx(
        start, abs=1e-6
    )


def test_registry_evicts_the_oldest_session_past_its_limit() -> None:
    registry = SessionRegistry(max_sessions=2)
    first = registry.create(BlockMoveScene(), seed=1)
    registry.create(BlockMoveScene(), seed=2)
    registry.create(BlockMoveScene(), seed=3)

    assert len(registry) == 2
    with pytest.raises(KeyError, match="unknown session"):
        registry.get(first.session_id)


# --- replay: this is what makes an agent episode a regression test ---- #


def test_a_recorded_agent_episode_replays_deterministically(
    registry: SessionRegistry,
) -> None:
    scene = BlockMoveScene(obstacle_enabled=True)
    session = registry.create(scene, seed=5, fixture="blocked-grasp")

    session.describe()
    position = session.observe()["bodies"]["block"]["position_m"]
    session.execute(
        [
            {
                "kind": "grasp_block",
                "operation_id": "g1",
                "expected_position_m": position,
            }
        ]
    )
    session.execute(
        [
            {
                "kind": "grasp_block",
                "operation_id": "g2",
                "expected_position_m": position,
                "approach_opening_m": 0.034,
            }
        ]
    )
    session.execute(
        [
            {
                "kind": "place_block",
                "operation_id": "p1",
                "target_xy_m": list(scene.container_center_xy_m),
            }
        ]
    )
    transcript = session.transcript()
    assert transcript.final_status == "success"

    result = replay_transcript(transcript, scene)
    assert result["identical"] is True
    assert result["mismatches"] == []
    assert result["status_matches"] is True
    assert result["call_count"] == len(transcript.calls)


def test_transcript_round_trips_through_json(registry: SessionRegistry) -> None:
    scene = BlockMoveScene()
    session = registry.create(scene, seed=7)
    session.observe()
    payload = session.transcript().as_dict()

    restored = SessionTranscript.model_validate(payload)
    assert restored.transcript_sha256 == payload["transcript_sha256"]
    assert replay_transcript(restored, scene)["identical"] is True


def test_replay_rejects_a_transcript_from_a_different_scene(
    registry: SessionRegistry,
) -> None:
    session = registry.create(BlockMoveScene(), seed=7)
    session.observe()
    with pytest.raises(ValueError, match="different scene parameters"):
        replay_transcript(
            session.transcript(), BlockMoveScene(container_center_xy_m=(0.30, -0.10))
        )
