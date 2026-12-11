"""Committed episodes replay deterministically with no agent present.

This is the harness that turns an agent-driven session into a regression test.
It runs over whatever is in ``benchmarks/agent_episodes/``, so a model-recorded
episode dropped in there is picked up with no code change.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from physical_agent.task.episodes import (
    discover_episodes,
    load_episode,
    record_scripted_episode,
    replay_episode,
    save_episode,
    scene_for,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.slow


def _episodes() -> list[Path]:
    return discover_episodes(REPOSITORY_ROOT)


def test_the_repository_ships_committed_episodes() -> None:
    assert _episodes(), "no episodes committed under benchmarks/agent_episodes"


@pytest.mark.parametrize(
    "episode", _episodes(), ids=lambda item: item.stem
)
def test_committed_episode_replays_identically(episode: Path) -> None:
    result = replay_episode(episode)
    assert result["identical"] is True, result["mismatches"]
    assert result["status_matches"] is True
    assert result["call_count"] > 0


@pytest.mark.parametrize(
    "episode", _episodes(), ids=lambda item: item.stem
)
def test_committed_episode_declares_who_recorded_it(episode: Path) -> None:
    """`scripted` and `model` are not interchangeable as evidence."""

    transcript = load_episode(episode)
    assert transcript.recorded_by in {"scripted", "model"}
    assert transcript.fixture is not None


def test_at_least_one_model_task_recovery_episode_is_committed() -> None:
    """STATUS Q3 / M-A: a model-recorded recovery must exist in CI."""

    model = [
        load_episode(path)
        for path in _episodes()
        if load_episode(path).recorded_by == "model"
    ]
    assert model, "no recorded_by=model agent episode committed"
    assert any(
        item.fixture == "blocked-grasp" and item.final_status == "success"
        for item in model
    )
    blocked = next(item for item in model if item.fixture == "blocked-grasp")
    assert any(
        trace.failure_code == "grasp_blocked_by_collision"
        for trace in blocked.traces
    )


def test_episodes_cover_every_fixture() -> None:
    from physical_agent.task.fixtures import FIXTURES

    covered = {load_episode(item).fixture for item in _episodes()}
    assert covered == set(FIXTURES)


def test_recording_is_reproducible(tmp_path: Path) -> None:
    first = record_scripted_episode("blocked-grasp")
    second = record_scripted_episode("blocked-grasp")
    assert first.transcript_sha256 == second.transcript_sha256
    assert [item.observation_sha256 for item in first.calls] == [
        item.observation_sha256 for item in second.calls
    ]

    written = save_episode(first, tmp_path / "episode.json")
    assert load_episode(written).transcript_sha256 == first.transcript_sha256


def test_a_recovering_episode_actually_contains_a_failure() -> None:
    """Guard against an episode that passes by never being challenged."""

    transcript = load_episode(REPOSITORY_ROOT / "benchmarks/agent_episodes/blocked-grasp.json")
    failed = [item for item in transcript.traces if item.status != "success"]
    assert failed, "the blocked-grasp episode must contain a real failure"
    assert any(
        item.failure_code == "grasp_blocked_by_collision" for item in failed
    )
    assert transcript.final_status == "success"


def test_replay_detects_a_changed_scene(tmp_path: Path) -> None:
    """An episode must not silently replay against different geometry."""

    from physical_agent.sim import BlockMoveScene
    from physical_agent.task.agent_session import replay_transcript

    transcript = load_episode(
        REPOSITORY_ROOT / "benchmarks/agent_episodes/nominal.json"
    )
    with pytest.raises(ValueError, match="different scene parameters"):
        replay_transcript(
            transcript, BlockMoveScene(container_center_xy_m=(0.30, -0.10))
        )


def test_scene_for_rejects_a_stale_recording(tmp_path: Path) -> None:
    transcript = load_episode(
        REPOSITORY_ROOT / "benchmarks/agent_episodes/nominal.json"
    )
    # Sanity: the shipped episode still matches its fixture.
    assert scene_for(transcript).content_sha256 == (
        transcript.scene_parameters_sha256
    )

    drifted = transcript.model_copy(
        update={"scene_parameters_sha256": "0" * 64}
    )
    with pytest.raises(ValueError, match="has changed since this episode"):
        scene_for(drifted)
