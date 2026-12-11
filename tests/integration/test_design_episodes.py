"""Committed design episodes replay deterministically with no agent present.

Runs over whatever is in ``benchmarks/design_episodes/``. A model-recorded
machine-authoring episode dropped there is picked up with no code change.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.design_episodes import (
    discover_design_episodes,
    episode_authors_a_machine,
    episode_closes_fab_gates,
    episode_revises_on_requirement_failure,
    load_design_episode,
    replay_design_episode,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]

pytestmark = pytest.mark.slow


def _episodes() -> list[Path]:
    return discover_design_episodes(REPOSITORY_ROOT)


def test_the_repository_ships_committed_design_episodes() -> None:
    assert _episodes(), "no episodes committed under benchmarks/design_episodes"


def _retired_reason(episode: Path) -> str:
    return str(json.loads(episode.read_text(encoding="utf-8")).get("retired_reason") or "")


@pytest.mark.parametrize("episode", _episodes(), ids=lambda item: item.stem)
def test_committed_design_episode_replays_identically(episode: Path) -> None:
    # A retired episode is a stale fixture, not a regression: it records tool
    # semantics Franklin no longer has, so no change to the code under test
    # could make it pass. Skipping with the reason keeps that distinct from a
    # real replay failure, which still fails. The reason is mandatory, so this
    # cannot be used to quietly silence one.
    retired = _retired_reason(episode)
    if retired:
        pytest.skip(f"retired episode: {retired}")
    result = replay_design_episode(episode, workspace=REPOSITORY_ROOT)
    assert result["ok"] is True, result["mismatches"]
    assert result["call_count"] > 0


def test_no_more_than_one_episode_is_retired() -> None:
    """Retirement is for a fixture that cannot be repaired, not a habit."""

    retired = {item.stem: _retired_reason(item) for item in _episodes()}
    retired = {name: reason for name, reason in retired.items() if reason}
    assert len(retired) <= 1, f"too many retired episodes: {sorted(retired)}"
    for name, reason in retired.items():
        assert len(reason) > 120, f"{name}: a retirement needs a real explanation"


@pytest.mark.parametrize("episode", _episodes(), ids=lambda item: item.stem)
def test_committed_design_episode_declares_who_recorded_it(episode: Path) -> None:
    transcript = load_design_episode(episode)
    assert transcript.recorded_by in {"scripted", "model"}


def test_at_least_one_model_episode_authors_a_machine() -> None:
    """The M-DESIGN bar: a model episode with a joint and a drive in the calls."""

    model_episodes = [
        load_design_episode(path)
        for path in _episodes()
        if load_design_episode(path).recorded_by == "model"
    ]
    assert model_episodes, "no recorded_by=model design episode committed"
    assert any(
        episode_authors_a_machine(item) for item in model_episodes
    ), "model episode must include non-fixed mate_parts and declare_drive"


def test_at_least_one_model_episode_revises_on_requirement_failure() -> None:
    """The M-REVISE bar: contract → fail → edit → pass, in one model transcript."""

    model_episodes = [
        load_design_episode(path)
        for path in _episodes()
        if load_design_episode(path).recorded_by == "model"
    ]
    assert any(
        episode_revises_on_requirement_failure(item) for item in model_episodes
    ), (
        "need a model episode with set_requirements, a failed "
        "check_requirements, a design edit, and a later passing check"
    )


def test_at_least_one_model_episode_closes_fab_gates() -> None:
    """Multi-limb structure → package → harness → structural → hold → fab_ready."""

    model_episodes = [
        load_design_episode(path)
        for path in _episodes()
        if load_design_episode(path).recorded_by == "model"
    ]
    assert any(
        episode_closes_fab_gates(item) for item in model_episodes
    ), (
        "need a model episode with compile_articulated_structure, "
        "package_all_movable_joints, scaffold_harness, structural remedy, "
        "hold_configuration, and fail→pass check_fabrication_readiness"
    )
