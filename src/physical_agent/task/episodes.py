"""Committed agent episodes, replayed as regression tests.

An episode is a recorded tool-call sequence plus the world states it produced.
Replaying one re-executes those calls against a fresh simulator and compares
digests, so a session that was originally driven by a non-deterministic agent
becomes a deterministic test with no agent present.

``recorded_by`` is load-bearing. An episode recorded by ``scripted`` code proves
the harness works; only an episode recorded by ``model`` is evidence that a
model can drive the loop. The two are stored the same way and must not be
conflated when reporting.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from physical_agent.sim.scene import BlockMoveScene

from .agent_session import SessionTranscript, replay_transcript
from .fixtures import get_fixture

#: Where committed episodes live, relative to the repository root.
EPISODE_DIRNAME = Path("benchmarks") / "agent_episodes"


def episode_root(workspace: str | Path = ".") -> Path:
    return Path(workspace) / EPISODE_DIRNAME


def scene_for(transcript: SessionTranscript) -> BlockMoveScene:
    """Rebuild the scene an episode was recorded against.

    Resolved from the fixture name, then checked against the recorded
    parameter hash so an episode cannot silently replay on a changed scene.
    """

    if transcript.fixture is None:
        raise ValueError(
            "episode has no fixture, so its scene cannot be reconstructed"
        )
    scene = get_fixture(transcript.fixture).scene
    if scene.content_sha256 != transcript.scene_parameters_sha256:
        raise ValueError(
            f"fixture {transcript.fixture!r} has changed since this episode was "
            f"recorded (scene {scene.content_sha256[:12]} != recorded "
            f"{transcript.scene_parameters_sha256[:12]}); re-record it"
        )
    return scene


def save_episode(
    transcript: SessionTranscript,
    path: str | Path,
) -> Path:
    """Write an episode to disk."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(transcript.as_dict(), indent=2, sort_keys=True, default=str)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return target


def load_episode(path: str | Path) -> SessionTranscript:
    return SessionTranscript.model_validate(
        json.loads(Path(path).read_text(encoding="utf-8"))
    )


def discover_episodes(workspace: str | Path = ".") -> list[Path]:
    root = episode_root(workspace)
    if not root.is_dir():
        return []
    return sorted(root.glob("*.json"))


def replay_episode(path: str | Path) -> dict[str, Any]:
    """Replay one committed episode and report whether it reproduced."""

    transcript = load_episode(path)
    result = replay_transcript(transcript, scene_for(transcript))
    return {
        **result,
        "episode": Path(path).name,
        "fixture": transcript.fixture,
        "recorded_by": transcript.recorded_by,
        "transcript_sha256": transcript.transcript_sha256,
    }


def replay_all(workspace: str | Path = ".") -> list[dict[str, Any]]:
    return [replay_episode(item) for item in discover_episodes(workspace)]


__all__ = [
    "EPISODE_DIRNAME",
    "discover_episodes",
    "episode_root",
    "load_episode",
    "replay_all",
    "replay_episode",
    "record_scripted_episode",
    "save_episode",
    "scene_for",
]


def record_scripted_episode(
    fixture_name: str, *, max_revisions: int = 3
) -> SessionTranscript:
    """Drive a fixture through the agent tool surface with the local planner.

    This produces a real recorded episode — the same calls an agent would make,
    reaching the same states — and is marked ``recorded_by="scripted"`` so it is
    never mistaken for evidence about a model. Its purpose is to keep the replay
    harness honest before any model episode exists.
    """

    from .agent_session import SessionRegistry
    from .fixtures import get_fixture as _get_fixture
    from .operations import GraspBlock, PlaceBlock
    from .planner import plan_block_move, plan_payload, revise

    fixture = _get_fixture(fixture_name)
    session = SessionRegistry().create(
        fixture.scene,
        seed=fixture.seed,
        fixture=fixture.name,
        block_position_jitter_m=fixture.block_position_jitter_m,
    )
    session.describe()
    session.observe()

    if fixture.use_stale_plan:
        start_x, start_y = fixture.scene.block_start_xy_m
        plan = [
            GraspBlock(
                operation_id="grasp_block",
                expected_position_m=(
                    start_x,
                    start_y,
                    fixture.scene.block_rest_z_m,
                ),
            ),
            PlaceBlock(
                operation_id="place_block",
                target_xy_m=fixture.scene.container_center_xy_m,
            ),
        ]
    else:
        plan = plan_block_move(fixture.scene, session.state())

    for _ in range(max_revisions + 1):
        result = session.execute(plan_payload(plan))
        if result.get("objective_complete"):
            break
        # An AgentSession never resets, so the next plan must be built from the
        # world this attempt actually left behind.
        revision = revise(
            fixture.scene, session.traces[-1], observed=session.state()
        )
        if revision is None:
            break
        plan, _ = revision

    session.judge()
    return session.transcript(recorded_by="scripted")
