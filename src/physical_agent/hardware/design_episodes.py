"""Committed design episodes, replayed as regression tests.

A design episode is a recorded MCP design-tool transcript. Replaying one
re-executes those calls against a fresh design session and compares scene
digests. ``recorded_by`` is load-bearing: ``scripted`` proves the harness;
only ``model`` is evidence that a model can author a machine.
"""

from __future__ import annotations

from ..harness_gate import gated

import json
from pathlib import Path
from typing import Any

from .design_session import (
    DesignTranscript,
    replay_design_transcript,
)

#: Where committed design episodes live, relative to the repository root.
EPISODE_DIRNAME = Path("benchmarks") / "design_episodes"


def episode_root(workspace: str | Path = ".") -> Path:
    return Path(workspace) / EPISODE_DIRNAME


def discover_design_episodes(workspace: str | Path = ".") -> list[Path]:
    root = episode_root(workspace)
    if not root.is_dir():
        return []
    return sorted(root.glob("*.json"))


def load_design_episode(path: str | Path) -> DesignTranscript:
    return DesignTranscript.model_validate(
        json.loads(Path(path).read_text(encoding="utf-8"))
    )


@gated("physical_agent.hardware.design_episodes.replay_design_episode")
def replay_design_episode(
    path: str | Path, *, workspace: str | Path = "."
) -> dict[str, Any]:
    """Replay one committed design episode and report whether it reproduced."""

    transcript = load_design_episode(path)
    result = replay_design_transcript(path, workspace=workspace)
    return {
        **result,
        "episode": Path(path).name,
        "recorded_by": transcript.recorded_by,
        "transcript_sha256": transcript.transcript_sha256,
        "call_tools": [item.tool for item in transcript.calls],
    }


@gated("physical_agent.hardware.design_episodes.episode_authors_a_machine")
def episode_authors_a_machine(transcript: DesignTranscript) -> bool:
    """True when the transcript declares a DOF and a drive — not place-only."""

    has_joint = False
    has_drive = False
    for call in transcript.calls:
        if call.tool == "mate_parts":
            joint = str(call.arguments.get("joint") or "fixed")
            if joint != "fixed":
                has_joint = True
        if call.tool in {
            "add_revolute_joint",
            "add_linear_axis",
            "compile_articulated_structure",
        }:
            has_joint = True
        if call.tool == "declare_drive":
            has_drive = True
        if call.tool in {
            "add_motor_drive",
            "add_rotary_drive_stack",
            "package_all_movable_joints",
        } and call.ok:
            has_drive = True
    return has_joint and has_drive


@gated("physical_agent.hardware.design_episodes.episode_closes_fab_gates")
def episode_closes_fab_gates(transcript: DesignTranscript) -> bool:
    """True when a multi-limb fab path fails then repairs through fab gates.

    Required shape: compile / package / harness / structural remedy / hold /
    check_fabrication_readiness, with at least one failed fab check and a later
    passing one.
    """

    tools = [call.tool for call in transcript.calls]
    required = {
        "compile_articulated_structure",
        "package_all_movable_joints",
        "scaffold_harness",
        "hold_configuration",
        "check_fabrication_readiness",
    }
    if not required.issubset(set(tools)):
        return False
    if "set_structural_waiver" not in tools and "check_structural_honesty" not in tools:
        return False

    first_fail: int | None = None
    later_pass = False
    for call in transcript.calls:
        if call.tool != "check_fabrication_readiness":
            continue
        if not call.ok and first_fail is None:
            first_fail = call.index
            continue
        if first_fail is not None and call.ok:
            later_pass = True
    return first_fail is not None and later_pass


@gated("physical_agent.hardware.design_episodes.episode_revises_on_requirement_failure")
def episode_revises_on_requirement_failure(transcript: DesignTranscript) -> bool:
    """True when requirements fail, the design is edited, then requirements pass.

    Evidence shape for requirement-driven revise: set_requirements, a failed
    check_requirements, a later mutating tool, and a later passing
    check_requirements.
    """

    has_contract = any(call.tool == "set_requirements" for call in transcript.calls)
    if not has_contract:
        return False

    first_fail_index: int | None = None
    later_pass = False
    edited_after_fail = False
    mutate_tools = {
        "add_part",
        "place_instance",
        "mate_parts",
        "unmate_part",
        "remove_instance",
        "import_geometry",
        "undo_design",
        "redo_design",
    }
    for call in transcript.calls:
        if (
            call.tool == "check_requirements"
            and not call.ok
            and first_fail_index is None
        ):
            first_fail_index = call.index
            continue
        if first_fail_index is None:
            continue
        if call.tool in mutate_tools:
            edited_after_fail = True
        if call.tool == "check_requirements" and call.ok:
            later_pass = True
    return edited_after_fail and later_pass


__all__ = [
    "EPISODE_DIRNAME",
    "discover_design_episodes",
    "episode_authors_a_machine",
    "episode_closes_fab_gates",
    "episode_revises_on_requirement_failure",
    "episode_root",
    "load_design_episode",
    "replay_design_episode",
]
