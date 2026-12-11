"""Unit tests for Studio proposal Apply and system graph (post-1A)."""

from __future__ import annotations

import json
from pathlib import Path

from physical_agent.hardware.design_session import DesignToolCall, DesignTranscript
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.proposal_apply import (
    commit_proposal,
    ghost_scenes,
    live_digests,
    preview_transcript_apply,
    system_graph,
)


def _mutator_transcript(editor: EditSession) -> DesignTranscript:
    digests = live_digests(editor)
    return DesignTranscript(
        session_id="unit-proposal",
        recorded_by="model",
        initial_scene_sha256=digests["scene_sha256"],
        initial_design_sha256=digests["design_sha256"],
        calls=[
            DesignToolCall(
                index=0,
                tool="add_part",
                arguments={
                    "builder": "tslot_extrusion",
                    "parameters": {"length_m": 0.25},
                    "position_m": [0.0, 0.0, 0.12],
                },
                ok=True,
            )
        ],
    )


def test_preview_refuses_digest_mismatch() -> None:
    editor = EditSession()
    foreign = DesignTranscript(
        session_id="x",
        recorded_by="model",
        initial_scene_sha256="deadbeef",
        initial_design_sha256="cafebabe",
        calls=[
            DesignToolCall(
                index=0,
                tool="add_part",
                arguments={"builder": "tslot_extrusion", "parameters": {}},
                ok=True,
            )
        ],
    )
    result = preview_transcript_apply(editor, foreign)
    assert result["ok"] is False
    assert "do not match" in result["error"]


def test_preview_apply_reject_transaction() -> None:
    editor = EditSession()
    transcript = _mutator_transcript(editor)
    preview = preview_transcript_apply(editor, transcript, transcript_name="u.json")
    assert preview["ok"] is True
    assert preview["diff"]["added_instances"]
    assert editor.assembly.instances == []  # dry-run only

    pending = preview["_pending"]
    ghosts = ghost_scenes(pending)
    assert ghosts["ok"] is True
    assert ghosts["after_ghosts"]

    committed = commit_proposal(editor, pending)
    assert committed["ok"] is True
    assert len(editor.assembly.instances) == 1

    editor.undo()
    assert editor.assembly.instances == []


def test_system_graph_mates_and_empty() -> None:
    empty = system_graph(EditSession().assembly)
    assert empty["empty"] is True
    assert empty["physical_validation"] is False

    editor = EditSession()
    motor = editor.add("stepper_motor", {})
    pulley = editor.add("gt2_pulley", {})
    editor.mate(pulley, "bore", motor, "shaft")
    graph = system_graph(editor.assembly)
    assert graph["counts"]["nodes"] == 2
    assert graph["counts"]["mates"] >= 1
    assert any(edge["kind"] == "mate" for edge in graph["edges"])


def test_force_preview_on_mismatch(tmp_path: Path) -> None:
    editor = EditSession()
    editor.add("tslot_extrusion", {"length_m": 0.1}, position_m=(0, 0, 0.05))
    foreign = DesignTranscript(
        session_id="forced",
        recorded_by="scripted",
        initial_scene_sha256="nope",
        initial_design_sha256="nope",
        calls=[
            DesignToolCall(
                index=0,
                tool="add_part",
                arguments={
                    "builder": "tslot_extrusion",
                    "parameters": {"length_m": 0.15},
                    "position_m": [0.2, 0.0, 0.05],
                },
                ok=True,
            )
        ],
    )
    refused = preview_transcript_apply(editor, foreign)
    assert refused["ok"] is False
    forced = preview_transcript_apply(editor, foreign, force=True)
    assert forced["ok"] is True
    assert forced["provenance"] == "forced"
    (tmp_path / "note.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
