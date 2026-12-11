"""Design-session PIDE behaviours without the MCP transport."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from physical_agent.hardware.design_session import (
    DesignSessionRegistry,
    replay_design_transcript,
)
from physical_agent.hardware.document import new_document, save_document
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.project import (
    new_project,
    open_project_session,
    save_project,
)


def test_analyse_and_undo_on_live_session(tmp_path: Path) -> None:
    registry = DesignSessionRegistry(tmp_path)
    session = registry.create_from_sample("desk")
    before = session.scene_sha256()
    report = session.analyse(applied_load_kg=20.0)
    assert "analysis" in report
    assert report["scene_sha256"] == before

    added = session.add_catalogue_part(
        "tslot_extrusion",
        {"length_m": 0.08, "profile": "2020"},
        position_m=(0.4, 0.0, 0.0),
    )
    assert added["scene_changed"] is True
    mid = session.scene_sha256()
    undone = session.undo()
    assert undone["scene_sha256"] == before
    redone = session.redo()
    assert redone["scene_sha256"] == mid


def test_transcript_replay_matches_scene(tmp_path: Path) -> None:
    registry = DesignSessionRegistry(tmp_path)
    session = registry.create()
    session.add_catalogue_part(
        "tslot_extrusion",
        {"length_m": 0.1, "profile": "2020"},
        position_m=(0.0, 0.0, 0.0),
    )
    session.place_instance(
        session.editor.assembly.instances[0].instance_id,
        position_m=(0.01, 0.0, 0.0),
    )
    final = session.scene_sha256()
    saved = session.save_transcript(tmp_path / "design.json", recorded_by="unit")
    assert saved["final_scene_sha256"] == final

    replayed = replay_design_transcript(tmp_path / "design.json", workspace=tmp_path)
    assert replayed["ok"] is True, replayed
    assert replayed["final_scene_sha256"] == final


def test_replay_reports_final_design_digest_drift(tmp_path: Path) -> None:
    """A stale final digest must explain itself instead of failing silently."""

    registry = DesignSessionRegistry(tmp_path)
    session = registry.create()
    session.add_catalogue_part(
        "tslot_extrusion",
        {"length_m": 0.1, "profile": "2020"},
        position_m=(0.0, 0.0, 0.0),
    )
    path = tmp_path / "stale-design-digest.json"
    session.save_transcript(path, recorded_by="unit")

    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["final_design_sha256"] = "0" * 64
    path.write_text(json.dumps(payload), encoding="utf-8")

    replayed = replay_design_transcript(path, workspace=tmp_path)
    assert replayed["ok"] is False
    assert replayed["mismatches"] == [
        {
            "index": "final",
            "tool": "finalize",
            "expected_design_sha256": "0" * 64,
            "actual_design_sha256": replayed["final_design_sha256"],
        }
    ]


def test_release_detail_evidence_call_replays(tmp_path: Path) -> None:
    """Release evidence is an agent operation, so it belongs in transcripts."""

    registry = DesignSessionRegistry(tmp_path)
    session = registry.create()
    attached = session.set_release_detail_records([])
    assert attached["ok"] is True
    assert attached["release_detail"]["applicable"] is False

    path = tmp_path / "release-detail.json"
    session.save_transcript(path, recorded_by="unit")
    replayed = replay_design_transcript(path, workspace=tmp_path)
    assert replayed["ok"] is True, replayed

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert [item["tool"] for item in payload["calls"]] == [
        "set_release_detail_records"
    ]


def test_jointed_mate_and_drive_replay(tmp_path: Path) -> None:
    """Replay must restore prismatic joints and drives, not weld them away."""

    pytest.importorskip("mujoco")
    registry = DesignSessionRegistry(tmp_path)
    session = registry.create()
    session.add_catalogue_part(
        "linear_rail",
        {"length_m": 0.30, "series": "MGN15"},
        instance_id="rail",
        position_m=(0.0, 0.0, 0.02),
    )
    session.add_catalogue_part(
        "linear_carriage",
        {"series": "MGN15"},
        instance_id="carriage",
    )
    session.add_catalogue_part(
        "stepper_motor",
        {"frame": "NEMA17"},
        instance_id="motor",
        position_m=(-0.22, -0.06, 0.03),
        rotation_deg=(0.0, 90.0, 0.0),
    )
    session.mate(
        "carriage",
        "top",
        "rail",
        "running",
        joint="prismatic",
        joint_axis="x",
        limits=(-0.12, 0.12),
    )
    session.declare_drive(
        "carriage",
        "motor",
        transmission="ball_screw",
        lead_m=0.004,
    )
    motion = session.check_motion(samples=5)
    assert motion["ok"] is True, motion
    final = session.scene_sha256()
    saved = session.save_transcript(
        tmp_path / "machine.json", recorded_by="scripted"
    )
    assert saved["final_scene_sha256"] == final

    replayed = replay_design_transcript(tmp_path / "machine.json", workspace=tmp_path)
    assert replayed["ok"] is True, replayed

    # Re-open the saved transcript arguments: the joint must have been recorded.
    payload = json.loads((tmp_path / "machine.json").read_text(encoding="utf-8"))
    mate_calls = [c for c in payload["calls"] if c["tool"] == "mate_parts"]
    assert mate_calls and mate_calls[0]["arguments"]["joint"] == "prismatic"
    drive_calls = [c for c in payload["calls"] if c["tool"] == "declare_drive"]
    assert drive_calls and drive_calls[0]["arguments"]["joint"] == "carriage"


def test_open_project_registers_editable_session(tmp_path: Path) -> None:
    editor = EditSession()
    name = editor.add(
        "tslot_extrusion",
        {"length_m": 0.09, "profile": "2020"},
    )
    document = new_document(editor.assembly, document_id="rail-doc", author="unit")
    save_document(document, tmp_path)
    project = new_project("p1", "Project One")
    save_project(project, tmp_path)
    project_session = open_project_session("p1", tmp_path)
    project_session.add_member("rail-doc", make_active=True)
    save_project(project_session.project, tmp_path)

    registry = DesignSessionRegistry(tmp_path)
    session = registry.open_project("p1")
    assert session.project_id == "p1"
    assert session.document_id == "rail-doc"
    assert session.editor.assembly.instances[0].instance_id == name
    moved = session.place_instance(name, position_m=(0.03, 0.0, 0.0))
    assert moved["scene_changed"] is True
