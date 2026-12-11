"""Unit tests for Studio transcript browser helpers (cockpit 1A)."""

from __future__ import annotations

import json
from pathlib import Path

from physical_agent.hardware.design_session import DesignTranscript, DesignToolCall
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.transcript_browser import (
    list_design_transcripts,
    load_design_transcript,
    transcript_roots,
    validation_summary,
)


def test_list_design_transcripts_finds_committed_episodes() -> None:
    items = list_design_transcripts(".")
    names = {item["name"] for item in items}
    assert "library-linear-axis-model.json" in names
    hit = next(item for item in items if item["name"] == "library-linear-axis-model.json")
    assert hit["ok"] is True
    assert hit["call_count"] >= 1
    assert hit["recorded_by"] in {"model", "scripted", "unspecified"}
    assert hit["transcript_sha256"]


def test_list_design_transcripts_empty_workspace(tmp_path: Path) -> None:
    assert list_design_transcripts(tmp_path) == []


def test_load_design_transcript_rejects_path_traversal(tmp_path: Path) -> None:
    bad = load_design_transcript("../secret.json", workspace=tmp_path)
    assert bad["ok"] is False
    assert "bare filename" in bad["error"]


def test_load_design_transcript_missing(tmp_path: Path) -> None:
    missing = load_design_transcript("nope.json", workspace=tmp_path)
    assert missing["ok"] is False
    assert "not found" in missing["error"]


def test_load_design_transcript_bad_json(tmp_path: Path) -> None:
    root = tmp_path / "benchmarks" / "design_episodes"
    root.mkdir(parents=True)
    (root / "broken.json").write_text("{not json", encoding="utf-8")
    payload = load_design_transcript("broken.json", workspace=tmp_path)
    assert payload["ok"] is False
    assert payload["error"]


def test_load_design_transcript_round_trip(tmp_path: Path) -> None:
    root = tmp_path / "artifacts" / "design_transcripts"
    root.mkdir(parents=True)
    transcript = DesignTranscript(
        session_id="s1",
        recorded_by="model",
        calls=[
            DesignToolCall(
                index=0,
                tool="add_part",
                arguments={"builder": "tslot_extrusion", "instance_id": "beam_1"},
                ok=True,
            )
        ],
    )
    path = root / "agent-session.json"
    path.write_text(json.dumps(transcript.as_dict()), encoding="utf-8")
    roots = {str(item.resolve()) for item in transcript_roots(tmp_path)}
    assert str(path.parent.resolve()) in roots
    loaded = load_design_transcript("agent-session.json", workspace=tmp_path)
    assert loaded["ok"] is True
    assert loaded["recorded_by"] == "model"
    assert loaded["calls"][0]["tool"] == "add_part"
    assert loaded["transcript_sha256"] == transcript.transcript_sha256


def test_validation_summary_empty_and_populated() -> None:
    empty = validation_summary(EditSession())
    assert empty["empty"] is True
    assert empty["worst"] == "empty"
    assert empty["physical_validation"] is False

    desk = validation_summary(EditSession.from_sample("desk"))
    assert desk["empty"] is False
    assert desk["pass_count"] + desk["fail_count"] + desk["unevaluated_count"] == len(
        desk["items"]
    )
    assert desk["worst"] in {"pass", "fail", "unevaluated"}
    assert all("status" in item for item in desk["items"])
