"""Unit tests for Studio AI progress trail."""

from __future__ import annotations

from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.studio_ai_mode import propose_from_goal
from physical_agent.hardware.studio_progress import ProgressTrail, idle_progress
from physical_agent.hardware.studio_prompt_fab import run_studio_prompt_to_fab_ready


def test_progress_trail_records_real_stages() -> None:
    seen: list[str] = []
    trail = ProgressTrail("propose", on_update=lambda p: seen.append(p["current"] or ""))
    trail.begin("calling_llm", "Calling LLM…")
    trail.complete("calling_llm", detail="status=unavailable")
    trail.begin("dry_run", "Dry-run…")
    trail.complete("dry_run")
    payload = trail.finish(ok=True)
    assert payload["schema"] == "franklin.studio_ai_progress.v1"
    assert payload["operation"] == "propose"
    assert payload["status"] == "done"
    assert payload["physical_validation"] is False
    assert [s["id"] for s in payload["stages"]] == ["calling_llm", "dry_run"]
    assert all(s["status"] == "done" for s in payload["stages"])
    assert payload["elapsed_ms"] >= 0
    assert seen  # on_update fired


def test_idle_progress_is_honest() -> None:
    idle = idle_progress()
    assert idle["status"] == "idle"
    assert idle["physical_validation"] is False
    assert idle["stages"] == []


def test_propose_returns_progress_trail(tmp_path) -> None:
    editor = EditSession()
    result = propose_from_goal(
        editor,
        "dextrous robot hand with arm",
        workspace=tmp_path,
        seed=5,
        include_llm_comment=False,
        prefer_llm_tools=False,
    )
    progress = result["progress"]
    assert progress["schema"] == "franklin.studio_ai_progress.v1"
    assert progress["operation"] == "propose"
    assert progress["status"] == "done"
    assert progress["physical_validation"] is False
    ids = [row["id"] for row in progress["stages"]]
    assert "parse_goal" in ids
    assert "build_transcript" in ids
    assert "dry_run" in ids
    assert "staging" in ids
    assert result["physical_validation"] is False


def test_prompt_fab_empty_goal_includes_progress(tmp_path) -> None:
    editor = EditSession()
    result = run_studio_prompt_to_fab_ready(editor, "  ", workspace=tmp_path)
    assert result["ok"] is False
    progress = result["progress"]
    assert progress["status"] == "error"
    assert progress["physical_validation"] is False
    assert any(row["id"] == "parse_goal" for row in progress["stages"])
