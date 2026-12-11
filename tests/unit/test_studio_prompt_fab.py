"""Unit tests for Studio session registry and prompt→fab binder."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.studio_prompt_fab import run_studio_prompt_to_fab_ready
from physical_agent.hardware.studio_sessions import COOKIE_NAME, StudioSessionRegistry


def test_studio_session_registry_isolates_editors(tmp_path: Path) -> None:
    registry = StudioSessionRegistry(tmp_path)
    a, created_a = registry.get_or_create(None)
    b, created_b = registry.get_or_create(None)
    assert created_a and created_b
    assert a.session_id != b.session_id
    assert a.editor is not b.editor
    a.editor.add("tslot_extrusion", {"length_m": 0.1}, position_m=(0, 0, 0.05))
    assert a.editor.assembly.instances
    assert not b.editor.assembly.instances
    again, created_again = registry.get_or_create(a.session_id)
    assert created_again is False
    assert again is a


def test_cookie_round_trip(tmp_path: Path) -> None:
    registry = StudioSessionRegistry(tmp_path)
    bound, _ = registry.get_or_create(None)
    header = registry.set_cookie_header(bound.session_id)
    assert COOKIE_NAME in header
    assert "HttpOnly" in header
    parsed = registry.parse_cookie(f"{COOKIE_NAME}={bound.session_id}")
    assert parsed == bound.session_id
    assert registry.parse_cookie(f"{COOKIE_NAME}=../evil") is None


def test_studio_prompt_to_fab_ready_empty_goal(tmp_path: Path) -> None:
    editor = EditSession()
    result = run_studio_prompt_to_fab_ready(editor, "  ", workspace=tmp_path)
    assert result["ok"] is False
    assert result["physical_validation"] is False
    assert result["fab_ready"] is False
    assert result["progress"]["physical_validation"] is False
    assert result["progress"]["status"] == "error"


def test_build_path_attempts_harness_before_part0(tmp_path: Path, monkeypatch) -> None:
    """Build from goal must invoke the LLM harness attempt before Part-0."""

    from physical_agent.hardware import studio_prompt_fab as fab

    seen: dict[str, bool] = {"harness": False, "part0": False}

    def _fake_harness(*_a, **_k):
        seen["harness"] = True
        return {
            "ok": False,
            "path": "harness",
            "reason": "hollow_batch",
            "llm": {"status": "hollow_batch"},
            "physical_validation": False,
        }

    def _fake_part0(brief, *, workspace, max_fab_revisions=3, save_transcript=True):
        seen["part0"] = True
        assert seen["harness"] is True  # harness must run first
        return {
            "ok": True,
            "status": "failed",
            "fab_ready": False,
            "shop_buildable": False,
            "domain": "mechanism",
            "fab_loop": {"causes": ["mocked"]},
            "kit_package": {"ok": False},
            "designer": {},
            "note": "mocked part0",
            "physical_validation": False,
        }

    monkeypatch.setattr(fab, "try_llm_harness_proposal", _fake_harness)
    monkeypatch.setattr(fab, "run_prompt_to_fab_ready", _fake_part0)

    editor = EditSession()
    result = run_studio_prompt_to_fab_ready(
        editor,
        "2 DOF arm",
        workspace=tmp_path,
        prefer_llm_harness=True,
    )
    assert seen["harness"] is True
    assert seen["part0"] is True
    assert result["path"] == "part0"
    assert result["physical_validation"] is False
    assert result["fab_ready"] is False
    ids = [row["id"] for row in result["progress"]["stages"]]
    assert "harness_attempt" in ids or "harness_fallback" in ids
    assert "fab_ready_loop" in ids
    assert result["harness_attempt"]["reason"] == "hollow_batch"


def test_build_path_uses_harness_when_valid(tmp_path: Path, monkeypatch) -> None:
    from physical_agent.hardware import studio_prompt_fab as fab
    from physical_agent.hardware.proposal_apply import PendingProposal
    from physical_agent.hardware.document import diff, new_document
    import uuid

    editor = EditSession()
    after = editor.assembly.model_copy(deep=True)
    # Stage a trivial pending without calling real LLM/Part-0.
    pending = PendingProposal(
        proposal_id=uuid.uuid4().hex,
        transcript_name="ai-mode:llm_tool_batch",
        recorded_by="test",
        before_assembly=editor.assembly.model_copy(deep=True),
        after_assembly=after,
        document_diff=diff(new_document(editor.assembly), new_document(after)),
        before_scene_sha256="a",
        after_scene_sha256="b",
        before_design_sha256="c",
        after_design_sha256="d",
        applied_calls=[{"index": 0, "tool": "add_part", "ok": True}],
        provenance="harness",
        note="mock",
    )

    def _fake_harness(*_a, **_k):
        return {
            "ok": True,
            "path": "harness",
            "pending": True,
            "llm": {"status": "model"},
            "proposal": {"kind": "llm_tool_batch"},
            "preview": {"ok": True},
            "context_pack": {},
            "physical_validation": False,
            "_pending": pending,
            "proposal_id": pending.proposal_id,
            "note": "harness mock",
        }

    part0_called = {"n": 0}

    def _fake_part0(*_a, **_k):
        part0_called["n"] += 1
        raise AssertionError("Part-0 must not run when harness succeeds")

    monkeypatch.setattr(fab, "try_llm_harness_proposal", _fake_harness)
    monkeypatch.setattr(fab, "run_prompt_to_fab_ready", _fake_part0)

    result = run_studio_prompt_to_fab_ready(
        editor, "2 DOF arm", workspace=tmp_path, prefer_llm_harness=True
    )
    assert part0_called["n"] == 0
    assert result["path"] == "harness"
    assert result["ok"] is True
    assert result["fab_ready"] is False
    assert result["physical_validation"] is False
    assert result["pending"] is True
    assert result["_pending"] is pending
