"""Design Studio AI mode: morphology proposals + digest-gated Apply."""

from __future__ import annotations

from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.studio_ai_mode import llm_status, propose_from_goal


def test_llm_status_honest_when_unset(monkeypatch) -> None:
    monkeypatch.delenv("FRANKLIN_LLM_URL", raising=False)
    status = llm_status()
    assert status["configured"] is False
    assert status["status"] == "unavailable"
    assert status["physical_validation"] is False
    assert "FRANKLIN_LLM_URL" in status["note"]


def test_llm_status_configured(monkeypatch) -> None:
    monkeypatch.setenv("FRANKLIN_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("FRANKLIN_LLM_API_KEY", "test-key")
    monkeypatch.setenv("FRANKLIN_LLM_MODEL", "test-model")
    status = llm_status()
    assert status["configured"] is True
    assert status["model"] == "test-model"
    assert status["physical_validation"] is False


def test_llm_status_needs_api_key(monkeypatch) -> None:
    monkeypatch.setenv("FRANKLIN_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("FRANKLIN_LLM_API_KEY", "unset")
    status = llm_status()
    assert status["configured"] is False


def test_propose_hand_goal_stages_digest_gated_preview(tmp_path) -> None:
    editor = EditSession()
    result = propose_from_goal(
        editor,
        "dextrous robot hand with arm, fingertip force 8 N",
        workspace=tmp_path,
        seed=5,
        include_llm_comment=False,
        prefer_llm_tools=False,
    )
    assert result["ok"] is True
    assert result["pending"] is True
    assert result["physical_validation"] is False
    assert result["progress"]["physical_validation"] is False
    assert result["progress"]["status"] == "done"
    assert any(s["id"] == "staging" for s in result["progress"]["stages"])
    assert result["llm"]["configured"] is False
    # include_llm_comment=False skips harness + commentary.
    assert result["llm"]["commentary"]["status"] == "skipped"
    proposal = result["proposal"]
    assert proposal["kind"] == "arm_with_hand_codesign"
    assert proposal["morphology"]["end_effectors"]
    assert proposal["morphology"]["end_effectors"][0]["kind"] == "hand"
    assert any(row["kind"] == "grasp_dof_min" for row in result["requirements"])
    assert any(row["kind"] == "fingertip_force_min_n" for row in result["requirements"])
    preview = result["preview"]
    assert preview["ok"] is True
    assert preview["physical_validation"] is False
    assert preview["diff"]["added_instances"]
    pending = result["_pending"]
    assert pending.before_scene_sha256 == result["digests"]["scene_sha256"]
    # Live session still empty until Apply.
    assert not editor.assembly.instances
    fingertip = next(
        row
        for row in (proposal.get("requirement_check") or {}).get("results") or []
        if row["kind"] == "fingertip_force_min_n"
    )
    assert fingertip["evaluated"] is False
    assert fingertip["passed"] is False


def test_propose_without_mutators_is_informational(tmp_path) -> None:
    editor = EditSession()
    result = propose_from_goal(
        editor,
        "remember to document the hinge later",
        workspace=tmp_path,
        include_llm_comment=False,
        prefer_llm_tools=False,
    )
    assert result["ok"] is True
    assert result["pending"] is False
    assert result["proposal"]["kind"] == "informational"
    assert result["physical_validation"] is False
    assert editor.assembly.instances == []


def test_propose_includes_context_pack_fields(tmp_path) -> None:
    editor = EditSession()
    result = propose_from_goal(
        editor,
        "remember to document the hinge later",
        workspace=tmp_path,
        include_llm_comment=False,
        prefer_llm_tools=False,
    )
    pack = result["context_pack"]
    assert pack["schema"] == "franklin.studio_ai_context_pack.v1"
    assert pack["catalogue_builders_included"] >= 1
    assert pack["batchable_tool_count"] >= 1
    assert pack["physical_validation"] is False
    assert result["llm"]["commentary"]["context_pack"]["catalogue_builders_included"] >= 1


def test_apply_commit_and_undo_round_trip(tmp_path) -> None:
    from physical_agent.hardware.proposal_apply import commit_proposal

    editor = EditSession()
    result = propose_from_goal(
        editor,
        "dextrous robot hand with arm",
        workspace=tmp_path,
        seed=5,
        include_llm_comment=False,
        prefer_llm_tools=False,
    )
    pending = result["_pending"]
    applied = commit_proposal(editor, pending)
    assert applied["ok"] is True
    assert editor.assembly.instances
    assert any(
        item.instance_id.startswith("finger_") or "palm" in item.instance_id
        for item in editor.assembly.instances
    )
    editor.undo()
    assert not editor.assembly.instances


def test_hollow_llm_batch_falls_back_to_morphology(tmp_path, monkeypatch) -> None:
    """Hollow arguments:{} must not stay as successful llm_tool_batch."""

    from physical_agent.hardware import studio_ai_mode as mode

    def _hollow_batch(*_args, **_kwargs):
        return {
            "status": "hollow_batch",
            "provider": "openai_compatible",
            "model": "mock",
            "text": "hollow batch cleared",
            "calls": [],  # _llm_tool_batch clears calls on hollow
            "prompt_sha256": "abc",
            "response_sha256": "def",
            "harness": "batch_design_tools",
            "context_pack": {"schema": "franklin.studio_ai_context_pack.v1"},
            "validation_reason": "hollow_or_incomplete_arguments:add_part",
            "retried": True,
        }

    monkeypatch.setenv("FRANKLIN_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("FRANKLIN_LLM_API_KEY", "test-key")
    monkeypatch.setattr(mode, "_llm_tool_batch", _hollow_batch)

    editor = EditSession()
    result = propose_from_goal(
        editor,
        "dextrous robot hand with arm",
        workspace=tmp_path,
        seed=5,
        include_llm_comment=True,
        prefer_llm_tools=True,
    )
    assert result["physical_validation"] is False
    assert result["proposal"]["kind"] != "llm_tool_batch"
    assert result["proposal"]["kind"] == "arm_with_hand_codesign"
    assert result["llm"]["commentary"]["status"] == "hollow_batch"
    assert result["ok"] is True
    assert result["pending"] is True


def test_llm_tool_batch_clears_hollow_parsed_calls(monkeypatch) -> None:
    """Direct unit: parsed hollow calls are cleared after optional retry."""

    import json
    from physical_agent.hardware import studio_ai_mode as mode

    monkeypatch.setenv("FRANKLIN_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("FRANKLIN_LLM_API_KEY", "test-key")
    monkeypatch.setenv("FRANKLIN_LLM_MODEL", "mock-model")

    hollow_payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "trying",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "batch_design_tools",
                                "arguments": json.dumps(
                                    {
                                        "summary": "hollow",
                                        "calls": [
                                            {
                                                "tool": "add_part",
                                                "arguments": {},
                                            }
                                        ],
                                    }
                                ),
                            },
                        }
                    ],
                }
            }
        ]
    }
    call_count = {"n": 0}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(hollow_payload).encode("utf-8")

    def _urlopen(*_a, **_k):
        call_count["n"] += 1
        return _Resp()

    monkeypatch.setattr(mode.urllib.request, "urlopen", _urlopen)
    monkeypatch.setattr(mode, "_llm_rate_limit_check", lambda: None)
    monkeypatch.setattr(mode, "_llm_rate_limit_record", lambda: None)

    result = mode._llm_tool_batch(
        "2 DOF arm",
        digests={"scene_sha256": "a", "design_sha256": "b"},
        instance_ids=[],
        editor=EditSession(),
    )
    assert result["calls"] == []
    assert result["status"] == "hollow_batch"
    assert result["retried"] is True
    assert call_count["n"] == 2  # initial + one retry


def test_llm_tool_batch_accepts_nested_arguments(monkeypatch) -> None:
    """Mock LLM returning nested arguments with a real builder passes validation."""

    import json
    from physical_agent.hardware import studio_ai_mode as mode

    monkeypatch.setenv("FRANKLIN_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("FRANKLIN_LLM_API_KEY", "test-key")
    monkeypatch.setenv("FRANKLIN_LLM_MODEL", "mock-model")

    filled_payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "batch_design_tools",
                                "arguments": json.dumps(
                                    {
                                        "summary": "place extrusion",
                                        "calls": [
                                            {
                                                "tool": "add_part",
                                                "arguments": {
                                                    "builder": "tslot_extrusion",
                                                    "instance_id": "rail_0",
                                                    "parameters": {"length_m": 0.2},
                                                },
                                            }
                                        ],
                                    }
                                ),
                            },
                        }
                    ],
                }
            }
        ]
    }

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(filled_payload).encode("utf-8")

    monkeypatch.setattr(mode.urllib.request, "urlopen", lambda *_a, **_k: _Resp())
    monkeypatch.setattr(mode, "_llm_rate_limit_check", lambda: None)
    monkeypatch.setattr(mode, "_llm_rate_limit_record", lambda: None)

    result = mode._llm_tool_batch(
        "place a rail",
        digests={"scene_sha256": "a", "design_sha256": "b"},
        instance_ids=[],
        editor=EditSession(),
    )
    assert result["status"] == "model"
    assert len(result["calls"]) == 1
    assert result["calls"][0].arguments["builder"] == "tslot_extrusion"


def test_llm_tool_batch_accepts_arguments_json(monkeypatch) -> None:
    """Legacy arguments_json payloads still pass validation (compat)."""

    import json
    from physical_agent.hardware import studio_ai_mode as mode

    monkeypatch.setenv("FRANKLIN_LLM_URL", "http://127.0.0.1:9/v1")
    monkeypatch.setenv("FRANKLIN_LLM_API_KEY", "test-key")
    monkeypatch.setenv("FRANKLIN_LLM_MODEL", "mock-model")

    filled_payload = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "type": "function",
                            "function": {
                                "name": "batch_design_tools",
                                "arguments": json.dumps(
                                    {
                                        "summary": "place extrusion",
                                        "calls": [
                                            {
                                                "tool": "add_part",
                                                "arguments_json": json.dumps(
                                                    {
                                                        "builder": "tslot_extrusion",
                                                        "instance_id": "rail_0",
                                                        "parameters": {
                                                            "length_m": 0.2
                                                        },
                                                    }
                                                ),
                                            }
                                        ],
                                    }
                                ),
                            },
                        }
                    ],
                }
            }
        ]
    }

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(filled_payload).encode("utf-8")

    monkeypatch.setattr(
        mode.urllib.request, "urlopen", lambda *_a, **_k: _Resp()
    )
    monkeypatch.setattr(mode, "_llm_rate_limit_check", lambda: None)
    monkeypatch.setattr(mode, "_llm_rate_limit_record", lambda: None)

    result = mode._llm_tool_batch(
        "add a 2020 extrusion",
        digests={"scene_sha256": "a", "design_sha256": "b"},
        instance_ids=[],
        editor=EditSession(),
    )
    assert result["status"] == "model"
    assert len(result["calls"]) == 1
    assert result["calls"][0].tool == "add_part"
    assert result["calls"][0].arguments["builder"] == "tslot_extrusion"
    assert result.get("retried") is not True
    assert result.get("validation_reason") == "ok"