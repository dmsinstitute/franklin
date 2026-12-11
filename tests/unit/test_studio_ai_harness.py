"""Tests for Studio AI batchable design-tool harness."""

from __future__ import annotations

import json

from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.studio_ai_harness import (
    BATCHABLE_DESIGN_TOOLS,
    BATCH_TOOL_REQUIRED_KEYS,
    argument_schema_for_tool,
    batch_calls_are_valid,
    build_ai_context_pack,
    call_has_required_arguments,
    coerce_call_arguments,
    context_pack_summary,
    design_batch_system_prompt,
    few_shot_batch_example,
    openai_batch_tool_spec,
    openai_batch_tool_spec_flat,
    parse_batch_from_llm_message,
    pick_example_builder,
    validate_tool_batch,
)


def test_batch_tool_spec_declares_nested_required_arguments() -> None:
    spec = openai_batch_tool_spec()
    calls = spec["function"]["parameters"]["properties"]["calls"]
    assert "maxItems" not in calls  # Gemini OAI-compat rejects maxItems here
    variants = calls["items"]["anyOf"]
    assert len(variants) == len(BATCHABLE_DESIGN_TOOLS)
    by_tool = {
        variant["properties"]["tool"]["enum"][0]: variant for variant in variants
    }
    assert set(by_tool) == set(BATCHABLE_DESIGN_TOOLS)
    assert "set_requirements" in by_tool
    assert "compile_codesign" in by_tool
    assert "set_structural_waiver" not in by_tool
    assert "set_hil_sensor_evidence" not in by_tool

    add = by_tool["add_part"]["properties"]["arguments"]
    assert add["required"] == ["builder"]
    assert "builder" in add["properties"]
    assert "instance_id" in add["properties"]
    assert "position_m" in add["properties"]

    mate = by_tool["mate_parts"]["properties"]["arguments"]
    assert set(mate["required"]) == {"child", "child_port", "parent", "parent_port"}
    for key in ("joint", "joint_axis", "limits", "offset_m"):
        assert key in mate["properties"]

    codesign = by_tool["compile_codesign"]["properties"]["arguments"]
    assert codesign["required"] == ["specification"]
    assert codesign["properties"]["specification"]["type"] == "object"

    # Every required-key table entry is declared on the matching variant.
    for tool, keys in BATCH_TOOL_REQUIRED_KEYS.items():
        if tool not in BATCHABLE_DESIGN_TOOLS:
            continue
        schema = by_tool[tool]["properties"]["arguments"]
        assert list(schema["required"]) == list(keys)
        for key in keys:
            assert key in schema["properties"]


def test_argument_schema_for_tool_and_flat_fallback() -> None:
    schema = argument_schema_for_tool("add_part")
    assert schema["required"] == ["builder"]
    assert "builder" in schema["properties"]
    flat = openai_batch_tool_spec_flat()
    args = flat["function"]["parameters"]["properties"]["calls"]["items"]["properties"][
        "arguments"
    ]
    assert "builder" in args["properties"]
    assert "child_port" in args["properties"]
    assert "specification" in args["properties"]
    assert "maxItems" not in flat["function"]["parameters"]["properties"]["calls"]


def test_validate_tool_batch_drops_unknown_and_caps() -> None:
    raw = [
        {"tool": "set_requirements", "arguments": {"requirements": []}},
        {"tool": "not_a_real_tool", "arguments": {}},
        {"tool": "add_part", "arguments": {"part_id": "plate"}},
    ]
    calls = validate_tool_batch(raw)
    assert [c.tool for c in calls] == ["set_requirements", "add_part"]
    assert calls[0].index == 0
    assert calls[1].index == 1


def test_hollow_arguments_fail_required_arg_check() -> None:
    assert call_has_required_arguments("add_part", {}) is False
    assert call_has_required_arguments("add_part", {"builder": "tslot_extrusion"}) is True
    assert call_has_required_arguments("add_part", {"builder": ""}) is False
    assert call_has_required_arguments("set_requirements", {"requirements": []}) is False
    assert (
        call_has_required_arguments(
            "set_requirements",
            {"requirements": [{"id": "r1", "kind": "reach_min_m", "value": 0.3}]},
        )
        is True
    )
    hollow = validate_tool_batch(
        [
            {"tool": "add_part", "arguments": {}},
            {"tool": "place_instance", "arguments": {}},
            {"tool": "add_part", "arguments_json": "{}"},
            {"tool": "add_part", "arguments_json": ""},
        ]
    )
    ok, reason = batch_calls_are_valid(hollow)
    assert ok is False
    assert "hollow_or_incomplete" in reason


def test_coerce_nested_arguments_preferred_over_arguments_json() -> None:
    assert coerce_call_arguments(
        {"arguments": {"builder": "tslot_extrusion", "instance_id": "r0"}}
    ) == {"builder": "tslot_extrusion", "instance_id": "r0"}
    # Nested non-empty arguments win over legacy arguments_json.
    assert coerce_call_arguments(
        {
            "arguments": {"builder": "from_object"},
            "arguments_json": '{"builder":"from_json"}',
        }
    ) == {"builder": "from_object"}
    # Legacy arguments_json still accepted when nested args are hollow/missing.
    assert coerce_call_arguments(
        {"arguments_json": '{"builder":"from_json","instance_id":"r0"}'}
    ) == {"builder": "from_json", "instance_id": "r0"}
    assert coerce_call_arguments({"arguments": {}, "arguments_json": '{"builder":"x"}'}) == {
        "builder": "x"
    }
    assert coerce_call_arguments({"arguments_json": "{}"}) == {}
    assert coerce_call_arguments({"arguments_json": "not-json"}) == {}
    assert coerce_call_arguments({"arguments": {}}) == {}
    assert coerce_call_arguments({}) == {}


def test_parse_batch_design_tools_function_call() -> None:
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "batch_design_tools",
                    "arguments": (
                        '{"summary":"stamp reach","calls":['
                        '{"tool":"set_requirements","arguments":{"requirements":[]}}'
                        "]}"
                    ),
                },
            }
        ],
    }
    calls, summary = parse_batch_from_llm_message(message)
    assert summary == "stamp reach"
    assert len(calls) == 1
    assert calls[0].tool == "set_requirements"


def test_parse_legacy_arguments_json_still_works() -> None:
    message = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "batch_design_tools",
                    "arguments": json.dumps(
                        {
                            "summary": "place rail",
                            "calls": [
                                {
                                    "tool": "add_part",
                                    "arguments_json": json.dumps(
                                        {
                                            "builder": "tslot_extrusion",
                                            "instance_id": "rail_0",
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
    calls, summary = parse_batch_from_llm_message(message)
    assert summary == "place rail"
    assert calls[0].arguments["builder"] == "tslot_extrusion"
    ok, reason = batch_calls_are_valid(calls)
    assert ok is True
    assert reason == "ok"


def test_parse_parallel_native_tool_calls() -> None:
    message = {
        "role": "assistant",
        "content": "two steps",
        "tool_calls": [
            {
                "function": {
                    "name": "add_part",
                    "arguments": '{"part_id":"a"}',
                }
            },
            {
                "function": {
                    "name": "place_instance",
                    "arguments": '{"instance_id":"a1"}',
                }
            },
        ],
    }
    calls, summary = parse_batch_from_llm_message(message)
    assert summary == "two steps"
    assert [c.tool for c in calls] == ["add_part", "place_instance"]


def test_context_pack_includes_catalogue_and_tools() -> None:
    editor = EditSession()
    pack = build_ai_context_pack(
        editor,
        "place a stepper on a plate",
        digests={"scene_sha256": "abc", "design_sha256": "def"},
    )
    assert pack["schema"] == "franklin.studio_ai_context_pack.v1"
    assert pack["goal"] == "place a stepper on a plate"
    assert pack["capabilities"]["physical_validation"] is False
    tools = {row["tool"] for row in pack["batchable_tools"]}
    assert tools == set(BATCHABLE_DESIGN_TOOLS)
    assert all("args" in row for row in pack["batchable_tools"])
    catalogue = pack["catalogue"]
    assert catalogue["counts"]["builders_included"] >= 1
    builder_ids = {row["id"] for row in catalogue["builders"]}
    assert "stepper_motor" in builder_ids
    assert "tslot_extrusion" in builder_ids
    # Catalogue must not be empty even when dimension-table is compressed.
    assert len(catalogue["builders"]) > 0
    assert "list_parts" in pack["other_design_tools"]
    # Evidence stampers may appear as awareness names but stay off the allowlist.
    assert "set_structural_waiver" not in tools
    example_builder = pick_example_builder(pack)
    assert example_builder in builder_ids
    few = pack["few_shot_example"]
    assert few["calls"][0]["arguments"]["builder"] == example_builder
    prompt = design_batch_system_prompt(example_builder=example_builder)
    assert "Do not invent catalogue IDs" in prompt
    assert example_builder in prompt
    assert "non-empty" in prompt
    summary = context_pack_summary(pack)
    assert summary["catalogue_builders_included"] == catalogue["counts"]["builders_included"]
    assert summary["physical_validation"] is False
    assert few_shot_batch_example(pack)["calls"][0]["tool"] == "add_part"


def test_context_pack_truncation_flag_when_capped() -> None:
    editor = EditSession()
    pack = build_ai_context_pack(
        editor,
        "goal",
        digests={},
        max_dim_table_ids=5,
        max_catalogue_chars=50_000,
    )
    catalogue = pack["catalogue"]
    assert catalogue["counts"]["dimension_table_total"] > 5
    assert catalogue["counts"]["dimension_table_ids_included"] <= 5
    assert catalogue["truncated"] is True
    assert pack["truncated"] is True
    # Placeable builders remain fully listed under a dim-table id cap.
    assert catalogue["counts"]["builders_included"] == catalogue["counts"]["builders_total"]
    assert catalogue["counts"]["builders_included"] > 0
