"""Driving the MCP tools from outside pytest.

If the only thing that can call the tools is the test suite, the tools are not
usable. These tests exercise the same shell entrypoint a person or a model with
a terminal would use, including the step-reference substitution that lets one
call consume an id returned by an earlier one.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("mujoco")

from physical_agent.mcp_client import call_tools


def test_a_multi_step_script_threads_ids_between_calls(tmp_path: Path) -> None:
    results = call_tools(
        [
            # The server refuses every other tool until the contract has been
            # read and acknowledged. A script that starts anywhere else is not
            # a shorter script, it is a script that cannot run.
            {"tool": "get_harness_instructions", "arguments": {}},
            {
                "tool": "acknowledge_harness_instructions",
                "arguments": {
                    "version": "{{step.0.harness.version}}",
                    "content_sha256": "{{step.0.harness.content_sha256}}",
                    "confirmed": True,
                },
            },
            {"tool": "open_design_session", "arguments": {}},
            {
                "tool": "add_part",
                "arguments": {
                    "session_id": "{{step.2.session_id}}",
                    "builder": "hex_standoff",
                    "parameters": {"size": "M3", "length_m": 0.025},
                    "instance_id": "spacer",
                    "position_m": [0.01, 0.02, 0.03],
                },
            },
            {
                "tool": "get_part",
                "arguments": {
                    "session_id": "{{step.2.session_id}}",
                    "instance_id": "spacer",
                },
            },
        ],
        workspace=tmp_path,
    )

    assert [item["tool"] for item in results] == [
        "get_harness_instructions", "acknowledge_harness_instructions",
        "open_design_session", "add_part", "get_part"
    ]
    added = results[3]["result"]
    assert added["ok"] is True
    assert added["scene_changed"] is True
    read_back = results[4]["result"]
    assert read_back["position_m"] == pytest.approx([0.01, 0.02, 0.03])
    # The reference really was substituted, not passed through as a literal.
    assert results[4]["arguments"]["session_id"] == results[2]["result"]["session_id"]


def test_a_dangling_step_reference_is_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="returned no"):
        call_tools(
            [
                {"tool": "open_design_session", "arguments": {}},
                {
                    "tool": "get_part",
                    "arguments": {
                        "session_id": "{{step.0.nonexistent_field}}",
                        "instance_id": "nope",
                    },
                },
            ],
            workspace=tmp_path,
        )


def test_the_full_acceptance_loop_runs_from_the_shell_entrypoint(
    tmp_path: Path,
) -> None:
    """Place, save, reload in a separate client session, move, verify."""

    first = call_tools(
        [
            # The server refuses every other tool until the contract has been
            # read and acknowledged. A script that starts anywhere else is not
            # a shorter script, it is a script that cannot run.
            {"tool": "get_harness_instructions", "arguments": {}},
            {
                "tool": "acknowledge_harness_instructions",
                "arguments": {
                    "version": "{{step.0.harness.version}}",
                    "content_sha256": "{{step.0.harness.content_sha256}}",
                    "confirmed": True,
                },
            },
            {"tool": "open_design_session", "arguments": {}},
            {
                "tool": "add_part",
                "arguments": {
                    "session_id": "{{step.2.session_id}}",
                    "builder": "linear_rail",
                    "parameters": {"length_m": 0.400, "series": "MGN15"},
                    "instance_id": "rail",
                    "position_m": [0.120, 0.045, 0.030],
                },
            },
            {
                "tool": "save_design",
                "arguments": {
                    "session_id": "{{step.2.session_id}}",
                    "document_id": "shell_loop",
                },
            },
        ],
        workspace=tmp_path,
    )
    document = Path(first[4]["result"]["path"])
    assert document.is_file()
    placed_scene = first[3]["result"]["scene_sha256"]

    # A completely separate run of the entrypoint: nothing in memory carries
    # over, so the document on disk is the only thing connecting the two.
    second = call_tools(
        [
            # A separate run: orientation does not carry over either.
            {"tool": "get_harness_instructions", "arguments": {}},
            {
                "tool": "acknowledge_harness_instructions",
                "arguments": {
                    "version": "{{step.0.harness.version}}",
                    "content_sha256": "{{step.0.harness.content_sha256}}",
                    "confirmed": True,
                },
            },
            {"tool": "open_design_session", "arguments": {}},
            {
                "tool": "load_design",
                "arguments": {
                    "session_id": "{{step.2.session_id}}",
                    "path": str(document),
                },
            },
            {
                "tool": "place_instance",
                "arguments": {
                    "session_id": "{{step.2.session_id}}",
                    "instance_id": "rail",
                    "position_m": [0.200, 0.045, 0.030],
                },
            },
        ],
        workspace=tmp_path,
    )
    moved = second[4]["result"]
    assert moved["scene_sha256_before"] == placed_scene, (
        "the reloaded scene must be byte-identical to the saved one"
    )
    assert moved["scene_changed"] is True
    assert moved["displacement_m"] == pytest.approx([0.08, 0.0, 0.0])


def test_an_inline_script_is_not_mistaken_for_a_path(tmp_path: Path) -> None:
    """A long inline JSON argument raises ENAMETOOLONG from Path.is_file()."""

    from physical_agent.cli import main

    script = json.dumps(
        [{"tool": "list_parts", "arguments": {"category": "bearing"}}]
    )
    assert len(script) < 4096
    exit_code = main(
        ["--workspace", str(tmp_path), "mcp-call", script, "--quiet"]
    )
    assert exit_code == 0
