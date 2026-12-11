"""PIDE+MCP gaps: live verify, transcript, undo, project open, seeded session.

These are limitations of Franklin as an MCP-exposed PIDE — not viewport polish.
Each test drives the real MCP transport.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("mcp")

from mcp.shared.memory import create_connected_server_and_client_session

from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.mcp_server import SERVER_INSTRUCTIONS, build_server

pytestmark = pytest.mark.slow


async def _call(client, name: str, arguments: dict | None = None) -> dict:
    result = await client.call_tool(name, arguments or {})
    return json.loads(result.content[0].text)


def _server(tmp_path: Path):
    return build_server(
        design_registry=DesignSessionRegistry(tmp_path),
        workspace=str(tmp_path),
    )


@pytest.mark.anyio
async def test_design_tool_surface_covers_pide_gaps(tmp_path: Path) -> None:
    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        listed = await client.list_tools()
    names = {tool.name for tool in listed.tools}
    assert {
        "open_design_session",
        "analyse_session",
        "simulate_session",
        "build_guide_session",
        "shopping_list_session",
        "undo_design",
        "redo_design",
        "remove_instance",
        "save_design_transcript",
        "replay_design_transcript",
        "open_project",
        "add_project_member",
    } <= names
    text = " ".join(SERVER_INSTRUCTIONS.split())
    assert "analyse_session" in text
    assert "undo_design" in text
    assert "declare_drive" in text
    assert "design_machine" in text
    assert "Saying the task is done does not make it done" in text


@pytest.mark.anyio
async def test_open_sample_then_analyse_live_session(tmp_path: Path) -> None:
    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        opened = await _call(
            client, "open_design_session", {"sample": "desk"}
        )
        assert opened["ok"] is True
        assert opened["sample"] == "desk"
        assert opened["instance_count"] > 0
        session_id = opened["session_id"]

        report = await _call(
            client, "analyse_session", {"session_id": session_id}
        )
        assert "analysis" in report
        assert report["session_id"] == session_id
        assert "scene_sha256" in report

        guide = await _call(
            client, "build_guide_session", {"session_id": session_id}
        )
        assert "markdown" in guide
        assert guide["scene_sha256"] == report["scene_sha256"]
        assert "Type this" in guide["markdown"]

        shop = await _call(
            client, "shopping_list_session", {"session_id": session_id}
        )
        assert shop["order"] or shop["fabricate"]
        assert "markdown" in shop
        assert shop["scene_sha256"] == report["scene_sha256"]
        assert "type into" in shop["markdown"].lower() or "McMaster" in shop["markdown"]


@pytest.mark.anyio
async def test_undo_restores_scene_digest(tmp_path: Path) -> None:
    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        opened = await _call(client, "open_design_session")
        session_id = opened["session_id"]
        before = opened["scene_sha256"]

        added = await _call(
            client,
            "add_part",
            {
                "session_id": session_id,
                "builder": "tslot_extrusion",
                "parameters": {"length_m": 0.2, "profile": "2020"},
                "position_m": [0.0, 0.0, 0.0],
            },
        )
        assert added["ok"] is True
        assert added["scene_changed"] is True
        mid = added["scene_sha256"]
        assert mid != before

        undone = await _call(client, "undo_design", {"session_id": session_id})
        assert undone["ok"] is True
        assert undone["scene_sha256"] == before
        assert undone["scene_changed"] is True

        redone = await _call(client, "redo_design", {"session_id": session_id})
        assert redone["ok"] is True
        assert redone["scene_sha256"] == mid

        removed = await _call(
            client,
            "remove_instance",
            {
                "session_id": session_id,
                "instance_id": added["instance_id"],
            },
        )
        assert removed["ok"] is True
        assert removed["scene_sha256"] == before


@pytest.mark.anyio
async def test_design_transcript_round_trip(tmp_path: Path) -> None:
    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        opened = await _call(client, "open_design_session")
        session_id = opened["session_id"]
        await _call(
            client,
            "add_part",
            {
                "session_id": session_id,
                "builder": "tslot_extrusion",
                "parameters": {"length_m": 0.15, "profile": "2020"},
                "position_m": [0.05, 0.0, 0.0],
            },
        )
        await _call(
            client,
            "add_part",
            {
                "session_id": session_id,
                "builder": "tslot_extrusion",
                "parameters": {"length_m": 0.1, "profile": "2020"},
                "position_m": [0.0, 0.05, 0.0],
            },
        )
        inspected = await _call(
            client, "inspect_design", {"session_id": session_id}
        )
        final = inspected["scene_sha256"]
        assert inspected["call_count"] >= 2

        transcript_path = str(tmp_path / "episode.json")
        saved = await _call(
            client,
            "save_design_transcript",
            {
                "session_id": session_id,
                "path": transcript_path,
                "recorded_by": "test",
            },
        )
        assert saved["ok"] is True
        assert Path(transcript_path).is_file()
        assert saved["final_scene_sha256"] == final

        replayed = await _call(
            client,
            "replay_design_transcript",
            {"path": transcript_path},
        )
        assert replayed["ok"] is True, replayed
        assert replayed["final_scene_sha256"] == final
        assert replayed["mismatches"] == []


@pytest.mark.anyio
async def test_open_project_into_live_design_session(tmp_path: Path) -> None:
    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        opened = await _call(client, "open_design_session")
        session_id = opened["session_id"]
        await _call(
            client,
            "add_part",
            {
                "session_id": session_id,
                "builder": "tslot_extrusion",
                "parameters": {"length_m": 0.12, "profile": "2020"},
            },
        )
        saved = await _call(
            client,
            "save_design",
            {"session_id": session_id, "document_id": "axis-a"},
        )
        assert saved["ok"] is True
        scene = (
            await _call(client, "inspect_design", {"session_id": session_id})
        )["scene_sha256"]

        project = await _call(
            client,
            "create_project",
            {"project_id": "proto-1", "name": "Prototype"},
        )
        assert project["ok"] is True
        member = await _call(
            client,
            "add_project_member",
            {
                "project_id": "proto-1",
                "document_id": "axis-a",
                "make_active": True,
            },
        )
        assert member["ok"] is True

        live = await _call(
            client,
            "open_project",
            {"project_id": "proto-1"},
        )
        assert live["ok"] is True
        assert live["project_id"] == "proto-1"
        assert live["document_id"] == "axis-a"
        assert live["scene_sha256"] == scene
        live_id = live["session_id"]

        moved = await _call(
            client,
            "place_instance",
            {
                "session_id": live_id,
                "instance_id": live["instances"][0]["instance_id"],
                "position_m": [0.02, 0.0, 0.0],
            },
        )
        assert moved["ok"] is True
        assert moved["scene_changed"] is True
