"""In-scope Control: DesignSession parity for joint drive + placement.

WBC / gait / hardware perception stay out of scope. These tests lock the
session → MCP contract: set_joint, simulate_motion(commit), place_part_at,
and transcript replay for those tools.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("mujoco")

from mcp.shared.memory import create_connected_server_and_client_session

from physical_agent.hardware.design_session import (
    DesignSessionRegistry,
    replay_design_transcript,
)
from physical_agent.mcp_server import build_server

pytestmark = pytest.mark.slow


async def _call(client, name: str, arguments: dict | None = None) -> dict:
    result = await client.call_tool(name, arguments or {})
    return json.loads(result.content[0].text)


async def _ack_harness(client) -> None:
    info = await _call(client, "get_harness_instructions")
    harness = info["harness"]
    await _call(
        client,
        "acknowledge_harness_instructions",
        {
            "version": harness["version"],
            "content_sha256": harness["content_sha256"],
            "confirmed": True,
        },
    )


def test_simulate_motion_commit_writes_reached_poses(tmp_path: Path) -> None:
    session = DesignSessionRegistry(tmp_path).create_from_sample("linear-axis")
    before = next(m.pose for m in session.editor.assembly.mates if m.child == "carriage")
    result = session.simulate_motion(
        {"carriage": 0.10},
        duration_s=1.5,
        profile="hold",
        include_frames=False,
        auto_stroke=False,
        commit=True,
        samples=2000,
    )
    after = next(m.pose for m in session.editor.assembly.mates if m.child == "carriage")
    assert result["committed"] is True
    assert after == pytest.approx(result["reached"]["carriage"], abs=1e-6)
    assert abs(after - before) > 0.05
    assert any(call.tool == "simulate_design_motion" for call in session.calls)


def test_set_joint_is_recorded_and_replayable(tmp_path: Path) -> None:
    registry = DesignSessionRegistry(tmp_path)
    session = registry.create_from_sample("linear-axis")
    session.set_joint("carriage", 0.05)
    assert session.calls[-1].tool == "set_joint"
    assert next(
        m.pose for m in session.editor.assembly.mates if m.child == "carriage"
    ) == pytest.approx(0.05)

    saved = session.save_transcript(tmp_path / "control.json")
    report = replay_design_transcript(saved["path"], workspace=tmp_path)
    assert report["ok"] is True, report.get("mismatches")
    assert report["call_count"] == 1


@pytest.mark.anyio
async def test_mcp_simulate_design_motion_and_set_joint(tmp_path: Path) -> None:
    server = build_server(
        design_registry=DesignSessionRegistry(tmp_path), workspace=str(tmp_path)
    )
    async with create_connected_server_and_client_session(
        server._mcp_server
    ) as client:
        await _ack_harness(client)
        opened = await _call(
            client, "open_design_session", {"sample": "linear-axis"}
        )
        session_id = opened["session_id"]
        joints = await _call(client, "list_joints", {"session_id": session_id})
        assert joints["ok"] is True
        assert any(axis["instance_id"] == "carriage" for axis in joints["axes"])

        moved = await _call(
            client,
            "set_joint",
            {"session_id": session_id, "instance_id": "carriage", "value": 0.04},
        )
        assert moved["ok"] is True
        assert moved["pose"] == pytest.approx(0.04)

        sim = await _call(
            client,
            "simulate_design_motion",
            {
                "session_id": session_id,
                "targets": {"carriage": 0.10},
                "duration_s": 1.2,
                "profile": "hold",
                "include_frames": False,
                "auto_stroke": False,
                "commit": True,
            },
        )
        assert sim["ok"] is True
        assert sim["committed"] is True
        assert sim["fidelity"] == "estimated"
        assert "carriage" in sim["reached"]
        assert abs(sim["reached"]["carriage"] - 0.10) < 0.02
