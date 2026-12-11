"""The acceptance test: can an LLM actually change a design through tools?

The stated bar is mechanically falsifiable, so this file follows it literally:

1. select a component from the parts library
2. place it in the 3D scene
3. save the scene
4. reload it
5. expose its exact transform to the caller
6. move it through a tool call
7. verify that the scene changed

Every step crosses the real MCP protocol via an MCP client session, and the
verdict at step 7 comes from a digest of the tessellated scene — the geometry a
viewer would draw — not from the arguments that were sent. A tool call that
accepted the request and did nothing produces an identical digest and fails.

The falsification tests at the bottom exist because a check that cannot fail is
not evidence. They prove the digest reacts to a real move, ignores a no-op, and
that a mated instance reports that its transform is not writable.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("mujoco")

from mcp.shared.memory import create_connected_server_and_client_session

from physical_agent.hardware.design_session import DesignSessionRegistry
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


def _server(tmp_path: Path):
    return build_server(
        design_registry=DesignSessionRegistry(tmp_path), workspace=str(tmp_path)
    )


@pytest.mark.anyio
async def test_place_save_reload_expose_move_verify(tmp_path: Path) -> None:
    """The whole loop, end to end, through the transport an LLM would use."""

    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        await _ack_harness(client)
        # 1. Select a component from the parts library.
        library = await _call(client, "list_parts", {"query": "extrusion"})
        assert library["ok"] is True
        assert library["count"] >= 1
        chosen = next(
            item for item in library["parts"]
            if item["builder"] == "tslot_extrusion"
        )
        assert "2020" in chosen["standard"] or "T-slot" in chosen["standard"]
        # The library has to describe what the part needs, or it cannot be used.
        assert {item["name"] for item in chosen["parameters"]} >= {
            "length_m", "profile"
        }

        opened = await _call(client, "open_design_session")
        session_id = opened["session_id"]
        empty_scene = (await _call(
            client, "inspect_design", {"session_id": session_id}
        ))["scene_sha256"]

        # 2. Place it in the 3D scene.
        placed = await _call(
            client,
            "add_part",
            {
                "session_id": session_id,
                "builder": "tslot_extrusion",
                "parameters": {"length_m": 0.300, "profile": "2020"},
                "instance_id": "rail",
                "position_m": [0.100, 0.050, 0.020],
            },
        )
        assert placed["ok"] is True
        assert placed["instance_id"] == "rail"
        assert placed["position_m"] == pytest.approx([0.100, 0.050, 0.020])
        assert placed["scene_changed"] is True
        assert placed["scene_sha256"] != empty_scene

        # 3. Save the scene.
        saved = await _call(
            client,
            "save_design",
            {"session_id": session_id, "document_id": "acceptance_place_move"},
        )
        assert saved["ok"] is True
        document_path = Path(saved["path"])
        assert document_path.is_file()

        # 4. Reload it — into a *different* session, so nothing in memory is
        #    being reused and the round trip through the file is load-bearing.
        reopened = await _call(client, "open_design_session")
        reloaded_id = reopened["session_id"]
        reloaded = await _call(
            client,
            "load_design",
            {"session_id": reloaded_id, "path": str(document_path)},
        )
        assert reloaded["ok"] is True
        assert reloaded["content_sha256"] == saved["content_sha256"]

        # 5. Expose its exact transform.
        exposed = await _call(
            client,
            "get_part",
            {"session_id": reloaded_id, "instance_id": "rail"},
        )
        assert exposed["ok"] is True
        assert exposed["position_m"] == pytest.approx(
            [0.100, 0.050, 0.020], abs=0.0
        ), "a reloaded transform must be exact, not approximately restored"
        assert exposed["rotation_deg"] == pytest.approx([0.0, 0.0, 0.0])
        assert exposed["part_id"].startswith("extrusion_2020")
        assert exposed["driven_by_mate"] is None
        # The envelope is measured from geometry, so it survives the round trip.
        size = [
            hi - lo
            for lo, hi in zip(
                exposed["bounds_m"]["minimum"],
                exposed["bounds_m"]["maximum"],
                strict=True,
            )
        ]
        assert size == pytest.approx([0.020, 0.020, 0.300], abs=1e-9)

        scene_before = exposed["scene_sha256"]

        # 6. Move it through a tool call.
        moved = await _call(
            client,
            "place_instance",
            {
                "session_id": reloaded_id,
                "instance_id": "rail",
                "position_m": [0.250, 0.050, 0.020],
            },
        )
        assert moved["ok"] is True

        # 7. Verify the scene changed — from the tessellated result.
        assert moved["scene_changed"] is True
        assert moved["scene_sha256"] != scene_before
        assert moved["scene_sha256_before"] == scene_before
        assert moved["displacement_m"] == pytest.approx([0.150, 0.0, 0.0])

        # And the change is visible to an independent read, not just to the
        # tool that made it.
        confirmed = await _call(
            client, "get_part", {"session_id": reloaded_id, "instance_id": "rail"}
        )
        assert confirmed["position_m"] == pytest.approx([0.250, 0.050, 0.020])
        assert confirmed["scene_sha256"] == moved["scene_sha256"]

        # The moved design survives another save/reload cycle at the new pose.
        resaved = await _call(
            client,
            "save_design",
            {"session_id": reloaded_id, "document_id": "acceptance_place_move"},
        )
        assert resaved["content_sha256"] != saved["content_sha256"]


@pytest.mark.anyio
async def test_a_move_that_does_not_move_reports_no_change(
    tmp_path: Path,
) -> None:
    """The verification must be able to fail, or step 7 proves nothing."""

    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        await _ack_harness(client)
        session_id = (await _call(client, "open_design_session"))["session_id"]
        await _call(
            client,
            "add_part",
            {
                "session_id": session_id,
                "builder": "linear_rail",
                "parameters": {"length_m": 0.200, "series": "MGN12"},
                "instance_id": "guide",
                "position_m": [0.0, 0.0, 0.010],
            },
        )
        # Re-place at exactly the same pose: the request "succeeds", but the
        # scene is byte-identical and the digest says so.
        repeated = await _call(
            client,
            "place_instance",
            {
                "session_id": session_id,
                "instance_id": "guide",
                "position_m": [0.0, 0.0, 0.010],
            },
        )
        assert repeated["ok"] is True
        assert repeated["scene_changed"] is False
        assert repeated["scene_sha256"] == repeated["scene_sha256_before"]
        assert repeated["displacement_m"] == pytest.approx([0.0, 0.0, 0.0])


@pytest.mark.anyio
async def test_a_sub_millimetre_move_still_changes_the_scene(
    tmp_path: Path,
) -> None:
    """0.1 mm is the working resolution, so the digest has to resolve it."""

    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        await _ack_harness(client)
        session_id = (await _call(client, "open_design_session"))["session_id"]
        added = await _call(
            client,
            "add_part",
            {
                "session_id": session_id,
                "builder": "ball_bearing",
                "parameters": {"designation": "608-2RS"},
                "instance_id": "bearing",
                "position_m": [0.0, 0.0, 0.0],
            },
        )
        nudged = await _call(
            client,
            "place_instance",
            {
                "session_id": session_id,
                "instance_id": "bearing",
                "position_m": [0.0001, 0.0, 0.0],
            },
        )
        assert nudged["scene_changed"] is True
        assert nudged["scene_sha256"] != added["scene_sha256"]


@pytest.mark.anyio
async def test_a_mated_instance_says_its_transform_is_not_writable(
    tmp_path: Path,
) -> None:
    """An LLM must be told when a pose is derived rather than free."""

    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        await _ack_harness(client)
        session_id = (await _call(client, "open_design_session"))["session_id"]
        await _call(
            client,
            "add_part",
            {
                "session_id": session_id, "builder": "tslot_extrusion",
                "parameters": {"length_m": 0.200}, "instance_id": "post",
            },
        )
        await _call(
            client,
            "add_part",
            {
                "session_id": session_id, "builder": "socket_head_screw",
                "parameters": {"size": "M5", "length_m": 0.012},
                "instance_id": "screw",
            },
        )
        mated = await _call(
            client,
            "mate_parts",
            {
                "session_id": session_id,
                "child": "screw", "child_port": "thread",
                "parent": "post", "parent_port": "end_b",
            },
        )
        assert mated["ok"] is True

        state = await _call(
            client, "get_part", {"session_id": session_id, "instance_id": "screw"}
        )
        assert state["driven_by_mate"] == "post.end_b"


@pytest.mark.anyio
async def test_the_library_covers_the_standards_a_robot_needs(
    tmp_path: Path,
) -> None:
    """A parts library you cannot build a machine from is a demo."""

    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        await _ack_harness(client)
        everything = await _call(client, "list_parts")
        builders = {item["builder"] for item in everything["parts"]}

        # One representative per subsystem a moving machine actually needs.
        assert {
            "tslot_extrusion",      # frame
            "linear_rail",          # guidance
            "linear_bushing",       # plain-shaft guidance
            "ball_screw",           # feed
            "stepper_motor",        # actuation
            "flexible_coupling",    # motor to screw
            "spur_gear",            # reduction
            "timing_belt",          # transmission
            "limit_switch",         # sensing
            "controller_board",     # control
            "socket_head_screw",    # fastening
            "heat_set_insert",      # printed-part fastening
        } <= builders

        # Category filtering has to actually filter.
        fasteners = await _call(client, "list_parts", {"category": "fastener"})
        assert fasteners["count"] < everything["count"]
        assert all(
            item["category"] == "fastener" for item in fasteners["parts"]
        )

        # Nothing in the library may assert commercial facts.
        text = json.dumps(everything)
        assert "http" not in text
        for forbidden in ("price", "vendor", "in stock"):
            assert forbidden not in text.lower().replace(
                "no vendor, price, or availability asserted", ""
            )
