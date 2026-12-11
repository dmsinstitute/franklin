"""MCP export_design_stl end-to-end."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mcp")
pytest.importorskip("cadquery")

from mcp.shared.memory import create_connected_server_and_client_session

from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.hardware.stl_export import read_stl_binary
from physical_agent.mcp_server import build_server


async def _call(client, name: str, arguments: dict | None = None) -> dict:
    result = await client.call_tool(name, arguments or {})
    return json.loads(result.content[0].text)


def _server(tmp_path: Path):
    return build_server(
        design_registry=DesignSessionRegistry(tmp_path),
        workspace=str(tmp_path),
    )


@pytest.mark.anyio
async def test_mcp_export_design_stl_parts_and_roundtrip(tmp_path: Path) -> None:
    async with create_connected_server_and_client_session(
        _server(tmp_path)._mcp_server
    ) as client:
        opened = await _call(client, "open_design_session")
        session_id = opened["session_id"]
        for index, position in enumerate(
            [
                (-0.15, -0.10, 0.10),
                (0.15, -0.10, 0.10),
                (-0.15, 0.10, 0.10),
                (0.15, 0.10, 0.10),
            ],
            start=1,
        ):
            placed = await _call(
                client,
                "add_part",
                {
                    "session_id": session_id,
                    "builder": "tslot_extrusion",
                    "parameters": {"length_m": 0.2, "profile": "2020"},
                    "instance_id": f"leg_0{index}",
                    "position_m": list(position),
                },
            )
            assert placed["ok"] is True
        panel = await _call(
            client,
            "add_part",
            {
                "session_id": session_id,
                "builder": "panel",
                "parameters": {
                    "width_m": 0.36,
                    "depth_m": 0.26,
                    "thickness_m": 0.012,
                },
                "instance_id": "panel",
                "position_m": [0.0, 0.0, 0.206],
            },
        )
        assert panel["ok"] is True

        exported = await _call(
            client,
            "export_design_stl",
            {
                "session_id": session_id,
                "output_path": "artifacts/demo_stand",
                "mode": "parts",
                "linear_deflection": 0.2,
                "angular_deflection": 0.5,
                "binary": True,
            },
        )
        assert exported["ok"] is True, exported
        assert exported["mode"] == "parts"
        assert exported["file_count"] == 5
        root = Path(exported["path"])
        assert (root / "manifest.json").is_file()
        assert (root / "leg_01.stl").is_file()
        assert (root / "panel.stl").is_file()

        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["units"] == "mm"
        panel_mesh = read_stl_binary(root / "panel.stl", units="mm")
        low, high = panel_mesh.bounds()
        size = [hi - lo for lo, hi in zip(low, high, strict=True)]
        assert size[0] == pytest.approx(0.36, abs=1.5e-3)
        assert size[1] == pytest.approx(0.26, abs=1.5e-3)
        assert size[2] == pytest.approx(0.012, abs=1.5e-3)

        listed = await client.list_tools()
        assert "export_design_stl" in {tool.name for tool in listed.tools}
