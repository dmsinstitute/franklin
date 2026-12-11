"""M-PIDE-CAD milestone gate: real CAD load, transform, persist, MCP, MuJoCo.

Proves all five behaviours without mocks or hardcoded success responses:

1. A real STEP file is loaded through the CadQuery CAD backend.
2. Its transform can be changed programmatically.
3. The changed state survives application restart (save + load document).
4. An MCP client can inspect and modify it.
5. Collision state is computed by MuJoCo contact detection.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("cadquery")
pytest.importorskip("mujoco")

from physical_agent.adapters.cad import CadBackendUnavailable, CadQueryAdapter
from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.hardware.document import load_document, new_document, save_document
from physical_agent.hardware.editor import EditSession, EditorError
from physical_agent.hardware.mjcf import check_assembly_collisions

ROOT = Path(__file__).resolve().parents[2]
BOX_A = ROOT / "benchmarks" / "geometry" / "box_a.step"
BOX_B = ROOT / "benchmarks" / "geometry" / "box_b.step"
BEARING_BOSS = ROOT / "benchmarks" / "geometry" / "bearing_boss.step"

pytestmark = pytest.mark.slow


def test_step_fixtures_exist() -> None:
    assert BOX_A.is_file() and BOX_A.stat().st_size > 0
    assert BOX_B.is_file() and BOX_B.stat().st_size > 0
    assert BEARING_BOSS.is_file() and BEARING_BOSS.stat().st_size > 0


def test_cad_backend_loads_real_step_geometry() -> None:
    adapter = CadQueryAdapter()
    assert adapter.is_available()
    imported = adapter.import_step(BOX_A, part_id="box_a")
    assert imported.backend == "cadquery"
    assert imported.source_unit == "mm"
    assert imported.source_sha256 == __import__("hashlib").sha256(
        BOX_A.read_bytes()
    ).hexdigest()
    # 40 mm cube -> 0.04 m
    assert imported.size_m == pytest.approx((0.04, 0.04, 0.04), abs=1e-9)
    assert imported.manifest["geometry"]["status"] == "imported"
    assert imported.manifest["geometry"]["collision"]["status"] == "estimated"
    assert imported.manifest["geometry"]["display"]["status"] == "tessellated"
    assert len(imported.display_triangles) >= 12
    assert len(imported.display_vertices_m) >= 8


def test_imported_curved_step_has_high_res_display_not_aabb_only(
    tmp_path: Path,
) -> None:
    """OCCT tessellation is used for display; AABB solids remain for collision."""

    from physical_agent.hardware.cad_import import import_step_part

    part = import_step_part(BEARING_BOSS, part_id="bearing_boss")
    assert part.display_mesh is not None
    assert part.display_mesh.triangle_count > 200
    assert part.solids[0].shape == "box"
    # AABB for a 50x50x22 mm boss
    assert part.solids[0].size_m == pytest.approx((0.05, 0.05, 0.022), abs=1e-6)

    session = EditSession()
    session.add_imported(part, instance_id="boss", position_m=(0.0, 0.0, 0.0))
    scene = session.scene()
    drawn = scene["instances"][0]["solids"][0]
    assert len(drawn["triangles"]) > 200
    assert len(drawn["triangles"]) == part.display_mesh.triangle_count

    # Collision still compiles the AABB solid, not the display mesh.
    alone = check_assembly_collisions(session.assembly)
    assert alone.backend == "mujoco"
    assert alone.compile_report.geom_count == 1

    document = new_document(session.assembly, document_id="boss_display")
    path = save_document(document, tmp_path)
    raw = path.read_text(encoding="utf-8")
    assert "display_mesh" not in raw
    assert '"vertices"' not in raw or raw.count('"vertices"') == 0

    restored = load_document(path)
    restored_part = restored.assembly.instances[0].part
    assert restored_part.display_mesh is not None
    assert restored_part.display_mesh.triangle_count > 200
    assert restored.content_sha256 == document.content_sha256


def test_missing_step_is_a_hard_failure_not_a_pass() -> None:
    session = EditSession()
    with pytest.raises(EditorError, match="not found"):
        session.import_step("/no/such/file.step")


def test_transform_persist_and_mujoco_collision(tmp_path: Path) -> None:
    session = EditSession()
    session.import_step(str(BOX_A), instance_id="a", position_m=(0.0, 0.0, 0.0))
    session.import_step(str(BOX_B), instance_id="b", position_m=(0.05, 0.0, 0.0))

    clear = check_assembly_collisions(session.assembly)
    assert clear.backend == "mujoco"
    assert clear.collision_free is True
    assert clear.contact_count == 0
    assert clear.first_collision is None

    session.place("b", position_m=(0.01, 0.0, 0.0))
    blocked = check_assembly_collisions(session.assembly)
    assert blocked.collision_free is False
    assert blocked.contact_count >= 1
    assert blocked.first_collision is not None
    bodies = {blocked.first_collision.body_a, blocked.first_collision.body_b}
    assert bodies == {"a", "b"}

    session.place("b", position_m=(0.06, 0.0, 0.0))
    cleared = check_assembly_collisions(session.assembly)
    assert cleared.collision_free is True

    document = new_document(session.assembly, document_id="pide_cad_gate")
    path = save_document(document, tmp_path)
    restored = load_document(path)
    assert restored.content_sha256 == document.content_sha256
    placed = {
        item.instance_id: item.world_transform
        for item in restored.assembly.instances
    }
    assert placed["b"] is not None
    assert placed["b"].position_m == pytest.approx((0.06, 0.0, 0.0))

    # Restart survival: a brand-new EditSession from the saved document.
    restarted = EditSession(restored.assembly)
    assert restarted.assembly.solve()["b"].position_m == pytest.approx(
        (0.06, 0.0, 0.0)
    )
    assert check_assembly_collisions(restarted.assembly).collision_free is True


@pytest.mark.anyio
async def test_mcp_client_inspects_and_modifies_imported_geometry(
    tmp_path: Path,
) -> None:
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session

    from physical_agent.mcp_server import build_server

    designs = DesignSessionRegistry(tmp_path)
    server = build_server(design_registry=designs, workspace=str(tmp_path))

    async def call(client, name: str, arguments: dict | None = None) -> dict:
        result = await client.call_tool(name, arguments or {})
        return json.loads(result.content[0].text)

    async with create_connected_server_and_client_session(
        server._mcp_server
    ) as client:
        opened = await call(client, "open_design_session")
        assert opened["ok"] is True
        session_id = opened["session_id"]

        first = await call(
            client,
            "import_geometry",
            {
                "session_id": session_id,
                "path": str(BOX_A),
                "instance_id": "a",
                "position_m": [0.0, 0.0, 0.0],
            },
        )
        assert first["ok"] is True
        assert first["backend"] == "cadquery"
        assert first["source_sha256"]

        second = await call(
            client,
            "import_geometry",
            {
                "session_id": session_id,
                "path": str(BOX_B),
                "instance_id": "b",
                "position_m": [0.05, 0.0, 0.0],
            },
        )
        assert second["ok"] is True

        inspected = await call(
            client, "inspect_design", {"session_id": session_id}
        )
        assert inspected["instance_count"] == 2
        by_id = {item["instance_id"]: item for item in inspected["instances"]}
        assert by_id["b"]["position_m"] == pytest.approx([0.05, 0.0, 0.0])

        clear = await call(
            client, "check_design_collisions", {"session_id": session_id}
        )
        assert clear["ok"] is True
        assert clear["backend"] == "mujoco"
        assert clear["collision_free"] is True

        placed = await call(
            client,
            "place_instance",
            {
                "session_id": session_id,
                "instance_id": "b",
                "position_m": [0.01, 0.0, 0.0],
            },
        )
        assert placed["ok"] is True
        assert placed["position_m"] == pytest.approx([0.01, 0.0, 0.0])

        blocked = await call(
            client, "check_design_collisions", {"session_id": session_id}
        )
        assert blocked["collision_free"] is False
        assert blocked["contact_count"] >= 1

        saved = await call(
            client,
            "save_design",
            {"session_id": session_id, "document_id": "mcp_pide_cad"},
        )
        assert saved["ok"] is True
        assert Path(saved["path"]).is_file()

        # New session + load proves restart survival over MCP.
        opened2 = await call(client, "open_design_session")
        loaded = await call(
            client,
            "load_design",
            {"session_id": opened2["session_id"], "path": saved["path"]},
        )
        assert loaded["ok"] is True
        assert loaded["content_sha256"] == saved["content_sha256"]

        again = await call(
            client, "inspect_design", {"session_id": opened2["session_id"]}
        )
        by_id = {item["instance_id"]: item for item in again["instances"]}
        assert by_id["b"]["position_m"] == pytest.approx([0.01, 0.0, 0.0])


def test_cad_unavailable_is_not_silently_successful(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter = CadQueryAdapter(module_name="cadquery_module_that_does_not_exist")
    with pytest.raises(CadBackendUnavailable):
        adapter.import_step(BOX_A)
