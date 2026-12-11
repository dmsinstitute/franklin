"""Design Studio CAD-class polish: fonts, default demo, fidelity labels."""

from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path

import pytest

from physical_agent.hardware.app import run_studio
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.ui import EDITOR_HTML

REPO = Path(__file__).resolve().parents[2]
DEMO = REPO / "designs" / "library_linear_axis.json"


def test_editor_html_bundles_offline_fonts() -> None:
    assert "@font-face" in EDITOR_HTML
    assert 'url("/static/fonts/Syne-Regular.ttf")' in EDITOR_HTML
    assert 'url("/static/fonts/IBMPlexSans-Regular.ttf")' in EDITOR_HTML
    assert "Physical IDE" in EDITOR_HTML
    assert 'id="settingsDialog"' in EDITOR_HTML
    assert "franklin.studio.appearance" in EDITOR_HTML
    assert "applyAppearance" in EDITOR_HTML
    assert "--ui-scale" in EDITOR_HTML
    assert 'id="fidelityChip"' in EDITOR_HTML
    assert 'id="welcome"' in EDITOR_HTML
    assert 'id="picker"' in EDITOR_HTML
    assert "showPicker" in EDITOR_HTML
    assert "measureLines" in EDITOR_HTML
    assert "settleOrientation" in EDITOR_HTML
    assert "toastIn" in EDITOR_HTML
    assert "settleCamera" in EDITOR_HTML
    assert "jointAxisLines" in EDITOR_HTML
    assert "uHasSelection" in EDITOR_HTML
    assert "modeMate" in EDITOR_HTML
    assert "btnIsolate" in EDITOR_HTML
    assert "btnHide" in EDITOR_HTML
    assert "btnShopping" in EDITOR_HTML
    assert "/shopping" in EDITOR_HTML
    assert "type this" in EDITOR_HTML
    assert "rayTriangle" in EDITOR_HTML
    assert "portConnectorLines" in EDITOR_HTML
    assert "aHover" in EDITOR_HTML
    assert 'id="btnAerial"' in EDITOR_HTML
    assert 'id="btnAnalysePrint"' in EDITOR_HTML
    assert "Printability" in EDITOR_HTML
    assert 'id="btnAnalysePrint" class="primary"' in EDITOR_HTML
    assert "Analyse printability" in EDITOR_HTML
    assert 'api("/analyse-printability"' in EDITOR_HTML
    assert "renderPrintability" in EDITOR_HTML
    assert 'id="aerialLab"' in EDITOR_HTML
    assert 'id="airResults"' in EDITOR_HTML
    assert 'api("/aerial-design"' in EDITOR_HTML
    assert "analytical flow" in EDITOR_HTML
    assert "renderAerialResult" in EDITOR_HTML
    assert 'id="btnCodesign"' in EDITOR_HTML
    assert 'id="btnConnections"' in EDITOR_HTML
    assert "Creative connections" in EDITOR_HTML
    assert 'window.open("/connections"' in EDITOR_HTML
    assert 'id="codesignLab"' in EDITOR_HTML
    assert 'id="codesignSpec"' in EDITOR_HTML
    assert 'api("/codesign"' in EDITOR_HTML
    assert "renderCodesignResult" in EDITOR_HTML
    assert "requirements_to_structure" not in EDITOR_HTML or "Physical Compiler" in EDITOR_HTML
    for forbidden in ("http://", "https://", "//cdn.", "fonts.googleapis"):
        assert forbidden not in EDITOR_HTML


def test_scene_ports_include_world_connectors() -> None:
    session = EditSession()
    session.add("tslot_extrusion", {"length_m": 0.2}, position_m=(0, 0, 0.1))
    scene = session.scene()
    ports = scene["instances"][0]["ports"]
    assert ports
    assert isinstance(ports[0], dict)
    assert {"id", "kind", "origin_m", "z_axis"} <= set(ports[0])
    assert len(ports[0]["origin_m"]) == 3
    assert abs(sum(v * v for v in ports[0]["z_axis"]) - 1.0) < 1e-6


def test_geometry_missing_parts_do_not_emit_infinite_bounds() -> None:
    """Payload / wiring allowances have no mesh — scene JSON must stay finite.

    Python ``json.dumps`` otherwise emits ``Infinity``, which browsers reject
    with ``JSON.parse: unexpected character``.
    """

    import json
    import math

    from physical_agent.hardware.app import _json_browser_safe
    from physical_agent.hardware.assembly import Assembly
    from physical_agent.hardware.catalogue import CatalogPart
    from physical_agent.hardware.solids import Transform

    assembly = Assembly(id="empty_geom", name="empty geom")
    assembly.add(
        "payload",
        CatalogPart(
            id="payload",
            name="Payload (geometry missing)",
            category="custom",
            standard="test",
            material="unspecified",
            mass_kg=0.5,
            parameters={"geometry_status": "missing"},
        ),
        world_transform=Transform(position_m=(0.1, 0.2, 0.3)),
    )
    scene = EditSession(assembly).scene()
    bounds = scene["instances"][0]["bounds_m"]
    assert all(math.isfinite(v) for v in (*bounds["minimum"], *bounds["maximum"]))
    raw = json.dumps(_json_browser_safe(scene), allow_nan=False)
    assert "Infinity" not in raw
    json.loads(raw)


def test_scene_reports_display_fidelity() -> None:
    session = EditSession()
    session.add("tslot_extrusion", {"length_m": 0.2}, position_m=(0, 0, 0.1))
    scene = session.scene()
    assert scene["display_fidelity"] in {"display_mesh", "collision_proxy", "mixed"}
    assert scene["instances"][0]["display_source"] in {"display_mesh", "collision_proxy"}
    assert "display_status" in scene["instances"][0]


@pytest.mark.skipif(not DEMO.is_file(), reason="library demo missing")
def test_run_studio_defaults_to_library_linear_axis(tmp_path: Path) -> None:
    designs = tmp_path / "designs"
    designs.mkdir()
    shutil.copy(DEMO, designs / "library_linear_axis.json")
    info = run_studio(tmp_path, port=0, open_browser=False, block=False)
    try:
        assert info["document"] is not None
        assert Path(info["document"]).name == "library_linear_axis.json"
        scene = info["session"].scene()
        assert scene["empty"] is False
        assert len(scene["instances"]) >= 2
    finally:
        info["server"].shutdown()


def test_run_studio_empty_skips_demo(tmp_path: Path) -> None:
    designs = tmp_path / "designs"
    designs.mkdir()
    if DEMO.is_file():
        shutil.copy(DEMO, designs / "library_linear_axis.json")
    info = run_studio(tmp_path, port=0, open_browser=False, block=False, empty=True)
    try:
        assert info["document"] is None
        assert info["session"].scene()["empty"] is True
        with urllib.request.urlopen(
            info["url"].rstrip("/") + "/static/fonts/IBMPlexMono-Regular.ttf",
            timeout=30,
        ) as response:
            payload = response.read()
        assert len(payload) > 1000
    finally:
        info["server"].shutdown()
