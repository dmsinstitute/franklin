from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from physical_agent.studio import StudioApp, run_studio


def test_studio_app_preview_and_design(tmp_path: Path) -> None:
    import shutil

    for name in ("benchmarks", "configs", "components", "tools", "robots"):
        src = Path(__file__).resolve().parents[2] / name
        if src.is_dir():
            shutil.copytree(src, tmp_path / name)
    (tmp_path / "runs").mkdir()
    app = StudioApp(tmp_path)
    goals = app.list_goals()
    assert any(item["goal_id"] == "planar_arm_reach_demo_v1" for item in goals)
    summary = app.workspace_summary()
    assert summary["component_count"] > 0
    assert summary["tool_count"] > 0
    assert summary["physical_execution"] == "not_connected"
    goal = app.load_goal("benchmarks/planar_arm/goal.json")
    preview = app.preview(goal)
    assert "scene" in preview
    assert preview["passed"] is False
    result = app.design(goal_path="benchmarks/planar_arm/goal.json")
    assert result["session_status"] == "verified"
    assert result["revision_count"] >= 2
    assert result["scene"]["scene_objects"]
    runs = app.list_runs()
    assert runs
    loaded = app.get_run(result["run_id"])
    assert loaded["session"]["status"] == "verified"
    assert loaded["cad_package"]["geometry"]["status"] in {"generated", "missing"}
    assert len(loaded["cad_package"]["parts"]) == 22
    compiled_summary = app.workspace_summary()
    assert compiled_summary["active_generated_part_count"] == 22
    assert compiled_summary["active_assembly"]["package_validation"] is True


def test_studio_server_serves_ui(tmp_path: Path) -> None:
    import shutil

    for name in ("benchmarks", "configs"):
        shutil.copytree(Path(__file__).resolve().parents[2] / name, tmp_path / name)
    (tmp_path / "runs").mkdir()
    payload = run_studio(tmp_path, port=0, open_browser=False, block=False, detach=False)
    try:
        with urllib.request.urlopen(payload["url"], timeout=2) as response:
            html = response.read().decode("utf-8")
        assert response.status == 200
        assert "Franklin PIDE" in html
        assert "PHYSICAL DEVELOPMENT ENVIRONMENT" in html
        assert "Specify" in html and "Compile" in html and "Debug" in html
        with urllib.request.urlopen(payload["url"] + "api/health", timeout=2) as response:
            health = json.loads(response.read().decode("utf-8"))
        assert health["status"] == "ok"
        with urllib.request.urlopen(payload["url"] + "api/workspace", timeout=2) as response:
            workspace = json.loads(response.read().decode("utf-8"))
        assert workspace["human_review_status"] == "required"
        with urllib.request.urlopen(payload["url"] + "studio.js", timeout=2) as response:
            script = response.read()
        assert b"btnDesign" in script
        assert b"goalFromForm" in script
        assert b"renderArtifactPackage" in script
    finally:
        for server in getattr(run_studio, "_servers", []):
            server.shutdown()
            server.server_close()
        run_studio._servers = []
