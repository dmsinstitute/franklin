from __future__ import annotations

import urllib.request
from pathlib import Path

from physical_agent.review_server import serve_review_app
from physical_agent.viewer import render_viewer


def test_serve_review_app_once_keeps_process_alive(tmp_path: Path) -> None:
    scene = {
        "schema_version": "1.0",
        "scene_id": "tiny",
        "seed": 1,
        "frame": "world",
        "representation": "analytic_aabb",
        "camera": {"eye_m": [1, -1, 1], "target_m": [0, 0, 0], "up": [0, 0, 1]},
        "workspace_surface": {
            "id": "bench",
            "kind": "table",
            "z_m": 0.0,
            "center_m": [0, 0, 0],
            "size_m": [0.4, 0.3],
            "thickness_m": 0.04,
            "color_hex": "#9A7B4F",
        },
        "drive_train": {
            "id": "drive",
            "motor_id": "a",
            "drive_pulley_id": "a",
            "idler_id": "a",
            "belt_id": "a",
            "clamp_id": "a",
            "carriage_id": "a",
            "shaft_axis": [0, 1, 0],
            "idler_axis": [0, 1, 0],
            "drive_pitch_radius_m": 0.01,
            "idler_radius_m": 0.01,
            "belt_cut_length_m": 1.0,
            "belt_spans_m": [{"id": "s", "start_m": [0, 0, 0], "end_m": [0.1, 0, 0]}],
        },
        "scene_objects": [
            {
                "id": "a",
                "kind": "block",
                "label": "Block",
                "color_hex": "#445566",
                "geometry": {"primitive": "box", "bounding_box_m": [0.05, 0.05, 0.05]},
                "pose": {"position_m": [0.0, 0.0, 0.025]},
                "support": {"kind": "workspace_surface"},
                "display": [
                    {
                        "primitive": "box",
                        "center_m": [0.0, 0.0, 0.025],
                        "size_m": [0.05, 0.05, 0.05],
                        "color_hex": "#445566",
                    }
                ],
            }
        ],
    }
    # Minimal scene without drive-train continuity requirements for rendering only.
    scene.pop("drive_train")
    run_dir = tmp_path / "run"
    render_viewer(
        scene,
        [{"operation_id": "place", "description": "Place", "status": "pass", "objects": ["a"]}],
        run_dir / "viewer",
        review={"run_id": "run-tmp", "acceptance": {"passed_count": 0, "failed_count": 0, "results": []}},
    )
    payload = serve_review_app(run_dir, port=0, open_browser=False, block=False)
    try:
        with urllib.request.urlopen(payload["url"], timeout=2) as response:
            body = response.read().decode("utf-8")
        assert response.status == 200
        assert "Franklin" in body
        assert "verifyPane" in body
    finally:
        import os
        import signal

        try:
            os.kill(payload["pid"], signal.SIGTERM)
        except PermissionError:
            # Some sandboxes disallow signaling the detached child; the port
            # listen check above already proved the server stayed alive.
            pass
