from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from physical_agent.adapters.kinematics import (
    check_drive_train_continuity,
    check_envelope_completeness,
    check_render_containment,
    check_support_grounding,
    verify_scene_kinematics,
)
from physical_agent.viewer import render_viewer

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def viewer_scene() -> dict:
    return json.loads(
        (REPOSITORY_ROOT / "benchmarks/printer_axis/viewer_scene.json").read_text(
            encoding="utf-8"
        )
    )


def test_benchmark_viewer_scene_passes_kinematics(viewer_scene: dict) -> None:
    report = verify_scene_kinematics(viewer_scene)
    assert report["passed"] is True
    assert set(report["checks"]) == {
        "envelope_completeness",
        "support_grounding",
        "drive_train_continuity",
        "render_containment",
    }


def test_missing_workspace_surface_fails_support(viewer_scene: dict) -> None:
    broken = copy.deepcopy(viewer_scene)
    del broken["workspace_surface"]
    report = check_support_grounding(broken)
    assert report.passed is False
    assert report.findings[0].code == "missing_workspace_surface"


def test_floating_controller_fails_support(viewer_scene: dict) -> None:
    broken = copy.deepcopy(viewer_scene)
    controller = next(
        item
        for item in broken["scene_objects"]
        if item["id"] == "controller_btt_skr_mini_e3_v3"
    )
    controller["pose"]["position_m"][2] = 0.08
    report = check_support_grounding(broken)
    assert report.passed is False
    assert any(
        item.subject == "controller_btt_skr_mini_e3_v3" and item.status == "fail"
        for item in report.findings
    )


def test_oversized_pulley_span_fails_belt_length(viewer_scene: dict) -> None:
    broken = copy.deepcopy(viewer_scene)
    idler = next(
        item
        for item in broken["scene_objects"]
        if item["id"] == "idler_pulley_openbuilds_smooth"
    )
    idler["pose"]["position_m"][0] = 0.55
    for span in broken["drive_train"]["belt_spans_m"]:
        span["end_m"][0] = 0.55
    report = check_drive_train_continuity(broken)
    assert report.passed is False
    assert any(item.code == "belt_length_margin" and item.status == "fail" for item in report.findings)


def test_display_outside_aabb_fails_containment(viewer_scene: dict) -> None:
    broken = copy.deepcopy(viewer_scene)
    motor = next(
        item
        for item in broken["scene_objects"]
        if item["id"] == "stepper_motor_17hs19_2004s1"
    )
    motor["display"][0]["size_m"] = [0.2, 0.2, 0.2]
    report = check_render_containment(broken)
    assert report.passed is False
    assert any(item.code == "display_outside_envelope" for item in report.findings)


def test_envelope_completeness_rejects_empty_kind(viewer_scene: dict) -> None:
    broken = copy.deepcopy(viewer_scene)
    broken["scene_objects"][0]["kind"] = ""
    report = check_envelope_completeness(broken)
    assert report.passed is False


def test_solid_viewer_embeds_workbench_and_camera(
    viewer_scene: dict, tmp_path: Path
) -> None:
    trace = [
        {
            "operation_id": "place_frame",
            "description": "Place the frame on the bench",
            "status": "pass",
            "objects": ["frame_extrusion_hfs5_2020_400"],
            "checks": ["support_grounding"],
        }
    ]
    output = render_viewer(viewer_scene, trace, tmp_path / "viewer")
    html = (output / "viewer.html").read_text(encoding="utf-8")
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["renderer"] == "native_webgl_review_app_v2"
    assert manifest["workbench"] is True
    assert manifest["app_shell"] is True
    assert "https://" not in html
    assert "workspace_surface" in html
    assert "uHighlight" in html
    assert "Explode" in html
    assert 'id="app"' in html
    assert "verifyPane" in html
    assert "overflow: hidden" in html
    assert str(viewer_scene["camera"]["eye_m"][0]) in html


def test_review_embeds_acceptance_without_overflow(
    viewer_scene: dict, tmp_path: Path
) -> None:
    trace = [
        {
            "operation_id": "place_frame",
            "description": "Place the frame on the bench",
            "status": "pass",
            "objects": ["frame_extrusion_hfs5_2020_400"],
            "checks": ["support_grounding"],
        }
    ]
    output = render_viewer(
        viewer_scene,
        trace,
        tmp_path / "viewer",
        review={
            "run_id": "run-test",
            "acceptance": {
                "passed_count": 1,
                "failed_count": 0,
                "results": [
                    {
                        "criterion_id": "scene_support_grounding",
                        "status": "pass",
                        "detail": "all supports grounded",
                    }
                ],
            },
        },
    )
    html = (output / "viewer.html").read_text(encoding="utf-8")
    assert "run-test" in html
    assert "scene_support_grounding" in html
    assert "text-overflow: ellipsis" in html
    assert "panel-body" in html
