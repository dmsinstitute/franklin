from __future__ import annotations

import json
import zipfile
from pathlib import Path

from physical_agent.core import content_hash, file_hash
from physical_agent.workflow import EngineeringWorkflow


def test_complete_workflow_repairs_and_exports(benchmark_workspace: Path) -> None:
    workflow = EngineeringWorkflow(workspace_root=benchmark_workspace)
    result = workflow.benchmark(
        "benchmarks/printer_axis/scenario.json",
        episodes=8,
        format_name="lerobot",
        tutorial_mode="beginner",
    )

    assert result["status"] == "pass"
    assert result["initial_status"] == "fail"
    assert result["initial_failure_code"] == "inaccessible_fastener"
    assert result["repaired_status"] == "pass"
    assert result["revision_count"] == 1

    run_dir = benchmark_workspace / "runs" / result["run_id"]
    validation = json.loads((run_dir / "validation.json").read_text())
    before = validation["before_after_graph"]["before"]
    after = validation["before_after_graph"]["after"]
    assert before.index("install_safety_cover") < before.index(
        "tighten_rail_cross_pattern"
    )
    assert after.index("tighten_rail_cross_pattern") < after.index(
        "install_safety_cover"
    )
    assert validation["repaired_verification"]["acceptance_test_invoked"] is True
    assert all(
        item["expected_rejection_observed"]
        for item in validation["invalid_fixture_rejections"]
    )

    simulation = json.loads((run_dir / "simulation.json").read_text())
    assert simulation["same_seed_replay_hash_match"] is True
    assert simulation["event_counts"]["shifted_rail"] == 1
    assert simulation["event_counts"]["dropped_fastener"] == 1
    assert simulation["recovery_rate"] == 1.0

    scene = json.loads((run_dir / "scene" / "scene.json").read_text())
    assert scene["adapter"] == "analytic_aabb"
    assert len(scene["objects"]) == 14
    trace = json.loads((run_dir / "trace.json").read_text())
    assert trace[-1]["acceptance_test"] is True

    viewer_manifest = json.loads((run_dir / "viewer" / "manifest.json").read_text())
    viewer_html = (run_dir / "viewer" / "viewer.html").read_text()
    assert viewer_manifest["source_scene_sha256"] == content_hash(scene)
    assert viewer_manifest["source_trace_sha256"] == content_hash(trace)
    assert viewer_manifest["files"]["viewer.html"] == file_hash(
        run_dir / "viewer" / "viewer.html"
    )
    assert viewer_manifest["renderer"] == "native_webgl_review_app_v2"
    assert viewer_manifest["workbench"] is True
    assert viewer_manifest["app_shell"] is True
    assert "https://" not in viewer_html
    assert "http://" not in viewer_html
    assert "<script src=" not in viewer_html
    assert "fetch(" not in viewer_html
    assert "getContext(\"webgl\"" in viewer_html
    assert 'id="app"' in viewer_html
    assert "Franklin" in viewer_html
    assert "workspace_surface" in viewer_html
    assert "uHighlight" in viewer_html
    assert "Explode" in viewer_html
    assert "verifyPane" in viewer_html
    assert "componentSearch" in viewer_html
    assert "scene_kinematics" in json.loads((run_dir / "validation.json").read_text())[
        "repaired_verification"
    ]
    acceptance_ids = {
        item["criterion_id"]
        for item in json.loads((run_dir / "validation.json").read_text())["acceptance"][
            "results"
        ]
    }
    assert {
        "scene_envelope_completeness",
        "scene_support_grounding",
        "scene_drive_train_continuity",
        "scene_render_containment",
    }.issubset(acceptance_ids)
    assert all(
        item["status"] == "pass"
        for item in json.loads((run_dir / "validation.json").read_text())["acceptance"][
            "results"
        ]
        if item["criterion_id"].startswith("scene_")
    )
    dataset_manifest = json.loads(
        (run_dir / "dataset" / "lerobot" / "manifest.json").read_text()
    )
    assert dataset_manifest["episode_count"] == 8
    assert (run_dir / "dataset" / "lerobot" / "lerobot" / "meta" / "info.json").is_file()

    package = result["build_package"]
    archive_path = benchmark_workspace / package["archive_path"]
    assert file_hash(archive_path) == package["archive_sha256"]
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
    assert "contents/bom.json" in names
    assert "contents/scene/scene.json" in names
    assert "contents/procedure.yaml" in names
    assert "contents/trace.json" in names
    assert "contents/validation.json" in names
    assert "contents/dataset/lerobot/manifest.json" in names
    assert "contents/tutorial/beginner/tutorial-beginner.md" in names
    assert "contents/viewer/viewer.html" in names
    assert "manifest.json" in names
