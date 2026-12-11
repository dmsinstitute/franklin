"""The general engineering episode is a real compiler/verifier loop."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.engineering_harness import (
    load_engineering_episode,
    resume_engineering_episode,
    run_engineering_episode,
)


def _source(*, acceleration: float | None = 2.0) -> dict:
    drive_policy = {"require_grounded_components": False}
    if acceleration is not None:
        drive_policy["default_acceleration_rad_s2"] = acceleration
    return {
        "id": "generic_episode_source",
        "name": "Generic episode source",
        "architecture_intent": {
            "id": "one_chain",
            "name": "One chain",
            "root_transform": {
                "position_m": [0.0, 0.0, 0.0],
                "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
            },
            "free_standing": False,
            "root": {
                "id": "root",
                "span_m": [0.10, 0.0, 0.0],
                "section": {"method": "explicit", "section_m": [0.04, 0.04]},
            },
            "chains": [
                {
                    "id": "arm",
                    "parent": "root",
                    "parent_attachment_m": [0.10, 0.0, 0.0],
                    "end_offset_m": [0.20, 0.0, 0.0],
                    "joints": [
                        {
                            "kind": "revolute",
                            "axis_in_parent": [0.0, 0.0, 1.0],
                            "limits": [-1.0, 1.0],
                        }
                    ],
                    "section": {"method": "explicit", "section_m": [0.03, 0.03]},
                }
            ],
        },
        "drive_policy": drive_policy,
        "maximum_iterations": 2,
        "require_packaging_pass": False,
    }


def test_episode_compiles_and_runs_the_real_simulator(tmp_path: Path) -> None:
    report = run_engineering_episode(
        contract={
            "id": "generic_sim_episode",
            "name": "Generic simulator episode",
            "requirements": [
                {"id": "one_dof", "kind": "dof_count_min", "value": 1}
            ],
            "candidates": [{"id": "baseline", "source": _source()}],
            "checks": [
                {"id": "compile", "kind": "compile"},
                {"id": "requirements", "kind": "requirements"},
                {
                    "id": "mujoco",
                    "kind": "simulate",
                    "required": False,
                    "options": {"duration_s": 0.2},
                },
            ],
        },
        workspace=tmp_path,
        save_transcript=False,
    )

    assert report["status"] == "passed"
    assert report["ok"] is True
    candidate = report["candidate_reports"][0]
    assert candidate["compile"]["passed"] is True
    simulation = next(item for item in candidate["checks"] if item["id"] == "mujoco")
    assert simulation["evaluated"] is True
    assert "ok" in simulation["result"]
    assert simulation["physical_validation"] is False
    loaded = load_engineering_episode(report["artifact_path"])
    assert loaded["episode_id"] == report["episode_id"]
    assert loaded["artifact_sha256"] == report["artifact_sha256"]


def test_failed_candidate_is_traced_and_explicit_revision_can_resume(tmp_path: Path) -> None:
    first = run_engineering_episode(
        contract={
            "id": "revision_episode",
            "name": "Revision episode",
            "candidates": [
                {
                    "id": "missing_load_input",
                    "source": _source(acceleration=None),
                }
            ],
            "checks": [{"id": "compile", "kind": "compile"}],
        },
        workspace=tmp_path,
        save_transcript=False,
    )
    assert first["status"] == "blocked"
    failed = first["candidate_reports"][0]
    assert failed["failure_trace"]
    assert "drive_selection" in failed["failure_trace"][0]["causes"][0]

    revised = resume_engineering_episode(
        first["artifact_path"],
        additional_candidates=[
            {
                "id": "grounded_revision",
                "revision_of": "missing_load_input",
                "source": _source(acceleration=2.0),
            }
        ],
        workspace=tmp_path,
        save_transcript=False,
    )
    assert revised["status"] == "passed"
    assert revised["selected_candidate_id"] == "grounded_revision"
    assert revised["prior_episode_id"] == first["episode_id"]
    assert any(
        event.get("revision_of") == "missing_load_input"
        for event in revised["events"]
        if event["kind"] == "candidate_proposed"
    )
