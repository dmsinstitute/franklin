from __future__ import annotations

from pathlib import Path

from physical_agent.core import load_acceptance_criteria

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _readme_commands() -> list[str]:
    readme = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
    return [
        line.strip()
        for line in readme.splitlines()
        if line.strip().startswith("pa ")
    ]


def test_readme_documents_existing_json_inputs_and_render_view() -> None:
    commands = _readme_commands()
    assert "pa validate-component components/printer_axis/linear_rail.json" in commands
    assert "pa build-scene benchmarks/printer_axis/scenario.json" in commands
    assert "pa plan benchmarks/printer_axis/scenario.json" in commands
    assert "pa render-view runs/<run_id>" in commands
    assert "pa review runs/<run_id>" in commands
    assert "pa benchmark benchmarks/printer_axis/scenario.json --episodes 12" in commands
    assert "pa render-tutorial runs/<run_id> --mode beginner" in commands

    for path in (
        "components/printer_axis/linear_rail.json",
        "benchmarks/printer_axis/scenario.json",
        "benchmarks/printer_axis/goal.json",
    ):
        assert (REPOSITORY_ROOT / path).is_file()

    readme = (REPOSITORY_ROOT / "README.md").read_text(encoding="utf-8")
    assert "components/linear_rail.yaml" not in readme
    assert "scenario.yaml" not in readme
    assert "goal.yaml" not in readme
    assert "viewer/viewer.html" in readme


def test_makefile_benchmark_uses_scenario_json() -> None:
    makefile = (REPOSITORY_ROOT / "Makefile").read_text(encoding="utf-8")
    assert "benchmarks/printer_axis/scenario.json" in makefile
    assert "scenario.yaml" not in makefile


def test_acceptance_criteria_include_kinematics_and_load() -> None:
    criteria = load_acceptance_criteria(
        REPOSITORY_ROOT / "benchmarks/printer_axis/acceptance_criteria.json"
    )
    ids = {item.id for item in criteria.criteria}
    assert {
        "scene_envelope_completeness",
        "scene_support_grounding",
        "scene_drive_train_continuity",
        "scene_render_containment",
    }.issubset(ids)
    for item in criteria.criteria:
        if item.id.startswith("scene_"):
            assert item.verifier == "analytic_scene_kinematics"
            assert item.threshold is True
            assert item.scope_scene == "benchmarks/printer_axis/viewer_scene.json"
