from __future__ import annotations

import json
import shutil
from pathlib import Path

from physical_agent.cli import build_parser, run_cli

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _workspace(tmp_path: Path) -> Path:
    for directory in ("benchmarks", "components", "tools", "robots", "configs"):
        shutil.copytree(PROJECT_ROOT / directory, tmp_path / directory)
    return tmp_path


def test_parser_exposes_all_required_commands() -> None:
    help_text = build_parser().format_help()
    for command in (
        "validate-component",
        "build-scene",
        "plan",
        "verify",
        "simulate",
        "export-dataset",
        "render-tutorial",
        "render-view",
        "review",
        "discover",
        "rcd",
        "design",
        "studio",
        "export-build-package",
        "report",
        "benchmark",
        "sim-episode",
    ):
        assert command in help_text


def test_incompatible_component_returns_structured_failure(
    tmp_path: Path, capsys
) -> None:
    workspace = _workspace(tmp_path)
    code = run_cli(
        [
            "--workspace",
            str(workspace),
            "validate-component",
            "components/printer_axis/variants/motor_bracket_incompatible_nema23.json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 2
    assert payload["status"] == "fail"
    assert payload["expected_rejection_observed"] is True
    assert payload["validations"][-1]["code"] == "incompatible_bolt_pattern"


def test_cli_rejects_output_outside_allowlist(tmp_path: Path, capsys) -> None:
    workspace = _workspace(tmp_path)
    code = run_cli(
        [
            "--workspace",
            str(workspace),
            "validate-component",
            "components/printer_axis/linear_rail.json",
            "--output",
            str(tmp_path.parent / "escaped-report.json"),
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 2
    assert payload["status"] == "error"
    assert payload["error_type"] == "SafetyViolation"


def test_cli_runs_the_typed_simulation_episode(capsys) -> None:
    code = run_cli(["sim-episode", "--fixture", "nominal"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["status"] == "pass"
    assert payload["episode"]["schema_id"] == "franklin.simulation_episode.v1"
    assert payload["episode"]["simulation_trace"]["backend"] == "mujoco"
