from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_pa(workspace: Path, *arguments: str) -> tuple[subprocess.CompletedProcess[str], dict]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(PROJECT_ROOT / "src")
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "physical_agent",
            "--workspace",
            str(workspace),
            *arguments,
        ],
        cwd=workspace,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    return completed, json.loads(completed.stdout)


def test_subprocess_one_shot_and_render_view(benchmark_workspace: Path) -> None:
    completed, payload = _run_pa(
        benchmark_workspace,
        "benchmark",
        "benchmarks/printer_axis/scenario.json",
        "--episodes",
        "8",
        "--format",
        "internal",
        "--mode",
        "repair",
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert payload["status"] == "pass"
    assert payload["initial_failure_code"] == "inaccessible_fastener"
    assert payload["viewer"]["adapter"] == "analytic_aabb"
    assert payload["build_package"]["human_review_status"] == "required"

    view_completed, view_payload = _run_pa(
        benchmark_workspace,
        "render-view",
        f"runs/{payload['run_id']}",
    )
    assert view_completed.returncode == 0, view_completed.stdout + view_completed.stderr
    assert view_payload["status"] == "pass"
    assert view_payload["offline"] is True
    assert (benchmark_workspace / view_payload["viewer_path"]).is_file()


def test_subprocess_errors_are_structured_json(benchmark_workspace: Path) -> None:
    completed, payload = _run_pa(
        benchmark_workspace,
        "validate-component",
        "components/printer_axis/does-not-exist.json",
    )
    assert completed.returncode == 2
    assert payload["status"] == "error"
    assert payload["error_type"] == "WorkflowError"
    assert payload["human_review_status"] == "required"
