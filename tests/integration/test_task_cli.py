from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("mujoco")

from physical_agent.cli import run_cli
from physical_agent.task.fixtures import FIXTURES

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("fixture_name", sorted(FIXTURES))
def test_each_fixture_reaches_its_declared_outcome(
    fixture_name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / fixture_name
    code = run_cli(
        ["run-task", "--fixture", fixture_name, "--output", str(output)]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["status"] == "pass"
    assert payload["session"]["status"] == FIXTURES[fixture_name].expected_status

    expected_code = FIXTURES[fixture_name].expected_failure_code
    if expected_code is not None:
        assert payload["session"]["attempts"][0]["failure_code"] == expected_code


def test_session_directory_is_self_contained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "session"
    run_cli(["run-task", "--fixture", "blocked-grasp", "--output", str(output)])
    capsys.readouterr()

    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "recovered"
    assert manifest["backend"]["backend"] == "mujoco"
    assert manifest["human_review_status"] == "required"

    # Both attempts are persisted in full and independently replayable.
    for relative in manifest["files"]:
        assert (output / relative).is_file()
    trace = json.loads((output / "attempt-0" / "trace.json").read_text())
    assert trace["backend"]["mjcf_sha256"]
    assert trace["initial_observation"]["bodies"]["block"]["pose"]["position_m"]
    assert trace["operations"][0]["failure_code"] == "grasp_blocked_by_collision"


def test_capabilities_command_lists_the_typed_tool_surface(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_cli(["capabilities"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    names = {item["name"] for item in payload["tools"]}
    assert names == {"move_tcp", "set_gripper", "grasp_block", "place_block"}
    assert {item["name"] for item in payload["fixtures"]} == set(FIXTURES)


def test_unknown_fixture_is_a_structured_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_cli(["run-task", "--fixture", "does-not-exist"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 2
    assert payload["status"] == "error"
    assert payload["human_review_status"] == "required"


def test_parts_list_command_reports_unsourced_lines(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = run_cli(["parts-list"])
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["line_count"] >= 25
    assert payload["unsourced_count"] == payload["line_count"]
    assert payload["total_cost"] is None
    assert payload["total_cost_status"] == "missing"
    assert payload["human_review_status"] == "required"


def test_parts_list_writes_markdown(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "bom.md"
    run_cli(["parts-list", "--format", "markdown", "--output", str(target)])
    capsys.readouterr()

    text = target.read_text()
    assert text.startswith("# franklin_gantry_v1")
    assert "No vendor, price, or availability is asserted" in text
    assert "| Qty | Unit | Part |" in text
