from __future__ import annotations

import json
from pathlib import Path

from physical_agent.adapters.planar_arm import verify_planar_arm_proposal
from physical_agent.agent import (
    DesignGoal,
    propose_planar_arm,
    run_planar_arm_design_session,
)
from physical_agent.cli import build_parser, run_cli

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_planar_arm_design_loop_revises_until_reachable() -> None:
    goal = DesignGoal.model_validate(
        json.loads(
            (REPOSITORY_ROOT / "benchmarks/planar_arm/goal.json").read_text(encoding="utf-8")
        )
    )
    session, scenes = run_planar_arm_design_session(goal)
    assert session.status == "verified"
    assert len(session.revisions) >= 2
    assert session.revisions[0].passed is False
    assert session.revisions[-1].passed is True
    assert session.latest is not None
    assert session.latest.proposal.parameters.l1_m > goal.initial_link_lengths_m[0]
    assert len(scenes) == len(session.revisions)
    assert scenes[-1]["scene_objects"]
    assert scenes[-1]["visualization"]["fidelity"] == "estimated"
    assert scenes[-1]["visualization"]["profile"] == "mechanical_concept_v2"


def test_initial_short_arm_fails_reach_verifier() -> None:
    goal = DesignGoal.model_validate(
        json.loads(
            (REPOSITORY_ROOT / "benchmarks/planar_arm/goal.json").read_text(encoding="utf-8")
        )
    )
    proposal = propose_planar_arm(goal)
    report = verify_planar_arm_proposal(goal, proposal)
    assert report["passed"] is False
    assert any(item["code"] == "target_unreachable" for item in report["findings"])


def test_cli_design_command_runs_session(tmp_path: Path, capsys) -> None:
    import shutil

    for directory in ("benchmarks", "configs"):
        shutil.copytree(REPOSITORY_ROOT / directory, tmp_path / directory)
    code = run_cli(
        [
            "--workspace",
            str(tmp_path),
            "design",
            "benchmarks/planar_arm/goal.json",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["status"] == "pass"
    assert payload["session_status"] == "verified"
    assert payload["revision_count"] >= 2
    viewer = tmp_path / payload["viewer_path"]
    assert viewer.is_file()
    html = viewer.read_text(encoding="utf-8")
    assert "Franklin" in html
    assert "Franklin PIDE" in html or "physical program" in html.lower()
    package = json.loads((tmp_path / payload["cad_package_path"]).read_text(encoding="utf-8"))
    assert package["package_validation"]["passed"] is True
    assert package["geometry"]["status"] in {"generated", "missing"}
    assert (tmp_path / "runs" / payload["run_id"] / "cad" / "robot" / "planar_arm.urdf").is_file()
    session = json.loads((tmp_path / payload["session_path"]).read_text(encoding="utf-8"))
    assert session["revisions"][0]["passed"] is False
    assert session["revisions"][-1]["passed"] is True


def test_parser_includes_design_command() -> None:
    assert "design" in build_parser().format_help()
