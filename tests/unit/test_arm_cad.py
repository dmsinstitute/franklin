from __future__ import annotations

import importlib.util
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from physical_agent.adapters import arm_cad
from physical_agent.adapters.arm_cad import (
    ArmCadUnavailable,
    arm_part_specs,
    generate_parametric_arm_package,
    verify_arm_package_manifest,
)
from physical_agent.agent import DesignGoal, run_planar_arm_design_session

ROOT = Path(__file__).resolve().parents[2]


def accepted_design():
    goal = DesignGoal.model_validate(
        json.loads((ROOT / "benchmarks/planar_arm/goal.json").read_text(encoding="utf-8"))
    )
    session, _ = run_planar_arm_design_session(goal)
    assert session.latest is not None and session.latest.passed
    return goal, session.latest.proposal


def test_arm_part_spec_is_complete_unique_and_in_si() -> None:
    goal, proposal = accepted_design()
    parts = arm_part_specs(goal, proposal)
    assert len(parts) == 22
    assert len({part.part_id for part in parts}) == len(parts)
    assert {part.role for part in parts} >= {
        "base", "structural_link", "end_effector", "actuator",
        "transmission", "bearing", "shaft", "fastener", "contact_pad",
    }
    assert all(part.collision["status"] == "estimated" for part in parts)
    assert all(len(part.transform.translation_m) == 3 for part in parts)


def test_missing_cadquery_is_explicit_but_robot_models_remain_valid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    goal, proposal = accepted_design()

    def unavailable():
        raise ArmCadUnavailable("known missing kernel fixture")

    monkeypatch.setattr(arm_cad, "_cadquery", unavailable)
    package = generate_parametric_arm_package(goal, proposal, tmp_path)
    assert package["geometry"] == {
        "status": "missing", "backend": "cadquery", "reason": "known missing kernel fixture"
    }
    assert package["package_validation"]["passed"] is True
    assert package["engineering_status"]["motor_sizing"] == "missing"
    ET.parse(tmp_path / "planar_arm.urdf")
    ET.parse(tmp_path / "planar_arm.mjcf.xml")
    dynamics = package["robot_models"]["dynamics_validation"]
    assert dynamics["status"] in {"pass", "missing"}
    if dynamics["status"] == "pass":
        assert dynamics.get("compile_only") is False
        assert dynamics["simulation_steps"] > 0
        assert "settled" in dynamics
        assert dynamics["backend"] == "mujoco"
    with pytest.raises(ArmCadUnavailable):
        generate_parametric_arm_package(goal, proposal, tmp_path / "required", require_cadquery=True)


def test_known_failure_fixture_is_rejected() -> None:
    payload = json.loads(
        (ROOT / "benchmarks/planar_arm/invalid_cad_package.json").read_text(encoding="utf-8")
    )
    report = verify_arm_package_manifest(payload)
    assert report["passed"] is False
    assert {item["code"] for item in report["findings"]} >= {
        "invalid_unit_boundary",
        "duplicate_part_id",
        "generated_geometry_missing_exchange_artifact",
        "unsupported_motor_sizing_claim",
    }


@pytest.mark.skipif(importlib.util.find_spec("cadquery") is None, reason="optional CadQuery unavailable")
def test_cadquery_exports_real_step_meshes_and_hashed_assembly(tmp_path: Path) -> None:
    goal, proposal = accepted_design()
    package = generate_parametric_arm_package(goal, proposal, tmp_path, require_cadquery=True)
    assert package["geometry"]["status"] == "generated"
    assert package["package_validation"]["passed"] is True
    assert len(package["part_artifacts"]) == 22
    step = tmp_path / "planar_arm_assembly.step"
    stl = tmp_path / "planar_arm_assembly.stl"
    assert step.read_text(encoding="ascii", errors="ignore").startswith("ISO-10303-21;")
    assert step.stat().st_size > 100_000
    assert stl.stat().st_size > 100_000
    artifacts = {item["kind"]: item for item in package["artifacts"]}
    assert len(artifacts["assembly_step"]["sha256"]) == 64
    assert artifacts["assembly_stl"]["source_unit"] == "mm"
    dynamics = package["robot_models"]["dynamics_validation"]
    assert dynamics["status"] in {"pass", "missing"}
    if dynamics["status"] == "pass":
        assert dynamics["simulation_steps"] > 0
