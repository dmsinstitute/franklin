from __future__ import annotations

import json

import pytest

from physical_agent.hardware.system_specification import (
    PartReference,
    PhysicalSystemSpecification,
    compile_system_specification,
    run_system_specification_campaign,
    synthesize_system_specifications,
)
from tests.unit.test_codesign_pipeline import _chain_spec


def _co_design() -> dict:
    return {
        "id": "system_spec_fixture",
        "name": "System specification fixture",
        "functional_morphology": _chain_spec(),
        "drive_policy": {"require_grounded_components": True},
        "maximum_iterations": 1,
        "require_packaging_pass": False,
    }


class _ConfiguredArchitect:
    name = "test_architect"

    def status(self) -> dict:
        return {"provider": self.name, "configured": True, "status": "configured"}

    def complete(self, role: str, prompt: str) -> dict:
        assert role == "SystemsArchitect"
        return {
            "candidates": [
                {
                    "id": "model_candidate",
                    "specification": {
                        "id": "model_spec",
                        "name": "Model specification",
                        "co_design": _co_design(),
                    },
                }
            ]
        }


def test_system_spec_compiles_and_reports_general_closure_gaps() -> None:
    specification = PhysicalSystemSpecification(
        id="fixture",
        name="General fixture",
        co_design=_co_design(),
        requirements=[
            {"id": "payload", "kind": "mass_max", "subject": "assembly", "value": 2.0}
        ],
    )
    assembly, report = compile_system_specification(specification)

    assert assembly is not None
    assert report.compiled is True
    assert report.complete is False
    assert report.outputs["movable_joint_count"] == 2
    assert {item["id"] for item in report.outputs["joint_records"]} == {"digit_a", "digit_b"}
    assert {item.id for item in report.findings} >= {
        "joint_resource_coverage",
        "power_closure",
        "control_safety_closure",
        "calibration_and_hil",
    }
    assert report.physical_validation is False


def test_system_spec_campaign_selects_and_writes_hashed_package(tmp_path) -> None:
    candidate = {
        "id": "candidate_a",
        "specification": {
            "id": "fixture_a",
            "name": "General fixture A",
            "co_design": _co_design(),
        },
    }
    result = run_system_specification_campaign(
        {
            "id": "campaign",
            "name": "General campaign",
            "candidates": [candidate],
        },
        workspace=tmp_path,
    )

    assert result["selected_candidate"] == "candidate_a"
    assert result["complete"] is False
    files = result["package"]["files"]
    assert set(files) >= {
        "specification",
        "report",
        "verification_matrix",
        "assembly",
        "manifest",
    }
    manifest = json.loads(
        (
            tmp_path
            / "runs/system_specifications/campaign-candidate_a/manifest.json"
        ).read_text()
    )
    assert manifest["physical_validation"] is False
    assert manifest["artifact_sha256"]


def test_real_part_identity_cannot_be_invented() -> None:
    with pytest.raises(ValueError, match="real_component"):
        PartReference(id="motor", status="real_component", part_number="unknown")


def test_model_backed_synthesis_returns_typed_provisional_candidates() -> None:
    result = synthesize_system_specifications(
        {"id": "brief", "name": "Brief", "goal": "design a general mechanism"},
        adapter=_ConfiguredArchitect(),
    )

    assert result.status == "model"
    assert result.provider == "test_architect"
    assert [item.id for item in result.candidates] == ["model_candidate"]
    assert result.physical_validation is False
    assert result.response_sha256
