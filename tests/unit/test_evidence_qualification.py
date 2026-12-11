"""Evidence ledger + shop_articulated_v1 qualification."""

from __future__ import annotations

from pathlib import Path

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.evidence import (
    EvidenceRecord,
    attach_evidence,
    evaluate_qualification,
    list_evidence,
    set_qualification_profile,
    set_structural_fea,
    shop_articulated_profile,
)
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.release_bundle import evaluate_release
from physical_agent.hardware.robotics import Drive, set_drives
from physical_agent.hardware.solids import Transform
from physical_agent.hardware.structural import evaluate_structural_honesty


def _driven_boom() -> Assembly:
    assembly = Assembly(id="ev", name="evidence fixture", free_standing=True)
    assembly.add(
        "base",
        build(
            "panel",
            width_m=0.2,
            depth_m=0.2,
            thickness_m=0.012,
            material="6061-T6 aluminium",
            part_id="base",
        ),
        world_transform=Transform(position_m=(0.0, 0.0, 0.006)),
    )
    assembly.add("post", build("tslot_extrusion", length_m=0.2, profile="2020"))
    assembly.mate("post", "end_a", "base", "top")
    assembly.add("motor", build("stepper_motor"))
    assembly.mate("motor", "mount", "post", "end_b")
    set_drives(
        assembly,
        [
            Drive(
                joint="motor",
                motor="motor",
                continuous_torque_nm=None,
                continuous_torque_status="missing",
            )
        ],
    )
    return assembly


def test_attach_measured_continuous_requires_hash() -> None:
    with pytest.raises(ValueError, match="content_sha256"):
        EvidenceRecord(
            id="c1",
            kind="continuous_torque",
            status="measured",
            subject="motor",
            value=0.2,
        )


def test_known_failure_stall_cannot_attach_as_continuous() -> None:
    with pytest.raises(ValueError, match="stall/holding/peak"):
        EvidenceRecord(
            id="bad",
            kind="continuous_torque",
            status="manufacturer",
            subject="motor",
            value=0.5,
            content_sha256="abc",
            note="stall torque from datasheet",
        )


def test_known_failure_external_fea_without_hash_rejected() -> None:
    assembly = _driven_boom()
    with pytest.raises(ValueError, match="content_sha256"):
        set_structural_fea(assembly, content_sha256="", passed=True)


def test_attach_continuous_covers_evidence_status_gate() -> None:
    assembly = _driven_boom()
    attach_evidence(
        assembly,
        {
            "id": "continuous:motor",
            "kind": "continuous_torque",
            "status": "manufacturer",
            "subject": "motor",
            "value": 0.18,
            "unit": "N·m",
            "content_sha256": "a" * 64,
            "gates": ["evidence_status"],
            "source": "datasheet continuous",
        },
    )
    fab = evaluate_fabrication_readiness(
        assembly, contract=FabReadyContract(gates=["evidence_status"])
    )
    assert fab.gates[0].passed is True
    assert "motor" in (fab.gates[0].evidence.get("ledger_covered_joints") or [])


def test_set_structural_fea_closes_honesty_external_path() -> None:
    assembly = _driven_boom()
    set_structural_fea(
        assembly,
        content_sha256="b" * 64,
        passed=True,
        applied_load_kg=30.0,
        detail="lab FEA report",
    )
    report = evaluate_structural_honesty(assembly)
    assert report.capability_status == "external_fea"
    assert report.passed is True
    assert list_evidence(assembly)


def test_known_failure_qualification_with_only_stall_demand() -> None:
    assembly = _driven_boom()
    set_qualification_profile(assembly, shop_articulated_profile())
    # Duty demand alone does not invent continuous capacity.
    from physical_agent.hardware.mechanism_duty import apply_duty_load_case

    apply_duty_load_case(assembly, {"activity": "walking", "body_mass_kg": 5.0})
    qual = evaluate_qualification(assembly)
    assert qual["ok"] is False
    assert any("continuous_torque_missing" in c for c in qual["causes"])
    bundle = evaluate_release(assembly)
    assert bundle.released is False
    assert any("qualification:" in c for c in bundle.causes)


def test_qualification_passes_with_continuous_and_fea() -> None:
    assembly = _driven_boom()
    attach_evidence(
        assembly,
        {
            "id": "continuous:motor",
            "kind": "continuous_torque",
            "status": "manufacturer",
            "subject": "motor",
            "value": 0.2,
            "content_sha256": "c" * 64,
            "source": "manufacturer continuous rating",
        },
    )
    set_structural_fea(
        assembly, content_sha256="d" * 64, passed=True, applied_load_kg=20.0
    )
    set_qualification_profile(assembly, "shop_articulated_v1")
    qual = evaluate_qualification(assembly)
    assert qual["ok"] is True
    assert qual["profile_id"] == "shop_articulated_v1"
    assert qual["physical_validation"] is False


def test_session_evidence_tools(tmp_path: Path) -> None:
    from physical_agent.hardware.design_session import DesignSession

    session = DesignSession("ev1", tmp_path)
    session.editor.replace_assembly(_driven_boom())
    attached = session.attach_evidence(
        {
            "id": "continuous:motor",
            "kind": "continuous_torque",
            "status": "measured",
            "subject": "motor",
            "value": 0.15,
            "content_sha256": "e" * 64,
            "source": "dyno continuous",
        }
    )
    assert attached["ok"] is True
    listed = session.list_evidence()
    assert listed["count"] == 1
    fea = session.set_structural_fea(content_sha256="f" * 64, passed=True)
    assert fea["ok"] is True
    profile = session.set_qualification_profile("shop_articulated_v1")
    assert profile["ok"] is True
    qual = session.check_qualification()
    assert qual["ok"] is True


def test_production_module_forbids_morphology_branding() -> None:
    text = Path("src/physical_agent/hardware/evidence.py").read_text().lower()
    for word in ("humanoid", "biped", "anthropometr", "pelvis", "femur"):
        assert word not in text
