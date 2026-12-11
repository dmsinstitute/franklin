"""Part 9: sim ↔ fab release bundle — honest ship decision."""

from __future__ import annotations

from pathlib import Path

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    set_fab_ready_contract,
)
from physical_agent.hardware.release_bundle import (
    ReleaseContract,
    emit_release_bundle,
    evaluate_release,
    write_release_bundle,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Transform
from physical_agent.hardware.structural import set_structural_load


def test_release_refuses_without_hold_on_free_standing() -> None:
    assembly = build_sample("chair")
    assert assembly.free_standing is True
    contract = ReleaseContract(
        require_hold=True,
        require_contact_schedule=False,
        require_collision=True,
        require_electrical=False,
        require_continuous_evaluated=False,
        require_structural_evaluated=False,
        fab_contract=FabReadyContract(gates=["packaging_closed", "harness_closed"]),
    )
    bundle = evaluate_release(assembly, contract=contract)
    assert bundle.released is False
    assert bundle.refused is True
    assert bundle.physical_validation is False
    assert bundle.hil_status == "missing"
    assert any(item.id == "hold" and item.status == "unevaluated" for item in bundle.checklist)
    assert any(cause.startswith("hold:") for cause in bundle.causes)
    assert bundle.provenance.design_sha256
    assert bundle.artifact_sha256


def test_release_passes_hold_when_evidence_stamped() -> None:
    assembly = build_sample("chair")
    assembly.parameter_records["free_base_hold"] = {
        "passed": True,
        "artifact_sha256": "a" * 64,
        "source": "test",
    }
    contract = ReleaseContract(
        require_hold=True,
        require_contact_schedule=False,
        require_collision=True,
        require_electrical=False,
        require_continuous_evaluated=False,
        require_structural_evaluated=False,
        fab_contract=FabReadyContract(gates=["packaging_closed", "harness_closed"]),
    )
    bundle = evaluate_release(assembly, contract=contract)
    hold = next(item for item in bundle.checklist if item.id == "hold")
    assert hold.status == "pass"
    collision = next(item for item in bundle.checklist if item.id == "collision")
    assert collision.status in {"pass", "fail"}  # evaluated, not skipped
    assert bundle.physical_validation is False


def test_known_failure_ship_with_continuous_unevaluated() -> None:
    """Ship attempted while continuous evidence is still missing → refuse."""

    from physical_agent.hardware.robotics import Drive, set_drives

    assembly = build_sample("chair")
    assembly.parameter_records["free_base_hold"] = {
        "passed": True,
        "artifact_sha256": "b" * 64,
    }
    set_drives(
        assembly,
        [
            Drive(
                joint="leg_front_left",
                motor="virtual",
                rated_torque_nm=1.0,
                continuous_torque_nm=None,
                continuous_torque_status="missing",
            )
        ],
    )
    fab = FabReadyContract(
        gates=["evidence_status", "packaging_closed", "harness_closed"],
        require_continuous_evidence=False,
    )
    set_fab_ready_contract(assembly, fab)
    contract = ReleaseContract(
        require_hold=True,
        require_contact_schedule=False,
        require_collision=False,
        require_electrical=False,
        require_continuous_evaluated=True,
        require_structural_evaluated=False,
        fab_contract=fab,
    )
    bundle = emit_release_bundle(assembly, contract=contract)
    assert bundle.released is False
    continuous = next(
        item for item in bundle.checklist if item.id == "continuous_evidence"
    )
    assert continuous.status == "unevaluated"
    assert any(cause.startswith("continuous_evidence:") for cause in bundle.causes)


def test_known_failure_ship_with_structural_unevaluated() -> None:
    assembly = Assembly(id="post", name="slender post", free_standing=True)
    assembly.add(
        "base",
        build(
            "panel",
            width_m=0.2,
            depth_m=0.2,
            thickness_m=0.012,
            material="6061-T6 aluminium",
            part_id="base_plate",
        ),
        world_transform=Transform(position_m=(0.0, 0.0, 0.006)),
    )
    assembly.add("post", build("tslot_extrusion", length_m=2.5, profile="2020"))
    assembly.mate("post", "end_a", "base", "top")
    set_structural_load(assembly, 30.0, status="declared")
    assembly.parameter_records["free_base_hold"] = {
        "passed": True,
        "artifact_sha256": "c" * 64,
    }
    # Fab gate reports-only; release still demands structural evaluation.
    fab = FabReadyContract(
        gates=["structural_closed", "packaging_closed", "harness_closed"],
        require_structural=False,
    )
    contract = ReleaseContract(
        require_hold=True,
        require_contact_schedule=False,
        require_collision=False,
        require_electrical=False,
        require_continuous_evaluated=False,
        require_structural_evaluated=True,
        fab_contract=fab,
    )
    bundle = evaluate_release(assembly, contract=contract)
    assert bundle.released is False
    structural = next(item for item in bundle.checklist if item.id == "structural")
    assert structural.status == "unevaluated"
    assert any(cause.startswith("structural:") for cause in bundle.causes)


def test_write_release_bundle_refused(tmp_path: Path) -> None:
    assembly = build_sample("chair")
    contract = ReleaseContract(
        require_hold=True,
        require_contact_schedule=False,
        require_collision=False,
        require_electrical=False,
        require_continuous_evaluated=False,
        require_structural_evaluated=False,
        fab_contract=FabReadyContract(gates=["packaging_closed"]),
    )
    result = write_release_bundle(assembly, tmp_path, contract=contract)
    assert result["released"] is False
    assert (tmp_path / "release.json").exists()
    assert (tmp_path / "release.md").exists()
    assert "REFUSED" in (tmp_path / "release.md").read_text(encoding="utf-8")


def test_strict_emit_raises_on_refuse() -> None:
    assembly = build_sample("chair")
    contract = ReleaseContract(
        require_hold=True,
        fab_contract=FabReadyContract(gates=["packaging_closed"]),
        require_continuous_evaluated=False,
        require_structural_evaluated=False,
        require_electrical=False,
        require_collision=False,
    )
    with pytest.raises(RuntimeError, match="release refused"):
        emit_release_bundle(assembly, contract=contract, allow_refuse=False)


def test_production_module_forbids_walk_and_hil_fiction() -> None:
    text = Path(
        "src/physical_agent/hardware/release_bundle.py"
    ).read_text(encoding="utf-8").lower()
    assert "physical_validation" in text
    assert "humanoid" not in text
    assert "biped" not in text
    assert "hil" in text  # listed as missing / not included
