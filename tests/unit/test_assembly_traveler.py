"""Part 7: assembly traveler, work instructions, bring-up tests."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.assembly_traveler import (
    build_assembly_traveler,
    seed_bringup_requirements,
    set_adhesive,
    set_fastener_torque,
    write_traveler_package,
)
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Transform


def test_vacuous_traveler() -> None:
    assembly = Assembly(id="empty", name="empty")
    package = build_assembly_traveler(assembly)
    assert package.applicable is False
    assert package.passed is True
    # Vacuous is not clean: an empty assembly has nothing to travel, and
    # `fab_ready` rests on that only once the contract says so. Written before
    # vacuity blocking existed, this had been red ever since.
    contract = FabReadyContract(
        gates=["traveler_closed"],
        accepted_vacuous_gates=["traveler_closed"],
    )
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is True


def test_chair_traveler_has_work_instructions_and_hash(tmp_path: Path) -> None:
    assembly = build_sample("chair")
    package = build_assembly_traveler(assembly)
    assert package.applicable is True
    assert package.passed is True
    assert package.work_instructions
    assert package.artifact_sha256
    assert any(
        item.status == "missing"
        for step in package.work_instructions
        for item in step.adhesives
    )
    written = write_traveler_package(assembly, tmp_path)
    assert (tmp_path / "traveler.md").exists()
    assert (tmp_path / "traveler.json").exists()
    assert written["package"]["artifact_sha256"]


def test_declared_torque_and_adhesive() -> None:
    assembly = build_sample("chair")
    fasteners = [
        item.instance_id
        for item in assembly.instances
        if item.part.category == "fastener"
    ]
    assert fasteners
    set_fastener_torque(assembly, fasteners[0], 5.0, source="shop standard")
    set_adhesive(assembly, subject=fasteners[0], product="Loctite 243", step=1)
    package = build_assembly_traveler(assembly)
    torques = [
        item
        for step in package.work_instructions
        for item in step.torque
        if item.instance_id == fasteners[0]
    ]
    assert torques and torques[0].status == "declared" and torques[0].torque_nm == 5.0
    adhesives = [
        item
        for step in package.work_instructions
        for item in step.adhesives
        if item.status == "declared"
    ]
    assert adhesives and adhesives[0].product == "Loctite 243"


def test_known_failure_missing_fastener_in_sequence() -> None:
    assembly = Assembly(id="loose_screw", name="loose screw", free_standing=True)
    assembly.add(
        "base",
        build("panel", width_m=0.1, depth_m=0.1, thickness_m=0.01, material="6061-T6 aluminium"),
        world_transform=Transform(position_m=(0.0, 0.0, 0.005)),
    )
    assembly.add(
        "screw",
        build("socket_head_screw", size="M5", length_m=0.012),
        world_transform=Transform(position_m=(0.05, 0.0, 0.02)),
    )
    package = build_assembly_traveler(assembly)
    assert package.passed is False
    assert any(
        cause.startswith("missing_fastener_in_sequence:") for cause in package.causes
    )
    contract = FabReadyContract(gates=["traveler_closed"])
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False


def test_known_failure_skipped_mate_via_traveler_skips() -> None:
    assembly = build_sample("chair")
    assembly.parameter_records["traveler_skips"] = ["seat->leg_fl"]
    package = build_assembly_traveler(assembly)
    assert package.passed is False
    assert any(cause.startswith("skipped_mate:") for cause in package.causes)


def test_known_failure_limit_switch_calibration_unevaluated() -> None:
    assembly = build_sample("linear-axis")
    package = build_assembly_traveler(assembly)
    limit_tests = [
        test for test in package.bring_up_tests if test.kind == "limit_switch_trip"
    ]
    assert limit_tests
    assert all(test.status == "unevaluated" for test in limit_tests)
    assert all(not test.passed for test in limit_tests)
    # Sequence may still pass; bring-up blocks only when contracted.
    soft = build_assembly_traveler(assembly, require_bringup_pass=False)
    hard = build_assembly_traveler(assembly, require_bringup_pass=True)
    assert any(t.status == "unevaluated" for t in soft.bring_up_tests)
    assert hard.passed is False
    assert any(cause.startswith("bringup_unevaluated:") for cause in hard.causes)


def test_seed_bringup_requirements() -> None:
    assembly = build_sample("chair")
    checklist = seed_bringup_requirements(assembly)
    assert checklist
    assert any(item["kind"] == "fastener_access" for item in checklist)


def test_production_module_forbids_morphology_branding() -> None:
    text = Path(
        "src/physical_agent/hardware/assembly_traveler.py"
    ).read_text(encoding="utf-8").lower()
    assert "humanoid" not in text
    assert "biped" not in text
    assert "dextra" not in text


def test_known_failure_free_standing_bringup_without_hold() -> None:
    from tests.fixtures.fab_scale import build_fab_scale_fixture

    assembly, _ = build_fab_scale_fixture(
        limb_count=2, segments_per_limb=1, with_drives=False, with_electrical=False
    )
    assert assembly.free_standing is True
    assembly.parameter_records.pop("free_base_hold", None)
    contract = FabReadyContract(
        gates=["traveler_closed"],
        require_bringup_pass=False,  # auto-hardens for free_standing
    )
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False
    assert any(
        cause.startswith("bringup_unevaluated:bringup_free_base_hold")
        or cause.startswith("bringup_fail:bringup_free_base_hold")
        for cause in fab.causes
    )


def test_chair_traveler_still_soft_without_machine_scope() -> None:
    assembly = build_sample("chair")
    # Chairs are free_standing furniture without movable joints / drives.
    from physical_agent.hardware.joint_packaging import list_movable_joints

    assert list_movable_joints(assembly) == []
    contract = FabReadyContract(gates=["traveler_closed"])
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is True
    assert fab.gates[0].evidence.get("machine_scope") is False
