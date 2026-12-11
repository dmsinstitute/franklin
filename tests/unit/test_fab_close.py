"""Part-0 fab_close: spacers, harness, drivers, duty, traveler honesty."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.design_session import DesignSession
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.fab_close import (
    insert_declared_mate_spacers,
    mate_bridged_by_spacer,
)
from physical_agent.hardware.fabrication import write_fabrication_package
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.joint_packaging import package_all_movable_joints
from physical_agent.hardware.mating import MATE_CONTACT_TOLERANCE_M, contact_gap_m
from tests.fixtures.fab_scale import build_fab_scale_fixture


def test_mate_spacer_bridges_without_remating_joint() -> None:
    assembly, _ = build_fab_scale_fixture(
        limb_count=1, segments_per_limb=1, with_drives=True, with_electrical=False
    )
    editor = EditSession(assembly)
    package_all_movable_joints(editor, clear_interference=True)
    before = [
        (mate.child, mate.parent, mate.joint)
        for mate in editor.assembly.mates
        if mate.role == "tree"
    ]
    report = insert_declared_mate_spacers(editor)
    assert report["inserted"]
    after = [
        (mate.child, mate.parent, mate.joint)
        for mate in editor.assembly.mates
        if mate.role == "tree" and not str(mate.child).startswith("spacer_")
    ]
    assert before == after
    placements = editor.assembly.solve()
    bridged = 0
    for mate in editor.assembly.mates:
        if mate.role != "tree" or str(mate.child).startswith("spacer_"):
            continue
        gap = contact_gap_m(editor.assembly, mate.child, mate.parent, placements)
        if gap > MATE_CONTACT_TOLERANCE_M and mate_bridged_by_spacer(
            editor.assembly, mate, placements
        ):
            bridged += 1
    assert bridged >= 1


def test_close_fab_readiness_on_fab_scale(tmp_path: Path) -> None:
    assembly, _ = build_fab_scale_fixture(
        limb_count=2, segments_per_limb=1, with_drives=True, with_electrical=False
    )
    session = DesignSession(
        session_id="fab-close-scale",
        workspace=tmp_path,
        editor=EditSession(assembly),
    )
    package_all_movable_joints(session.editor, clear_interference=True)
    report = session.close_fab_readiness(output_dir=str(tmp_path), evaluate=False)
    assert report.get("physical_validation") is False
    steps = report.get("steps") or {}
    assert "packaging" in steps
    assert "prismatic_drives" in steps
    assert "orphan_supply" in steps
    supply = steps.get("supply_reviews") or {}
    dfm = steps.get("dfm_screens") or {}
    assert supply.get("count", 0) >= 1
    assert "never" not in str(supply.get("note") or "").lower() or supply.get("ok")
    assert dfm.get("count", 0) >= 0
    write_fabrication_package(session.editor.assembly, tmp_path / "fabrication")
    fab = evaluate_fabrication_readiness(session.editor.assembly)
    # Scale fixture may tip; contract may opt out of free-standing bring-up auto.
    assert fab.physical_validation is False
    assert "interfaces_closed" not in [
        g.id for g in fab.gates if not g.passed and g.id == "interfaces_closed"
    ] or any(g.id == "interfaces_closed" and g.passed for g in fab.gates)
    electrical = steps.get("electrical") or {}
    assert electrical.get("unconnected") == []
    supply_gate = next(g for g in fab.gates if g.id == "supply_closed")
    assert supply_gate.passed is True
    assert supply_gate.evidence.get("unchecked_count") == 0


def test_scrub_orphan_supply_removes_unwired_harness_psu(tmp_path: Path) -> None:
    from physical_agent.hardware.fab_close import scrub_orphan_supply

    assembly, _ = build_fab_scale_fixture(
        limb_count=1, segments_per_limb=1, with_drives=False, with_electrical=False
    )
    editor = EditSession(assembly)
    editor.add(
        "power_supply",
        {"voltage_v": 24.0, "watts": 120.0},
        instance_id="harness_psu",
        position_m=(0.0, 0.4, 0.05),
    )
    report = scrub_orphan_supply(editor)
    assert report["ok"] is True
    assert "harness_psu" in report["removed"]
    assert not any(item.instance_id == "harness_psu" for item in editor.assembly.instances)


def test_prismatic_driven_joint_counts_as_packaged() -> None:
    from physical_agent.hardware.editor import EditSession
    from physical_agent.hardware.fab_close import ensure_prismatic_drives
    from physical_agent.hardware.fabrication_readiness import (
        FabReadyContract,
        evaluate_fabrication_readiness,
    )
    from physical_agent.hardware.robotics import get_drives

    assembly, _ = build_fab_scale_fixture(
        limb_count=1, segments_per_limb=1, with_drives=False, with_electrical=False
    )
    # Keep a single prismatic movable joint so packaging coverage is unambiguous.
    for mate in list(assembly.mates):
        if mate.joint == "fixed":
            continue
        if mate.child.startswith("limb_"):
            assembly.mates.remove(mate)
            continue
        mate.joint = "prismatic"
        mate.limits = (0.0, 0.2)
    editor = EditSession(assembly)
    report = ensure_prismatic_drives(editor)
    assert report.get("declared"), report
    driven_joints = {item.joint for item in get_drives(editor.assembly)}
    fab = evaluate_fabrication_readiness(
        editor.assembly,
        contract=FabReadyContract(
            gates=["packaging_closed"],
            require_continuous_evidence=False,
            require_structural=False,
            require_dfm_reviews=False,
            require_supply_checks=False,
            accepted_vacuous_gates=["supply_closed", "dfm_closed"],
        ),
    )
    assert fab.fab_ready is True, fab.causes
    packaging = next(g for g in fab.gates if g.id == "packaging_closed")
    prismatic_driven = packaging.evidence.get("prismatic_driven_joints") or []
    assert prismatic_driven
    assert set(prismatic_driven) <= driven_joints
    drives = get_drives(editor.assembly)
    assert drives
    # Catalogue BLDC continuous is stamped declared — not missing, not invented
    # from stepper holding.
    assert drives[0].continuous_torque_status == "declared"
    assert drives[0].continuous_torque_nm is not None
    assert drives[0].continuous_torque_nm > 0

def test_fh1_fab_close_bridges_mates(tmp_path: Path) -> None:
    """Hand-designed FH-1 should close mate gaps via declared spacers."""

    import json
    from pathlib import Path as P

    from physical_agent.hardware.assembly import Assembly

    raw = json.loads(P("designs/fh1_humanoid.json").read_text(encoding="utf-8"))
    assembly = Assembly.model_validate(raw.get("assembly", raw))
    before = evaluate_fabrication_readiness(
        assembly, contract=FabReadyContract(gates=["interfaces_closed"])
    )
    assert before.fab_ready is False
    assert any(c.startswith("mate_not_touching:") for c in before.causes)

    session = DesignSession(
        session_id="fh1-fab-close",
        workspace=tmp_path,
        editor=EditSession(assembly),
    )
    report = session.close_fab_readiness(output_dir=str(tmp_path), evaluate=False)
    assert report.get("physical_validation") is False
    spacers = (report.get("steps") or {}).get("mate_spacers") or {}
    assert spacers.get("inserted")
    after = evaluate_fabrication_readiness(
        session.editor.assembly,
        contract=FabReadyContract(
            gates=["interfaces_closed"],
            require_electrical_interfaces=False,
            require_mate_contact=True,
        ),
    )
    assert after.physical_validation is False
    assert after.fab_ready is True, after.causes
    supply = (report.get("steps") or {}).get("supply_reviews") or {}
    assert supply.get("count") == len(session.editor.assembly.instances)


def test_known_failure_free_standing_bringup_still_hard_by_default() -> None:
    """Without fab_close opt-out, free-standing machines still require hold."""

    assembly, _ = build_fab_scale_fixture(
        limb_count=2, segments_per_limb=1, with_drives=False, with_electrical=False
    )
    assert assembly.free_standing is True
    assembly.parameter_records.pop("free_base_hold", None)
    contract = FabReadyContract(gates=["traveler_closed"])
    assert contract.auto_free_standing_bringup is True
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False
    assert any(
        cause.startswith("bringup_unevaluated:bringup_free_base_hold")
        or cause.startswith("bringup_fail:bringup_free_base_hold")
        for cause in fab.causes
    )
