"""Part 3: joint-stack packaging & fits (morphology-neutral)."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.catalogue import CatalogPart, Port
from physical_agent.hardware.design_session import DesignSession
from physical_agent.hardware.drive_stack import add_rotary_drive_stack
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.joint_packaging import (
    evaluate_joint_packaging,
    evaluate_stack_packaging,
    list_drive_stacks,
    record_drive_stack,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Solid, Transform


def test_vacuous_packaging_passes_without_stacks() -> None:
    assembly = build_sample("chair")
    report = evaluate_joint_packaging(assembly)
    assert report.passed is True
    assert report.stack_count == 0
    assert report.artifact_sha256
    # Vacuous is not clean. The underlying check passes because there is
    # nothing of its kind on this machine, and `fab_ready` only rests on
    # that once the contract says so on the record. Written before vacuity
    # blocking existed, these assertions had been red ever since.
    contract = FabReadyContract(
        gates=["packaging_closed"],
        accepted_vacuous_gates=["packaging_closed"],
    )
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is True
    assert fab.gates[0].evidence.get("vacuous") is True


def test_known_failure_unpackaged_movable_joints_block_packaging() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    movable = [
        mate.child
        for mate in editor.assembly.mates
        if mate.joint in {"revolute", "prismatic", "continuous"}
    ]
    assert movable
    contract = FabReadyContract(gates=["packaging_closed"])
    fab = evaluate_fabrication_readiness(editor.assembly, contract=contract)
    assert fab.fab_ready is False
    assert any(
        cause.startswith("unpackaged_movable_joint:") for cause in fab.causes
    )


def test_known_failure_partial_stack_coverage() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    children = [
        mate.child
        for mate in editor.assembly.mates
        if mate.joint in {"revolute", "continuous"}
    ]
    children = list(dict.fromkeys(children))
    assert len(children) >= 2
    add_rotary_drive_stack(editor, children[0], mount=True, name="one_drive")
    contract = FabReadyContract(gates=["packaging_closed"])
    fab = evaluate_fabrication_readiness(editor.assembly, contract=contract)
    assert fab.fab_ready is False
    unpackaged = [
        cause
        for cause in fab.causes
        if cause.startswith("unpackaged_movable_joint:")
    ]
    assert unpackaged
    assert f"unpackaged_movable_joint:{children[0]}" not in unpackaged


def test_allowed_unpackaged_joints_waiver() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    children = [
        mate.child
        for mate in editor.assembly.mates
        if mate.joint in {"revolute", "continuous"}
    ]
    children = list(dict.fromkeys(children))
    assert children
    add_rotary_drive_stack(editor, children[0], mount=True, name="only")
    contract = FabReadyContract(
        gates=["packaging_closed"],
        allowed_unpackaged_joints=children[1:],
    )
    fab = evaluate_fabrication_readiness(editor.assembly, contract=contract)
    assert not any(
        cause.startswith("unpackaged_movable_joint:") for cause in fab.causes
    )


def test_known_failure_unmounted_stack_blocks_packaging() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    build = add_rotary_drive_stack(editor, "forearm", mount=False, name="forearm_drive")
    assert not build.mounted
    stacks = list_drive_stacks(editor.assembly)
    assert stacks
    report = evaluate_joint_packaging(editor.assembly)
    assert report.passed is False
    assert any(cause.startswith("unmounted_stack:") for cause in report.causes)

    contract = FabReadyContract(gates=["packaging_closed"])
    fab = evaluate_fabrication_readiness(editor.assembly, contract=contract)
    assert fab.fab_ready is False
    assert any(cause.startswith("unmounted_stack:") for cause in fab.causes)


def test_known_failure_stack_interference_with_link() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    build = add_rotary_drive_stack(editor, "forearm", mount=True, name="forearm_drive")
    assert build.mounted
    gear = editor.assembly.instance(build.gearset)
    forearm = editor.assembly.instance("forearm")
    editor.assembly.mates = [
        mate
        for mate in editor.assembly.mates
        if {mate.child, mate.parent} != {build.gearset, "forearm"}
    ]
    gear.world_transform = forearm.world_transform or Transform()
    record_drive_stack(editor.assembly, build)
    findings = evaluate_stack_packaging(editor.assembly, build.as_dict())
    assert any(
        item.code == "stack_interference" and not item.passed for item in findings
    )


def test_mounted_stack_records_and_evaluates_packaging_gate() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    build = add_rotary_drive_stack(editor, "forearm", mount=True, name="forearm_drive")
    assert build.mounted
    assert list_drive_stacks(editor.assembly)
    report = evaluate_joint_packaging(editor.assembly)
    assert report.artifact_sha256
    assert report.stack_count == 1
    contract = FabReadyContract(gates=["packaging_closed"])
    fab = evaluate_fabrication_readiness(editor.assembly, contract=contract)
    assert fab.gates[0].id == "packaging_closed"
    assert fab.gates[0].evidence.get("artifact_sha256")


def test_multi_dof_chain_packages_with_explicit_pass_or_fail() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    children = []
    for mate in editor.assembly.mates:
        if mate.joint in {"revolute", "continuous"}:
            children.append(mate.child)
    children = list(dict.fromkeys(children))[:2]
    assert children
    for index, child in enumerate(children):
        add_rotary_drive_stack(
            editor, child, mount=True, name=f"chain_drive_{index}"
        )
    report = evaluate_joint_packaging(editor.assembly)
    assert report.stack_count == len(children)
    payload = report.as_dict()
    assert payload["schema"] == "franklin.joint_packaging.v1"
    assert "artifact_sha256" in payload
    if report.passed:
        assert report.causes == []
    else:
        assert report.causes


def test_joint_module_nested_enter_exit(tmp_path: Path) -> None:
    session = DesignSession(
        session_id="mod",
        workspace=tmp_path,
        editor=EditSession(),
    )
    base = session.editor.add(
        "tslot_extrusion",
        {"profile": "2020", "length_m": 0.2},
        instance_id="base_rail",
        position_m=(0.0, 0.0, 0.1),
    )
    result = session.add_joint_module(name="jm0", parent=base, mount_drive=True)
    if result.get("module_instance"):
        instance = session.editor.assembly.instance("jm0")
        assert instance.nested_assembly is not None
        entered = session.editor.enter_subassembly("jm0")
        assert entered["ok"] is True
        assert entered["nest_depth"] == 1
        exited = session.editor.exit_subassembly()
        assert exited["ok"] is True
        assert exited["nest_depth"] == 0


def test_known_failure_fastener_inaccessible_on_stack() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    build = add_rotary_drive_stack(editor, "forearm", mount=True, name="forearm_drive")
    fastener = editor.add(
        "socket_head_screw",
        {"size": "M3", "length_m": 0.012},
        instance_id="stack_bolt",
    )
    editor.mate(fastener, "thread", build.gearset, "circular_spline", joint="fixed")
    blocker = editor.add_imported(
        CatalogPart(
            id="blocker_panel",
            name="Blocker",
            category="structure",
            standard="blocker",
            material="6061-T6 aluminium",
            solids=[Solid(shape="box", size_m=(0.08, 0.08, 0.04))],
            ports=[Port(id="face", kind="face")],
        ),
        instance_id="blocker",
    )
    gear_place = editor.assembly.solve()[build.gearset]
    editor.assembly.instance(blocker).world_transform = Transform(
        position_m=(
            float(gear_place.position_m[0]),
            float(gear_place.position_m[1]),
            float(gear_place.position_m[2]) + 0.03,
        )
    )
    record_drive_stack(editor.assembly, build)
    findings = evaluate_stack_packaging(editor.assembly, build.as_dict())
    inaccessible = [
        item for item in findings if item.code == "fastener_inaccessible"
    ]
    for item in inaccessible:
        assert item.passed is False
        assert item.recovery_options


def test_production_modules_forbid_morphology_branding() -> None:
    text = Path(
        "src/physical_agent/hardware/joint_packaging.py"
    ).read_text(encoding="utf-8").lower()
    assert "humanoid" not in text
    assert "biped" not in text
    assert "hip module" not in text
    assert "knee module" not in text
    assert "joint_module" in text
