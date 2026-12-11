"""Agent loop gaps: package_all clearance, scaffold_harness, session wiring."""

from __future__ import annotations

from physical_agent.hardware.design_session import DesignSession
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.electrical import select_awg_for_current
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.harness import scaffold_harness
from physical_agent.hardware.joint_packaging import (
    evaluate_joint_packaging,
    package_all_movable_joints,
)
from tests.fixtures.fab_scale import build_fab_scale_fixture, fab_scale_structure_spec


def test_select_awg_for_current_is_estimated_not_ul() -> None:
    pick = select_awg_for_current(2.0)
    assert pick["status"] == "estimated"
    assert pick["awg"] == 24
    assert pick["physical_validation"] is False


def test_package_all_clears_interference_on_articulated_ir() -> None:
    assembly, _ = build_fab_scale_fixture(
        limb_count=2,
        segments_per_limb=1,
        with_drives=False,
        with_electrical=False,
    )
    editor = EditSession(assembly)
    report = package_all_movable_joints(editor, clear_interference=True)
    assert report["compile"]["ok"] is True
    assert all(
        (item.get("clearance") or {}).get("cleared") for item in report["packaged"]
    )
    packaging = evaluate_joint_packaging(editor.assembly)
    assert packaging.passed is True


def test_known_failure_package_all_without_clearance_still_interferes() -> None:
    assembly, _ = build_fab_scale_fixture(
        limb_count=1,
        segments_per_limb=1,
        with_drives=False,
        with_electrical=False,
    )
    editor = EditSession(assembly)
    package_all_movable_joints(
        editor, clear_interference=False, compile_program=False
    )
    packaging = evaluate_joint_packaging(editor.assembly)
    assert packaging.passed is False
    assert any(cause.startswith("stack_interference:") for cause in packaging.causes)


def test_scaffold_harness_wires_loads_and_pin_maps() -> None:
    assembly, _ = build_fab_scale_fixture(
        limb_count=2,
        segments_per_limb=1,
        with_drives=False,
        with_electrical=False,
    )
    editor = EditSession(assembly)
    package_all_movable_joints(editor, clear_interference=True)
    report = scaffold_harness(editor)
    assert report["ok"] is True
    assert report["nets"]
    assert report["harness_passed"] is True
    fab = evaluate_fabrication_readiness(
        editor.assembly, contract=FabReadyContract(gates=["harness_closed"])
    )
    assert fab.fab_ready is True


def test_session_package_and_scaffold_tools() -> None:
    session = DesignSession(
        session_id="fab-agent-loop",
        workspace=".",
        editor=EditSession(),
    )
    session.compile_articulated_structure(
        fab_scale_structure_spec(
            limb_count=1, segments_per_limb=1, fixture_id="session_loop"
        )
    )
    packaged = session.package_all_movable_joints(clear_interference=True)
    assert packaged["ok"] is True
    scaffolded = session.scaffold_harness()
    assert scaffolded["ok"] is True
    supply = scaffolded["supply"]
    loads = [
        item.instance_id
        for item in session.editor.assembly.instances
        if item.instance_id.endswith("_actuator")
    ]
    assert loads
    connected = session.connect_net(
        "agent_bus",
        [f"{supply}.dc_out", f"{loads[0]}.lead"],
        kind="power",
        nominal_voltage_v=6.0,
        awg=18,
    )
    assert connected["ok"] is True
