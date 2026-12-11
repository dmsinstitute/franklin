"""Mechanism duty envelope — service, duty load, harness ROM, covers, contracts."""

from __future__ import annotations

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.mechanism_duty import (
    add_stack_cover,
    apply_duty_load_case,
    check_harness_through_motion,
    check_joint_service,
    check_mechanism_duty,
    check_support_cycle,
    set_disallow_structural_waiver,
    set_support_cycle_contract,
)
from physical_agent.hardware.morphology import MorphologyContract, apply_morphology_contract
from physical_agent.hardware.requirements import check_requirements
from physical_agent.hardware.solids import Transform
from physical_agent.hardware.structural import (
    evaluate_structural_honesty,
    set_structural_waiver,
)


def _panel_pair() -> Assembly:
    assembly = Assembly(id="duty", name="Duty fixture", free_standing=True)
    assembly.add(
        "base",
        build(
            "panel",
            width_m=0.20,
            depth_m=0.20,
            thickness_m=0.012,
            material="6061-T6 aluminium",
            part_id="base",
        ),
        world_transform=Transform(position_m=(0.0, 0.0, 0.006)),
    )
    assembly.add("post", build("tslot_extrusion", length_m=0.20, profile="2020"))
    assembly.mate("post", "end_a", "base", "top")
    return assembly


def test_apply_duty_load_case_stamps_schedule_and_structural_load() -> None:
    assembly = _panel_pair()
    record = apply_duty_load_case(
        assembly, {"activity": "walking", "body_mass_kg": 10.0}
    )
    assert record["impact_factor"] == pytest.approx(1.3)
    assert assembly.parameter_records["structural_load"]["applied_load_kg"] == pytest.approx(
        13.0
    )
    assert assembly.parameter_records["duty_schedule"]["status"] == "estimated"
    assert record["physical_validation"] is False


def test_known_failure_cable_exit_undeclared_on_stack() -> None:
    from physical_agent.hardware.catalogue import CatalogPart, Port
    from physical_agent.hardware.joint_packaging import record_drive_stack
    from physical_agent.hardware.solids import Solid

    assembly = _panel_pair()
    # A bare box "actuator" with no electrical / cable ports.
    bare = CatalogPart(
        id="bare_drive",
        name="Bare drive",
        category="actuation",
        standard="test",
        material="aluminium",
        solids=[Solid(shape="box", size_m=(0.04, 0.04, 0.04), transform=Transform())],
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=Transform(position_m=(0.0, 0.0, -0.02)),
            )
        ],
        parameters={},
    )
    assembly.add("motor", bare)
    assembly.mate("motor", "mount", "post", "end_b")
    record_drive_stack(
        assembly,
        {
            "name": "post_drive",
            "joint": "motor",
            "mounted": True,
            "instances": ["motor"],
        },
    )
    report = check_joint_service(assembly)
    assert report["applicable"] is True
    assert report["ok"] is False
    assert any("cable_exit_undeclared" in (c or "") for c in report["causes"])


def test_stack_cover_declares_cable_exit_and_clears_stack() -> None:
    from physical_agent.hardware.catalogue import CatalogPart, Port
    from physical_agent.hardware.joint_packaging import record_drive_stack
    from physical_agent.hardware.solids import Solid

    assembly = _panel_pair()
    bare = CatalogPart(
        id="bare_drive",
        name="Bare drive",
        category="actuation",
        standard="test",
        material="aluminium",
        solids=[Solid(shape="box", size_m=(0.04, 0.04, 0.04), transform=Transform())],
        ports=[
            Port(
                id="mount",
                kind="face",
                transform=Transform(position_m=(0.0, 0.0, -0.02)),
            )
        ],
        parameters={},
    )
    assembly.add("motor", bare)
    assembly.mate("motor", "mount", "post", "end_b")
    record_drive_stack(
        assembly,
        {
            "name": "post_drive",
            "joint": "motor",
            "mounted": True,
            "instances": ["motor"],
        },
    )
    before = check_joint_service(assembly)
    assert any("cable_exit_undeclared" in (c or "") for c in before["causes"])
    placed = add_stack_cover(assembly, "post_drive")
    assert placed["ok"] is True, placed
    report = check_joint_service(assembly)
    cable = [item for item in report["findings"] if item["code"] == "cable_exit"]
    assert cable and cable[0]["passed"] is True


def test_known_failure_harness_routes_missing_without_nets() -> None:
    assembly = _panel_pair()
    report = check_harness_through_motion(assembly, scaffold_if_missing=True)
    assert report["ok"] is False
    assert "harness_routes_missing" in report["causes"]


def test_known_failure_support_cycle_missing_contract() -> None:
    assembly = _panel_pair()
    report = check_support_cycle(assembly)
    assert report["ok"] is False
    assert "support_cycle_contract_missing" in report["causes"]


def test_support_cycle_static_fallback_on_chair_like_base() -> None:
    assembly = _panel_pair()
    set_support_cycle_contract(
        assembly,
        {
            "phases": [
                {
                    "id": "double",
                    "duration_s": 0.5,
                    "contact_instances": ["base"],
                    "joint_targets": {},
                }
            ],
            "support_margin_min_m": -0.05,
        },
    )
    report = check_support_cycle(assembly)
    assert report["applicable"] is True
    assert report["content_sha256"]


def test_known_failure_structural_waiver_disallowed() -> None:
    assembly = _panel_pair()
    set_structural_waiver(
        assembly,
        reason="test waiver",
        covers=["deflection", "buckling", "fastener_shear", "analytic_scope"],
    )
    set_disallow_structural_waiver(assembly, True)
    # Force a failing finding via absurd load so waiver would otherwise apply.
    from physical_agent.hardware.structural import set_structural_load

    set_structural_load(assembly, 5000.0, status="declared", source="test")
    report = evaluate_structural_honesty(assembly)
    # Either analytic fails and waiver is refused, or if analytic still passes
    # the disallow flag alone shouldn't invent failure — only refuse waiver.
    if report.capability_status == "waived":
        pytest.fail("waiver must not close structural honesty when disallowed")


def test_morphology_contract_expands_link_com_footprint_flags() -> None:
    assembly = _panel_pair()
    items = apply_morphology_contract(
        assembly,
        MorphologyContract(
            link_lengths=[{"instance_id": "post", "min_m": 0.05, "max_m": 0.50}],
            com_height_max_m=0.50,
            footprint_max_m=0.50,
            require_support_cycle=True,
            require_harness_rom=True,
            require_joint_service=True,
            disallow_structural_waiver=True,
        ),
    )
    kinds = {item.kind for item in items}
    assert "link_length_min_m" in kinds
    assert "link_length_max_m" in kinds
    assert "com_height_max_m" in kinds
    assert "footprint_max_m" in kinds
    assert "support_cycle_holds" in kinds
    assert "harness_rom_ok" in kinds
    assert "joint_service_ok" in kinds
    assert assembly.parameter_records.get("disallow_structural_waiver") is True
    report = check_requirements(assembly, fast=True)
    # Support/harness/service should be unevaluated or fail — not silent pass.
    stamped = [item for item in report.results if item.kind.endswith("_ok") or item.kind.endswith("_holds")]
    assert stamped
    assert not all(item.passed and item.evaluated for item in stamped)


def test_mechanism_duty_rollup_hashes() -> None:
    assembly = _panel_pair()
    report = check_mechanism_duty(assembly)
    assert report["schema"] == "franklin.mechanism_duty.v1"
    assert report["content_sha256"]
    assert report["physical_validation"] is False


def test_production_module_forbids_morphology_branding() -> None:
    from pathlib import Path

    text = Path("src/physical_agent/hardware/mechanism_duty.py").read_text().lower()
    for word in ("humanoid", "biped", "anthropometr", "pelvis", "femur"):
        assert word not in text
