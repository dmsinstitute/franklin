"""Part 1: purchased-component evidence depth (SKU, continuous, shopping honesty)."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.assembly_build import assembly_bill_of_materials
from physical_agent.hardware.catalogue import hobby_servo, stepper_motor, strain_wave_gearset
from physical_agent.hardware.drive_stack import add_rotary_drive_stack, bind_rotary_drive_stack
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.sourcing import classify_line, shopping_list


def test_stepper_holding_present_continuous_explicitly_missing() -> None:
    part = stepper_motor()
    assert part.parameters["holding_nm"] > 0
    assert part.parameters["continuous_torque_status"] == "missing"
    assert part.parameters.get("continuous_torque_nm") is None
    assert part.parameters["shaft_d"] > 0


def test_hobby_servo_continuous_stays_missing() -> None:
    part = hobby_servo()
    assert part.parameters["continuous_torque_status"] == "missing"


def test_strain_wave_manufacturer_continuous_on_catalogue() -> None:
    part = strain_wave_gearset()
    assert part.parameters["continuous_torque_status"] == "manufacturer"
    assert part.parameters["continuous_torque_nm"] == part.parameters["rated_torque_nm"]


def test_rollup_attaches_shaft_and_continuous_evidence() -> None:
    assembly = build_sample("linear-axis")
    lines = {line["part_id"]: line for line in assembly.rollup()}
    # At least one stepper-like line should carry shaft + continuous status.
    stepper_lines = [
        line
        for line in lines.values()
        if line.get("builder") == "stepper_motor"
    ]
    assert stepper_lines
    line = stepper_lines[0]
    assert line["continuous_torque_status"] == "missing"
    assert line["shaft_diameter_m"] is not None
    classified = classify_line(line)
    assert classified.evidence["continuous_torque_status"] == "missing"
    assert classified.evidence["shaft_diameter_m"] == line["shaft_diameter_m"]
    assert classified.lead_time_status == "missing"
    assert classified.lead_time_days is None


def test_shopping_list_lead_time_missing_and_no_commerce() -> None:
    assembly = build_sample("linear-axis")
    shop = shopping_list(assembly)
    assert "lead time" in shop["note"].lower() or "lead times" in shop["note"].lower()
    blob = str(shop).lower()
    assert "price" not in blob or "no prices" in shop["note"].lower()
    for item in shop["order"]:
        assert item["lead_time_status"] == "missing"
        assert item["lead_time_days"] is None
        assert "vendor" not in item
        assert "unit_price" not in item
        assert isinstance(item["alternates"], list)
        assert isinstance(item["evidence"], dict)


def test_known_failure_drive_stack_continuous_blocks_fab_evidence_gate() -> None:
    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    build = add_rotary_drive_stack(editor, "forearm", mount=True)
    assert build.continuous_torque_status == "missing"
    binding = bind_rotary_drive_stack(build)
    assert binding.program is not None
    assert binding.program.actuators[0].continuous_torque_status == "missing"

    # Compile onto assembly via session-style path: set drives through compile.
    from physical_agent.hardware.actuation_program import compile_actuation_program

    compiled, _ = compile_actuation_program(editor.assembly, binding.program)
    report = evaluate_fabrication_readiness(
        compiled,
        contract=FabReadyContract(gates=["evidence_status"], require_continuous_evidence=True),
    )
    assert report.fab_ready is False
    assert any(c.startswith("continuous_torque_missing:") for c in report.causes)


def test_bom_lines_expose_procurement_honesty() -> None:
    assembly = build_sample("chair")
    bom = assembly_bill_of_materials(assembly)
    assert bom["lines"]
    for line in bom["lines"]:
        assert "alternates" in line
        assert line["lead_time_status"] == "missing"
        assert "evidence" in line


def test_no_morphology_branding_in_sourcing_changes() -> None:
    text = Path("src/physical_agent/hardware/sourcing.py").read_text(encoding="utf-8").lower()
    assert "humanoid" not in text
    assert "biped" not in text
