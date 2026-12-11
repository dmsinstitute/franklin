import json
from pathlib import Path

from physical_agent.core import (
    Port,
    ValidationStatus,
    check_interface_compatibility,
    find_port,
    load_component,
    load_robot,
    load_tool,
    validate_component_grounding,
)

ROOT = Path(__file__).resolve().parents[2]


def test_all_grounded_component_records_validate() -> None:
    paths = sorted(
        path
        for folder in ("printer_axis", "catalogue")
        for path in (ROOT / "components" / folder).rglob("*.json")
        if path.name != "manifest.json"
    )
    # Reference tables (dyno pairings and the like) live beside the records but
    # declare their own ``schema``. Skipping by declared schema rather than by
    # filename keeps a component record that forgot its fields in the run: only
    # a file that says it is something else is excused.
    components = []
    other_schemas = []
    for path in paths:
        declared = json.loads(path.read_text()).get("schema")
        if declared:
            other_schemas.append(declared)
            continue
        components.append(load_component(path))
    assert len(components) >= 20
    assert all(validate_component_grounding(item) for item in components)
    assert all(item.startswith("franklin.") for item in other_schemas)


def test_tool_and_robot_records_validate() -> None:
    assert load_tool(ROOT / "tools" / "printer_axis" / "hex_driver_4mm.json").interfaces
    assert load_robot(ROOT / "robots" / "dual_arm_benchmark.json").kinematics.workspaces


def test_motor_bracket_compatibility_and_deliberate_failures() -> None:
    motor = load_component(ROOT / "components" / "printer_axis" / "stepper_motor.json")
    mount = find_port(motor, "mount")
    good = load_component(ROOT / "components" / "printer_axis" / "motor_bracket.json")
    nema23 = load_component(
        ROOT / "components" / "printer_axis" / "variants" / "motor_bracket_incompatible_nema23.json"
    )
    bore = load_component(
        ROOT
        / "components"
        / "printer_axis"
        / "variants"
        / "motor_bracket_incompatible_shaft_clearance.json"
    )
    assert check_interface_compatibility(mount, find_port(good, "motor_mount")).passed
    n23_result = check_interface_compatibility(mount, find_port(nema23, "motor_mount"))
    bore_result = check_interface_compatibility(mount, find_port(bore, "motor_mount"))
    assert n23_result.status == ValidationStatus.FAIL
    assert n23_result.code == "incompatible_bolt_pattern"
    assert bore_result.code == "insufficient_shaft_clearance"


def test_complementary_shaft_bore_fit_is_directional_and_order_independent() -> None:
    shaft = Port(
        id="shaft",
        type="mechanical.rotary_shaft",
        parameters={"diameter_m": 0.005},
    )
    good_bore = Port(
        id="good_bore",
        type="mechanical.shaft_bore",
        parameters={"bore_diameter_m": 0.0052},
    )
    small_bore = Port(
        id="small_bore",
        type="mechanical.shaft_bore",
        parameters={"bore_diameter_m": 0.0049},
    )

    passed = check_interface_compatibility(shaft, good_bore)
    forward = check_interface_compatibility(shaft, small_bore)
    reverse = check_interface_compatibility(small_bore, shaft)

    assert passed.passed
    assert passed.details["relationship"] == "shaft_bore"
    assert forward.code == reverse.code == "insufficient_shaft_clearance"
    assert forward.details["mismatches"] == reverse.details["mismatches"]
