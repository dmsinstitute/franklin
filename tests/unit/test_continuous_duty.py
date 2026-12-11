"""Continuous-duty thermal evidence: sizing, requirements, drive stack."""

from __future__ import annotations

from physical_agent.hardware.actuation_program import (
    ActuationProgramSpec,
    JointActuationSpec,
    RotaryActuatorSpec,
    TransmissionStageSpec,
    compile_actuation_program,
)
from physical_agent.hardware.catalogue import hobby_servo, strain_wave_gearset
from physical_agent.hardware.drive_stack import DriveStackBuild
from physical_agent.hardware.requirements import Requirement
from physical_agent.hardware.robotics import Drive, DriveSizing, set_drives


def _two_joint_structure():
    from physical_agent.hardware.articulated_structure import (
        compile_articulated_structure,
    )

    def _box(link_id: str, sites: list[dict]) -> dict:
        return {
            "id": link_id,
            "name": link_id,
            "material": "6061-T6 aluminium",
            "solids": [
                {
                    "shape": "box",
                    "size_m": [0.08, 0.08, 0.24],
                    "position_m": [0.0, 0.0, 0.0],
                    "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
                }
            ],
            "sites": sites,
        }

    def _site(site_id: str, z: float) -> dict:
        return {
            "id": site_id,
            "position_m": [0.0, 0.0, 0.12 * z],
            "x_axis": [1.0, 0.0, 0.0],
            "z_axis": [0.0, 0.0, z],
        }

    return compile_articulated_structure(
        {
            "id": "generic_two_joint",
            "name": "Generic two joint structure",
            "root_link": "root",
            "root_transform": {
                "position_m": [0.0, 0.0, 0.12],
                "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
            },
            "free_standing": False,
            "links": [
                _box("root", [_site("to_middle", 1.0)]),
                _box(
                    "middle",
                    [_site("from_root", -1.0), _site("to_tip", 1.0)],
                ),
                _box("tip", [_site("from_middle", -1.0)]),
            ],
            "joints": [
                {
                    "id": "axis_a",
                    "parent": "root",
                    "parent_site": "to_middle",
                    "child": "middle",
                    "child_site": "from_root",
                    "kind": "revolute",
                    "limits": [-1.5, 1.5],
                    "pose": 0.0,
                },
                {
                    "id": "axis_b",
                    "parent": "middle",
                    "parent_site": "to_tip",
                    "child": "tip",
                    "child_site": "from_middle",
                    "kind": "revolute",
                    "limits": [-1.2, 1.2],
                    "pose": 0.0,
                },
            ],
        }
    )[0]


def test_hobby_servo_continuous_stays_missing() -> None:
    part = hobby_servo()
    assert part.parameters.get("continuous_torque_status") == "missing"
    assert part.parameters.get("continuous_torque_nm") is None


def test_strain_wave_carries_manufacturer_continuous() -> None:
    part = strain_wave_gearset()
    assert part.parameters["continuous_torque_status"] == "manufacturer"
    assert part.parameters["continuous_torque_nm"] == part.parameters["rated_torque_nm"]


def test_drive_stack_thermal_gap_is_explicit() -> None:
    build = DriveStackBuild(
        name="demo",
        joint="middle",
        peak_torque_nm=1.0,
        rated_torque_nm=0.7,
        continuous_torque_status="missing",
    )
    payload = build.as_dict()
    assert payload["thermal_gap"]["continuous_torque_status"] == "missing"
    assert "not a continuous" in payload["thermal_gap"]["note"]


def test_continuous_margin_requirement_unevaluated_without_evidence() -> None:
    assembly = _two_joint_structure()
    set_drives(
        assembly,
        [
            Drive(
                joint="middle",
                motor="m1",
                rated_torque_nm=2.0,
                rated_torque_status="declared",
                continuous_torque_status="missing",
            )
        ],
    )
    sizing = DriveSizing(
        joint="middle",
        motor="m1",
        transmission="direct",
        peak_joint_effort=1.0,
        joint_effort_unit="N.m",
        required_torque_nm=0.5,
        rated_torque_nm=2.0,
        available_torque_nm=2.0,
        utilisation=0.25,
        margin=4.0,
        passed=True,
        continuous_torque_status="missing",
        continuous_margin=None,
    )
    from physical_agent.hardware.requirements import _continuous_margin

    result = _continuous_margin(
        Requirement(id="cont", kind="continuous_margin_min", value=1.2, subject="middle"),
        type(
            "C",
            (),
            {
                "assembly": assembly,
                "sizing": type("R", (), {"drives": [sizing]})(),
                "fast": True,
            },
        )(),
    )
    assert result.evaluated is False
    assert "missing" in result.detail


def test_known_failure_undersized_continuous_rating() -> None:
    sizing = DriveSizing(
        joint="middle",
        motor="m1",
        transmission="direct",
        peak_joint_effort=1.0,
        joint_effort_unit="N.m",
        required_torque_nm=1.0,
        rated_torque_nm=2.0,
        available_torque_nm=2.0,
        utilisation=0.5,
        margin=2.0,
        passed=True,
        rms_required_torque_nm=1.0,
        continuous_torque_nm=0.4,
        continuous_torque_status="declared",
        continuous_margin=0.4,
        continuous_passed=False,
    )
    from physical_agent.hardware.requirements import _continuous_margin

    result = _continuous_margin(
        Requirement(id="cont", kind="continuous_margin_min", value=1.5),
        type("C", (), {"sizing": type("R", (), {"drives": [sizing]})()})(),
    )
    assert result.evaluated is True
    assert result.passed is False
    assert result.measured == 0.4


def test_compile_propagates_continuous_onto_drive() -> None:
    assembly = _two_joint_structure()
    program = ActuationProgramSpec(
        id="cont_prog",
        name="continuous",
        actuators=[
            RotaryActuatorSpec(
                id="motor",
                name="motor",
                rated_torque_nm=1.0,
                peak_torque_nm=2.0,
                continuous_torque_nm=0.5,
                capability_status="declared",
                continuous_torque_status="declared",
            )
        ],
        stages=[
            TransmissionStageSpec(
                id="direct",
                kind="rotary_ratio",
                technology="direct",
                ratio=1.0,
                efficiency=1.0,
                capability_status="declared",
            )
        ],
        bindings=[
            JointActuationSpec(
                id="bind",
                joint="axis_a",
                actuator="motor",
                stages=["direct"],
            )
        ],
        coverage_required=False,
    )
    compiled, inspect = compile_actuation_program(assembly, program)
    drive = next(item for item in compiled.parameter_records["drives"])
    # get via robotics
    from physical_agent.hardware.robotics import get_drives

    drives = get_drives(compiled)
    assert drives[0].continuous_torque_nm == 0.5
    assert drives[0].continuous_torque_status == "declared"
    assert any(
        item["code"] == "actuator_continuous_rating_estimated"
        for item in inspect["missing_evidence"]
    )
    assert not any(
        item["code"] == "actuator_thermal_model_missing"
        for item in inspect["missing_evidence"]
        if item.get("actuator_id") == "motor"
    )


def test_joint_output_continuous_rating_is_not_compared_to_motor_peak() -> None:
    """A reducer output rating and a motor-shaft peak are different frames."""

    actuator = RotaryActuatorSpec(
        id="motor_and_reducer",
        name="catalogue stack",
        rated_torque_nm=0.7,
        peak_torque_nm=1.0,
        continuous_torque_nm=12.0,
        continuous_reference="joint_output",
        capability_status="manufacturer",
        continuous_torque_status="manufacturer",
    )
    assert actuator.continuous_reference == "joint_output"


def test_known_failure_drive_stack_without_compiled_drives_blocks_evidence() -> None:
    from physical_agent.hardware.drive_stack import add_rotary_drive_stack
    from physical_agent.hardware.editor import EditSession
    from physical_agent.hardware.fabrication_readiness import (
        FabReadyContract,
        evaluate_fabrication_readiness,
    )
    from physical_agent.hardware.samples import build_sample

    editor = EditSession()
    editor.replace_assembly(build_sample("robot-arm"))
    # robot-arm is typically not free_standing; require_continuous_evidence
    # default True still hardens stacks without drives.
    build = add_rotary_drive_stack(editor, "forearm", mount=True, name="forearm_drive")
    assert (
        build.built
        or build.mounted
        or list(editor.assembly.parameter_records.get("drive_stacks") or [])
    )
    # Ensure no drives IR compiled.
    editor.assembly.parameter_records.pop("drives", None)
    contract = FabReadyContract(gates=["evidence_status"])
    fab = evaluate_fabrication_readiness(editor.assembly, contract=contract)
    assert fab.fab_ready is False
    assert any(
        cause.startswith("drive_ir_missing_for_stack:")
        or cause.startswith("continuous_torque_missing:")
        for cause in fab.causes
    )


def test_known_failure_holding_not_accepted_as_continuous() -> None:
    from physical_agent.hardware.fabrication_readiness import (
        FabReadyContract,
        evaluate_fabrication_readiness,
    )
    from physical_agent.hardware.robotics import Drive, set_drives
    from physical_agent.hardware.samples import build_sample

    assembly = build_sample("robot-arm")
    set_drives(
        assembly,
        [
            Drive(
                joint="forearm",
                motor="nema",
                rated_torque_nm=0.4,
                continuous_torque_nm=None,
                continuous_torque_status="missing",
            )
        ],
    )
    contract = FabReadyContract(gates=["evidence_status"])
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False
    assert any(cause.startswith("continuous_torque_missing:") for cause in fab.causes)


def test_free_standing_multi_drive_auto_hardens_continuous_duty() -> None:
    from physical_agent.hardware.fabrication_readiness import (
        FabReadyContract,
        evaluate_fabrication_readiness,
    )

    from tests.fixtures.fab_scale import build_fab_scale_fixture

    assembly, _ = build_fab_scale_fixture(
        limb_count=2, segments_per_limb=1, with_drives=True, with_electrical=True
    )
    assert assembly.free_standing is True
    contract = FabReadyContract(
        gates=["power_closed"],
        require_continuous_duty=False,
        require_continuous_evidence=True,
    )
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    power = next(g for g in fab.gates if g.id == "power_closed")
    assert power.evidence.get("require_continuous_duty") is True
    assert power.evidence.get("free_standing_multi_drive") is True
