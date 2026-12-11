from __future__ import annotations

import copy
import json

import pytest
from pydantic import ValidationError

from physical_agent.hardware.actuation_program import (
    ActuationProgramSpec,
    actuation_program_schema,
    compile_actuation_program,
    inspect_actuation_program,
)
from physical_agent.hardware.articulated import compile_articulated
from physical_agent.hardware.articulated_structure import compile_articulated_structure
from physical_agent.hardware.catalogue import stepper_motor
from physical_agent.hardware.design_session import (
    DesignSessionRegistry,
    replay_design_transcript,
)
from physical_agent.hardware.robotics import get_drives
from physical_agent.hardware.solids import Transform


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


def _two_joint_structure_spec() -> dict:
    return {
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


def _two_joint_structure():
    return compile_articulated_structure(_two_joint_structure_spec())[0]


def _actuator(actuator_id: str, torque: float = 0.8) -> dict:
    return {
        "id": actuator_id,
        "name": actuator_id,
        "rated_torque_nm": torque,
        "peak_torque_nm": torque * 1.5,
        "max_speed_rad_s": 80.0,
        "rotor_inertia_kg_m2": 0.00002,
        "capability_status": "estimated",
    }


def _program() -> dict:
    return {
        "id": "generic_actuation",
        "name": "Generic actuation network",
        "coverage_required": True,
        "actuators": [_actuator("motor_a"), _actuator("motor_b", 0.3)],
        "stages": [
            {
                "id": "a_pre",
                "kind": "rotary_ratio",
                "technology": "unspecified_reduction",
                "ratio": 5.0,
                "efficiency": 0.96,
                "capability_status": "estimated",
            },
            {
                "id": "a_high_ratio",
                "kind": "rotary_ratio",
                "technology": "strain_wave",
                "ratio": 100.0,
                "efficiency": 0.78,
                "joint_side_backlash": 0.0002,
                "capability_status": "declared",
            },
            {
                "id": "a_elastic",
                "kind": "elastic",
                "technology": "series_spring",
                "domain": "rotary",
                "efficiency": 1.0,
                "joint_side_stiffness": 120.0,
                "joint_side_damping": 2.5,
                "capability_status": "estimated",
            },
            {
                "id": "b_ratio",
                "kind": "rotary_ratio",
                "technology": "remote_reduction",
                "ratio": 12.0,
                "efficiency": 0.90,
                "capability_status": "estimated",
            },
        ],
        "cable_routes": [
            {
                "id": "remote_cable",
                "points": [
                    {"link": "root", "position_m": [0.02, 0.0, 0.1]},
                    {"link": "middle", "position_m": [0.02, 0.0, 0.0]},
                    {"link": "tip", "position_m": [0.02, 0.0, -0.1]},
                ],
                "diameter_m": 0.0015,
                "pretension_n": 35.0,
                "axial_stiffness_n_m": 25000.0,
                "route_status": "estimated",
            }
        ],
        "bindings": [
            {
                "id": "drive_a",
                "joint": "axis_a",
                "actuator": "motor_a",
                "stages": ["a_pre", "a_high_ratio", "a_elastic"],
                "position_gain": 300.0,
                "acceleration": 2.0,
                "duty_cycle": 0.7,
            },
            {
                "id": "drive_b",
                "joint": "axis_b",
                "actuator": "motor_b",
                "stages": ["b_ratio"],
                "cable_routes": ["remote_cable"],
                "position_gain": 180.0,
                "acceleration": 3.0,
                "duty_cycle": 0.5,
            },
        ],
    }


def test_schema_and_compiler_have_no_robot_or_product_preset() -> None:
    schema = actuation_program_schema()
    text = json.dumps(schema).lower()
    assert schema["title"] == "ActuationProgramSpec"
    assert "humanoid" not in text
    assert "nema" not in text
    assert "csf-" not in text

    assembly, report = compile_actuation_program(_two_joint_structure(), _program())
    assert report["ok"] is True
    assert report["bound_joint_count"] == 2
    assert report["stage_count"] == 4
    assert report["cable_route_count"] == 1
    assert report["cable_routes"][0]["length_m"] > 0.2

    by_binding = {item["binding_id"]: item for item in report["bindings"]}
    drive_a = by_binding["drive_a"]
    assert drive_a["motor_rad_per_joint_rad"] == pytest.approx(500.0)
    assert drive_a["overall_efficiency"] == pytest.approx(0.96 * 0.78)
    assert drive_a["series_stiffness"] == pytest.approx(120.0)
    assert drive_a["series_damping"] == pytest.approx(2.5)
    assert drive_a["reflected_inertia"] == pytest.approx(0.00002 * 500**2)

    drives = {item.binding_id: item for item in get_drives(assembly)}
    assert drives["drive_a"].joint == "middle"
    assert drives["drive_a"].rated_torque_nm == pytest.approx(0.8)
    assert drives["drive_a"].effort_limit == pytest.approx(0.8 * 1.5 * 500 * 0.96 * 0.78)


def test_compiled_compliance_inertia_and_effort_limit_reach_mujoco() -> None:
    assembly, _ = compile_actuation_program(_two_joint_structure(), _program())
    xml, _, _ = compile_articulated(assembly, samples=1000)

    assert 'armature="' in xml
    assert 'kp="120.0"' in xml
    assert 'forcelimited="true"' in xml
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(xml)
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "j_middle")
    actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "a_middle")
    assert model.dof_armature[model.jnt_dofadr[joint]] == pytest.approx(5.0)
    assert model.actuator_forcelimited[actuator] == 1


def test_rotary_to_linear_path_compiles_dimensionally() -> None:
    assembly = _two_joint_structure()
    mate = next(item for item in assembly.mates if item.child == "tip")
    mate.joint = "prismatic"
    mate.joint_axis = "z"
    program = _program()
    program["stages"][-1] = {
        "id": "b_ratio",
        "kind": "rotary_ratio",
        "technology": "pre_reduction",
        "ratio": 4.0,
        "efficiency": 0.95,
        "capability_status": "estimated",
    }
    program["stages"].append(
        {
            "id": "b_conversion",
            "kind": "rotary_to_linear",
            "technology": "cable_spool",
            "output_m_per_input_rad": 0.01,
            "efficiency": 0.92,
            "capability_status": "estimated",
        }
    )
    program["bindings"][1]["stages"] = ["b_ratio", "b_conversion"]

    compiled, report = compile_actuation_program(assembly, program)
    drive = next(item for item in get_drives(compiled) if item.binding_id == "drive_b")
    assert drive.linear_m_per_motor_rad == pytest.approx(0.0025)
    assert drive.motor_torque_nm(100.0) == pytest.approx(100.0 * 0.0025 / (0.95 * 0.92))
    binding = next(item for item in report["bindings"] if item["binding_id"] == "drive_b")
    assert binding["joint_m_per_motor_rad"] == pytest.approx(0.0025)


def test_placed_motor_instance_grounds_missing_declared_torque() -> None:
    assembly = _two_joint_structure()
    assembly.add(
        "mounted_motor",
        stepper_motor(frame="NEMA17"),
        world_transform=Transform(position_m=(0.25, 0.0, 0.1)),
    )
    program = _program()
    source = program["actuators"][0]
    source.pop("rated_torque_nm")
    source.pop("peak_torque_nm")
    source["source_instance"] = "mounted_motor"
    source["capability_status"] = "estimated"

    compiled, _ = compile_actuation_program(assembly, program)
    drive = next(item for item in get_drives(compiled) if item.binding_id == "drive_a")
    assert drive.rated_torque_nm == pytest.approx(0.45)

    source["source_instance"] = "root"
    with pytest.raises(ValueError, match="has no rated torque evidence"):
        compile_actuation_program(assembly, program)


def test_generated_high_dof_program_scales_without_presets() -> None:
    count = 24
    links = []
    joints = []
    for index in range(count + 1):
        sites = []
        if index > 0:
            sites.append(_site(f"from_{index - 1}", -1.0))
        if index < count:
            sites.append(_site(f"to_{index + 1}", 1.0))
        links.append(_box(f"link_{index}", sites))
        if index > 0:
            joints.append(
                {
                    "id": f"axis_{index}",
                    "parent": f"link_{index - 1}",
                    "parent_site": f"to_{index}",
                    "child": f"link_{index}",
                    "child_site": f"from_{index - 1}",
                    "kind": "revolute",
                    "limits": [-1.0, 1.0],
                    "pose": 0.0,
                }
            )
    structure = {
        "id": "generated_chain",
        "name": "Generated chain",
        "root_link": "link_0",
        "root_transform": {
            "position_m": [0.0, 0.0, 0.12],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": False,
        "links": links,
        "joints": joints,
    }
    assembly = compile_articulated_structure(structure)[0]
    program = {
        "id": "generated_actuation",
        "name": "Generated high DoF actuation",
        "coverage_required": True,
        "actuators": [_actuator(f"motor_{index}") for index in range(1, count + 1)],
        "stages": [
            {
                "id": f"ratio_{index}",
                "kind": "rotary_ratio",
                "technology": "agent_selected",
                "ratio": 40.0 + index,
                "efficiency": 0.85,
                "capability_status": "estimated",
            }
            for index in range(1, count + 1)
        ],
        "bindings": [
            {
                "id": f"binding_{index}",
                "joint": f"axis_{index}",
                "actuator": f"motor_{index}",
                "stages": [f"ratio_{index}"],
            }
            for index in range(1, count + 1)
        ],
    }

    compiled, report = compile_actuation_program(assembly, program)
    assert report["bound_joint_count"] == count
    assert report["binding_count"] == count
    assert len(get_drives(compiled)) == count
    assert len({item.binding_id for item in get_drives(compiled)}) == count


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda program: program["bindings"].pop(),
            "without actuation bindings",
        ),
        (
            lambda program: program["bindings"][0].update(joint="missing_axis"),
            "missing or fixed joint",
        ),
        (
            lambda program: program["bindings"][0].update(
                stages=["a_pre", "a_high_ratio", "a_elastic", "bad_linear"]
            ),
            "ends in linear",
        ),
    ],
)
def test_invalid_actuation_program_is_rejected_before_mutation(mutation, message) -> None:
    assembly = _two_joint_structure()
    before = assembly.model_dump(mode="json")
    program = _program()
    if message == "ends in linear":
        program["stages"].append(
            {
                "id": "bad_linear",
                "kind": "rotary_to_linear",
                "technology": "generic_converter",
                "output_m_per_input_rad": 0.01,
                "efficiency": 0.9,
                "capability_status": "estimated",
            }
        )
    mutation(program)
    with pytest.raises((ValidationError, ValueError), match=message):
        compile_actuation_program(assembly, program)
    assert assembly.model_dump(mode="json") == before


def test_missing_stage_reference_fails_schema_validation() -> None:
    program = copy.deepcopy(_program())
    program["bindings"][0]["stages"].append("does_not_exist")
    with pytest.raises(ValidationError, match="missing stages"):
        ActuationProgramSpec.model_validate(program)


def test_session_compile_is_atomic_undoable_and_full_state_replayable(tmp_path) -> None:
    session = DesignSessionRegistry(tmp_path).create()
    session.compile_articulated_structure(_two_joint_structure_spec())
    geometry_before = session.scene_sha256()
    design_before = session.design_sha256()

    result = session.compile_actuation_program(_program())
    accepted_design = session.design_sha256()
    assert result["atomic"] is True
    assert result["actuation_changed"] is True
    assert session.scene_sha256() == geometry_before
    assert accepted_design != design_before
    assert inspect_actuation_program(session.editor.assembly)["binding_count"] == 2

    invalid = _program()
    invalid["bindings"][0]["joint"] = "missing_axis"
    with pytest.raises(ValueError, match="missing or fixed joint"):
        session.compile_actuation_program(invalid)
    assert session.design_sha256() == accepted_design
    assert session.calls[-1].ok is False

    transcript_path = tmp_path / "actuation_episode.json"
    saved = session.save_transcript(path=transcript_path, recorded_by="test")
    replayed = replay_design_transcript(transcript_path, workspace=tmp_path)
    assert saved["call_count"] == 3
    assert replayed["ok"] is True
    assert replayed["final_design_sha256"] == accepted_design

    session.undo()
    assert inspect_actuation_program(session.editor.assembly)["status"] == "missing"
