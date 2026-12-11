from __future__ import annotations

import json

import pytest

from physical_agent.hardware.articulated import compile_articulated
from physical_agent.hardware.codesign import CoDesignSpec, compile_codesign
from physical_agent.hardware.drive_module import DriveSelectionPolicy, select_drive_modules
from physical_agent.hardware.end_effector import compile_end_effector_program
from physical_agent.hardware.joint_packaging import routed_joint_ids
from physical_agent.hardware.morphology_synthesis import compile_functional_morphology


def _chain_spec() -> dict:
    manufacturing = {
        "process": "machined hollow member",
        "tolerance_m": 0.0002,
        "tolerance_status": "declared",
        "load_rating_force_n": 500.0,
        "load_rating_moment_nm": 15.0,
        "load_rating_status": "declared",
        "source": "test requirement",
    }
    return {
        "id": "two_joint_chain",
        "name": "Generic two-joint chain",
        "description": "Morphology-neutral tendon fixture",
        "root_transform": {
            "position_m": [0.0, 0.0, 0.0],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": False,
        "segments": [
            {
                "id": "base",
                "span_m": [0.0, 0.0, 0.12],
                "section_m": [0.04, 0.04],
                "wall_thickness_m": 0.003,
                "mass_kg": 0.20,
                "mass_status": "estimated",
                "manufacturing": manufacturing,
            },
            {
                "id": "digit_a",
                "parent": "base",
                "parent_attachment_m": [0.0, 0.0, 0.12],
                "span_m": [0.0, 0.0, 0.07],
                "section_m": [0.024, 0.020],
                "wall_thickness_m": 0.002,
                "joint_kind": "revolute",
                "joint_axis_in_parent": [0.0, 1.0, 0.0],
                "joint_limits": [-1.0, 1.0],
                "interface_outer_radius_m": 0.012,
                "interface_wall_m": 0.002,
                "interface_length_m": 0.018,
                "mass_kg": 0.08,
                "mass_status": "estimated",
                "manufacturing": manufacturing,
            },
            {
                "id": "digit_b",
                "parent": "digit_a",
                "parent_attachment_m": [0.0, 0.0, 0.07],
                "span_m": [0.0, 0.0, 0.06],
                "section_m": [0.022, 0.018],
                "wall_thickness_m": 0.002,
                "joint_kind": "revolute",
                "joint_axis_in_parent": [0.0, 1.0, 0.0],
                "joint_limits": [-1.2, 1.2],
                "interface_outer_radius_m": 0.011,
                "interface_wall_m": 0.002,
                "interface_length_m": 0.016,
                "mass_kg": 0.06,
                "mass_status": "estimated",
                "manufacturing": manufacturing,
            },
        ],
    }


def _end_effector_spec(*, route_status: str = "declared") -> dict:
    return {
        "id": "coupled_digits",
        "name": "Coupled generic digit chain",
        "tendon_groups": [
            {
                "id": "flexor",
                "name": "Flexor motor and spool",
                "mount_link": "base",
                "mount_position_m": [0.018, 0.0, 0.05],
                "mount_axis": [1.0, 0.0, 0.0],
                "motor_radius_m": 0.012,
                "motor_length_m": 0.030,
                "motor_mass_kg": 0.09,
                "motor_rated_torque_nm": 0.20,
                "motor_peak_torque_nm": 0.40,
                "capability_status": "declared",
                "spool_radius_m": 0.006,
                "spool_width_m": 0.010,
                "reduction_ratio": 5.0,
                "efficiency": 0.8,
                "cable_diameter_m": 0.0008,
                "pretension_n": 4.0,
                "axial_stiffness_n_m": 18000.0,
                "route_status": route_status,
                "route_points": [
                    {"link": "base", "position_m": [0.018, 0.0, 0.07]},
                    {"link": "digit_a", "position_m": [0.008, 0.0, 0.04]},
                    {"link": "digit_b", "position_m": [0.007, 0.0, 0.04]},
                ],
                "joints": [
                    {"joint": "digit_a", "moment_arm_m": 0.010},
                    {"joint": "digit_b", "moment_arm_m": 0.008},
                ],
            }
        ],
        "tactile_patches": [
            {
                "id": "pad_a",
                "link": "digit_a",
                "position_m": [0.009, 0.0, 0.04],
                "normal": [1.0, 0.0, 0.0],
                "size_m": [0.012, 0.025],
                "thickness_m": 0.002,
                "stiffness_n_m": 30000.0,
                "damping_n_s_m": 18.0,
            },
            {
                "id": "pad_b",
                "link": "digit_b",
                "position_m": [-0.009, 0.0, 0.03],
                "normal": [-1.0, 0.0, 0.0],
                "size_m": [0.012, 0.025],
                "thickness_m": 0.002,
                "stiffness_n_m": 30000.0,
                "damping_n_s_m": 18.0,
            },
        ],
    }


def _grasp_screen_spec(*, maximum_normal_force_n: float = 20.0) -> dict:
    specification = _end_effector_spec()
    for patch in specification["tactile_patches"]:
        patch.update(
            {
                "friction_mu": 0.8,
                "maximum_normal_force_n": maximum_normal_force_n,
                "normal_force_status": "declared",
            }
        )
    specification.update(
        {
            "grasp_screens": [
                {
                    "id": "payload_hold",
                    "tactile_patch_ids": ["pad_a", "pad_b"],
                    "object_center_m": [0.0, 0.0, 0.10],
                    "object_mass_kg": 0.30,
                    "acceleration_m_s2": 1.0,
                    "safety_factor": 1.5,
                }
            ],
            "require_grasp_screen_pass": True,
        }
    )
    return specification


def test_end_effector_compiles_physical_tendon_and_tactile_geometry() -> None:
    assembly, _ = compile_functional_morphology(_chain_spec())
    compiled, report = compile_end_effector_program(assembly, _end_effector_spec())

    assert report["ok"] is True
    assert report["group_count"] == 1
    assert report["tactile_patch_count"] == 2
    assert routed_joint_ids(compiled) == {"digit_a", "digit_b"}
    assert compiled.instance("tendon_motor_flexor")
    assert len(compiled.instance("digit_a").part.parameters["tactile_patches"]) == 1

    xml, mjcf, _ = compile_articulated(compiled, with_floor=False)
    assert mjcf.tendon_count >= 1
    assert 'joint="j_digit_a" coef="0.01"' in xml
    assert 'joint="j_digit_b" coef="0.008"' in xml


def test_missing_tendon_route_is_not_packaging_evidence() -> None:
    assembly, _ = compile_functional_morphology(_chain_spec())
    compiled, report = compile_end_effector_program(
        assembly, _end_effector_spec(route_status="missing")
    )

    assert report["ok"] is True
    assert routed_joint_ids(compiled) == set()
    assert all(not item["packaged"] for item in report["routed_joint_coverage"])


def test_tendon_mechanics_requires_real_capacity_and_route_inputs() -> None:
    assembly, _ = compile_functional_morphology(_chain_spec())
    specification = _end_effector_spec()
    group = specification["tendon_groups"][0]
    group.update(
        {
            "cable_rated_tension_n": 350.0,
            "cable_capacity_status": "manufacturer",
            "capstan_friction_mu": 0.12,
            "capstan_evidence_status": "declared",
            "route_bend_radii_m": [0.008],
            "minimum_bend_radius_m": 0.005,
            "bend_radius_status": "manufacturer",
        }
    )
    group["joints"][0]["required_joint_torque_nm"] = 0.5
    group["joints"][1]["required_joint_torque_nm"] = 0.3

    _compiled, report = compile_end_effector_program(assembly, specification)
    mechanics = report["groups"][0]["route_mechanics"]

    assert mechanics["complete"] is True
    assert mechanics["passed"] is True
    assert report["tendon_mechanics_complete"] is True
    assert report["tendon_mechanics_passed"] is True
    assert mechanics["cable_capacity"]["margin"] > 1.0


def test_tendon_mechanics_names_a_cable_capacity_failure() -> None:
    assembly, _ = compile_functional_morphology(_chain_spec())
    specification = _end_effector_spec()
    group = specification["tendon_groups"][0]
    group.update(
        {
            "cable_rated_tension_n": 20.0,
            "cable_capacity_status": "manufacturer",
            "capstan_friction_mu": 0.12,
            "capstan_evidence_status": "declared",
            "route_bend_radii_m": [0.008],
            "minimum_bend_radius_m": 0.005,
            "bend_radius_status": "manufacturer",
        }
    )
    for joint in group["joints"]:
        joint["required_joint_torque_nm"] = 0.1

    _compiled, report = compile_end_effector_program(assembly, specification)
    mechanics = report["groups"][0]["route_mechanics"]

    assert mechanics["complete"] is True
    assert mechanics["passed"] is False
    assert "cable_capacity_exceeded" in mechanics["causes"]
    assert report["grasp_qualified"] is False


def test_end_effector_screens_an_authored_payload_against_contact_capacity() -> None:
    assembly, _ = compile_functional_morphology(_chain_spec())
    _compiled, report = compile_end_effector_program(assembly, _grasp_screen_spec())

    screen = report["grasp_screens"][0]
    assert report["ok"] is True
    assert report["grasp_screen_complete"] is True
    assert report["grasp_screen_passed"] is True
    assert screen["passed"] is True
    assert all(item["margin"] > 1.0 for item in screen["contact_force_capacity"])
    assert report["grasp_qualified"] is False


def test_required_grasp_screen_refuses_insufficient_contact_force() -> None:
    assembly, _ = compile_functional_morphology(_chain_spec())
    _compiled, report = compile_end_effector_program(
        assembly, _grasp_screen_spec(maximum_normal_force_n=0.1)
    )

    screen = report["grasp_screens"][0]
    assert report["ok"] is False
    assert screen["passed"] is False
    assert "contact_normal_force_insufficient" in screen["causes"]


def test_codesign_reserves_tendon_joints_and_converges_without_fake_modules() -> None:
    spec = CoDesignSpec.model_validate(
        {
            "id": "coupled_chain_codesign",
            "name": "Coupled chain co-design",
            "functional_morphology": _chain_spec(),
            "drive_policy": {"require_grounded_components": True},
            "end_effector_program": _end_effector_spec(),
            "maximum_iterations": 2,
            "require_packaging_pass": True,
            "random_seed": 17,
        }
    )
    assembly, report = compile_codesign(spec)

    assert report.converged is True
    assert report.iterations[0].selected_joint_count == 0
    assert report.iterations[0].refused_joint_count == 0
    assert report.end_effector["ok"] is True
    assert routed_joint_ids(assembly) == {"digit_a", "digit_b"}
    assert assembly.parameter_records["codesign"]["random_seed"] == 17


def test_unknown_drive_exclusion_refuses_instead_of_silently_skipping() -> None:
    assembly, _ = compile_functional_morphology(_chain_spec())
    report = select_drive_modules(
        assembly,
        DriveSelectionPolicy(excluded_joints=["not_a_joint"]),
    )
    assert report.passed is False
    assert any(item.get("joint") == "not_a_joint" for item in report.refused)


def test_end_effector_compile_is_atomic_on_bad_route_link() -> None:
    assembly, _ = compile_functional_morphology(_chain_spec())
    before = json.dumps(assembly.model_dump(mode="json"), sort_keys=True)
    broken = _end_effector_spec()
    broken["tendon_groups"][0]["route_points"][1]["link"] = "missing_link"

    with pytest.raises(ValueError, match="missing_link"):
        compile_end_effector_program(assembly, broken)
    assert json.dumps(assembly.model_dump(mode="json"), sort_keys=True) == before
