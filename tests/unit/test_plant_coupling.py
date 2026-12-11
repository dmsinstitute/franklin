"""Phase 1 plant coupling: closure equalities and shared-actuator tendons."""

from __future__ import annotations

import pytest

from physical_agent.hardware.actuation_program import compile_actuation_program
from physical_agent.hardware.articulated import compile_articulated
from physical_agent.hardware.articulated_structure import compile_articulated_structure
from physical_agent.hardware.loop_closure import solve_closures
from physical_agent.hardware.samples import four_bar


def test_four_bar_open_closure_refuses_enforce_compile() -> None:
    assembly = four_bar()
    with pytest.raises(ValueError, match="solve_closures"):
        compile_articulated(assembly, samples=1500, enforce_closures=True)


def test_four_bar_closed_emits_connect_equality() -> None:
    assembly = four_bar()
    report = solve_closures(assembly, write_poses=True)
    assert report.passed
    xml, compile_report, _ = compile_articulated(assembly, samples=1500)
    assert compile_report.closure_equality_count == 1
    assert compile_report.dynamics_fidelity == "articulated_loop_tendon_estimated"
    assert "<connect" in xml
    assert "<equality>" in xml

    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(xml)
    assert model.neq >= 1


def test_four_bar_tree_only_when_closures_not_enforced() -> None:
    assembly = four_bar()
    xml, report, _ = compile_articulated(
        assembly, samples=1500, enforce_closures=False
    )
    assert report.closure_equality_count == 0
    assert "<connect" not in xml
    assert any("tree-only" in note for note in report.notes)


def _box(link_id: str, sites: list[dict]) -> dict:
    return {
        "id": link_id,
        "name": link_id,
        "material": "6061-T6 aluminium",
        "solids": [
            {
                "shape": "box",
                "size_m": [0.06, 0.06, 0.16],
                "position_m": [0.0, 0.0, 0.0],
                "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
            }
        ],
        "sites": sites,
    }


def _site(site_id: str, z: float, *, y: float = 0.0) -> dict:
    return {
        "id": site_id,
        "position_m": [0.0, y, 0.08 * z],
        "x_axis": [1.0, 0.0, 0.0],
        "z_axis": [0.0, 0.0, z],
    }


def _parallel_two_joint_spec() -> dict:
    """Root with two sibling revolute children (shared-actuator plant)."""

    return {
        "id": "shared_act_demo",
        "name": "Shared actuator demo",
        "root_link": "root",
        "root_transform": {
            "position_m": [0.0, 0.0, 0.1],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": False,
        "links": [
            _box(
                "root",
                [
                    _site("to_a", 1.0, y=-0.04),
                    _site("to_b", 1.0, y=0.04),
                ],
            ),
            _box("link_a", [_site("from_root", -1.0)]),
            _box("link_b", [_site("from_root", -1.0)]),
        ],
        "joints": [
            {
                "id": "j_a",
                "parent": "root",
                "parent_site": "to_a",
                "child": "link_a",
                "child_site": "from_root",
                "kind": "revolute",
                "limits": [-1.5, 1.5],
                "pose": 0.0,
            },
            {
                "id": "j_b",
                "parent": "root",
                "parent_site": "to_b",
                "child": "link_b",
                "child_site": "from_root",
                "kind": "revolute",
                "limits": [-1.5, 1.5],
                "pose": 0.0,
            },
        ],
    }


def test_shared_actuator_emits_fixed_tendon() -> None:
    assembly, _ = compile_articulated_structure(_parallel_two_joint_spec())
    program = {
        "id": "shared_prog",
        "name": "one motor two joints",
        "actuators": [
            {
                "id": "motor_shared",
                "name": "shared rotary",
                "rated_torque_nm": 1.0,
                "capability_status": "declared",
            }
        ],
        "stages": [
            {
                "id": "direct_a",
                "kind": "rotary_ratio",
                "technology": "direct",
                "ratio": 1.0,
                "efficiency": 0.95,
                "capability_status": "declared",
            },
            {
                "id": "direct_b",
                "kind": "rotary_ratio",
                "technology": "direct",
                "ratio": 1.0,
                "efficiency": 0.95,
                "capability_status": "declared",
            },
        ],
        "bindings": [
            {
                "id": "bind_a",
                "joint": "j_a",
                "actuator": "motor_shared",
                "stages": ["direct_a"],
            },
            {
                "id": "bind_b",
                "joint": "j_b",
                "actuator": "motor_shared",
                "stages": ["direct_b"],
            },
        ],
        "coverage_required": True,
    }
    assembly, inspect = compile_actuation_program(assembly, program)
    assert any(
        item["code"] == "shared_actuator_plant_tendon_estimated"
        for item in inspect["missing_evidence"]
    )
    assert not any(
        item["code"] == "shared_actuator_coupling_unmodeled"
        for item in inspect["missing_evidence"]
    )

    xml, report, _ = compile_articulated(assembly, samples=1500)
    assert report.tendon_count >= 1
    assert "<tendon>" in xml
    assert 'name="tendon_motor_shared"' in xml
    # Per-joint actuators for coupled DoFs must not remain.
    assert 'name="a_link_a"' not in xml
    assert 'name="a_link_b"' not in xml
    assert 'tendon="tendon_motor_shared"' in xml

    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(xml)
    assert model.ntendon >= 1


def test_known_failure_single_joint_shared_stays_unmodeled() -> None:
    """A 'shared' label with only one binding stays honestly unmodeled."""

    from physical_agent.hardware.actuation_program import inspect_actuation_program

    spec = _parallel_two_joint_spec()
    spec["links"] = spec["links"][:2]
    spec["joints"] = spec["joints"][:1]
    assembly, _ = compile_articulated_structure(spec)
    program = {
        "id": "solo",
        "name": "solo",
        "actuators": [
            {
                "id": "motor",
                "name": "motor",
                "rated_torque_nm": 1.0,
                "capability_status": "declared",
            }
        ],
        "stages": [
            {
                "id": "direct",
                "kind": "rotary_ratio",
                "technology": "direct",
                "ratio": 1.0,
                "efficiency": 1.0,
                "capability_status": "declared",
            }
        ],
        "bindings": [
            {
                "id": "bind",
                "joint": "j_a",
                "actuator": "motor",
                "stages": ["direct"],
            }
        ],
        "coverage_required": True,
    }
    assembly, _ = compile_actuation_program(assembly, program)
    # Manually mark as shared without a second joint — known-fail path.
    assembly.parameter_records["actuation_program"]["compiled"]["shared_actuators"] = [
        "motor"
    ]

    inspect = inspect_actuation_program(assembly)
    assert any(
        item["code"] == "shared_actuator_coupling_unmodeled"
        for item in inspect["missing_evidence"]
    )
    xml, report, _ = compile_articulated(assembly, samples=1500)
    assert report.tendon_count == 0
    assert "<tendon>" not in xml
