from __future__ import annotations

import copy
import json
import math

import pytest
from pydantic import ValidationError

from physical_agent.hardware.articulated import compile_articulated
from physical_agent.hardware.articulated_structure import (
    ArticulatedStructureSpec,
    articulated_structure_schema,
    compile_articulated_structure,
)
from physical_agent.hardware.design_session import (
    DesignSessionRegistry,
    replay_design_transcript,
)


def _solid(size: tuple[float, float, float], color: str = "#AAB4C0") -> dict:
    return {
        "shape": "box",
        "size_m": list(size),
        "position_m": [0.0, 0.0, 0.0],
        "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        "color_hex": color,
    }


def _link(link_id: str, size: tuple[float, float, float]) -> dict:
    return {
        "id": link_id,
        "name": link_id.replace("_", " ").title(),
        "material": "6061-T6 aluminium",
        "solids": [_solid(size)],
        "sites": [],
    }


def _x_axis(z_axis: tuple[float, float, float]) -> list[float]:
    return [0.0, 0.0, 1.0] if abs(z_axis[0]) > 0.8 else [1.0, 0.0, 0.0]


def _site(
    site_id: str,
    position: tuple[float, float, float],
    z_axis: tuple[float, float, float],
) -> dict:
    return {
        "id": site_id,
        "position_m": list(position),
        "x_axis": _x_axis(z_axis),
        "z_axis": list(z_axis),
    }


def _branched_spec() -> dict:
    links = {
        item["id"]: item
        for item in (
            _link("base", (0.32, 0.24, 0.10)),
            _link("column", (0.08, 0.08, 0.40)),
            _link("left_arm", (0.34, 0.06, 0.06)),
            _link("right_arm", (0.34, 0.06, 0.06)),
        )
    }
    links["base"]["sites"].append(_site("top", (0, 0, 0.05), (0, 0, 1)))
    links["column"]["sites"].extend(
        [
            _site("bottom", (0, 0, -0.20), (0, 0, -1)),
            _site("left", (0, 0, 0.18), (-1, 0, 0)),
            _site("right", (0, 0, 0.18), (1, 0, 0)),
        ]
    )
    links["left_arm"]["sites"].append(_site("root", (0.17, 0, 0), (1, 0, 0)))
    links["right_arm"]["sites"].append(_site("root", (-0.17, 0, 0), (-1, 0, 0)))
    return {
        "id": "agent_armature",
        "name": "Agent-defined branched armature",
        "description": "Generic test input, not a built-in morphology.",
        "root_link": "base",
        "root_transform": {
            "position_m": [0.0, 0.0, 0.05],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": True,
        "links": list(links.values()),
        "joints": [
            {
                "id": "base_column",
                "parent": "base",
                "parent_site": "top",
                "child": "column",
                "child_site": "bottom",
                "kind": "fixed",
                "limits": [0.0, 0.0],
                "pose": 0.0,
            },
            {
                "id": "column_left",
                "parent": "column",
                "parent_site": "left",
                "child": "left_arm",
                "child_site": "root",
                "kind": "revolute",
                "limits": [-1.2, 1.2],
                "pose": 0.1,
            },
            {
                "id": "column_right",
                "parent": "column",
                "parent_site": "right",
                "child": "right_arm",
                "child_site": "root",
                "kind": "revolute",
                "limits": [-1.2, 1.2],
                "pose": -0.1,
            },
        ],
    }


def _humanoid_shaped_input() -> dict:
    """Generate a large morphology using only the public physical IR."""

    link_map: dict[str, dict] = {}
    joints: list[dict] = []

    def add_link(link_id: str, size: tuple[float, float, float]) -> None:
        link_map[link_id] = _link(link_id, size)

    def connect(
        parent: str,
        child: str,
        parent_position: tuple[float, float, float],
        child_position: tuple[float, float, float],
        axis: tuple[float, float, float],
        *,
        kind: str = "revolute",
        limits: tuple[float, float] = (-1.25, 1.25),
    ) -> None:
        parent_site = f"to_{child}"
        child_site = f"from_{parent}"
        link_map[parent]["sites"].append(_site(parent_site, parent_position, axis))
        link_map[child]["sites"].append(
            _site(child_site, child_position, tuple(-value for value in axis))
        )
        joints.append(
            {
                "id": f"j_{parent}_{child}",
                "parent": parent,
                "parent_site": parent_site,
                "child": child,
                "child_site": child_site,
                "kind": kind,
                "limits": list(limits if kind != "fixed" else (0.0, 0.0)),
                "pose": 0.0,
            }
        )

    add_link("pelvis", (0.30, 0.18, 0.12))
    add_link("torso", (0.30, 0.16, 0.42))
    add_link("neck", (0.09, 0.09, 0.10))
    add_link("head", (0.18, 0.16, 0.22))
    connect("pelvis", "torso", (0, 0, 0.06), (0, 0, -0.21), (0, 0, 1))
    connect("torso", "neck", (0, 0, 0.21), (0, 0, -0.05), (0, 0, 1))
    connect("neck", "head", (0, 0, 0.05), (0, 0, -0.11), (0, 0, 1))

    for side, sign in (("left", 1.0), ("right", -1.0)):
        add_link(f"{side}_thigh", (0.10, 0.11, 0.40))
        add_link(f"{side}_shin", (0.09, 0.10, 0.39))
        add_link(f"{side}_foot", (0.11, 0.25, 0.07))
        connect(
            "pelvis",
            f"{side}_thigh",
            (0.09 * sign, 0, -0.06),
            (0, 0, 0.20),
            (0, 0, -1),
        )
        connect(
            f"{side}_thigh",
            f"{side}_shin",
            (0, 0, -0.20),
            (0, 0, 0.195),
            (0, 0, -1),
        )
        connect(
            f"{side}_shin",
            f"{side}_foot",
            (0, 0, -0.195),
            (0, -0.08, 0.035),
            (0, 0, -1),
        )

        add_link(f"{side}_upper_arm", (0.31, 0.085, 0.085))
        add_link(f"{side}_forearm", (0.28, 0.075, 0.075))
        add_link(f"{side}_palm", (0.16, 0.04, 0.18))
        arm_axis = (sign, 0.0, 0.0)
        connect(
            "torso",
            f"{side}_upper_arm",
            (0.15 * sign, 0, 0.14),
            (-0.155 * sign, 0, 0),
            arm_axis,
        )
        connect(
            f"{side}_upper_arm",
            f"{side}_forearm",
            (0.155 * sign, 0, 0),
            (-0.14 * sign, 0, 0),
            arm_axis,
        )
        connect(
            f"{side}_forearm",
            f"{side}_palm",
            (0.14 * sign, 0, 0),
            (-0.08 * sign, 0, 0),
            arm_axis,
        )

        for digit in range(5):
            parent = f"{side}_palm"
            for segment in range(3):
                child = f"{side}_digit_{digit}_{segment}"
                add_link(child, (0.025, 0.018, 0.045))
                if segment == 0:
                    parent_position = (
                        0.03 * sign,
                        -0.018 + digit * 0.009,
                        0.09,
                    )
                else:
                    parent_position = (0, 0, 0.0225)
                connect(
                    parent,
                    child,
                    parent_position,
                    (0, 0, -0.0225),
                    (0, 0, 1),
                    limits=(-0.1, 1.6),
                )
                parent = child

    return {
        "id": "generated_bipedal_manipulator",
        "name": "Generated bipedal manipulator",
        "description": "Built by a test-side generator through the generic IR.",
        "root_link": "pelvis",
        "root_transform": {
            "position_m": [0.0, 0.0, 0.93],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": True,
        "links": list(link_map.values()),
        "joints": joints,
    }


def test_schema_and_compiler_are_morphology_agnostic() -> None:
    schema = articulated_structure_schema()
    assert schema["title"] == "ArticulatedStructureSpec"
    assert "humanoid" not in json.dumps(schema).lower()

    assembly, report = compile_articulated_structure(_branched_spec())

    assert report["status"] == "pass"
    assert report["root_link"] == "base"
    assert report["link_count"] == 4
    assert report["tree_joint_count"] == 3
    assert report["degree_of_freedom_count"] == 2
    assert report["branch_points"] == ["column"]
    assert report["maximum_depth"] == 2
    assert assembly.solve().keys() == {"base", "column", "left_arm", "right_arm"}
    assert assembly.parameter_records["articulated_structure"]["source_units"] == {
        "length": "m",
        "angle": "rad",
        "mass": "kg",
    }
    joints = {item["joint_id"]: item for item in report["topology"]["joints"]}
    assert joints["column_left"]["axis_in_parent_link"] == pytest.approx([-1.0, 0.0, 0.0])
    assert joints["column_left"]["limit_unit"] == "rad"


def test_optional_closure_is_preserved_but_not_silently_qualified() -> None:
    specification = _branched_spec()
    specification["links"][2]["sites"].append(_site("loop", (-0.17, 0, 0), (0, 0, 1)))
    specification["links"][3]["sites"].append(_site("loop", (0.17, 0, 0), (0, 0, -1)))
    specification["joints"].append(
        {
            "id": "arm_cross_link",
            "parent": "left_arm",
            "parent_site": "loop",
            "child": "right_arm",
            "child_site": "loop",
            "kind": "fixed",
            "role": "closure",
            "limits": [0.0, 0.0],
            "pose": 0.0,
        }
    )

    assembly, report = compile_articulated_structure(specification)
    closure = next(item for item in report["topology"]["joints"] if item["role"] == "closure")
    assert report["closure_joint_count"] == 1
    assert closure["joint_id"] == "arm_cross_link"
    assert (
        assembly.parameter_records["articulated_structure"]["closure_analysis_status"] == "not_run"
    )
    assert "closure_kinematics_unverified" in {item["code"] for item in report["missing_evidence"]}


def test_generated_humanoid_scale_input_compiles_to_real_articulated_mjcf() -> None:
    specification = _humanoid_shaped_input()
    assembly, report = compile_articulated_structure(specification)

    assert len(specification["links"]) == 46
    assert report["link_count"] == 46
    assert report["tree_joint_count"] == 45
    assert report["degree_of_freedom_count"] == 45
    assert {"pelvis", "torso", "left_palm", "right_palm"} <= set(report["branch_points"])
    assert report["maximum_depth"] >= 7
    assert report["simulation_readiness"] == "estimated_rigid_body"

    model_xml, compile_report, local_frames = compile_articulated(
        assembly,
        samples=1_000,
    )
    assert compile_report.geom_count == 46
    assert compile_report.mass_kg > 0.0
    assert len(local_frames) == 46
    assert model_xml.count("<joint ") == 45
    assert '<body name="left_digit_4_2"' in model_xml
    assert '<body name="right_foot"' in model_xml
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(model_xml)
    assert model.njnt == 45
    assert model.nbody == 47  # world plus one body per generated link


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda spec: spec["joints"].append(
                {
                    **spec["joints"][1],
                    "id": "second_left_parent",
                    "parent": "base",
                    "parent_site": "top",
                }
            ),
            "more than one tree parent",
        ),
        (
            lambda spec: spec["joints"][1].update(pose=math.pi),
            "outside",
        ),
        (
            lambda spec: spec["links"][1]["sites"][0].update(x_axis=[0.0, 0.0, 2.0]),
            "parallel",
        ),
        (
            lambda spec: spec["joints"][0].update(
                parent="left_arm",
                parent_site="root",
            ),
            "cycle",
        ),
    ],
)
def test_invalid_physical_ir_is_rejected(mutation, message: str) -> None:
    specification = _branched_spec()
    mutation(specification)
    with pytest.raises(ValidationError, match=message):
        ArticulatedStructureSpec.model_validate(specification)


def test_session_compile_is_atomic_undoable_and_replayable(tmp_path) -> None:
    registry = DesignSessionRegistry(tmp_path)
    session = registry.create()
    result = session.compile_articulated_structure(_branched_spec())
    accepted_hash = session.scene_sha256()

    assert result["atomic"] is True
    assert result["scene_changed"] is True
    assert session.editor.can_undo is True

    invalid = copy.deepcopy(_branched_spec())
    invalid["joints"][1]["pose"] = 9.0
    with pytest.raises(ValidationError):
        session.compile_articulated_structure(invalid)
    assert session.scene_sha256() == accepted_hash
    assert session.calls[-1].ok is False

    transcript_path = tmp_path / "structure_episode.json"
    saved = session.save_transcript(path=transcript_path, recorded_by="scripted")
    replayed = replay_design_transcript(transcript_path, workspace=tmp_path)
    assert saved["call_count"] == 2
    assert replayed["ok"] is True
    assert replayed["final_scene_sha256"] == accepted_hash

    session.undo()
    assert not session.editor.assembly.instances
