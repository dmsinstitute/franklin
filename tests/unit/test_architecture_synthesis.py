"""Intent-level architecture synthesis remains generic and composable."""

from __future__ import annotations

from physical_agent.hardware.architecture_synthesis import synthesize_functional_morphology
from physical_agent.hardware.codesign import CoDesignSpec, compile_codesign


def _intent() -> dict:
    return {
        "id": "branched_machine",
        "name": "Branched machine",
        "root_transform": {
            "position_m": [0.0, 0.0, 0.0],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": False,
        "root": {
            "id": "foundation",
            "span_m": [0.24, 0.0, 0.0],
            "section": {"method": "explicit", "section_m": [0.06, 0.05]},
        },
        "chains": [
            {
                "id": "primary",
                "parent": "foundation",
                "parent_attachment_m": [0.24, 0.0, 0.0],
                "end_offset_m": [0.48, 0.0, 0.0],
                "joints": [
                    {
                        "kind": "revolute",
                        "axis_in_parent": [0.0, 0.0, 1.0],
                        "limits": [-1.0, 1.0],
                    },
                    {
                        "kind": "revolute",
                        "axis_in_parent": [0.0, 1.0, 0.0],
                        "limits": [-0.8, 0.8],
                    },
                ],
                "section": {
                    "method": "bending_screen",
                    "load_force_n": 100.0,
                    "wall_thickness_m": 0.003,
                },
            },
            {
                "id": "auxiliary",
                "parent": "primary",
                "parent_attachment_m": [0.24, 0.0, 0.0],
                "end_offset_m": [0.0, 0.20, 0.0],
                "joints": [
                    {
                        "kind": "revolute",
                        "axis_in_parent": [1.0, 0.0, 0.0],
                        "limits": [-0.5, 0.5],
                    }
                ],
                "section": {"method": "explicit", "section_m": [0.03, 0.03]},
            },
        ],
    }


def test_intent_synthesizes_a_rooted_generic_functional_graph() -> None:
    morphology, report = synthesize_functional_morphology(_intent())

    assert [item.id for item in morphology.segments] == [
        "foundation",
        "primary.link_1",
        "primary.link_2",
        "auxiliary.link_1",
    ]
    assert morphology.segments[-1].parent == "primary.link_2"
    assert report["movable_joint_count"] == 3
    sizing = morphology.segments[1].metadata["architecture_sizing"]
    assert sizing["method"] == "bending_screen"
    assert sizing["status"] == "computed_from_declared_load"
    assert report["physical_validation"] is False


def test_intent_compiles_through_the_existing_coupled_rebuild_loop() -> None:
    specification = CoDesignSpec.model_validate(
        {
            "id": "intent_compiler",
            "name": "Intent compiler",
            "architecture_intent": _intent(),
            "drive_policy": {
                "require_grounded_components": False,
                "default_acceleration_rad_s2": 2.0,
            },
            "maximum_iterations": 3,
            "require_packaging_pass": False,
            "dynamics_validation": {"require_pass": False},
        }
    )

    assembly, report = compile_codesign(specification)

    assert report.converged is True
    assert report.passed is True
    assert len(report.final_selection) == 3
    assert report.structure["architecture_synthesis"]["chain_count"] == 2
    assert report.dynamics["requested"] is True
    assert report.dynamics["evaluated"] is False
    assert "free-standing" in report.dynamics["detail"]
    assert assembly.parameter_records["codesign"]["specification"]["architecture_intent"]
