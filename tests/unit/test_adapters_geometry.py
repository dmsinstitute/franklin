from __future__ import annotations

import json
from pathlib import Path

from physical_agent.adapters.fixtures import (
    load_printer_axis_benchmark,
    verify_printer_axis_adapters,
)
from physical_agent.adapters.geometry import (
    AABBClearanceAdapter,
    DeterministicSceneAdapter,
)
from physical_agent.adapters.motion import DeterministicReachabilityAdapter
from physical_agent.adapters.physics import DeterministicPhysicsAdapter
from physical_agent.adapters.types import (
    AxisAlignedBoundingBox,
    ReachabilityQuery,
    RobotWorkspace,
    SceneObject,
    Vector3,
)
from physical_agent.core.models import Component

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def _box(object_id: str, center: tuple[float, float, float]) -> SceneObject:
    return SceneObject(
        object_id=object_id,
        bounds=AxisAlignedBoundingBox.from_center_size(center, (0.01, 0.01, 0.01)),
    )


def test_scene_adapter_accepts_core_component_and_sorts_objects() -> None:
    component = Component.model_validate(
        {
            "id": "rail",
            "kind": "linear_rail",
            "manufacturer": "Example",
            "part_number": "R-1",
            "status": "real_component",
            "geometry": {
                "mass_kg": 0.1,
                "frame": "component_origin",
                "bounding_box_m": [0.4, 0.012, 0.008],
                "center_m": [0.2, 0.0, 0.024],
            },
            "interfaces": [],
            "provenance": {
                "record_source": "test",
                "geometry_source": "test",
                "physical_validation": False,
            },
        }
    )
    scene = DeterministicSceneAdapter().build_scene(
        [_box("z-fixture", (1.0, 0.0, 0.0)), component],
        seed=7,
    )
    assert [item.object_id for item in scene.objects] == ["rail", "z-fixture"]
    assert scene.objects[0].bounds.size_m == Vector3(0.4, 0.012, 0.008)
    assert scene.seed == 7


def test_aabb_clearance_reports_interference_and_ignored_contacts() -> None:
    objects = (
        _box("a", (0.0, 0.0, 0.0)),
        _box("b", (0.009, 0.0, 0.0)),
        _box("c", (0.03, 0.0, 0.0)),
    )
    scene = DeterministicSceneAdapter().build_scene(objects, seed=13)
    report = AABBClearanceAdapter().check(scene, 0.015)
    assert report.passed is False
    assert [(finding.object_a, finding.object_b, finding.status) for finding in report.findings] == [
        ("a", "b", "interference"),
        ("b", "c", "insufficient_clearance"),
    ]

    ignored = AABBClearanceAdapter().check(
        scene,
        0.005,
        ignored_pairs=[("b", "a")],
    )
    assert ignored.passed is True
    assert ignored.ignored_pair_count == 1
    assert ignored.minimum_observed_clearance_m == 0.011


def test_physics_style_adapter_returns_typed_deterministic_output() -> None:
    records = [
        {
            "id": "left",
            "kind": "fixture",
            "geometry": {"bounding_box_m": [0.01, 0.01, 0.01]},
            "pose": {"position_m": [0.0, 0.0, 0.0]},
        },
        {
            "id": "right",
            "kind": "component",
            "geometry": {"bounding_box_m": [0.01, 0.01, 0.01]},
            "pose": {"position_m": [0.03, 0.0, 0.0]},
        },
    ]
    result = DeterministicPhysicsAdapter().build_and_check(
        records,
        seed=31,
        minimum_clearance_m=0.01,
    )
    assert result.passed is True
    assert result.as_dict()["backend"] == "analytic_aabb"
    assert result.as_dict() == DeterministicPhysicsAdapter().build_and_check(
        records,
        seed=31,
        minimum_clearance_m=0.01,
    ).as_dict()


def test_reachability_has_explicit_out_of_workspace_reason() -> None:
    adapter = DeterministicReachabilityAdapter(
        [
            RobotWorkspace(
                arm_id="arm",
                shoulder_position_m=Vector3(0.0, 0.0, 0.3),
                minimum_reach_m=0.1,
                maximum_reach_m=0.5,
                minimum_z_m=0.0,
                maximum_z_m=0.6,
            )
        ],
        seed=41,
    )
    result = adapter.check(
        ReachabilityQuery("far_target", target_m=Vector3(1.0, 0.0, 0.3))
    )
    assert result.reachable is False
    assert result.reason_code == "outside_radial_workspace"
    assert result.seed == 41


def test_printer_axis_before_after_report_matches_golden() -> None:
    benchmark = load_printer_axis_benchmark(REPOSITORY_ROOT)
    first = verify_printer_axis_adapters(benchmark)
    second = verify_printer_axis_adapters(benchmark)
    golden = json.loads(
        (REPOSITORY_ROOT / "tests/golden/printer_axis_adapter_report.json").read_text()
    )
    assert first.passed is True
    assert first.as_dict() == second.as_dict()
    assert first.as_dict() == golden
    assert first.as_dict()["checks"]["initial_fastener_access"]["blocked_by"] == [
        "rail_end_safety_cover_generated_v1"
    ]
    assert first.as_dict()["checks"]["repaired_fastener_access"]["accessible"] is True
    clearance = first.as_dict()["checks"]["repaired_scene_clearance"]
    assert clearance["passed"] is True
    assert clearance["checked_pair_count"] > 0
    assert clearance["minimum_observed_clearance_m"] >= 0.002
