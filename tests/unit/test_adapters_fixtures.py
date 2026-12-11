from __future__ import annotations

from pathlib import Path

from physical_agent.adapters.fixtures import load_printer_axis_benchmark
from physical_agent.core import (
    check_interface_compatibility,
    find_port,
    load_component,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_printer_axis_inventory_is_grounded_and_complete() -> None:
    benchmark = load_printer_axis_benchmark(REPOSITORY_ROOT)
    assert len(benchmark.components) == 14
    assert len(benchmark.tools) == 3
    assert {component["status"] for component in benchmark.components} == {
        "real_component",
        "manufacturable_custom",
    }
    for component in benchmark.components:
        if component["status"] == "real_component":
            assert component["source_urls"]
            assert component["provenance"]["record_source"]
        else:
            assert component["manufacturing"]["process"]
            assert component["manufacturing"]["material"]
            assert component["manufacturing"]["general_tolerance_m"] > 0


def test_invalid_motor_brackets_are_distinct_exact_failures() -> None:
    benchmark = load_printer_axis_benchmark(REPOSITORY_ROOT)
    failures = {
        variant["expected_validation"]["error_code"]: variant
        for variant in benchmark.invalid_variants
    }
    assert set(failures) == {
        "incompatible_bolt_pattern",
        "insufficient_shaft_clearance",
    }
    nema23 = failures["incompatible_bolt_pattern"]
    assert nema23["interfaces"][0]["parameters"]["square_spacing_m"] == 0.04714
    small_bore = failures["insufficient_shaft_clearance"]
    assert small_bore["interfaces"][0]["parameters"]["center_bore_diameter_m"] == 0.004


def test_core_verifier_accepts_valid_bracket_and_rejects_invalid_variants() -> None:
    motor = load_component(REPOSITORY_ROOT / "components/printer_axis/stepper_motor.json")
    valid = load_component(REPOSITORY_ROOT / "components/printer_axis/motor_bracket.json")
    invalid_pattern = load_component(
        REPOSITORY_ROOT
        / "components/printer_axis/variants/motor_bracket_incompatible_nema23.json"
    )
    invalid_bore = load_component(
        REPOSITORY_ROOT
        / "components/printer_axis/variants/motor_bracket_incompatible_shaft_clearance.json"
    )
    motor_mount = find_port(motor, "mount")
    assert check_interface_compatibility(
        motor_mount, find_port(valid, "motor_mount")
    ).passed
    assert check_interface_compatibility(
        motor_mount, find_port(invalid_pattern, "motor_mount")
    ).code == "incompatible_bolt_pattern"
    assert check_interface_compatibility(
        motor_mount, find_port(invalid_bore, "motor_mount")
    ).code == "insufficient_shaft_clearance"


def test_viewer_scene_matches_component_manifest_with_explicit_aabbs() -> None:
    benchmark = load_printer_axis_benchmark(REPOSITORY_ROOT)
    components = {component["id"]: component for component in benchmark.components}
    objects = {item["id"]: item for item in benchmark.viewer_scene["scene_objects"]}
    assert len(objects) == 14
    assert set(objects) == set(components)
    assert benchmark.viewer_scene["representation"] == "analytic_aabb"
    for component_id, item in objects.items():
        assert item["geometry"]["primitive"] == "box"
        assert item["geometry"]["bounding_box_m"] == components[component_id]["geometry"][
            "bounding_box_m"
        ]
        assert len(item["pose"]["position_m"]) == 3
        assert all(isinstance(value, (int, float)) for value in item["pose"]["position_m"])


def test_repair_is_a_minimal_deterministic_reordering() -> None:
    benchmark = load_printer_axis_benchmark(REPOSITORY_ROOT)
    initial_ids = [item["id"] for item in benchmark.initial_operations["operations"]]
    repaired_ids = [item["id"] for item in benchmark.repaired_operations["operations"]]
    assert sorted(initial_ids) == sorted(repaired_ids)
    assert initial_ids.index("install_safety_cover") < initial_ids.index(
        "tighten_rail_cross_pattern"
    )
    assert repaired_ids.index("tighten_rail_cross_pattern") < repaired_ids.index(
        "install_safety_cover"
    )
    assert benchmark.initial_operations["known_failure"]["failure_code"] == (
        "inaccessible_fastener"
    )
    assert benchmark.repaired_operations["repair"]["repair_code"] == (
        "reorder_cover_after_rail_tightening"
    )


def test_acceptance_thresholds_and_seeds_are_exact() -> None:
    benchmark = load_printer_axis_benchmark(REPOSITORY_ROOT)
    criteria = {
        item["id"]: item for item in benchmark.acceptance_criteria["criteria"]
    }
    assert criteria["rail_parallelism"]["threshold"] == 0.0002
    assert criteria["usable_axis_travel"]["threshold"] == 0.32
    assert criteria["rail_fastener_torque"]["minimum"] == 1.1
    assert criteria["rail_fastener_torque"]["maximum"] == 1.3
    assert criteria["belt_tension"]["minimum"] == 30.0
    assert criteria["belt_tension"]["maximum"] == 40.0
    for criterion_id in (
        "scene_envelope_completeness",
        "scene_support_grounding",
        "scene_drive_train_continuity",
        "scene_render_containment",
    ):
        assert criteria[criterion_id]["verifier"] == "analytic_scene_kinematics"
        assert criteria[criterion_id]["threshold"] is True
        assert criteria[criterion_id]["scope_scene"] == (
            "benchmarks/printer_axis/viewer_scene.json"
        )
    assert benchmark.seeds["master"] == 42017
    assert len(
        {
            value
            for key, value in benchmark.seeds.items()
            if key not in {"schema_version", "seed_policy", "episode_schedule"}
        }
    ) == 11
    assert [item["seed"] for item in benchmark.seeds["episode_schedule"][:6]] == [
        42100,
        42101,
        42102,
        42103,
        42104,
        42105,
    ]
