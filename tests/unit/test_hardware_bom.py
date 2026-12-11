from __future__ import annotations

import json

import pytest

from physical_agent.hardware import build_gantry_bom
from physical_agent.sim import BlockMoveScene


@pytest.fixture(scope="module")
def bom():
    return build_gantry_bom()


def test_bom_is_substantial_and_categorised(bom) -> None:
    assert bom.line_count >= 25
    assert set(bom.by_category()) == {
        "actuation",
        "consumables",
        "electronics",
        "end_effector",
        "fasteners",
        "linear_motion",
        "structure",
        "transmission",
    }


def test_bom_asserts_no_price_vendor_or_url(bom) -> None:
    """Unverified commercial data must stay visibly missing, not invented."""

    for part in bom.parts:
        assert part.sourcing.status == "unsourced"
        assert part.sourcing.vendor is None
        assert part.sourcing.vendor_part_number is None
        assert part.sourcing.product_url is None
        assert part.sourcing.unit_price is None
        assert part.physical_validation is False

    payload = bom.as_dict()
    assert payload["summary"]["total_cost"] is None
    assert payload["summary"]["total_cost_status"] == "missing"

    # Nothing anywhere in the serialised list looks like a link or a price.
    text = json.dumps(payload)
    assert "http://" not in text
    assert "https://" not in text


def test_bom_lines_cite_grounded_catalogue_examples(bom) -> None:
    rail = next(item for item in bom.parts if item.id == "rail_x")
    assert rail.catalogue_builder == "linear_rail"
    assert rail.catalogue_examples
    assert rail.catalogue_examples[0]["manufacturer"] == "HIWIN"
    assert rail.sourcing.status == "unsourced"
    assert rail.sourcing.vendor is None

    motor = next(item for item in bom.parts if item.id == "stepper_nema17")
    assert motor.catalogue_builder == "stepper_motor"
    assert any(
        "StepperOnline" in (ex.get("manufacturer") or "")
        for ex in motor.catalogue_examples
    )

    bracket = next(item for item in bom.parts if item.id == "corner_bracket_2020")
    assert bracket.catalogue_builder == "corner_bracket"
    assert bracket.catalogue_examples
    assert bracket.catalogue_examples[0]["part_number"] == "HBLFSN5"
    assert bracket.sourcing.status == "unsourced"

    driver = next(item for item in bom.parts if item.id == "stepper_driver")
    assert driver.catalogue_examples[0]["part_number"] == "TMC2209 V1.2"


def test_rail_lengths_are_derived_from_axis_travel(bom) -> None:
    scene = BlockMoveScene()
    travel_x = scene.slide_x_range_m.high - scene.slide_x_range_m.low
    rail = next(item for item in bom.parts if item.id == "rail_x")

    assert rail.derivation == "derived_from_scene"
    length_m = float(rail.specification.split("MGN12, ")[1].split(" m")[0])
    assert length_m > travel_x, "a rail must be longer than the travel it serves"
    assert length_m < travel_x + 0.15, "and not absurdly longer"


def test_belt_length_covers_two_runs_plus_wrap(bom) -> None:
    belt = next(item for item in bom.parts if item.id == "belt_gt2")
    scene = BlockMoveScene()
    travel = (scene.slide_x_range_m.high - scene.slide_x_range_m.low) + (
        scene.slide_y_range_m.high - scene.slide_y_range_m.low
    )
    assert belt.unit == "m"
    assert belt.quantity > 2 * travel


def test_a_larger_machine_needs_more_material() -> None:
    """The list tracks the machine; it is not a fixed table."""

    from physical_agent.sim.scene import Interval

    small = build_gantry_bom(BlockMoveScene())
    large = build_gantry_bom(
        BlockMoveScene(slide_x_range_m=Interval(low=0.05, high=0.95))
    )

    def quantity(bom, part_id: str) -> float:
        return next(item.quantity for item in bom.parts if item.id == part_id)

    assert quantity(large, "belt_gt2") > quantity(small, "belt_gt2")
    assert large.scene_parameters_sha256 != small.scene_parameters_sha256
    small_rail = next(item for item in small.parts if item.id == "rail_x")
    large_rail = next(item for item in large.parts if item.id == "rail_x")
    assert large_rail.specification != small_rail.specification


def test_grip_force_is_derived_from_friction_not_weight() -> None:
    """Sizing a grip by payload weight alone would under-spec it."""

    scene = BlockMoveScene()
    gripper = next(
        item for item in build_gantry_bom(scene).parts if item.id == "gripper_servo"
    )
    force_n = float(
        gripper.specification.split(">= ")[1].split(" N")[0]
    )
    weight_n = scene.block_mass_kg * 9.81

    assert force_n > weight_n, "grip force must exceed payload weight"
    assert "mu=" in gripper.derivation_note, "the friction assumption must be stated"
    assert "estimated" in gripper.derivation_note


def test_heavier_payload_requires_more_grip() -> None:
    light = build_gantry_bom(BlockMoveScene(block_mass_kg=0.05))
    heavy = build_gantry_bom(BlockMoveScene(block_mass_kg=0.50))

    def force(bom) -> float:
        part = next(item for item in bom.parts if item.id == "gripper_servo")
        return float(part.specification.split(">= ")[1].split(" N")[0])

    assert force(heavy) > force(light) * 5


def test_gripper_opening_matches_the_simulated_gripper(bom) -> None:
    scene = BlockMoveScene()
    gripper = next(item for item in bom.parts if item.id == "gripper_servo")
    assert f"{scene.finger_open_m * 1000:.0f} mm" in gripper.specification


def test_one_stepper_and_one_endstop_per_axis(bom) -> None:
    assert next(
        item.quantity for item in bom.parts if item.id == "stepper_nema17"
    ) == 3
    assert next(
        item.quantity for item in bom.parts if item.id == "limit_switch"
    ) == 3


def test_emergency_stop_is_present_and_not_substitutable(bom) -> None:
    """Safety hardware is architecture, not a preference."""

    estop = next(item for item in bom.parts if item.id == "estop")
    assert estop.substitutable is False
    assert "normally closed" in estop.specification
    assert "software" in estop.derivation_note


def test_markdown_renders_every_line_and_states_the_caveat(bom) -> None:
    text = bom.to_markdown()
    assert "No vendor, price, or availability is asserted" in text
    for part in bom.parts:
        assert part.description in text


def test_bom_hash_is_stable_and_parameter_sensitive() -> None:
    assert build_gantry_bom().content_sha256 == build_gantry_bom().content_sha256
    changed = build_gantry_bom(BlockMoveScene(block_mass_kg=0.2))
    assert changed.content_sha256 != build_gantry_bom().content_sha256
