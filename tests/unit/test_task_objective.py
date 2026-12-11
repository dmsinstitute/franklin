from __future__ import annotations

import pytest

from physical_agent.sim import BlockMoveScene
from physical_agent.sim.state import (
    BodyState,
    ContactSummary,
    GripperState,
    ObservedState,
    Pose,
)
from physical_agent.task import BlockInContainerObjective
from physical_agent.task.capabilities import (
    capability_catalogue,
    observation_digest,
    scene_capabilities,
    validate_plan,
)


def _state(
    position: tuple[float, float, float],
    *,
    speed: float = 0.0,
    held: bool = False,
) -> ObservedState:
    contacts = []
    if held:
        contacts = [
            ContactSummary(
                geom_a="block_geom", geom_b="finger_left_pad", normal_force_n=2.0
            ),
            ContactSummary(
                geom_a="block_geom", geom_b="finger_right_pad", normal_force_n=2.0
            ),
        ]
    return ObservedState(
        sim_time_s=1.0,
        step_count=100,
        tcp_position_m=(0.2, 0.0, 0.1),
        joint_positions_m={"slide_x": 0.2, "slide_y": 0.0, "slide_z": 0.1},
        gripper=GripperState(
            opening_m=0.05, left_pad_contact=held, right_pad_contact=held
        ),
        bodies={
            "block": BodyState(
                body="block",
                pose=Pose(position_m=position, quaternion_wxyz=(1.0, 0.0, 0.0, 0.0)),
                linear_velocity_m_s=(speed, 0.0, 0.0),
                angular_velocity_rad_s=(0.0, 0.0, 0.0),
            )
        },
        contacts=contacts,
    )


@pytest.fixture()
def scene() -> BlockMoveScene:
    return BlockMoveScene()


def test_objective_passes_for_a_settled_released_block_inside(
    scene: BlockMoveScene,
) -> None:
    report = BlockInContainerObjective().evaluate(scene, _state((0.34, -0.10, 0.02)))
    assert report.passed is True
    assert all(item.passed for item in report.checks)


def test_objective_fails_when_the_block_is_outside(scene: BlockMoveScene) -> None:
    report = BlockInContainerObjective().evaluate(scene, _state((0.14, 0.10, 0.015)))
    assert report.passed is False
    failed = {item.name for item in report.checks if not item.passed}
    assert "block_inside_container_x" in failed
    assert "block_inside_container_y" in failed


def test_objective_fails_while_the_block_is_still_moving(
    scene: BlockMoveScene,
) -> None:
    report = BlockInContainerObjective().evaluate(
        scene, _state((0.34, -0.10, 0.02), speed=0.5)
    )
    assert report.passed is False
    assert "block_at_rest" in {item.name for item in report.checks if not item.passed}


def test_objective_fails_while_the_gripper_still_holds_the_block(
    scene: BlockMoveScene,
) -> None:
    report = BlockInContainerObjective().evaluate(
        scene, _state((0.34, -0.10, 0.02), held=True)
    )
    assert report.passed is False
    assert "block_released" in {item.name for item in report.checks if not item.passed}


def test_objective_records_measured_evidence(scene: BlockMoveScene) -> None:
    report = BlockInContainerObjective().evaluate(scene, _state((0.34, -0.10, 0.02)))
    assert report.evidence["block_position_m"] == [0.34, -0.10, 0.02]
    assert report.evidence["units"] == "SI"
    assert "container_interior_bounds_m" in report.evidence


def test_capability_catalogue_covers_every_operation_kind() -> None:
    catalogue = {item["name"] for item in capability_catalogue()}
    assert catalogue == {"move_tcp", "set_gripper", "grasp_block", "place_block"}
    for item in capability_catalogue():
        assert item["description"]
        assert item["input_schema"]["type"] == "object"
        assert item["failure_modes"]


def test_scene_capabilities_expose_limits(scene: BlockMoveScene) -> None:
    capabilities = scene_capabilities(scene)
    assert capabilities["workspace_m"]["y"]["low"] == scene.slide_y_range_m.low
    assert capabilities["gripper"]["maximum_opening_m"] == scene.finger_open_m
    assert capabilities["object"]["body"] == "block"


def test_validate_plan_rejects_unknown_and_empty_plans() -> None:
    with pytest.raises(ValueError, match="at least one operation"):
        validate_plan([])
    with pytest.raises(ValueError, match="unknown operation kind"):
        validate_plan([{"kind": "teleport", "operation_id": "x"}])


def test_validate_plan_rejects_malformed_parameters() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        validate_plan([{"kind": "move_tcp", "operation_id": "m", "x_m": "left"}])


def test_validate_plan_normalises_a_valid_plan() -> None:
    plan = validate_plan(
        [{"kind": "move_tcp", "operation_id": "m", "x_m": 0.2, "y_m": 0.0, "z_m": 0.1}]
    )
    assert plan[0]["kind"] == "move_tcp"
    assert plan[0]["position_tolerance_m"] > 0


def test_observation_digest_is_json_friendly() -> None:
    digest = observation_digest(_state((0.34, -0.10, 0.02), held=True))
    assert digest["gripper_pads_loaded"] is True
    assert digest["bodies"]["block"]["position_m"] == [0.34, -0.10, 0.02]
    assert digest["contacts"][0]["a"] == "block_geom"
