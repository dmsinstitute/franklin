from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.sim import BlockMoveScene
from physical_agent.sim.planning import PathValidator, TransitHeightPlanner


@pytest.fixture(scope="module")
def barrier_scene() -> BlockMoveScene:
    return BlockMoveScene(barrier_enabled=True)


def test_open_space_path_is_clear() -> None:
    scene = BlockMoveScene()
    check = PathValidator(scene).check(
        [(0.14, 0.10, 0.20), (0.34, -0.10, 0.20)],
        gripper_opening_m=scene.finger_open_m,
        block_position_m=(0.14, 0.10, scene.block_rest_z_m),
        carried=False,
    )
    assert check.collision_free is True
    assert check.sample_count > 1
    assert check.first_collision is None


def test_a_barrier_on_the_route_is_detected(barrier_scene: BlockMoveScene) -> None:
    check = PathValidator(barrier_scene).check(
        [(0.14, 0.10, 0.126), (0.34, -0.10, 0.126)],
        gripper_opening_m=barrier_scene.finger_open_m,
        block_position_m=(0.14, 0.10, barrier_scene.block_rest_z_m),
        carried=False,
    )
    assert check.collision_free is False
    assert check.first_collision is not None
    assert "barrier_geom" in check.blocking_geoms
    assert 0.0 <= check.first_collision.fraction <= 1.0


def test_lifting_over_the_barrier_clears_it(barrier_scene: BlockMoveScene) -> None:
    check = PathValidator(barrier_scene).check(
        [(0.14, 0.10, 0.26), (0.34, -0.10, 0.26)],
        gripper_opening_m=barrier_scene.finger_open_m,
        block_position_m=(0.14, 0.10, barrier_scene.block_rest_z_m),
        carried=False,
    )
    assert check.collision_free is True


def test_a_carried_payload_is_included_in_the_sweep(
    barrier_scene: BlockMoveScene,
) -> None:
    """The tool can clear an obstacle while the object it carries does not."""

    validator = PathValidator(barrier_scene)
    barrier_top = 2 * barrier_scene.barrier_half_extent_m[2]
    # Chosen so the pads clear the barrier but a hanging block does not:
    #   pad bottom   = z - max_carry_sag        > barrier_top
    #   block bottom = z - max_carry_sag - half < barrier_top
    height = barrier_top + barrier_scene.max_carry_sag_m + 0.008
    assert height - barrier_scene.max_carry_sag_m > barrier_top
    assert (
        height - barrier_scene.max_carry_sag_m - barrier_scene.block_half_extent_m
        < barrier_top
    )
    waypoints = [(0.14, 0.10, height), (0.34, -0.10, height)]

    empty = validator.check(
        waypoints,
        gripper_opening_m=0.024,
        block_position_m=(0.14, 0.10, barrier_scene.block_rest_z_m),
        carried=False,
    )
    carrying = validator.check(
        waypoints,
        gripper_opening_m=0.024,
        block_position_m=(0.14, 0.10, height - barrier_scene.max_carry_sag_m),
        carried=True,
        carried_offset_m=(0.0, 0.0, -barrier_scene.max_carry_sag_m),
    )
    assert empty.collision_free is True
    assert carrying.collision_free is False
    assert "barrier_geom" in carrying.blocking_geoms


def test_grasp_contacts_are_not_reported_as_collisions() -> None:
    scene = BlockMoveScene()
    check = PathValidator(scene).check(
        [(0.14, 0.10, 0.20), (0.14, 0.10, 0.21)],
        gripper_opening_m=0.024,
        block_position_m=(0.14, 0.10, 0.20 - scene.max_carry_sag_m),
        carried=True,
        carried_offset_m=(0.0, 0.0, -scene.max_carry_sag_m),
    )
    assert check.collision_free is True


def test_path_validator_rejects_degenerate_input() -> None:
    validator = PathValidator(BlockMoveScene())
    with pytest.raises(ValueError, match="at least two waypoints"):
        validator.check(
            [(0.1, 0.1, 0.1)],
            gripper_opening_m=0.05,
            block_position_m=(0.1, 0.1, 0.015),
            carried=False,
        )
    with pytest.raises(ValueError, match="step_m must be positive"):
        validator.check(
            [(0.1, 0.1, 0.1), (0.2, 0.1, 0.1)],
            gripper_opening_m=0.05,
            block_position_m=(0.1, 0.1, 0.015),
            carried=False,
            step_m=0.0,
        )


def test_checking_does_not_disturb_the_live_simulation(
    barrier_scene: BlockMoveScene,
) -> None:
    """The validator owns a private model; planning must not move the world."""

    from physical_agent.sim import MuJoCoEngine

    engine = MuJoCoEngine(barrier_scene)
    before = engine.reset(seed=17).as_dict()
    PathValidator(barrier_scene).check(
        [(0.14, 0.10, 0.126), (0.34, -0.10, 0.126)],
        gripper_opening_m=0.05,
        block_position_m=(0.14, 0.10, 0.015),
        carried=False,
    )
    assert engine.observe().as_dict() == before


# --- transit-height search ------------------------------------------- #


def test_search_finds_a_height_that_clears_the_barrier(
    barrier_scene: BlockMoveScene,
) -> None:
    planner = TransitHeightPlanner(barrier_scene)
    height, attempts = planner.lowest_clear_height(
        (0.14, 0.10, 0.059),
        barrier_scene.container_center_xy_m,
        release_z_m=barrier_scene.release_tcp_z_m(),
        gripper_opening_m=0.024,
        block_position_m=(0.14, 0.10, 0.043),
        carried=True,
    )
    assert height is not None
    barrier_top = 2 * barrier_scene.barrier_half_extent_m[2]
    carried_bottom = (
        height - barrier_scene.max_carry_sag_m - barrier_scene.block_half_extent_m
    )
    assert carried_bottom > barrier_top, "the carried block must clear the barrier"
    assert barrier_scene.slide_z_range_m.contains(height)
    assert len(attempts) > 1, "the search must actually reject lower heights"
    assert attempts[0].collision_free is False


def test_search_returns_none_when_nothing_clears() -> None:
    """A barrier taller than the workspace has no answer; say so."""

    scene = BlockMoveScene(
        barrier_enabled=True, barrier_half_extent_m=(0.006, 0.09, 0.30)
    )
    height, attempts = TransitHeightPlanner(scene).lowest_clear_height(
        (0.14, 0.10, 0.059),
        scene.container_center_xy_m,
        release_z_m=scene.release_tcp_z_m(),
        gripper_opening_m=0.024,
        block_position_m=(0.14, 0.10, 0.043),
        carried=True,
    )
    assert height is None
    assert attempts and all(item.collision_free is False for item in attempts)


def test_nominal_scene_needs_no_lift_above_its_default() -> None:
    scene = BlockMoveScene()
    height, _ = TransitHeightPlanner(scene).lowest_clear_height(
        (0.14, 0.10, 0.059),
        scene.container_center_xy_m,
        release_z_m=scene.release_tcp_z_m(),
        gripper_opening_m=0.024,
        block_position_m=(0.14, 0.10, 0.043),
        carried=True,
    )
    assert height is not None
    assert height <= scene.transit_tcp_z_m + 0.02


def test_release_height_is_consistent_with_the_carry_model() -> None:
    """The height placement commands and the height clearance checks agree."""

    scene = BlockMoveScene()
    release_z = scene.release_tcp_z_m()
    carried_bottom = (
        release_z - scene.max_carry_sag_m - scene.block_half_extent_m
    )
    assert carried_bottom > scene.container_floor_z_m
    _, _, bound_z = scene.container_interior_bounds()
    assert bound_z.contains(release_z - scene.max_carry_sag_m)
