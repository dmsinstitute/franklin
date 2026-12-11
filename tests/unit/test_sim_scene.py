from __future__ import annotations

import pytest

from physical_agent.sim import BlockMoveScene, Interval


def test_default_scene_compiles_to_mjcf() -> None:
    mujoco = pytest.importorskip("mujoco")
    scene = BlockMoveScene()
    model = mujoco.MjModel.from_xml_string(scene.to_mjcf())
    assert model.nbody > 1
    # 3 gantry slides + 2 fingers + 6 free-joint DOF for the block.
    assert model.nv == 11


def test_interval_rejects_inverted_bounds() -> None:
    with pytest.raises(ValueError):
        Interval(low=1.0, high=0.0)


def test_gripper_must_be_wider_than_the_block() -> None:
    with pytest.raises(ValueError, match="finger_open_m"):
        BlockMoveScene(finger_open_m=0.02, block_half_extent_m=0.015)


def test_container_must_be_wider_than_the_block() -> None:
    with pytest.raises(ValueError, match="container interior"):
        BlockMoveScene(container_interior_half_x_m=0.01)


def test_container_interior_bounds_match_parameters() -> None:
    scene = BlockMoveScene()
    bound_x, bound_y, bound_z = scene.container_interior_bounds()
    center_x, center_y = scene.container_center_xy_m
    assert bound_x.low == pytest.approx(center_x - scene.container_interior_half_x_m)
    assert bound_x.high == pytest.approx(center_x + scene.container_interior_half_x_m)
    assert bound_y.low == pytest.approx(center_y - scene.container_interior_half_y_m)
    assert bound_z.low == pytest.approx(scene.container_floor_z_m)
    assert bound_z.high == pytest.approx(
        scene.container_floor_z_m + scene.container_wall_height_m
    )


def test_grasp_height_centres_pads_on_the_object() -> None:
    scene = BlockMoveScene()
    grasp_z = scene.grasp_tcp_z_m(scene.block_rest_z_m)
    # The pads hang below the TCP by exactly the pad-centre offset.
    assert grasp_z - scene.pad_center_offset_m == pytest.approx(scene.block_rest_z_m)
    assert scene.slide_z_range_m.contains(grasp_z)


def test_transit_height_clears_the_container_walls() -> None:
    scene = BlockMoveScene()
    carried_block_bottom = (
        scene.transit_tcp_z_m
        - scene.pad_center_offset_m
        - scene.block_half_extent_m
    )
    wall_top = scene.container_floor_z_m + scene.container_wall_height_m
    assert carried_block_bottom > wall_top
    assert scene.slide_z_range_m.contains(scene.transit_tcp_z_m)


def test_workspace_containment_uses_joint_ranges() -> None:
    scene = BlockMoveScene()
    assert scene.workspace_contains(0.20, 0.0, 0.10)
    assert not scene.workspace_contains(0.20, -0.30, 0.10)
    assert not scene.workspace_contains(0.60, 0.0, 0.10)
    assert not scene.workspace_contains(0.20, 0.0, 0.90)


def test_content_hash_is_stable_and_parameter_sensitive() -> None:
    first = BlockMoveScene()
    assert first.content_sha256 == BlockMoveScene().content_sha256
    moved = BlockMoveScene(container_center_xy_m=(0.30, -0.10))
    assert moved.content_sha256 != first.content_sha256


def test_manifest_records_units_and_hashes() -> None:
    manifest = BlockMoveScene().as_manifest()
    assert manifest["length_unit"] == "m"
    assert manifest["frame"] == "table_top_z0"
    assert len(manifest["mjcf_sha256"]) == 64
    assert len(manifest["parameters_sha256"]) == 64
    assert set(manifest["workspace_m"]) == {"x", "y", "z"}


def test_obstacle_appears_in_mjcf_only_when_enabled() -> None:
    assert "obstacle_geom" not in BlockMoveScene().to_mjcf()
    assert "obstacle_geom" in BlockMoveScene(obstacle_enabled=True).to_mjcf()
