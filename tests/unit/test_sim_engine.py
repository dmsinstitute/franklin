from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.sim import BlockMoveScene, MuJoCoEngine, SimulationError


@pytest.fixture(scope="module")
def scene() -> BlockMoveScene:
    return BlockMoveScene()


def test_backend_report_pins_the_engine(scene: BlockMoveScene) -> None:
    report = MuJoCoEngine(scene).backend_report()
    assert report["backend"] == "mujoco"
    assert report["backend_version"]
    assert len(report["mjcf_sha256"]) == 64
    assert report["scene_parameters_sha256"] == scene.content_sha256
    assert report["timestep_s"] == pytest.approx(scene.timestep_s)


def test_reset_places_the_block_at_its_start_pose(scene: BlockMoveScene) -> None:
    observed = MuJoCoEngine(scene).reset(seed=1)
    x, y, z = observed.body("block").pose.position_m
    start_x, start_y = scene.block_start_xy_m
    assert x == pytest.approx(start_x, abs=1e-3)
    assert y == pytest.approx(start_y, abs=1e-3)
    # The block rests on the table under gravity rather than at an authored z.
    assert z == pytest.approx(scene.block_rest_z_m, abs=1e-3)
    assert observed.body("block").speed_m_s < 0.01


def test_reset_is_deterministic_for_a_seed(scene: BlockMoveScene) -> None:
    first = MuJoCoEngine(scene).reset(seed=5)
    second = MuJoCoEngine(scene).reset(seed=5)
    assert first.as_dict() == second.as_dict()


def test_jitter_is_seed_dependent_and_reproducible(scene: BlockMoveScene) -> None:
    a = MuJoCoEngine(scene).reset(seed=5, block_position_jitter_m=0.02)
    b = MuJoCoEngine(scene).reset(seed=5, block_position_jitter_m=0.02)
    c = MuJoCoEngine(scene).reset(seed=6, block_position_jitter_m=0.02)
    assert a.as_dict() == b.as_dict()
    assert a.body("block").pose.position_m != c.body("block").pose.position_m


def test_step_advances_simulated_time(scene: BlockMoveScene) -> None:
    engine = MuJoCoEngine(scene)
    before = engine.reset(seed=1)
    after = engine.step(50)
    assert after.sim_time_s > before.sim_time_s
    assert after.step_count == before.step_count + 50


def test_step_rejects_non_positive_counts(scene: BlockMoveScene) -> None:
    engine = MuJoCoEngine(scene)
    engine.reset(seed=1)
    with pytest.raises(SimulationError):
        engine.step(0)


def test_command_rejects_targets_outside_joint_range(scene: BlockMoveScene) -> None:
    engine = MuJoCoEngine(scene)
    engine.reset(seed=1)
    with pytest.raises(SimulationError, match="slide_y"):
        engine.command(y_m=-0.90)
    with pytest.raises(SimulationError, match="gripper opening"):
        engine.command(gripper_opening_m=0.5)


def test_gravity_settles_an_unsupported_block(scene: BlockMoveScene) -> None:
    """A dropped block falls: the engine, not the caller, owns the outcome."""

    engine = MuJoCoEngine(scene)
    engine.reset(seed=1)
    address = engine._model.jnt_qposadr[engine._block_joint]  # noqa: SLF001
    # Drop it over clear table, away from the parked gantry and the container.
    engine._data.qpos[address + 0] = 0.30  # noqa: SLF001
    engine._data.qpos[address + 1] = 0.02  # noqa: SLF001
    engine._data.qpos[address + 2] = 0.30  # noqa: SLF001
    engine._data.qvel[:] = 0.0  # noqa: SLF001
    observed = engine.step(1500)
    assert observed.body("block").pose.position_m[2] == pytest.approx(
        scene.block_rest_z_m, abs=2e-3
    )


def test_step_until_reports_non_convergence(scene: BlockMoveScene) -> None:
    engine = MuJoCoEngine(scene)
    engine.reset(seed=1)
    _, converged = engine.step_until(lambda state: False, max_steps=20)
    assert converged is False


def test_observation_reports_contacts_and_tracked_bodies(
    scene: BlockMoveScene,
) -> None:
    observed = MuJoCoEngine(scene).reset(seed=1)
    assert {"block", "container", "table"} <= set(observed.bodies)
    # The block rests on the table, so that contact must be measured.
    assert observed.touching("block_geom", "table_top")
    assert observed.gripper.opening_m == pytest.approx(scene.finger_open_m, abs=2e-3)
