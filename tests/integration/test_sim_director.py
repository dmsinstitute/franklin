from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.sim import (
    AssemblyMotionAction,
    BlockMoveScene,
    SimulationDirector,
    SimulationDirectorError,
    TaskPlanAction,
    authored_assembly_contract,
    block_move_contract,
)
from physical_agent.sim.engine import MuJoCoEngine
from physical_agent.task.planner import plan_block_move

pytestmark = pytest.mark.slow


def _task_action(scene: BlockMoveScene, seed: int) -> TaskPlanAction:
    probe = MuJoCoEngine(scene)
    observed = probe.reset(seed=seed)
    return TaskPlanAction(
        action_id="task_plan",
        operations=[
            item.model_dump(mode="json") for item in plan_block_move(scene, observed)
        ],
    )


def _simple_articulated_spec() -> dict:
    return {
        "id": "director_test_arm",
        "name": "Director test arm",
        "description": "A two-link authored test article.",
        "root_link": "base",
        "root_transform": {
            "position_m": [0.0, 0.0, 0.05],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": False,
        "links": [
            {
                "id": "base",
                "name": "Base",
                "material": "6061-T6 aluminium",
                "solids": [
                    {
                        "shape": "box",
                        "size_m": [0.30, 0.20, 0.10],
                        "position_m": [0.0, 0.0, 0.0],
                        "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
                    }
                ],
                "sites": [
                    {
                        "id": "top",
                        "position_m": [0.0, 0.0, 0.05],
                        "x_axis": [1.0, 0.0, 0.0],
                        "z_axis": [0.0, 0.0, 1.0],
                    }
                ],
            },
            {
                "id": "arm",
                "name": "Arm",
                "material": "6061-T6 aluminium",
                "solids": [
                    {
                        "shape": "box",
                        "size_m": [0.16, 0.03, 0.03],
                        "position_m": [0.08, 0.0, 0.0],
                        "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
                    }
                ],
                "sites": [
                    {
                        "id": "root",
                        "position_m": [0.0, 0.0, 0.0],
                        "x_axis": [1.0, 0.0, 0.0],
                        "z_axis": [0.0, 0.0, -1.0],
                    }
                ],
            },
        ],
        "joints": [
            {
                "id": "base_arm",
                "parent": "base",
                "parent_site": "top",
                "child": "arm",
                "child_site": "root",
                "kind": "revolute",
                "limits": [-1.0, 1.0],
                "pose": 0.0,
            }
        ],
        "source_units": {"length": "m", "angle": "rad", "mass": "kg"},
    }


def test_director_executes_task_adapter_and_replays_without_an_llm() -> None:
    scene = BlockMoveScene()
    contract = block_move_contract(scene, seed=7)
    director = SimulationDirector()
    episode = director.run(contract, [_task_action(scene, 7)])

    assert episode.status == "success"
    assert episode.domain == "task"
    assert episode.failure is None
    assert episode.objective_checks
    assert episode.measured_observations
    assert episode.domain_payload["attempts"]
    assert episode.simulation_trace is not None
    assert episode.simulation_trace.seed == 7

    replay = director.replay(episode, contract)
    assert replay.identical is True
    assert replay.mismatches == []


def test_director_preserves_failure_evidence_and_recovery_options() -> None:
    scene = BlockMoveScene(obstacle_enabled=True)
    episode = SimulationDirector().run(
        block_move_contract(scene, seed=5),
        [_task_action(scene, 5)],
    )

    assert episode.status == "failure"
    assert episode.failure_code == "grasp_blocked_by_collision"
    assert episode.failure is not None
    assert "obstacle_geom" in episode.failure.evidence["obstructing_geoms"]
    assert episode.recovery_options


def test_invalid_contract_is_reported_with_typed_recovery() -> None:
    director = SimulationDirector()
    payload = block_move_contract(BlockMoveScene()).model_dump(mode="json")
    payload["joints"][0]["parent_entity_id"] = "unknown_entity"

    validation = director.validate_contract(payload)
    assert validation.passed is False
    assert validation.failures[0].code == "invalid_system_contract"
    assert validation.failures[0].recovery_options
    with pytest.raises(SimulationDirectorError, match="invalid_system_contract"):
        director.run(payload, [{"kind": "task_plan", "action_id": "x", "operations": []}])


def test_authored_adapter_moves_an_authored_joint_and_shares_episode_schema() -> None:
    contract = authored_assembly_contract(_simple_articulated_spec(), seed=4)
    action = AssemblyMotionAction(
        action_id="rotate_arm",
        targets={"base_arm": 0.45},
        duration_s=0.30,
        frame_rate=12.0,
    )
    episode = SimulationDirector().run(contract, [action])

    assert episode.domain == "authored_design"
    assert episode.schema_id == "franklin.simulation_episode.v1"
    assert episode.simulation_trace is not None
    assert episode.simulation_trace.seed == 4
    assert episode.observations
    assert episode.measured_observations
    assert episode.objective_checks[0].check_id == "tracked"
    assert episode.domain_payload["simulations"][0]["commanded"]["arm"] == pytest.approx(0.45)
    assert len(episode.artifact_sha256) == 64


def test_cross_adapter_episode_hashes_and_runtime_trace_schema_match() -> None:
    task_scene = BlockMoveScene()
    task_episode = SimulationDirector().run(
        block_move_contract(task_scene, seed=7),
        [_task_action(task_scene, 7)],
    )
    authored_episode = SimulationDirector().run(
        authored_assembly_contract(_simple_articulated_spec(), seed=4),
        [
            AssemblyMotionAction(
                action_id="rotate_arm",
                targets={"base_arm": 0.2},
                duration_s=0.20,
                frame_rate=10.0,
            )
        ],
    )

    assert task_episode.schema_id == authored_episode.schema_id
    assert task_episode.simulation_trace is not None
    assert authored_episode.simulation_trace is not None
    assert task_episode.simulation_trace.schema_id == authored_episode.simulation_trace.schema_id
    assert len(task_episode.artifact_sha256) == len(authored_episode.artifact_sha256) == 64
    assert task_episode.artifact_sha256 != authored_episode.artifact_sha256
