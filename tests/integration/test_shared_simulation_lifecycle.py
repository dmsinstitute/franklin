"""The task and authored-design paths share one simulator trace contract."""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.articulated import simulate_motion
from physical_agent.hardware.samples import linear_axis
from physical_agent.sim import BlockMoveScene
from physical_agent.task.agent_session import SessionRegistry

pytestmark = pytest.mark.slow


def test_task_and_authored_design_emit_the_same_runtime_trace_schema() -> None:
    scene = BlockMoveScene()
    session = SessionRegistry().create(scene, seed=7, fixture="nominal")
    position = session.observe()["bodies"]["block"]["position_m"]
    result = session.execute(
        [
            {
                "kind": "grasp_block",
                "operation_id": "g1",
                "expected_position_m": position,
            }
        ]
    )
    assert result["ok"] is True
    task_trace = session.traces[-1].simulation_trace
    task_episode = session.traces[-1].simulation_episode

    design = simulate_motion(
        linear_axis(), {"carriage": 0.08}, duration_s=0.25, samples=1200
    )
    design_trace = design.trajectory.simulation_trace

    assert task_trace is not None
    assert design_trace is not None
    design_episode = design.simulation_episode
    assert task_episode is not None
    assert design_episode is not None
    assert task_episode.schema_id == design_episode.schema_id
    assert task_episode.domain == "task"
    assert design_episode.domain == "authored_design"
    assert task_episode.actions
    assert design_episode.actions[0].kind == "drive_joints"
    assert len(task_episode.observations) >= 1
    assert len(design_episode.observations) > 1
    assert len(task_episode.artifact_sha256) == 64
    assert len(design_episode.artifact_sha256) == 64
    assert task_trace.schema_id == design_trace.schema_id
    assert task_trace.backend == design_trace.backend == "mujoco"
    assert task_trace.step_count > 0
    assert design_trace.step_count > 0
    assert len(task_trace.trace_sha256) == 64
    assert len(design_trace.trace_sha256) == 64
