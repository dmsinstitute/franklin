from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.sim import BlockMoveScene, MuJoCoRuntime


def test_runtime_trace_captures_seed_model_and_raw_state() -> None:
    scene = BlockMoveScene()
    first = MuJoCoRuntime(scene.to_mjcf(), adapter="test_blockmove_v1")
    first.reset(seed=17)
    first.forward()
    initial = first.mark_initial_state()
    first.step(5)
    trace = first.trace()

    assert trace.schema_id == "franklin.simulation_trace.v1"
    assert trace.adapter == "test_blockmove_v1"
    assert trace.seed == 17
    assert trace.step_count == 5
    assert trace.initial_state_sha256 == initial
    assert trace.final_state_sha256 != initial
    assert len(trace.model_sha256) == 64
    assert len(trace.trace_sha256) == 64


def test_runtime_trace_is_reproducible_for_the_same_model_and_seed() -> None:
    scene = BlockMoveScene()
    traces = []
    for _ in range(2):
        runtime = MuJoCoRuntime(scene.to_mjcf(), adapter="test_blockmove_v1")
        runtime.reset(seed=23)
        runtime.forward()
        runtime.mark_initial_state()
        runtime.step(12)
        traces.append(runtime.trace().as_dict())

    assert traces[0] == traces[1]
