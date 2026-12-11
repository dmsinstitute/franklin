from __future__ import annotations

from physical_agent.sim.episode import (
    SimulationAction,
    SimulationEpisode,
    SimulationObservation,
)
from physical_agent.sim.runtime import SimulationTrace


def _trace() -> SimulationTrace:
    return SimulationTrace(
        adapter="test_v1",
        backend_version="3.0",
        model_sha256="a" * 64,
        seed=4,
        timestep_s=0.002,
        step_count=2,
        duration_s=0.004,
        initial_state_sha256="b" * 64,
        final_state_sha256="c" * 64,
    )


def test_episode_round_trip_recomputes_its_artifact_hash() -> None:
    episode = SimulationEpisode(
        episode_id="episode-1",
        domain="test",
        system_id="machine-1",
        seed=4,
        status="completed",
        actions=[
            SimulationAction(
                index=0,
                kind="move",
                arguments={"distance_m": 0.1},
                status="completed",
                actuated=True,
            )
        ],
        observations=[
            SimulationObservation(
                index=0,
                sim_time_s=0.0,
                state_sha256="d" * 64,
                payload={"position_m": 0.0},
            )
        ],
        simulation_trace=_trace(),
    )
    payload = episode.as_dict()
    restored = SimulationEpisode.model_validate(payload)

    assert restored.as_dict() == payload
    assert len(payload["artifact_sha256"]) == 64


def test_episode_artifact_hash_changes_when_an_action_changes() -> None:
    base = SimulationEpisode(
        episode_id="episode-1",
        domain="test",
        system_id="machine-1",
        status="completed",
        actions=[],
        observations=[],
        simulation_trace=_trace(),
    )
    changed = base.model_copy(update={"actions": [
        SimulationAction(index=0, kind="move", status="completed")
    ]})

    assert base.artifact_sha256 != changed.artifact_sha256
