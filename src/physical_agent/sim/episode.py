"""Common episode envelope for simulator-backed physical programs.

The task loop and authored-machine motion do not have the same observation
schema, and pretending they do would lose useful domain evidence.  They do
share a smaller contract: typed actions, measured observations, a status and
failure code, and the compiled-plant provenance supplied by ``SimulationTrace``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .physical_ir import (
    FailureRecord,
    MeasuredObservation,
    ObjectiveCheck,
    RecoveryOption,
)
from .runtime import SimulationTrace


def _sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class SimulationAction(BaseModel):
    """One requested or completed action in a simulator episode."""

    model_config = ConfigDict(extra="forbid")

    index: int
    kind: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: str
    actuated: bool = False
    failure_code: str | None = None


class SimulationObservation(BaseModel):
    """One measured state observation, retaining a domain payload."""

    model_config = ConfigDict(extra="forbid")

    index: int
    sim_time_s: float
    state_sha256: str
    payload: dict[str, Any] = Field(default_factory=dict)


class SimulationEpisode(BaseModel):
    """Replayable cross-domain envelope around a simulator run."""

    model_config = ConfigDict(extra="forbid")

    _DERIVED_KEYS: ClassVar[frozenset[str]] = frozenset({"artifact_sha256"})

    @model_validator(mode="before")
    @classmethod
    def _drop_derived(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {key: item for key, item in value.items() if key not in cls._DERIVED_KEYS}
        return value

    schema_id: str = "franklin.simulation_episode.v1"
    episode_id: str
    domain: str
    system_id: str
    seed: int | None = None
    status: str
    objective_id: str | None = None
    failure_code: str | None = None
    actions: list[SimulationAction] = Field(default_factory=list)
    observations: list[SimulationObservation] = Field(default_factory=list)
    simulation_trace: SimulationTrace | None
    #: Digest of the morphology-neutral contract used by the director.
    system_contract_sha256: str | None = None
    #: The typed generic projection; native ``observations`` stay untouched.
    measured_observations: list[MeasuredObservation] = Field(default_factory=list)
    objective_checks: list[ObjectiveCheck] = Field(default_factory=list)
    failure: FailureRecord | None = None
    recovery_options: list[RecoveryOption] = Field(default_factory=list)
    #: Domain-native trace/judge payload. It is intentionally not flattened.
    domain_payload: dict[str, Any] = Field(default_factory=dict)

    @property
    def artifact_sha256(self) -> str:
        return _sha256(self.model_dump(mode="json"))

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = self.artifact_sha256
        return payload

    @classmethod
    def from_task_trace(cls, trace: Any) -> SimulationEpisode:
        """Project an ``ExecutionTrace`` without discarding its full detail."""

        observations: list[SimulationObservation] = [
            SimulationObservation(
                index=0,
                sim_time_s=float(trace.initial_observation.sim_time_s),
                state_sha256=_sha256(trace.initial_observation.as_dict()),
                payload=trace.initial_observation.as_dict(),
            )
        ]
        actions: list[SimulationAction] = []
        for record in trace.operations:
            actions.append(
                SimulationAction(
                    index=record.index,
                    kind=record.kind,
                    arguments=record.parameters,
                    status=record.status,
                    actuated=record.actuated,
                    failure_code=record.failure_code,
                )
            )
            if record.observation_after is not None:
                observed = record.observation_after
                observations.append(
                    SimulationObservation(
                        index=len(observations),
                        sim_time_s=float(observed.sim_time_s),
                        state_sha256=_sha256(observed.as_dict()),
                        payload=observed.as_dict(),
                    )
                )
        final = trace.final_observation
        final_hash = _sha256(final.as_dict())
        if observations[-1].state_sha256 != final_hash:
            observations.append(
                SimulationObservation(
                    index=len(observations),
                    sim_time_s=float(final.sim_time_s),
                    state_sha256=final_hash,
                    payload=final.as_dict(),
                )
            )
        return cls(
            episode_id=trace.trace_id,
            domain="task",
            system_id=str(trace.scene_manifest.get("scene_id", "task_scene")),
            seed=trace.seed,
            status=trace.status,
            objective_id=trace.objective_id,
            failure_code=trace.failure_code,
            actions=actions,
            observations=observations,
            simulation_trace=trace.simulation_trace,
        )

    @classmethod
    def from_motion_simulation(cls, simulation: Any) -> SimulationEpisode:
        """Project an authored-machine trajectory into the common envelope."""

        trajectory = simulation.trajectory
        if trajectory is None:
            raise ValueError("a simulation episode requires a recorded trajectory")
        observations: list[SimulationObservation] = []
        for index, frame in enumerate(trajectory.frames):
            payload = frame.model_dump(mode="json")
            observations.append(
                SimulationObservation(
                    index=index,
                    sim_time_s=float(frame.t),
                    state_sha256=_sha256(payload),
                    payload=payload,
                )
            )
        return cls(
            episode_id=simulation.simulation_trace.trace_sha256,
            domain="authored_design",
            system_id=simulation.assembly_id,
            status="completed",
            actions=[
                SimulationAction(
                    index=0,
                    kind="drive_joints",
                    arguments={"commanded": dict(simulation.commanded)},
                    status="completed",
                    actuated=True,
                )
            ],
            observations=observations,
            simulation_trace=simulation.simulation_trace,
        )

    @classmethod
    def from_assembly_simulation(cls, simulation: Any) -> SimulationEpisode:
        """Project a welded drop/settle run into the common envelope."""

        payload = simulation.model_dump(mode="json")
        return cls(
            episode_id=simulation.simulation_trace.trace_sha256,
            domain="authored_design",
            system_id=simulation.assembly_id,
            seed=simulation.seed,
            status="completed",
            actions=[
                SimulationAction(
                    index=0,
                    kind="drop_and_settle",
                    arguments={
                        "drop_height_m": simulation.drop_height_m,
                        "payload_kg": simulation.payload_kg,
                        "lateral_push_n": simulation.lateral_push_n,
                    },
                    status="completed",
                    actuated=True,
                )
            ],
            observations=[
                SimulationObservation(
                    index=0,
                    sim_time_s=float(simulation.duration_s),
                    state_sha256=_sha256(payload),
                    payload=payload,
                )
            ],
            simulation_trace=simulation.simulation_trace,
        )


def simulation_episode_schema() -> dict[str, Any]:
    """Return the JSON schema for the cross-domain episode envelope."""

    return SimulationEpisode.model_json_schema()


__all__ = [
    "SimulationAction",
    "SimulationEpisode",
    "SimulationObservation",
    "simulation_episode_schema",
]
