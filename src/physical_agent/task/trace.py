"""Replayable execution traces.

A trace records everything needed to reproduce a run bit-for-bit: the scene
parameters, the seed, the pinned engine, the typed plan, and every observation
measured along the way.  ``observation_sha256`` is a digest of the measured
state stream, so two runs can be compared without trusting either summary.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from physical_agent.sim.episode import SimulationEpisode
from physical_agent.sim.runtime import SimulationTrace
from physical_agent.sim.state import ObservedState

from .objective import CheckResult, SuccessReport


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class OperationRecord(BaseModel):
    """One executed (or rejected) operation with its measured outcome."""

    model_config = ConfigDict(extra="forbid")

    index: int
    operation_id: str
    kind: str
    parameters: dict[str, Any]
    status: str  # "pass" | "fail"
    failure_code: str | None = None
    failure_detail: str | None = None
    failure_evidence: Any = None
    actuated: bool
    precondition_results: list[CheckResult] = Field(default_factory=list)
    check_results: list[CheckResult] = Field(default_factory=list)
    observation_before: ObservedState
    observation_after: ObservedState | None = None

    @property
    def passed(self) -> bool:
        return self.status == "pass"


class ExecutionTrace(BaseModel):
    """A complete, replayable record of one plan execution."""

    model_config = ConfigDict(extra="forbid")

    #: Digests added by ``as_dict``. They are always recomputed from content,
    #: so a persisted payload can be re-validated without stripping them by
    #: hand -- but a supplied value is never trusted.
    _DERIVED_KEYS: ClassVar[frozenset[str]] = frozenset(
        {"observation_sha256", "plan_sha256"}
    )

    @model_validator(mode="before")
    @classmethod
    def _drop_derived(cls, value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: item
                for key, item in value.items()
                if key not in cls._DERIVED_KEYS
            }
        return value

    schema_version: str = "1.0"
    trace_id: str
    objective_id: str
    seed: int
    status: str  # "success" | "failure"
    failure_code: str | None = None
    scene_manifest: dict[str, Any]
    backend: dict[str, Any]
    plan: list[dict[str, Any]]
    operations: list[OperationRecord] = Field(default_factory=list)
    success_report: SuccessReport | None = None
    initial_observation: ObservedState
    final_observation: ObservedState
    #: True when this attempt continued a live simulator instead of resetting.
    resumed: bool = False
    #: Shared plant lifecycle provenance for this execution attempt.
    simulation_trace: SimulationTrace | None = None
    #: Cross-domain action/observation envelope for this attempt.
    simulation_episode: SimulationEpisode | None = None

    @property
    def observation_sha256(self) -> str:
        """Digest of the measured state stream, used for replay equality."""

        stream = [self.initial_observation.as_dict()]
        for record in self.operations:
            if record.observation_after is not None:
                stream.append(record.observation_after.as_dict())
        return canonical_sha256(stream)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["observation_sha256"] = self.observation_sha256
        payload["plan_sha256"] = canonical_sha256(self.plan)
        return payload

    def summary(self) -> dict[str, Any]:
        """Compact, human-readable view for CLI output."""

        return {
            "trace_id": self.trace_id,
            "objective_id": self.objective_id,
            "seed": self.seed,
            "status": self.status,
            "failure_code": self.failure_code,
            "backend": self.backend["backend"],
            "backend_version": self.backend["backend_version"],
            "operations": [
                {
                    "index": record.index,
                    "operation_id": record.operation_id,
                    "kind": record.kind,
                    "status": record.status,
                    "actuated": record.actuated,
                    "failure_code": record.failure_code,
                }
                for record in self.operations
            ],
            "success": None
            if self.success_report is None
            else {
                "passed": self.success_report.passed,
                "failed_checks": [
                    item.name
                    for item in self.success_report.checks
                    if not item.passed
                ],
            },
            "final_block_position_m": list(
                self.final_observation.body("block").pose.position_m
            ),
            "observation_sha256": self.observation_sha256,
        }


__all__ = ["ExecutionTrace", "OperationRecord", "canonical_sha256"]
