"""Stable internal episode schema."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class EpisodeKind(StrEnum):
    NOMINAL = "nominal"
    PERTURBATION = "perturbation"
    FAILURE = "failure"
    RECOVERY = "recovery"


class EpisodeStep(BaseModel):
    """One time-indexed observation/action record."""

    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    timestamp_s: float = Field(ge=0)
    operation_id: str = Field(min_length=1)
    task: str = Field(min_length=1)
    subgoal: str = Field(min_length=1)
    assembly_state_hash: str = Field(min_length=8)
    observation: dict[str, Any]
    robot_state: dict[str, float]
    action: dict[str, Any]
    tool_state: dict[str, Any]
    success_predicates: dict[str, bool]
    inspection_results: dict[str, Any]
    event: str | None = None


class Episode(BaseModel):
    """A deterministic nominal, perturbed, failure, or recovery episode."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    episode_id: str = Field(min_length=1)
    scenario_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    kind: EpisodeKind
    model_version: str = Field(min_length=1)
    provenance: dict[str, str]
    randomization: dict[str, float]
    steps: list[EpisodeStep] = Field(min_length=1)
    success: bool
    failure_type: str | None = None
    causal_hypothesis: str | None = None
    intervention: str | None = None
    recovery_outcome: str | None = None

    @model_validator(mode="after")
    def validate_failure_labels(self) -> "Episode":
        if self.kind == EpisodeKind.FAILURE and not self.failure_type:
            raise ValueError("failure episodes require failure_type")
        if self.kind == EpisodeKind.RECOVERY and (
            not self.intervention or not self.recovery_outcome
        ):
            raise ValueError("recovery episodes require intervention and recovery_outcome")
        return self

