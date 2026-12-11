"""Typed planner and critic records."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RepairStrategy(StrEnum):
    """The small, auditable repair vocabulary supported by the MVP."""

    REORDER_BEFORE_BLOCKER = "reorder_before_blocker"
    NO_CHANGE = "no_change"


class CriticFinding(BaseModel):
    """A verifier failure reduced to the information the critic may consume."""

    model_config = ConfigDict(extra="forbid")

    code: str = Field(min_length=1)
    operation_id: str = Field(min_length=1)
    message: str = Field(min_length=1)
    blocker_operation_id: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)


class PlanCandidate(BaseModel):
    """A deterministic proposal; this type never implies verification."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    candidate_id: str = Field(min_length=12)
    scenario_id: str = Field(min_length=1)
    seed: int = Field(ge=0)
    revision: int = Field(ge=0)
    operation_ids: list[str] = Field(min_length=1)
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    proposed_by: str = "deterministic_planner_v1"
    verification_status: str = "not_run"
    human_review_status: str = "required"

    @model_validator(mode="after")
    def operation_ids_are_unique(self) -> "PlanCandidate":
        if len(self.operation_ids) != len(set(self.operation_ids)):
            raise ValueError("a plan cannot contain duplicate operation IDs")
        return self


class CriticDecision(BaseModel):
    """An explicit before/after record for a bounded plan revision."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    strategy: RepairStrategy
    applied: bool
    revision: int = Field(ge=0)
    reason_codes: list[str]
    moved_operation_id: str | None = None
    blocker_operation_id: str | None = None
    before_operation_ids: list[str]
    after_operation_ids: list[str]
    before_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    after_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    human_review_status: str = "required"

    @model_validator(mode="after")
    def decision_is_coherent(self) -> "CriticDecision":
        if set(self.before_operation_ids) != set(self.after_operation_ids):
            raise ValueError("a reorder repair must preserve the operation set")
        if self.applied and self.before_operation_ids == self.after_operation_ids:
            raise ValueError("an applied repair must change operation order")
        if not self.applied and self.before_operation_ids != self.after_operation_ids:
            raise ValueError("a no-change decision cannot alter operation order")
        return self
