"""Hashable experiment record. Every reported run should rebuild from this."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..types import sha256_payload


@dataclass
class ExperimentRecord:
    pde_family: str
    pde_parameters: dict[str, Any]
    seed: int
    environment: dict[str, Any]
    observation_mapping: dict[str, Any]
    action_mapping: dict[str, Any]
    goal: str | None
    interventions: list[str] = field(default_factory=list)
    outcome: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    field_digest: str = ""
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "pde_family": self.pde_family,
            "pde_parameters": self.pde_parameters,
            "seed": self.seed,
            "environment": self.environment,
            "observation_mapping": self.observation_mapping,
            "action_mapping": self.action_mapping,
            "goal": self.goal,
            "interventions": list(self.interventions),
            "outcome": dict(self.outcome),
            "metrics": dict(self.metrics),
            "field_digest": self.field_digest,
            "notes": list(self.notes),
            "physical_validation": False,
        }
        payload["digest"] = sha256_payload(payload)
        return payload
