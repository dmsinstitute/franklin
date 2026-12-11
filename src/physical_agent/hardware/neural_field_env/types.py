"""Shared types for the neural-field research environment.

Missing stays missing. Estimated joules stay estimated. Nothing here can
set ``physical_validation``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

EvidenceClass = Literal[
    "missing",
    "estimated",
    "declared",
    "computed",
    "measured",
]
BackendKind = Literal["simulator", "physical"]
BackendName = Literal[
    "amari",
    "reaction_diffusion",
    "oscillator",
    "heteroclinic",
    "learned_vector_field",
    "physical_reservoir",
]
ActionKind = Literal["epistemic", "intervention", "internal", "communicate", "query"]


def sha256_payload(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=_json_default,
        ).encode("utf-8")
    ).hexdigest()


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    return str(value)


class FieldEnvError(ValueError):
    """Typed refusal. ``code`` is stable; ``message`` is human."""

    def __init__(self, code: str, message: str, *, recovery: list[str] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.recovery = list(recovery or [])

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": self.code,
            "detail": self.message,
            "recovery": self.recovery,
            "physical_validation": False,
        }


class EnergyBreakdown(BaseModel):
    """Estimated (or missing) joules. Never silently labelled measured."""

    model_config = ConfigDict(extra="forbid")

    evolution_j: float = 0.0
    sensing_j: float = 0.0
    actuation_j: float = 0.0
    decoding_j: float = 0.0
    control_j: float = 0.0
    fidelity: EvidenceClass = "estimated"
    substrate: str = "cpu"
    provenance: str = (
        "declared order-of-magnitude from flop counts; not a calorimeter"
    )
    notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _honest(self) -> EnergyBreakdown:
        if self.fidelity == "measured":
            raise FieldEnvError(
                "energy_not_measured",
                "neural-field energy is estimated from operation counts; "
                "a calorimeter would be required to label it measured",
                recovery=["keep fidelity=estimated", "attach a hashed calorimeter record"],
            )
        if self.physical_total_j() < 0:
            raise FieldEnvError("energy_negative", "energy breakdown cannot be negative")
        return self

    def physical_total_j(self) -> float:
        return (
            self.evolution_j
            + self.sensing_j
            + self.actuation_j
            + self.decoding_j
            + self.control_j
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            **self.model_dump(mode="json"),
            "total_j": self.physical_total_j(),
            "physical_validation": False,
        }


class Quantity(BaseModel):
    """SI at the boundary; source unit retained."""

    model_config = ConfigDict(extra="forbid")

    si_value: float
    si_unit: str
    source_value: float | None = None
    source_unit: str | None = None
    evidence: EvidenceClass = "declared"
    provenance: str = ""

    @model_validator(mode="after")
    def _units(self) -> Quantity:
        if not self.si_unit.strip():
            raise FieldEnvError("si_unit_required", "quantities need an SI unit")
        return self


class PreferenceMap(BaseModel):
    """Preferences are not the world model. P: M → R or a goal region."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["scalar_potential", "goal_region"] = "goal_region"
    goal_concept_ids: list[str] = Field(default_factory=list)
    weights: dict[str, float] = Field(default_factory=dict)
    note: str = ""


__all__ = [
    "ActionKind",
    "BackendKind",
    "BackendName",
    "EnergyBreakdown",
    "EvidenceClass",
    "FieldEnvError",
    "PreferenceMap",
    "Quantity",
    "sha256_payload",
]
