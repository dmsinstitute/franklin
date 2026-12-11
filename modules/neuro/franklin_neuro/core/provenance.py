"""Evidence tiers. Spectral independence is the module's whole point."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable


class Evidence(Enum):
    DECLARED = "declared"
    ESTIMATED = "estimated"
    MEASURED_IN_MAMMAL = "measured_in_mammal"
    MEASURED_IN_HUMAN = "measured_in_human"
    FITTED_TO_OTHER = "fitted_to_other"
    FITTED_TO_SPECTRA = "fitted_to_spectra"
    FITTED_TO_LOCALIZATION = "fitted_to_localization"
    MISSING = "missing"


_SPECIES_REQUIRED = {Evidence.MEASURED_IN_MAMMAL, Evidence.MEASURED_IN_HUMAN}


@dataclass
class Parameter:
    name: str
    value: float
    unit: str
    evidence: Evidence
    species: str | None = None
    provenance: str = ""

    def __post_init__(self) -> None:
        if self.evidence in _SPECIES_REQUIRED and not (self.species or "").strip():
            raise ValueError(f"parameter {self.name!r} names no species")

    def is_human(self) -> bool:
        return self.species == "human"

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "value": float(self.value),
            "unit": self.unit,
            "evidence": self.evidence.value,
            "species": self.species,
            "provenance": self.provenance,
        }


def measured(
    name: str,
    value: float,
    unit: str,
    *,
    species: str,
    evidence: Evidence = Evidence.MEASURED_IN_HUMAN,
    provenance: str = "",
) -> Parameter:
    return Parameter(name, float(value), unit, evidence, species=species, provenance=provenance)


def fitted_to_spectra(name: str, value: float, unit: str, *, provenance: str = "") -> Parameter:
    return Parameter(name, float(value), unit, Evidence.FITTED_TO_SPECTRA, provenance=provenance)


def fitted_to_other(name: str, value: float, unit: str, *, provenance: str = "") -> Parameter:
    return Parameter(name, float(value), unit, Evidence.FITTED_TO_OTHER, provenance=provenance)


def estimated(name: str, value: float, unit: str, *, provenance: str = "") -> Parameter:
    return Parameter(name, float(value), unit, Evidence.ESTIMATED, provenance=provenance)


def declared(name: str, value: float, unit: str, *, provenance: str = "") -> Parameter:
    return Parameter(name, float(value), unit, Evidence.DECLARED, provenance=provenance)


@dataclass
class EvidenceAudit:
    claim: str
    parameters: list[Parameter] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def independent_of_spectra(self) -> bool:
        return all(item.evidence is not Evidence.FITTED_TO_SPECTRA for item in self.parameters)

    def independent_of_localization_target(self) -> bool:
        return all(item.evidence is not Evidence.FITTED_TO_LOCALIZATION for item in self.parameters)

    def qualify(self) -> str:
        if not self.independent_of_spectra():
            return (
                "an input was fitted to spectral data, so a spectrum from this "
                "run cannot be evidence that the model predicts spectra"
            )
        if not self.independent_of_localization_target():
            return "an input was fitted to the localisation target; recovery is circular"
        return "no input was fitted to the claimed observable"

    def as_dict(self) -> dict[str, Any]:
        return {
            "claim": self.claim,
            "parameters": [item.as_dict() for item in self.parameters],
            "independent_of_spectra": self.independent_of_spectra(),
            "independent_of_localization_target": self.independent_of_localization_target(),
            "qualify": self.qualify(),
            "notes": list(self.notes),
        }


def merge_audits(claim: str, audits: Iterable[EvidenceAudit | None]) -> EvidenceAudit:
    parameters: list[Parameter] = []
    notes: list[str] = []
    for audit in audits:
        if audit is None:
            continue
        parameters.extend(audit.parameters)
        notes.extend(audit.notes)
    return EvidenceAudit(claim, parameters, notes)
