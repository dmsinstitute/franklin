"""Pinned synthetic recovery suite. Field-informed vs LORETA, nothing clinical."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from franklin_neuro.core.provenance import EvidenceAudit
from franklin_neuro.forward.analytic_lead_field import (
    LeadField,
    build_analytic_lead_field,
    project_sources,
)
from franklin_neuro.inverse.classical import localize_loreta
from franklin_neuro.inverse.field_informed import localize_field_informed
from franklin_neuro.inverse.metrics import LocalizationComparison, compare_localization


@dataclass
class RecoveryFixture:
    source_index: int
    amplitude: float
    noise_std_uv: float
    seed: int


def pinned_recovery_fixtures() -> list[RecoveryFixture]:
    return [
        RecoveryFixture(4, 40.0, 0.02, 1),
        RecoveryFixture(11, 55.0, 0.03, 2),
        RecoveryFixture(19, 35.0, 0.02, 3),
        RecoveryFixture(31, 48.0, 0.025, 4),
    ]


@dataclass
class RecoverySuite:
    n_fixtures: int
    field_beats_loreta: bool
    mean_field_error_m: float
    mean_loreta_error_m: float
    mean_field_dispersion_m: float
    mean_loreta_dispersion_m: float
    comparisons: list[LocalizationComparison]
    audit: EvidenceAudit
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_fixtures": self.n_fixtures,
            "field_beats_loreta": self.field_beats_loreta,
            "mean_field_error_m": float(self.mean_field_error_m),
            "mean_loreta_error_m": float(self.mean_loreta_error_m),
            "mean_field_dispersion_m": float(self.mean_field_dispersion_m),
            "mean_loreta_dispersion_m": float(self.mean_loreta_dispersion_m),
            "comparisons": [row.as_dict() for row in self.comparisons],
            "audit": self.audit.as_dict(),
            "physical_validation": False,
        }


def run_recovery_suite(
    fixtures: list[RecoveryFixture] | None = None,
    lead_field: LeadField | None = None,
) -> RecoverySuite:
    lead = lead_field or build_analytic_lead_field(n_sources=48, seed=0, n_terms=20)
    rows = fixtures or pinned_recovery_fixtures()
    comparisons: list[LocalizationComparison] = []
    for fx in rows:
        true = np.zeros(lead.n_sources)
        true[fx.source_index % lead.n_sources] = fx.amplitude
        y = project_sources(lead, true, noise_std_uv=fx.noise_std_uv, seed=fx.seed)
        loreta = localize_loreta(lead, y)
        informed = localize_field_informed(lead, y, n_atoms=1, lambda_spatial=loreta.lambda_)
        comparisons.append(compare_localization(loreta, informed, true, lead.source_positions_m))

    mean_field = float(np.mean([c.field_informed.localization_error_m for c in comparisons]))
    mean_loreta = float(np.mean([c.loreta.localization_error_m for c in comparisons]))
    mean_field_d = float(np.mean([c.field_informed.spatial_dispersion_m for c in comparisons]))
    mean_loreta_d = float(np.mean([c.loreta.spatial_dispersion_m for c in comparisons]))
    audit = EvidenceAudit(
        "synthetic_recovery",
        [],
        ["inverses never received the planted source; suite is synthetic only"],
    )
    return RecoverySuite(
        n_fixtures=len(comparisons),
        field_beats_loreta=mean_field < mean_loreta and mean_field_d < mean_loreta_d,
        mean_field_error_m=mean_field,
        mean_loreta_error_m=mean_loreta,
        mean_field_dispersion_m=mean_field_d,
        mean_loreta_dispersion_m=mean_loreta_d,
        comparisons=comparisons,
        audit=audit,
    )
