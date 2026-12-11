"""Adult resting-EEG feature ranges. Missing peaks score as failures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from franklin_neuro.analysis.spectrum import PowerSpectrum
from franklin_neuro.core.provenance import Evidence, EvidenceAudit, Parameter, measured


@dataclass
class FeatureRange:
    feature: str
    low: float
    high: float
    unit: str
    parameter: Parameter

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "low": self.low,
            "high": self.high,
            "unit": self.unit,
            "parameter": self.parameter.as_dict(),
        }


def adult_resting_references() -> list[FeatureRange]:
    """Published adult eyes-closed resting ranges, declared as human measurements.

    Values are typical textbook ranges (Niedermeyer / standard clinical EEG
    bands and 1/f exponents), stored as derived citations rather than copied
    tables. They are not this subject's data.
    """

    def rng(name: str, low: float, high: float, unit: str) -> FeatureRange:
        param = measured(
            name,
            0.5 * (low + high),
            unit,
            species="human",
            evidence=Evidence.MEASURED_IN_HUMAN,
            provenance=(
                "adult resting EEG typical range; citation-only, not a copied table"
            ),
        )
        return FeatureRange(name, low, high, unit, param)

    return [
        rng("alpha_peak_frequency", 8.0, 12.5, "Hz"),
        rng("alpha_relative_power", 0.12, 0.70, "1"),
        rng("aperiodic_exponent", 0.5, 2.2, "1"),
        rng("theta_relative_power", 0.02, 0.35, "1"),
        rng("beta_relative_power", 0.02, 0.40, "1"),
    ]


@dataclass
class FeatureComparison:
    feature: str
    value: float | None
    range: tuple[float, float]
    unit: str
    inside: bool
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "feature": self.feature,
            "value": None if self.value is None else float(self.value),
            "range": [float(self.range[0]), float(self.range[1])],
            "unit": self.unit,
            "inside": bool(self.inside),
            "note": self.note,
        }


@dataclass
class ReferenceComparison:
    comparisons: list[FeatureComparison]
    notes: list[str]
    audit: EvidenceAudit | None = None

    def failed(self) -> list[FeatureComparison]:
        return [row for row in self.comparisons if not row.inside]

    def score(self) -> float:
        if not self.comparisons:
            return 0.0
        return sum(1.0 for row in self.comparisons if row.inside) / len(self.comparisons)

    def verdict(self) -> str:
        n_fail = len(self.failed())
        if n_fail == 0:
            return "all scored features land inside adult resting ranges"
        return f"{n_fail} of {len(self.comparisons)} features outside published ranges"

    def as_dict(self) -> dict[str, Any]:
        independent = True if self.audit is None else self.audit.independent_of_spectra()
        return {
            "comparisons": [row.as_dict() for row in self.comparisons],
            "score": self.score(),
            "verdict": self.verdict(),
            "notes": list(self.notes),
            "independent_of_spectra": independent,
            "audit": None if self.audit is None else self.audit.as_dict(),
        }


def compare_to_reference(
    spectrum: PowerSpectrum,
    audit: EvidenceAudit | None = None,
) -> ReferenceComparison:
    refs = {row.feature: row for row in adult_resting_references()}
    bands = spectrum.relative_band_power()
    alpha = spectrum.alpha_peak()
    notes: list[str] = []
    rows: list[FeatureComparison] = []

    def add(name: str, value: float | None, *, missing_is_failure: bool = False) -> None:
        ref = refs[name]
        if value is None:
            inside = False
            note = "unmeasurable; scored as a failure rather than skipped"
            if missing_is_failure:
                notes.append(note)
            rows.append(FeatureComparison(name, None, (ref.low, ref.high), ref.unit, inside, note))
            return
        inside = ref.low <= value <= ref.high
        rows.append(FeatureComparison(name, value, (ref.low, ref.high), ref.unit, inside))

    if alpha is None:
        add("alpha_peak_frequency", None, missing_is_failure=True)
        notes.append("missing alpha peak scored as a failure")
    else:
        add("alpha_peak_frequency", alpha.frequency_hz)
    add("alpha_relative_power", bands.get("alpha"))
    add("aperiodic_exponent", spectrum.aperiodic_exponent)
    add("theta_relative_power", bands.get("theta"))
    add("beta_relative_power", bands.get("beta"))
    return ReferenceComparison(rows, notes, audit)
