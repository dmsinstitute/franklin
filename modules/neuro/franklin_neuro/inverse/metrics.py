"""Compare inverse methods against a planted source that they did not see."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from franklin_neuro.inverse.classical import LocalizationResult


@dataclass
class MethodMetrics:
    localization_error_m: float
    spatial_dispersion_m: float
    method: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "localization_error_m": float(self.localization_error_m),
            "spatial_dispersion_m": float(self.spatial_dispersion_m),
        }


@dataclass
class LocalizationComparison:
    loreta: MethodMetrics
    field_informed: MethodMetrics
    oracle_error_m: float
    independent_of_localization_target: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "loreta": self.loreta.as_dict(),
            "field_informed": self.field_informed.as_dict(),
            "oracle_error_m": float(self.oracle_error_m),
            "independent_of_localization_target": bool(self.independent_of_localization_target),
        }


def _peak_error(result: LocalizationResult, true: np.ndarray, positions: np.ndarray) -> float:
    truth = np.asarray(true, dtype=float)
    if truth.ndim == 2:
        truth = np.sqrt((truth ** 2).mean(axis=0))
    true_idx = int(np.argmax(np.abs(truth)))
    return float(np.linalg.norm(positions[result.peak_index] - positions[true_idx]))


def compare_localization(
    loreta: LocalizationResult,
    field: LocalizationResult,
    true: np.ndarray,
    source_positions_m: np.ndarray,
) -> LocalizationComparison:
    pos = np.asarray(source_positions_m, dtype=float)
    return LocalizationComparison(
        loreta=MethodMetrics(
            _peak_error(loreta, true, pos),
            loreta.spatial_dispersion_m,
            "loreta",
        ),
        field_informed=MethodMetrics(
            _peak_error(field, true, pos),
            field.spatial_dispersion_m,
            "field_informed",
        ),
        oracle_error_m=0.0,
        independent_of_localization_target=(
            loreta.audit.independent_of_localization_target()
            and field.audit.independent_of_localization_target()
        ),
    )
