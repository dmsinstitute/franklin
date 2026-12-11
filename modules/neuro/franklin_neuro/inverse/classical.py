"""MNE and LORETA baselines. They never see the planted source."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from franklin_neuro.core.provenance import EvidenceAudit, estimated
from franklin_neuro.forward.analytic_lead_field import LeadField


@dataclass
class LocalizationResult:
    method: str
    estimate: np.ndarray
    lambda_: float
    audit: EvidenceAudit
    physical_validation: bool = False
    peak_index: int = 0
    peak_position_m: np.ndarray | None = None
    spatial_dispersion_m: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "lambda_": float(self.lambda_),
            "peak_index": int(self.peak_index),
            "spatial_dispersion_m": float(self.spatial_dispersion_m),
            "physical_validation": False,
            "independent_of_localization_target": self.audit.independent_of_localization_target(),
        }


def _as_vector(y: np.ndarray) -> np.ndarray:
    arr = np.asarray(y, dtype=float)
    if arr.ndim == 2:
        # Time × sensors → RMS across time
        return np.sqrt((arr ** 2).mean(axis=0))
    return arr.ravel()


def _dispersion(estimate: np.ndarray, positions: np.ndarray, peak: int) -> float:
    power = np.clip(np.abs(estimate), 0.0, None)
    w = power / max(power.sum(), 1e-12)
    d = np.linalg.norm(positions - positions[peak], axis=1)
    return float(np.sqrt(np.sum(w * d ** 2)))


def _finish(method: str, estimate: np.ndarray, lead: LeadField, lambda_: float) -> LocalizationResult:
    peak = int(np.argmax(np.abs(estimate)))
    audit = EvidenceAudit(
        f"{method}_localization",
        [estimated("lambda", lambda_, "1", provenance=f"{method} regularisation; not fitted to the target")],
        [f"{method} never received the planted source vector"],
    )
    return LocalizationResult(
        method=method,
        estimate=estimate,
        lambda_=lambda_,
        audit=audit,
        peak_index=peak,
        peak_position_m=lead.source_positions_m[peak],
        spatial_dispersion_m=_dispersion(estimate, lead.source_positions_m, peak),
    )


def localize_mne(lead_field: LeadField, y: np.ndarray, lambda_: float | None = None) -> LocalizationResult:
    g = np.asarray(lead_field.G, dtype=float)
    yy = _as_vector(y)
    gram = g @ g.T
    lam = float(np.trace(gram) / gram.shape[0] * 0.15 if lambda_ is None else lambda_)
    x = g.T @ np.linalg.solve(gram + lam * np.eye(gram.shape[0]), yy)
    return _finish("mne", x, lead_field, lam)


def localize_loreta(lead_field: LeadField, y: np.ndarray, lambda_: float | None = None) -> LocalizationResult:
    """LORETA-like inverse: min-norm in a discrete Laplacian metric."""

    g = np.asarray(lead_field.G, dtype=float)
    yy = _as_vector(y)
    pos = lead_field.source_positions_m
    n = pos.shape[0]
    # k-NN graph Laplacian
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2)
    k = min(6, n - 1)
    lap = np.zeros((n, n))
    for i in range(n):
        nn = np.argsort(d2[i])[1 : k + 1]
        lap[i, i] = k
        lap[i, nn] = -1.0
    # x = argmin ||Gx - y||^2 + λ ||L x||^2
    lam = 0.4 if lambda_ is None else float(lambda_)
    a = g.T @ g + lam * (lap.T @ lap) + 1e-8 * np.eye(n)
    x = np.linalg.solve(a, g.T @ yy)
    return _finish("loreta", x, lead_field, lam)
