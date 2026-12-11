"""Sparse atom inverse. Still synthetic; still not clinical."""

from __future__ import annotations

import numpy as np

from franklin_neuro.forward.analytic_lead_field import LeadField
from franklin_neuro.inverse.classical import LocalizationResult, _as_vector, _finish


def localize_field_informed(
    lead_field: LeadField,
    y: np.ndarray,
    n_atoms: int = 1,
    lambda_spatial: float | None = None,
) -> LocalizationResult:
    """Matching pursuit on lead-field columns. Independent of the planted target."""

    g = np.asarray(lead_field.G, dtype=float)
    residual = _as_vector(y).astype(float)
    estimate = np.zeros(g.shape[1])
    for _ in range(max(int(n_atoms), 1)):
        scores = g.T @ residual
        idx = int(np.argmax(np.abs(scores)))
        col = g[:, idx]
        denom = float(np.dot(col, col)) or 1.0
        coef = float(np.dot(col, residual) / denom)
        estimate[idx] += coef
        residual = residual - coef * col
    lam = 0.0 if lambda_spatial is None else float(lambda_spatial)
    result = _finish("field_informed", estimate, lead_field, lam)
    return result
