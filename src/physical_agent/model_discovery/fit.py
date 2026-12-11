"""Inner optimization: sparse coefficient fitting for a fixed term set."""

from __future__ import annotations

import numpy as np


def sequential_threshold_lstsq(
    theta: np.ndarray,
    y: np.ndarray,
    *,
    threshold: float = 0.05,
    iters: int = 12,
) -> np.ndarray:
    """SINDy sequential-threshold least squares."""
    y = np.asarray(y, dtype=float).reshape(-1)
    if theta.size == 0:
        return np.zeros(0)
    xi, *_ = np.linalg.lstsq(theta, y, rcond=None)
    xi = np.nan_to_num(np.asarray(xi, dtype=float).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
    for _ in range(int(iters)):
        small = np.abs(xi) < float(threshold)
        if bool(small.all()):
            small[int(np.argmax(np.abs(xi)))] = False
        big = ~small
        xi = np.zeros_like(xi)
        if not bool(big.any()):
            break
        xi[big] = np.linalg.lstsq(theta[:, big], y, rcond=None)[0]
        xi = np.nan_to_num(xi, nan=0.0, posinf=0.0, neginf=0.0)
    return xi


def fit_sparse(
    theta: np.ndarray,
    y: np.ndarray,
    names: list[str],
    *,
    threshold: float = 0.05,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    theta = np.asarray(theta, dtype=float)
    if mask is not None:
        keep = np.asarray(mask, dtype=bool)
        if not keep.any():
            return {}
        xi = np.zeros(theta.shape[1])
        xi[keep] = sequential_threshold_lstsq(theta[:, keep], y, threshold=threshold)
    else:
        xi = sequential_threshold_lstsq(theta, y, threshold=threshold)
    return {
        name: float(coef)
        for name, coef in zip(names, xi)
        if np.isfinite(float(coef)) and abs(float(coef)) >= threshold
    }


def ridge(theta: np.ndarray, y: np.ndarray, *, lam: float = 1e-4) -> np.ndarray:
    a = theta.T @ theta + float(lam) * np.eye(theta.shape[1])
    b = theta.T @ np.asarray(y, dtype=float).reshape(-1)
    return np.linalg.solve(a, b)
