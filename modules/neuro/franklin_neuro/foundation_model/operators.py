"""Baselines and rollouts for Experiment 0.

Persistence, octant parcels, and the discovered local PDE. The scored
metric is future-state RMSE, not reconstruction.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from franklin_neuro.ladder.fields3d import cube_laplacian

from franklin_neuro.foundation_model.data import BrainDataset
from franklin_neuro.foundation_model.equations import DiscoveredEquation, interior_mask


def rmse(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    err = (pred - truth)[mask]
    return float(np.sqrt(np.mean(err**2))) if err.size else float("nan")


def persistence_forecast(u0: np.ndarray, n_steps: int) -> np.ndarray:
    return np.stack([np.asarray(u0, dtype=float).copy() for _ in range(int(n_steps) + 1)], axis=0)


def _octant_labels(mask: np.ndarray) -> np.ndarray:
    n = mask.shape[0]
    mid = n // 2
    labels = np.full(mask.shape, -1, dtype=int)
    code = np.zeros(mask.shape, dtype=int)
    code[mid:, :, :] += 1
    code[:, mid:, :] += 2
    code[:, :, mid:] += 4
    labels[mask] = code[mask]
    return labels


def fit_parcel_ar1(ds: BrainDataset, train_end: int) -> tuple[np.ndarray, np.ndarray]:
    labels = _octant_labels(ds.mask)
    u = ds.u[: train_end + 1]
    gains = np.zeros(8)
    for k in range(8):
        sel = labels == k
        if not sel.any():
            continue
        series = u[:, sel].mean(axis=1)
        x, y = series[:-1], series[1:]
        den = float(np.dot(x, x)) + 1e-8
        gains[k] = float(np.dot(x, y) / den)
    return gains, labels


def rollout_parcel(u0: np.ndarray, gains: np.ndarray, labels: np.ndarray, n_steps: int) -> np.ndarray:
    means = np.zeros(8)
    for k in range(8):
        sel = labels == k
        means[k] = float(u0[sel].mean()) if sel.any() else 0.0
    frames = [np.asarray(u0, dtype=float).copy()]
    for _ in range(int(n_steps)):
        means = gains * means
        nxt = np.zeros_like(u0)
        for k in range(8):
            nxt[labels == k] = means[k]
        frames.append(nxt)
    return np.stack(frames, axis=0)


def _term_rhs(
    name: str,
    coef: float,
    u: np.ndarray,
    w: np.ndarray,
    stim: np.ndarray,
    lap_u: np.ndarray,
    lap_w: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    ku: np.ndarray | None = None,
    region: np.ndarray | None = None,
) -> np.ndarray:
    if name == "1":
        return coef * np.ones_like(u)
    if name == "u":
        return coef * u
    if name == "y*u":
        return coef * y * u
    if name == "u^2":
        return coef * u**2
    if name == "u^3":
        return coef * u**3
    if name == "W":
        return coef * w
    if name == "W*u":
        return coef * w * u
    if name == "laplacian(u)":
        return coef * lap_u
    if name == "x*laplacian(u)":
        return coef * x * lap_u
    if name == "laplacian(W)":
        return coef * lap_w
    if name == "I":
        return coef * stim
    if name == "K*u" and ku is not None:
        return coef * ku
    if name == "r1*laplacian(u)" and region is not None:
        return coef * (region == 1) * lap_u
    if name == "r2*laplacian(u)" and region is not None:
        return coef * (region == 2) * lap_u
    return np.zeros_like(u)


def rollout_equation(
    ds: BrainDataset,
    eq_u: DiscoveredEquation,
    eq_w: DiscoveredEquation | None,
    *,
    start: int,
    n_steps: int,
    hide_w: bool = False,
    kernel: np.ndarray | None = None,
    region: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    from franklin_neuro.foundation_model.kernels import apply_delayed_kernel

    x = ds.spatial_coordinates["x"]
    y = ds.spatial_coordinates["y"]
    u = ds.u[start].copy()
    w = np.zeros_like(u) if hide_w or eq_w is None else ds.w[start].copy()
    u_frames = [u.copy()]
    w_frames = [w.copy()]
    u_prev = ds.u[start - 1].copy() if start > 0 else u.copy()
    max_t = ds.n_times - 1
    for k in range(int(n_steps)):
        t_index = min(start + k, max_t)
        stim = ds.stimulus[t_index]
        lap_u = cube_laplacian(u, ds.dx)
        lap_w = cube_laplacian(w, ds.dx)
        ku = apply_delayed_kernel(u_prev, kernel, 1.0) if kernel is not None else None
        du = np.zeros_like(u)
        for name, coef in eq_u.terms.items():
            du = du + _term_rhs(
                name, coef, u, w, stim, lap_u, lap_w, x, y, ku=ku, region=region
            )
        dw = np.zeros_like(w)
        if eq_w is not None and not hide_w:
            for name, coef in eq_w.terms.items():
                dw = dw + _term_rhs(name, coef, u, w, stim, lap_u, lap_w, x, y)
        u_prev = u.copy()
        u = np.clip(u + ds.dt * du, -4.0, 4.0)
        w = np.clip(w + ds.dt * dw, 0.0, 4.0)
        u_frames.append(u.copy())
        w_frames.append(w.copy())
    return np.stack(u_frames, axis=0), np.stack(w_frames, axis=0)


def heldout_rmse(
    ds: BrainDataset,
    pred_u: np.ndarray,
    *,
    start: int,
) -> dict[str, Any]:
    inner = interior_mask(ds.mask)
    n = pred_u.shape[0]
    truth = ds.u[start : start + n]
    scores = []
    for h in range(1, n):
        scores.append(rmse(pred_u[h], truth[h], inner))
    return {
        "horizons": list(range(1, n)),
        "rmse": scores,
        "rmse_mean": float(np.mean(scores)) if scores else float("nan"),
        "rmse_last": float(scores[-1]) if scores else float("nan"),
    }
