"""Held-out scoring: prediction, complexity, stability, ranking."""

from __future__ import annotations

import numpy as np

from physical_agent.model_discovery.simulate import persistence, rollout
from physical_agent.model_discovery.types import CandidateModel, DiscoveryDataset


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    err = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if not err.size:
        return 1e9
    err = np.nan_to_num(err, nan=1e6, posinf=1e6, neginf=-1e6)
    return float(np.sqrt(np.mean(err**2)))


def n_terms(model: CandidateModel) -> int:
    return int(sum(len(eq.terms) for eq in model.equations))


def score_model(
    model: CandidateModel,
    ds: DiscoveryDataset,
    *,
    start: int,
    n_steps: int,
    lambda_c: float = 1e-5,
    lambda_s: float = 50.0,
) -> CandidateModel:
    pred = rollout(model, ds, start=start, n_steps=n_steps)
    persist = persistence(ds, start=start, n_steps=n_steps)
    pred_scores = []
    persist_scores = []
    finite = True
    bound = True
    for k, series in ds.observations.items():
        truth = np.asarray(series[start : start + n_steps + 1], dtype=float)
        p = pred.get(k)
        if p is None:
            continue
        n = min(len(p), len(truth))
        pred_scores.append(rmse(p[:n], truth[:n]))
        persist_scores.append(rmse(persist[k][:n], truth[:n]))
        finite = finite and bool(np.isfinite(p).all())
        bound = bound and float(np.max(np.abs(p))) < 1e3
    pred_mean = float(np.mean(pred_scores)) if pred_scores else 1e9
    persist_mean = float(np.mean(persist_scores)) if persist_scores else 1e9
    if not np.isfinite(pred_mean):
        pred_mean = 1e9
        finite = False
    if not np.isfinite(persist_mean):
        persist_mean = 1e9
    complexity = n_terms(model)
    instability = 0.0 if (finite and bound) else 1.0
    loss = pred_mean + lambda_c * complexity + lambda_s * instability
    status = "HELD_OUT_VALIDATED" if pred_mean < persist_mean and finite else "EMPIRICALLY_FITTED"
    model.metrics = {
        "future_rmse": pred_mean,
        "persistence_rmse": persist_mean,
        "complexity": float(complexity),
        "stability": 1.0 if finite and bound else 0.0,
        "one_step_rmse": float(pred_scores[0]) if pred_scores else 1e9,
    }
    model.score = float(loss)
    model.status = status
    return model


def softmax_posterior(scores: list[float], *, temperature: float = 0.15) -> list[float]:
    s = np.asarray(scores, dtype=float)
    s = np.where(np.isfinite(s), s, 1e9)
    s = s - np.nanmin(s)
    z = np.exp(-s / max(float(temperature), 1e-6))
    z = np.where(np.isfinite(z), z, 0.0)
    tot = float(z.sum())
    if tot <= 0:
        return [1.0 / max(len(scores), 1)] * len(scores)
    return [float(v) for v in z / tot]
