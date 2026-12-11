"""Simulate a discovered model (Euler). Estimated, not physics."""

from __future__ import annotations

import numpy as np

from physical_agent.model_discovery.library import evaluate_terms
from physical_agent.model_discovery.types import CandidateModel, DiscoveryDataset


def _bounded(arr: np.ndarray, *, limit: float = 1e6) -> np.ndarray:
    x = np.asarray(arr, dtype=float)
    if x.size == 0:
        return x
    if not np.isfinite(x).all() or float(np.max(np.abs(x))) > float(limit):
        return np.clip(np.nan_to_num(x, nan=0.0, posinf=limit, neginf=-limit), -limit, limit)
    return x


def rollout(
    model: CandidateModel,
    ds: DiscoveryDataset,
    *,
    start: int,
    n_steps: int,
) -> dict[str, np.ndarray]:
    if model.kind == "pde_field":
        return _rollout_pde(model, ds, start=start, n_steps=n_steps)
    return _rollout_ode(model, ds, start=start, n_steps=n_steps)


def _rollout_ode(
    model: CandidateModel, ds: DiscoveryDataset, *, start: int, n_steps: int
) -> dict[str, np.ndarray]:
    state = {k: np.asarray(v[start], dtype=float).copy() for k, v in ds.observations.items()}
    hist = {k: [state[k].copy()] for k in state}
    for i in range(int(n_steps)):
        t_abs = start + i
        vals = {k: np.asarray(state[k]) for k in state}
        for ck, cv in ds.controls.items():
            c = np.asarray(cv, dtype=float)
            idx = min(t_abs, c.shape[0] - 1)
            vals[ck] = np.asarray(c[idx], dtype=float)
        nxt = {}
        for eq in model.equations:
            du = evaluate_terms(vals, eq.terms)
            nxt[eq.state] = _bounded(state[eq.state] + ds.dt * du)
        for k in state:
            state[k] = nxt.get(k, state[k])
            hist[k].append(np.asarray(state[k]).copy())
    return {k: np.stack(v, axis=0) for k, v in hist.items()}


def _rollout_pde(
    model: CandidateModel, ds: DiscoveryDataset, *, start: int, n_steps: int
) -> dict[str, np.ndarray]:
    field = model.states[0]
    u = np.asarray(ds.observations[field][start], dtype=float).copy()
    frames = [u.copy()]
    eq = model.equations[0]
    for i in range(int(n_steps)):
        t_abs = start + i
        values = {field: u}
        for ck, cv in ds.controls.items():
            c = np.asarray(cv, dtype=float)
            idx = min(t_abs, c.shape[0] - 1)
            if c.ndim == 1:
                values[ck] = np.full_like(u, float(c[idx]))
            else:
                values[ck] = np.asarray(c[idx], dtype=float)
        du = evaluate_terms(values, eq.terms, dx=ds.dx, field=field)
        u = _bounded(u + ds.dt * du)
        frames.append(u.copy())
    return {field: np.stack(frames, axis=0)}


def persistence(ds: DiscoveryDataset, *, start: int, n_steps: int) -> dict[str, np.ndarray]:
    out = {}
    for k, v in ds.observations.items():
        x0 = np.asarray(v[start], dtype=float)
        out[k] = np.stack([x0.copy() for _ in range(int(n_steps) + 1)], axis=0)
    return out
