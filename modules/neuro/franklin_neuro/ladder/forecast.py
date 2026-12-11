"""Future-state prediction: the scored metric, not reconstruction.

F_θ is a shared linear map on (u, ∇²u) fitted by least squares to train
snapshots. FNO / 3D conv nets / mesh GNNs / latent Neural ODEs stay missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.core.provenance import Evidence, fitted_to_other
from franklin_neuro.ladder.fields3d import (
    FieldSeries,
    cube_laplacian,
    masked_laplacian,
)


MISSING_ARCHITECTURES: tuple[str, ...] = (
    "conv3d",
    "fno",
    "mesh_gnn",
    "latent_neural_ode",
)


def interior_rmse(pred: np.ndarray, truth: np.ndarray, mask: np.ndarray) -> float:
    err = (pred - truth)[..., mask]
    return float(np.sqrt(np.mean(err ** 2))) if err.size else float("nan")


def _features(u: np.ndarray, dx: float, mask: np.ndarray, *, leak_geometry: bool) -> np.ndarray:
    """(2C, n, n, n) stack of channels then their Laplacians — F_θ(u, ∇²u)."""

    c = u.shape[0]
    laps = np.empty_like(u)
    for i in range(c):
        laps[i] = cube_laplacian(u[i], dx) if leak_geometry else masked_laplacian(u[i], dx, mask)
    return np.concatenate([u, laps], axis=0)


def fit_local_operator(
    series: FieldSeries,
    train_end: int,
    *,
    leak_geometry: bool = False,
) -> np.ndarray:
    """Least-squares F_θ: next_u ≈ [u, ∇²u] W. Fitted to train snapshots only."""

    u = series.u
    idx = np.where(series.mask)
    rows = []
    targets = []
    last = min(int(train_end), u.shape[0] - 1)
    for t in range(last):
        feat = _features(u[t], series.dx, series.mask, leak_geometry=leak_geometry)
        x = np.stack([feat[k][idx] for k in range(feat.shape[0])], axis=1)
        y = np.stack([u[t + 1, k][idx] for k in range(u.shape[1])], axis=1)
        rows.append(x)
        targets.append(y)
    x_all = np.concatenate(rows, axis=0)
    y_all = np.concatenate(targets, axis=0)
    weights, *_ = np.linalg.lstsq(x_all, y_all, rcond=None)
    return weights


def _apply_operator(
    u: np.ndarray,
    weights: np.ndarray,
    dx: float,
    mask: np.ndarray,
    *,
    leak_geometry: bool,
) -> np.ndarray:
    feat = _features(u, dx, mask, leak_geometry=leak_geometry)
    idx = np.where(mask)
    x = np.stack([feat[k][idx] for k in range(feat.shape[0])], axis=1)
    y = x @ weights
    out = np.zeros_like(u)
    for c in range(u.shape[0]):
        out[c][idx] = y[:, c]
    return out


def rollout_operator(
    u0: np.ndarray,
    weights: np.ndarray,
    n_steps: int,
    dx: float,
    mask: np.ndarray,
    *,
    leak_geometry: bool = False,
) -> np.ndarray:
    state = np.asarray(u0, dtype=float).copy()
    frames = [state.copy()]
    for _ in range(int(n_steps)):
        state = _apply_operator(state, weights, dx, mask, leak_geometry=leak_geometry)
        state = np.clip(state, -12.0, 12.0)
        state[:, ~mask] = 0.0
        frames.append(state.copy())
    return np.stack(frames, axis=0)


def persistence_rollout(u0: np.ndarray, n_steps: int) -> np.ndarray:
    frames = [np.asarray(u0, dtype=float).copy() for _ in range(int(n_steps) + 1)]
    return np.stack(frames, axis=0)


def fit_voxel_ar1(series: FieldSeries, train_end: int) -> np.ndarray:
    """Per-voxel scalar AR(1) on channel 0. A parcel-free but non-field baseline."""

    u = series.u[: train_end + 1, 0]
    x = u[:-1]
    y = u[1:]
    den = np.sum(x * x, axis=0) + 1e-8
    return np.sum(x * y, axis=0) / den


def rollout_voxel_ar1(u0: np.ndarray, gain: np.ndarray, n_steps: int, mask: np.ndarray) -> np.ndarray:
    state = np.asarray(u0, dtype=float).copy()
    frames = [state.copy()]
    for _ in range(int(n_steps)):
        nxt = np.zeros_like(state)
        nxt[0] = gain * state[0]
        nxt[:, ~mask] = 0.0
        state = nxt
        frames.append(state.copy())
    return np.stack(frames, axis=0)


def _octant_parcels(mask: np.ndarray) -> np.ndarray:
    n = mask.shape[0]
    labels = np.full(mask.shape, -1, dtype=int)
    mid = n // 2
    code = np.zeros(mask.shape, dtype=int)
    code[mid:, :, :] += 1
    code[:, mid:, :] += 2
    code[:, :, mid:] += 4
    labels[mask] = code[mask]
    return labels


def fit_parcel_ar1(series: FieldSeries, train_end: int) -> tuple[np.ndarray, np.ndarray]:
    labels = _octant_parcels(series.mask)
    u = series.u[: train_end + 1, 0]
    gains = np.zeros(8)
    for k in range(8):
        sel = labels == k
        if not sel.any():
            continue
        series_k = u[:, sel].mean(axis=1)
        x, y = series_k[:-1], series_k[1:]
        den = float(np.dot(x, x)) + 1e-8
        gains[k] = float(np.dot(x, y) / den)
    return gains, labels


def rollout_parcel_ar1(
    u0: np.ndarray,
    gains: np.ndarray,
    labels: np.ndarray,
    n_steps: int,
    mask: np.ndarray,
) -> np.ndarray:
    means = np.zeros(8)
    for k in range(8):
        sel = labels == k
        means[k] = float(u0[0][sel].mean()) if sel.any() else 0.0
    frames = [np.asarray(u0, dtype=float).copy()]
    for _ in range(int(n_steps)):
        means = gains * means
        nxt = np.zeros_like(u0)
        for k in range(8):
            nxt[0][labels == k] = means[k]
        nxt[:, ~mask] = 0.0
        frames.append(nxt)
        u0 = nxt
    return np.stack(frames, axis=0)


def missing_architecture(name: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": "missing",
        "available": False,
        "reason": f"{name} weights are not bound; the ladder scores future-state RMSE, not reconstruction",
        "physical_validation": False,
    }


@dataclass
class ForecastReport:
    horizon: int
    rmse: dict[str, float]
    field_beats_persistence: bool
    field_beats_parcel: bool
    long_rollout_finite: bool
    notes: list[str] = field(default_factory=list)
    weights_digest: str = ""
    missing: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "horizon": int(self.horizon),
            "rmse": {k: float(v) for k, v in self.rmse.items()},
            "field_beats_persistence": bool(self.field_beats_persistence),
            "field_beats_parcel": bool(self.field_beats_parcel),
            "long_rollout_finite": bool(self.long_rollout_finite),
            "metric": "future_state_rmse",
            "not_reconstruction": True,
            "notes": list(self.notes),
            "weights_digest": self.weights_digest,
            "missing_architectures": self.missing,
            "physical_validation": False,
        }


def forecast_series(
    series: FieldSeries,
    *,
    train_frac: float = 0.7,
    leak_geometry: bool = False,
) -> ForecastReport:
    t_end = series.n_times
    train_end = max(8, int(round((t_end - 1) * train_frac)))
    horizon = t_end - 1 - train_end
    truth = series.u[train_end:]
    u0 = series.u[train_end]
    weights = fit_local_operator(series, train_end, leak_geometry=leak_geometry)
    field = rollout_operator(
        u0, weights, horizon, series.dx, series.mask, leak_geometry=leak_geometry
    )
    persist = persistence_rollout(u0, horizon)
    ar_gain = fit_voxel_ar1(series, train_end)
    voxel = rollout_voxel_ar1(u0, ar_gain, horizon, series.mask)
    parcel_gains, labels = fit_parcel_ar1(series, train_end)
    parcel = rollout_parcel_ar1(u0, parcel_gains, labels, horizon, series.mask)

    def score(pred: np.ndarray) -> float:
        return interior_rmse(pred[1:, 0], truth[1:, 0], series.mask)

    rmse = {
        "field": score(field),
        "persistence": score(persist),
        "voxel_ar1": score(voxel),
        "parcel_ar1": score(parcel),
    }
    long = rollout_operator(
        series.u[0],
        weights,
        min(80, 4 * horizon + 8),
        series.dx,
        series.mask,
        leak_geometry=leak_geometry,
    )
    finite = bool(np.isfinite(long).all()) and float(np.max(np.abs(long))) < 20.0
    notes = [
        "F_θ is a linear map on (u, ∇²u) fitted to train snapshots only",
        "held-out metric is multi-step future-state RMSE inside the tissue mask",
        "reconstruction of the current volume is not scored",
        "FNO / conv3d / mesh GNN / latent Neural ODE stay missing",
    ]
    return ForecastReport(
        horizon=horizon,
        rmse=rmse,
        field_beats_persistence=rmse["field"] < rmse["persistence"],
        field_beats_parcel=rmse["field"] < rmse["parcel_ar1"],
        long_rollout_finite=finite,
        notes=notes,
        weights_digest=sha256_payload(np.round(weights, 6).tolist()),
        missing=[missing_architecture(name) for name in MISSING_ARCHITECTURES],
    )


def operator_record() -> dict[str, Any]:
    rec = fitted_to_other(
        "local_differential_weights",
        0.0,
        "1",
        provenance="least-squares stencil on train snapshots; not fitted to held-out RMSE",
    )
    payload = rec.as_dict()
    payload["evidence"] = Evidence.FITTED_TO_OTHER.value
    return payload


def hrf_kernel(n: int, dt: float) -> np.ndarray:
    t = np.arange(int(n)) * float(dt)
    h = (t ** 5.0) * np.exp(-t / 1.2) - 0.15 * (t ** 12.0) * np.exp(-t / 1.6)
    h = np.clip(h, 0.0, None)
    s = float(h.sum())
    return h / s if s else h


def observe_bold_volume(series: FieldSeries, *, tr_stride: int = 4) -> FieldSeries:
    """Same spatial field, haemodynamic observation. Not an EEG spectrum."""

    kernel = hrf_kernel(min(24, series.n_times), series.dt)
    neural = series.u[:, 0]
    conv = np.zeros_like(neural)
    for t in range(neural.shape[0]):
        acc = np.zeros_like(neural[0])
        for k, h in enumerate(kernel):
            src = t - k
            if src >= 0:
                acc = acc + h * neural[src]
        conv[t] = acc
    sampled = conv[:: max(int(tr_stride), 1)]
    u = sampled[:, None]
    notes = list(series.notes) + [
        "H_fMRI: canonical-like HRF then temporal stride; estimated",
        "Balloon-Windkessel stays missing",
        "this is a synthetic volume, not a NIfTI / HCP recording",
    ]
    return FieldSeries(
        u=u,
        dt=series.dt * max(int(tr_stride), 1),
        dx=series.dx,
        mask=series.mask,
        geometry=series.geometry,
        family=series.family,
        seed=series.seed,
        notes=notes,
        digest=sha256_payload({"bold": series.digest, "stride": int(tr_stride)}),
        nu=series.nu,
    )


def observe_sparse_electrodes(series: FieldSeries, n_sites: int = 8, seed: int = 0) -> dict[str, Any]:
    """ECoG-like samples of the field. Sparse coverage, not implant CAD."""

    rng = np.random.default_rng(int(seed))
    interior = np.argwhere(series.mask)
    pick = interior[rng.choice(len(interior), size=min(int(n_sites), len(interior)), replace=False)]
    traces = np.stack([series.u[:, 0, i, j, k] for i, j, k in pick], axis=1)
    return {
        "kind": "ecog_sparse",
        "n_sites": int(traces.shape[1]),
        "n_times": int(traces.shape[0]),
        "sites": pick.tolist(),
        "traces": traces,
        "notes": [
            "sparse samples of the latent field; observation-eval only",
            "not implant authoring",
        ],
        "physical_validation": False,
    }


def observe_eeg_mix(series: FieldSeries, n_channels: int = 19, seed: int = 0) -> dict[str, Any]:
    """Linear mixing H of interior voxels. Not source reconstruction."""

    rng = np.random.default_rng(int(seed))
    idx = np.where(series.mask)
    flat = series.u[:, 0][:, idx[0], idx[1], idx[2]]
    mixing = rng.normal(0.0, 1.0 / np.sqrt(flat.shape[1]), size=(int(n_channels), flat.shape[1]))
    y = flat @ mixing.T
    return {
        "kind": "eeg_linear_mix",
        "n_channels": int(n_channels),
        "n_times": int(y.shape[0]),
        "y": y,
        "mixing": mixing,
        "notes": [
            "y(t)=H[u(t)] with a declared random mixing; not a 3-sphere lead field",
            "joint learning of H stays missing",
            "source-reconstructed EEG adapter stays missing",
        ],
        "physical_validation": False,
    }


def electrode_propagation_rmse(series: FieldSeries, report_field: np.ndarray, sites: np.ndarray) -> float:
    truth = np.stack([series.u[:, 0, i, j, k] for i, j, k in sites], axis=1)
    pred = np.stack([report_field[:, 0, i, j, k] for i, j, k in sites], axis=1)
    n = min(truth.shape[0], pred.shape[0])
    return float(np.sqrt(np.mean((pred[:n] - truth[:n]) ** 2)))
