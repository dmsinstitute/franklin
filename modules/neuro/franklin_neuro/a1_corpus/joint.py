"""Joint A1 encoding + driven ARX on retained (y, I) tensors.

Pearson r vs a shuffled-I null, and ARX vs AR1 (does drive help the
next sample). Not a recovered Heschl's gyrus PDE.
``physical_validation`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from franklin_neuro.a1_corpus.train import _auto_delays, _lag, _ridge
from franklin_neuro.a1_corpus.workspace import ensure_layout


def _pearson_cols(pred: np.ndarray, y: np.ndarray) -> float:
    pred = np.asarray(pred, dtype=float)
    y = np.asarray(y, dtype=float)
    if pred.ndim == 1:
        pred = pred[:, None]
        y = y[:, None]
    rs = []
    for c in range(pred.shape[1]):
        a = pred[:, c]
        b = y[:, c]
        if a.std() < 1e-12 or b.std() < 1e-12:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        if np.isfinite(r):
            rs.append(r)
    return float(np.mean(rs)) if rs else float("nan")


def _zscore_train(y: np.ndarray, cut: int) -> np.ndarray:
    mu = y[:cut].mean(axis=0, keepdims=True)
    sd = y[:cut].std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (y - mu) / sd


def fit_driven(path: Path, *, rng: np.random.Generator) -> dict[str, Any] | None:
    blob = np.load(path, allow_pickle=True)
    y = np.asarray(blob["y"], dtype=float)
    i = np.asarray(blob["I"], dtype=float).reshape(-1)
    fs = float(np.asarray(blob["fs"]).reshape(-1)[0]) if "fs" in blob else 100.0
    if y.ndim == 1:
        y = y[None, :]
    if float(np.std(i)) < 1e-8:
        return None
    delays = _auto_delays(fs, None)
    n_t = min(y.shape[1], i.shape[0])
    y = y[:, :n_t].T
    cut = max(delays + 8, int(0.8 * n_t))
    if cut >= n_t - delays:
        return None
    y = _zscore_train(y, cut)
    x = _lag(i[:n_t], delays)
    x_tr, x_te = x[:cut], x[cut:]
    y_tr, y_te = y[:cut], y[cut:]
    w = _ridge(x_tr, y_tr, 10.0)
    pred = x_te @ w
    r = _pearson_cols(pred, y_te)
    shift = int(rng.integers(delays, max(delays + 1, n_t - cut)))
    x_null = _lag(np.roll(i[:n_t], shift), delays)[cut:]
    r_null = _pearson_cols(x_null @ w, y_te)

    # ARX: y_{t+1} ~ [y_t, I_lags_t] vs AR1: y_{t+1} ~ y_t
    y_next = y[1:]
    y_now = y[:-1]
    x_ar = x[:-1]
    cut_ar = min(cut, len(y_next) - 8)
    if cut_ar < delays + 2:
        return None
    arx_tr = np.concatenate([y_now[:cut_ar], x_ar[:cut_ar]], axis=1)
    arx_te = np.concatenate([y_now[cut_ar:], x_ar[cut_ar:]], axis=1)
    w_arx = _ridge(arx_tr, y_next[:cut_ar], 1.0)
    w_ar1 = _ridge(y_now[:cut_ar], y_next[:cut_ar], 1.0)
    r_arx = _pearson_cols(arx_te @ w_arx, y_next[cut_ar:])
    r_ar1 = _pearson_cols(y_now[cut_ar:] @ w_ar1, y_next[cut_ar:])
    return {
        "file": str(path),
        "dataset": path.parent.name,
        "n_times": int(n_t),
        "n_channels": int(y.shape[1]),
        "fs": float(fs),
        "delays": int(delays),
        "encoding_r": r,
        "shuffle_r": r_null,
        "beats_shuffle": bool(np.isfinite(r) and np.isfinite(r_null) and r > r_null),
        "arx_r": r_arx,
        "ar1_r": r_ar1,
        "drive_helps_ar1": bool(np.isfinite(r_arx) and np.isfinite(r_ar1) and r_arx > r_ar1),
        "kernel_mean": w.mean(axis=1),
    }


def train_joint(*, root: Path | None = None, seed: int = 0) -> dict[str, Any]:
    root = ensure_layout(root)
    rng = np.random.default_rng(int(seed))
    rows = []
    kernels = []
    skipped = 0
    for deriv in sorted((root / "derivatives").glob("ds*")):
        for path in sorted(deriv.glob("*.npz")):
            fit = fit_driven(path, rng=rng)
            if fit is None:
                skipped += 1
                continue
            kernels.append(fit.pop("kernel_mean"))
            rows.append(fit)
    if not rows:
        return {
            "ok": False,
            "error": "no tensors with nonzero I",
            "skipped_zero_I": skipped,
            "physical_validation": False,
        }
    by_ds: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_ds.setdefault(row["dataset"], []).append(row)

    def _mean(key: str, items: list[dict[str, Any]]) -> float:
        vals = [float(r[key]) for r in items if np.isfinite(r.get(key, float("nan")))]
        return float(np.mean(vals)) if vals else float("nan")

    datasets = {
        dsid: {
            "n_files": len(items),
            "mean_encoding_r": _mean("encoding_r", items),
            "mean_shuffle_r": _mean("shuffle_r", items),
            "n_beats_shuffle": sum(1 for r in items if r.get("beats_shuffle")),
            "mean_arx_r": _mean("arx_r", items),
            "mean_ar1_r": _mean("ar1_r", items),
            "n_drive_helps": sum(1 for r in items if r.get("drive_helps_ar1")),
        }
        for dsid, items in by_ds.items()
    }
    lengths = {len(k) for k in kernels}
    mean_kernel = None
    if len(lengths) == 1:
        mean_kernel = np.mean(np.stack(kernels, axis=0), axis=0)
    summary = {
        "ok": True,
        "n_files": len(rows),
        "skipped_zero_I": skipped,
        "mean_encoding_r": _mean("encoding_r", rows),
        "mean_shuffle_r": _mean("shuffle_r", rows),
        "n_beats_shuffle": sum(1 for r in rows if r.get("beats_shuffle")),
        "mean_arx_r": _mean("arx_r", rows),
        "mean_ar1_r": _mean("ar1_r", rows),
        "n_drive_helps": sum(1 for r in rows if r.get("drive_helps_ar1")),
        "datasets": datasets,
        "physical_validation": False,
        "notes": [
            "Joint delayed-I ridge + driven ARX on retained tensors.",
            "Pearson r vs shuffled I. Not a recovered A1 PDE.",
            "Files with I=0 (no stimulus) are excluded.",
        ],
    }
    out = root / "models" / "joint"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(
        json.dumps({k: v for k, v in summary.items()}, indent=2, default=float) + "\n",
        encoding="utf-8",
    )
    (out / "fits.json").write_text(json.dumps(rows, indent=2, default=float) + "\n", encoding="utf-8")
    if mean_kernel is not None:
        np.savez_compressed(out / "mean_kernel.npz", k=mean_kernel.astype(np.float32))
    summary["files"] = rows
    return summary
