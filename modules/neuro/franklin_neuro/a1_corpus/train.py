"""Ridge encoding: delayed stimulus envelope → neural channels.

Held-out last 20% vs persistence. Not a recovered cortical law.
``physical_validation`` stays false.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from franklin_neuro.a1_corpus.workspace import ensure_layout


def _lag(x: np.ndarray, delays: int) -> np.ndarray:
    x = np.asarray(x, dtype=float).reshape(-1)
    cols = [np.roll(x, d) for d in range(int(delays))]
    out = np.stack(cols, axis=1)
    if delays:
        out[: delays - 1] = 0.0
    return out


def _ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    xtx = x.T @ x
    n = xtx.shape[0]
    return np.linalg.solve(xtx + float(lam) * np.eye(n), x.T @ y)


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    err = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return float(np.sqrt(np.mean(err**2))) if err.size else float("nan")


def _auto_delays(fs: float, delays: int | None) -> int:
    if delays is not None:
        return int(delays)
    # ~400 ms of lags for electrophys; ~16 s for BOLD TR series.
    if fs >= 20.0:
        return 40
    return max(6, int(round(16.0 * fs)))


def train_from_npz(path: Path, *, delays: int | None = None, lam: float = 10.0) -> dict[str, Any]:
    blob = np.load(path, allow_pickle=True)
    y = np.asarray(blob["y"], dtype=float)
    i = np.asarray(blob["I"], dtype=float).reshape(-1)
    fs = float(np.asarray(blob["fs"]).reshape(-1)[0]) if "fs" in blob else 100.0
    delays = _auto_delays(fs, delays)
    if y.ndim == 1:
        y = y[None, :]
    n_t = min(y.shape[1], i.shape[0])
    y = y[:, :n_t].T
    x = _lag(i[:n_t], delays)
    cut = max(delays + 8, int(0.8 * n_t))
    if cut >= n_t:
        cut = max(delays + 2, n_t - max(1, n_t // 5))
    x_tr, x_te = x[:cut], x[cut:]
    y_tr, y_te = y[:cut], y[cut:]
    if len(x_te) == 0 or len(x_tr) < delays:
        return {
            "file": str(path),
            "n_times": int(n_t),
            "n_channels": int(y.shape[1]),
            "heldout_rmse": float("nan"),
            "persistence_rmse": float("nan"),
            "beats_persistence": False,
            "weights_shape": [int(delays), int(y.shape[1])],
            "delays": int(delays),
            "fs": float(fs),
            "weights": np.zeros((delays, y.shape[1])),
        }
    w = _ridge(x_tr, y_tr, lam)
    pred = x_te @ w
    persist = np.repeat(y_tr[-1][None, :], len(y_te), axis=0)
    return {
        "file": str(path),
        "n_times": int(n_t),
        "n_channels": int(y.shape[1]),
        "heldout_rmse": _rmse(pred, y_te),
        "persistence_rmse": _rmse(persist, y_te),
        "beats_persistence": _rmse(pred, y_te) < _rmse(persist, y_te),
        "weights_shape": list(w.shape),
        "delays": int(delays),
        "fs": float(fs),
        "weights": w,
    }


def train_dataset(dsid: str, *, root: Path | None = None) -> dict[str, Any]:
    root = ensure_layout(root)
    deriv = root / "derivatives" / dsid
    files = sorted(deriv.glob("*.npz"))
    if not files:
        return {
            "ok": False,
            "dataset": dsid,
            "error": "no standardized npz; run preprocess first",
            "physical_validation": False,
        }
    rows = []
    weights = None
    for path in files:
        fit = train_from_npz(path)
        weights = fit.pop("weights")
        rows.append(fit)
    beat = sum(1 for r in rows if r.get("beats_persistence"))
    model_dir = root / "models" / dsid
    model_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "ok": True,
        "dataset": dsid,
        "n_files": len(rows),
        "n_beats_persistence": beat,
        "files": rows,
        "physical_validation": False,
        "notes": [
            "Ridge on delayed envelope. Not Heschl's gyrus.",
            "Not a governing PDE. Held-out RMSE is the score.",
        ],
    }
    (model_dir / "summary.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "files"}, indent=2) + "\n", encoding="utf-8")
    (model_dir / "fits.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    if weights is not None:
        np.savez_compressed(model_dir / "last_weights.npz", w=weights)
    return summary


def train_ready(*, root: Path | None = None) -> dict[str, Any]:
    root = ensure_layout(root)
    jobs = []
    for deriv in sorted((root / "derivatives").glob("*")):
        if deriv.is_dir() and any(deriv.glob("*.npz")):
            jobs.append(train_dataset(deriv.name, root=root))
    return {
        "ok": any(j.get("ok") for j in jobs),
        "jobs": jobs,
        "physical_validation": False,
    }
