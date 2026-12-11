"""Ingest time series and gridded fields."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from physical_agent.model_discovery.types import DiscoveryDataset


def from_timeseries(
    timestamps: np.ndarray,
    observations: dict[str, np.ndarray],
    *,
    controls: dict[str, np.ndarray] | None = None,
    metadata: dict[str, Any] | None = None,
) -> DiscoveryDataset:
    t = np.asarray(timestamps, dtype=float).reshape(-1)
    if t.size < 4:
        raise ValueError("need at least 4 samples")
    obs = {k: np.asarray(v, dtype=float).reshape(-1) for k, v in observations.items()}
    n = t.size
    for k, v in obs.items():
        if v.shape[0] != n:
            raise ValueError(f"observation {k} length {v.shape[0]} != {n}")
    dt = float(np.mean(np.diff(t)))
    return DiscoveryDataset(
        timestamps=t,
        observations=obs,
        controls={k: np.asarray(v, dtype=float) for k, v in (controls or {}).items()},
        dt=dt,
        kind="ode",
        metadata=metadata or {},
    )


def from_grid(
    timestamps: np.ndarray,
    field: np.ndarray,
    *,
    name: str = "u",
    dx: float = 1.0,
    controls: dict[str, np.ndarray] | None = None,
    metadata: dict[str, Any] | None = None,
) -> DiscoveryDataset:
    t = np.asarray(timestamps, dtype=float).reshape(-1)
    u = np.asarray(field, dtype=float)
    if u.ndim != 2 or u.shape[0] != t.size:
        raise ValueError("field must be (T, nx)")
    nx = u.shape[1]
    x = np.linspace(0.0, dx * (nx - 1), nx)
    ctrl = {}
    for key, raw in (controls or {}).items():
        arr = np.asarray(raw, dtype=float)
        if arr.shape[0] != t.size:
            raise ValueError(f"control {key} length {arr.shape[0]} != {t.size}")
        ctrl[key] = arr
    return DiscoveryDataset(
        timestamps=t,
        observations={name: u},
        controls=ctrl,
        spatial_coordinates=x,
        dx=float(dx),
        dt=float(np.mean(np.diff(t))) if t.size > 1 else 0.01,
        kind="pde_field",
        geometry="line",
        metadata=metadata or {},
    )


def load_csv(path: str | Path) -> DiscoveryDataset:
    """CSV with a ``t`` column and one column per state."""
    path = Path(path)
    raw = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    if raw.dtype.names is None:
        raise ValueError("CSV needs a header row with a t column")
    names = list(raw.dtype.names)
    if "t" not in names:
        raise ValueError("CSV must include a t column")
    t = np.asarray(raw["t"], dtype=float)
    obs = {n: np.asarray(raw[n], dtype=float) for n in names if n != "t"}
    return from_timeseries(t, obs, metadata={"source": str(path)})


def split_train_heldout(
    ds: DiscoveryDataset, *, train_frac: float = 0.6
) -> tuple[slice, slice]:
    n = ds.n_times
    cut = max(4, int(n * float(train_frac)))
    cut = min(cut, n - 3)
    return slice(0, cut), slice(cut, n)
