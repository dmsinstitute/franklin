"""Optional heatmap / graph summaries for the Studio page."""

from __future__ import annotations

from typing import Any

import numpy as np


def u_preview(u: np.ndarray, n: int = 48) -> list[float]:
    u = np.asarray(u, dtype=np.float64).ravel()
    if u.size <= n:
        return [float(x) for x in u]
    idx = np.linspace(0, u.size - 1, n).astype(int)
    return [float(u[i]) for i in idx]


def kernel_preview(m: np.ndarray, n: int = 16) -> list[list[float]]:
    m = np.asarray(m, dtype=np.float64)
    if m.ndim != 2:
        return []
    step = max(1, m.shape[0] // n)
    g = m[::step, ::step][:n, :n]
    scale = float(np.max(np.abs(g)) + 1e-9)
    return [[float(v / scale) for v in row] for row in g]
