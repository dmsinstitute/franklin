"""Memory separability helpers."""

from __future__ import annotations

import numpy as np


def separability(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a) + np.linalg.norm(b) + 1e-9)
    return float(np.linalg.norm(a - b) / denom)
