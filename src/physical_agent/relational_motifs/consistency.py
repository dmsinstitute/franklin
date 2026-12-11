"""Provisional G ~ D: rewrite-trace license.

Not axiom-derived. Independent streams must not couple solely to raise RCD.
"""

from __future__ import annotations

import numpy as np


def rewrite_trace(q_row: np.ndarray) -> np.ndarray:
    q = np.asarray(q_row, dtype=int).reshape(-1)
    if q.size < 2:
        return np.zeros(0, dtype=int)
    return np.sign(np.diff(q)).astype(int)


def license_score(q_a: np.ndarray, q_b: np.ndarray, rng: np.random.Generator) -> float:
    da = rewrite_trace(q_a)
    db = rewrite_trace(q_b)
    n = min(len(da), len(db))
    if n < 8:
        return 0.0
    da, db = da[:n], db[:n]
    qa = np.asarray(q_a, dtype=float).reshape(-1)[: n + 1]
    qb = np.asarray(q_b, dtype=float).reshape(-1)[: n + 1]
    m = min(len(qa), len(qb))
    qa, qb = qa[:m], qb[:m]

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        if a.std() < 1e-9 or b.std() < 1e-9:
            return 0.0
        r = float(np.corrcoef(a, b)[0, 1])
        return abs(r) if np.isfinite(r) else 0.0

    sign_obs = float(np.mean(da == db)) if not (np.all(da == 0) or np.all(db == 0)) else 0.0
    sign_null = float(np.mean([np.mean(da == rng.permutation(db)) for _ in range(24)])) if sign_obs else 0.0
    val_obs = _pearson(qa, qb)
    val_null = float(np.mean([_pearson(qa, rng.permutation(qb)) for _ in range(24)]))
    sign_gain = sign_obs - sign_null
    val_gain = (val_obs - val_null) if val_obs >= 0.32 else 0.0
    return max(sign_gain, val_gain)


def licensed(q_a: np.ndarray, q_b: np.ndarray, rng: np.random.Generator, margin: float = 0.12) -> bool:
    return license_score(q_a, q_b, rng) > float(margin)
