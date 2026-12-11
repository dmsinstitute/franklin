"""Load arbitrary numerical tables. No domain type is stored on the graph."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def load_numeric(path: str | Path) -> np.ndarray:
    """CSV or whitespace table → (n_observations, n_order) float array.

    A leading column named t/time/index is dropped if present. Observation
    names, if any, are discarded — they are not graph attributes.
    """
    text = Path(path).read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if not lines:
        raise ValueError("empty table")
    first = lines[0].replace(",", " ").split()
    skip_header = any(not _is_float(tok) for tok in first)
    body = lines[1:] if skip_header else lines
    rows = []
    for ln in body:
        toks = ln.replace(",", " ").split()
        rows.append([float(tok) for tok in toks if _is_float(tok)])
    if skip_header:
        names = [tok.lower() for tok in first]
        if names and names[0] in {"t", "time", "index"}:
            rows = [r[1:] for r in rows]
    arr = np.asarray(rows, dtype=float)
    if arr.ndim != 2:
        raise ValueError("need a 2-D table")
    # columns are observations if more columns than a single series row-major
    return arr.T


def _is_float(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False
