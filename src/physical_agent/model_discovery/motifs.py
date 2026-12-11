"""Reusable dynamical motifs from successful discoveries."""

from __future__ import annotations

from collections import Counter
from typing import Any

_STORE: Counter[str] = Counter()


def record_terms(terms: list[str], *, domain: str = "") -> None:
    for t in terms:
        _STORE[f"{domain}:{t}" if domain else t] += 1


def frequencies(*, domain: str = "") -> dict[str, float]:
    items = {k: float(v) for k, v in _STORE.items() if not domain or k.startswith(f"{domain}:")}
    tot = sum(items.values()) or 1.0
    out = {}
    for k, v in items.items():
        name = k.split(":", 1)[-1]
        out[name] = v / tot
    return out


def as_dict() -> dict[str, Any]:
    return {"counts": dict(_STORE), "role": "compounding_priors"}
