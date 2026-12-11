"""Causal intervention accuracy (not prediction-only)."""

from __future__ import annotations


def correct_intervention(chosen: str, expected: str) -> bool:
    if chosen.startswith("INTERVENE "):
        chosen = chosen.split()[-1]
    if expected.startswith("INTERVENE "):
        expected = expected.split()[-1]
    return chosen == expected
