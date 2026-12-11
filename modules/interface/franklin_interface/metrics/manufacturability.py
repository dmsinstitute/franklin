"""Declared manufacturability of a helmet-scale optical array. Not a BOM."""

from __future__ import annotations

SCORES: dict[str, float] = {
    "opm_vapor_cell": 0.45,
    "bulk_crystal": 0.55,
    "polymer_film": 0.65,
    "foundry_photonics": 0.50,
    "through_skull_laser": 0.20,
}


def score(kind: str) -> float:
    if kind not in SCORES:
        raise ValueError(f"unknown manufacturability class {kind!r}")
    return SCORES[kind]
