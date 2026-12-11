"""Optical: photons. Catalogue only in v0 — skull is the bottleneck."""

from __future__ import annotations

from typing import Any

from franklin_interface.catalogue import ROWS
from franklin_interface.metrics.penetration import optical_through_skull


def describe() -> dict[str, Any]:
    row = next(r for r in ROWS if r.id == "optical")
    return row.as_dict()


def evaluate(**_kwargs: Any) -> dict[str, Any]:
    return {
        "mechanism": "optical",
        "snr": None,
        "resolution_m": None,
        "depth_m": None,
        "bandwidth_hz": None,
        "safety_ok": True,
        "safety": {"class": "optical", "ok": True},
        "penetration": optical_through_skull(),
        "missing": ["scattering_model", "fluorophore", "window"],
        "notes": [
            "intact adult skull is the bottleneck for laser→neuron",
            "optoelectronic transduction (scalp transducer, light outside) is the other search",
        ],
        "physical_validation": False,
    }
