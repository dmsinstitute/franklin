"""Magnetic: neural currents via B. Catalogue only in v0."""

from __future__ import annotations

from typing import Any

from franklin_interface.catalogue import ROWS


def describe() -> dict[str, Any]:
    row = next(r for r in ROWS if r.id == "magnetic")
    return row.as_dict()


def evaluate(**_kwargs: Any) -> dict[str, Any]:
    return {
        "mechanism": "magnetic",
        "snr": None,
        "resolution_m": None,
        "depth_m": None,
        "bandwidth_hz": None,
        "safety_ok": True,
        "safety": {"class": "recording_passive", "ok": True},
        "missing": ["sensor_model", "lead_field", "SQUID_or_OPM_noise"],
        "notes": [
            "skull is transparent to B; the bottleneck is tesla-scale sensitivity",
            "OPM is the first optical readout of this coupling; analyze mechanism=opm",
        ],
        "physical_validation": False,
    }
