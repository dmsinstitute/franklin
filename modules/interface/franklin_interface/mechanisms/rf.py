"""RF / microwave dielectric response. Catalogue only in v0."""

from __future__ import annotations

from typing import Any

from franklin_interface.catalogue import ROWS


def describe() -> dict[str, Any]:
    row = next(r for r in ROWS if r.id == "rf")
    return row.as_dict()


def evaluate(**_kwargs: Any) -> dict[str, Any]:
    return {
        "mechanism": "rf",
        "snr": None,
        "resolution_m": None,
        "depth_m": None,
        "bandwidth_hz": None,
        "safety_ok": None,
        "safety": {"class": "sar_limited", "ok": None},
        "missing": ["dielectric_model", "SAR", "wavelength_vs_head"],
        "notes": [
            "resolution and safety fight: shorter λ heats more",
            "no physics model in v0",
        ],
        "physical_validation": False,
    }
