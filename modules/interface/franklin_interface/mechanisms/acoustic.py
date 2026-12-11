"""Ultrasound: mechanical/acoustic. Focused-beam model is the v0 physics."""

from __future__ import annotations

from typing import Any

from franklin_interface.catalogue import ROWS
from franklin_interface.models import ultrasound as us_model


def describe() -> dict[str, Any]:
    row = next(r for r in ROWS if r.id == "ultrasound")
    return row.as_dict()


def evaluate(**kwargs: Any) -> dict[str, Any]:
    est = us_model.estimate(
        frequency_hz=float(kwargs.get("frequency_hz", 5e5)),
        aperture_m=float(kwargs.get("aperture_m", 0.05)),
        focal_depth_m=float(kwargs.get("focal_depth_m", 0.03)),
        p_water_pa=float(kwargs.get("p_water_pa", 1e6)),
        duty_cycle=float(kwargs.get("duty_cycle", 0.01)),
    )
    return {
        "mechanism": "ultrasound",
        "snr": None,
        "resolution_m": est.focal_width_m,
        "depth_m": est.focal_depth_m,
        "bandwidth_hz": est.frequency_hz,
        "safety_ok": est.safety_ok,
        "safety": {
            "mechanical_index": est.mi,
            "ispta_w_m2": est.ispta_w_m2,
            "ok": est.safety_ok,
        },
        "detail": est.as_dict(),
        "notes": [
            "SNR is not defined until a coupling (echo, AE, force) is chosen",
            "this row is the carrier, not the neural measurand",
        ],
        "physical_validation": False,
    }
