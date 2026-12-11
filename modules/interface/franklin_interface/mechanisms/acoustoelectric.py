"""Acousto-electric: ultrasound-localized electrical sensing."""

from __future__ import annotations

from typing import Any

from franklin_interface.catalogue import ROWS
from franklin_interface.metrics.bandwidth import acoustoelectric_information_bandwidth_hz
from franklin_interface.models import acoustoelectric as ae_model


def describe() -> dict[str, Any]:
    row = next(r for r in ROWS if r.id == "acoustoelectric")
    return row.as_dict()


def evaluate(**kwargs: Any) -> dict[str, Any]:
    mode = str(kwargs.get("mode", "neural_passive"))
    if mode not in {"neural_passive", "injected_current"}:
        raise ValueError("mode must be neural_passive or injected_current")
    est = ae_model.estimate(
        mode=mode,  # type: ignore[arg-type]
        frequency_hz=float(kwargs.get("frequency_hz", 5e5)),
        aperture_m=float(kwargs.get("aperture_m", 0.05)),
        focal_depth_m=float(kwargs.get("focal_depth_m", 0.03)),
        p_water_pa=float(kwargs.get("p_water_pa", 1e6)),
        duty_cycle=float(kwargs.get("duty_cycle", 0.01)),
        lockin_bandwidth_hz=float(kwargs.get("lockin_bandwidth_hz", 1.0)),
    )
    us = est.ultrasound
    return {
        "mechanism": "acoustoelectric",
        "mode": est.mode,
        "snr": est.snr_lockin_realistic,
        "snr_lockin_optimistic": est.snr_lockin_optimistic,
        "snr_broadband": est.snr_broadband,
        "resolution_m": us["focal_width_m"],
        "depth_m": us["focal_depth_m"],
        "bandwidth_hz": acoustoelectric_information_bandwidth_hz(),
        "safety_ok": bool(us["safety_ok"]),
        "safety": {
            "mechanical_index": us["mechanical_index"],
            "ispta_w_m2": us["ispta_w_m2"],
            "ok": us["safety_ok"],
        },
        "detail": est.as_dict(),
        "physical_validation": False,
    }
