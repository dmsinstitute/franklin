"""Electric: extracellular potential. EEG model is the v0 physics."""

from __future__ import annotations

from typing import Any

from franklin_interface.catalogue import ROWS
from franklin_interface.metrics.bandwidth import electrical_bandwidth_hz
from franklin_interface.metrics.resolution import eeg_smear_m
from franklin_interface.models import eeg as eeg_model


def describe() -> dict[str, Any]:
    row = next(r for r in ROWS if r.id == "electric")
    return row.as_dict()


def evaluate(**kwargs: Any) -> dict[str, Any]:
    est = eeg_model.estimate(
        dipole_a_m=float(kwargs.get("dipole_a_m", eeg_model.DEFAULT_DIPOLE_A_M)),
        depth_m=float(kwargs.get("depth_m", eeg_model.DEFAULT_DEPTH_M)),
    )
    res = eeg_smear_m(est.smear_fwhm_m)
    return {
        "mechanism": "electric",
        "snr": est.snr,
        "resolution_m": res["effective_m"],
        "depth_m": est.depth_m,
        "bandwidth_hz": electrical_bandwidth_hz(),
        "safety_ok": True,
        "safety": {"class": "recording_passive", "ok": True},
        "detail": est.as_dict(),
        "physical_validation": False,
    }
