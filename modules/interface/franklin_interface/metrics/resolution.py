"""Spatial resolution from a carrier, not from a reconstruction algorithm."""

from __future__ import annotations

import math

from franklin_interface.models.ultrasound import focal_axial_m, focal_width_m
from franklin_interface.tissue.acoustic import C_BRAIN_M_S, wavelength_m


def ultrasound_resolution_m(
    frequency_hz: float,
    *,
    f_number: float,
    c_m_s: float = C_BRAIN_M_S,
) -> dict[str, float]:
    lam = wavelength_m(frequency_hz, c_m_s)
    lateral = focal_width_m(lam, f_number)
    axial = focal_axial_m(lam, f_number)
    return {
        "wavelength_m": lam,
        "lateral_m": lateral,
        "axial_m": axial,
        "effective_m": math.sqrt(lateral * axial),
    }


def eeg_smear_m(fwhm_m: float = 0.030) -> dict[str, float]:
    return {"effective_m": fwhm_m, "fwhm_m": fwhm_m}
