"""Simplest acousto-electric coupling: Δσ/σ ≈ K_ae P.

Two sources:

* neural_passive — the BCI hypothesis (neural J only).
* injected_current — classical AET. A conductivity imager, not a neural decoder.

The ultrasound-modulated voltage is estimated as

    V_AE ≈ (Δσ/σ) × overlap × V_electrical

Optimistic overlap = 1 (entire generating volume in the focus).
Realistic overlap = Vol_focus / Vol_smear, clipped to 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from franklin_interface.hashutil import sha256_payload
from franklin_interface.metrics.snr import electrode_noise_rms
from franklin_interface.models import eeg as eeg_model
from franklin_interface.models import ultrasound as us_model
from franklin_interface.tissue.conductivity import SIGMA_BRAIN_S_PER_M

# Literature-order acousto-electric coefficient (Lavandier / Jossinet scale).
K_AE_PER_PA = 1e-9
# Cortical generating patch for a 10 nA·m dipole, estimated.
SOURCE_VOLUME_M3 = 1e-7  # 100 mm³
# Injected-current AET, not neural.
INJECTED_CURRENT_A = 1e-3
# Transfer resistance of a ~2 mm equivalent sphere in brain: 1/(4πσa).
INJECTED_TRANSFER_OHM = 1.0 / (4.0 * math.pi * SIGMA_BRAIN_S_PER_M * 0.002)

Mode = Literal["neural_passive", "injected_current"]


def relative_conductivity(pressure_pa: float, k_ae_per_pa: float = K_AE_PER_PA) -> float:
    return k_ae_per_pa * pressure_pa


def overlap_fraction(focal_volume_m3: float, source_volume_m3: float) -> float:
    if source_volume_m3 <= 0.0:
        raise ValueError("source_volume_m3 must be positive")
    return min(1.0, focal_volume_m3 / source_volume_m3)


@dataclass(frozen=True)
class AcoustoElectricEstimate:
    mode: Mode
    k_ae_per_pa: float
    delta_sigma_over_sigma: float
    v_electrical_v: float
    v_ae_optimistic_v: float
    v_ae_realistic_v: float
    overlap: float
    noise_broadband_v: float
    noise_lockin_v: float
    snr_broadband: float
    snr_lockin_optimistic: float
    snr_lockin_realistic: float
    eeg: dict[str, Any]
    ultrasound: dict[str, Any]
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "mode": self.mode,
            "k_ae_per_pa": self.k_ae_per_pa,
            "delta_sigma_over_sigma": self.delta_sigma_over_sigma,
            "v_electrical_v": self.v_electrical_v,
            "v_ae_optimistic_v": self.v_ae_optimistic_v,
            "v_ae_realistic_v": self.v_ae_realistic_v,
            "overlap": self.overlap,
            "noise_broadband_v": self.noise_broadband_v,
            "noise_lockin_v": self.noise_lockin_v,
            "snr_broadband": self.snr_broadband,
            "snr_lockin_optimistic": self.snr_lockin_optimistic,
            "snr_lockin_realistic": self.snr_lockin_realistic,
            "eeg": self.eeg,
            "ultrasound": self.ultrasound,
            "fidelity": "estimated",
            "physical_validation": False,
            "notes": list(self.notes),
        }
        payload["digest"] = sha256_payload(
            {
                "mode": self.mode,
                "d": round(self.delta_sigma_over_sigma, 12),
                "snr": round(self.snr_lockin_realistic, 8),
            }
        )
        return payload


def estimate(
    *,
    mode: Mode = "neural_passive",
    frequency_hz: float = 5e5,
    aperture_m: float = 0.05,
    focal_depth_m: float = 0.03,
    p_water_pa: float = 1e6,
    duty_cycle: float = 0.01,
    lockin_bandwidth_hz: float = 1.0,
    k_ae_per_pa: float = K_AE_PER_PA,
    injected_current_a: float = INJECTED_CURRENT_A,
) -> AcoustoElectricEstimate:
    eeg = eeg_model.estimate()
    us = us_model.estimate(
        frequency_hz=frequency_hz,
        aperture_m=aperture_m,
        focal_depth_m=focal_depth_m,
        p_water_pa=p_water_pa,
        duty_cycle=duty_cycle,
    )
    dsigma = relative_conductivity(us.p_brain_pa, k_ae_per_pa)
    smear_vol = (4.0 / 3.0) * math.pi * (0.5 * eeg.smear_fwhm_m) ** 3
    source_vol = min(SOURCE_VOLUME_M3, smear_vol)
    overlap = overlap_fraction(us.focal_volume_m3, source_vol)

    if mode == "neural_passive":
        v_el = eeg.v_scalp_v
        notes_src = (
            "neural_passive: V_electrical is the estimated scalp EEG from neural J",
            "this is the BCI hypothesis, not injected-current AET",
        )
    elif mode == "injected_current":
        v_el = injected_current_a * INJECTED_TRANSFER_OHM
        notes_src = (
            "injected_current: classical AET / conductivity imaging",
            "not a neural decoder; the current is ours, not the brain's",
        )
    else:
        raise ValueError(f"unknown mode {mode!r}")

    v_opt = dsigma * v_el
    v_real = dsigma * overlap * v_el
    n_bb = eeg.electrode_noise_v
    n_lo = electrode_noise_rms(bandwidth_hz=lockin_bandwidth_hz, frequency_hz=frequency_hz)
    snr_bb = v_real / n_bb if n_bb > 0.0 else 0.0
    snr_opt = v_opt / n_lo if n_lo > 0.0 else 0.0
    snr_real = v_real / n_lo if n_lo > 0.0 else 0.0
    typical_scale = (
        eeg_model.TYPICAL_SCALP_V / eeg.v_scalp_v if eeg.v_scalp_v > 0.0 else 1.0
    )
    notes = notes_src + (
        f"Δσ/σ = K_ae P_brain with K_ae={k_ae_per_pa} /Pa (estimated)",
        "optimistic: entire generating volume lies in the focus",
        "realistic: overlap = Vol_focus / Vol_source, clipped to 1",
        "lock-in at f_US; CW heating is a separate safety metric",
        (
            f"dipole formula scalp V={eeg.v_scalp_v:.3g}; typical EEG "
            f"{eeg_model.TYPICAL_SCALP_V} V would scale realistic lock-in SNR "
            f"by {typical_scale:.0f}× → {snr_real * typical_scale:.3g}"
        ),
        "not physical_validation",
    )
    return AcoustoElectricEstimate(
        mode=mode,
        k_ae_per_pa=k_ae_per_pa,
        delta_sigma_over_sigma=dsigma,
        v_electrical_v=v_el,
        v_ae_optimistic_v=v_opt,
        v_ae_realistic_v=v_real,
        overlap=overlap,
        noise_broadband_v=n_bb,
        noise_lockin_v=n_lo,
        snr_broadband=snr_bb,
        snr_lockin_optimistic=snr_opt,
        snr_lockin_realistic=snr_real,
        eeg=eeg.as_dict(),
        ultrasound=us.as_dict(),
        notes=notes,
    )
