"""Electro-optic (Pockels) scalp transducer.

    E_neural → Δn → Δφ_light

Light stays in a crystal / waveguide / resonator on the helmet.
Whether this beats electrodes is the engineering question.

Baseband thermal (dn/dT) swamps the Pockels shift. An RF bias / lock-in
moves the readout off the thermal 1/f — that is the interesting case.
Finesse is a crude resonator enhancement, not a full cavity model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from franklin_interface.hashutil import sha256_payload
from franklin_interface.materials import OpticMaterial, get_material, shot_phase_rms
from franklin_interface.models import eeg as eeg_model

DEFAULT_LENGTH_M = 0.01
DEFAULT_FINESSE = 1.0
DEFAULT_POWER_W = 1e-3
LOCKIN_BANDWIDTH_HZ = 1.0
# Unstabilized, estimated. Stabilized δT is still missing as a model.
DT_BASEBAND_K = 1e-4


def pockels_dn(material: OpticMaterial, e_v_per_m: float) -> float:
    if material.r_m_per_v is None:
        raise ValueError(f"{material.id} has no Pockels coefficient")
    return 0.5 * material.n**3 * material.r_m_per_v * e_v_per_m


def phase_rad(delta_n: float, length_m: float, wavelength_m: float, finesse: float) -> float:
    if wavelength_m <= 0.0 or length_m < 0.0 or finesse < 1.0:
        raise ValueError("wavelength, length, and finesse>=1 required")
    single = 2.0 * math.pi * delta_n * length_m / wavelength_m
    return finesse * single


@dataclass(frozen=True)
class ElectroOpticEstimate:
    material_id: str
    e_v_per_m: float
    length_m: float
    finesse: float
    delta_n: float
    delta_phi_rad: float
    shot_phase_rms: float
    thermal_phase_baseband_rad: float
    snr_shot: float
    snr_baseband_thermal: float
    snr: float
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "architecture": "brain_E → Δn → optical_phase",
            "light_enters_brain": False,
            "material_id": self.material_id,
            "e_v_per_m": self.e_v_per_m,
            "length_m": self.length_m,
            "finesse": self.finesse,
            "delta_n": self.delta_n,
            "delta_phi_rad": self.delta_phi_rad,
            "shot_phase_rms": self.shot_phase_rms,
            "thermal_phase_baseband_rad": self.thermal_phase_baseband_rad,
            "snr_shot": self.snr_shot,
            "snr_baseband_thermal": self.snr_baseband_thermal,
            "snr": self.snr,
            "fidelity": "estimated",
            "physical_validation": False,
            "notes": list(self.notes),
        }
        payload["digest"] = sha256_payload(
            {
                "m": self.material_id,
                "F": self.finesse,
                "snr": round(self.snr, 8),
            }
        )
        return payload


def estimate(
    *,
    material_id: str = "linbo3",
    length_m: float = DEFAULT_LENGTH_M,
    finesse: float = DEFAULT_FINESSE,
    optical_power_w: float = DEFAULT_POWER_W,
    use_typical_eeg: bool = True,
) -> ElectroOpticEstimate:
    material = get_material(material_id)
    eeg = eeg_model.estimate()
    v = eeg_model.TYPICAL_SCALP_V if use_typical_eeg else eeg.v_scalp_v
    e_field = v / eeg.smear_fwhm_m
    dn = pockels_dn(material, e_field)
    dphi = phase_rad(dn, length_m, material.wavelength_m, finesse)
    shot = shot_phase_rms(
        power_w=optical_power_w,
        wavelength_m=material.wavelength_m,
        bandwidth_hz=LOCKIN_BANDWIDTH_HZ,
    )
    dn_th = abs(material.dn_dt_per_k) * DT_BASEBAND_K
    dphi_th = phase_rad(dn_th, length_m, material.wavelength_m, finesse)
    snr_shot = dphi / shot if shot > 0.0 else 0.0
    snr_th = dphi / dphi_th if dphi_th > 0.0 else 0.0
    notes = (
        "Pockels: Δn = (1/2) n³ r E; Δφ = F × 2π Δn L / λ",
        "scalp transducer: light does not enter the brain",
        "E ≈ V_scalp / smear using typical 20 µV EEG, not the pessimistic dipole formula",
        "baseband dn/dT swamps Δn; reported SNR is RF-bias / lock-in (shot-noise)",
        f"baseband thermal SNR at δT={DT_BASEBAND_K} K is {snr_th:.3g} (discard that path)",
        "finesse is a crude cavity multiplier, not a PDH / ring model",
        "electrode SNR is tens; this has to beat that to be interesting",
        "not physical_validation",
    )
    return ElectroOpticEstimate(
        material_id=material.id,
        e_v_per_m=e_field,
        length_m=length_m,
        finesse=finesse,
        delta_n=dn,
        delta_phi_rad=dphi,
        shot_phase_rms=shot,
        thermal_phase_baseband_rad=dphi_th,
        snr_shot=snr_shot,
        snr_baseband_thermal=snr_th,
        snr=snr_shot,
        notes=notes,
    )
