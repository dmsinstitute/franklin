"""Ordinary EEG: quasi-static dipole + volume-conduction smear.

Does not import the Neuro extra. Homogeneous-medium dipole plus a declared
skull attenuation. Not an MRI, not an inverse solution.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from franklin_interface.hashutil import sha256_payload
from franklin_interface.tissue.conductivity import (
    SIGMA_BRAIN_S_PER_M,
    SIGMA_SKULL_S_PER_M,
    ConductivityStack,
    default_stack,
)

# Radial cortical dipole, order of magnitude for a synchronized patch.
DEFAULT_DIPOLE_A_M = 10e-9
# Source-to-scalp path through CSF/skull/scalp.
DEFAULT_DEPTH_M = 0.020
HEAD_RADIUS_M = 0.090
# Volume-conduction smear FWHM at the scalp. cm-scale, not a subject.
SMEAR_FWHM_M = 0.030
# EEG band of interest for SNR (not the sampling clock).
BANDWIDTH_HZ = 40.0
ELECTRODE_NOISE_V_RMS = 1e-6
# Typical scalp EEG for the default dipole after skull, declared check scale.
TYPICAL_SCALP_V = 20e-6


def infinite_medium_potential_v(
    dipole_a_m: float,
    distance_m: float,
    sigma_s_per_m: float,
) -> float:
    """On-axis potential of a current dipole in an infinite conductor."""

    if distance_m <= 0.0 or sigma_s_per_m <= 0.0:
        raise ValueError("distance and conductivity must be positive")
    return dipole_a_m / (4.0 * math.pi * sigma_s_per_m * distance_m**2)


def skull_attenuation(stack: ConductivityStack) -> float:
    """Crude three-layer factor: σ_skull / σ_brain.

    A 3-sphere series expansion is the next model, not this one.
    """

    return stack.skull_s_per_m / stack.brain_s_per_m


@dataclass(frozen=True)
class EEGEstimate:
    dipole_a_m: float
    depth_m: float
    v_homogeneous_v: float
    v_scalp_v: float
    smear_fwhm_m: float
    bandwidth_hz: float
    electrode_noise_v: float
    snr: float
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "dipole_a_m": self.dipole_a_m,
            "depth_m": self.depth_m,
            "v_homogeneous_v": self.v_homogeneous_v,
            "v_scalp_v": self.v_scalp_v,
            "smear_fwhm_m": self.smear_fwhm_m,
            "bandwidth_hz": self.bandwidth_hz,
            "electrode_noise_v": self.electrode_noise_v,
            "snr": self.snr,
            "temporal_resolution": "excellent",
            "spatial_resolution": "limited by volume conduction",
            "fidelity": "estimated",
            "physical_validation": False,
            "notes": list(self.notes),
        }
        payload["digest"] = sha256_payload(
            {
                "p": self.dipole_a_m,
                "v": round(self.v_scalp_v, 12),
                "smear": self.smear_fwhm_m,
            }
        )
        return payload


def estimate(
    *,
    dipole_a_m: float = DEFAULT_DIPOLE_A_M,
    depth_m: float = DEFAULT_DEPTH_M,
    stack: ConductivityStack | None = None,
    smear_fwhm_m: float = SMEAR_FWHM_M,
    bandwidth_hz: float = BANDWIDTH_HZ,
    electrode_noise_v: float = ELECTRODE_NOISE_V_RMS,
) -> EEGEstimate:
    tissue = stack or default_stack()
    v_hom = infinite_medium_potential_v(dipole_a_m, depth_m, tissue.brain_s_per_m)
    atten = skull_attenuation(tissue)
    v_scalp = v_hom * atten
    snr = v_scalp / electrode_noise_v if electrode_noise_v > 0.0 else float("inf")
    notes = (
        "quasi-static ∇·(σ ∇V) = ∇·J; infinite-medium on-axis dipole",
        f"skull attenuation estimated as σ_skull/σ_brain = {atten:.4f}",
        "volume conduction smear is declared FWHM, not an inverse",
        "not the Neuro extra, not a 3-sphere series, not a subject",
        "typical scalp EEG is tens of µV; this formula is an order-of-magnitude check",
        f"reference typical_scalp_v={TYPICAL_SCALP_V}",
        f"sigma_brain={SIGMA_BRAIN_S_PER_M} S/m, sigma_skull={SIGMA_SKULL_S_PER_M} S/m",
    )
    return EEGEstimate(
        dipole_a_m=dipole_a_m,
        depth_m=depth_m,
        v_homogeneous_v=v_hom,
        v_scalp_v=v_scalp,
        smear_fwhm_m=smear_fwhm_m,
        bandwidth_hz=bandwidth_hz,
        electrode_noise_v=electrode_noise_v,
        snr=snr,
        notes=notes,
    )
