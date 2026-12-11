"""Bulk Faraday magneto-optic sensing of neural B.

    θ = V B L

This is not an OPM. Atomic-spin OPM is a different (working) mechanism.
Bulk Faraday at MEG fields is expected to be hopeless without huge
cavity enhancement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from franklin_interface.hashutil import sha256_payload
from franklin_interface.materials import get_material, shot_phase_rms
from franklin_interface.models import meg as meg_model

DEFAULT_LENGTH_M = 0.01
DEFAULT_FINESSE = 1.0
DEFAULT_POWER_W = 1e-3
LOCKIN_BANDWIDTH_HZ = 1.0


@dataclass(frozen=True)
class FaradayEstimate:
    material_id: str
    b_t: float
    length_m: float
    finesse: float
    theta_rad: float
    shot_phase_rms: float
    snr: float
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "architecture": "brain_B → Faraday_rotation → polarimeter",
            "light_enters_brain": False,
            "material_id": self.material_id,
            "b_t": self.b_t,
            "length_m": self.length_m,
            "finesse": self.finesse,
            "theta_rad": self.theta_rad,
            "shot_phase_rms": self.shot_phase_rms,
            "snr": self.snr,
            "fidelity": "estimated",
            "physical_validation": False,
            "notes": list(self.notes),
        }
        payload["digest"] = sha256_payload(
            {"m": self.material_id, "F": self.finesse, "snr": round(self.snr, 12)}
        )
        return payload


def estimate(
    *,
    material_id: str = "tgg",
    length_m: float = DEFAULT_LENGTH_M,
    finesse: float = DEFAULT_FINESSE,
    optical_power_w: float = DEFAULT_POWER_W,
    use_typical_meg: bool = True,
) -> FaradayEstimate:
    material = get_material(material_id)
    if material.verdet_rad_per_t_m is None:
        raise ValueError(f"{material.id} has no Verdet constant")
    meg = meg_model.estimate()
    b = meg.b_typical_t if use_typical_meg else meg.b_dipole_t
    theta = material.verdet_rad_per_t_m * b * length_m * finesse
    shot = shot_phase_rms(
        power_w=optical_power_w,
        wavelength_m=material.wavelength_m,
        bandwidth_hz=LOCKIN_BANDWIDTH_HZ,
    )
    snr = theta / shot if shot > 0.0 else 0.0
    notes = (
        "Faraday: θ = V B L, optionally × finesse as a crude cavity",
        "this is not an OPM; spin coherence is the reason OPMs work",
        "MEG B is ~100 fT; bulk Verdet is the bottleneck",
        "not physical_validation",
    )
    return FaradayEstimate(
        material_id=material.id,
        b_t=b,
        length_m=length_m,
        finesse=finesse,
        theta_rad=theta,
        shot_phase_rms=shot,
        snr=snr,
        notes=notes,
    )
