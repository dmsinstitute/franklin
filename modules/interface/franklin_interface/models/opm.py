"""Optically pumped magnetometer: neural B → atomic spin → optical readout.

Light interrogates a vapor cell on the scalp. It does not enter the brain.
This is the existence proof that optical transduction of neural EM works.
Sensitivity is a declared literature-order floor, not a Franklin measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from franklin_interface.hashutil import sha256_payload
from franklin_interface.models import meg as meg_model

# QuSpin-class SERF OPM order of magnitude, estimated.
SENSITIVITY_T_PER_SQRT_HZ = 15e-15
MANUFACTURABILITY = 0.45


@dataclass(frozen=True)
class OPMEstimate:
    b_signal_t: float
    sensitivity_t_per_sqrt_hz: float
    bandwidth_hz: float
    noise_t: float
    snr: float
    meg: dict[str, Any]
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "architecture": "brain_B → spin → optical_readout",
            "light_enters_brain": False,
            "b_signal_t": self.b_signal_t,
            "sensitivity_t_per_sqrt_hz": self.sensitivity_t_per_sqrt_hz,
            "bandwidth_hz": self.bandwidth_hz,
            "noise_t": self.noise_t,
            "snr": self.snr,
            "manufacturability": MANUFACTURABILITY,
            "meg": self.meg,
            "fidelity": "estimated",
            "physical_validation": False,
            "notes": list(self.notes),
        }
        payload["digest"] = sha256_payload(
            {"b": round(self.b_signal_t, 18), "snr": round(self.snr, 6)}
        )
        return payload


def estimate(
    *,
    bandwidth_hz: float = 40.0,
    sensitivity_t_per_sqrt_hz: float = SENSITIVITY_T_PER_SQRT_HZ,
    use_typical_meg: bool = True,
) -> OPMEstimate:
    meg = meg_model.estimate(bandwidth_hz=bandwidth_hz)
    b = meg.b_typical_t if use_typical_meg else meg.b_dipole_t
    noise = sensitivity_t_per_sqrt_hz * (bandwidth_hz ** 0.5)
    snr = b / noise if noise > 0.0 else 0.0
    notes = (
        "OPM-MEG: neural B alters alkali-spin states; a probe beam reads them",
        "not laser → skull → neuron",
        f"sensitivity {sensitivity_t_per_sqrt_hz} T/√Hz is estimated, not measured here",
        "Earth's field, headings, and cross-talk stay missing",
        "a working commercial class exists; this model does not keep a BCI",
        "not physical_validation",
    )
    return OPMEstimate(
        b_signal_t=b,
        sensitivity_t_per_sqrt_hz=sensitivity_t_per_sqrt_hz,
        bandwidth_hz=bandwidth_hz,
        noise_t=noise,
        snr=snr,
        meg=meg.as_dict(),
        notes=notes,
    )
