"""Photoacoustics / optoacoustics: optical absorption → ultrasound.

This is the through-skull architecture (light into tissue), not a scalp
EM→optical transducer. Human transcranial operation is the bottleneck.
Not an electrophysiological BCI in this model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from franklin_interface.hashutil import sha256_payload
from franklin_interface.metrics.penetration import optical_through_skull


@dataclass(frozen=True)
class PhotoacousticEstimate:
    architecture: str
    snr: float
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "architecture": self.architecture,
            "light_enters_brain": True,
            "snr": self.snr,
            "penetration": optical_through_skull(),
            "fidelity": "declared",
            "physical_validation": False,
            "notes": list(self.notes),
        }
        payload["digest"] = sha256_payload({"arch": self.architecture, "snr": self.snr})
        return payload


def estimate() -> PhotoacousticEstimate:
    notes = (
        "photoacoustic: optical absorption launches ultrasound",
        "optical contrast, acoustic propagation — not neural E or B",
        "laser → skull → absorber is the path this extra is not betting on",
        "transcranial human PA is a known open problem; no SNR invented here",
        "not an electrophysiological BCI in v0.2",
        "not physical_validation",
    )
    return PhotoacousticEstimate(
        architecture="light_in_tissue → ultrasound_out",
        snr=0.0,
        notes=notes,
    )
