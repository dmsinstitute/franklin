"""Neuromagnetic field of a current dipole. Estimated, not a subject MEG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from franklin_interface.hashutil import sha256_payload
from franklin_interface.models.eeg import DEFAULT_DIPOLE_A_M

MU0_OVER_4PI = 1e-7
# Helmet / cell standoff, not cortical depth. Skull is transparent to B.
DEFAULT_DISTANCE_M = 0.040
# Order of magnitude for an evoked cortical response at the scalp.
TYPICAL_MEG_T = 200e-15
BANDWIDTH_HZ = 40.0


def dipole_b_t(dipole_a_m: float, distance_m: float) -> float:
    """On-axis |B| of a current dipole in free space: (μ0/4π) p / r²."""

    if distance_m <= 0.0:
        raise ValueError("distance_m must be positive")
    return MU0_OVER_4PI * dipole_a_m / distance_m**2


@dataclass(frozen=True)
class MEGEstimate:
    dipole_a_m: float
    distance_m: float
    b_dipole_t: float
    b_typical_t: float
    bandwidth_hz: float
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "dipole_a_m": self.dipole_a_m,
            "distance_m": self.distance_m,
            "b_dipole_t": self.b_dipole_t,
            "b_typical_t": self.b_typical_t,
            "bandwidth_hz": self.bandwidth_hz,
            "skull_attenuation": "none (μr ≈ 1)",
            "fidelity": "estimated",
            "physical_validation": False,
            "notes": list(self.notes),
        }
        payload["digest"] = sha256_payload(
            {"p": self.dipole_a_m, "r": self.distance_m, "b": round(self.b_dipole_t, 18)}
        )
        return payload


def estimate(
    *,
    dipole_a_m: float = DEFAULT_DIPOLE_A_M,
    distance_m: float = DEFAULT_DISTANCE_M,
    bandwidth_hz: float = BANDWIDTH_HZ,
) -> MEGEstimate:
    b = dipole_b_t(dipole_a_m, distance_m)
    notes = (
        "B = (μ0/4π) p / r² on axis; free space, not a spherical head",
        "skull does not attenuate B; the bottleneck is tesla-scale sensitivity",
        f"typical evoked MEG ~ {TYPICAL_MEG_T} T is a declared check scale",
        "not a SQUID measurement",
    )
    return MEGEstimate(
        dipole_a_m=dipole_a_m,
        distance_m=distance_m,
        b_dipole_t=b,
        b_typical_t=TYPICAL_MEG_T,
        bandwidth_hz=bandwidth_hz,
        notes=notes,
    )


def smear_m() -> float:
    """MEG spatial smear is still an inverse problem, cm-scale at the scalp."""

    return 0.020
