"""Estimated tissue conductivities. Not a subject MRI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

# S/m. Order-of-magnitude adult head values used in EEG forward models.
SIGMA_BRAIN_S_PER_M = 0.33
SIGMA_SKULL_S_PER_M = 0.010
SIGMA_SCALP_S_PER_M = 0.33
SIGMA_CSF_S_PER_M = 1.79


@dataclass(frozen=True)
class ConductivityStack:
    brain_s_per_m: float = SIGMA_BRAIN_S_PER_M
    skull_s_per_m: float = SIGMA_SKULL_S_PER_M
    scalp_s_per_m: float = SIGMA_SCALP_S_PER_M
    csf_s_per_m: float = SIGMA_CSF_S_PER_M
    notes: tuple[str, ...] = (
        "estimated adult-head conductivities, not a measured subject",
    )

    def as_dict(self) -> dict[str, Any]:
        return {
            "brain_s_per_m": self.brain_s_per_m,
            "skull_s_per_m": self.skull_s_per_m,
            "scalp_s_per_m": self.scalp_s_per_m,
            "csf_s_per_m": self.csf_s_per_m,
            "fidelity": "estimated",
            "physical_validation": False,
            "notes": list(self.notes),
        }


def default_stack() -> ConductivityStack:
    return ConductivityStack()
