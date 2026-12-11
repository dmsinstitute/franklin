"""Linear acoustic tissue constants. Estimated, not a subject scan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

C_BRAIN_M_S = 1540.0
C_SKULL_M_S = 3200.0
C_WATER_M_S = 1480.0
RHO_BRAIN_KG_M3 = 1040.0
RHO_SKULL_KG_M3 = 1900.0
RHO_WATER_KG_M3 = 1000.0
ALPHA_BRAIN_DB_CM_MHZ = 0.5
ALPHA_SKULL_DB_CM_MHZ = 20.0
ALPHA_SCALP_DB_CM_MHZ = 0.5


@dataclass(frozen=True)
class AcousticMedium:
    name: str
    c_m_s: float
    rho_kg_m3: float
    alpha_db_cm_mhz: float

    @property
    def impedance_rayl(self) -> float:
        return self.c_m_s * self.rho_kg_m3

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "c_m_s": self.c_m_s,
            "rho_kg_m3": self.rho_kg_m3,
            "alpha_db_cm_mhz": self.alpha_db_cm_mhz,
            "impedance_rayl": self.impedance_rayl,
            "fidelity": "estimated",
            "physical_validation": False,
        }


BRAIN = AcousticMedium("brain", C_BRAIN_M_S, RHO_BRAIN_KG_M3, ALPHA_BRAIN_DB_CM_MHZ)
SKULL = AcousticMedium("skull", C_SKULL_M_S, RHO_SKULL_KG_M3, ALPHA_SKULL_DB_CM_MHZ)
SCALP = AcousticMedium("scalp", C_BRAIN_M_S, RHO_BRAIN_KG_M3, ALPHA_SCALP_DB_CM_MHZ)
WATER = AcousticMedium("water", C_WATER_M_S, RHO_WATER_KG_M3, 0.0022)


def wavelength_m(frequency_hz: float, c_m_s: float = C_BRAIN_M_S) -> float:
    if frequency_hz <= 0.0:
        raise ValueError("frequency_hz must be positive")
    return c_m_s / frequency_hz
