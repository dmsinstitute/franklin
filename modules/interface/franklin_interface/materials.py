"""Estimated optical / electro-optic / magneto-optic constants. Not a datasheet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

C_M_S = 299792458.0
H_J_S = 6.62607015e-34


@dataclass(frozen=True)
class OpticMaterial:
    id: str
    name: str
    n: float
    r_m_per_v: float | None
    verdet_rad_per_t_m: float | None
    dn_dt_per_k: float
    wavelength_m: float
    notes: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "n": self.n,
            "r_m_per_v": self.r_m_per_v,
            "verdet_rad_per_t_m": self.verdet_rad_per_t_m,
            "dn_dt_per_k": self.dn_dt_per_k,
            "wavelength_m": self.wavelength_m,
            "fidelity": "estimated",
            "physical_validation": False,
            "notes": self.notes,
        }


LINBO3 = OpticMaterial(
    id="linbo3",
    name="lithium niobate",
    n=2.21,
    r_m_per_v=31e-12,
    verdet_rad_per_t_m=None,
    dn_dt_per_k=4e-5,
    wavelength_m=1550e-9,
    notes="r33 order of magnitude at 1550 nm; not a Crystal Technology datasheet",
)
EO_POLYMER = OpticMaterial(
    id="eo_polymer",
    name="organic EO polymer",
    n=1.60,
    r_m_per_v=150e-12,
    verdet_rad_per_t_m=None,
    dn_dt_per_k=1e-4,
    wavelength_m=1550e-9,
    notes="r33 literature-order for poled organics; highly variable",
)
TGG = OpticMaterial(
    id="tgg",
    name="terbium gallium garnet",
    n=1.95,
    r_m_per_v=None,
    verdet_rad_per_t_m=60.0,
    dn_dt_per_k=2e-5,
    wavelength_m=1064e-9,
    notes="Verdet ~ 60 rad/T/m at 1064 nm order of magnitude",
)
RB_VAPOR = OpticMaterial(
    id="rb_vapor",
    name="rubidium vapor (OPM cell)",
    n=1.0,
    r_m_per_v=None,
    verdet_rad_per_t_m=None,
    dn_dt_per_k=0.0,
    wavelength_m=795e-9,
    notes="spin, not bulk Faraday; sensitivity is a declared OPM floor",
)

MATERIALS: dict[str, OpticMaterial] = {
    m.id: m for m in (LINBO3, EO_POLYMER, TGG, RB_VAPOR)
}


def get_material(material_id: str) -> OpticMaterial:
    key = material_id.strip().lower().replace("-", "_")
    if key not in MATERIALS:
        raise ValueError(f"unknown material {material_id!r}; known: {sorted(MATERIALS)}")
    return MATERIALS[key]


def photon_energy_j(wavelength_m: float) -> float:
    if wavelength_m <= 0.0:
        raise ValueError("wavelength_m must be positive")
    return H_J_S * C_M_S / wavelength_m


def shot_phase_rms(
    *,
    power_w: float,
    wavelength_m: float,
    bandwidth_hz: float,
    quantum_efficiency: float = 0.5,
) -> float:
    """Mach–Zehnder-order shot-noise phase, estimated.

    δφ ≈ sqrt(h ν B / (η P)). Not a measured interferometer.
    """

    if power_w <= 0.0 or bandwidth_hz < 0.0 or quantum_efficiency <= 0.0:
        raise ValueError("power, bandwidth, and η must be positive")
    return (photon_energy_j(wavelength_m) * bandwidth_hz / (quantum_efficiency * power_w)) ** 0.5
