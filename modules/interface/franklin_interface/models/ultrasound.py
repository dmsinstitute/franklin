"""Linear focused-ultrasound beam through a layered head. Estimated."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from franklin_interface.hashutil import sha256_payload
from franklin_interface.tissue.acoustic import BRAIN, WATER, wavelength_m
from franklin_interface.tissue.skull import SkullLayer, default_skull

# Diagnostic-order screens, not a clearance and not transcranial-specific.
MI_LIMIT = 1.9
ISPTA_LIMIT_W_M2 = 7200.0  # 720 mW/cm²


def _f_number(focal_depth_m: float, aperture_m: float) -> float:
    if aperture_m <= 0.0:
        raise ValueError("aperture_m must be positive")
    return focal_depth_m / aperture_m


def focal_width_m(wavelength_m_: float, f_number: float) -> float:
    return 1.02 * wavelength_m_ * f_number


def focal_axial_m(wavelength_m_: float, f_number: float) -> float:
    return 7.2 * wavelength_m_ * f_number**2


def focal_volume_m3(width_m: float, axial_m: float) -> float:
    return math.pi * (0.5 * width_m) ** 2 * axial_m


def intensity_w_m2(pressure_pa: float, impedance_rayl: float) -> float:
    return (pressure_pa**2) / (2.0 * impedance_rayl)


def mechanical_index(pressure_pa: float, frequency_hz: float) -> float:
    f_mhz = frequency_hz / 1e6
    if f_mhz <= 0.0:
        raise ValueError("frequency_hz must be positive")
    return (pressure_pa / 1e6) / math.sqrt(f_mhz)


@dataclass(frozen=True)
class UltrasoundEstimate:
    frequency_hz: float
    aperture_m: float
    focal_depth_m: float
    f_number: float
    wavelength_m: float
    focal_width_m: float
    focal_axial_m: float
    focal_volume_m3: float
    p_water_pa: float
    p_brain_pa: float
    insertion_loss_db: float
    mi: float
    ispta_w_m2: float
    duty_cycle: float
    safety_ok: bool
    notes: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        payload = {
            "frequency_hz": self.frequency_hz,
            "aperture_m": self.aperture_m,
            "focal_depth_m": self.focal_depth_m,
            "f_number": self.f_number,
            "wavelength_m": self.wavelength_m,
            "focal_width_m": self.focal_width_m,
            "focal_axial_m": self.focal_axial_m,
            "focal_volume_m3": self.focal_volume_m3,
            "p_water_pa": self.p_water_pa,
            "p_brain_pa": self.p_brain_pa,
            "insertion_loss_db": self.insertion_loss_db,
            "mechanical_index": self.mi,
            "ispta_w_m2": self.ispta_w_m2,
            "duty_cycle": self.duty_cycle,
            "safety_ok": self.safety_ok,
            "mi_limit": MI_LIMIT,
            "ispta_limit_w_m2": ISPTA_LIMIT_W_M2,
            "fidelity": "estimated",
            "physical_validation": False,
            "notes": list(self.notes),
        }
        payload["digest"] = sha256_payload(
            {
                "f": self.frequency_hz,
                "p": self.p_brain_pa,
                "w": round(self.focal_width_m, 6),
            }
        )
        return payload


def estimate(
    *,
    frequency_hz: float = 5e5,
    aperture_m: float = 0.05,
    focal_depth_m: float = 0.03,
    p_water_pa: float = 1e6,
    duty_cycle: float = 0.01,
    skull: SkullLayer | None = None,
) -> UltrasoundEstimate:
    if not 0.0 < duty_cycle <= 1.0:
        raise ValueError("duty_cycle must be in (0, 1]")
    layer = skull or default_skull()
    lam = wavelength_m(frequency_hz, BRAIN.c_m_s)
    fnum = _f_number(focal_depth_m, aperture_m)
    width = focal_width_m(lam, fnum)
    axial = focal_axial_m(lam, fnum)
    volume = focal_volume_m3(width, axial)
    loss_db = layer.one_way_insertion_loss_db(frequency_hz)
    p_brain = p_water_pa * layer.pressure_transmission(frequency_hz)
    mi = mechanical_index(p_brain, frequency_hz)
    ispta = intensity_w_m2(p_brain, WATER.impedance_rayl) * duty_cycle
    safety_ok = mi <= MI_LIMIT and ispta <= ISPTA_LIMIT_W_M2
    notes = (
        "linear focused beam: width ≈ 1.02 λ F#, axial ≈ 7.2 λ F#²",
        "skull is a 1D insertion-loss layer, not a full-wave simulation",
        "P_brain = P_water × 10^(-IL/20); aberration stays missing",
        "MI and ISPTA are diagnostic-order screens, not a clearance",
        "CW at MPa is thermally unsafe; duty_cycle is part of the candidate",
        "not a stimulator claim; mechanical bioeffects stay missing",
    )
    return UltrasoundEstimate(
        frequency_hz=frequency_hz,
        aperture_m=aperture_m,
        focal_depth_m=focal_depth_m,
        f_number=fnum,
        wavelength_m=lam,
        focal_width_m=width,
        focal_axial_m=axial,
        focal_volume_m3=volume,
        p_water_pa=p_water_pa,
        p_brain_pa=p_brain,
        insertion_loss_db=loss_db,
        mi=mi,
        ispta_w_m2=ispta,
        duty_cycle=duty_cycle,
        safety_ok=safety_ok,
        notes=notes,
    )
