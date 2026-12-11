"""Ultrasound heating screen from intensity × duty cycle. Not dosimetry."""

from __future__ import annotations

from franklin_interface.models.ultrasound import (
    ISPTA_LIMIT_W_M2,
    MI_LIMIT,
    intensity_w_m2,
    mechanical_index,
)
from franklin_interface.tissue.acoustic import WATER


def ultrasound_safety(
    pressure_pa: float,
    frequency_hz: float,
    *,
    duty_cycle: float,
) -> dict[str, float | bool]:
    mi = mechanical_index(pressure_pa, frequency_hz)
    ispta = intensity_w_m2(pressure_pa, WATER.impedance_rayl) * duty_cycle
    return {
        "mechanical_index": mi,
        "ispta_w_m2": ispta,
        "duty_cycle": duty_cycle,
        "mi_limit": MI_LIMIT,
        "ispta_limit_w_m2": ISPTA_LIMIT_W_M2,
        "safety_ok": bool(mi <= MI_LIMIT and ispta <= ISPTA_LIMIT_W_M2),
    }
