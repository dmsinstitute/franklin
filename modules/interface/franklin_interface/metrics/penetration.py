"""How far a carrier reaches. Estimated."""

from __future__ import annotations

from franklin_interface.tissue.skull import SkullLayer, default_skull


def ultrasound_pressure_transmission(
    frequency_hz: float,
    *,
    skull: SkullLayer | None = None,
) -> dict[str, float]:
    layer = skull or default_skull()
    return {
        "one_way_insertion_loss_db": layer.one_way_insertion_loss_db(frequency_hz),
        "pressure_transmission": layer.pressure_transmission(frequency_hz),
        "skull_thickness_m": layer.thickness_m,
    }


def optical_through_skull() -> dict[str, str]:
    return {
        "verdict": "poor",
        "note": "NIR through intact adult skull is millimetre-scale at best; catalogue only",
    }
