"""Skull geometry and one-way insertion loss. Estimated."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from franklin_interface.tissue.acoustic import ALPHA_SKULL_DB_CM_MHZ, SKULL, AcousticMedium

THICKNESS_M = 0.007
REFLECTION_DB = 6.0


@dataclass(frozen=True)
class SkullLayer:
    thickness_m: float = THICKNESS_M
    medium: AcousticMedium = SKULL
    reflection_db: float = REFLECTION_DB

    def one_way_insertion_loss_db(self, frequency_hz: float) -> float:
        """Power insertion loss, one way, estimated.

        Absorption ~ α × thickness × f, plus a declared reflection budget.
        Aberration, sutures, and diploe are not modelled.
        """

        f_mhz = frequency_hz / 1e6
        thickness_cm = self.thickness_m * 100.0
        absorption = self.medium.alpha_db_cm_mhz * thickness_cm * f_mhz
        return absorption + self.reflection_db

    def pressure_transmission(self, frequency_hz: float) -> float:
        return 10.0 ** (-self.one_way_insertion_loss_db(frequency_hz) / 20.0)

    def as_dict(self, frequency_hz: float | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "thickness_m": self.thickness_m,
            "alpha_db_cm_mhz": ALPHA_SKULL_DB_CM_MHZ,
            "reflection_db": self.reflection_db,
            "fidelity": "estimated",
            "physical_validation": False,
            "notes": [
                "diploe, sutures, and aberration stay missing",
                "not a CT-derived skull",
            ],
        }
        if frequency_hz is not None:
            payload["frequency_hz"] = frequency_hz
            payload["one_way_insertion_loss_db"] = self.one_way_insertion_loss_db(
                frequency_hz
            )
            payload["pressure_transmission"] = self.pressure_transmission(frequency_hz)
        return payload


def default_skull() -> SkullLayer:
    return SkullLayer()
