"""One proposed interface: carrier × effect × frequency × geometry × sensor × recon."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from franklin_interface.hashutil import sha256_payload

SCHEMA = "franklin.interface.candidate.v1"


@dataclass(frozen=True)
class Candidate:
    mechanism: str
    carrier: str
    physical_effect: str
    frequency_hz: float | None
    geometry: dict[str, Any]
    sensor: str
    reconstruction: str
    params: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return sha256_payload(
            {
                "m": self.mechanism,
                "c": self.carrier,
                "e": self.physical_effect,
                "f": self.frequency_hz,
                "g": self.geometry,
                "s": self.sensor,
                "r": self.reconstruction,
                "p": self.params,
            }
        )[:12]

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["id"] = self.id
        payload["schema"] = SCHEMA
        payload["physical_validation"] = False
        return payload
