"""Declared pinhole FOV. MTF, SNR, glare, and calibration stay missing.

FOV is computed only from declared sensor width and focal length. Envelope
size is not a lens. The result is computed geometry, not an optical lab.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

from .assembly import Assembly

SCHEMA_ID = "franklin.optical_floor.v1"


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


class OpticalFloor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    id: str
    instance_id: str = ""
    sensor_width_m: float
    sensor_height_m: float | None = None
    focal_length_m: float
    mtf: str = "missing"
    snr: str = "missing"
    distortion: str = "missing"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> OpticalFloor:
        if self.physical_validation:
            raise ValueError("optical floor cannot claim physical_validation")
        if self.sensor_width_m <= 0.0 or self.focal_length_m <= 0.0:
            raise ValueError("sensor width and focal length must be positive")
        if self.sensor_height_m is not None and self.sensor_height_m <= 0.0:
            raise ValueError("sensor height must be positive when given")
        return self


def _fov_deg(width_m: float, focal_m: float) -> float:
    return math.degrees(2.0 * math.atan((0.5 * width_m) / focal_m))


@gated("physical_agent.hardware.optical.declare_pinhole_optics")
def declare_pinhole_optics(assembly: Assembly, floor: OpticalFloor) -> dict[str, Any]:
    """Store a pinhole FOV. MTF remains missing."""

    fov_h = _fov_deg(floor.sensor_width_m, floor.focal_length_m)
    fov_v = (
        _fov_deg(floor.sensor_height_m, floor.focal_length_m)
        if floor.sensor_height_m is not None
        else None
    )
    payload = floor.model_dump(mode="json")
    payload.update(
        {
            "fov_h_deg": fov_h,
            "fov_v_deg": fov_v,
            "evidence": "computed",
            "fidelity": "estimated",
            "physical_validation": False,
            "citation": {
                "kind": "computed",
                "method": "FOV = 2 arctan(w / (2 f))",
                "assumptions": (
                    "thin-lens pinhole; no distortion, vignetting, or chief-ray "
                    "walk; MTF/SNR stay missing"
                ),
            },
            "note": "Pinhole FOV from declared sensor and focal length. Not a lens lab.",
        }
    )
    payload["artifact_sha256"] = _sha256(
        {k: v for k, v in payload.items() if k != "artifact_sha256"}
    )
    log = list(assembly.parameter_records.get("optical_floors") or [])
    log = [item for item in log if item.get("id") != floor.id]
    log.append(payload)
    assembly.parameter_records["optical_floors"] = log
    return payload


__all__ = ["SCHEMA_ID", "OpticalFloor", "declare_pinhole_optics"]
