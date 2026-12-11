"""Declared print anisotropy and lumped housing thermal path.

Orthotropic moduli and a winding-to-ambient resistance are records. They do
not become structural FEA or CFD. Missing stays missing.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from .assembly import Assembly

SCHEMA_ANISO = "franklin.print_anisotropy.v1"
SCHEMA_THERMAL = "franklin.thermal_path.v1"
Evidence = Literal["missing", "declared", "measured"]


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


class PrintAnisotropy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ANISO
    id: str
    instance_id: str = ""
    e_x_pa: float | None = None
    e_y_pa: float | None = None
    e_z_pa: float | None = None
    evidence: Evidence = "missing"
    measurement_sha256: str = ""
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> PrintAnisotropy:
        if self.physical_validation:
            raise ValueError("print anisotropy cannot claim physical_validation")
        if self.evidence == "measured" and not self.measurement_sha256:
            raise ValueError("measured anisotropy requires measurement_sha256")
        if self.evidence != "missing" and None in {self.e_x_pa, self.e_y_pa, self.e_z_pa}:
            raise ValueError("declared/measured anisotropy needs E_x, E_y, E_z")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared" if self.evidence != "missing" else "missing"
        payload["note"] = "Orthotropic envelope. Not a print-process simulation."
        return payload


class ThermalPath(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_THERMAL
    id: str
    instance_id: str = ""
    rth_winding_housing_k_per_w: float | None = None
    rth_housing_ambient_k_per_w: float | None = None
    evidence: Evidence = "missing"
    measurement_sha256: str = ""
    cfd: Literal["missing"] = "missing"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> ThermalPath:
        if self.physical_validation:
            raise ValueError("thermal path cannot claim physical_validation")
        if self.evidence == "measured" and not self.measurement_sha256:
            raise ValueError("measured thermal path requires measurement_sha256")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        series = None
        if (
            self.rth_winding_housing_k_per_w is not None
            and self.rth_housing_ambient_k_per_w is not None
        ):
            series = self.rth_winding_housing_k_per_w + self.rth_housing_ambient_k_per_w
        payload["rth_winding_ambient_k_per_w"] = series
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared" if self.evidence != "missing" else "missing"
        payload["note"] = "Lumped Rth. Not housing CFD or iron-loss FEA."
        return payload


@gated("physical_agent.hardware.materials_closing.set_print_anisotropy")
def set_print_anisotropy(assembly: Assembly, record: PrintAnisotropy) -> dict[str, Any]:
    payload = record.as_dict()
    assembly.parameter_records["print_anisotropy"] = payload
    return payload


@gated("physical_agent.hardware.materials_closing.set_thermal_path")
def set_thermal_path(assembly: Assembly, record: ThermalPath) -> dict[str, Any]:
    payload = record.as_dict()
    assembly.parameter_records["thermal_path"] = payload
    return payload


__all__ = [
    "PrintAnisotropy",
    "ThermalPath",
    "set_print_anisotropy",
    "set_thermal_path",
]
