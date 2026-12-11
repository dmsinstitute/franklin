"""Declared temperature-dependent material points. Not a coatings/UL 94 database.

E(T) is stored only when the caller supplies it. Heat treat, galvanic, and
outgassing stay missing.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

SCHEMA_ID = "franklin.materials_temperature.v1"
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


class TemperaturePoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature_c: float
    e_pa: float | None = None
    yield_pa: float | None = None
    evidence: Evidence = "missing"


class MaterialTemperatureTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    id: str
    material: str
    points: list[TemperaturePoint] = Field(default_factory=list)
    coatings: Literal["missing"] = "missing"
    galvanic: Literal["missing"] = "missing"
    ul94: Literal["missing"] = "missing"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> MaterialTemperatureTable:
        if self.physical_validation:
            raise ValueError("material temperature table cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["note"] = "E(T) points only. Coatings, galvanic, UL 94 stay missing."
        return payload


@gated("physical_agent.hardware.materials_temperature.set_material_temperature")
def set_material_temperature(
    assembly: Assembly, table: MaterialTemperatureTable
) -> dict[str, Any]:
    payload = table.as_dict()
    log = list(assembly.parameter_records.get("material_temperature") or [])
    log = [item for item in log if item.get("id") != table.id]
    log.append(payload)
    assembly.parameter_records["material_temperature"] = log
    return payload


@gated("physical_agent.hardware.materials_temperature.interpolate_e_pa")
def interpolate_e_pa(
    assembly: Assembly,
    table_id: str,
    temperature_c: float,
) -> dict[str, Any]:
    """Linear E(T) between stored points. No silent extrapolation."""

    log = list(assembly.parameter_records.get("material_temperature") or [])
    table = next((item for item in log if item.get("id") == table_id), None)
    if table is None:
        raise ValueError(f"material temperature table {table_id!r} is missing")
    points = [
        item
        for item in list(table.get("points") or [])
        if item.get("e_pa") is not None
    ]
    points.sort(key=lambda item: float(item["temperature_c"]))
    if len(points) < 2:
        raise ValueError("E(T) interpolation needs at least two points with e_pa")
    lo_t = float(points[0]["temperature_c"])
    hi_t = float(points[-1]["temperature_c"])
    if temperature_c < lo_t or temperature_c > hi_t:
        raise ValueError(
            "temperature is outside the stored E(T) range; not extrapolating"
        )
    lower = points[0]
    upper = points[-1]
    for index in range(len(points) - 1):
        t0 = float(points[index]["temperature_c"])
        t1 = float(points[index + 1]["temperature_c"])
        if t0 <= temperature_c <= t1:
            lower = points[index]
            upper = points[index + 1]
            break
    t0 = float(lower["temperature_c"])
    t1 = float(upper["temperature_c"])
    e0 = float(lower["e_pa"])
    e1 = float(upper["e_pa"])
    if t1 == t0:
        e_pa = e0
    else:
        frac = (temperature_c - t0) / (t1 - t0)
        e_pa = e0 + frac * (e1 - e0)
    report = {
        "ok": True,
        "schema": SCHEMA_ID,
        "table_id": table_id,
        "temperature_c": float(temperature_c),
        "e_pa": float(e_pa),
        "evidence": "computed",
        "fidelity": "estimated",
        "physical_validation": False,
        "note": "Linear interpolation of stored E(T) points. Coatings/UL 94 stay missing.",
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


__all__ = [
    "SCHEMA_ID",
    "MaterialTemperatureTable",
    "TemperaturePoint",
    "interpolate_e_pa",
    "set_material_temperature",
]
