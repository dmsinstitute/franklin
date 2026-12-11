"""Declared fluid-power circuit and battery-abuse checklist.

Cylinders already exist in the catalogue. This is the circuit and the UN 38.3
abuse screen as records. Optional steady leak power is P·Q from a supplied
rate and pressure. Valve control and thermal-runaway CFD stay missing.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

SCHEMA_FLUID = "franklin.fluid_circuit.v1"
SCHEMA_BATTERY = "franklin.battery_abuse.v1"
RowStatus = Literal["planned", "declared", "missing", "passed", "failed"]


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


class FluidComponent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: str
    designation: str = ""
    note: str = ""


class FluidCircuit(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_FLUID
    id: str
    medium: Literal["pneumatic", "hydraulic"] = "pneumatic"
    components: list[FluidComponent] = Field(default_factory=list)
    leak_rate_m3_s: float | None = None
    supply_pressure_pa: float | None = None
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> FluidCircuit:
        if self.physical_validation:
            raise ValueError("fluid circuit cannot claim physical_validation")
        if self.leak_rate_m3_s is not None and self.leak_rate_m3_s < 0.0:
            raise ValueError("leak_rate_m3_s must be non-negative")
        if self.supply_pressure_pa is not None and self.supply_pressure_pa < 0.0:
            raise ValueError("supply_pressure_pa must be non-negative")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        rate = self.leak_rate_m3_s
        pressure = self.supply_pressure_pa
        if rate is not None and pressure is not None:
            payload["leak_model"] = "declared_orifice_steady"
            payload["leak_power_w"] = float(rate) * float(pressure)
            payload["evidence"] = "computed"
            payload["note"] = (
                "Named circuit plus steady P·Q leak power from supplied rate "
                "and pressure. Not valve control, not a CFD leak field."
            )
        else:
            payload["leak_model"] = "missing"
            payload["leak_power_w"] = None
            payload["evidence"] = "declared"
            payload["note"] = (
                "Named circuit. Leak power stays missing until leak_rate_m3_s "
                "and supply_pressure_pa are both supplied."
            )
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        return payload


class AbuseRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    status: RowStatus = "missing"
    evidence_sha256: str = ""

    @model_validator(mode="after")
    def _evidence(self) -> AbuseRow:
        if self.status in {"passed", "failed"} and not self.evidence_sha256:
            raise ValueError(
                f"abuse row {self.id!r} cannot be {self.status} without evidence_sha256"
            )
        return self


class BatteryAbuse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_BATTERY
    id: str
    rows: list[AbuseRow] = Field(default_factory=list)
    thermal_runaway: Literal["missing"] = "missing"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> BatteryAbuse:
        if self.physical_validation:
            raise ValueError("battery abuse cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["note"] = "UN 38.3-style checklist. Not a thermal-runaway model."
        return payload


def default_battery_abuse(record_id: str = "battery-abuse-1") -> BatteryAbuse:
    return BatteryAbuse(
        id=record_id,
        rows=[
            AbuseRow(id="altitude", title="Altitude"),
            AbuseRow(id="thermal", title="Thermal cycling"),
            AbuseRow(id="vibration", title="Vibration"),
            AbuseRow(id="shock", title="Shock"),
            AbuseRow(id="short", title="External short"),
            AbuseRow(id="overcharge", title="Overcharge"),
            AbuseRow(id="forced_discharge", title="Forced discharge"),
        ],
    )


@gated("physical_agent.hardware.energy_closing.set_fluid_circuit")
def set_fluid_circuit(assembly: Assembly, circuit: FluidCircuit) -> dict[str, Any]:
    payload = circuit.as_dict()
    assembly.parameter_records["fluid_circuit"] = payload
    return payload


@gated("physical_agent.hardware.energy_closing.set_battery_abuse")
def set_battery_abuse(assembly: Assembly, record: BatteryAbuse) -> dict[str, Any]:
    payload = record.as_dict()
    assembly.parameter_records["battery_abuse"] = payload
    return payload


__all__ = [
    "AbuseRow",
    "BatteryAbuse",
    "FluidCircuit",
    "FluidComponent",
    "default_battery_abuse",
    "set_battery_abuse",
    "set_fluid_circuit",
]
