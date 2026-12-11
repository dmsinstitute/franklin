"""Declared board stackup, MCU pin mux, EMC plan, and high-speed links.

Not KiCad, not Gerber, not a PDN extraction. Impedance and BER stay missing
until hashed evidence is attached.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

SCHEMA_ID = "franklin.electronics_board.v1"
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


class StackupLayer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    thickness_m: float | None = None
    material: str = ""
    copper_oz: float | None = None


class BoardStackup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.board_stackup.v1"
    id: str
    layers: list[StackupLayer] = Field(default_factory=list)
    impedance_ohm: float | None = None
    gerber: Literal["missing"] = "missing"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> BoardStackup:
        if self.physical_validation:
            raise ValueError("board stackup cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["impedance_status"] = (
            "declared" if self.impedance_ohm is not None else "missing"
        )
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["note"] = "Declared stackup. Not a fabricator stackup or Gerber."
        return payload


class PinMuxRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ball: str
    function: str = ""
    status: Literal["declared", "missing"] = "missing"
    note: str = ""


class PinMuxTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.pin_mux.v1"
    id: str
    mcu: str = ""
    rows: list[PinMuxRow] = Field(default_factory=list)
    clocks: str = "missing"
    boot: str = "missing"
    jtag: str = "missing"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> PinMuxTable:
        if self.physical_validation:
            raise ValueError("pin mux cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        return payload


class EmcPlanItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    method: str = ""
    status: RowStatus = "planned"
    evidence_sha256: str = ""

    @model_validator(mode="after")
    def _evidence(self) -> EmcPlanItem:
        if self.status in {"passed", "failed"} and not self.evidence_sha256:
            raise ValueError(
                f"EMC item {self.id!r} cannot be {self.status} without evidence_sha256"
            )
        return self


class EmcPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.emc_plan.v1"
    id: str
    items: list[EmcPlanItem] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> EmcPlan:
        if self.physical_validation:
            raise ValueError("EMC plan cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["note"] = "Test-plan authoring. Not an EMC lab result."
        return payload


class HighSpeedLink(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: str
    ber: str = "missing"
    impedance_ohm: float | None = None
    length_m: float | None = None
    note: str = ""


class HighSpeedRegister(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.highspeed.v1"
    id: str
    links: list[HighSpeedLink] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> HighSpeedRegister:
        if self.physical_validation:
            raise ValueError("high-speed register cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["note"] = "Named links. SI/BER stay missing until evidence."
        return payload


@gated("physical_agent.hardware.electronics_board.set_board_stackup")
def set_board_stackup(assembly: Assembly, stackup: BoardStackup) -> dict[str, Any]:
    payload = stackup.as_dict()
    assembly.parameter_records["board_stackup"] = payload
    return payload


@gated("physical_agent.hardware.electronics_board.set_pin_mux")
def set_pin_mux(assembly: Assembly, table: PinMuxTable) -> dict[str, Any]:
    payload = table.as_dict()
    assembly.parameter_records["pin_mux"] = payload
    return payload


@gated("physical_agent.hardware.electronics_board.set_emc_plan")
def set_emc_plan(assembly: Assembly, plan: EmcPlan) -> dict[str, Any]:
    payload = plan.as_dict()
    assembly.parameter_records["emc_plan"] = payload
    return payload


@gated("physical_agent.hardware.electronics_board.set_highspeed")
def set_highspeed(assembly: Assembly, register: HighSpeedRegister) -> dict[str, Any]:
    payload = register.as_dict()
    assembly.parameter_records["highspeed"] = payload
    return payload


@gated("physical_agent.hardware.electronics_board.screen_pinout_completeness")
def screen_pinout_completeness(assembly: Assembly) -> dict[str, Any]:
    from .harness import get_pin_maps

    maps = get_pin_maps(assembly)
    incomplete: list[str] = []
    missing_signal: list[str] = []
    for pmap in maps:
        if pmap.status == "missing" or not pmap.pins:
            incomplete.append(pmap.connector_instance)
            continue
        for pin in pmap.pins:
            if pin.status == "missing" or not pin.signal:
                missing_signal.append(f"{pmap.connector_instance}:{pin.pin}")
    return {
        "ok": not incomplete and not missing_signal,
        "schema": "franklin.pinout_screen.v1",
        "connector_count": len(maps),
        "incomplete_connectors": incomplete,
        "unassigned_pins": missing_signal,
        "backshells": "missing",
        "strain_relief": "missing",
        "fidelity": "declared",
        "physical_validation": False,
        "note": "Pin-map completeness. Not a UL listing or 3D backshell.",
    }


__all__ = [
    "SCHEMA_ID",
    "BoardStackup",
    "EmcPlan",
    "EmcPlanItem",
    "HighSpeedLink",
    "HighSpeedRegister",
    "PinMuxRow",
    "PinMuxTable",
    "StackupLayer",
    "screen_pinout_completeness",
    "set_board_stackup",
    "set_emc_plan",
    "set_highspeed",
    "set_pin_mux",
]
