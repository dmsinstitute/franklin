"""Authored systems-engineering records that do not invent certification.

CONOPS, a V&V plan, ECO/ECN change records, and an ISO 12100 hazard register
live on the assembly as hashed parameter records. A living file is not a
notified-body dossier. Verified V&V rows require an evidence hash; ISO 12100
rows cannot be marked certified.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

SCHEMA_CONOPS = "franklin.conops.v1"
SCHEMA_VV = "franklin.vv_plan.v1"
SCHEMA_ECO = "franklin.eco.v1"
SCHEMA_RISK = "franklin.iso12100_register.v1"

VvStatus = Literal["planned", "unevaluated", "passed", "failed", "waived"]
EcoStatus = Literal["draft", "submitted", "approved", "rejected", "incorporated"]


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


class OperationalEnvironment(BaseModel):
    """Declared use environment. Missing fields stay missing."""

    model_config = ConfigDict(extra="forbid")

    temperature_min_c: float | None = None
    temperature_max_c: float | None = None
    ip_code: str = ""
    dirt: str = ""
    duty: str = ""
    users: str = ""
    abuse: str = ""
    notes: str = ""


class Conops(BaseModel):
    """Concept of operations. Declared authoring, not a completed NASA SEMP."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_CONOPS
    id: str
    title: str
    stakeholders: list[str] = Field(default_factory=list)
    use_cases: list[str] = Field(default_factory=list)
    environment: OperationalEnvironment = Field(default_factory=OperationalEnvironment)
    assumptions: list[str] = Field(default_factory=list)
    note: str = ""
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> Conops:
        if self.physical_validation:
            raise ValueError("CONOPS cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        return payload


class VvItem(BaseModel):
    """One verification or validation activity tied to a requirement."""

    model_config = ConfigDict(extra="forbid")

    id: str
    requirement_id: str
    method: str
    facility: str = ""
    instrumentation: str = ""
    pass_fail: str = ""
    status: VvStatus = "planned"
    evidence_sha256: str = ""
    note: str = ""

    @model_validator(mode="after")
    def _evidence_gate(self) -> VvItem:
        if self.status in {"passed", "failed"} and not self.evidence_sha256:
            raise ValueError(
                f"V&V item {self.id!r} cannot be {self.status} without evidence_sha256"
            )
        return self


class VvPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_VV
    id: str
    title: str
    items: list[VvItem] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> VvPlan:
        if self.physical_validation:
            raise ValueError("a V&V plan cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        return payload


class EcoRecord(BaseModel):
    """Engineering change. Hashed affected items; not a vault approval workflow."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ECO
    id: str
    title: str
    reason: str
    status: EcoStatus = "draft"
    affected_instance_ids: list[str] = Field(default_factory=list)
    before_scene_sha256: str = ""
    after_scene_sha256: str = ""
    note: str = ""
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> EcoRecord:
        if self.physical_validation:
            raise ValueError("an ECO cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        return payload


class HazardRow(BaseModel):
    """One ISO 12100 hazard. Severity/probability are declared, never certified."""

    model_config = ConfigDict(extra="forbid")

    id: str
    hazard: str
    situation: str = ""
    harm: str = ""
    severity: str = ""
    probability: str = ""
    protective_measure: str = ""
    residual_risk: str = ""
    certified: bool = False

    @model_validator(mode="after")
    def _not_certified(self) -> HazardRow:
        if self.certified:
            raise ValueError(
                "ISO 12100 rows cannot be marked certified inside PhysIDE"
            )
        return self


class Iso12100Register(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_RISK
    id: str
    title: str
    hazards: list[HazardRow] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> Iso12100Register:
        if self.physical_validation:
            raise ValueError("ISO 12100 register cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["certified"] = False
        payload["note"] = (
            "Living residual-risk register. Not a notified-body dossier."
        )
        return payload


@gated("physical_agent.hardware.systems_engineering.set_conops")
def set_conops(assembly: Assembly, conops: Conops) -> dict[str, Any]:
    payload = conops.as_dict()
    assembly.parameter_records["conops"] = payload
    return payload


@gated("physical_agent.hardware.systems_engineering.set_vv_plan")
def set_vv_plan(assembly: Assembly, plan: VvPlan) -> dict[str, Any]:
    payload = plan.as_dict()
    assembly.parameter_records["vv_plan"] = payload
    return payload


@gated("physical_agent.hardware.systems_engineering.record_eco")
def record_eco(assembly: Assembly, eco: EcoRecord) -> dict[str, Any]:
    payload = eco.as_dict()
    log = list(assembly.parameter_records.get("eco_log") or [])
    log.append(payload)
    assembly.parameter_records["eco_log"] = log
    return payload


@gated("physical_agent.hardware.systems_engineering.set_iso12100_register")
def set_iso12100_register(
    assembly: Assembly, register: Iso12100Register
) -> dict[str, Any]:
    payload = register.as_dict()
    assembly.parameter_records["iso12100_register"] = payload
    return payload


def get_systems_records(assembly: Assembly) -> dict[str, Any]:
    return {
        "conops": assembly.parameter_records.get("conops"),
        "vv_plan": assembly.parameter_records.get("vv_plan"),
        "eco_log": list(assembly.parameter_records.get("eco_log") or []),
        "iso12100_register": assembly.parameter_records.get("iso12100_register"),
        "physical_validation": False,
        "fidelity": "declared",
    }


__all__ = [
    "Conops",
    "EcoRecord",
    "HazardRow",
    "Iso12100Register",
    "OperationalEnvironment",
    "VvItem",
    "VvPlan",
    "get_systems_records",
    "record_eco",
    "set_conops",
    "set_iso12100_register",
    "set_vv_plan",
]
