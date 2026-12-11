"""Supplier lot traceability and packaging checklists. Not a MES or a crate lab."""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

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


class LotRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    lot: str = ""
    status: RowStatus = "missing"
    evidence_sha256: str = ""

    @model_validator(mode="after")
    def _evidence(self) -> LotRow:
        if self.status in {"passed", "failed"} and not self.evidence_sha256:
            raise ValueError(
                f"lot row {self.id!r} cannot be {self.status} without evidence_sha256"
            )
        return self


class SupplierQa(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.supplier_qa.v1"
    id: str
    rows: list[LotRow] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> SupplierQa:
        if self.physical_validation:
            raise ValueError("supplier QA cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["note"] = "Lot/cert checklist. Not incoming CMM or a QMS."
        return payload


class PackagingRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.packaging.v1"
    id: str
    crate: str = ""
    shock: str = "missing"
    vibe: str = "missing"
    rows: list[LotRow] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> PackagingRecord:
        if self.physical_validation:
            raise ValueError("packaging record cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["note"] = "Crate notes. Shock/vibe tests stay missing until hashed."
        return payload


@gated("physical_agent.hardware.shop_closing.set_supplier_qa")
def set_supplier_qa(assembly: Assembly, record: SupplierQa) -> dict[str, Any]:
    payload = record.as_dict()
    assembly.parameter_records["supplier_qa"] = payload
    return payload


@gated("physical_agent.hardware.shop_closing.set_packaging")
def set_packaging(assembly: Assembly, record: PackagingRecord) -> dict[str, Any]:
    payload = record.as_dict()
    assembly.parameter_records["packaging"] = payload
    return payload


__all__ = [
    "LotRow",
    "PackagingRecord",
    "SupplierQa",
    "set_packaging",
    "set_supplier_qa",
]
