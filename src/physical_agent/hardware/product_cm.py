"""Product configuration records: as-designed / as-built / effectivity.

This is not a PDM vault. Serial numbers and as-built hashes are authored.
As-built cannot be recorded without an evidence hash. Certified stays false.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

SCHEMA_ID = "franklin.product_cm.v1"
AsBuiltStatus = Literal["missing", "recorded"]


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


class Effectivity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    serial_from: str = ""
    serial_to: str = ""
    date_from: str = ""
    date_to: str = ""


class ProductConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    id: str
    serial_number: str = ""
    effectivity: Effectivity = Field(default_factory=Effectivity)
    as_designed_sha256: str = ""
    as_built_sha256: str = ""
    as_built_status: AsBuiltStatus = "missing"
    as_maintained_sha256: str = ""
    evidence_sha256: str = ""
    note: str = ""
    physical_validation: bool = False
    certified: bool = False

    @model_validator(mode="after")
    def _lock(self) -> ProductConfiguration:
        if self.physical_validation:
            raise ValueError("product CM cannot claim physical_validation")
        if self.certified:
            raise ValueError("product CM cannot be marked certified")
        if self.as_built_status == "recorded" and not self.evidence_sha256:
            raise ValueError("as-built recorded requires evidence_sha256")
        if self.as_built_status == "recorded" and not self.as_built_sha256:
            raise ValueError("as-built recorded requires as_built_sha256")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["certified"] = False
        return payload


@gated("physical_agent.hardware.product_cm.set_product_cm")
def set_product_cm(assembly: Assembly, record: ProductConfiguration) -> dict[str, Any]:
    if not record.as_designed_sha256:
        record = record.model_copy(
            update={"as_designed_sha256": assembly.scene_sha256()}
        )
    payload = record.as_dict()
    assembly.parameter_records["product_cm"] = payload
    return payload


def get_product_cm(assembly: Assembly) -> dict[str, Any] | None:
    raw = assembly.parameter_records.get("product_cm")
    return dict(raw) if isinstance(raw, dict) else None


__all__ = [
    "SCHEMA_ID",
    "Effectivity",
    "ProductConfiguration",
    "get_product_cm",
    "set_product_cm",
]
