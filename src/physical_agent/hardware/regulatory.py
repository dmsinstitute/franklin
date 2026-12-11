"""Regulatory dossier checklist. Authoring, not a notified-body file.

CE/UKCA, FCC, UL, machinery directive, ISO 12100 — each row is planned,
declared, or missing. The dossier cannot be marked certified.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

SCHEMA_ID = "franklin.regulatory_dossier.v1"
RowStatus = Literal["planned", "declared", "missing", "waived"]

STANDARD_ROWS: tuple[tuple[str, str], ...] = (
    ("ce_ukca", "CE / UKCA"),
    ("fcc_ised", "FCC / ISED"),
    ("ul_iec", "UL / IEC 61010 or 60335"),
    ("machinery_directive", "Machinery directive"),
    ("iso_12100", "ISO 12100 living file"),
)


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


class RegulatoryRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    status: RowStatus = "missing"
    evidence_sha256: str = ""
    note: str = ""


class RegulatoryDossier(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    id: str
    rows: list[RegulatoryRow] = Field(default_factory=list)
    iso12100_register_sha256: str = ""
    certified: bool = False
    physical_validation: bool = False
    note: str = ""

    @model_validator(mode="after")
    def _lock(self) -> RegulatoryDossier:
        if self.certified:
            raise ValueError("regulatory dossier cannot be marked certified")
        if self.physical_validation:
            raise ValueError("regulatory dossier cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["certified"] = False
        payload["note"] = payload.get("note") or (
            "Checklist of intended filings. Not a notified-body dossier."
        )
        return payload


def default_dossier(dossier_id: str = "reg-1") -> RegulatoryDossier:
    return RegulatoryDossier(
        id=dossier_id,
        rows=[
            RegulatoryRow(id=row_id, title=title, status="missing")
            for row_id, title in STANDARD_ROWS
        ],
    )


@gated("physical_agent.hardware.regulatory.set_regulatory_dossier")
def set_regulatory_dossier(
    assembly: Assembly, dossier: RegulatoryDossier
) -> dict[str, Any]:
    payload = dossier.as_dict()
    assembly.parameter_records["regulatory_dossier"] = payload
    return payload


def get_regulatory_dossier(assembly: Assembly) -> dict[str, Any] | None:
    raw = assembly.parameter_records.get("regulatory_dossier")
    return dict(raw) if isinstance(raw, dict) else None


__all__ = [
    "SCHEMA_ID",
    "RegulatoryDossier",
    "RegulatoryRow",
    "default_dossier",
    "get_regulatory_dossier",
    "set_regulatory_dossier",
]
