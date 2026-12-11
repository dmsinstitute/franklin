"""Identified plant parameters. Missing stays missing.

A sim is a spec only after inertial, friction, and flex numbers are identified
from hardware and hashed here. Declaring a value without a measurement hash
keeps ``evidence=declared``. ``measured`` requires a 64-char content hash.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

SCHEMA_ID = "franklin.plant_identification.v1"
EvidenceClass = Literal["missing", "declared", "estimated", "computed", "measured"]
_SHA = re.compile(r"^[0-9a-fA-F]{64}$")


def _digest(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


class IdentifiedParameter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: str
    subject: str = ""
    value: float | None = None
    unit: str = ""
    evidence: EvidenceClass = "missing"
    measurement_sha256: str = ""
    note: str = ""

    @model_validator(mode="after")
    def _honesty(self) -> IdentifiedParameter:
        if self.evidence == "measured":
            if self.value is None:
                raise ValueError(
                    f"{self.id}: measured identification still has no value"
                )
            if not _SHA.match(self.measurement_sha256.strip()):
                raise ValueError(
                    f"{self.id}: measured requires measurement_sha256"
                )
        if self.evidence != "missing" and self.value is None:
            raise ValueError(f"{self.id}: {self.evidence} identification has no value")
        return self


class PlantIdentification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    id: str
    parameters: list[IdentifiedParameter] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> PlantIdentification:
        if self.physical_validation:
            raise ValueError("plant identification cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _digest(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["calibrated_plant"] = all(
            item.evidence == "measured" for item in self.parameters
        ) and bool(self.parameters)
        payload["fidelity"] = (
            "measured" if payload["calibrated_plant"] else "declared"
        )
        payload["note"] = (
            "Identified parameters for the plant. Sim remains a spec only "
            "when every listed parameter is measured with a hash."
        )
        return payload


@gated("physical_agent.hardware.plant_identification.set_plant_identification")
def set_plant_identification(
    assembly: Assembly, record: PlantIdentification
) -> dict[str, Any]:
    payload = record.as_dict()
    assembly.parameter_records["plant_identification"] = payload
    return payload


def get_plant_identification(assembly: Assembly) -> dict[str, Any] | None:
    raw = assembly.parameter_records.get("plant_identification")
    return dict(raw) if isinstance(raw, dict) else None


FLEX_KINDS = frozenset(
    {
        "joint_stiffness_nm_per_rad",
        "structural_flex_m_per_n",
        "coulomb_nm",
        "viscous_nms",
    }
)


@gated("physical_agent.hardware.plant_identification.screen_identified_flex")
def screen_identified_flex(assembly: Assembly) -> dict[str, Any]:
    """Report flex/friction identification. Unidentified stays missing."""

    payload = get_plant_identification(assembly)
    params = list((payload or {}).get("parameters") or [])
    found = [item for item in params if item.get("kind") in FLEX_KINDS]
    measured = [item for item in found if item.get("evidence") == "measured"]
    missing_kinds = sorted(FLEX_KINDS - {item.get("kind") for item in found})
    return {
        "ok": True,
        "schema": "franklin.identified_flex.v1",
        "found": found,
        "measured_count": len(measured),
        "missing_kinds": missing_kinds,
        "in_sim": False,
        "fidelity": "declared" if found else "missing",
        "physical_validation": False,
        "note": (
            "PlantIdentification flex/friction kinds. Values are not injected "
            "into MuJoCo; unidentified kinds stay missing."
        ),
    }


__all__ = [
    "IdentifiedParameter",
    "PlantIdentification",
    "SCHEMA_ID",
    "get_plant_identification",
    "screen_identified_flex",
    "set_plant_identification",
]
