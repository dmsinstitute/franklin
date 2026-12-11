"""Joining as declared process specifications. Not a WPS/PQR or a cart.

Threadlocker, adhesive, press fit, and weld procedure *records* live on the
assembly. Strength, peel, and qualified weld procedures stay missing until
hashed evidence is attached. A passed status without evidence is refused.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

SCHEMA_ID = "franklin.joining_spec.v1"
JoinKind = Literal["threadlocker", "adhesive", "press_fit", "weld", "other"]
JoinStatus = Literal["planned", "declared", "missing", "passed", "failed"]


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


class JoiningSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    id: str
    kind: JoinKind
    instance_ids: list[str] = Field(default_factory=list)
    designation: str = ""
    process: str = ""
    status: JoinStatus = "planned"
    evidence_sha256: str = ""
    wps_pqr: Literal["missing"] = "missing"
    note: str = ""
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> JoiningSpec:
        if self.physical_validation:
            raise ValueError("a joining spec cannot claim physical_validation")
        if self.status in {"passed", "failed"} and not self.evidence_sha256:
            raise ValueError(
                f"joining spec {self.id!r} cannot be {self.status} without evidence_sha256"
            )
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["certified"] = False
        return payload


@gated("physical_agent.hardware.joining.set_joining_spec")
def set_joining_spec(assembly: Assembly, spec: JoiningSpec) -> dict[str, Any]:
    payload = spec.as_dict()
    log = list(assembly.parameter_records.get("joining_specs") or [])
    log = [item for item in log if item.get("id") != spec.id]
    log.append(payload)
    assembly.parameter_records["joining_specs"] = log
    return payload


def get_joining_specs(assembly: Assembly) -> list[dict[str, Any]]:
    return list(assembly.parameter_records.get("joining_specs") or [])


__all__ = ["SCHEMA_ID", "JoiningSpec", "get_joining_specs", "set_joining_spec"]
