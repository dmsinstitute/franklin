"""Bind a firmware image hash to the electronics package.

Franklin does not build or flash firmware. This record stores the version and
content hash the electronics package claims to run. Missing hash stays missing.
A CRC is not invented.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

from .assembly import Assembly

SCHEMA_ID = "franklin.firmware_artifact.v1"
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


class FirmwareArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    id: str
    controller_instance_id: str = ""
    version: str
    image_sha256: str
    target: str = ""
    note: str = ""
    physical_validation: bool = False

    @model_validator(mode="after")
    def _require_hash(self) -> FirmwareArtifact:
        if self.physical_validation:
            raise ValueError("firmware artifact cannot claim physical_validation")
        if not _SHA.match(self.image_sha256.strip()):
            raise ValueError(
                "firmware image_sha256 must be a 64-char hex digest; "
                "missing stays missing"
            )
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _digest(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["flashed"] = False
        return payload


@gated("physical_agent.hardware.firmware_artifact.bind_firmware")
def bind_firmware(assembly: Assembly, artifact: FirmwareArtifact) -> dict[str, Any]:
    payload = artifact.as_dict()
    bound = dict(assembly.parameter_records.get("firmware_artifacts") or {})
    bound[artifact.id] = payload
    assembly.parameter_records["firmware_artifacts"] = bound
    return payload


def list_firmware(assembly: Assembly) -> dict[str, Any]:
    bound = dict(assembly.parameter_records.get("firmware_artifacts") or {})
    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "artifacts": bound,
        "count": len(bound),
        "physical_validation": False,
        "note": "Hashes only. Franklin does not compile, flash, or CRC-check images.",
    }


__all__ = ["FirmwareArtifact", "SCHEMA_ID", "bind_firmware", "list_firmware"]
