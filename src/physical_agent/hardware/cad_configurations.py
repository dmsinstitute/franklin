"""Named CAD configurations: suppress features and joint poses.

Not a SolidWorks design table. Each configuration names which custom-part
features are suppressed and which joint poses to hold. Applying it mutates
the live feature trees and returns the pose map; it does not invent display
states or part families.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .features import get_part_designs, rebuild_part_designs, save_part_design

SCHEMA_ID = "franklin.cad_configuration.v1"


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


class CadConfiguration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    id: str
    name: str = ""
    suppressed_features: dict[str, list[str]] = Field(default_factory=dict)
    joint_poses: dict[str, float] = Field(default_factory=dict)
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _digest(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["physical_validation"] = False
        return payload


def list_configurations(assembly: Assembly) -> dict[str, Any]:
    stored = dict(assembly.parameter_records.get("cad_configurations") or {})
    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "configurations": stored,
        "count": len(stored),
        "physical_validation": False,
    }


@gated("physical_agent.hardware.cad_configurations.save_configuration")
def save_configuration(assembly: Assembly, config: CadConfiguration) -> dict[str, Any]:
    payload = config.as_dict()
    stored = dict(assembly.parameter_records.get("cad_configurations") or {})
    stored[config.id] = payload
    assembly.parameter_records["cad_configurations"] = stored
    return payload


@gated("physical_agent.hardware.cad_configurations.apply_configuration")
def apply_configuration(assembly: Assembly, config_id: str) -> dict[str, Any]:
    stored = dict(assembly.parameter_records.get("cad_configurations") or {})
    raw = stored.get(config_id)
    if not raw:
        raise KeyError(f"no CAD configuration {config_id!r}")
    config = CadConfiguration.model_validate(
        {k: v for k, v in raw.items() if k in set(CadConfiguration.model_fields)}
    )
    designs = {item.id: item for item in get_part_designs(assembly)}
    applied: list[str] = []
    missing: list[str] = []
    for part_id, feature_ids in config.suppressed_features.items():
        design = designs.get(part_id)
        if design is None:
            missing.append(part_id)
            continue
        wanted = set(feature_ids)
        for feature in design.features:
            feature.suppressed = feature.id in wanted
        save_part_design(assembly, design)
        applied.append(part_id)
    rebuild = rebuild_part_designs(assembly) if applied else {"rebuilt": []}
    return {
        "ok": not missing and not rebuild.get("failed"),
        "configuration_id": config_id,
        "applied_parts": applied,
        "missing_parts": missing,
        "rebuild": rebuild,
        "joint_poses": dict(config.joint_poses),
        "fidelity": "declared",
        "physical_validation": False,
        "note": (
            "Feature suppress + joint pose map. Not a design table, display "
            "state, or part family."
        ),
    }


__all__ = [
    "CadConfiguration",
    "SCHEMA_ID",
    "apply_configuration",
    "list_configurations",
    "save_configuration",
]
