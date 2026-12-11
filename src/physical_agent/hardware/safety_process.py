"""Safety-engineering *process* around locked paths. Does not edit those paths.

STO proof-test procedures, a workflow checklist, IEC 62443 rows, and
environment-hazard rows are authored records. Passed rows need evidence
hashes. The HDL/safety sources are hashed, not rewritten.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

SCHEMA_ID = "franklin.safety_process.v1"
ProcStatus = Literal["planned", "declared", "missing", "passed", "failed"]

#: Relative to the repository root. Agents must not modify these files.
LOCKED_SAFETY_PATHS: tuple[str, ...] = (
    "hdl/franklin_ctrl/rtl/safety_latch.sv",
    "hdl/franklin_ctrl/sva/safety_sva.sv",
    "hdl/franklin_ctrl/if/safety_if.sv",
    "src/physical_agent/hardware/electronics_authoring.py",
)


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _payload_sha(payload: dict[str, Any]) -> str:
    import json

    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


class StoProofTest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.sto_proof_test.v1"
    id: str
    title: str
    steps: list[str] = Field(default_factory=list)
    status: ProcStatus = "planned"
    evidence_sha256: str = ""
    wiring_drawings: Literal["missing"] = "missing"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> StoProofTest:
        if self.physical_validation:
            raise ValueError("STO proof test cannot claim physical_validation")
        if self.status in {"passed", "failed"} and not self.evidence_sha256:
            raise ValueError(
                f"STO proof test {self.id!r} cannot be {self.status} without evidence_sha256"
            )
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _payload_sha(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["note"] = (
            "Procedure record. Dual-channel wiring drawings stay missing. "
            "Does not edit e-stop / torque-limit / collision-stop code."
        )
        return payload


class SafetyWorkflow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.safety_workflow.v1"
    id: str
    acknowledgements: list[str] = Field(default_factory=list)
    lock_digest_sha256: str = ""
    note: str = ""
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> SafetyWorkflow:
        if self.physical_validation:
            raise ValueError("safety workflow cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _payload_sha(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["agent_may_edit_locked_paths"] = False
        return payload


class ChecklistRow(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    title: str
    status: ProcStatus = "missing"
    evidence_sha256: str = ""
    note: str = ""


class Iec62443Register(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.iec62443.v1"
    id: str
    rows: list[ChecklistRow] = Field(default_factory=list)
    certified: bool = False
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> Iec62443Register:
        if self.certified or self.physical_validation:
            raise ValueError("IEC 62443 register cannot be certified or physically validated")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _payload_sha(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        payload["certified"] = False
        return payload


class EnvHazardRegister(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.env_hazards.v1"
    id: str
    rows: list[ChecklistRow] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> EnvHazardRegister:
        if self.physical_validation:
            raise ValueError("environment-hazard register cannot claim physical_validation")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["artifact_sha256"] = _payload_sha(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        payload["fidelity"] = "declared"
        return payload


@gated("physical_agent.hardware.safety_process.locked_safety_digest")
def locked_safety_digest(repo_root: str | Path | None = None) -> dict[str, Any]:
    """Hash locked safety sources. Does not modify them."""

    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[3]
    files: list[dict[str, Any]] = []
    hasher = hashlib.sha256()
    missing: list[str] = []
    for relative in LOCKED_SAFETY_PATHS:
        path = root / relative
        digest = _file_sha256(path)
        if digest is None:
            missing.append(relative)
            files.append({"path": relative, "sha256": None, "status": "missing"})
            continue
        hasher.update(digest.encode("ascii"))
        files.append({"path": relative, "sha256": digest, "status": "hashed"})
    return {
        "ok": not missing,
        "schema": "franklin.locked_safety_digest.v1",
        "lock_digest_sha256": hasher.hexdigest(),
        "files": files,
        "missing": missing,
        "agent_may_edit": False,
        "physical_validation": False,
        "note": "Digest of locked safety sources. Not a proof test, not an edit.",
    }


@gated("physical_agent.hardware.safety_process.set_sto_proof_test")
def set_sto_proof_test(assembly: Assembly, record: StoProofTest) -> dict[str, Any]:
    payload = record.as_dict()
    assembly.parameter_records["sto_proof_test"] = payload
    return payload


@gated("physical_agent.hardware.safety_process.set_safety_workflow")
def set_safety_workflow(
    assembly: Assembly,
    record: SafetyWorkflow,
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    digest = locked_safety_digest(repo_root)
    filled = record.model_copy(update={"lock_digest_sha256": digest["lock_digest_sha256"]})
    payload = filled.as_dict()
    payload["locked_files"] = digest["files"]
    assembly.parameter_records["safety_workflow"] = payload
    return payload


@gated("physical_agent.hardware.safety_process.set_iec62443")
def set_iec62443(assembly: Assembly, record: Iec62443Register) -> dict[str, Any]:
    payload = record.as_dict()
    assembly.parameter_records["iec62443"] = payload
    return payload


@gated("physical_agent.hardware.safety_process.set_env_hazards")
def set_env_hazards(assembly: Assembly, record: EnvHazardRegister) -> dict[str, Any]:
    payload = record.as_dict()
    assembly.parameter_records["env_hazards"] = payload
    return payload


def default_iec62443(register_id: str = "iec62443-1") -> Iec62443Register:
    return Iec62443Register(
        id=register_id,
        rows=[
            ChecklistRow(id="zones", title="Zones and conduits", status="missing"),
            ChecklistRow(id="sl", title="Security levels", status="missing"),
            ChecklistRow(id="sbom", title="Software SBOM", status="missing"),
        ],
    )


def default_env_hazards(register_id: str = "env-1") -> EnvHazardRegister:
    return EnvHazardRegister(
        id=register_id,
        rows=[
            ChecklistRow(id="iec60825", title="IEC 60825 laser", status="missing"),
            ChecklistRow(id="un383", title="UN 38.3 battery shipping", status="missing"),
            ChecklistRow(id="noise", title="Noise emission", status="missing"),
            ChecklistRow(id="indoor_air", title="Indoor air / MAG fume", status="missing"),
        ],
    )


__all__ = [
    "SCHEMA_ID",
    "LOCKED_SAFETY_PATHS",
    "ChecklistRow",
    "EnvHazardRegister",
    "Iec62443Register",
    "SafetyWorkflow",
    "StoProofTest",
    "default_env_hazards",
    "default_iec62443",
    "locked_safety_digest",
    "set_env_hazards",
    "set_iec62443",
    "set_safety_workflow",
    "set_sto_proof_test",
]
