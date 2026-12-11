"""Sim ↔ fab release bundle (Part 9).

Honest ship decision: connect free-base / contact-schedule / collision /
electrical evidence to fabrication readiness without overclaiming.

* Release checklist — which sims must pass for the contracted subsystem
* Provenance — design, sim, BOM, export, and readiness hashes
* ``physical_validation`` stays ``False`` until HIL exists
* Refuse to emit a release when continuous or structural gates are
  unevaluated / failing (known-fail)

Does not invent hold/schedule results or promote estimated plant to validated.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .fabrication_readiness import (
    FabReadyContract,
    FabricationReadinessReport,
    evaluate_fabrication_readiness,
    get_fab_ready_contract,
)
from .sourcing import bom_completeness

ChecklistItemId = Literal[
    "fab_gates",
    "hold",
    "contact_schedule",
    "collision",
    "electrical",
    "continuous_evidence",
    "structural",
]
ChecklistStatus = Literal[
    "pass", "fail", "unevaluated", "not_applicable", "waived"
]


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@gated("release_bundle.design_content_sha256")
def design_content_sha256(assembly: Assembly) -> str:
    """Stable hash of the live design (instances, mates, parameters, requirements)."""

    payload = {
        "id": getattr(assembly, "id", ""),
        "name": getattr(assembly, "name", ""),
        "free_standing": bool(getattr(assembly, "free_standing", True)),
        "instances": [
            {
                "instance_id": item.instance_id,
                "part_id": getattr(item.part, "id", ""),
                "category": getattr(item.part, "category", ""),
                "world_transform": (
                    item.world_transform.model_dump(mode="json")
                    if item.world_transform is not None
                    else None
                ),
            }
            for item in assembly.instances
        ],
        "mates": [mate.model_dump(mode="json") for mate in assembly.mates],
        "parameter_records": {
            key: assembly.parameter_records[key]
            for key in sorted(assembly.parameter_records)
            if key
            not in {
                "release_bundle",
                "fab_scale_stress",
                "assembly_traveler",
                "power_architecture",
                "harness_package",
            }
        },
        "requirement_records": list(getattr(assembly, "requirement_records", []) or []),
    }
    return _sha256(payload)


class ReleaseChecklistItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: ChecklistItemId
    required: bool = True
    status: ChecklistStatus = "unevaluated"
    detail: str = ""
    evidence_sha256: str | None = None
    recovery_options: list[str] = Field(default_factory=list)

    @property
    def blocks_release(self) -> bool:
        if not self.required:
            return False
        if self.status in {"pass", "not_applicable", "waived"}:
            return False
        return True  # fail or unevaluated

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["blocks_release"] = self.blocks_release
        return payload


class ReleaseContract(BaseModel):
    """Which sim/fab checks must pass before a release bundle may emit."""

    model_config = ConfigDict(extra="forbid")

    require_hold: bool = True
    require_contact_schedule: bool = False
    require_collision: bool = True
    require_electrical: bool = True
    #: Continuous and structural must be evaluated (pass) when applicable —
    #: never silently skipped for ship.
    require_continuous_evaluated: bool = True
    require_structural_evaluated: bool = True
    fab_contract: FabReadyContract | None = None

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ProvenanceBundle(BaseModel):
    model_config = ConfigDict(extra="forbid")

    design_sha256: str = ""
    bom_sha256: str = ""
    readiness_sha256: str = ""
    export_hashes: dict[str, str] = Field(default_factory=dict)
    sim_hashes: dict[str, str] = Field(default_factory=dict)
    checklist_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ReleaseBundle(BaseModel):
    """Hashed release decision — emit or refuse."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.release_bundle.v1"
    assembly_id: str = ""
    subsystem: str = ""
    released: bool = False
    refused: bool = True
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    checklist: list[ReleaseChecklistItem] = Field(default_factory=list)
    provenance: ProvenanceBundle = Field(default_factory=ProvenanceBundle)
    fab_ready: bool = False
    build_ready: bool = False
    fidelity: str = "estimated"
    physical_validation: bool = False
    hil_status: str = "missing"
    artifact_sha256: str = ""
    not_included: list[str] = Field(
        default_factory=lambda: [
            "hardware-in-the-loop / calibrated plant ID",
            "locomotion or walking qualification",
            "airworthiness / regulatory approval",
            "silent pass when continuous or structural evidence is missing",
        ]
    )
    note: str = (
        "Release connects estimated sim evidence to fab gates. "
        "physical_validation remains false until HIL exists."
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload

    def to_markdown(self) -> str:
        decision = "RELEASED" if self.released else "REFUSED"
        lines = [
            f"# Release bundle — {self.assembly_id}",
            "",
            f"**Decision:** {decision}",
            "",
            f"fab_ready: `{self.fab_ready}`  ",
            f"build_ready: `{self.build_ready}`  ",
            f"physical_validation: `{self.physical_validation}`  ",
            f"hil_status: `{self.hil_status}`",
            "",
            self.note,
            "",
            "## Checklist",
            "",
        ]
        for item in self.checklist:
            mark = {
                "pass": "PASS",
                "fail": "FAIL",
                "unevaluated": "n/a",
                "not_applicable": "n/a",
                "waived": "waived",
            }.get(item.status, item.status)
            req = "required" if item.required else "optional"
            lines.append(
                f"- [{mark}] `{item.id}` ({req}) — {item.detail}"
            )
        if self.causes:
            lines += ["", "## Causes", ""]
            for cause in self.causes:
                lines.append(f"- `{cause}`")
        if self.recovery_options:
            lines += ["", "## Recovery", ""]
            for option in self.recovery_options:
                lines.append(f"- {option}")
        lines += [
            "",
            "## Provenance",
            "",
            f"- design_sha256: `{self.provenance.design_sha256}`",
            f"- bom_sha256: `{self.provenance.bom_sha256}`",
            f"- readiness_sha256: `{self.provenance.readiness_sha256}`",
            f"- artifact_sha256: `{self.artifact_sha256}`",
            "",
        ]
        return "\n".join(lines)


def get_release_contract(assembly: Assembly) -> ReleaseContract:
    raw = assembly.parameter_records.get("release_contract")
    if isinstance(raw, dict):
        return ReleaseContract.model_validate(raw)
    return ReleaseContract()


@gated("release_bundle.set_release_contract")
def set_release_contract(assembly: Assembly, contract: ReleaseContract) -> None:
    assembly.parameter_records["release_contract"] = contract.as_dict()


def _export_hashes(assembly: Assembly) -> dict[str, str]:
    raw = assembly.parameter_records.get("exports")
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for key, value in raw.items():
            if not isinstance(value, dict):
                continue
            digest = (
                value.get("stl_sha256")
                or value.get("step_sha256")
                or value.get("content_sha256")
            )
            if digest:
                out[str(key)] = str(digest)
    return out


def _record_hash(record: Any) -> str | None:
    if not isinstance(record, dict):
        return None
    for key in ("artifact_sha256", "content_sha256", "sha256"):
        if record.get(key):
            return str(record[key])
    return _sha256(record)


def _hold_item(assembly: Assembly, *, required: bool) -> ReleaseChecklistItem:
    if not getattr(assembly, "free_standing", False):
        return ReleaseChecklistItem(
            id="hold",
            required=False,
            status="not_applicable",
            detail="assembly is not free_standing",
        )
    hold = assembly.parameter_records.get("free_base_hold")
    if not isinstance(hold, dict):
        return ReleaseChecklistItem(
            id="hold",
            required=required,
            status="unevaluated",
            detail="no free_base_hold evidence; run hold_configuration",
            recovery_options=[
                "call hold_configuration / judge_free_base before release"
            ],
        )
    passed = bool(hold.get("passed"))
    return ReleaseChecklistItem(
        id="hold",
        required=required,
        status="pass" if passed else "fail",
        detail="free_base_hold record "
        + ("passed" if passed else "failed"),
        evidence_sha256=_record_hash(hold),
        recovery_options=(
            [] if passed else ["re-run hold_configuration until judge passes"]
        ),
    )


def _schedule_item(assembly: Assembly, *, required: bool) -> ReleaseChecklistItem:
    if not required:
        schedule = assembly.parameter_records.get("contact_schedule")
        if not isinstance(schedule, dict):
            return ReleaseChecklistItem(
                id="contact_schedule",
                required=False,
                status="not_applicable",
                detail="contact schedule not required by release contract",
            )
    if not getattr(assembly, "free_standing", False):
        return ReleaseChecklistItem(
            id="contact_schedule",
            required=False,
            status="not_applicable",
            detail="assembly is not free_standing",
        )
    schedule = assembly.parameter_records.get("contact_schedule")
    if not isinstance(schedule, dict):
        return ReleaseChecklistItem(
            id="contact_schedule",
            required=required,
            status="unevaluated",
            detail="no contact_schedule evidence; run run_contact_schedule",
            recovery_options=["call run_contact_schedule before release"],
        )
    passed = bool(schedule.get("passed"))
    return ReleaseChecklistItem(
        id="contact_schedule",
        required=required,
        status="pass" if passed else "fail",
        detail="contact_schedule "
        + ("passed" if passed else "failed"),
        evidence_sha256=_record_hash(schedule),
        recovery_options=(
            [] if passed else ["fix failing schedule phases then re-run"]
        ),
    )


def _collision_item(assembly: Assembly, *, required: bool) -> ReleaseChecklistItem:
    cached = assembly.parameter_records.get("collision_check")
    if isinstance(cached, dict) and "passed" in cached:
        passed = bool(cached.get("passed"))
        return ReleaseChecklistItem(
            id="collision",
            required=required,
            status="pass" if passed else "fail",
            detail=str(cached.get("detail") or "cached collision_check"),
            evidence_sha256=_record_hash(cached),
            recovery_options=(
                [] if passed else ["resolve interferences; re-run analyse"]
            ),
        )
    try:
        from .analysis import check_interference

        report = check_interference(assembly)
        payload = report.as_dict()
        digest = _sha256(payload)
        assembly.parameter_records["collision_check"] = {
            "passed": bool(report.passed),
            "detail": (
                "no interferences"
                if report.passed
                else f"{sum(1 for item in report.findings if not item.passed)} "
                "interference finding(s)"
            ),
            "artifact_sha256": digest,
        }
        return ReleaseChecklistItem(
            id="collision",
            required=required,
            status="pass" if report.passed else "fail",
            detail=assembly.parameter_records["collision_check"]["detail"],
            evidence_sha256=digest,
            recovery_options=(
                [] if report.passed else ["resolve interferences; re-run analyse"]
            ),
        )
    except Exception as exc:
        return ReleaseChecklistItem(
            id="collision",
            required=required,
            status="unevaluated",
            detail=f"collision check unavailable: {exc}",
            recovery_options=["fix analyse / check_design_collisions"],
        )


def _electrical_item(assembly: Assembly, *, required: bool) -> ReleaseChecklistItem:
    from .electrical import analyse_electrical, electrical_spec

    roles = [item for item in assembly.instances if electrical_spec(item.part)]
    if not roles:
        return ReleaseChecklistItem(
            id="electrical",
            required=False,
            status="not_applicable",
            detail="no electrical roles declared",
        )
    try:
        report = analyse_electrical(assembly)
        payload = report.as_dict()
        return ReleaseChecklistItem(
            id="electrical",
            required=required,
            status="pass" if report.passed else "fail",
            detail=(
                "electrical nets continuous / budgeted"
                if report.passed
                else f"{len(report.unconnected)} unconnected; "
                f"{len(report.findings)} finding(s)"
            ),
            evidence_sha256=_sha256(payload),
            recovery_options=(
                []
                if report.passed
                else ["connect roles; fix overload/drop before release"]
            ),
        )
    except Exception as exc:
        return ReleaseChecklistItem(
            id="electrical",
            required=required,
            status="unevaluated",
            detail=f"electrical analyse unavailable: {exc}",
            recovery_options=["fix electrical analysis"],
        )


def _continuous_item(
    assembly: Assembly,
    readiness: FabricationReadinessReport,
    *,
    required: bool,
) -> ReleaseChecklistItem:
    gate = next((g for g in readiness.gates if g.id == "evidence_status"), None)
    from .robotics import get_drives

    drives = get_drives(assembly)
    if not drives:
        return ReleaseChecklistItem(
            id="continuous_evidence",
            required=False,
            status="not_applicable",
            detail="no drives declared",
        )
    if gate is None:
        return ReleaseChecklistItem(
            id="continuous_evidence",
            required=required,
            status="unevaluated",
            detail="evidence_status gate not evaluated in fab contract",
            recovery_options=[
                "include evidence_status in fab_ready_contract.gates"
            ],
        )
    missing = list(gate.evidence.get("missing_continuous_joints") or [])
    if missing and not gate.passed:
        # Required continuous missing → fail (blocks ship).
        return ReleaseChecklistItem(
            id="continuous_evidence",
            required=required,
            status="fail",
            detail=f"continuous torque missing on {missing}",
            recovery_options=list(gate.recovery_options),
        )
    if missing and gate.passed:
        # Reported only (require_continuous_evidence=false) — still unevaluated
        # for ship when release contract requires evaluation.
        return ReleaseChecklistItem(
            id="continuous_evidence",
            required=required,
            status="unevaluated" if required else "pass",
            detail=(
                f"continuous still missing on {missing} "
                "(fab gate reported-only); release requires evaluation"
                if required
                else "continuous gaps reported only; release does not require them"
            ),
            recovery_options=(
                [
                    "supply continuous_torque_nm or set "
                    "require_continuous_evaluated=false explicitly"
                ]
                if required
                else []
            ),
        )
    return ReleaseChecklistItem(
        id="continuous_evidence",
        required=required,
        status="pass",
        detail="continuous evidence present on declared drives",
        evidence_sha256=str(gate.evidence.get("artifact_sha256") or "") or None,
    )


def _structural_item(
    assembly: Assembly,
    readiness: FabricationReadinessReport,
    *,
    required: bool,
) -> ReleaseChecklistItem:
    gate = next((g for g in readiness.gates if g.id == "structural_closed"), None)
    if gate is None:
        return ReleaseChecklistItem(
            id="structural",
            required=required,
            status="unevaluated",
            detail="structural_closed gate not evaluated in fab contract",
            recovery_options=[
                "include structural_closed in fab_ready_contract.gates"
            ],
        )
    if gate.evidence.get("applicable") is False or gate.evidence.get("vacuous"):
        return ReleaseChecklistItem(
            id="structural",
            required=False,
            status="not_applicable",
            detail="no load-bearing scope; structural vacuous",
        )
    if gate.evidence.get("require_structural") is False:
        analytic = gate.evidence.get("passed_analytic")
        if analytic is False and required:
            return ReleaseChecklistItem(
                id="structural",
                required=required,
                status="unevaluated",
                detail=(
                    "structural findings reported only "
                    "(require_structural=false); release still requires evaluation"
                ),
                recovery_options=[
                    "set require_structural=true and pass honesty, or attach "
                    "hashed FEA/waiver"
                ],
            )
        return ReleaseChecklistItem(
            id="structural",
            required=required,
            status="pass" if not required else "unevaluated",
            detail="structural reported-only under fab contract",
        )
    if not gate.passed:
        return ReleaseChecklistItem(
            id="structural",
            required=required,
            status="fail",
            detail=gate.detail or "structural_closed failed",
            evidence_sha256=str(gate.evidence.get("artifact_sha256") or "") or None,
            recovery_options=list(gate.recovery_options),
        )
    return ReleaseChecklistItem(
        id="structural",
        required=required,
        status="pass",
        detail=gate.detail or "structural_closed passed",
        evidence_sha256=str(gate.evidence.get("artifact_sha256") or "") or None,
    )


@gated("release_bundle.evaluate_release")
def evaluate_release(
    assembly: Assembly,
    *,
    contract: ReleaseContract | None = None,
    subsystem: str = "",
) -> ReleaseBundle:
    """Build the release checklist + provenance; refuse when ship is dishonest."""

    contract = contract or get_release_contract(assembly)
    fab_contract = contract.fab_contract or get_fab_ready_contract(assembly)
    readiness = evaluate_fabrication_readiness(assembly, contract=fab_contract)
    completeness = bom_completeness(assembly)
    bom_payload = {
        "lines": [item.model_dump(mode="json") for item in completeness.lines],
        "complete": completeness.complete,
        "counts": completeness.counts,
    }

    checklist = [
        ReleaseChecklistItem(
            id="fab_gates",
            required=True,
            status="pass" if readiness.fab_ready else "fail",
            detail=(
                "all contracted fab gates passed"
                if readiness.fab_ready
                else f"{len(readiness.causes)} fab cause(s)"
            ),
            evidence_sha256=readiness.artifact_sha256,
            recovery_options=list(readiness.recovery_options),
        ),
        _hold_item(assembly, required=contract.require_hold),
        _schedule_item(assembly, required=contract.require_contact_schedule),
        _collision_item(assembly, required=contract.require_collision),
        _electrical_item(assembly, required=contract.require_electrical),
        _continuous_item(
            assembly,
            readiness,
            required=contract.require_continuous_evaluated,
        ),
        _structural_item(
            assembly,
            readiness,
            required=contract.require_structural_evaluated,
        ),
    ]

    sim_hashes: dict[str, str] = {}
    for key in ("free_base_hold", "contact_schedule", "collision_check"):
        digest = _record_hash(assembly.parameter_records.get(key))
        if digest:
            sim_hashes[key] = digest

    checklist_payload = [item.as_dict() for item in checklist]
    provenance = ProvenanceBundle(
        design_sha256=design_content_sha256(assembly),
        bom_sha256=_sha256(bom_payload),
        readiness_sha256=readiness.artifact_sha256,
        export_hashes=_export_hashes(assembly),
        sim_hashes=sim_hashes,
        checklist_sha256=_sha256(checklist_payload),
    )

    blocking = [item for item in checklist if item.blocks_release]
    causes = [
        f"{item.id}:{item.status}"
        for item in blocking
    ]
    # Surface fab causes for recovery clarity.
    if not readiness.fab_ready:
        causes.extend(list(readiness.causes))
    recovery = list(
        dict.fromkeys(
            opt for item in blocking for opt in item.recovery_options
        )
    )
    released = not blocking

    from .evidence import evaluate_qualification, get_qualification_profile

    qual_report = None
    profile = get_qualification_profile(assembly)
    if profile is not None:
        qual_report = evaluate_qualification(assembly)
        if not qual_report.get("ok"):
            released = False
            causes.extend(
                f"qualification:{c}" for c in (qual_report.get("causes") or [])
            )
            recovery.extend(list(qual_report.get("recovery_options") or []))
            causes = list(dict.fromkeys(causes))
            recovery = list(dict.fromkeys(recovery))

    bundle = ReleaseBundle(
        assembly_id=getattr(assembly, "id", "") or "",
        subsystem=subsystem,
        released=released,
        refused=not released,
        causes=list(dict.fromkeys(causes)),
        recovery_options=recovery,
        checklist=checklist,
        provenance=provenance,
        fab_ready=bool(readiness.fab_ready),
        build_ready=bool(readiness.build_ready),
        physical_validation=False,
        hil_status="missing",
    )
    hashed = bundle.as_dict()
    bundle.artifact_sha256 = hashed["artifact_sha256"]
    stamped: dict[str, Any] = {
        "artifact_sha256": bundle.artifact_sha256,
        "released": bundle.released,
        "refused": bundle.refused,
        "causes": bundle.causes,
        "physical_validation": False,
    }
    if qual_report is not None:
        stamped["qualification"] = {
            "profile_id": qual_report.get("profile_id"),
            "ok": qual_report.get("ok"),
            "content_sha256": qual_report.get("content_sha256"),
            "causes": qual_report.get("causes") or [],
        }
    assembly.parameter_records["release_bundle"] = stamped
    return bundle


@gated("release_bundle.emit_release_bundle")
def emit_release_bundle(
    assembly: Assembly,
    *,
    contract: ReleaseContract | None = None,
    subsystem: str = "",
    allow_refuse: bool = True,
) -> ReleaseBundle:
    """Emit a release bundle or refuse with causes.

    Always returns the hashed bundle. When the decision is refuse,
    ``released=False``. Set ``allow_refuse=False`` only to raise on refuse
    (strict ship path).
    """

    bundle = evaluate_release(assembly, contract=contract, subsystem=subsystem)
    if not bundle.released and not allow_refuse:
        raise RuntimeError(
            "release refused: " + "; ".join(bundle.causes[:8])
        )
    return bundle


@gated("release_bundle.write_release_bundle")
def write_release_bundle(
    assembly: Assembly,
    output_dir: str | Path,
    *,
    contract: ReleaseContract | None = None,
    subsystem: str = "",
) -> dict[str, Any]:
    """Write release.md / release.json under ``output_dir``."""

    bundle = emit_release_bundle(
        assembly, contract=contract, subsystem=subsystem, allow_refuse=True
    )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    payload = bundle.as_dict()
    (root / "release.md").write_text(bundle.to_markdown(), encoding="utf-8")
    (root / "release.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "ok": bool(bundle.released),
        "released": bundle.released,
        "refused": bundle.refused,
        "output_dir": str(root.resolve()),
        "written_files": ["release.md", "release.json"],
        "bundle": payload,
    }


__all__ = [
    "ProvenanceBundle",
    "ReleaseBundle",
    "ReleaseChecklistItem",
    "ReleaseContract",
    "design_content_sha256",
    "emit_release_bundle",
    "evaluate_release",
    "get_release_contract",
    "set_release_contract",
    "write_release_bundle",
]
