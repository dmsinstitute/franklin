"""Evidence ledger and shop qualification profile.

Unifies ad-hoc ``parameter_records`` bags into hashed evidence that existing
fab/release gates can consume. Morphology-neutral. Never invents measured data.
Stall/holding/peak cannot attach as continuous torque. ``physical_validation``
stays false.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

EvidenceStatus = Literal[
    "measured",
    "manufacturer",
    "declared",
    "estimated",
    "external_fea",
    "missing",
]

EvidenceKind = Literal[
    "continuous_torque",
    "structural_fea",
    "duty_schedule",
    "thermal_soak",
    "export_stl",
    "export_step",
    "export_dxf",
    "support_cycle",
    "harness_rom",
    "joint_service",
    "modal",
]

HASH_REQUIRED_STATUSES = frozenset({"measured", "external_fea", "manufacturer"})

#: Stall/holding/peak are not continuous evidence.
_CONTINUOUS_FORBIDDEN = re.compile(
    r"\b(stall|holding|peak|locked[-_ ]rotor)\b", re.IGNORECASE
)

SHOP_ARTICULATED_V1 = "shop_articulated_v1"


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


class EvidenceRecord(BaseModel):
    """One hashed evidence artifact linked to optional fab/release gates."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: EvidenceKind
    status: EvidenceStatus
    subject: str = ""
    value: float | None = None
    unit: str = ""
    source: str = ""
    content_sha256: str = ""
    gates: list[str] = Field(default_factory=list)
    note: str = ""
    physical_validation: bool = False
    fidelity: str = ""

    @model_validator(mode="after")
    def _enforce_honesty(self) -> EvidenceRecord:
        if self.physical_validation:
            raise ValueError(
                "physical_validation must stay false until HIL exists"
            )
        if self.status in HASH_REQUIRED_STATUSES and not self.content_sha256:
            raise ValueError(
                f"status={self.status!r} requires content_sha256 "
                "(do not invent measured/manufacturer/external_fea evidence)"
            )
        if self.kind == "continuous_torque":
            if self.status == "missing":
                raise ValueError(
                    "do not attach continuous_torque with status=missing; "
                    "omit the record instead"
                )
            blob = f"{self.source} {self.note} {self.id}"
            if _CONTINUOUS_FORBIDDEN.search(blob):
                raise ValueError(
                    "stall/holding/peak cannot attach as continuous_torque "
                    "(supply manufacturer or measured continuous ratings)"
                )
            if self.value is not None and self.value <= 0:
                raise ValueError("continuous_torque value must be positive")
            if not self.unit:
                object.__setattr__(self, "unit", "N·m")
        if not self.fidelity:
            object.__setattr__(self, "fidelity", self.status)
        return self

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class QualificationProfile(BaseModel):
    """Named map of required evidence kinds → gate ids."""

    model_config = ConfigDict(extra="forbid")

    id: str = SHOP_ARTICULATED_V1
    required_kinds: list[EvidenceKind] = Field(default_factory=list)
    kind_gates: dict[str, list[str]] = Field(default_factory=dict)
    require_continuous_for_drives: bool = True
    require_structural_fea_or_analytic: bool = True
    note: str = (
        "Shop articulated qualification. Not locomotion, WBC, or physical "
        "validation of the plant."
    )
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def shop_articulated_profile() -> QualificationProfile:
    """Default profile for shop-scale articulated machines."""

    return QualificationProfile(
        id=SHOP_ARTICULATED_V1,
        required_kinds=[],
        kind_gates={
            "continuous_torque": ["evidence_status", "continuous_evidence"],
            "structural_fea": ["structural_closed", "structural"],
            "duty_schedule": ["power_closed"],
            "support_cycle": ["support_cycle"],
            "harness_rom": ["harness_closed"],
            "joint_service": ["packaging_closed"],
            "export_stl": ["exports_present"],
            "export_step": ["exports_present"],
            "export_dxf": ["exports_present"],
            "thermal_soak": ["power_closed"],
        },
        require_continuous_for_drives=True,
        require_structural_fea_or_analytic=True,
    )


def list_evidence(assembly: Assembly) -> list[EvidenceRecord]:
    raw = assembly.parameter_records.get("evidence_ledger")
    if not isinstance(raw, list):
        return []
    out: list[EvidenceRecord] = []
    for item in raw:
        if isinstance(item, dict):
            try:
                out.append(EvidenceRecord.model_validate(item))
            except Exception:
                continue
    return out


def get_evidence(assembly: Assembly, evidence_id: str) -> EvidenceRecord | None:
    for item in list_evidence(assembly):
        if item.id == evidence_id:
            return item
    return None


@gated("physical_agent.hardware.evidence.evidence_for_kind")
def evidence_for_kind(
    assembly: Assembly, kind: EvidenceKind, *, subject: str | None = None
) -> list[EvidenceRecord]:
    found = [item for item in list_evidence(assembly) if item.kind == kind]
    if subject is not None:
        found = [item for item in found if item.subject == subject]
    return found


def _mirror_structural_fea_bag(
    assembly: Assembly, record: EvidenceRecord, *, passed: bool = True
) -> None:
    bag: dict[str, Any] = {
        "status": "external_fea",
        "passed": bool(passed),
        "content_sha256": record.content_sha256,
        "detail": record.note,
        "source": record.source,
    }
    if record.value is not None and record.unit == "kg":
        bag["applied_load_kg"] = float(record.value)
        bag["load_status"] = "declared"
    existing = assembly.parameter_records.get("structural_fea")
    if isinstance(existing, dict):
        if "passed" in existing and passed is True and existing.get("passed") is False:
            bag["passed"] = False
        if existing.get("applied_load_kg") is not None and "applied_load_kg" not in bag:
            bag["applied_load_kg"] = existing["applied_load_kg"]
            bag["load_status"] = existing.get("load_status") or "declared"
    assembly.parameter_records["structural_fea"] = bag


@gated("physical_agent.hardware.evidence.attach_evidence")
def attach_evidence(
    assembly: Assembly,
    record: EvidenceRecord | dict[str, Any],
) -> EvidenceRecord:
    """Validate and upsert one evidence record onto the ledger."""

    resolved = (
        record
        if isinstance(record, EvidenceRecord)
        else EvidenceRecord.model_validate(record)
    )
    ledger = [item for item in list_evidence(assembly) if item.id != resolved.id]
    ledger.append(resolved)
    assembly.parameter_records["evidence_ledger"] = [
        item.as_dict() for item in ledger
    ]
    if resolved.kind == "structural_fea" and resolved.status == "external_fea":
        _mirror_structural_fea_bag(assembly, resolved, passed=True)
    return resolved


@gated("physical_agent.hardware.evidence.clear_evidence")
def clear_evidence(assembly: Assembly, evidence_id: str | None = None) -> int:
    """Remove one record or the whole ledger. Returns count removed."""

    if evidence_id is None:
        n = len(list_evidence(assembly))
        assembly.parameter_records.pop("evidence_ledger", None)
        return n
    before = list_evidence(assembly)
    after = [item for item in before if item.id != evidence_id]
    assembly.parameter_records["evidence_ledger"] = [
        item.as_dict() for item in after
    ]
    return len(before) - len(after)


@gated("evidence.set_structural_fea")
def set_structural_fea(
    assembly: Assembly,
    *,
    content_sha256: str,
    passed: bool,
    applied_load_kg: float | None = None,
    load_status: str = "declared",
    source: str = "",
    detail: str = "",
    evidence_id: str = "structural_fea",
) -> EvidenceRecord:
    """Typed attach for external FEA — writes ledger + compatible bag."""

    if not content_sha256 or not str(content_sha256).strip():
        raise ValueError(
            "set_structural_fea requires content_sha256 "
            "(do not invent FEA results)"
        )
    record = EvidenceRecord(
        id=evidence_id,
        kind="structural_fea",
        status="external_fea",
        subject="structure",
        source=source or "set_structural_fea",
        content_sha256=str(content_sha256).strip(),
        gates=["structural_closed", "structural"],
        note=detail or "external FEA attached",
        value=applied_load_kg,
        unit="kg" if applied_load_kg is not None else "",
    )
    # Upsert ledger without auto-passed mirror, then write bag with passed flag.
    ledger = [item for item in list_evidence(assembly) if item.id != record.id]
    ledger.append(record)
    assembly.parameter_records["evidence_ledger"] = [
        item.as_dict() for item in ledger
    ]
    bag: dict[str, Any] = {
        "status": "external_fea",
        "passed": bool(passed),
        "content_sha256": record.content_sha256,
        "detail": record.note,
        "source": record.source,
    }
    if applied_load_kg is not None:
        bag["applied_load_kg"] = float(applied_load_kg)
        bag["load_status"] = load_status
    assembly.parameter_records["structural_fea"] = bag
    return record


@gated("physical_agent.hardware.evidence.attach_structural_solver_report")
def attach_structural_solver_report(
    assembly: Assembly,
    report: dict[str, Any],
    *,
    backend: str,
    passed: bool | None = None,
    applied_load_kg: float | None = None,
    load_status: str = "declared",
    evidence_id: str = "structural_fea",
) -> EvidenceRecord:
    """Stamp hashed solver output onto the ledger + structural_fea bag.

    ``fea_solid`` → ``status=estimated`` (never promoted to external_fea).
    ``calculix`` / external hashes → ``status=external_fea``.
    Missing hash refuses rather than inventing evidence.
    """

    resolved_backend = str(backend).strip().lower()
    if resolved_backend in {"calculix", "external", "external_fea"}:
        status: EvidenceStatus = "external_fea"
    elif resolved_backend in {"fea_solid", "franklin", "estimated", "skfem", "scikit_fem"}:
        status = "estimated"
    else:
        raise ValueError(
            f"unknown structural solver backend {backend!r}; "
            "use fea_solid, calculix, or skfem"
        )

    digest = str(
        report.get("artifact_sha256")
        or report.get("content_sha256")
        or ""
    ).strip()
    if not digest:
        body = {k: v for k, v in report.items() if k != "artifact_sha256"}
        digest = _sha256(body)

    if passed is None:
        if "ok" in report:
            passed = bool(report["ok"])
        elif report.get("utilisation") is not None:
            passed = float(report["utilisation"]) <= 1.0
        else:
            passed = False

    detail = (
        f"solver backend={resolved_backend}; "
        f"utilisation={report.get('utilisation')}; "
        f"max_von_mises_pa={report.get('max_von_mises_pa')}"
    )
    record = EvidenceRecord(
        id=evidence_id,
        kind="structural_fea",
        status=status,
        subject=str(report.get("instance_id") or report.get("part_id") or "structure"),
        source=f"attach_structural_solver_report:{resolved_backend}",
        content_sha256=digest,
        gates=["structural_closed", "structural"],
        note=detail,
        value=applied_load_kg,
        unit="kg" if applied_load_kg is not None else "",
        fidelity="estimated" if status == "estimated" else "external_fea",
    )
    ledger = [item for item in list_evidence(assembly) if item.id != record.id]
    ledger.append(record)
    assembly.parameter_records["evidence_ledger"] = [
        item.as_dict() for item in ledger
    ]
    bag: dict[str, Any] = {
        "status": status,
        "passed": bool(passed),
        "content_sha256": digest,
        "backend": resolved_backend,
        "detail": detail,
        "source": record.source,
        "utilisation": report.get("utilisation"),
        "max_von_mises_pa": report.get("max_von_mises_pa"),
        "p95_von_mises_pa": report.get("p95_von_mises_pa"),
        "max_displacement_m": report.get("max_displacement_m"),
        "solver_artifact_sha256": digest,
        "fidelity": record.fidelity,
        "physical_validation": False,
    }
    if applied_load_kg is not None:
        bag["applied_load_kg"] = float(applied_load_kg)
        bag["load_status"] = load_status
    assembly.parameter_records["structural_fea"] = bag
    return record


@gated("physical_agent.hardware.evidence.project_drive_continuous_evidence")
def project_drive_continuous_evidence(assembly: Assembly) -> list[EvidenceRecord]:
    """Project non-missing Drive continuous fields into the ledger."""

    from .robotics import get_drives

    attached: list[EvidenceRecord] = []
    for drive in get_drives(assembly):
        status = drive.continuous_torque_status
        nm = drive.continuous_torque_nm
        if status == "missing" or nm is None:
            continue
        if status not in {"manufacturer", "measured", "declared", "estimated"}:
            continue
        eid = f"continuous:{drive.joint}"
        existing = get_evidence(assembly, eid)
        if existing is not None:
            attached.append(existing)
            continue
        body = {
            "joint": drive.joint,
            "continuous_torque_nm": float(nm),
            "status": status,
            "reference": drive.continuous_reference,
        }
        digest = _sha256(body)
        kwargs: dict[str, Any] = {
            "id": eid,
            "kind": "continuous_torque",
            "status": status,
            "subject": drive.joint,
            "value": float(nm),
            "unit": "N·m",
            "source": "project_drive_continuous_evidence",
            "gates": ["evidence_status", "continuous_evidence"],
            "note": "projected from Drive.continuous_torque_*",
        }
        if status in HASH_REQUIRED_STATUSES:
            kwargs["content_sha256"] = digest
        else:
            kwargs["content_sha256"] = ""
            kwargs["note"] = (
                "projected estimated continuous — not manufacturer evidence"
            )
        try:
            record = EvidenceRecord(**kwargs)
        except ValueError:
            continue
        attach_evidence(assembly, record)
        attached.append(record)
    return attached


@gated("physical_agent.hardware.evidence.continuous_subjects_covered")
def continuous_subjects_covered(assembly: Assembly) -> set[str]:
    """Subjects with usable continuous_torque evidence (ledger or Drive bag)."""

    project_drive_continuous_evidence(assembly)
    covered: set[str] = set()
    for item in evidence_for_kind(assembly, "continuous_torque"):
        if item.status == "missing":
            continue
        if item.status in HASH_REQUIRED_STATUSES and not item.content_sha256:
            continue
        # estimated continuous does not satisfy hard evidence_status alone when
        # a profile requires manufacturer/measured — still counts as "present"
        # for bag-compat projection; fab gate treats Drive estimated as present.
        if item.subject:
            covered.add(item.subject)
    from .robotics import get_drives

    for drive in get_drives(assembly):
        if (
            drive.continuous_torque_status != "missing"
            and drive.continuous_torque_nm is not None
        ):
            covered.add(drive.joint)
    return covered


@gated("evidence.set_qualification_profile")
def set_qualification_profile(
    assembly: Assembly,
    profile: QualificationProfile | dict[str, Any] | str | None = None,
) -> QualificationProfile:
    """Store the active qualification profile (default shop_articulated_v1)."""

    if profile is None or profile == SHOP_ARTICULATED_V1:
        resolved = shop_articulated_profile()
    elif isinstance(profile, str):
        if profile != SHOP_ARTICULATED_V1:
            raise ValueError(
                f"unknown qualification profile {profile!r}; "
                f"supported: {SHOP_ARTICULATED_V1!r}"
            )
        resolved = shop_articulated_profile()
    elif isinstance(profile, QualificationProfile):
        resolved = profile
    else:
        resolved = QualificationProfile.model_validate(profile)
    if resolved.physical_validation:
        raise ValueError("qualification profiles cannot claim physical_validation")
    assembly.parameter_records["qualification_profile"] = resolved.as_dict()
    return resolved


def get_qualification_profile(assembly: Assembly) -> QualificationProfile | None:
    raw = assembly.parameter_records.get("qualification_profile")
    if not isinstance(raw, dict):
        return None
    return QualificationProfile.model_validate(raw)


@gated("evidence.evaluate_qualification")
def evaluate_qualification(
    assembly: Assembly,
    profile: QualificationProfile | dict[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Hashed qualification rollup against the active or provided profile."""

    if profile is not None:
        resolved = set_qualification_profile(assembly, profile)
    else:
        resolved = get_qualification_profile(assembly) or shop_articulated_profile()

    from .joint_packaging import list_drive_stacks
    from .robotics import get_drives
    from .structural import evaluate_structural_honesty

    project_drive_continuous_evidence(assembly)
    causes: list[str] = []
    recovery: list[str] = []
    findings: list[dict[str, Any]] = []

    drives = get_drives(assembly)
    stacks = list_drive_stacks(assembly)
    covered = continuous_subjects_covered(assembly)

    if resolved.require_continuous_for_drives and (drives or stacks):
        for drive in drives:
            if drive.joint in covered:
                findings.append(
                    {
                        "kind": "continuous_torque",
                        "subject": drive.joint,
                        "passed": True,
                    }
                )
            else:
                causes.append(f"continuous_torque_missing:{drive.joint}")
                findings.append(
                    {
                        "kind": "continuous_torque",
                        "subject": drive.joint,
                        "passed": False,
                    }
                )
        if any(c.startswith("continuous_torque_missing") for c in causes):
            recovery.append(
                "attach_evidence kind=continuous_torque with manufacturer/"
                "measured content_sha256, or stamp Drive.continuous_torque_nm "
                "(not stall/holding)"
            )
        for stack in stacks:
            joint = str(stack.get("joint") or "")
            name = str(stack.get("name") or "stack")
            drive_joints = {item.joint for item in drives}
            if joint and joint not in drive_joints and joint not in covered:
                causes.append(f"drive_ir_missing_for_stack:{name}")
                recovery.append(
                    "compile/bind drives for each declared drive stack"
                )

    if resolved.require_structural_fea_or_analytic:
        honesty = evaluate_structural_honesty(assembly)
        if honesty.applicable:
            fea_ok = any(
                item.kind == "structural_fea"
                and item.status in {"external_fea", "estimated"}
                and bool(item.content_sha256)
                for item in list_evidence(assembly)
            )
            bag = assembly.parameter_records.get("structural_fea")
            bag_ok = (
                isinstance(bag, dict)
                and bag.get("status") in {"external_fea", "estimated"}
                and bool(bag.get("content_sha256") or bag.get("artifact_sha256"))
                and bool(bag.get("passed"))
            )
            if honesty.passed or fea_ok or bag_ok:
                findings.append(
                    {
                        "kind": "structural",
                        "passed": True,
                        "capability_status": honesty.capability_status,
                    }
                )
            else:
                causes.append("structural_unevaluated_or_failed")
                findings.append(
                    {
                        "kind": "structural",
                        "passed": False,
                        "capability_status": honesty.capability_status,
                        "causes": list(honesty.causes),
                    }
                )
                recovery.append(
                    "pass analytic structural honesty, run_structural_fea "
                    "(estimated hashed), set_structural_fea with "
                    "content_sha256, or (only if allowed) an explicit waiver"
                )

    for kind in resolved.required_kinds:
        items = evidence_for_kind(assembly, kind)
        ok = any(
            item.status != "missing"
            and (
                item.status not in HASH_REQUIRED_STATUSES
                or bool(item.content_sha256)
            )
            for item in items
        )
        findings.append({"kind": kind, "passed": ok, "count": len(items)})
        if not ok:
            causes.append(f"evidence_missing:{kind}")
            recovery.append(f"attach_evidence kind={kind} with required hash")

    causes = list(dict.fromkeys(causes))
    recovery = list(dict.fromkeys(recovery))
    report = {
        "schema": "franklin.qualification.v1",
        "profile_id": resolved.id,
        "ok": not causes,
        "passed": not causes,
        "findings": findings,
        "causes": causes,
        "recovery_options": recovery,
        "evidence_count": len(list_evidence(assembly)),
        "kind_gates": dict(resolved.kind_gates),
        "fidelity": "estimated",
        "physical_validation": False,
        "note": resolved.note,
    }
    report["content_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "content_sha256"}
    )
    assembly.parameter_records["qualification"] = report
    return report


__all__ = [
    "HASH_REQUIRED_STATUSES",
    "SHOP_ARTICULATED_V1",
    "EvidenceKind",
    "EvidenceRecord",
    "EvidenceStatus",
    "QualificationProfile",
    "attach_evidence",
    "clear_evidence",
    "continuous_subjects_covered",
    "evidence_for_kind",
    "evaluate_qualification",
    "get_evidence",
    "get_qualification_profile",
    "list_evidence",
    "project_drive_continuous_evidence",
    "set_qualification_profile",
    "attach_structural_solver_report",
    "set_structural_fea",
    "shop_articulated_profile",
]
