"""Structural honesty for load-bearing frames (Part 5).

Geometry that mates is not evidence that a frame holds a person. This module
wraps analytic deflection / buckling (and a simple fastener-shear estimate)
behind one hashed report with explicit capability status:

* ``estimated`` — closed-form adapters in ``analysis.py``, or a hashed
  Franklin solid-FEA solver report (``status=estimated``)
* ``external_fea`` — only when a hashed external report is attached
* ``missing`` — load or section evidence absent
* ``waived`` — hashed structural waiver recorded (not silent)

Does **not** claim airworthiness, certified structural approval, or validated
FEA. ``physical_validation`` stays false.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .analysis import check_buckling, check_deflection
from .assembly import Assembly

CapabilityStatus = Literal["estimated", "external_fea", "missing", "waived"]

#: Default furniture-class payload used only when nothing is declared.
#: Status remains ``estimated`` — never promoted to manufacturer evidence.
DEFAULT_APPLIED_LOAD_KG = 30.0

#: Estimated allowable single-shear stress (Pa). Handbook-order figures for
#: indication only — not a certified allowable.
SHEAR_ALLOWABLE_PA: dict[str, float] = {
    "carbon steel": 120e6,
    "stainless A2": 110e6,
    "6061-T6 aluminium": 70e6,
    "brass": 50e6,
}

DEFAULT_SHEAR_ALLOWABLE_PA = 80e6
FASTENER_SHEAR_SAFETY = 2.0


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class StructuralFinding(BaseModel):
    """One structural honesty check outcome."""

    model_config = ConfigDict(extra="forbid")

    code: str
    passed: bool
    subject: str = ""
    detail: str = ""
    measured: dict[str, Any] = Field(default_factory=dict)
    recovery_options: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class StructuralWaiver(BaseModel):
    """Explicit, hashed waiver — never a silent skip."""

    model_config = ConfigDict(extra="forbid")

    reason: str
    author: str = "unspecified"
    covers: list[str] = Field(default_factory=list)
    content_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        body = {k: v for k, v in payload.items() if k != "content_sha256"}
        payload["content_sha256"] = _sha256(body)
        return payload


class StructuralHonestyReport(BaseModel):
    """Hashed structural honesty verdict for fab_ready."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.structural_honesty.v1"
    assembly_id: str = ""
    passed: bool = False
    applicable: bool = True
    capability_status: CapabilityStatus = "estimated"
    applied_load_kg: float = 0.0
    load_status: str = "estimated"
    findings: list[StructuralFinding] = Field(default_factory=list)
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    deflection: dict[str, Any] = Field(default_factory=dict)
    buckling: dict[str, Any] = Field(default_factory=dict)
    fastener_shear: dict[str, Any] = Field(default_factory=dict)
    waiver: dict[str, Any] | None = None
    fidelity: str = "estimated"
    physical_validation: bool = False
    artifact_sha256: str = ""
    not_included: list[str] = Field(
        default_factory=lambda: [
            "airworthiness or certified structural approval",
            "validated FEA / nonlinear contact",
            "fatigue, fracture, and crack growth",
            "joint stiffness and load sharing by frame analysis",
        ]
    )
    note: str = (
        "Structural honesty is an estimated analytic (or attached FEA) gate. "
        "Passing it is not physical validation and does not mean the frame "
        "is certified to hold a person."
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload


@gated("structural.set_structural_load")
def set_structural_load(
    assembly: Assembly,
    applied_load_kg: float,
    *,
    status: str = "declared",
    source: str = "",
) -> dict[str, Any]:
    """Record the payload the structural gate must use."""

    if applied_load_kg < 0:
        raise ValueError("applied_load_kg must be non-negative")
    record = {
        "applied_load_kg": float(applied_load_kg),
        "status": status,
        "source": source,
        "unit": "kg",
        "si_force_n": float(applied_load_kg) * 9.81,
    }
    assembly.parameter_records["structural_load"] = record
    return record


@gated("physical_agent.hardware.structural.resolve_applied_load_kg")
def resolve_applied_load_kg(assembly: Assembly) -> tuple[float, str, str]:
    """Return (load_kg, status, source) without inventing silent certainty."""

    record = assembly.parameter_records.get("structural_load")
    if isinstance(record, dict) and record.get("applied_load_kg") is not None:
        return (
            float(record["applied_load_kg"]),
            str(record.get("status") or "declared"),
            str(record.get("source") or "parameter_records.structural_load"),
        )

    # Free-base hold tip / balance payload when a prior sim stamped it.
    hold = assembly.parameter_records.get("free_base_hold")
    if isinstance(hold, dict):
        tip = hold.get("tip_mass_kg")
        if tip is not None:
            return float(tip), "estimated", "free_base_hold.tip_mass_kg"
        balance = hold.get("motion_balance")
        if isinstance(balance, dict) and balance.get("payload_kg") is not None:
            return (
                float(balance["payload_kg"]),
                "estimated",
                "free_base_hold.motion_balance.payload_kg",
            )

    fea = assembly.parameter_records.get("structural_fea")
    if isinstance(fea, dict) and fea.get("applied_load_kg") is not None:
        return (
            float(fea["applied_load_kg"]),
            str(fea.get("load_status") or "declared"),
            "parameter_records.structural_fea",
        )

    return (
        DEFAULT_APPLIED_LOAD_KG,
        "estimated",
        "default_furniture_class_estimate",
    )


def get_structural_waiver(assembly: Assembly) -> StructuralWaiver | None:
    raw = assembly.parameter_records.get("structural_waiver")
    if not isinstance(raw, dict):
        return None
    return StructuralWaiver.model_validate(raw)


@gated("structural.set_structural_waiver")
def set_structural_waiver(
    assembly: Assembly,
    *,
    reason: str,
    author: str = "unspecified",
    covers: list[str] | None = None,
) -> StructuralWaiver:
    """Record an explicit structural waiver (hashed, not silent)."""

    if not reason.strip():
        raise ValueError("structural waiver requires a non-empty reason")
    waiver = StructuralWaiver(
        reason=reason.strip(),
        author=author,
        covers=list(
            covers
            or [
                "deflection",
                "buckling",
                "fastener_shear",
                "analytic_scope",
            ]
        ),
    )
    payload = waiver.as_dict()
    waiver.content_sha256 = payload["content_sha256"]
    assembly.parameter_records["structural_waiver"] = payload
    return waiver


@gated("physical_agent.hardware.structural.clear_structural_waiver")
def clear_structural_waiver(assembly: Assembly) -> None:
    assembly.parameter_records.pop("structural_waiver", None)


def _load_bearing_applicable(assembly: Assembly) -> bool:
    """True when the assembly has members the structural gate should judge."""

    if not assembly.instances:
        return False
    if assembly.parameter_records.get("structural_load"):
        return True
    if assembly.parameter_records.get("structural_fea"):
        return True
    # An explicit hashed waiver is itself something to examine — otherwise
    # fab_close stamps a waiver that never leaves the vacuous early-exit and
    # fab_ready still fails on vacuous_gate:structural_closed.
    if assembly.parameter_records.get("structural_waiver"):
        return True
    if assembly.free_standing:
        return True
    return any(
        str(getattr(item.part, "category", "") or "") in {"structure", "panel"}
        for item in assembly.instances
    )


def _fastener_diameter_m(part: Any) -> float | None:
    params = getattr(part, "parameters", {}) or {}
    for key in ("diameter_m", "shank_diameter_m", "major_diameter_m"):
        if params.get(key) is not None:
            return float(params[key])
    size = str(params.get("size") or "")
    # ISO coarse major diameters (m) for common metric fasteners.
    metric = {
        "M2": 0.002,
        "M2.5": 0.0025,
        "M3": 0.003,
        "M4": 0.004,
        "M5": 0.005,
        "M6": 0.006,
        "M8": 0.008,
        "M10": 0.010,
        "M12": 0.012,
    }
    if size in metric:
        return metric[size]
    return None


@gated("structural.check_fastener_shear")
def check_fastener_shear(
    assembly: Assembly,
    *,
    applied_load_kg: float,
) -> dict[str, Any]:
    """Estimated single-shear utilization on placed fasteners.

    Load is shared equally across fasteners — not a joint FEA. Missing
    diameter evidence yields ``missing`` rather than a silent pass.
    """

    fasteners = [
        item
        for item in assembly.instances
        if str(getattr(item.part, "category", "") or "") == "fastener"
    ]
    if not fasteners:
        return {
            "passed": True,
            "applicable": False,
            "capability_status": "missing",
            "detail": "no fasteners placed; shear unevaluated",
            "findings": [],
        }

    force_n = applied_load_kg * 9.81
    share = force_n / len(fasteners)
    findings: list[dict[str, Any]] = []
    missing = 0
    for item in fasteners:
        diameter = _fastener_diameter_m(item.part)
        if diameter is None or diameter <= 0:
            missing += 1
            findings.append(
                {
                    "instance_id": item.instance_id,
                    "passed": False,
                    "code": "fastener_diameter_missing",
                    "detail": "fastener diameter missing; shear unevaluated",
                    "capability_status": "missing",
                }
            )
            continue
        area = math.pi * (diameter / 2.0) ** 2
        stress = share / area if area > 0 else float("inf")
        material = str(item.part.material or "")
        allowable = SHEAR_ALLOWABLE_PA.get(material, DEFAULT_SHEAR_ALLOWABLE_PA)
        capacity = allowable / FASTENER_SHEAR_SAFETY
        passed = stress <= capacity + 1e-9
        findings.append(
            {
                "instance_id": item.instance_id,
                "passed": passed,
                "code": "fastener_shear",
                "diameter_m": diameter,
                "shear_stress_pa": round(stress, 1),
                "allowable_pa": capacity,
                "share_n": round(share, 4),
                "detail": (
                    f"single-shear {stress/1e6:.1f} MPa vs "
                    f"estimated allowable {capacity/1e6:.1f} MPa"
                ),
                "capability_status": "estimated",
            }
        )

    hard = [item for item in findings if not item["passed"]]
    status: CapabilityStatus = "estimated"
    if missing == len(fasteners):
        status = "missing"
    elif missing:
        status = "estimated"
    return {
        "passed": not hard,
        "applicable": True,
        "capability_status": status,
        "fastener_count": len(fasteners),
        "share_n": round(share, 4),
        "findings": findings,
        "fidelity": "estimated",
        "note": (
            "Equal load share, single shear, handbook-order allowables. "
            "Not a joint FEA or certified allowable."
        ),
    }


@gated("structural.evaluate_structural_honesty")
def evaluate_structural_honesty(
    assembly: Assembly,
    *,
    applied_load_kg: float | None = None,
) -> StructuralHonestyReport:
    """Run structural honesty checks; honor FEA attach or hashed waiver."""

    applicable = _load_bearing_applicable(assembly)
    if not applicable:
        report = StructuralHonestyReport(
            assembly_id=getattr(assembly, "id", "") or "",
            passed=True,
            applicable=False,
            capability_status="missing",
            findings=[
                StructuralFinding(
                    code="structural_vacuous",
                    passed=True,
                    detail=(
                        "no structure/panel members, free-standing flag, or "
                        "declared structural_load — gate vacuous"
                    ),
                )
            ],
            fidelity="estimated",
        )
        hashed = report.as_dict()
        report.artifact_sha256 = hashed["artifact_sha256"]
        return report

    if applied_load_kg is None:
        load_kg, load_status, load_source = resolve_applied_load_kg(assembly)
    else:
        load_kg, load_status, load_source = (
            float(applied_load_kg),
            "declared",
            "argument",
        )

    fea = assembly.parameter_records.get("structural_fea")
    fea_status = fea.get("status") if isinstance(fea, dict) else None
    if isinstance(fea, dict) and fea_status in {"external_fea", "estimated"}:
        # Hashed FEA / solver report must carry its own digest; never invent.
        fea_sha = fea.get("content_sha256") or fea.get("artifact_sha256")
        fea_passed = bool(fea.get("passed"))
        backend = str(fea.get("backend") or fea_status)
        if not fea_sha:
            report = StructuralHonestyReport(
                assembly_id=getattr(assembly, "id", "") or "",
                passed=False,
                applicable=True,
                capability_status="missing",
                applied_load_kg=load_kg,
                load_status=load_status,
                findings=[
                    StructuralFinding(
                        code="fea_hash_missing",
                        passed=False,
                        detail=(
                            f"structural_fea status={fea_status} but no "
                            "content_sha256/artifact_sha256"
                        ),
                        recovery_options=[
                            "attach a hashed FEA/solver report or remove "
                            "structural_fea"
                        ],
                    )
                ],
                causes=["fea_hash_missing:structural_fea"],
                recovery_options=[
                    "attach a hashed FEA/solver report or remove structural_fea"
                ],
            )
            hashed = report.as_dict()
            report.artifact_sha256 = hashed["artifact_sha256"]
            return report
        finding_code = (
            "external_fea" if fea_status == "external_fea" else "estimated_solver_fea"
        )
        capability: CapabilityStatus = (
            "external_fea" if fea_status == "external_fea" else "estimated"
        )
        findings = [
            StructuralFinding(
                code=finding_code,
                passed=fea_passed,
                subject="structural_fea",
                detail=str(
                    fea.get("detail")
                    or (
                        "external FEA attached"
                        if fea_status == "external_fea"
                        else f"estimated solver FEA ({backend})"
                    )
                ),
                measured={
                    "content_sha256": fea_sha,
                    "backend": backend,
                    "load_source": load_source,
                    "utilisation": fea.get("utilisation"),
                },
            )
        ]
        report = StructuralHonestyReport(
            assembly_id=getattr(assembly, "id", "") or "",
            passed=fea_passed,
            applicable=True,
            capability_status=capability,
            applied_load_kg=load_kg,
            load_status=load_status,
            findings=findings,
            causes=(
                []
                if fea_passed
                else [f"{finding_code}_failed:structural_fea"]
            ),
            deflection={"source": finding_code, "deferred": True},
            buckling={"source": finding_code, "deferred": True},
            fastener_shear={"source": finding_code, "deferred": True},
            fidelity=capability,
        )
        hashed = report.as_dict()
        report.artifact_sha256 = hashed["artifact_sha256"]
        assembly.parameter_records["structural_honesty"] = {
            "artifact_sha256": report.artifact_sha256,
            "passed": report.passed,
            "capability_status": report.capability_status,
        }
        return report

    deflection = check_deflection(assembly, applied_load_kg=load_kg)
    buckling = check_buckling(assembly, applied_load_kg=load_kg)
    shear = check_fastener_shear(assembly, applied_load_kg=load_kg)

    findings: list[StructuralFinding] = []
    for item in deflection.findings:
        findings.append(
            StructuralFinding(
                code="deflection",
                passed=item.passed,
                subject=item.instance_id,
                detail=(
                    f"deflection {item.deflection_m * 1000:.2f} mm vs "
                    f"limit {item.limit_m * 1000:.2f} mm "
                    f"(L/{int(round(item.span_m / item.limit_m)) if item.limit_m else 0})"
                ),
                measured={
                    "deflection_m": item.deflection_m,
                    "limit_m": item.limit_m,
                    "span_m": item.span_m,
                },
                recovery_options=(
                    []
                    if item.passed
                    else [
                        "shorten the span, deepen the section, or reduce "
                        "applied_load_kg / declare a hashed structural_waiver"
                    ]
                ),
            )
        )
    if not deflection.findings:
        findings.append(
            StructuralFinding(
                code="deflection_unevaluated",
                passed=True,
                detail="no horizontal structure/panel spans met the check threshold",
            )
        )

    for item in buckling.findings:
        findings.append(
            StructuralFinding(
                code="buckling",
                passed=item.passed,
                subject=item.instance_id,
                detail=(
                    f"utilization {item.utilization:.2f} "
                    f"(P={item.applied_load_n:.1f} N vs capacity "
                    f"{item.capacity_n:.1f} N)"
                ),
                measured={
                    "utilization": item.utilization,
                    "critical_load_n": item.critical_load_n,
                    "capacity_n": item.capacity_n,
                },
                recovery_options=(
                    []
                    if item.passed
                    else [
                        "shorten the upright, enlarge the section, or reduce "
                        "load / record a hashed structural_waiver"
                    ]
                ),
            )
        )
    if not buckling.findings:
        findings.append(
            StructuralFinding(
                code="buckling_unevaluated",
                passed=True,
                detail="no vertical structure members met the check threshold",
            )
        )

    for item in shear.get("findings") or []:
        findings.append(
            StructuralFinding(
                code=str(item.get("code") or "fastener_shear"),
                passed=bool(item.get("passed")),
                subject=str(item.get("instance_id") or ""),
                detail=str(item.get("detail") or ""),
                measured={
                    k: v
                    for k, v in item.items()
                    if k
                    not in {"detail", "passed", "code", "instance_id", "capability_status"}
                },
                recovery_options=(
                    []
                    if item.get("passed")
                    else [
                        "use a larger fastener, add fasteners, or reduce load / "
                        "record a hashed structural_waiver"
                    ]
                ),
            )
        )

    # Articulated / multi-DoF free-standing machines are mostly category=custom
    # links. Analytic deflection/buckling only judge structure/panel members, so
    # those findings stay unevaluated-pass. Require hashed FEA or an explicit
    # waiver — never a silent pass for limb graphs.
    articulated = bool(assembly.parameter_records.get("articulated_structure"))
    movable_count = sum(1 for mate in assembly.mates if mate.joint != "fixed")
    multi_limb_scope = bool(
        assembly.free_standing and (articulated or movable_count >= 2)
    )
    analytic_members = any(
        item.code in {"deflection", "buckling"} and bool(item.subject)
        for item in findings
    )
    if multi_limb_scope and not analytic_members:
        findings.append(
            StructuralFinding(
                code="analytic_scope_insufficient_for_articulated",
                passed=False,
                detail=(
                    "free-standing articulated / multi-DoF assembly has no "
                    "structure/panel members for analytic deflection/buckling; "
                    "attach hashed structural_fea or set_structural_waiver"
                ),
                recovery_options=[
                    "run_structural_fea backend=fea_solid (hashed estimated) "
                    "or set_structural_fea with external content_sha256",
                    "attach parameter_records['structural_fea'] with "
                    "status=external_fea|estimated and content_sha256",
                    "call set_structural_waiver with an explicit reason covering "
                    "analytic_scope / deflection / buckling",
                ],
            )
        )

    failing = [item for item in findings if not item.passed]
    waiver = get_structural_waiver(assembly)
    waived_codes = set(waiver.covers) if waiver is not None else set()

    def _is_waived(code: str) -> bool:
        if code in waived_codes:
            return True
        families = {
            "deflection": ("deflection",),
            "buckling": ("buckling",),
            "fastener_shear": ("fastener_shear", "fastener_diameter_missing"),
            "analytic_scope": (
                "analytic_scope_insufficient_for_articulated",
                "analytic_scope",
            ),
        }
        for cover in waived_codes:
            for family in families.get(cover, (cover,)):
                if code == family or code.startswith(family):
                    return True
        return False

    still_failing = [item for item in failing if not _is_waived(item.code)]
    from .mechanism_duty import disallow_structural_waiver

    refuse_waiver = disallow_structural_waiver(assembly)
    if refuse_waiver:
        still_failing = list(failing)
    if waiver is not None and failing and not still_failing and not refuse_waiver:
        capability: CapabilityStatus = "waived"
        passed = True
        causes: list[str] = []
    else:
        capability = "estimated"
        passed = not still_failing
        causes = [
            f"{item.code}:{item.subject or 'structure'}" for item in still_failing
        ]
        if refuse_waiver and waiver is not None and failing:
            causes = list(dict.fromkeys([*causes, "structural_waiver_disallowed"]))
            passed = False

    recovery = [
        opt
        for item in still_failing
        for opt in item.recovery_options
    ]
    report = StructuralHonestyReport(
        assembly_id=getattr(assembly, "id", "") or "",
        passed=passed,
        applicable=True,
        capability_status=capability,
        applied_load_kg=load_kg,
        load_status=load_status,
        findings=findings,
        causes=list(dict.fromkeys(causes)),
        recovery_options=list(dict.fromkeys(recovery)),
        deflection=deflection.as_dict(),
        buckling=buckling.as_dict(),
        fastener_shear=shear,
        waiver=waiver.as_dict() if waiver is not None else None,
        fidelity="estimated" if capability != "waived" else "waived",
    )
    # Stamp load provenance into deflection evidence bag via findings already.
    _ = load_source
    hashed = report.as_dict()
    report.artifact_sha256 = hashed["artifact_sha256"]
    assembly.parameter_records["structural_honesty"] = {
        "artifact_sha256": report.artifact_sha256,
        "passed": report.passed,
        "capability_status": report.capability_status,
        "applied_load_kg": report.applied_load_kg,
        "load_status": report.load_status,
        "causes": report.causes,
    }
    return report


__all__ = [
    "DEFAULT_APPLIED_LOAD_KG",
    "CapabilityStatus",
    "StructuralFinding",
    "StructuralHonestyReport",
    "StructuralWaiver",
    "check_fastener_shear",
    "clear_structural_waiver",
    "evaluate_structural_honesty",
    "get_structural_waiver",
    "resolve_applied_load_kg",
    "set_structural_load",
    "set_structural_waiver",
]
