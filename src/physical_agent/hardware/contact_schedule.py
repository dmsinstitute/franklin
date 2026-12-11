"""Open-loop multi-contact motion schedule verifier (not WBC).

A schedule is a sequence of support phases: which bodies may contact the
floor, optional required contacts, and open-loop joint targets. Each phase is
held on the floating-base plant and judged with the shared motion-balance
oracle plus contact-set checks. No QP whole-body control, capture-point
stepping, or gait pattern generators.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .assembly import Assembly
from .articulated import simulate_motion
from .motion_balance import free_base_failure_evidence, judge_motion_balance


class ContactPhase(BaseModel):
    """One open-loop support / joint-target interval."""

    model_config = ConfigDict(extra="forbid")

    id: str = ""
    duration_s: float = 0.5
    joint_targets: dict[str, float] = Field(default_factory=dict)
    #: Bodies allowed to touch the floor during this phase.
    allowed_contact_bodies: list[str] = Field(default_factory=list)
    #: Bodies that must register at least one ground contact in the settle window.
    required_contact_bodies: list[str] = Field(default_factory=list)

    @field_validator("duration_s")
    @classmethod
    def _positive_duration(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("duration_s must be positive")
        return value


@gated("contact_schedule.run_contact_schedule")
def run_contact_schedule(
    assembly: Assembly,
    phases: list[ContactPhase] | list[dict[str, Any]],
    *,
    tip_tilt_deg: float = 35.0,
    samples: int = 2500,
    settle_fraction: float = 0.5,
) -> dict[str, Any]:
    """Execute open-loop phases on a free-standing assembly; return evidence."""

    if not assembly.free_standing:
        return {
            "ok": False,
            "passed": False,
            "evaluated": False,
            "adapter": "franklin.contact_schedule.v1",
            "fidelity": "estimated",
            "physical_validation": False,
            "detail": "contact schedule requires a free-standing assembly",
            "recovery_options": ["set free_standing=True before run_contact_schedule"],
            "phases": [],
        }

    parsed = [
        item if isinstance(item, ContactPhase) else ContactPhase.model_validate(item)
        for item in phases
    ]
    if not parsed:
        return {
            "ok": False,
            "passed": False,
            "evaluated": False,
            "adapter": "franklin.contact_schedule.v1",
            "fidelity": "estimated",
            "physical_validation": False,
            "detail": "schedule has no phases",
            "phases": [],
        }

    phase_reports: list[dict[str, Any]] = []
    for index, phase in enumerate(parsed):
        phase_id = phase.id or f"phase_{index}"
        simulation = simulate_motion(
            assembly,
            phase.joint_targets,
            duration_s=phase.duration_s,
            float_base=True,
            profile="hold",
            tip_tilt_deg=tip_tilt_deg,
            samples=samples,
        )
        balance = judge_motion_balance(
            simulation,
            tip_tilt_deg=tip_tilt_deg,
            settle_fraction=settle_fraction,
        )
        contact_check = _judge_phase_contacts(
            simulation,
            allowed=phase.allowed_contact_bodies,
            required=phase.required_contact_bodies,
            settle_fraction=settle_fraction,
        )
        evidence = free_base_failure_evidence(balance)
        phase_ok = bool(evidence.get("passed")) and bool(contact_check["passed"])
        causes = list(evidence.get("causes") or [])
        causes.extend(contact_check.get("causes") or [])
        recovery = list(evidence.get("recovery_options") or [])
        recovery.extend(contact_check.get("recovery_options") or [])
        phase_reports.append(
            {
                "id": phase_id,
                "ok": phase_ok,
                "passed": phase_ok,
                "duration_s": phase.duration_s,
                "joint_targets": dict(phase.joint_targets),
                "allowed_contact_bodies": list(phase.allowed_contact_bodies),
                "required_contact_bodies": list(phase.required_contact_bodies),
                "motion_balance": balance,
                "contact_check": contact_check,
                "failure_evidence": {
                    "passed": phase_ok,
                    "causes": causes,
                    "recovery_options": recovery,
                },
                "tracking_error": simulation.tracking_error,
                "tipped": simulation.tipped,
            }
        )

    passed = all(item["passed"] for item in phase_reports)
    return {
        "ok": passed,
        "passed": passed,
        "evaluated": True,
        "adapter": "franklin.contact_schedule.v1",
        "fidelity": "estimated",
        "physical_validation": False,
        "phase_count": len(phase_reports),
        "phases": phase_reports,
        "not_included": [
            "QP whole-body control",
            "capture-point / stepping",
            "gait pattern generators",
            "learned locomotion policies",
        ],
        "note": (
            "Open-loop joint holds with support-phase contact constraints and "
            "the shared ZMP/CoP balance oracle. Not a walking controller."
        ),
    }


@gated("contact_schedule.judge_contact_schedule")
def judge_contact_schedule(report: dict[str, Any]) -> dict[str, Any]:
    """Pass/fail from a ``run_contact_schedule`` report only."""

    if not report.get("evaluated"):
        return {
            "ok": False,
            "passed": False,
            "evaluated": False,
            "detail": report.get("detail") or "schedule was not evaluated",
            "failure_evidence": {
                "passed": False,
                "causes": ["not_evaluated"],
                "recovery_options": report.get("recovery_options") or [],
            },
            "fidelity": "estimated",
            "physical_validation": False,
        }
    phases = list(report.get("phases") or [])
    causes: list[str] = []
    recovery: list[str] = []
    for phase in phases:
        if phase.get("passed"):
            continue
        evidence = phase.get("failure_evidence") or {}
        for cause in evidence.get("causes") or ["phase_failed"]:
            causes.append(f"{phase.get('id')}:{cause}")
        recovery.extend(evidence.get("recovery_options") or [])
    passed = bool(report.get("passed")) and not causes
    return {
        "ok": passed,
        "passed": passed,
        "evaluated": True,
        "phase_count": len(phases),
        "failure_evidence": {
            "passed": passed,
            "causes": causes,
            "recovery_options": list(dict.fromkeys(recovery)),
        },
        "fidelity": "estimated",
        "physical_validation": False,
        "adapter": "franklin.contact_schedule.judge.v1",
    }


def _judge_phase_contacts(
    simulation: Any,
    *,
    allowed: list[str],
    required: list[str],
    settle_fraction: float,
) -> dict[str, Any]:
    trajectory = simulation.trajectory
    frames = list(trajectory.frames) if trajectory is not None else []
    if frames and 0.0 < settle_fraction < 1.0:
        start = int(math.floor(len(frames) * (1.0 - settle_fraction)))
        judged = frames[start:]
    else:
        judged = frames

    seen: set[str] = set()
    forbidden_hits: list[str] = []
    allowed_set = set(allowed)
    for frame in judged:
        for contact in frame.ground_contacts or []:
            body = contact.body_a
            if body in {"floor", "world", ""}:
                body = contact.body_b
            if body in {"floor", "world", ""}:
                continue
            seen.add(body)
            if allowed_set and body not in allowed_set:
                forbidden_hits.append(body)

    missing_required = [name for name in required if name not in seen]
    causes: list[str] = []
    recovery: list[str] = []
    if forbidden_hits:
        causes.append("disallowed_ground_contact")
        recovery.append(
            "restrict allowed_contact_bodies or change joint targets for this phase"
        )
    if missing_required:
        causes.append("required_contact_missing")
        recovery.append(
            "ensure required bodies remain in floor contact during the settle window"
        )
    return {
        "passed": not causes,
        "contacted_bodies": sorted(seen),
        "forbidden_hits": sorted(set(forbidden_hits)),
        "missing_required": missing_required,
        "causes": causes,
        "recovery_options": recovery,
        "fidelity": "estimated",
    }


__all__ = [
    "ContactPhase",
    "judge_contact_schedule",
    "run_contact_schedule",
]
