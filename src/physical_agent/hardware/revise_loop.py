"""Closed-loop revise planning and safe apply from verifier failures.

Agents propose design changes; verifiers decide. This module turns
``diagnose_design`` into an ordered revise plan, applies unambiguous
mutators (e.g. widen joint travel), re-verifies, and records cycle hashes.
It does **not** auto-weaken requirements or invent geometry.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

from .assembly import Assembly
from .revise_mutators import SAFE_REVISE_KINDS, apply_safe_step, set_mate_limits
from .traceability import diagnose_design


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


@gated("revise_loop.plan_revise")
def plan_revise(
    assembly: Assembly,
    *,
    fast: bool = True,
) -> dict[str, Any]:
    """Build an ordered revise plan from open requirement failures."""

    diagnosis = diagnose_design(assembly, fast=fast, run_requirements=True)
    steps: list[dict[str, Any]] = []
    for index, failure in enumerate(diagnosis.get("open_failures") or [], start=1):
        kind = failure.get("requirement_kind")
        applicable = kind in SAFE_REVISE_KINDS
        steps.append(
            {
                "index": index,
                "failure_id": failure.get("id"),
                "requirement_kind": kind,
                "subject": failure.get("subject"),
                "status": failure.get("status"),
                "measured": failure.get("measured"),
                "target": failure.get("target"),
                "detail": failure.get("detail"),
                "actions": list(failure.get("recovery_options") or []),
                "auto_applicable": applicable,
                "rule": "revise the design; do not weaken this requirement",
            }
        )
    payload = {
        "schema": "franklin.revise_plan.v1",
        "assembly_id": assembly.id,
        "ok": bool(diagnosis.get("ok")),
        "needs_revise": not bool(diagnosis.get("ok")),
        "diagnosis_ok": bool(diagnosis.get("ok")),
        "graph_sha256": diagnosis.get("graph_sha256"),
        "steps": steps,
        "recovery_options": list(diagnosis.get("recovery_options") or []),
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Plan from diagnose_design. Prefer apply_revise for unambiguous "
            "joint_travel_min / reach_span_min_m / link_length_min_m edits; "
            "otherwise edit via design tools, then re-diagnose. Saying the "
            "design meets the contract does not make it so."
        ),
    }
    payload["artifact_sha256"] = _sha256(
        {k: v for k, v in payload.items() if k != "artifact_sha256"}
    )
    assembly.parameter_records["revise_plan"] = {
        "artifact_sha256": payload["artifact_sha256"],
        "needs_revise": payload["needs_revise"],
        "step_count": len(steps),
    }
    return payload


@gated("revise_loop.record_revise_cycle")
def record_revise_cycle(
    assembly: Assembly,
    *,
    before_graph_sha256: str,
    after_graph_sha256: str,
    before_ok: bool,
    after_ok: bool,
    actions_taken: list[str] | None = None,
    note: str = "",
) -> dict[str, Any]:
    """Append one fail→revise→recheck cycle to the assembly transcript bag."""

    cycles = [
        dict(item)
        for item in (assembly.parameter_records.get("revise_cycles") or [])
        if isinstance(item, dict)
    ]
    record = {
        "index": len(cycles) + 1,
        "before_graph_sha256": before_graph_sha256,
        "after_graph_sha256": after_graph_sha256,
        "before_ok": bool(before_ok),
        "after_ok": bool(after_ok),
        "graph_changed": before_graph_sha256 != after_graph_sha256,
        "actions_taken": list(actions_taken or []),
        "note": note.strip(),
        "physical_validation": False,
    }
    record["artifact_sha256"] = _sha256(record)
    cycles.append(record)
    assembly.parameter_records["revise_cycles"] = cycles
    return {
        "ok": True,
        "cycle": record,
        "cycle_count": len(cycles),
        "closed": bool(after_ok) and not bool(before_ok),
    }


@gated("revise_loop.apply_revise")
def apply_revise(
    assembly: Assembly,
    *,
    fast: bool = True,
    kinds: list[str] | None = None,
    record_cycle: bool = True,
    editor: Any | None = None,
) -> dict[str, Any]:
    """Diagnose → apply safe mutators → re-diagnose → hash the cycle.

    Auto-applies ``joint_travel_min``, ``reach_span_min_m`` (prismatic
    ancestors only), and ``link_length_min_m`` (free ``length_m`` / free
    driving parameter). Other kinds stay plan-only.
    Never weakens requirements. ``fast=True`` avoids extra MuJoCo work.
    """

    allowed = set(kinds if kinds is not None else SAFE_REVISE_KINDS)
    before = diagnose_design(assembly, fast=fast, run_requirements=True)
    plan = plan_revise(assembly, fast=fast)
    actions: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    if not before.get("ok"):
        for step in plan.get("steps") or []:
            kind = str(step.get("requirement_kind") or "")
            if kind not in allowed:
                skipped.append(
                    {
                        "requirement_kind": kind,
                        "detail": "kind not in apply_revise allowlist",
                        "actions": list(step.get("actions") or []),
                    }
                )
                continue
            result = apply_safe_step(assembly, step, editor=editor)
            if result is None:
                skipped.append(
                    {
                        "requirement_kind": kind,
                        "detail": "no unambiguous mutator for this kind",
                        "actions": list(step.get("actions") or []),
                    }
                )
            elif result.get("skipped") and not result.get("ok", True):
                skipped.append(result)
            else:
                actions.append(result)

    after = diagnose_design(assembly, fast=fast, run_requirements=True)
    action_labels = [
        f"{item.get('action')}:{item.get('child')}"
        for item in actions
        if item.get("ok")
    ]
    cycle = None
    if record_cycle:
        cycle = record_revise_cycle(
            assembly,
            before_graph_sha256=str(before.get("graph_sha256") or ""),
            after_graph_sha256=str(after.get("graph_sha256") or ""),
            before_ok=bool(before.get("ok")),
            after_ok=bool(after.get("ok")),
            actions_taken=action_labels,
            note="apply_revise",
        )

    payload = {
        "schema": "franklin.revise_apply.v1",
        "assembly_id": assembly.id,
        "ok": bool(after.get("ok")),
        "closed": bool(after.get("ok")) and not bool(before.get("ok")),
        "before_ok": bool(before.get("ok")),
        "after_ok": bool(after.get("ok")),
        "before_graph_sha256": before.get("graph_sha256"),
        "after_graph_sha256": after.get("graph_sha256"),
        "plan": plan,
        "actions": actions,
        "skipped": skipped,
        "cycle": cycle,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Applied only unambiguous mutators "
            f"({', '.join(SAFE_REVISE_KINDS)}). Requirements were not "
            "weakened. Re-check decides pass/fail."
        ),
    }
    payload["artifact_sha256"] = _sha256(
        {k: v for k, v in payload.items() if k != "artifact_sha256"}
    )
    assembly.parameter_records["revise_apply"] = {
        "artifact_sha256": payload["artifact_sha256"],
        "ok": payload["ok"],
        "closed": payload["closed"],
        "action_count": len(actions),
    }
    return payload


__all__ = [
    "apply_revise",
    "plan_revise",
    "record_revise_cycle",
    "set_mate_limits",
]
