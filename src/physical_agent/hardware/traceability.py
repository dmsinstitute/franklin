"""Requirement ↔ subject ↔ evidence traceability.

Turns parallel bags (requirements, evidence ledger, fab gates) into explicit
trace rows an agent can follow when a check fails. Never invents a ``satisfies``
edge: only recorded when a verifier actually passed.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

from .assembly import Assembly
from .evidence import list_evidence
from .requirements import get_requirements


#: Kind → recovery hints (morphology-neutral). Templates only — not auto-fixes.
RECOVERY_BY_KIND: dict[str, list[str]] = {
    "joint_travel_min": [
        "apply_revise or set_mate_limits to widen travel on the subject joint",
        "widen prismatic/revolute mate limits on the subject joint",
        "lengthen the driven stroke mechanically, then re-check",
    ],
    "reach_span_min_m": [
        "apply_revise widens the nearest prismatic ancestor (revolute-only stays plan-only)",
        "lengthen links or add prismatic travel, then re-check",
    ],
    "link_length_min_m": [
        "apply_revise raises a free length_m / driving parameter on the subject",
        "do not overwrite expression-driven lengths; change the driving parameter",
    ],
    "no_interference": [
        "remate or offset fouling instances",
        "reduce envelope of colliding parts",
    ],
    "mass_max_kg": [
        "replace heavy catalogue parts with lighter designations",
        "remove non-structural instances",
    ],
    "motion_clearance": [
        "increase clearance or shorten travel",
        "check_motion and clear mid-travel fouls",
    ],
    "power_budget": [
        "enlarge supply capacity_a or reduce load current_a",
        "evaluate_electronics / check_electrical",
    ],
    "every_actuator_driven": [
        "declare_drive for undriven joints",
        "package_all_movable_joints or add_motor_drive",
    ],
    "harness_rom_ok": [
        "check_harness_through_motion; lengthen harness or relocate exits",
    ],
    "joint_service_ok": [
        "check_joint_service; declare cable_exit / service envelopes",
    ],
    "support_cycle_holds": [
        "set_support_cycle_contract or improve support margin",
    ],
    "continuous_margin_min": [
        "attach continuous_torque evidence (not stall/holding/peak)",
        "project_drive_continuous_evidence when drives declare continuous",
    ],
    "dof_count_min": [
        "add prismatic/revolute mates until DOF meets the contract",
    ],
    "grasp_dof_min": [
        "author finger/digit chains (architecture_intent or articulated_structure)",
        "do not treat a 1-DoF serial arm as a dextrous hand",
    ],
    "fingertip_force_min_n": [
        "attach end_effector_program fingertip_force_evidence or grasp-screen forces",
        "do not invent fingertip force from motor holding torque",
    ],
}


@gated("traceability.build_traceability")
def build_traceability(
    assembly: Assembly,
    *,
    requirement_report: dict[str, Any] | None = None,
    graph_nodes: list[Any] | None = None,
    graph_edges: list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Rows linking requirements and evidence to subjects and statuses."""

    del graph_nodes, graph_edges  # reserved for future graph-aware filters
    rows: list[dict[str, Any]] = []
    results_by_id: dict[str, dict[str, Any]] = {}
    if requirement_report and isinstance(requirement_report.get("results"), list):
        for row in requirement_report["results"]:
            if isinstance(row, dict) and row.get("id"):
                results_by_id[str(row["id"])] = row

    for req in get_requirements(assembly):
        result = results_by_id.get(req.id)
        if result is None:
            status = "declared"
            passed = None
            evaluated = None
        elif not result.get("evaluated", True):
            status = "unevaluated"
            passed = False
            evaluated = False
        else:
            passed = bool(result.get("passed"))
            evaluated = True
            status = "pass" if passed else "fail"
        recovery = list(RECOVERY_BY_KIND.get(req.kind, []))
        if status == "fail" and not recovery:
            recovery = [
                "read the measured vs target detail, revise the design "
                "(not the requirement), then re-check"
            ]
        rows.append(
            {
                "kind": "requirement",
                "id": req.id,
                "requirement_kind": req.kind,
                "subject": req.subject,
                "status": status,
                "passed": passed,
                "evaluated": evaluated,
                "measured": None if result is None else result.get("measured"),
                "target": req.value if result is None else result.get("target"),
                "detail": "" if result is None else (result.get("detail") or ""),
                "evidence_ids": [],
                "recovery_options": recovery if status in {"fail", "unevaluated"} else [],
                "physical_validation": False,
            }
        )

    evidence = list_evidence(assembly)
    for item in evidence:
        rows.append(
            {
                "kind": "evidence",
                "id": item.id,
                "evidence_kind": item.kind,
                "subject": item.subject,
                "status": item.status,
                "gates": list(item.gates),
                "content_sha256": item.content_sha256,
                "fidelity": item.fidelity or item.status,
                "physical_validation": False,
            }
        )

    # Author-declared requirement↔evidence links (never invented).
    declared = assembly.parameter_records.get("requirement_evidence_links")
    if isinstance(declared, list):
        for link in declared:
            if not isinstance(link, dict):
                continue
            rid = str(link.get("requirement_id") or "")
            eid = str(link.get("evidence_id") or "")
            if not rid or not eid:
                continue
            rows.append(
                {
                    "kind": "link",
                    "id": f"{rid}->{eid}",
                    "requirement_id": rid,
                    "evidence_id": eid,
                    "status": str(link.get("status") or "declared"),
                    "note": str(link.get("note") or ""),
                    "physical_validation": False,
                }
            )
            for row in rows:
                if row.get("kind") == "requirement" and row.get("id") == rid:
                    row.setdefault("evidence_ids", []).append(eid)

    return rows


@gated("physical_agent.hardware.traceability.link_requirement_evidence")
def link_requirement_evidence(
    assembly: Assembly,
    requirement_id: str,
    evidence_id: str,
    *,
    note: str = "",
    status: str = "declared",
) -> dict[str, Any]:
    """Declare that an evidence record supports a requirement (author link).

    Does not assert the requirement passed — verifiers still decide.
    """

    req_ids = {item.id for item in get_requirements(assembly)}
    if requirement_id not in req_ids:
        raise ValueError(f"unknown requirement {requirement_id!r}")
    ev_ids = {item.id for item in list_evidence(assembly)}
    if evidence_id not in ev_ids:
        raise ValueError(
            f"unknown evidence {evidence_id!r}; attach_evidence first "
            "(do not invent evidence ids)"
        )
    links = [
        dict(item)
        for item in (assembly.parameter_records.get("requirement_evidence_links") or [])
        if isinstance(item, dict)
    ]
    links = [
        item
        for item in links
        if not (
            item.get("requirement_id") == requirement_id
            and item.get("evidence_id") == evidence_id
        )
    ]
    record = {
        "requirement_id": requirement_id,
        "evidence_id": evidence_id,
        "status": status,
        "note": note.strip(),
    }
    links.append(record)
    assembly.parameter_records["requirement_evidence_links"] = links
    return record


@gated("physical_agent.hardware.traceability.diagnose_design")
def diagnose_design(
    assembly: Assembly,
    *,
    fast: bool = True,
    run_requirements: bool = True,
) -> dict[str, Any]:
    """Fail-and-fix diagnosis: open requirement failures + recovery options."""

    from .system_graph import build_system_graph

    report_dict: dict[str, Any] | None = None
    if run_requirements:
        from .requirements import check_requirements

        report_dict = check_requirements(assembly, fast=fast).as_dict()

    graph = build_system_graph(
        assembly,
        include_requirements=True,
        include_evidence=True,
        include_adapters=True,
        requirement_report=report_dict,
    )
    failures = list(graph.open_failures)
    remedies: list[str] = []
    for row in failures:
        remedies.extend(row.get("recovery_options") or [])
    # Dedupe remedies preserving order.
    seen: set[str] = set()
    unique_remedies = []
    for item in remedies:
        if item not in seen:
            seen.add(item)
            unique_remedies.append(item)

    payload = {
        "schema": "franklin.design_diagnosis.v1",
        "assembly_id": assembly.id,
        "ok": not failures and (report_dict is None or bool(report_dict.get("passed"))),
        "requirement_report": {
            "passed": None if report_dict is None else report_dict.get("passed"),
            "failed_count": None if report_dict is None else report_dict.get("failed_count"),
            "unevaluated_count": (
                None if report_dict is None else report_dict.get("unevaluated_count")
            ),
        },
        "open_failures": failures,
        "recovery_options": unique_remedies,
        "graph_sha256": graph.artifact_sha256,
        "trace_count": len(graph.traces),
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Diagnosis only. Revise the design (limits, parts, mates, evidence), "
            "never weaken the requirement to pass. Verifiers decide."
        ),
    }
    assembly.parameter_records["design_diagnosis"] = {
        "ok": payload["ok"],
        "graph_sha256": payload["graph_sha256"],
        "open_failure_ids": [row.get("id") for row in failures],
    }
    return payload


__all__ = [
    "RECOVERY_BY_KIND",
    "build_traceability",
    "diagnose_design",
    "link_requirement_evidence",
]
