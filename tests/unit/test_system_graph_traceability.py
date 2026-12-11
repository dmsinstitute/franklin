"""Typed system graph, traceability, adapter registry, closed-loop revise."""

from __future__ import annotations

from physical_agent.adapters.registry import (
    adapter_registry_report,
    list_adapter_capabilities,
)
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.evidence import EvidenceRecord, attach_evidence
from physical_agent.hardware.proposal_apply import system_graph as cockpit_graph
from physical_agent.hardware.requirements import (
    Requirement,
    check_requirements,
    set_requirements,
)
from physical_agent.hardware.revise_loop import plan_revise, record_revise_cycle
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.system_graph import build_system_graph
from physical_agent.hardware.traceability import (
    diagnose_design,
    link_requirement_evidence,
)


def _arm() -> EditSession:
    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    return session


def test_cockpit_system_graph_still_compatible() -> None:
    assembly = _arm().assembly
    cockpit = cockpit_graph(assembly)
    assert cockpit["ok"] is True
    assert cockpit["counts"]["nodes"] == len(assembly.instances)
    assert "graph" in cockpit
    assert cockpit["graph"]["schema_id"] == "franklin.physical_system_graph.v1"
    assert cockpit["graph"]["artifact_sha256"]


def test_system_graph_includes_requirements_and_satisfies() -> None:
    session = _arm()
    joints = [
        mate.child
        for mate in session.assembly.tree_mates()
        if mate.joint != "fixed"
    ]
    subject = joints[0]
    set_requirements(
        session.assembly,
        [
            Requirement(
                id="travel",
                kind="joint_travel_min",
                value=0.001,
                subject=subject,
            )
        ],
    )
    report = check_requirements(session.assembly, fast=True).as_dict()
    graph = build_system_graph(session.assembly, requirement_report=report)
    req_nodes = [n for n in graph.nodes if n.kind == "requirement"]
    assert len(req_nodes) == 1
    assert req_nodes[0].status in {"pass", "fail"}
    if report["passed"]:
        assert any(e.kind == "satisfies" for e in graph.edges)
    assert any(e.kind == "constrains" for e in graph.edges)
    assert any(n.kind == "adapter" for n in graph.nodes)


def test_diagnose_and_plan_revise_closed_loop() -> None:
    session = _arm()
    joints = [
        mate.child
        for mate in session.assembly.tree_mates()
        if mate.joint == "revolute"
    ]
    subject = joints[0]
    # Demand more travel than the joint currently has.
    mate = next(m for m in session.assembly.mates if m.child == subject)
    span = abs(float(mate.limits[1]) - float(mate.limits[0]))
    set_requirements(
        session.assembly,
        [
            Requirement(
                id="need_travel",
                kind="joint_travel_min",
                value=span + 1.0,
                subject=subject,
            )
        ],
    )
    before = diagnose_design(session.assembly, fast=True)
    assert before["ok"] is False
    assert before["open_failures"]
    assert before["recovery_options"]
    plan = plan_revise(session.assembly, fast=True)
    assert plan["needs_revise"] is True
    assert plan["steps"]
    before_sha = before["graph_sha256"]

    # Agent-style revise: widen limits (do not weaken the requirement).
    lo, hi = float(mate.limits[0]), float(mate.limits[1])
    mate.limits = (lo - 1.0, hi + 1.0)

    after = diagnose_design(session.assembly, fast=True)
    assert after["ok"] is True
    assert after["graph_sha256"] != before_sha
    cycle = record_revise_cycle(
        session.assembly,
        before_graph_sha256=before_sha,
        after_graph_sha256=after["graph_sha256"],
        before_ok=False,
        after_ok=True,
        actions_taken=["widen mate limits"],
        note="closed-loop fixture",
    )
    assert cycle["closed"] is True
    graph = build_system_graph(
        session.assembly,
        requirement_report=check_requirements(session.assembly, fast=True).as_dict(),
    )
    assert any(e.kind == "satisfies" for e in graph.edges)


def test_link_requirement_evidence_refuses_unknown() -> None:
    session = _arm()
    set_requirements(
        session.assembly,
        [Requirement(id="mass", kind="mass_max_kg", value=1000.0)],
    )
    try:
        link_requirement_evidence(session.assembly, "mass", "nope")
        raise AssertionError("expected ValueError")
    except ValueError as exc:
        assert "unknown evidence" in str(exc)

    attach_evidence(
        session.assembly,
        EvidenceRecord(
            id="mass_note",
            kind="duty_schedule",
            status="declared",
            subject="assembly",
            note="placeholder link target",
        ),
    )
    link = link_requirement_evidence(
        session.assembly, "mass", "mass_note", note="declared support"
    )
    assert link["requirement_id"] == "mass"


def test_adapter_registry_names_open_stack_gaps() -> None:
    report = adapter_registry_report()
    assert report["count"] >= 10
    assert report["physical_validation"] is False
    missing = list_adapter_capabilities(status="missing")
    foundations = {item["foundation"] for item in missing}
    assert "OpenFOAM" in foundations
    assert "KiCad" in foundations
    assert "OpenMDAO" in foundations
    wired = list_adapter_capabilities(status="wired")
    assert any(item["id"] == "franklin_system_graph" for item in wired)
    # Registry refuses claiming validation.
    from physical_agent.adapters.registry import register_adapter_capability
    import pytest

    with pytest.raises(ValueError, match="physical_validation"):
        register_adapter_capability(
            {
                "id": "bogus_validated",
                "name": "bogus",
                "layer": "fluids",
                "capability": "cfd",
                "foundation": "none",
                "status": "missing",
                "physical_validation": True,
            }
        )
