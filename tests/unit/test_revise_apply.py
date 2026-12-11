"""Apply-capable closed-loop revise (diagnose → mutate → re-verify)."""

from __future__ import annotations

from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.requirements import (
    Requirement,
    check_requirements,
    get_requirements,
    set_requirements,
)
from physical_agent.hardware.revise_loop import apply_revise, plan_revise, set_mate_limits
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.traceability import diagnose_design


def _arm() -> EditSession:
    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    return session


def test_set_mate_limits_widens_travel() -> None:
    session = _arm()
    joints = [
        mate.child
        for mate in session.assembly.tree_mates()
        if mate.joint == "revolute"
    ]
    subject = joints[0]
    mate = next(m for m in session.assembly.mates if m.child == subject)
    before = float(mate.travel)
    lo, hi = float(mate.limits[0]), float(mate.limits[1])
    result = set_mate_limits(session.assembly, subject, (lo - 0.5, hi + 0.5))
    assert result["ok"] is True
    assert float(mate.travel) == before + 1.0
    assert float(mate.travel) > before


def test_apply_revise_closes_joint_travel_failure() -> None:
    session = _arm()
    joints = [
        mate.child
        for mate in session.assembly.tree_mates()
        if mate.joint == "revolute"
    ]
    subject = joints[0]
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
    plan = plan_revise(session.assembly, fast=True)
    assert plan["needs_revise"] is True
    assert any(step.get("auto_applicable") for step in plan["steps"])

    applied = apply_revise(session.assembly, fast=True)
    assert applied["closed"] is True
    assert applied["ok"] is True
    assert applied["actions"]
    assert applied["cycle"]["closed"] is True
    assert float(mate.travel) + 1e-9 >= span + 1.0

    after = diagnose_design(session.assembly, fast=True)
    assert after["ok"] is True
    assert after["graph_sha256"] != before["graph_sha256"]
    report = check_requirements(session.assembly, fast=True)
    assert report.passed is True


def test_apply_revise_does_not_weaken_requirements() -> None:
    session = _arm()
    joints = [
        mate.child
        for mate in session.assembly.tree_mates()
        if mate.joint == "revolute"
    ]
    subject = joints[0]
    mate = next(m for m in session.assembly.mates if m.child == subject)
    span = abs(float(mate.limits[1]) - float(mate.limits[0]))
    target = span + 0.5
    set_requirements(
        session.assembly,
        [
            Requirement(
                id="need_travel",
                kind="joint_travel_min",
                value=target,
                subject=subject,
            )
        ],
    )
    apply_revise(session.assembly, fast=True)
    reqs = get_requirements(session.assembly)
    assert abs(float(reqs[0].value) - target) < 1e-12


def test_apply_revise_skips_unambiguous_kinds() -> None:
    session = _arm()
    set_requirements(
        session.assembly,
        [Requirement(id="mass", kind="mass_max_kg", value=0.001)],
    )
    applied = apply_revise(session.assembly, fast=True)
    assert applied["ok"] is False
    assert applied["skipped"]
    assert any(
        item.get("requirement_kind") == "mass_max_kg" for item in applied["skipped"]
    )
    # Requirement value unchanged.
    reqs = get_requirements(session.assembly)
    assert float(reqs[0].value) == 0.001
