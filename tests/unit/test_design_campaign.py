"""Design-campaign agent harness: goals, stages, budgets, checkpoints."""

from __future__ import annotations

from pathlib import Path

import pytest

from physical_agent.adapters.registry import get_adapter_capability
from physical_agent.hardware.design_campaign import (
    GoalContract,
    GoalPredicate,
    list_design_goals,
    list_design_playbooks,
    load_campaign_checkpoint,
    resume_design_campaign,
    run_design_campaign,
    stroke_revise_playbook,
)
from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.hardware.requirements import Requirement, get_requirements
from physical_agent.hardware.revise_mutators import set_mate_limits


def test_builtin_goals_and_playbook_listed() -> None:
    goals = {item["id"]: item for item in list_design_goals()}
    assert "stroke_revise_robot_arm" in goals
    assert "aerial_quadcopter_provisional" in goals
    assert "engineering_cited_design" in goals
    assert goals["stroke_revise_robot_arm"]["physical_validation"] is False
    assert goals["aerial_quadcopter_provisional"]["builder"] == "aerial_multirotor"
    assert goals["engineering_cited_design"]["builder"] == "engineering_guidelines"
    books = {item["id"]: item for item in list_design_playbooks()}
    assert "stroke_revise_v1" in books
    assert "aerial_multirotor_v1" in books
    assert "engineering_guidelines_v1" in books
    book = stroke_revise_playbook()
    assert book.id == "stroke_revise_v1"
    assert any(stage.name == "safe_revise" for stage in book.stages)
    cap = get_adapter_capability("design_campaign_harness")
    assert cap is not None
    assert cap.status == "wired"
    assert cap.physical_validation is False


def test_stroke_revise_robot_arm_campaign_passes(tmp_path: Path) -> None:
    report = run_design_campaign(
        goal_id="stroke_revise_robot_arm",
        workspace=tmp_path,
        save_transcript=True,
        write_checkpoint=True,
        seed=7,
    )
    assert report["status"] == "passed"
    assert report["ok"] is True
    assert report["revise_cycles"] >= 1
    assert report["physical_validation"] is False
    assert report["artifact_sha256"]
    assert report["checkpoint_path"]
    assert Path(report["checkpoint_path"]).is_file()
    assert report["transcript_path"]
    assert Path(report["transcript_path"]).is_file()
    events = [item["kind"] for item in report["events"]]
    assert "declare_contract" in events
    assert "apply_revise" in events
    assert "verify" in events
    checkpoint = load_campaign_checkpoint(report["checkpoint_path"])
    assert checkpoint.status == "passed"
    assert checkpoint.artifact_sha256


def test_campaign_does_not_weaken_requirements(tmp_path: Path) -> None:
    registry = DesignSessionRegistry(tmp_path)
    session = registry.create_from_sample("robot-arm")
    mate = next(m for m in session.assembly.mates if m.joint == "revolute")
    target = float(mate.travel) + 1.0
    report = run_design_campaign(
        contract=GoalContract(
            id="explicit_stroke",
            name="explicit",
            sample="robot-arm",
            requirements=[
                Requirement(
                    id="need",
                    kind="joint_travel_min",
                    value=target,
                    subject=mate.child,
                ).as_dict()
            ],
            success_predicates=[
                GoalPredicate(id="diag", verifier="diagnose_design"),
                GoalPredicate(
                    id="reqs", verifier="check_requirements", path="passed"
                ),
            ],
            include_motion=False,
            max_revise_cycles=2,
        ),
        workspace=tmp_path,
        registry=registry,
        session=session,
        save_transcript=False,
    )
    assert report["status"] == "passed"
    reqs = get_requirements(session.assembly)
    assert abs(float(reqs[0].value) - target) < 1e-12


def test_campaign_blocks_on_plan_only_failure(tmp_path: Path) -> None:
    report = run_design_campaign(
        contract=GoalContract(
            id="impossible_mass",
            name="mass only",
            sample="robot-arm",
            requirements=[
                Requirement(id="mass", kind="mass_max_kg", value=0.001).as_dict()
            ],
            success_predicates=[
                GoalPredicate(id="diag", verifier="diagnose_design"),
            ],
            include_motion=False,
            max_revise_cycles=2,
        ),
        workspace=tmp_path,
        save_transcript=False,
    )
    assert report["status"] == "blocked"
    assert report["ok"] is False
    assert report["next_actions"]
    assert any("plan-only" in item or "mass" in item for item in report["next_actions"])
    assert report["checkpoint_path"]


def test_resume_after_manual_fix(tmp_path: Path) -> None:
    registry = DesignSessionRegistry(tmp_path)
    session = registry.create_from_sample("robot-arm")
    mate = next(m for m in session.assembly.mates if m.joint == "revolute")
    # First pass: demand travel but zero revise budget → budget_exhausted or
    # leave failing; use max 0 so auto-revise cannot run.
    first = run_design_campaign(
        contract=GoalContract(
            id="resume_demo",
            name="resume demo",
            sample="robot-arm",
            stroke_subject=mate.child,
            stroke_delta=0.5,
            success_predicates=[
                GoalPredicate(id="diag", verifier="diagnose_design"),
                GoalPredicate(
                    id="reqs", verifier="check_requirements", path="passed"
                ),
            ],
            include_motion=False,
            max_revise_cycles=0,
        ),
        workspace=tmp_path,
        registry=registry,
        session=session,
        save_transcript=False,
    )
    assert first["status"] in {"budget_exhausted", "failed", "blocked"}
    assert first["checkpoint_path"]

    # Agent-style edit: widen limits without touching the requirement.
    target = float(get_requirements(session.assembly)[0].value)
    lo, hi = float(mate.limits[0]), float(mate.limits[1])
    deficit = target - float(mate.travel)
    set_mate_limits(session.assembly, mate.child, (lo - deficit / 2, hi + deficit / 2))

    resumed = resume_design_campaign(
        first["checkpoint_path"],
        workspace=tmp_path,
        registry=registry,
        session=session,
        save_transcript=False,
    )
    assert resumed["status"] == "passed"
    assert resumed["prior_campaign_id"] == first["campaign_id"]


def test_aerial_quadcopter_campaign_saves_document(tmp_path: Path) -> None:
    report = run_design_campaign(
        goal_id="aerial_quadcopter_provisional",
        workspace=tmp_path,
        save_transcript=True,
        write_checkpoint=True,
        seed=42,
    )
    # The campaign's finish line is fab_ready now, not "sized and verified".
    # Everything up to that still has to pass, and the design must reach the
    # close-out stage and say precisely what stops it being buildable — a
    # `False` with reasons rather than a success declared upstream of the
    # question.
    results = {row["id"]: row["passed"] for row in report["goal_results"]["results"]}
    for predicate in (
        "aerial_ok", "electrical_ok", "interference_ok",
        "diagnosis_ok", "requirements_passed", "citations_ok",
    ):
        assert results[predicate], f"{predicate} regressed"

    assert report["physical_validation"] is False
    assert (report.get("aerial") or {}).get("avionics_complete") is True
    assert (report.get("aerial") or {}).get("selection", {}).get("flight_controller")
    assert (report.get("citations") or {}).get("ok") is True

    close_out = next(
        (item for item in report["events"] if item.get("kind") == "close_out"), None
    )
    assert close_out is not None, "campaign never reached close-out"
    # The build-out steps the gates ask for actually ran.
    for step in ("seed_citations", "supply", "harness", "traveler"):
        assert close_out[step]["ok"], f"close-out step {step} failed"

    # fab_ready is not reached yet, and the campaign names what blocks it
    # rather than reporting a bare failure. Tighten this to `is True` when the
    # remaining gates are closed.
    assert results["fab_ready"] is False
    blocking = set(close_out["blocking_gates"])
    assert blocking, "fab_ready failed without naming a blocking gate"
    assert blocking <= {
        "interfaces_closed", "exports_present", "harness_closed",
        "power_closed", "supply_closed", "dfm_closed",
    }, f"unexpected blocking gate: {blocking}"
    # These were closed by the aerial gate-closer and must not regress.
    assert "process_complete" not in blocking
    events = [item["kind"] for item in report["events"]]
    assert "size_and_build" in events
    assert "close_out" in events
    assert "citation_gate" in events
    # No `persist_design`: the campaign only saves a document when it passes,
    # and it no longer passes at the sizing line. That is worth revisiting —
    # a revise loop needs the artifact of the run it is revising — but it is a
    # behaviour change rather than a test fix, so it is recorded here and not
    # smuggled in.
    assert "persist_design" not in events
