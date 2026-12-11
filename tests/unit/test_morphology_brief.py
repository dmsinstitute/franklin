"""MorphologyBrief / CapabilityBrief: branched hand+arm from prose."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.architecture_synthesis import synthesize_functional_morphology
from physical_agent.hardware.autonomous_designer import (
    AutonomousDesignBrief,
    _arm_with_hand_codesign_source,
    _mechanism_codesign_source,
    _project_codesign,
    _wants_arm_with_hand,
    seed_fel_design,
)
from physical_agent.hardware.codesign import compile_codesign
from physical_agent.hardware.morphology_brief import (
    arm_with_hand_architecture_intent,
    capability_gate_passed,
    parse_capability_brief,
    parse_morphology_brief,
    stamp_capability_requirements,
    wants_arm_with_hand,
)
from physical_agent.hardware.requirements import (
    Requirement,
    check_requirements,
    set_requirements,
)
from physical_agent.hardware.assembly import Assembly, Instance
from physical_agent.hardware.catalogue import CatalogPart
from physical_agent.hardware.solids import Solid, Transform


def test_wants_arm_with_hand_parses_dextrous_brief() -> None:
    assert wants_arm_with_hand("dextrous robot hand with arm")
    assert wants_arm_with_hand("a dexterous five-finger hand on a manipulator arm")
    assert not wants_arm_with_hand("1 DoF revolute arm")
    assert not wants_arm_with_hand("linear gantry axis")


def test_parse_morphology_brief_branched_hand() -> None:
    morph = parse_morphology_brief("dextrous robot hand with arm")
    assert morph.has_hand
    assert morph.end_effectors[0].kind == "hand"
    assert morph.end_effectors[0].fingers >= 3
    assert morph.end_effectors[0].joints_per_finger >= 2
    assert morph.grasp_dof >= 9
    assert morph.arm_link_count >= 2
    assert any("ASSUMED" in item or "ESTIMATED" in item for item in morph.assumptions)


def test_architecture_intent_branches_palm_and_fingers() -> None:
    morph = parse_morphology_brief("dextrous robot hand with arm", reach_m=0.45)
    intent = arm_with_hand_architecture_intent(morph, seed=7)
    chains = {item["id"]: item for item in intent["chains"]}
    assert "arm" in chains
    assert "palm" in chains
    assert chains["palm"]["parent"] == "arm"
    finger_ids = [cid for cid in chains if cid.startswith("finger_")]
    assert len(finger_ids) >= 3
    assert all(chains[fid]["parent"] == "palm" for fid in finger_ids)

    functional, report = synthesize_functional_morphology(intent)
    assert report["physical_validation"] is False
    assert report["chain_count"] >= 5
    parents = {seg.id: seg.parent for seg in functional.segments}
    finger_segs = [sid for sid in parents if sid.startswith("finger_0.")]
    assert finger_segs
    # First finger link parents to palm terminal, not arm root.
    assert parents[finger_segs[0]] is not None
    assert "palm" in str(parents[finger_segs[0]])


def test_capability_brief_stamps_honest_kinds() -> None:
    morph = parse_morphology_brief("dextrous robot hand with arm, fingertip force 8 N, carry 1 kg")
    cap = parse_capability_brief("dextrous robot hand with arm, fingertip force 8 N, carry 1 kg", morph)
    assert cap.grasp_dof_min is not None and cap.grasp_dof_min >= 9
    assert cap.fingertip_force_min_n == 8.0
    assert cap.payload_kg == 1.0
    assert cap.dof_count_min is not None and cap.dof_count_min >= cap.grasp_dof_min
    reqs = cap.to_requirements()
    kinds = {item.kind for item in reqs}
    assert "grasp_dof_min" in kinds
    assert "fingertip_force_min_n" in kinds
    assert "stands_with_payload_kg" in kinds
    assert "dof_count_min" in kinds


def test_fingertip_force_stays_unevaluated_without_evidence() -> None:
    part = CatalogPart(
        id="block",
        name="Block",
        category="structure",
        standard="test block",
        material="6061-T6 aluminium",
        solids=[
            Solid(
                shape="box",
                size_m=(0.05, 0.05, 0.05),
                transform=Transform(position_m=(0, 0, 0)),
                material="6061-T6 aluminium",
            )
        ],
    )
    assembly = Assembly(
        id="empty_force",
        name="empty",
        instances=[Instance(instance_id="base", part=part)],
    )
    set_requirements(
        assembly,
        [
            Requirement(
                id="cap_fingertip_force",
                kind="fingertip_force_min_n",
                value=5.0,
            )
        ],
    )
    report = check_requirements(assembly, fast=True)
    row = next(item for item in report.results if item.id == "cap_fingertip_force")
    assert row.evaluated is False
    assert row.passed is False
    assert "missing" in row.detail.lower()
    assert report.as_dict()["physical_validation"] is False


def test_mechanism_seed_uses_arm_hand_not_auto_arm() -> None:
    brief = AutonomousDesignBrief(
        goal="dextrous robot hand with arm",
        require_grounded_components=False,
        seed=3,
    )
    assert _wants_arm_with_hand(brief)
    source = _mechanism_codesign_source(
        brief,
        dof=1,
        reach_m=0.45,
        section=(0.04, 0.04),
    )
    intent = source["architecture_intent"]
    assert intent["id"] == "auto_arm_hand"
    assert intent["id"] != "auto_arm"
    finger_chains = [
        chain for chain in intent["chains"] if str(chain["id"]).startswith("finger_")
    ]
    assert len(finger_chains) >= 3
    assert all(chain["parent"] == "palm" for chain in finger_chains)


def test_codesign_compiles_branched_hand_assembly() -> None:
    brief = AutonomousDesignBrief(
        goal="dextrous robot hand with arm",
        require_grounded_components=False,
        maximum_iterations=1,
        seed=5,
    )
    source = _arm_with_hand_codesign_source(
        brief, reach_m=0.50, section=(0.04, 0.04)
    )
    assembly, report = compile_codesign(source)
    assert report.physical_validation is False
    instance_ids = [item.instance_id for item in assembly.instances]
    assert any(item.startswith("finger_0") for item in instance_ids)
    assert any("palm" in item for item in instance_ids)
    movable = [
        mate
        for mate in assembly.mates
        if mate.joint in {"revolute", "prismatic"}
    ]
    assert len(movable) >= 12  # arm + wrist + fingers, not 1-DoF


def test_project_codesign_stamps_capability_and_blocks_gate(tmp_path: Path) -> None:
    brief = AutonomousDesignBrief(
        goal="dextrous robot hand with arm",
        require_grounded_components=False,
        project_backends=True,
        auto_revise=False,
        persist_fel=False,
        resume_prior=False,
        emit_kit_package=False,
        maximum_iterations=1,
        reach_m=0.50,
        seed=9,
    )
    design = seed_fel_design(brief)
    projection = _project_codesign(design, brief=brief)
    assert projection.get("physical_validation") is False
    assert projection.get("_assembly") is not None
    capability = projection.get("capability_requirements") or {}
    assert capability
    kinds = {row["kind"] for row in capability.get("results") or []}
    assert "grasp_dof_min" in kinds
    assert "fingertip_force_min_n" in kinds
    fingertip = next(
        row
        for row in capability["results"]
        if row["kind"] == "fingertip_force_min_n"
    )
    assert fingertip["evaluated"] is False
    assert fingertip["passed"] is False
    assert capability_gate_passed(capability) is False
    assembly = projection["_assembly"]
    assert assembly.parameter_records.get("capability_brief")
    grasp = next(
        row for row in capability["results"] if row["kind"] == "grasp_dof_min"
    )
    # Branched fingers must register as grasp DoF, not a 1-DoF serial arm.
    assert grasp["evaluated"] is True
    assert (grasp.get("measured") or 0) >= 9
    assert grasp["passed"] is True
    stamped = stamp_capability_requirements(
        assembly, parse_capability_brief(brief.goal)
    )
    assert any(item["id"] == "cap_grasp_dof" for item in stamped)
