"""Standing-foundation MVP: morphology contract, float base, ZMP proxy."""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.articulated import simulate_motion
from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.hardware.morphology import (
    MorphologyContract,
    apply_morphology_contract,
    morphology_requirements,
)
from physical_agent.hardware.motion_balance import (
    judge_motion_balance,
    support_margin_from_contacts,
)
from physical_agent.hardware.requirements import Requirement, check_requirements
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Transform


def _pitching_boom(pose: float, *, base_m: float = 0.16) -> Assembly:
    """Narrow base + long pitching boom — upright holds, pitched tips."""

    assembly = Assembly(id="boom", name="pitching boom", free_standing=True)
    assembly.add(
        "base",
        build(
            "panel",
            width_m=base_m,
            depth_m=base_m,
            thickness_m=0.012,
            material="6061-T6 aluminium",
            part_id="base_plate",
        ),
        world_transform=Transform(position_m=(0.0, 0.0, 0.006)),
    )
    assembly.add("post", build("tslot_extrusion", length_m=0.15, profile="2020"))
    assembly.mate("post", "end_a", "base", "top")
    assembly.add("turret", build("tslot_extrusion", length_m=0.05, profile="2020"))
    assembly.mate("turret", "end_a", "post", "end_b", joint="fixed")
    assembly.add("boom", build("tslot_extrusion", length_m=0.55, profile="2020"))
    assembly.mate(
        "boom",
        "slot_yn",
        "turret",
        "slot_yp",
        joint="revolute",
        limits=(-1.5, 1.5),
        pose=pose,
    )
    assembly.add(
        "tip",
        build(
            "panel",
            width_m=0.06,
            depth_m=0.06,
            thickness_m=0.10,
            material="carbon steel",
            part_id="tip_mass",
        ),
    )
    assembly.mate("tip", "bottom", "boom", "end_b")
    return assembly


def test_morphology_contract_expands_to_requirements_without_humanoid_strings() -> None:
    contract = MorphologyContract(
        envelope_max_m=2.0,
        mass_max_kg=80.0,
        dof_count_min=1,
        require_floating_base_hold=True,
        zmp_margin_min_m=0.0,
        joint_travels=[{"joint": "carriage", "min_travel": 0.2}],
    )
    items = morphology_requirements(contract)
    kinds = {item.kind for item in items}
    assert "envelope_max_m" in kinds
    assert "floating_base_holds" in kinds
    assert "zmp_margin_min_m" in kinds
    assert "dof_count_min" in kinds
    assert "joint_travel_min" in kinds
    blob = " ".join(item.model_dump_json() for item in items).lower()
    assert "humanoid" not in blob


def test_support_margin_positive_inside_hull() -> None:
    report = support_margin_from_contacts(
        [0.0, 0.0],
        [[-0.1, -0.1], [0.1, -0.1], [0.1, 0.1], [-0.1, 0.1]],
    )
    assert report["balanced"]
    assert report["support_margin_m"] > 0.05


def test_chair_floating_base_hold_records_ground_contacts() -> None:
    assembly = build_sample("chair")
    assert assembly.free_standing
    result = simulate_motion(
        assembly,
        {},
        duration_s=1.0,
        frame_rate=15.0,
        float_base=True,
        profile="hold",
        samples=2500,
    )
    assert result.float_base
    assert result.ground_contact_count > 0
    assert result.trajectory is not None
    assert any(frame.ground_contacts for frame in result.trajectory.frames)
    assert any(frame.com_m is not None for frame in result.trajectory.frames)
    balance = judge_motion_balance(result)
    assert balance["fidelity"] == "estimated"
    assert balance["physical_validation"] is False
    assert balance["held"]
    assert not balance["tipped"]


def test_known_failure_pitched_boom_fails_floating_base_hold() -> None:
    upright = _pitching_boom(0.0)
    pitched = _pitching_boom(1.2)
    good = simulate_motion(
        upright,
        {},
        duration_s=1.0,
        frame_rate=15.0,
        float_base=True,
        profile="hold",
        samples=2500,
    )
    bad = simulate_motion(
        pitched,
        {},
        duration_s=1.2,
        frame_rate=15.0,
        float_base=True,
        profile="hold",
        samples=2500,
    )
    good_balance = judge_motion_balance(good)
    bad_balance = judge_motion_balance(bad)
    assert good_balance["held"] or (
        good.min_support_margin_m is not None and good.min_support_margin_m > 0.0
    )
    assert bad_balance["tipped"] or not bad_balance["held"]
    assert (bad.min_support_margin_m is None) or bad.min_support_margin_m <= 0.02 or bad.tipped


def test_floating_base_requirement_kinds_on_chair() -> None:
    assembly = build_sample("chair")
    apply_morphology_contract(
        assembly,
        MorphologyContract(
            envelope_max_m=2.0,
            mass_max_kg=50.0,
            require_floating_base_hold=True,
            zmp_margin_min_m=-0.05,
        ),
    )
    report = check_requirements(assembly, fast=True)
    by_id = {item.id: item for item in report.results}
    assert by_id["morph_floating_base_hold"].evaluated
    assert by_id["morph_floating_base_hold"].passed
    assert by_id["morph_zmp_margin"].evaluated
    assert by_id["morph_zmp_margin"].passed


def test_known_failure_requirement_rejects_pitched_boom() -> None:
    assembly = _pitching_boom(1.2)
    assembly.requirement_records = [
        Requirement(
            id="must_hold",
            kind="floating_base_holds",
            value=1.0,
        ).as_dict()
    ]
    report = check_requirements(assembly, fast=True)
    assert not report.passed
    failed = {item.id for item in report.results if not item.passed}
    assert "must_hold" in failed


def test_session_auto_floats_free_standing_and_reports_balance(tmp_path) -> None:
    session = DesignSessionRegistry(tmp_path).create_from_sample("chair")
    payload = session.simulate_motion(
        {},
        duration_s=0.8,
        profile="hold",
        auto_stroke=False,
        include_frames=True,
        samples=2000,
    )
    assert payload["float_base"] is True
    assert payload["ground_contact_count"] > 0
    assert payload["motion_balance"]["fidelity"] == "estimated"
    assert "ground_contacts" in payload["frames"][0]


def test_session_keeps_bolted_designs_fixed(tmp_path) -> None:
    session = DesignSessionRegistry(tmp_path).create_from_sample("linear-axis")
    payload = session.simulate_motion(
        {"carriage": 0.05},
        duration_s=0.6,
        profile="hold",
        auto_stroke=False,
        include_frames=False,
        samples=1500,
    )
    assert payload["float_base"] is False
    assert payload["motion_balance"] == {"applicable": False}


def test_morphology_module_has_no_humanoid_template() -> None:
    from pathlib import Path

    text = Path("src/physical_agent/hardware/morphology.py").read_text(encoding="utf-8")
    assert "humanoid" not in text.lower()
    assert "MorphologyContract" in text
