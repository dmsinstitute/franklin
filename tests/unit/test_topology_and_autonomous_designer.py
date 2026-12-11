"""FEL-first autonomous designer and single-prop aerial honesty."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from physical_agent.hardware.aerial import AerialRequirement, design_multirotor
from physical_agent.hardware.assembly import Assembly, Instance
from physical_agent.hardware.autonomous_designer import (
    AutonomousDesignBrief,
    propose_fel_design,
    run_autonomous_designer,
    seed_fel_design,
)
from physical_agent.hardware.catalogue import CatalogPart, multirotor_frame
from physical_agent.hardware.fea_solid import Region, SolidLoad, solve_solid
from physical_agent.hardware.solids import Solid, Transform
from physical_agent.hardware.topology_thin import (
    apply_stress_thinning,
    propose_stress_thinning,
)
from physical_agent.sim.aerial import FlightScenario, simulate_multirotor_6dof


ALUMINIUM = "6061-T6 aluminium"


def _cantilever_solids():
    return [
        Solid(
            shape="box",
            size_m=(0.20, 0.02, 0.02),
            transform=Transform(position_m=(0.10, 0, 0)),
            material=ALUMINIUM,
        )
    ]


def _bcs(voxel: float = 0.005):
    fixed = [
        Region(
            id="root",
            minimum_m=(-voxel, -0.05, -0.05),
            maximum_m=(voxel * 0.5, 0.05, 0.05),
        )
    ]
    regions = [
        Region(
            id="tip",
            minimum_m=(0.20 - voxel * 0.5, -0.05, -0.05),
            maximum_m=(0.20 + voxel, 0.05, 0.05),
        )
    ]
    loads = [SolidLoad(region="tip", force_n=(0, 0, -200.0))]
    return fixed, loads, regions


def test_solve_solid_return_field_maps_voxels() -> None:
    fixed, loads, regions = _bcs()
    report = solve_solid(
        _cantilever_solids(),
        ALUMINIUM,
        voxel_m=0.005,
        fixed=fixed,
        loads=loads,
        regions=regions,
        return_field=True,
    )
    assert report["physical_validation"] is False
    field = report["field"]
    assert len(field["filled_ijk"]) == len(field["voxel_von_mises_pa"])


def test_propose_stress_thinning_finds_unloaded_voxels() -> None:
    fixed, loads, regions = _bcs()
    proposal = propose_stress_thinning(
        _cantilever_solids(),
        ALUMINIUM,
        voxel_m=0.005,
        fixed=fixed,
        loads=loads,
        regions=regions,
        relative_threshold=0.25,
        keepout_voxels=1,
        max_cuts=32,
    )
    assert proposal["ok"] is True
    assert proposal["removable_voxel_count"] > 0
    assert proposal["proposed_cut_count"] > 0


def test_apply_stress_thinning_reduces_mesh_volume() -> None:
    fixed, loads, regions = _bcs()
    part = CatalogPart(
        id="beam",
        name="Cantilever",
        category="printed",
        standard="custom",
        material=ALUMINIUM,
        solids=_cantilever_solids(),
    )
    assembly = Assembly(
        id="thin_test",
        name="Thin test",
        instances=[Instance(instance_id="beam", part=part, world_transform=Transform())],
    )
    before = solve_solid(
        list(part.solids),
        ALUMINIUM,
        voxel_m=0.005,
        fixed=fixed,
        loads=loads,
        regions=regions,
    )
    result = apply_stress_thinning(
        assembly,
        "beam",
        voxel_m=0.005,
        fixed=fixed,
        loads=loads,
        regions=regions,
        relative_threshold=0.25,
        dry_run=False,
    )
    assert result["applied"] is True
    assert result["after"]["mesh"]["mesh_volume_m3"] < before["mesh"]["mesh_volume_m3"]


def test_fel_seed_infers_single_prop_aerial() -> None:
    proposal = propose_fel_design(
        {"goal": "design a single prop drone for 0.2 kg payload", "seed": 1}
    )
    assert proposal["domain"] == "aerial"
    design = proposal["fel_design"]
    vehicle = next(item for item in design["components"] if item["name"] == "vehicle")
    rotor = next(item for item in vehicle["parameters"] if item["name"] == "rotor_count")
    assert rotor["value"]["si_value"] == 1.0
    authority = next(
        item for item in vehicle["parameters"] if item["name"] == "attitude_authority"
    )
    assert authority["value"]["si_value"] == 0.0
    assert "attitude_control_authority" in {
        item["name"] for item in design["requirements"]
    }
    assert proposal["physical_validation"] is False


def test_fel_seed_mechanism_still_works() -> None:
    design = seed_fel_design(
        AutonomousDesignBrief(goal="1 DoF revolute arm reach 200 mm", seed=2)
    )
    assert design.component("mechanism") is not None
    assert design.compiler_programs
    assert design.compiler_programs[0].compiler == "franklin.codesign.v1"


def test_single_prop_sizing_and_frame_report_control_gap() -> None:
    # Default attitude_actuation=none keeps the honesty gap.
    result = design_multirotor(AerialRequirement(rotor_count=1, payload_kg=0.2, endurance_s=300.0))
    report = result.report
    assert report.requirement.rotor_count == 1
    assert report.requirement.attitude_actuation == "none"
    assert report.motor_radius_m == 0.0
    assert report.adjacent_rotor_clearance_m is None
    codes = {item.code for item in report.findings}
    assert "differential_thrust_attitude_authority" in codes
    gap = next(
        item
        for item in report.findings
        if item.code == "differential_thrust_attitude_authority"
    )
    assert gap.status == "missing"
    assert gap.passed is False

    frame = multirotor_frame(rotor_count=1, motor_radius_m=0.0, mass_kg=0.4)
    assert {port.id for port in frame.ports} >= {"motor_1", "esc_1", "battery"}
    assert frame.mesh().triangle_count > 0

    flight = simulate_multirotor_6dof(
        report,
        scenario=FlightScenario(duration_s=2.0, seed=7, target_altitude_m=2.0),
    )
    assert flight.passed is False
    assert flight.termination_reason == "underactuated_refused"
    assert flight.physical_validation is False

    # Estimated control vanes close the sizing finding and allow a sim run.
    vaned = design_multirotor(
        AerialRequirement(
            rotor_count=1,
            payload_kg=0.2,
            endurance_s=300.0,
            attitude_actuation="control_vanes",
        )
    ).report
    authority = next(
        item
        for item in vaned.findings
        if item.code == "differential_thrust_attitude_authority"
    )
    assert authority.evidence == "estimated"
    assert authority.passed is True
    assert authority.status == "estimated_pass"
    vaned_flight = simulate_multirotor_6dof(
        vaned,
        scenario=FlightScenario(duration_s=2.0, seed=7, target_altitude_m=2.0),
    )
    assert vaned_flight.termination_reason != "underactuated_refused"
    assert vaned_flight.physical_validation is False
    assert "estimated_control_vanes" in vaned_flight.fidelity
    assert vaned_flight.metrics.simulated_steps > 0


def test_single_prop_frame_cut_list_omits_zero_length_arms() -> None:
    from physical_agent.hardware.aerial_build import frame_cut_list

    cuts = frame_cut_list(
        rotor_count=1,
        motor_radius_m=0.0,
        arm_width_m=0.022,
        arm_height_m=0.012,
        centre_diameter_m=0.18,
        frame_mass_kg=0.4,
    )
    names = {part["name"] for part in cuts["parts"]}
    assert "arm spar" not in names
    assert "centre deck" in names
    assert "motor mount pad" in names
    for part in cuts["parts"]:
        if "length_m" in part:
            assert float(part["length_m"]) > 0.0


def test_autonomous_designer_single_prop_fel_episode(tmp_path: Path) -> None:
    report = run_autonomous_designer(
        {
            "goal": "design a single prop drone",
            "payload_kg": 0.2,
            "endurance_min": 5.0,
            "rotor_count": 1,
            "wind_m_s": 4.0,
            "project_backends": True,
            "auto_revise": False,
            "max_revisions": 0,
            "seed": 9,
            "flight_duration_s": 2.0,
            "emit_kit_package": False,
        },
        workspace=tmp_path,
        save_transcript=True,
    )
    assert report["domain"] == "aerial"
    assert report["physical_validation"] is False
    projections = report["projections"]
    assert projections
    aerial = projections[0]
    assert aerial["backend"] == "aerial.design_multirotor"
    assert aerial["rotor_count"] == 1
    assert aerial["attitude_actuation"] == "control_vanes"
    assert "differential_thrust_attitude_authority" not in aerial["missing_findings"]
    assert "differential_thrust_attitude_authority" in aerial.get("estimated_findings", [])
    assert aerial["flight_termination"] != "underactuated_refused"
    assert "estimated_control_vanes" in (aerial.get("flight_fidelity") or "")
    assert "_assembly" not in aerial
    assert Path(report["artifact_path"]).is_file()
    # Estimated vanes satisfy FEL attitude_control_authority with bounded evidence;
    # thrust/other gaps may still leave the episode provisional.
    unmet = report["assessment"]["unmet"] or []
    assert "attitude_control_authority" not in unmet
    assert report["physical_validation"] is False


def test_autonomous_designer_mechanism_fel_episode(tmp_path: Path) -> None:
    report = run_autonomous_designer(
        {
            "goal": "design a 1 DoF revolute arm reach 200 mm",
            "require_grounded_components": False,
            "project_backends": True,
            "auto_revise": False,
            "seed": 4,
            "emit_kit_package": False,
        },
        workspace=tmp_path,
        save_transcript=False,
    )
    assert report["domain"] == "mechanism"
    assert report["physical_validation"] is False
    assert report["projections"]
    assert report["projections"][0]["backend"] == "fel.compile_program"


def test_autonomous_designer_compounds_via_fel_store(tmp_path: Path) -> None:
    brief = {
        "goal": "design a single prop drone for compounding",
        "payload_kg": 0.2,
        "endurance_min": 5.0,
        "rotor_count": 1,
        "wind_m_s": 4.0,
        "project_backends": True,
        "auto_revise": False,
        "max_revisions": 0,
        "seed": 11,
        "flight_duration_s": 2.0,
        "persist_fel": True,
        "resume_prior": True,
        "emit_kit_package": False,
    }
    first = run_autonomous_designer(brief, workspace=tmp_path, save_transcript=True)
    assert first["compounding"] is not None
    durable = first["durable_name"]
    assert durable.startswith("auto_aerial_")
    store_root = tmp_path / "designs" / "fel" / "store" / durable
    assert (store_root / "latest").is_file()
    graph_path = tmp_path / "runs" / "creative_connections" / "graph.json"
    assert graph_path.is_file()
    # Estimated vanes can make the episode releasable under FEL; archive is
    # only written for blocked/provisional runs.
    if first["status"] in {"blocked", "provisional"}:
        assert (tmp_path / "runs" / "creative_connections" / "archive.json").is_file()

    second = run_autonomous_designer(brief, workspace=tmp_path, save_transcript=True)
    assert second["resume"]["resumed"] is True
    assert second["resume"]["prior_sha256"]
    assert second["physical_validation"] is False
    # Attitude authority must never be promoted from thrust sizing alone.
    promotions = (second.get("compounding") or {}).get("promotions") or []
    assert all(item.get("requirement") != "attitude_control_authority" for item in promotions)
    assumptions = {
        item["name"] for item in second["fel_design"]["assumptions"]
    }
    assert "resumed_from_store" in assumptions
    # prior_unmet_* appears only when the prior run left a demanding requirement
    # unresolved; estimated control vanes may satisfy attitude_control_authority.
    if first["assessment"]["unmet"]:
        assert any(name.startswith("prior_unmet_") for name in assumptions)

def test_autonomous_designer_skips_promote_without_artifact(tmp_path: Path) -> None:
    report = run_autonomous_designer(
        {
            "goal": "generic open goal without backends",
            "domain_hint": "generic",
            "project_backends": False,
            "auto_revise": False,
            "persist_fel": True,
            "resume_prior": False,
            "emit_kit_package": False,
            "seed": 3,
        },
        workspace=tmp_path,
        save_transcript=False,
    )
    assert report["compounding"] is not None
    assert report["compounding"]["promotions"] == []
    assert report["physical_validation"] is False


def test_autonomous_designer_emits_single_prop_kit_package(tmp_path: Path) -> None:
    report = run_autonomous_designer(
        {
            "goal": "design a single prop drone kit emit",
            "payload_kg": 0.2,
            "endurance_min": 5.0,
            "rotor_count": 1,
            "wind_m_s": 4.0,
            "project_backends": True,
            "auto_revise": False,
            "max_revisions": 0,
            "seed": 13,
            "flight_duration_s": 2.0,
            "persist_fel": False,
            "resume_prior": False,
            "emit_kit_package": True,
        },
        workspace=tmp_path,
        save_transcript=False,
    )
    kit = report["kit_package"]
    assert kit is not None and kit.get("ok") is True
    assert report["physical_validation"] is False
    assert kit["physical_validation"] is False
    assert kit["not_flight_ready"] is True
    kit_dir = Path(kit["kit_dir"])
    assert (kit_dir / "shopping_list.md").is_file()
    assert (kit_dir / "build_guide.md").is_file()
    assert (kit_dir / "README.md").is_file()
    assert (kit_dir / "aerial_build" / "bill_of_materials.json").is_file()
    assert (kit_dir / "stl" / "fabricate_vs_order.json").is_file()
    readme = (kit_dir / "README.md").read_text(encoding="utf-8")
    readme_l = readme.lower()
    assert "physical_validation" in readme_l
    assert "## ORDER" in readme
    assert "## FABRICATE" in readme
    cuts = json.loads(
        (kit_dir / "aerial_build" / "frame_cut_list.json").read_text(encoding="utf-8")
    )
    assert all(part.get("name") != "arm spar" for part in cuts["parts"])
    bom = json.loads(
        (kit_dir / "aerial_build" / "bill_of_materials.json").read_text(encoding="utf-8")
    )
    assert bom["physical_validation"] is False
    assert bom.get("airworthiness") == "not_assessed"
    stl_files = list((kit_dir / "stl").rglob("*.stl"))
    assert stl_files, "expected at least one STL compile artifact"


def test_autonomous_designer_emits_mechanism_kit_package(tmp_path: Path) -> None:
    report = run_autonomous_designer(
        {
            "goal": "design a 1 DoF revolute arm kit emit 200 mm",
            "require_grounded_components": False,
            "project_backends": True,
            "auto_revise": False,
            "persist_fel": False,
            "resume_prior": False,
            "emit_kit_package": True,
            "seed": 14,
        },
        workspace=tmp_path,
        save_transcript=False,
    )
    kit = report["kit_package"]
    assert kit is not None and kit.get("ok") is True
    assert report["physical_validation"] is False
    kit_dir = Path(kit["kit_dir"])
    assert (kit_dir / "shopping_list.md").is_file()
    assert (kit_dir / "build_guide.md").is_file()
    assert (kit_dir / "assembly_build" / "bill_of_materials.json").is_file()
    assert (kit_dir / "stl" / "fabricate_vs_order.json").is_file()
    readme = (kit_dir / "README.md").read_text(encoding="utf-8")
    assert "## ORDER (catalogue designations)" in readme
    assert "## FABRICATE / PRINT (custom geometry)" in readme
    assert "physical_validation" in readme.lower()
    order_count = kit["order_vs_fabricate"]["order_line_count"]
    fabricate_count = kit["order_vs_fabricate"]["fabricate_line_count"]
    assert order_count + fabricate_count > 0
    assert list((kit_dir / "stl").rglob("*.stl"))


def test_autonomous_designer_emits_free_standing_humanoid_kit(tmp_path: Path) -> None:
    report = run_autonomous_designer(
        {
            "goal": "design a bipedal humanoid robot",
            "height_m": 0.8,
            # Opt out of grounded-only so CI stays fast on modelled catalogue.
            "require_grounded_components": False,
            "maximum_iterations": 1,
            "project_backends": True,
            "auto_revise": False,
            "persist_fel": False,
            "resume_prior": False,
            "emit_kit_package": True,
            "seed": 21,
        },
        workspace=tmp_path,
        save_transcript=False,
    )
    assert report["domain"] == "mechanism"
    assert report["physical_validation"] is False
    projections = report.get("projections") or []
    assert any(item.get("backend") == "fel.compile_program" for item in projections)
    kit = report["kit_package"]
    assert kit is not None and kit.get("ok") is True
    assert kit.get("free_standing") is True
    assert kit.get("physical_validation") is False
    assert kit.get("shop_buildable") is True
    assert kit.get("shopping_complete") is True
    assert kit.get("build_ready") is True
    # After fab_close stamps supply reviews + declared DFM screens, full
    # fab_ready can pass Part-0 gates — still not locomotion / physical_validation.
    assert kit.get("physical_validation") is False
    kit_dir = Path(kit["kit_dir"])
    assert "artifacts" in kit_dir.parts
    assert (kit_dir / "shopping_list.md").is_file()
    assert (kit_dir / "build_guide.md").is_file()
    assert (kit_dir / "shop_readiness.json").is_file()
    assert (kit_dir / "fab_readiness.json").is_file()
    assert (kit_dir / "fab_close.json").is_file()
    assert (kit_dir / "fabrication" / "fabrication.json").is_file()
    assert (kit_dir / "assembly_build" / "bill_of_materials.json").is_file()
    assert (kit_dir / "assembly_build" / "manifest.json").is_file()
    bom = json.loads(
        (kit_dir / "assembly_build" / "bill_of_materials.json").read_text(encoding="utf-8")
    )
    assert bom["physical_validation"] is False
    assert bom.get("build_ready") is True
    assert bom.get("kit_complete") is True
    fab_close = json.loads((kit_dir / "fab_close.json").read_text(encoding="utf-8"))
    assert fab_close.get("physical_validation") is False
    supply = (fab_close.get("steps") or {}).get("supply_reviews") or {}
    dfm = (fab_close.get("steps") or {}).get("dfm_screens") or {}
    assert supply.get("count", 0) >= 1
    assert dfm.get("count", 0) >= 1
    hold = (fab_close.get("steps") or {}).get("free_base_hold") or {}
    # Stance stand-off search keeps CoM in the support polygon at rest.
    # Still estimated — never a walkable / physical_validation claim.
    assert hold.get("physical_validation") is False
    assert hold.get("passed") is True
    assert hold.get("tipped") is False
    assert hold.get("bringup_auto") is True
    unresolved = [
        line
        for line in bom.get("lines") or []
        if line.get("resolution") == "missing"
        and (
            "carrier" in str(line.get("part_id") or "")
            or "shaft_adapter" in str(line.get("part_id") or "")
        )
    ]
    assert unresolved == []
    shopping = json.loads((kit_dir / "shopping_list.json").read_text(encoding="utf-8"))
    assert shopping.get("complete") is True
    assert not any(
        "carrier" in str(item.get("part_id") or "")
        or "shaft_adapter" in str(item.get("part_id") or "")
        for item in shopping.get("unresolved") or []
    )
    guide_md = (kit_dir / "build_guide.md").read_text(encoding="utf-8")
    assert "## Hardware" in guide_md
    shop_ready = json.loads((kit_dir / "shop_readiness.json").read_text(encoding="utf-8"))
    assert shop_ready.get("fab_ready") is True  # shop contract gates all pass
    assert shop_ready.get("physical_validation") is False
    fab_ready_report = json.loads((kit_dir / "fab_readiness.json").read_text(encoding="utf-8"))
    # DFM may still fail thick solid envelopes — assert honesty either way.
    assert fab_ready_report.get("physical_validation") is False
    assert "never_checked" not in " ".join(fab_ready_report.get("causes") or [])
    assert "never_screened" not in " ".join(fab_ready_report.get("causes") or [])
    assert kit.get("fab_ready") == fab_ready_report.get("fab_ready")
    assert kit.get("not_fab_ready") == (not fab_ready_report.get("fab_ready"))
    assert bom.get("fab_ready") == fab_ready_report.get("fab_ready")
    readme = (kit_dir / "README.md").read_text(encoding="utf-8")
    assert "## ORDER" in readme
    assert "## FABRICATE" in readme
    assert "Shop-buildable: **true**" in readme
    assert f"Full fab_ready: **{str(bool(fab_ready_report.get('fab_ready'))).lower()}**" in readme
    assert "locomotion" in readme.lower() or "walkable" in readme.lower()
    assert "physical_validation" in readme.lower()
    assert (
        kit["order_vs_fabricate"]["order_line_count"]
        + kit["order_vs_fabricate"]["fabricate_line_count"]
        > 0
    )
    stl_files = list((kit_dir / "stl").rglob("*.stl"))
    assert stl_files or (kit_dir / "stl" / "fabricate_vs_order.json").is_file()


def test_infer_domain_maps_humanoid_language_to_mechanism() -> None:
    from physical_agent.hardware.autonomous_designer import (
        AutonomousDesignBrief,
        _infer_body_plan,
        _infer_domain,
        _payload_kg,
        _wants_free_standing_multi_limb,
        _wants_walk,
        _wants_wheeled_base,
    )

    brief = AutonomousDesignBrief(goal="design a bipedal humanoid robot")
    assert _infer_domain(brief) == "mechanism"
    assert _wants_free_standing_multi_limb(brief) is True
    assert _infer_body_plan(brief) == "humanoid"
    legs = AutonomousDesignBrief(goal="design a biped with no arms")
    assert _infer_body_plan(legs) == "biped_no_arms"


def test_infer_domain_and_seed_wheeled_mobile_base() -> None:
    from physical_agent.hardware.autonomous_designer import (
        AutonomousDesignBrief,
        _infer_domain,
        _mechanism_codesign_source,
        _wants_wheeled_base,
    )

    brief = AutonomousDesignBrief(
        goal="a wheeled mobile base with differential drive",
        seed=6,
        require_grounded_components=False,
    )
    assert _infer_domain(brief) == "mechanism"
    assert _wants_wheeled_base(brief) is True
    source = _mechanism_codesign_source(
        brief, dof=2, reach_m=0.3, section=(0.06, 0.04)
    )
    intent = source["architecture_intent"]
    assert intent["free_standing"] is True
    assert intent["id"] == "auto_wheeled"
    assert len(intent["chains"]) == 2
    assert all(
        joint["kind"] == "revolute"
        for chain in intent["chains"]
        for joint in chain["joints"]
    )


def test_quadruped_not_stolen_by_aerial_quad_token() -> None:
    from physical_agent.hardware.autonomous_designer import (
        AutonomousDesignBrief,
        _infer_domain,
        _mechanism_codesign_source,
        _reach_m,
        _wants_quadruped,
        _wants_rotary_table,
    )

    quad = AutonomousDesignBrief(goal="a quadruped robot", seed=10)
    assert _infer_domain(quad) == "mechanism"
    assert _wants_quadruped(quad) is True
    source = _mechanism_codesign_source(
        quad, dof=8, reach_m=0.4, section=(0.04, 0.04)
    )
    assert source["architecture_intent"]["id"] == "auto_quadruped"
    assert source["architecture_intent"]["free_standing"] is True
    assert len(source["architecture_intent"]["chains"]) == 8

    # Bare "quad" still means aerial; "quadcopter" too.
    assert (
        _infer_domain(AutonomousDesignBrief(goal="a small quad for inspection"))
        == "aerial"
    )
    assert _infer_domain(AutonomousDesignBrief(goal="design a drone")) == "aerial"

    rotary = AutonomousDesignBrief(goal="a rotary indexing table", seed=9)
    assert _infer_domain(rotary) == "mechanism"
    assert _wants_rotary_table(rotary) is True
    rsrc = _mechanism_codesign_source(
        rotary, dof=1, reach_m=0.2, section=(0.05, 0.05)
    )
    assert rsrc["architecture_intent"]["id"] == "auto_rotary"

    # High-DoF arms get enough default reach to survive joint clearances.
    arm6 = AutonomousDesignBrief(goal="a 6-DOF industrial robot arm", seed=7)
    assert _reach_m(arm6) >= 0.72


def test_humanoid_seed_exposes_body_plan_segments_and_claims() -> None:
    from physical_agent.hardware.autonomous_designer import _payload_kg, _wants_walk

    design = seed_fel_design(
        AutonomousDesignBrief(
            goal="a 1.2 m humanoid robot that can walk and carry 2 kg",
            seed=3,
        )
    )
    names = {item.name for item in design.components}
    assert "system" in names
    assert "mechanism" in names
    assert "seg_torso" in names
    assert any(name.startswith("seg_") and "thigh" in name for name in names)
    assert len([item for item in design.components if item.name.startswith("seg_")]) >= 8
    req = {item.name: item for item in design.requirements}
    assert "morphology_from_body_plan" in req
    assert "locomotion_hold" in req
    assert req["locomotion_hold"].demands == "simulated"
    assert "locomotion_walk" in req
    assert req["locomotion_walk"].demands == "simulated"
    assert "payload_capacity" in req
    assert req["payload_capacity"].demands == "simulated"
    assert req["goal_stated"].demands == "assumed"
    mech = design.component("mechanism")
    assert mech is not None
    payload_param = next(p for p in mech.parameters if p.name == "payload_kg")
    assert payload_param.value is not None
    assert abs(float(payload_param.value.si_value) - 2.0) < 1e-9
    height_param = next(p for p in mech.parameters if p.name == "height_m")
    assert abs(float(height_param.value.si_value) - 1.2) < 1e-9
    brief = AutonomousDesignBrief(
        goal="a 1.2 m humanoid robot that can walk and carry 2 kg"
    )
    assert _wants_walk(brief) is True
    assert _payload_kg(brief) == 2.0


def test_humanoid_claims_attach_hold_and_payload_evidence(tmp_path: Path) -> None:
    """Walk skipped for CI time; hold + tip-load payload are real checkers."""

    report = run_autonomous_designer(
        {
            "goal": "a 0.8 m humanoid that can walk and carry 1 kg",
            "height_m": 0.8,
            "require_grounded_components": False,
            "maximum_iterations": 1,
            "project_backends": True,
            "auto_revise": False,
            "persist_fel": False,
            "resume_prior": False,
            "emit_kit_package": False,
            "run_walk_check": False,
            "seed": 21,
        },
        workspace=tmp_path,
        save_transcript=False,
    )
    assert report["physical_validation"] is False
    projections = report.get("projections") or []
    codesign = next(
        item for item in projections if item.get("backend") == "fel.compile_program"
    )
    claims = codesign.get("functional_claims") or {}
    hold = claims.get("locomotion_hold") or {}
    assert hold.get("physical_validation") is False
    assert "passed" in hold
    payload = claims.get("payload_capacity") or {}
    assert payload.get("payload_kg") == 1.0
    assert payload.get("physical_validation") is False
    assert "passed" in payload
    walk = claims.get("locomotion_walk") or {}
    assert walk.get("skipped") is True
    req = {
        item["name"]: item
        for item in (report.get("fel_design") or {}).get("requirements") or []
    }
    assert (req.get("locomotion_hold") or {}).get("evidence")
    assert (req.get("payload_capacity") or {}).get("evidence")
    assert (req.get("locomotion_walk") or {}).get("evidence", {}).get("assurance") == (
        "unresolved"
    )


def test_supply_and_dfm_gates_fail_when_never_checked() -> None:
    from physical_agent.hardware.catalogue import CatalogPart, Port
    from physical_agent.hardware.fabrication_readiness import (
        FabReadyContract,
        evaluate_fabrication_readiness,
        shop_buildable_contract,
    )

    bracket = CatalogPart(
        id="printed_bracket_gate",
        name="Printed bracket",
        category="printed",
        standard="FFF printable bracket",
        material="ABS",
        solids=[Solid(shape="box", size_m=(0.04, 0.04, 0.01))],
        ports=[Port(id="hole_a", kind="clearance_hole", designation="M3")],
        parameters={"builder": "printed", "procurement": "fabricate"},
    )
    assembly = Assembly(id="gate_honesty", name="gate honesty")
    assembly.add(
        "bracket",
        bracket,
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.parameter_records["exports"] = {
        "bracket": {"stl_sha256": "c" * 64},
    }
    assembly.parameter_records["fab_process"] = {
        "status": "declared",
        "steps": [{"op": "print", "instance": "bracket"}],
    }
    full = evaluate_fabrication_readiness(
        assembly,
        contract=FabReadyContract(gates=["supply_closed", "dfm_closed"]),
    )
    assert full.fab_ready is False
    assert any(c.startswith("supply_never_checked:") for c in full.causes)
    assert any(c.startswith("dfm_never_screened:") for c in full.causes)

    shop = evaluate_fabrication_readiness(
        assembly,
        contract=shop_buildable_contract().model_copy(
            update={"gates": ["supply_closed", "dfm_closed"]}
        ),
    )
    assert shop.fab_ready is True
    assert shop.gates[0].evidence.get("require_supply_checks") is False


def test_autonomous_designer_can_skip_kit_package(tmp_path: Path) -> None:
    report = run_autonomous_designer(
        {
            "goal": "design a single prop drone skip kit",
            "rotor_count": 1,
            "payload_kg": 0.2,
            "endurance_min": 5.0,
            "project_backends": True,
            "auto_revise": False,
            "persist_fel": False,
            "emit_kit_package": False,
            "flight_duration_s": 2.0,
            "seed": 15,
        },
        workspace=tmp_path,
        save_transcript=False,
    )
    assert report.get("kit_package") is None
