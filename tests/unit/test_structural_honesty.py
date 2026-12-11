"""Part 5: structural honesty — deflection/buckling/shear, FEA, waivers."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Transform
from physical_agent.hardware.structural import (
    evaluate_structural_honesty,
    set_structural_load,
    set_structural_waiver,
)


def _slender_post(length_m: float = 2.5) -> Assembly:
    assembly = Assembly(id="post", name="slender post", free_standing=True)
    assembly.add(
        "base",
        build(
            "panel",
            width_m=0.2,
            depth_m=0.2,
            thickness_m=0.012,
            material="6061-T6 aluminium",
            part_id="base_plate",
        ),
        world_transform=Transform(position_m=(0.0, 0.0, 0.006)),
    )
    assembly.add(
        "post",
        build("tslot_extrusion", length_m=length_m, profile="2020"),
    )
    assembly.mate("post", "end_a", "base", "top")
    return assembly


def test_vacuous_structural_without_load_bearing_scope() -> None:
    assembly = Assembly(id="empty", name="empty")
    report = evaluate_structural_honesty(assembly)
    assert report.applicable is False
    assert report.passed is True
    # Vacuous is not clean. The underlying check passes because there is
    # nothing of its kind on this machine, and `fab_ready` only rests on
    # that once the contract says so on the record. Written before vacuity
    # blocking existed, these assertions had been red ever since.
    contract = FabReadyContract(
        gates=["structural_closed"],
        accepted_vacuous_gates=["structural_closed"],
    )
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is True


def test_chair_passes_mates_but_fails_under_heavy_load() -> None:
    assembly = build_sample("chair")
    light = evaluate_structural_honesty(assembly)
    assert light.passed is True
    assert light.capability_status == "estimated"
    assert light.artifact_sha256
    assert light.physical_validation is False

    set_structural_load(assembly, 500.0, status="declared", source="test")
    heavy = evaluate_structural_honesty(assembly)
    assert heavy.passed is False
    assert any(cause.startswith("deflection:") for cause in heavy.causes) or any(
        cause.startswith("fastener_shear:") for cause in heavy.causes
    )
    contract = FabReadyContract(gates=["structural_closed"])
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False


def test_known_failure_slender_boom_buckling() -> None:
    assembly = _slender_post(2.5)
    set_structural_load(assembly, 30.0, status="declared")
    report = evaluate_structural_honesty(assembly)
    assert report.passed is False
    assert any(cause.startswith("buckling:") for cause in report.causes)


def test_hashed_waiver_closes_structural_gate() -> None:
    assembly = _slender_post(2.5)
    set_structural_load(assembly, 30.0)
    assert evaluate_structural_honesty(assembly).passed is False
    waiver = set_structural_waiver(
        assembly,
        reason="prototype fixture; buckling accepted for shop mock-up only",
        author="test",
        covers=["buckling", "deflection", "fastener_shear"],
    )
    assert waiver.content_sha256
    report = evaluate_structural_honesty(assembly)
    assert report.passed is True
    assert report.capability_status == "waived"
    contract = FabReadyContract(gates=["structural_closed"])
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is True
    assert fab.gates[0].evidence["capability_status"] == "waived"


def test_external_fea_requires_hash() -> None:
    assembly = build_sample("chair")
    assembly.parameter_records["structural_fea"] = {
        "status": "external_fea",
        "passed": True,
        "detail": "unhashed claim",
    }
    report = evaluate_structural_honesty(assembly)
    assert report.passed is False
    assert any(cause.startswith("fea_hash_missing:") for cause in report.causes)

    assembly.parameter_records["structural_fea"] = {
        "status": "external_fea",
        "passed": True,
        "content_sha256": "a" * 64,
        "detail": "attached FEA summary",
        "applied_load_kg": 80.0,
    }
    ok = evaluate_structural_honesty(assembly)
    assert ok.passed is True
    assert ok.capability_status == "external_fea"


def test_estimated_solver_fea_closes_honesty() -> None:
    assembly = build_sample("chair")
    assembly.parameter_records["structural_fea"] = {
        "status": "estimated",
        "passed": True,
        "content_sha256": "b" * 64,
        "backend": "fea_solid",
        "detail": "hashed estimated solver",
        "applied_load_kg": 30.0,
    }
    report = evaluate_structural_honesty(assembly)
    assert report.passed is True
    assert report.capability_status == "estimated"
    assert report.physical_validation is False


def test_require_structural_false_reports_only() -> None:
    """Reporting only is not verifying.

    A slender post that fails its buckling check, with `require_structural`
    switched off, used to hand back `fab_ready=True`. The gate had looked at
    the findings and then passed regardless of them, which means it judged
    nothing — so it is vacuous, and readiness may only rest on it once that is
    claimed on the record.

    The analytic failure stays visible either way; what changed is that it can
    no longer be silently converted into a clean gate.
    """

    assembly = _slender_post(2.5)
    set_structural_load(assembly, 30.0)
    contract = FabReadyContract(
        gates=["structural_closed"], require_structural=False
    )
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    gate = fab.gates[0]
    assert gate.passed is True                     # the flag stops it failing
    assert gate.evidence.get("passed_analytic") is False
    assert gate.examined == 0 and gate.vacuous     # but it verified nothing
    assert fab.fab_ready is False
    assert "vacuous_gate:structural_closed" in fab.causes

    accepted = FabReadyContract(
        gates=["structural_closed"],
        require_structural=False,
        accepted_vacuous_gates=["structural_closed"],
    )
    assert evaluate_fabrication_readiness(assembly, contract=accepted).fab_ready is True


def test_production_module_forbids_airworthiness_claims() -> None:
    text = Path("src/physical_agent/hardware/structural.py").read_text(
        encoding="utf-8"
    ).lower()
    assert "humanoid" not in text
    assert "biped" not in text
    assert "airworthiness" in text  # listed as not_included
