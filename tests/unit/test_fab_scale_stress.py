"""Part 8: humanoid-scale fab stress fixture (tests/fixtures only)."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.power_architecture import evaluate_power_architecture

from tests.fixtures.fab_scale import (
    apply_missing_export,
    apply_open_electrical_residual,
    apply_undersized_continuous,
    build_fab_scale_fixture,
    fab_scale_structure_spec,
    run_fab_scale_stress,
)


def test_structure_spec_is_morphology_neutral() -> None:
    spec = fab_scale_structure_spec(limb_count=4, segments_per_limb=3)
    blob = str(spec).lower()
    assert "humanoid" not in blob
    assert "pelvis" not in blob
    assert "thigh" not in blob
    assert "biped" not in blob
    assert spec["free_standing"] is True
    assert spec["root_link"] == "base_pad"
    assert len(spec["links"]) == 1 + 1 + 4 * 3  # base + trunk + limbs


def test_fixture_compiles_and_reports_stress_metrics() -> None:
    assembly, meta = build_fab_scale_fixture(
        limb_count=4, segments_per_limb=3, with_drives=True, with_electrical=True
    )
    assert meta["locomotion_claim"] is False
    assert meta["structure"]["degree_of_freedom_count"] >= 12
    metrics = run_fab_scale_stress(assembly, run_hold=False)
    assert metrics.dof_count >= 12
    assert metrics.limb_count == 4
    assert metrics.bom_line_count > 0
    assert metrics.harness_length_m is not None
    assert metrics.harness_length_m > 0
    assert metrics.locomotion_claim is False
    assert metrics.physical_validation is False
    assert metrics.artifact_sha256
    assert "kit_complete" in metrics.fab_ready_by_gate
    # Full fab_ready is not expected from an IR stress graph alone.
    assert metrics.fab_ready is False or metrics.causes == []


def test_known_failure_open_electrical_residual() -> None:
    assembly, _ = build_fab_scale_fixture(with_drives=False)
    apply_open_electrical_residual(assembly)
    contract = FabReadyContract(gates=["interfaces_closed", "harness_closed"])
    report = evaluate_fabrication_readiness(assembly, contract=contract)
    assert report.fab_ready is False
    assert any(
        cause.startswith("electrical_unconnected:") for cause in report.causes
    )


def test_known_failure_undersized_continuous() -> None:
    assembly, _ = build_fab_scale_fixture(with_drives=False)
    apply_undersized_continuous(assembly)
    power = evaluate_power_architecture(assembly, require_continuous_duty=True)
    assert power.passed is False
    assert any(
        cause.startswith("continuous_overload:")
        or cause.startswith("continuous_capacity_missing:")
        or cause.startswith("psu_undersized:")
        for cause in power.causes
    ) or any(
        item.code == "continuous_overload" and not item.passed
        for item in power.findings
    )


def test_known_failure_missing_export() -> None:
    assembly, _ = build_fab_scale_fixture(with_drives=False, with_electrical=False)
    apply_missing_export(assembly)
    contract = FabReadyContract(gates=["exports_present"])
    report = evaluate_fabrication_readiness(assembly, contract=contract)
    assert report.fab_ready is False
    assert any(cause.startswith("unexported_fabricate:") for cause in report.causes)


def test_src_has_no_anthropometry_table_or_product_template() -> None:
    root = Path("src/physical_agent/hardware")
    forbidden = ("anthropometr", "pelvis", "femur", "tibia", "humeral")
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8").lower()
        if any(token in text for token in forbidden):
            offenders.append(str(path))
    assert offenders == []


def test_fixture_package_documents_no_walk_claim() -> None:
    text = Path("tests/fixtures/fab_scale/__init__.py").read_text(encoding="utf-8")
    assert "walk claim" in text.lower() or "locomotion claim" in text.lower()
    assert "tests/" in text or "test-only" in text.lower()
