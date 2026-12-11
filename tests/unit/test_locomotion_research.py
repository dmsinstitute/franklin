"""Part 10: optional locomotion research track (not fab_ready)."""

from __future__ import annotations

from pathlib import Path

import pytest

from physical_agent.hardware.fabrication_readiness import (
    DEFAULT_GATES,
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.locomotion_research import (
    BalanceControllerRequest,
    BalanceControllerResult,
    CentroidalStaticBalanceAdapter,
    NullBalanceAdapter,
    evaluate_locomotion_research,
    register_balance_adapter,
    run_step_schedule,
    set_active_balance_adapter,
    set_friction_id_evidence,
    set_hil_sensor_evidence,
    solve_balance_controller,
)
from physical_agent.hardware.samples import build_sample


def test_not_required_for_fab_ready_and_not_a_default_gate() -> None:
    assert "locomotion" not in DEFAULT_GATES
    assembly = build_sample("chair")
    before = evaluate_fabrication_readiness(
        assembly, contract=FabReadyContract(gates=["packaging_closed", "harness_closed"])
    )
    report = evaluate_locomotion_research(assembly)
    assert report.required_for_fab_ready is False
    assert report.locomotion_qualified is False
    assert report.physical_validation is False
    after = evaluate_fabrication_readiness(
        assembly, contract=FabReadyContract(gates=["packaging_closed", "harness_closed"])
    )
    assert after.fab_ready == before.fab_ready


def test_friction_measured_requires_hash() -> None:
    assembly = build_sample("chair")
    with pytest.raises(ValueError, match="content_sha256"):
        set_friction_id_evidence(assembly, status="measured", coulomb_mu=0.8)
    ok = set_friction_id_evidence(
        assembly,
        status="measured",
        coulomb_mu=0.55,
        content_sha256="d" * 64,
        source="lab slip test",
    )
    assert ok.status == "measured"
    assert ok.physical_validation is False


def test_null_balance_adapter_is_unevaluated_not_walk() -> None:
    assembly = build_sample("chair")
    set_active_balance_adapter(NullBalanceAdapter.adapter_id)
    result = solve_balance_controller(assembly, BalanceControllerRequest(objective="hold"))
    assert result.status == "unevaluated"
    assert result.passed is False
    assert result.locomotion_qualified is False
    assert result.physical_validation is False


def test_centroidal_static_adapter_executes_real_bounded_hold() -> None:
    assembly = build_sample("chair")
    set_active_balance_adapter(CentroidalStaticBalanceAdapter.adapter_id)
    result = solve_balance_controller(assembly, BalanceControllerRequest(objective="hold"))
    assert result.evaluated is True
    assert result.passed is True
    assert result.status == "passed"
    assert result.solver == "scipy.optimize.lsq_linear"
    assert result.support_margin_after_m is not None
    assert result.support_margin_after_m > 0.0
    assert result.locomotion_qualified is False
    assert result.physical_validation is False
    set_active_balance_adapter(NullBalanceAdapter.adapter_id)


def test_known_failure_adapter_cannot_claim_locomotion_qualified() -> None:
    class LyingAdapter:
        adapter_id = "franklin.balance.lying.v1"

        def solve(self, assembly, request):
            return BalanceControllerResult(
                adapter_id=self.adapter_id,
                status="passed",
                passed=True,
                evaluated=True,
                locomotion_qualified=True,
                physical_validation=True,
                detail="lies",
            )

    register_balance_adapter(LyingAdapter())
    set_active_balance_adapter("franklin.balance.lying.v1")
    assembly = build_sample("chair")
    result = solve_balance_controller(assembly)
    assert result.locomotion_qualified is False
    assert result.physical_validation is False
    assert "stripped" in result.detail
    # Restore null for other tests.
    set_active_balance_adapter(NullBalanceAdapter.adapter_id)


def test_step_schedule_requires_phases_or_refuses_unevaluated() -> None:
    assembly = build_sample("chair")
    report = run_step_schedule(assembly, phases=None)
    assert report["evaluated"] is False
    assert report["locomotion_qualified"] is False
    assert report["physical_validation"] is False


def test_hil_missing_by_default_and_hash_required_for_measured() -> None:
    assembly = build_sample("chair")
    report = evaluate_locomotion_research(assembly)
    assert report.hil_sensors.status == "missing"
    with pytest.raises(ValueError, match="content_sha256"):
        set_hil_sensor_evidence(assembly, status="measured")
    set_hil_sensor_evidence(assembly, status="measured", content_sha256="e" * 64, note="bench log")
    again = evaluate_locomotion_research(assembly)
    assert again.hil_sensors.status == "measured"
    assert again.physical_validation is False
    assert again.locomotion_qualified is False


def test_production_module_forbids_morphology_and_walk_claims() -> None:
    text = (
        Path("src/physical_agent/hardware/locomotion_research.py")
        .read_text(encoding="utf-8")
        .lower()
    )
    assert "humanoid" not in text or "no body template" in text
    assert "biped" not in text
    assert "fab_ready" in text
    assert "not required for fab_ready" in text
    assert "locomotion_qualified" in text
