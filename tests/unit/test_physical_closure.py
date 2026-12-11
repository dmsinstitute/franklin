"""The world must be able to win, and winning must cost the design something.

Franklin could already score a prediction against a measurement. What it could
not do was let the result matter: contradicted models kept their evidence,
gates stayed closed, and ``physical_validation`` was false by construction
rather than by circumstance. These tests pin the two directions — a
contradiction invalidates, and an agreement qualifies only under a high bar.
"""

from __future__ import annotations

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart
from physical_agent.hardware.closure import (
    BenchAdapter,
    ClosureError,
    SimulatedAdapter,
    close_the_loop,
    declare_dependency,
    evaluate_closure,
    take_reading,
)
from physical_agent.hardware.evidence import attach_evidence
from physical_agent.hardware.ledger import record_prediction
from physical_agent.hardware.solids import Solid, Transform

PREDICTED_M = 0.00019
TOLERANCE_M = 0.00002


def _assembly(name: str) -> Assembly:
    part = CatalogPart(
        id="beam", name="beam", category="structure", standard="x",
        material="6061-T6 aluminium",
        solids=[Solid(shape="box", size_m=(0.3, 0.02, 0.02),
                      material="6061-T6 aluminium")])
    assembly = Assembly(id=name, name=name, free_standing=False)
    assembly.add("beam", part, world_transform=Transform())
    return assembly


def _reading(value: float, *, digest: str, method: str = "bench_test") -> dict:
    return {"value": value, "unit": "m", "uncertainty": 1e-6,
            "content_sha256": digest * 64, "method": method, "source": "gauge"}


def _predict(assembly: Assembly) -> None:
    record_prediction(assembly, subject="beam", quantity="tip_deflection_m",
                      expected=PREDICTED_M, unit="m", basis="CalculiX",
                      tolerance=TOLERANCE_M)


def test_a_contradiction_invalidates_evidence_and_reopens_gates() -> None:
    """The direction no system does by accident: less qualified than before."""

    assembly = _assembly("a")
    attach_evidence(assembly, {
        "id": "stiffness_fea", "kind": "structural_fea", "status": "external_fea",
        "subject": "beam", "value": PREDICTED_M, "unit": "m",
        "content_sha256": "a" * 64, "gates": ["structural_closed"],
        "source": "CalculiX"})
    declare_dependency(assembly, evidence_id="stiffness_fea", subject="beam",
                       quantity="tip_deflection_m")
    _predict(assembly)

    bench = BenchAdapter({("beam", "tip_deflection_m"): _reading(0.00031, digest="b")})
    for _ in range(3):
        take_reading(assembly, bench, subject="beam", quantity="tip_deflection_m")

    report = close_the_loop(assembly)
    assert report["contradicted"] == ["beam::tip_deflection_m"]
    assert [item["evidence_id"] for item in report["invalidated_evidence"]] == [
        "stiffness_fea"
    ]
    assert report["reopened_gates"] == ["structural_closed"]


def test_agreement_alone_does_not_qualify() -> None:
    """One reading is an anecdote; reliability is a claim about spread."""

    assembly = _assembly("b")
    _predict(assembly)
    bench = BenchAdapter({("beam", "tip_deflection_m"): _reading(0.000193, digest="c")})
    take_reading(assembly, bench, subject="beam", quantity="tip_deflection_m")

    closure = evaluate_closure(assembly, subject="beam", quantity="tip_deflection_m")
    assert closure.verdict == "insufficient"
    assert closure.physical_validation is False
    assert any("replicate" in reason for reason in closure.reasons)


def test_enough_agreeing_physical_replicates_do_qualify() -> None:
    assembly = _assembly("c")
    _predict(assembly)
    bench = BenchAdapter({("beam", "tip_deflection_m"): _reading(0.000193, digest="c")})
    for _ in range(3):
        take_reading(assembly, bench, subject="beam", quantity="tip_deflection_m")

    closure = evaluate_closure(assembly, subject="beam", quantity="tip_deflection_m")
    assert closure.verdict == "closed"
    assert closure.physical_validation is True


def test_a_simulator_cannot_close_a_claim() -> None:
    """Perfect agreement, many replicates, and still refused.

    A simulator agreeing with the model that produced it is a consistency
    check. Letting it close a claim would make physical_validation reachable
    without touching hardware, which is the one thing it must never mean.
    """

    assembly = _assembly("d")
    _predict(assembly)
    simulated = SimulatedAdapter({
        ("beam", "tip_deflection_m"): _reading(PREDICTED_M, digest="d",
                                               method="simulation")})
    for _ in range(5):
        take_reading(assembly, simulated, subject="beam",
                     quantity="tip_deflection_m")

    closure = evaluate_closure(assembly, subject="beam", quantity="tip_deflection_m")
    assert closure.verdict == "insufficient"
    assert closure.physical_validation is False
    assert any("did not touch hardware" in reason for reason in closure.reasons)


def test_a_measurement_without_a_prediction_cannot_close() -> None:
    """Predicting after the fact scores perfectly and teaches nothing."""

    assembly = _assembly("e")
    bench = BenchAdapter({("beam", "tip_deflection_m"): _reading(0.000193, digest="c")})
    for _ in range(3):
        take_reading(assembly, bench, subject="beam", quantity="tip_deflection_m")
    closure = evaluate_closure(assembly, subject="beam", quantity="tip_deflection_m")
    assert closure.verdict == "insufficient"
    assert any("no prediction" in reason for reason in closure.reasons)


def test_a_bench_reading_without_provenance_is_refused() -> None:
    assembly = _assembly("f")
    bench = BenchAdapter({("beam", "tip_deflection_m"): {
        "value": 0.00019, "unit": "m", "method": "bench_test"}})
    with pytest.raises(ClosureError, match="content_sha256"):
        take_reading(assembly, bench, subject="beam", quantity="tip_deflection_m")
