"""The five pieces that close the engineering loop.

Each of these exists because a step of the loop had no tool: predict, correct
the model, hold a design to a standard, cite where a number came from, and
generate more than one candidate.
"""

from __future__ import annotations

import hashlib

import pytest

from physical_agent.hardware.candidates import parameter_grid, search
from physical_agent.hardware.ledger import (
    models_in_question,
    reconcile,
    record_measurement,
    record_prediction,
)
from physical_agent.hardware.maturity import STAGES, evaluate_maturity
from physical_agent.hardware.references import (
    SHELF,
    cite_computation,
    list_cited_computations,
)
from physical_agent.hardware.samples import build_sample

HASH = hashlib.sha256(b"bench log").hexdigest()


# -- ledger ------------------------------------------------------------- #


def test_a_prediction_cannot_be_recorded_after_the_measurement() -> None:
    """Otherwise every score is perfect and the ledger teaches nothing."""

    assembly = build_sample("robot-arm")
    record_measurement(
        assembly, subject="j", quantity="torque_nm", value=1.2, unit="N.m",
        method="bench_test", content_sha256=HASH,
    )
    with pytest.raises(ValueError, match="already been measured"):
        record_prediction(
            assembly, subject="j", quantity="torque_nm", expected=1.2,
            unit="N.m", basis="hindsight",
        )


def test_a_physical_measurement_needs_an_artifact() -> None:
    assembly = build_sample("robot-arm")
    with pytest.raises(ValueError, match="content_sha256"):
        record_measurement(
            assembly, subject="j", quantity="mass_kg", value=1.0, unit="kg",
            method="bench_test",
        )
    # A simulation result is honest without one, and stays estimated.
    measurement = record_measurement(
        assembly, subject="j", quantity="mass_kg", value=1.0, unit="kg",
        method="simulation",
    )
    assert measurement.evidence_status == "estimated"


def test_a_prediction_needs_a_basis_to_be_traceable() -> None:
    assembly = build_sample("robot-arm")
    with pytest.raises(ValueError, match="basis"):
        record_prediction(
            assembly, subject="j", quantity="q", expected=1.0, unit="m", basis="  ",
        )


def test_a_missed_prediction_names_its_direction() -> None:
    """Optimistic and conservative are not equally urgent."""

    assembly = build_sample("robot-arm")
    record_prediction(
        assembly, subject="j", quantity="torque_nm", expected=2.0, unit="N.m",
        basis="model_a",
    )
    record_measurement(
        assembly, subject="j", quantity="torque_nm", value=1.2, unit="N.m",
        method="bench_test", content_sha256=HASH,
    )
    item = reconcile(assembly).reconciliations[0]
    assert not item.held
    assert item.direction == "optimistic"
    assert item.relative_error == pytest.approx(-0.4)


def test_one_measurement_puts_every_prediction_on_that_model_in_question() -> None:
    """The point of a basis: a bench test invalidates a set, not a number."""

    assembly = build_sample("robot-arm")
    for subject, expected in (("a", 2.0), ("b", 1.1), ("c", 0.7)):
        record_prediction(
            assembly, subject=subject, quantity="torque_nm", expected=expected,
            unit="N.m", basis="shared_model",
        )
    record_prediction(
        assembly, subject="d", quantity="torque_nm", expected=1.0, unit="N.m",
        basis="other_model",
    )
    record_measurement(
        assembly, subject="a", quantity="torque_nm", value=1.2, unit="N.m",
        method="bench_test", content_sha256=HASH,
    )

    suspects = models_in_question(assembly)
    assert [item.basis for item in suspects] == ["shared_model"]
    # b and c were never measured, and are now resting on a model that failed.
    assert suspects[0].unverified_dependents == ["b::torque_nm", "c::torque_nm"]


def test_units_must_match_before_a_prediction_is_scored() -> None:
    assembly = build_sample("robot-arm")
    record_prediction(
        assembly, subject="j", quantity="m", expected=1.0, unit="kg",
        basis="model",
    )
    record_measurement(
        assembly, subject="j", quantity="m", value=1000.0, unit="g",
        method="inspection", content_sha256=HASH,
    )
    with pytest.raises(ValueError, match="Normalise to SI"):
        reconcile(assembly)


# -- maturity ----------------------------------------------------------- #


def test_a_stage_is_a_contract_that_tightens() -> None:
    assembly = build_sample("desk")
    counts = [len(evaluate_maturity(assembly, stage).gaps) for stage in STAGES]
    assert counts == sorted(counts), "a later stage cannot demand less"
    assert counts[0] < counts[-1]


def test_a_passive_structure_is_legitimately_complete_at_concept() -> None:
    """Blocking a concept on a missing datasheet stops the work that decides
    whether the datasheet is worth chasing."""

    assert evaluate_maturity(build_sample("desk"), "concept").passed


def test_a_missing_continuous_rating_blocks_a_driven_design() -> None:
    report = evaluate_maturity(build_sample("robot-arm"), "concept")
    assert not report.passed
    codes = {gap.quantity for gap in report.gaps}
    assert codes == {"continuous_torque"}
    assert all(gap.because for gap in report.gaps), "a gap must say why it matters"


def test_an_unknown_stage_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown stage"):
        evaluate_maturity(build_sample("desk"), "shipped")  # type: ignore[arg-type]


# -- references --------------------------------------------------------- #


def test_a_citation_without_assumptions_is_refused() -> None:
    """A formula copied without its conditions is how a correct equation
    produces a wrong design."""

    assembly = build_sample("robot-arm")
    with pytest.raises(ValueError, match="assumptions"):
        cite_computation(
            assembly, subject="shaft", quantity="stress_pa", value=1.0, unit="Pa",
            reference_id="roark", locator="table 8.1", assumptions=[],
        )


def test_a_licensed_work_cannot_be_quoted() -> None:
    assembly = build_sample("robot-arm")
    assert SHELF["roark"].licence == "licensed"
    with pytest.raises(ValueError, match="never the source text"):
        cite_computation(
            assembly, subject="shaft", quantity="stress_pa", value=1.0, unit="Pa",
            reference_id="roark", locator="table 8.1",
            assumptions=["small deflection"], excerpt="Any verbatim text at all.",
        )


def test_the_public_domain_handbook_may_be_quoted_briefly() -> None:
    assembly = build_sample("robot-arm")
    assert SHELF["nasa_se"].licence == "public_domain"
    citation = cite_computation(
        assembly, subject="programme", quantity="gate_count", value=7, unit="count",
        reference_id="nasa_se", locator="section 6.7",
        assumptions=["applies to a project lifecycle"],
        excerpt="Technical reviews are conducted at key points.",
    )
    assert citation.excerpt
    # Cited is never measured: it is somebody else's number.
    assert citation.evidence_status == "declared"


def test_a_citation_needs_a_locator_somebody_could_look_up() -> None:
    assembly = build_sample("robot-arm")
    with pytest.raises(ValueError, match="locator"):
        cite_computation(
            assembly, subject="s", quantity="q", value=1.0, unit="Pa",
            reference_id="shigley", locator="   ", assumptions=["static"],
        )


def test_citing_the_same_quantity_twice_replaces_rather_than_duplicates() -> None:
    assembly = build_sample("robot-arm")
    for value in (1.0, 2.0):
        cite_computation(
            assembly, subject="s", quantity="q", value=value, unit="Pa",
            reference_id="shigley", locator="6-8", assumptions=["static"],
        )
    citations = list_cited_computations(assembly)
    assert len(citations) == 1
    assert citations[0].value == 2.0


# -- candidates --------------------------------------------------------- #


def _section(parameters: dict) -> dict:
    width, thickness = parameters["width_m"], parameters["thick_m"]
    second_moment = width * thickness**3 / 12.0
    tip = 1000.0 * 0.4**3 / (3 * 69e9 * second_moment)
    violations = []
    if tip > 0.001:
        violations.append(
            {"code": "deflection", "measured": tip, "required": 0.001}
        )
    return {
        "violations": violations,
        "objective": width * thickness * 0.4 * 2700,
        "detail": {"tip_m": tip},
    }


def test_a_search_ranks_feasible_first_then_by_objective() -> None:
    report = search(
        {"width_m": [0.03, 0.05, 0.08], "thick_m": [0.012, 0.02, 0.03, 0.04]},
        _section,
        objective_name="mass_kg",
    )
    feasible = report.feasible
    assert feasible, "the space should contain at least one workable section"
    assert report.candidates[0].feasible
    masses = [item.objective for item in feasible]
    assert masses == sorted(masses), "feasible candidates rank by objective"
    # An infeasible candidate never outranks a feasible one however light.
    assert min(masses) > min(
        item.objective for item in report.candidates if not item.feasible
    )


def test_the_rejected_set_says_which_constraint_was_binding() -> None:
    """A search that returns only its winner throws away the design space."""

    report = search(
        {"width_m": [0.03], "thick_m": [0.004, 0.006, 0.008]}, _section
    )
    assert report.binding_constraints == {"deflection": 3}
    assert not report.feasible


def test_a_candidate_that_raises_does_not_end_the_search() -> None:
    report = search({"x": [1, 0, 2]}, lambda parameters: 1 / parameters["x"])
    assert report.evaluated == 3
    assert sum(1 for item in report.candidates if item.error) == 1


def test_the_same_search_ranks_identically_twice() -> None:
    space = {"width_m": [0.03, 0.05], "thick_m": [0.012, 0.02]}
    first = search(space, _section).as_dict()
    second = search(space, _section).as_dict()
    assert first["artifact_sha256"] == second["artifact_sha256"]


def test_an_empty_parameter_axis_is_refused_rather_than_skipped() -> None:
    with pytest.raises(ValueError, match="no values"):
        parameter_grid({"width_m": []})
