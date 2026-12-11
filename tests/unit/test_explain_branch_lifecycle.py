"""Traceability, branching, lifecycle, and retrieval."""

from __future__ import annotations

import hashlib

import pytest

from physical_agent.hardware.branching import (
    branch,
    change_log,
    diff,
    merge,
    record_change,
)
from physical_agent.hardware.explain import explain
from physical_agent.hardware.ledger import record_measurement
from physical_agent.hardware.lifecycle import (
    archard_wear,
    check_service_access,
    check_supply,
    ingest_telemetry,
    set_supply_status,
    sliding_distance_m,
)
from physical_agent.hardware.retrieval import (
    cite_from_search,
    missing_from_corpus,
    search,
)
from physical_agent.hardware.samples import build_sample

HASH = hashlib.sha256(b"log").hexdigest()


def _ratio(assembly, joint: str = "turret") -> float:
    return next(
        item["ratio"]
        for item in assembly.parameter_records["drives"]
        if item["joint"] == joint
    )


# -- explain ------------------------------------------------------------ #


def test_a_mass_traces_back_to_volume_and_density() -> None:
    assembly = build_sample("robot-arm")
    tree = explain(assembly, assembly.instances[2].instance_id, "mass_kg")
    quantities = {item.quantity for item in tree.walk()}
    assert {"mass_kg", "volume_m3", "density_kg_m3"} <= quantities


def test_the_weakest_link_is_the_input_worth_arguing_with() -> None:
    """A chain is only as good as its worst leaf, not its headline value."""

    assembly = build_sample("robot-arm")
    tree = explain(assembly, assembly.instances[2].instance_id, "mass_kg")
    weakest = tree.weakest()
    assert weakest is not None
    assert weakest.quantity in {"density_kg_m3", "volume_m3"}


def test_a_measurement_outranks_the_model_and_keeps_it_visible() -> None:
    assembly = build_sample("robot-arm")
    name = assembly.instances[2].instance_id
    record_measurement(
        assembly, subject=name, quantity="mass_kg", value=0.191, unit="kg",
        method="inspection", content_sha256=HASH,
    )
    tree = explain(assembly, name, "mass_kg")
    assert tree.value == pytest.approx(0.191)
    assert tree.evidence == "measured"
    # The model it disagrees with is still shown, which is the useful part.
    assert tree.inputs and tree.inputs[0].relation == "volume x density"


def test_an_unregistered_quantity_says_so_rather_than_guessing() -> None:
    tree = explain(build_sample("robot-arm"), "turret", "vibration")
    assert tree.evidence == "missing"
    assert "no registered explainer" in tree.detail


def test_explaining_something_absent_is_not_an_error() -> None:
    tree = explain(build_sample("robot-arm"), "nope", "mass_kg")
    assert tree.evidence == "missing"


# -- branching ---------------------------------------------------------- #


def test_a_branch_is_independent_of_its_parent() -> None:
    base = build_sample("robot-arm")
    other = branch(base, "other")
    for record in other.parameter_records["drives"]:
        record["ratio"] = 99.0
    assert _ratio(base) != 99.0


def test_changes_on_different_facets_merge_cleanly() -> None:
    base = build_sample("robot-arm")
    ours, theirs = branch(base, "ours"), branch(base, "theirs")
    ours.requirement_records.append(
        {"id": "reach", "kind": "joint_travel_min", "value": 0.3,
         "subject": "turret", "target_m": None, "note": "", "enabled": True}
    )
    for record in theirs.parameter_records["drives"]:
        if record["joint"] == "turret":
            record["ratio"] = 30.0

    merged, report = merge(base, ours, theirs)
    assert report.ok
    assert _ratio(merged) == 30.0
    assert any(item.get("id") == "reach" for item in merged.requirement_records)


def test_a_merge_keeps_list_order_so_digests_do_not_shift() -> None:
    base = build_sample("robot-arm")
    ours, theirs = branch(base, "ours"), branch(base, "theirs")
    for record in theirs.parameter_records["drives"]:
        if record["joint"] == "turret":
            record["ratio"] = 30.0
    merged, _ = merge(base, ours, theirs)
    assert [item["joint"] for item in merged.parameter_records["drives"]] == [
        item["joint"] for item in base.parameter_records["drives"]
    ]


def test_both_branches_changing_one_thing_differently_is_a_conflict() -> None:
    base = build_sample("robot-arm")
    ours, theirs = branch(base, "ours"), branch(base, "theirs")
    for assembly, value in ((ours, 25.0), (theirs, 40.0)):
        for record in assembly.parameter_records["drives"]:
            if record["joint"] == "turret":
                record["ratio"] = value

    merged, report = merge(base, ours, theirs)
    assert not report.ok
    assert report.conflicts[0].key == "turret"
    # A partial merge is worse than none, so ours comes back untouched.
    assert _ratio(merged) == 25.0


def test_the_same_change_on_both_sides_is_agreement_not_conflict() -> None:
    base = build_sample("robot-arm")
    ours, theirs = branch(base, "ours"), branch(base, "theirs")
    for assembly in (ours, theirs):
        for record in assembly.parameter_records["drives"]:
            if record["joint"] == "turret":
                record["ratio"] = 25.0
    _, report = merge(base, ours, theirs)
    assert report.ok
    assert report.concurrent_agreements == ["drive:turret"]


def test_a_change_record_needs_a_reason() -> None:
    assembly = build_sample("robot-arm")
    with pytest.raises(ValueError, match="state why"):
        record_change(assembly, change_id="x", reason="   ", changes=[])


def test_a_change_record_names_its_re_verification_scope() -> None:
    base = build_sample("robot-arm")
    edited = branch(base, "edited")
    for record in edited.parameter_records["drives"]:
        if record["joint"] == "turret":
            record["ratio"] = 30.0
    record = record_change(
        edited, change_id="ECO-1", reason="raise turret reduction",
        changes=diff(base, edited),
    )
    assert "drive sizing" in record.reverify
    assert len(change_log(edited)) == 1


# -- lifecycle ---------------------------------------------------------- #


def test_a_dry_contact_wears_orders_of_magnitude_faster_than_a_lubricated_one() -> None:
    distance = sliding_distance_m(stroke_m=0.3, cycles=1e6)
    dry = archard_wear(
        subject="rail", pair="steel_on_steel_dry", normal_load_n=200.0,
        sliding_distance_m=distance, contact_area_m2=2e-4, allowable_depth_m=50e-6,
    )
    wet = archard_wear(
        subject="rail", pair="steel_on_steel_lubricated", normal_load_n=200.0,
        sliding_distance_m=distance, contact_area_m2=2e-4, allowable_depth_m=50e-6,
    )
    assert dry.volume_loss_m3 > 1000 * wet.volume_loss_m3
    assert dry.verdict == "worn_out"


def test_wear_without_an_allowance_is_unquantified_not_passing() -> None:
    estimate = archard_wear(
        subject="r", pair="steel_on_bronze", normal_load_n=10.0,
        sliding_distance_m=100.0,
    )
    assert estimate.verdict == "unquantified"


def test_an_unknown_contact_pair_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown contact pair"):
        archard_wear(
            subject="r", pair="unobtainium_on_steel", normal_load_n=1.0,
            sliding_distance_m=1.0,
        )


def test_an_obsolete_part_with_no_second_source_blocks() -> None:
    assembly = build_sample("robot-arm")
    set_supply_status(assembly, instance_id="motor_base", status="obsolete")
    set_supply_status(
        assembly, instance_id="motor_elbow", status="last_time_buy",
        second_sources=["alt-1"],
    )
    report = check_supply(assembly)
    assert not report["passed"]
    assert report["blocking"] == ["motor_base"]


def test_parts_nobody_checked_are_reported_not_assumed_available() -> None:
    report = check_supply(build_sample("robot-arm"))
    assert report["unchecked"]
    assert "never checked" in report["detail"]


def test_service_access_names_what_a_part_fouls_on_the_way_out() -> None:
    assembly = build_sample("robot-arm")
    report = check_service_access(assembly, "column", direction=(0.0, 0.0, 1.0))
    assert not report["ok"]
    assert report["blocked_by"]


def test_service_access_refuses_a_zero_direction() -> None:
    with pytest.raises(ValueError, match="non-zero"):
        check_service_access(
            build_sample("robot-arm"), "column", direction=(0.0, 0.0, 0.0)
        )


def test_telemetry_becomes_repeats_and_therefore_a_spread() -> None:
    assembly = build_sample("robot-arm")
    report = ingest_telemetry(
        assembly, subject="turret", quantity="torque_nm",
        samples=[1.9, 2.1, 2.0, 2.2, 1.8], unit="N.m",
        content_sha256=HASH, source="run-42",
    )
    assert report["ingested"] == 5
    assert report["reliability"]["runs"] == 5
    assert report["reliability"]["verdict"] == "repeatable"


def test_an_empty_telemetry_stream_is_refused() -> None:
    with pytest.raises(ValueError, match="not a measurement"):
        ingest_telemetry(
            build_sample("robot-arm"), subject="j", quantity="q", samples=[],
            unit="m", content_sha256=HASH,
        )


# -- retrieval ---------------------------------------------------------- #


def test_a_standard_is_retrievable_with_the_locator_a_citation_needs() -> None:
    report = search("M6 clearance hole diameter")
    assert report.passages
    best = report.passages[0]
    assert best.kind == "standard"
    assert "ISO 273" in best.locator


def test_a_query_aimed_at_a_licensed_work_says_it_is_not_here() -> None:
    """Answering from the wrong source is worse than admitting the gap."""

    assert missing_from_corpus("Roark flat plate formula") == ["roark"]
    assert "shigley" in missing_from_corpus("shigley endurance limit")


def test_retrieval_is_deterministic() -> None:
    first = search("bearing L10 life exponent").as_dict()
    second = search("bearing L10 life exponent").as_dict()
    assert first["artifact_sha256"] == second["artifact_sha256"]


def test_cite_from_search_refuses_when_nothing_matched() -> None:
    report = cite_from_search(
        build_sample("robot-arm"), subject="x", quantity="y", value=1.0,
        unit="m", query="zzzq qqxz vbnmzx", assumptions=["a"],
    )
    assert not report["ok"]
    assert "no locator" in report["detail"]


def test_cite_from_search_attaches_a_real_locator() -> None:
    report = cite_from_search(
        build_sample("robot-arm"), subject="bolt", quantity="clearance_m",
        value=0.0066, unit="m", query="M6 clearance hole diameter",
        assumptions=["normal fit series"],
    )
    assert report["ok"]
    assert "ISO 273" in report["citation"]["locator"]
    assert report["citation"]["evidence_status"] == "declared"
