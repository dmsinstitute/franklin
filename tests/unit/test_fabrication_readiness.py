"""Part 0: fabrication readiness gates vs kit-only build_ready."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.assembly_build import (
    assembly_bill_of_materials,
    write_assembly_build_package,
)
from physical_agent.hardware.catalogue import CatalogPart, Port, hobby_servo
from physical_agent.hardware.fabrication_readiness import (
    GateResult,
    FabReadyContract,
    evaluate_fabrication_readiness,
    set_fab_ready_contract,
)
from physical_agent.hardware.robotics import Drive, set_drives
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Solid, Transform


def _printed_bracket() -> CatalogPart:
    return CatalogPart(
        id="printed_bracket_test",
        name="Printed bracket",
        category="printed",
        standard="FFF printable bracket",
        material="ABS",
        solids=[Solid(shape="box", size_m=(0.04, 0.04, 0.01))],
        ports=[
            Port(id="hole_a", kind="clearance_hole", designation="M3"),
        ],
        parameters={"builder": "printed", "procurement": "fabricate"},
    )


def test_kit_ready_chair_is_not_fab_ready() -> None:
    assembly = build_sample("chair")
    report = evaluate_fabrication_readiness(assembly)
    payload = report.as_dict()
    assert payload["schema"] == "franklin.fabrication_readiness.v1"
    assert payload["artifact_sha256"]
    assert payload["physical_validation"] is False
    assert "locomotion" in payload["note"].lower() or "walking" in payload["note"].lower()
    # Kit may or may not be complete; fab_ready must not follow kit alone.
    if payload["build_ready"]:
        assert payload["fab_ready"] is False
    assert payload["fab_ready"] is False
    assert "fab_process_missing" in payload["causes"]


def test_known_failure_missing_continuous_rating() -> None:
    assembly = build_sample("chair")
    set_drives(
        assembly,
        [
            Drive(
                joint="seat",
                motor="servo",
                rated_torque_nm=1.0,
                rated_torque_status="declared",
                continuous_torque_status="missing",
            )
        ],
    )
    # Narrow contract so continuous is the failing evidence gate under test.
    contract = FabReadyContract(
        gates=["evidence_status"],
        require_continuous_evidence=True,
    )
    report = evaluate_fabrication_readiness(assembly, contract=contract)
    assert report.fab_ready is False
    assert any(
        cause.startswith("continuous_torque_missing:") for cause in report.causes
    )


def test_known_failure_unexported_fabricate_part() -> None:
    assembly = Assembly(id="print_demo", name="print demo")
    assembly.add(
        "bracket",
        _printed_bracket(),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    contract = FabReadyContract(gates=["exports_present"])
    report = evaluate_fabrication_readiness(assembly, contract=contract)
    assert report.fab_ready is False
    assert "unexported_fabricate:bracket" in report.causes

    assembly.parameter_records["exports"] = {
        "bracket": {"stl_sha256": "a" * 64},
    }
    report2 = evaluate_fabrication_readiness(assembly, contract=contract)
    assert report2.fab_ready is True


def test_known_failure_open_electrical_net() -> None:
    assembly = Assembly(id="elec_demo", name="elec demo")
    servo = hobby_servo()
    assembly.add(
        "servo",
        servo,
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    contract = FabReadyContract(gates=["interfaces_closed"], allowed_open_holes=[])
    # Servo has electrical role but no nets → unconnected.
    report = evaluate_fabrication_readiness(assembly, contract=contract)
    assert report.fab_ready is False
    assert any(
        cause.startswith("electrical_unconnected:") for cause in report.causes
    )


def test_known_failure_unmated_fastener_hole() -> None:
    assembly = Assembly(id="hole_demo", name="hole demo")
    assembly.add(
        "bracket",
        _printed_bracket(),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    contract = FabReadyContract(gates=["interfaces_closed"])
    report = evaluate_fabrication_readiness(assembly, contract=contract)
    assert report.fab_ready is False
    assert "unmated_fastener_hole:bracket.hole_a" in report.causes

    set_fab_ready_contract(
        assembly,
        FabReadyContract(
            gates=["interfaces_closed"],
            allowed_open_holes=["bracket.hole_a"],
        ),
    )
    report2 = evaluate_fabrication_readiness(assembly)
    # The waiver does its job: the open-hole cause is gone.
    assert "unmated_fastener_hole:bracket.hole_a" not in report2.causes
    # But a lone bracket has no mates and no electrical roles, so
    # `interfaces_closed` examined nothing. Since gates now report what they
    # inspected, passing on an empty population no longer confers fab_ready —
    # it is recorded as vacuous instead.
    gate = next(item for item in report2.gates if item.id == "interfaces_closed")
    assert gate.passed and gate.examined == 0 and gate.vacuous
    assert report2.fab_ready is False
    assert "vacuous_gate:interfaces_closed" in report2.causes

    # Claiming the vacuity on the record is the sanctioned escape, and it is
    # the only one: there is no way to get the tick without either something
    # to inspect or a statement that there is nothing to inspect.
    set_fab_ready_contract(
        assembly,
        FabReadyContract(
            gates=["interfaces_closed"],
            allowed_open_holes=["bracket.hole_a"],
            accepted_vacuous_gates=["interfaces_closed"],
        ),
    )
    report3 = evaluate_fabrication_readiness(assembly)
    assert report3.fab_ready is True


def test_build_package_separates_build_ready_and_fab_ready(tmp_path: Path) -> None:
    assembly = build_sample("chair")
    bom = assembly_bill_of_materials(assembly)
    assert "fab_ready" in bom
    assert bom["fab_ready"] is False
    assert "kit" in bom["disclaimer"].lower() or "fab_ready" in bom["disclaimer"]

    out = write_assembly_build_package(assembly, tmp_path / "pkg")
    assert out["manifest"]["fab_ready"] is False
    assert "fab_ready" in out["manifest"]
    assert (tmp_path / "pkg" / "fabrication_readiness.json").is_file()
    readiness = out["fabrication_readiness"]
    assert readiness["artifact_sha256"]
    assert readiness["fab_ready"] is False


def test_all_gates_can_pass_with_explicit_records() -> None:
    assembly = Assembly(id="ready_demo", name="ready")
    assembly.add(
        "bracket",
        _printed_bracket(),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.parameter_records["exports"] = {
        "bracket": {"stl_sha256": "b" * 64},
    }
    assembly.parameter_records["fab_process"] = {
        "status": "declared",
        "steps": [{"op": "print", "instance": "bracket"}, {"op": "inspect"}],
    }
    set_fab_ready_contract(
        assembly,
        FabReadyContract(
            gates=[
                "kit_complete",
                "interfaces_closed",
                "exports_present",
                "evidence_status",
                "process_complete",
                "packaging_closed",
                "harness_closed",
                "structural_closed",
                "power_closed",
                "traveler_closed",
            ],
            require_continuous_evidence=True,
            allowed_open_holes=["bracket.hole_a"],
            # A single printed bracket genuinely has no interfaces, no drives,
            # no movable joints, no harness and no power rails. Five of these
            # ten gates therefore inspect nothing, and saying so on the record
            # is the only way to earn their tick.
            #
            # This test was failing before gates reported what they examined:
            # the vacuity mechanism already flagged packaging/harness/power on
            # this fixture and the expectation was never updated. Its name
            # promised that all gates *can* pass, which on one bracket was
            # never true.
            accepted_vacuous_gates=[
                "interfaces_closed",
                "evidence_status",
                "packaging_closed",
                "harness_closed",
                "power_closed",
            ],
        ),
    )
    report = evaluate_fabrication_readiness(assembly)
    assert report.build_ready is True
    assert report.fab_ready is True
    assert report.causes == []
    assert report.artifact_sha256

    # The gates that did have something to inspect say how much.
    examined = {item.id: item.examined for item in report.gates}
    assert examined["kit_complete"] == 1          # one BOM line
    assert examined["exports_present"] == 1       # one fabricate instance
    assert examined["process_complete"] == 2      # two process steps
    assert examined["traveler_closed"] > 0
    # And the ones that did not are recorded as vacuous rather than clean.
    vacuous = {item.id for item in report.gates if item.vacuous}
    assert "evidence_status" in vacuous
    assert "interfaces_closed" in vacuous


def test_production_module_forbids_morphology_branding() -> None:
    text = Path(
        "src/physical_agent/hardware/fabrication_readiness.py"
    ).read_text(encoding="utf-8").lower()
    assert "humanoid" not in text
    assert "biped" not in text


def test_a_gate_cannot_pass_without_saying_what_it_examined() -> None:
    """Vacuity is opt-out, not opt-in.

    The hand-set `vacuous` flag did not scale: it was added after the
    folding-arm quadcopter incident and applied to the two gates that failed
    that day. Seven of the twelve never set it, so `evidence_status` could
    report "no drives or drive stacks declared", pass, and never be flagged —
    on a quadcopter, whose motors are its drives.

    The bug was not in those runners. It was that a new gate is one forgetful
    author away from handing out a free tick. Constructing a passing gate that
    cannot say what it inspected is now impossible.
    """

    with pytest.raises(ValidationError, match="without reporting how many"):
        GateResult(id="evidence_status", passed=True, detail="looks fine")

    # Either say what you looked at...
    counted = GateResult(id="evidence_status", passed=True, examined=3)
    assert not counted.vacuous
    # ...or say there was nothing to look at.
    declared = GateResult(id="evidence_status", passed=True, vacuous=True)
    assert declared.vacuous
    # A failing gate need not: it is not claiming anything.
    GateResult(id="evidence_status", passed=False, causes=["x"])


def test_examining_nothing_derives_vacuity_without_the_author_thinking_of_it() -> None:
    gate = GateResult(id="supply_closed", passed=True, examined=0)
    assert gate.vacuous, "a gate that inspected nothing has proven nothing"
    assert GateResult(id="supply_closed", passed=True, examined=1).vacuous is False


def test_negative_examined_counts_are_refused() -> None:
    with pytest.raises(ValidationError, match="negative examined"):
        GateResult(id="kit_complete", passed=True, examined=-1)


def test_evidence_status_does_not_call_missing_evidence_present() -> None:
    """A disabled check is not a passed check.

    Found on the drone. With `require_continuous_evidence=False` the gate
    inspected four rotor drives whose `continuous_torque_status` was
    "missing" and reported "continuous evidence present". That is `missing`
    promoting itself to verified, which the evidence vocabulary forbids.

    `examined` now counts subjects the gate formed a judgement about, so
    switching the requirement off makes the gate vacuous rather than clean.
    """

    from physical_agent.hardware.robotics import Drive, set_drives

    assembly = Assembly(id="rotors", name="rotors")
    assembly.add("bracket", _printed_bracket())
    set_fab_ready_contract(
        assembly,
        FabReadyContract(
            gates=["evidence_status"], require_continuous_evidence=False
        ),
    )

    set_drives(assembly, [Drive(joint=f"rotor_{i}", motor=f"motor_{i}")
                          for i in (1, 2, 3, 4)])
    report = evaluate_fabrication_readiness(assembly)
    gate = next(item for item in report.gates if item.id == "evidence_status")
    assert gate.passed
    assert gate.examined == 0, "no drive carried evidence, so none was verified"
    assert gate.vacuous
    assert "not verified" in gate.detail or "reported, not verified" in gate.detail
    assert "present" not in gate.detail.split(";")[0]

    # Real manufacturer evidence is what makes the gate mean something.
    set_drives(assembly, [Drive(joint=f"rotor_{i}", motor=f"motor_{i}",
                                continuous_torque_nm=0.42,
                                continuous_torque_status="manufacturer")
                          for i in (1, 2, 3, 4)])
    report2 = evaluate_fabrication_readiness(assembly)
    gate2 = next(item for item in report2.gates if item.id == "evidence_status")
    assert gate2.passed and gate2.examined == 4 and not gate2.vacuous
    assert "continuous evidence present" in gate2.detail


def test_disabling_a_check_never_produces_a_clean_gate() -> None:
    """The property behind every fix in this family.

    Each `require_*` flag exists so a shop kit can close mechanical work before
    electrical, or ship a subsystem without a structural release. None of them
    were meant to convert an unperformed check into a passed one — but that is
    what they did, because a gate reported `passed=True` with no record of
    whether it had judged anything.

    The invariant: switching a requirement off may stop a gate *failing*. It
    may never let the gate count unjudged subjects as evidence. Concretely, a
    design whose parts were never screened and never sourced must not come back
    with two clean gates.
    """

    assembly = Assembly(id="unscreened", name="unscreened")
    assembly.add("bracket", _printed_bracket())
    set_fab_ready_contract(
        assembly,
        FabReadyContract(
            gates=["dfm_closed", "supply_closed"],
            require_dfm_reviews=False,     # unreviewed parts do not fail
            require_supply_checks=False,   # unchecked parts do not fail
        ),
    )
    report = evaluate_fabrication_readiness(assembly)
    gates = {item.id: item for item in report.gates}

    # Neither gate fails — that is what the flags are for.
    assert gates["dfm_closed"].passed
    assert gates["supply_closed"].passed
    # But neither judged anything, so neither is evidence, and fab_ready does
    # not rest on them.
    assert gates["dfm_closed"].examined == 0 and gates["dfm_closed"].vacuous
    assert gates["supply_closed"].examined == 0 and gates["supply_closed"].vacuous
    assert report.fab_ready is False
    assert "vacuous_gate:dfm_closed" in report.causes
    assert "vacuous_gate:supply_closed" in report.causes


def test_every_default_gate_reports_a_count_or_claims_vacuity() -> None:
    """No gate may return a passing verdict that says nothing about its work.

    A structural test rather than a per-gate one: new gates are added over
    time, and the failure this family came from was a runner that simply never
    thought about vacuity. Enumerating the gates here means a new one cannot
    join the default set without meeting the contract.
    """

    from physical_agent.hardware.fabrication_readiness import DEFAULT_GATES

    assembly = build_sample("chair")
    set_fab_ready_contract(assembly, FabReadyContract(gates=list(DEFAULT_GATES)))
    report = evaluate_fabrication_readiness(assembly)

    assert {item.id for item in report.gates} == set(DEFAULT_GATES)
    for gate in report.gates:
        if not gate.passed:
            continue
        assert gate.examined is not None or gate.vacuous, (
            f"gate {gate.id} passed without reporting what it examined"
        )
        if gate.examined == 0:
            assert gate.vacuous, f"gate {gate.id} examined nothing but is not vacuous"
