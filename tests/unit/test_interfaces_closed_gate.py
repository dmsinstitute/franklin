"""The interfaces_closed gate has to notice parts that are not attached.

Open holes and unwired nets were already gated. These are the two structural
ways an assembly can look finished and not be: an instance that is in no mate
at all, and a mate whose two parts do not meet. Both were real -- the belt was
placed and never mated, and the motor was bolted to fifty millimetres of air.
"""

from __future__ import annotations

from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.fabrication_readiness import (
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.mating import mate_semantic


def gate(assembly, gate_id: str = "interfaces_closed"):
    report = evaluate_fabrication_readiness(assembly)
    return report, next(item for item in report.gates if item.id == gate_id)


def test_an_instance_in_no_mate_blocks_fab_ready():
    session = EditSession()
    session.add("spec:extrusion_2020_300", {}, position_m=(0.0, 0.0, 0.15))
    session.add(
        "timing_belt", {"length_m": 0.48, "width_m": 0.006},
        instance_id="loose_belt",
    )

    report, result = gate(session.assembly)
    assert not report.fab_ready
    assert "instance_not_mated:loose_belt" in result.causes
    assert "loose_belt" in result.evidence["unattached_instances"]


def test_a_mate_that_leaves_a_gap_blocks_fab_ready():
    session = EditSession()
    column = session.add(
        "spec:extrusion_2020_300", {}, position_m=(0.0, 0.0, 0.15)
    )
    plate = session.add(
        "motor_mount_plate", {"frame": "NEMA23", "profile": "2020"},
        instance_id="plate",
    )
    mate_semantic(session, plate, column, "slide", parent_port="slot_yp")
    motor = session.add("stepper_motor", {"frame": "NEMA23"}, instance_id="motor")
    # Kept despite the fault, which is exactly how a saved design can carry one.
    mate_semantic(
        session, motor, plate, "flush",
        child_port="mount", parent_port="motor_face", offset_m=0.050,
        revert_on_fault=False,
    )

    report, result = gate(session.assembly)
    assert not report.fab_ready
    assert "mate_not_touching:motor->plate" in result.causes
    separated = result.evidence["separated_mates"]
    assert separated and separated[0]["gap_mm"] > 20


def test_a_properly_joined_pair_closes_the_gate_on_both_counts():
    session = EditSession()
    column = session.add(
        "spec:extrusion_2020_300", {}, position_m=(0.0, 0.0, 0.15)
    )
    plate = session.add(
        "motor_mount_plate", {"frame": "NEMA23", "profile": "2020"},
        instance_id="plate",
    )
    seated = mate_semantic(session, plate, column, "slide", parent_port="slot_yp")
    assert seated.passed

    _report, result = gate(session.assembly)
    assert result.evidence["unattached_instances"] == []
    assert result.evidence["separated_mates"] == []
    assert not any(
        cause.startswith(("instance_not_mated", "mate_not_touching"))
        for cause in result.causes
    )
