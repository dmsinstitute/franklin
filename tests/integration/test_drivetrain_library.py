"""Library compounds: revolute joints and motor drives.

Every compound ships with an assemble-and-check test so the library cannot
accumulate parts that look right and fail the way hand-stacked arms did.
"""

from __future__ import annotations

import pytest

from physical_agent.hardware.drivetrain import (
    add_motor_drive,
    size_drive,
    usable_torque,
)
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.joints import add_revolute_joint
from physical_agent.hardware.mating import mate_semantic


def test_size_drive_rounds_up_past_holding_torque():
    """1.96 N.m is more than any frame holds directly — reduction required."""

    report = size_drive(1.96)
    assert report["recommended"] is not None
    assert report["recommended"]["ratio"] > 1.0
    assert report["recommended"]["output_nm"] >= 1.96


def test_usable_torque_derates_holding_figures():
    assert usable_torque("NEMA17") == pytest.approx(0.45 * 0.70)


def test_a_coupling_bore_on_a_shaft_is_not_interference():
    """Known failure: hub-on-shaft mates used to fail against the shaft itself."""

    session = EditSession()
    shaft = session.add(
        "linear_shaft", {"diameter_m": 0.008, "length_m": 0.080}
    )
    coupling = session.add(
        "flexible_coupling", {"bore_a_m": 0.005, "bore_b_m": 0.008}
    )
    result = mate_semantic(
        session, coupling, shaft, "concentric", child_port="bore_b"
    )
    assert result.passed, [
        (item.code, item.detail) for item in result.problems
    ]


def test_add_motor_drive_couples_a_nema17_to_a_joint_and_holds():
    session = EditSession()
    column = session.add(
        "tslot_extrusion",
        {"profile": "2020", "length_m": 0.300},
        position_m=(0.0, 0.0, 0.15),
    )
    joint = add_revolute_joint(
        session,
        name="pivot",
        parent=column,
        parent_port="slot_yp",
        designation="6001-2RS",
        intent="slide",
        limits=(-1.5, 1.5),
    )
    assert joint.built, joint.problems

    drive = add_motor_drive(
        session, joint, frame="NEMA17", required_nm=0.20
    )
    assert drive.built, drive.problems
    assert drive.drives()
    assert drive.motor
    assert drive.coupling
    assert drive.margin > 1.0


def test_direct_drive_refuses_non_coaxial_structure_mount():
    session = EditSession()
    column = session.add(
        "tslot_extrusion",
        {"profile": "2020", "length_m": 0.300},
        position_m=(0.0, 0.0, 0.15),
    )
    joint = add_revolute_joint(
        session,
        name="pivot",
        parent=column,
        parent_port="slot_yp",
        designation="6001-2RS",
        intent="slide",
    )
    drive = add_motor_drive(
        session,
        joint,
        frame="NEMA17",
        mount_on=column,
        mount_port="slot_xn",
    )
    assert not drive.built
    assert any("coaxial" in item for item in drive.problems)


def test_belt_drive_refuses_missing_mount_on():
    session = EditSession()
    column = session.add(
        "tslot_extrusion",
        {"profile": "2020", "length_m": 0.300},
        position_m=(0.0, 0.0, 0.15),
    )
    joint = add_revolute_joint(
        session,
        name="pivot",
        parent=column,
        parent_port="slot_yp",
        designation="6001-2RS",
        intent="slide",
    )
    drive = add_motor_drive(session, joint, frame="NEMA17", ratio=3.0)
    assert not drive.built
    assert any("mount_on" in item for item in drive.problems)
