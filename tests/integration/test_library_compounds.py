"""Library compounds: motor mount, belt drive, linear axis."""

from __future__ import annotations

import pytest

from physical_agent.hardware.axes import add_linear_axis
from physical_agent.hardware.drivetrain import add_motor_drive, add_motor_mount
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.joints import add_revolute_joint


def test_add_motor_mount_bolts_a_nema17_to_extrusion():
    session = EditSession()
    column = session.add(
        "tslot_extrusion",
        {"profile": "2020", "length_m": 0.300},
        position_m=(0.0, 0.0, 0.15),
    )
    mount = add_motor_mount(
        session, column, frame="NEMA17", parent_port="slot_xn"
    )
    assert mount.built, mount.problems
    assert mount.motor
    assert mount.mount


def test_belt_reduction_drive_requires_structure_mount_and_holds():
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
    bare = add_motor_drive(session, joint, frame="NEMA17", ratio=2.0)
    assert not bare.built
    assert any("mount_on" in item for item in bare.problems)

    drive = add_motor_drive(
        session,
        joint,
        frame="NEMA17",
        ratio=2.0,
        required_nm=0.50,
        mount_on=column,
        # The same face the joint is on. A belt runs in one plane, so a motor
        # on the far side of the column drives nothing -- which is now said out
        # loud instead of producing a drive with an unmated belt in it.
        mount_port="slot_yp",
    )
    assert drive.built, drive.problems
    assert drive.ratio == pytest.approx(2.0)
    assert drive.drives()
    assert drive.mount


def test_add_linear_axis_bom_is_complete():
    """Known failure fixture: catalogue screws used to leave BOM holes."""

    session = EditSession()
    axis = add_linear_axis(session, travel_m=0.30)
    assert axis.built, axis.problems
    assert axis.bom_complete
    assert not axis.missing_part_ids
    assert axis.carriage in {
        item.instance_id for item in session.assembly.instances
    }
    joints = [
        mate for mate in session.assembly.mates if mate.joint == "prismatic"
    ]
    assert len(joints) == 1


def test_add_linear_axis_mates_drive_train_and_clears_motion():
    """Motor and coupling are concentric mates, not free-float poses."""

    from physical_agent.hardware.motion import check_motion_clearance

    session = EditSession()
    axis = add_linear_axis(session, travel_m=0.30)
    assert axis.built, axis.problems
    pairs = {(mate.child, mate.parent) for mate in session.assembly.mates}
    assert (axis.coupling, axis.screw) in pairs
    assert (axis.motor, axis.coupling) in pairs
    report = check_motion_clearance(session.assembly, samples=5)
    assert report.passed, getattr(report, "as_dict", lambda: report)()


def test_add_wrist_builds_two_revolutes_that_carry_the_flange():
    """Limb compound: pitch + yaw must move more than their own shafts."""

    from physical_agent.hardware import mechanics
    from physical_agent.hardware.mjcf import check_assembly_collisions
    from physical_agent.hardware.motion import check_motion_clearance, describe_axes
    from physical_agent.hardware.wrist import add_wrist

    session = EditSession()
    wrist = add_wrist(session, name="wrist")
    assert wrist.built, wrist.problems
    assert wrist.bom_complete
    assert wrist.flange in {item.instance_id for item in session.assembly.instances}

    axes = describe_axes(session.assembly)
    assert len(axes) == 2
    assert all(axis["kind"] == "revolute" for axis in axes)

    chain = mechanics.build_chain(session.assembly)
    for joint, moved in chain.subtree.items():
        assert len(moved) > 1, f"{joint} moves only itself"

    rest = check_assembly_collisions(session.assembly)
    assert rest.collision_free is True
    report = check_motion_clearance(session.assembly, samples=5)
    assert report.passed, getattr(report, "as_dict", lambda: report)()
