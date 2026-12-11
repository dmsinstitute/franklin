"""A drive is only real if its parts are where the machine would put them.

These cover the three things that were true of every belt drive Franklin built
before: the belt was never mated to anything, the motor was bolted to fifty
millimetres of air, and the checks that should have said so were looking at
bounding boxes instead of geometry.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from physical_agent.hardware.belt_path import (
    BeltPathError,
    belt_centreline,
    belt_path,
    crest_radius_m,
)
from physical_agent.hardware.drivetrain import add_motor_drive, add_motor_mount
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.joints import add_revolute_joint, attach_to_joint
from physical_agent.hardware.massprops import inside_mesh
from physical_agent.hardware.mating import mate_semantic
from physical_agent.hardware.solids import Solid


def column_session() -> tuple[EditSession, str]:
    session = EditSession()
    column = session.add(
        "spec:extrusion_2020_300", {}, position_m=(0.0, 0.0, 0.15)
    )
    return session, column


# ------------------------------------------------------------------ #
# Belt geometry
# ------------------------------------------------------------------ #


def test_equal_pulleys_give_the_textbook_belt_length():
    """Two spans plus one full wrap. Checkable without the code."""

    path = belt_path(20, 20, 0.100)
    pitch_diameter = 0.002 * 20 / math.pi
    assert path.pitch_length_m == pytest.approx(
        2 * 0.100 + math.pi * pitch_diameter
    )
    assert path.small_wrap_rad == pytest.approx(math.pi)
    assert path.large_wrap_rad == pytest.approx(math.pi)


def test_the_larger_pulley_takes_the_larger_wrap():
    path = belt_path(20, 60, 0.120)
    assert path.large_wrap_rad > math.pi > path.small_wrap_rad
    assert path.small_wrap_rad + path.large_wrap_rad == pytest.approx(2 * math.pi)
    assert path.belt_teeth == round(path.pitch_length_m / 0.002)


def test_pulleys_too_close_to_span_are_refused():
    with pytest.raises(BeltPathError):
        belt_path(20, 60, 0.010)


def test_the_wrapped_path_never_cuts_into_a_pulley():
    """The flats approximating each arc are tangent to it, not chords inside it.

    A polyline that cut inside would report interference with the pulley it is
    running on, and the fix for that is geometry, not a tolerance.
    """

    centre_distance = 0.090
    points = np.asarray(belt_centreline(20, 60, centre_distance))
    small = np.linalg.norm(points, axis=1)
    large = np.linalg.norm(points - np.array([centre_distance, 0.0]), axis=1)
    assert small.min() >= crest_radius_m(20) - 1e-9
    assert large.min() >= crest_radius_m(60) - 1e-9


# ------------------------------------------------------------------ #
# Occupancy: holes have to exist
# ------------------------------------------------------------------ #


def test_a_bore_reads_as_empty_space():
    """The check that unblocked every insertion in the drivetrain."""

    tube = Solid(
        shape="tube", radius_m=0.020, inner_radius_m=0.010, height_m=0.050
    )
    vertices, triangles = tube.mesh().as_arrays()
    on_axis = np.stack(
        [np.zeros(40), np.zeros(40), np.linspace(-0.02, 0.02, 40)], axis=1
    )
    assert not inside_mesh(vertices, triangles, on_axis).any()

    in_the_wall = np.stack(
        [np.full(40, 0.015), np.zeros(40), np.linspace(-0.02, 0.02, 40)], axis=1
    )
    assert inside_mesh(vertices, triangles, in_the_wall).all()


def test_sampled_volume_matches_the_analytic_one():
    box = Solid(shape="box", size_m=(0.02, 0.03, 0.04))
    vertices, triangles = box.mesh().as_arrays()
    generator = np.random.default_rng(11)
    span = np.array([0.03, 0.04, 0.05])
    points = (generator.random((40000, 3)) - 0.5) * span
    volume = inside_mesh(vertices, triangles, points).mean() * float(np.prod(span))
    assert volume == pytest.approx(0.02 * 0.03 * 0.04, rel=0.03)


# ------------------------------------------------------------------ #
# A mate has to join two parts
# ------------------------------------------------------------------ #


def test_a_mate_that_leaves_a_gap_is_refused():
    """The fantasy that hid all the others: a motor bolted to nothing."""

    session, column = column_session()
    plate = session.add(
        "motor_mount_plate", {"frame": "NEMA23", "profile": "2020"},
        instance_id="plate",
    )
    mate_semantic(session, plate, column, "slide", parent_port="slot_yp")
    motor = session.add("stepper_motor", {"frame": "NEMA23"}, instance_id="motor")

    floating = mate_semantic(
        session, motor, plate, "flush",
        child_port="mount", parent_port="motor_face", offset_m=0.050,
    )
    assert not floating.passed
    codes = {check.code for check in floating.checks if not check.passed}
    assert "mate_not_touching" in codes
    gap = next(
        check.measured["gap_m"]
        for check in floating.checks
        if check.code == "mate_not_touching"
    )
    assert gap > 0.02


def test_a_motor_bolted_to_its_plate_is_accepted():
    """And the same mate at zero stands, now that the pilot bore exists."""

    session, column = column_session()
    build = add_motor_mount(
        session, column, frame="NEMA23", name="drive", parent_port="slot_yp"
    )
    assert build.built, build.problems
    # It got there by hanging the motor off the side of the section, which is
    # the only way a shaft normal to a 20 mm column is ever in open air.
    assert abs(build.lateral_m) > 0.02


# ------------------------------------------------------------------ #
# The drive as a whole
# ------------------------------------------------------------------ #


def belt_driven_arm() -> tuple[EditSession, object, object]:
    session, column = column_session()
    shoulder = add_revolute_joint(
        session, name="shoulder", parent=column, parent_port="slot_yp",
        designation="6001-2RS", limits=(-2.0, 2.0), intent="slide",
    )
    link = session.add(
        "machined_link",
        {"length_m": 0.200, "bore_m": 0.012, "width_m": 0.034,
         "thickness_m": 0.010},
    )
    attach_to_joint(session, shoulder, link)
    drive = add_motor_drive(
        session, shoulder, frame="NEMA23", ratio=1.67, required_nm=2.019,
        mount_on=column, mount_port="slot_yp",
    )
    return session, shoulder, drive


def test_a_belt_drive_puts_a_belt_in_the_machine():
    session, _shoulder, drive = belt_driven_arm()
    assert drive.built, drive.problems

    belt = f"{drive.name}_belt"
    assert belt in drive.instances
    mated = {mate.child for mate in session.assembly.mates}
    assert belt in mated, "the belt must be attached to something"


def test_the_belt_is_measured_from_where_the_pulleys_ended_up():
    _session, _shoulder, drive = belt_driven_arm()

    assert drive.belt["centre_distance_m"] > 0.05
    assert drive.belt["belt_teeth"] == round(drive.belt["pitch_length_m"] / 0.002)
    # Two spans plus two wraps, checkable against the reported centre distance.
    assert drive.belt["pitch_length_m"] > 2 * drive.belt["span_m"]
    # And the two pulleys are in one plane, or the belt would not stay on.
    assert drive.belt["misalignment_m"] < 0.0015


def test_a_drive_that_cannot_be_built_leaves_nothing_behind():
    """A refused subassembly used to leave its plate and motor in the scene."""

    session, column = column_session()
    shoulder = add_revolute_joint(
        session, name="shoulder", parent=column, parent_port="slot_yp",
        designation="6001-2RS", limits=(-2.0, 2.0), intent="slide",
    )
    link = session.add(
        "machined_link",
        {"length_m": 0.200, "bore_m": 0.012, "width_m": 0.034,
         "thickness_m": 0.010},
    )
    attach_to_joint(session, shoulder, link)
    before = {item.instance_id for item in session.assembly.instances}

    # A link has no T-slot, so the mount plate has nowhere to go.
    drive = add_motor_drive(
        session, shoulder, frame="NEMA23", ratio=1.67, required_nm=2.019,
        mount_on=link, mount_port="face_a",
    )
    assert not drive.built
    after = {item.instance_id for item in session.assembly.instances}
    assert after == before, f"left behind: {sorted(after - before)}"


def test_the_finished_drive_has_no_interference_anywhere():
    from physical_agent.hardware.analysis import check_interference

    session, _shoulder, drive = belt_driven_arm()
    assert drive.built, drive.problems

    report = check_interference(session.assembly)
    unresolved = [item for item in report.findings if not item.passed]
    assert unresolved == [], [
        f"{item.instance_a}/{item.instance_b}" for item in unresolved
    ]
