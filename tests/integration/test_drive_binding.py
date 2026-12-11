"""The drivetrain must be the evidence for the actuation program, not a rival.

Two independent accounts of what turns a joint -- one purchasable, one
simulated -- disagree eventually, and nothing notices until the machine is
built. These check that the physical drivetrain feeds the program, and that a
drivetrain which failed to mount contributes nothing at all.
"""

from __future__ import annotations

import pytest

from physical_agent.hardware.drive_binding import (
    actuator_from_drive,
    compile_drives,
    program_from_drives,
    stages_from_drive,
)
from physical_agent.hardware.drivetrain import (
    BELT_EFFICIENCY,
    USABLE_FRACTION,
    DriveBuild,
)


def mounted(**overrides) -> DriveBuild:
    """A drive that actually attached a motor."""

    fields = {
        "name": "shoulder_drive", "joint": "shoulder_shaft_4", "frame": "NEMA23",
        "motor": "stepper_motor_11", "requested_ratio": 1.6,
        "ratio": 60 / 36, "input_teeth": 36, "output_teeth": 60,
        "holding_nm": 1.9,
        "output_nm": 1.9 * USABLE_FRACTION * (60 / 36) * BELT_EFFICIENCY,
        "required_nm": 2.019,
    }
    fields.update(overrides)
    return DriveBuild(**fields)


def unmounted() -> DriveBuild:
    """A drive that sized a motor and then failed to attach it.

    This is the case the whole module exists for: ``output_nm`` is populated
    and meaningless.
    """

    return DriveBuild(
        name="elbow_drive", joint="elbow_shaft_8", frame="NEMA17",
        holding_nm=0.45, output_nm=0.315, required_nm=0.5,
        problems=["motor onto mount plate: mate_interference"],
    )


def test_a_mounted_drive_cites_the_part_it_placed():
    """Evidence is a placed instance, not a number in a spec file."""

    actuator = actuator_from_drive(mounted())
    assert actuator is not None
    assert actuator.source_instance == "stepper_motor_11"
    assert actuator.capability_status == "estimated"


def test_rated_torque_is_below_peak_not_equal_to_it():
    """Holding torque is a standstill figure, so it cannot be the rated one.

    Reversing these would let a joint be sized on a torque the motor cannot
    sustain, which is the failure the derating exists to prevent.
    """

    actuator = actuator_from_drive(mounted())
    assert actuator.peak_torque_nm == pytest.approx(1.9)
    assert actuator.rated_torque_nm == pytest.approx(1.9 * USABLE_FRACTION)
    assert actuator.rated_torque_nm < actuator.peak_torque_nm


def test_a_drive_that_never_mounted_emits_no_actuator():
    """The fix. A torque figure for an absent motor must not propagate."""

    drive = unmounted()
    assert drive.output_nm > 0, "the stale figure really is there"
    assert actuator_from_drive(drive) is None


def test_a_failed_drive_is_reported_rather_than_dropped():
    report = program_from_drives([mounted(), unmounted()])

    assert report.bound == ["shoulder_drive"]
    assert len(report.refused) == 1
    assert report.refused[0]["drive"] == "elbow_drive"
    assert "interference" in report.refused[0]["reason"]
    assert not report.complete
    # And the surviving program carries only the drive that exists.
    assert len(report.program.actuators) == 1
    assert len(report.program.bindings) == 1


def test_the_joint_effort_limit_matches_the_drivetrain_arithmetic():
    """Sized limit and simulated limit are one number, not two that drift."""

    drive = mounted()
    report = program_from_drives([drive])
    binding = report.program.bindings[0]

    assert binding.joint == "shoulder_shaft_4"
    assert binding.joint_effort_limit == pytest.approx(drive.output_nm)
    # Checkable by hand: holding x derating x ratio x belt efficiency.
    assert binding.joint_effort_limit == pytest.approx(
        1.9 * 0.70 * (60 / 36) * 0.95
    )


def test_a_reduction_becomes_one_rotary_stage_carrying_its_real_ratio():
    stages = stages_from_drive(mounted())
    assert len(stages) == 1
    assert stages[0].kind == "rotary_ratio"
    assert stages[0].ratio == pytest.approx(60 / 36)
    assert stages[0].efficiency == pytest.approx(BELT_EFFICIENCY)
    # The achieved ratio, not the requested one -- whole teeth rarely give the
    # number that was asked for, and sizing on the request is how a design
    # assumes a reduction it does not have.
    assert stages[0].ratio != pytest.approx(1.6)
    assert stages[0].metadata["requested_ratio"].startswith("1.6")


def test_a_direct_drive_declares_no_reduction_stage():
    """A 1:1 stage would be harmless arithmetic and false provenance."""

    assert stages_from_drive(mounted(ratio=1.0, input_teeth=0, output_teeth=0)) == []


def test_compiling_with_nothing_mounted_raises_rather_than_succeeding():
    """An empty program compiled onto an assembly would report success for a
    machine that cannot move."""

    from physical_agent.hardware.editor import EditSession

    session = EditSession()
    session.add("spec:extrusion_2020_300", {}, position_m=(0.0, 0.0, 0.15))

    with pytest.raises(ValueError, match="no drive produced a binding"):
        compile_drives(session.assembly, [unmounted()])


def test_the_refusal_message_names_the_joint_left_unactuated():
    report = program_from_drives([unmounted()])
    assert report.program is None
    assert report.refused[0]["joint"] == "elbow_shaft_8"


def test_two_mounts_on_one_column_both_find_room():
    """The bug: both mount plates defaulted to the middle of the same slot.

    The second landed on the first, so putting a drive on each joint of an arm
    meant computing free slot offsets by hand -- the hand-stacking the joint
    and drive abstractions exist to remove.
    """

    from physical_agent.hardware.drivetrain import add_motor_mount
    from physical_agent.hardware.editor import EditSession

    session = EditSession()
    column = session.add(
        "spec:extrusion_2020_300", {}, position_m=(0.0, 0.0, 0.15)
    )
    first = add_motor_mount(
        session, column, frame="NEMA17", name="a", parent_port="slot_yp"
    )
    second = add_motor_mount(
        session, column, frame="NEMA17", name="b", parent_port="slot_yp"
    )
    assert first.built, first.problems
    assert second.built, second.problems
    assert (first.slide_m, first.lateral_m) != (second.slide_m, second.lateral_m)


def test_a_belt_drive_and_a_direct_drive_on_one_arm_both_bind():
    """Two joints actuated, each by a motor on the face its own joint is on.

    A belt runs in one plane, so the motor has to be coplanar with the pulley
    it drives -- which means the same face of the column, not the far side of
    it. Two pivots on adjacent faces is the smallest machine where that has to
    be got right twice.
    """

    from physical_agent.hardware.drivetrain import add_motor_drive, size_drive
    from physical_agent.hardware.editor import EditSession
    from physical_agent.hardware.joints import add_revolute_joint, attach_to_joint

    session = EditSession()
    column = session.add(
        "spec:extrusion_2020_300", {}, position_m=(0.0, 0.0, 0.15)
    )

    def link(length, bore):
        return session.add(
            "machined_link",
            {"length_m": length, "bore_m": bore,
             "width_m": 0.034, "thickness_m": 0.010},
        )

    shoulder = add_revolute_joint(
        session, name="shoulder", parent=column, parent_port="slot_yp",
        designation="6001-2RS", limits=(-2.0, 2.0), intent="slide",
    )
    attach_to_joint(session, shoulder, link(0.200, 0.012))
    elbow = add_revolute_joint(
        session, name="elbow", parent=column, parent_port="slot_xp",
        designation="625-2RS", limits=(-2.4, 2.4), intent="slide",
        # Enough shaft for the link and a pulley in the motor's plane. A 625
        # housing is thin, so its shaft otherwise stops short of where a NEMA
        # bolted to the same face puts its own pulley.
        shaft_proud_m=0.050,
    )
    attach_to_joint(session, elbow, link(0.160, 0.005))

    first = size_drive(2.019)["recommended"]
    second = size_drive(0.509)["recommended"]
    drive_a = add_motor_drive(
        session, shoulder, frame=first["frame"], ratio=first["ratio"],
        required_nm=2.019, mount_on=column, mount_port="slot_yp",
    )
    drive_b = add_motor_drive(
        session, elbow, frame=second["frame"], ratio=second["ratio"],
        required_nm=0.509, mount_on=column, mount_port="slot_xp",
    )

    assert drive_a.built, drive_a.problems
    assert drive_b.built, drive_b.problems
    assert drive_a.drives() and drive_b.drives()

    # And the pair translates: both joints actuated, nothing refused.
    compiled, detail = compile_drives(session.assembly, [drive_a, drive_b])
    assert detail["binding"]["refused"] == []
    assert detail["bound_joint_count"] == 2
    assert detail["actuator_count"] == 2
    _ = compiled
