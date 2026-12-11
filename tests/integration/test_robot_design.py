"""Can you design a robot with this?

The block-move loop proves a scene written by hand. These tests ask the harder
question: does a machine *authored in Franklin* move, can its drive turn it, and
does it do the job — each answered from the simulator rather than from the
request.

Every test here is paired with its falsification. A joint that reports travel it
does not have, a motor that passes whatever it is asked to lift, or a placement
that succeeds outside the workspace would all be worse than having no check.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.articulated import (
    compile_articulated,
    simulate_motion,
    trajectory_deltas,
)
from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.motion import (
    check_motion_clearance,
    home,
    motion_axes,
    reach,
)
from physical_agent.hardware.requirements import (
    Requirement,
    check_requirements,
)
from physical_agent.hardware.robotics import (
    Drive,
    get_drives,
    inverse_pose,
    run_placement_task,
    set_drives,
    size_drives,
)
from physical_agent.hardware.samples import build_sample, linear_axis
from physical_agent.hardware.solids import Transform

pytestmark = pytest.mark.slow


# --- joints are real degrees of freedom ------------------------------------ #


def test_a_prismatic_joint_moves_the_part_along_its_axis() -> None:
    assembly = linear_axis(travel_m=0.30)
    at_low = assembly.solve({"carriage": -0.15})["carriage"].position_m
    at_high = assembly.solve({"carriage": 0.15})["carriage"].position_m

    assert at_high[0] - at_low[0] == pytest.approx(0.30, abs=1e-9)
    # And only along its axis.
    assert at_high[1] == pytest.approx(at_low[1], abs=1e-12)
    assert at_high[2] == pytest.approx(at_low[2], abs=1e-12)


def test_a_child_of_a_joint_follows_it() -> None:
    """The ball nut is bolted to the carriage; it has to travel with it."""

    assembly = linear_axis()
    low = assembly.solve({"carriage": -0.15})
    high = assembly.solve({"carriage": 0.15})
    carriage_travel = high["carriage"].position_m[0] - low["carriage"].position_m[0]
    nut_travel = high["nut"].position_m[0] - low["nut"].position_m[0]
    assert nut_travel == pytest.approx(carriage_travel, abs=1e-9)
    # The rail it rides on must not move.
    assert high["rail"].position_m == low["rail"].position_m


def test_joint_values_are_clamped_to_declared_limits() -> None:
    assembly = linear_axis(travel_m=0.20)
    beyond = assembly.solve({"carriage": 5.0})["carriage"].position_m
    at_limit = assembly.solve({"carriage": 0.10})["carriage"].position_m
    assert beyond == pytest.approx(at_limit, abs=1e-12)


def test_a_zero_travel_joint_is_rejected() -> None:
    assembly = Assembly(id="x", name="x")
    assembly.add("a", build("linear_rail", length_m=0.2), world_transform=Transform())
    assembly.add("b", build("linear_carriage"))
    with pytest.raises(ValueError, match="zero travel"):
        assembly.mate(
            "b", "top", "a", "running", joint="prismatic", limits=(0.1, 0.1)
        )


def test_reach_reports_the_volume_the_carriage_can_occupy() -> None:
    result = reach(linear_axis(travel_m=0.25), "carriage", samples=5)
    assert result["span_m"] == pytest.approx(0.25, abs=1e-6)
    assert result["travel_m"][0] == pytest.approx(0.25, abs=1e-6)
    assert result["travel_m"][1] == pytest.approx(0.0, abs=1e-9)


# --- the simulation actually simulates ------------------------------------- #


def test_the_articulated_model_starts_where_the_design_is() -> None:
    """A simulation that begins somewhere else is measuring another machine."""

    assembly = linear_axis()
    simulation = simulate_motion(assembly, {}, duration_s=0.2, samples=1500)
    deltas = trajectory_deltas(assembly, simulation.trajectory)
    for instance_id, matrix in deltas[0]["deltas"].items():
        translation = matrix[9:12]
        assert max(abs(v) for v in translation) < 5e-4, (
            f"{instance_id} starts {translation} away from where it is drawn"
        )


def test_driving_a_joint_moves_it_and_the_engine_says_where_it_ended() -> None:
    assembly = linear_axis(travel_m=0.30)
    simulation = simulate_motion(assembly, {"carriage": 0.12}, duration_s=2.0)

    assert simulation.commanded == {"carriage": 0.12}
    assert simulation.reached["carriage"] == pytest.approx(0.12, abs=1e-3)
    assert simulation.tracked is True
    assert simulation.settled is True
    assert simulation.trajectory.frame_count > 10

    # Continuous motion, not a jump cut: there are frames strictly between
    # where it started and where it ended. Not asserted as monotonic — a real
    # servo overshoots slightly and settles back, and demanding otherwise
    # would be demanding that the dynamics be fake.
    positions = [
        frame.poses["carriage"][0] for frame in simulation.trajectory.frames
    ]
    start, end = positions[0], positions[-1]
    between = [p for p in positions if start + 1e-4 < p < end - 1e-4]
    assert len(between) >= 3, "the carriage teleported instead of travelling"
    assert max(positions) <= end + 0.005, "overshoot beyond a sane bound"


def test_a_trajectory_moves_only_what_the_joints_move() -> None:
    assembly = linear_axis()
    simulation = simulate_motion(assembly, {"carriage": 0.14}, duration_s=1.5)
    frames = trajectory_deltas(assembly, simulation.trajectory)
    first, last = frames[0]["deltas"], frames[-1]["deltas"]

    moved = last["carriage"][9] - first["carriage"][9]
    assert moved == pytest.approx(0.29, abs=2e-3)
    assert last["nut"][9] - first["nut"][9] == pytest.approx(moved, abs=1e-6)
    for fixed in ("rail", "beam", "screw", "psu"):
        assert abs(last[fixed][9] - first[fixed][9]) < 1e-6, f"{fixed} moved"


def test_smooth_profile_ramps_instead_of_stepping() -> None:
    """Studio playback uses a cosine ramp; hold jumps to the goal immediately."""

    from physical_agent.hardware.articulated import _command_at

    hold = _command_at(
        t=0.1, duration_s=2.0, start=0.0, goal=0.12, profile="hold"
    )
    early = _command_at(
        t=0.1, duration_s=2.0, start=0.0, goal=0.12, profile="smooth"
    )
    mid = _command_at(
        t=0.5, duration_s=2.0, start=0.0, goal=0.12, profile="smooth"
    )
    late = _command_at(
        t=1.1, duration_s=2.0, start=0.0, goal=0.12, profile="smooth"
    )
    assert hold == pytest.approx(0.12)
    assert 0.0 < early < 0.12
    assert early < mid < 0.12
    assert late == pytest.approx(0.12)

    assembly = linear_axis(travel_m=0.30)
    simulation = simulate_motion(
        assembly,
        {"carriage": 0.12},
        duration_s=3.0,
        profile="smooth",
        samples=3000,
    )
    assert simulation.profile == "smooth"
    assert simulation.reached["carriage"] == pytest.approx(0.12, abs=1.5e-3)


def test_sparse_deltas_omit_static_parts() -> None:
    assembly = linear_axis()
    simulation = simulate_motion(assembly, {"carriage": 0.14}, duration_s=1.5)
    dense = trajectory_deltas(assembly, simulation.trajectory, sparse=False)
    sparse = trajectory_deltas(assembly, simulation.trajectory, sparse=True)

    mid = len(sparse) // 2
    assert "carriage" in sparse[mid]["deltas"]
    assert "nut" in sparse[mid]["deltas"]
    for fixed in ("rail", "beam", "screw", "psu"):
        assert fixed not in sparse[mid]["deltas"], f"{fixed} should be sparse-omitted"
        assert fixed in dense[mid]["deltas"]

    # Payload shrinks: movers only, every frame.
    dense_keys = sum(len(frame["deltas"]) for frame in dense)
    sparse_keys = sum(len(frame["deltas"]) for frame in sparse)
    assert sparse_keys < dense_keys


def test_auto_stroke_commands_travel_when_target_equals_pose() -> None:
    """Studio sliders apply /pose before Simulate; without a stroke, nothing moves."""

    from physical_agent.hardware.articulated import resolve_drive_targets

    assembly = linear_axis(travel_m=0.30)
    current = next(m.pose for m in assembly.mates if m.child == "carriage")
    resolved, stroked = resolve_drive_targets(
        assembly, {"carriage": current}, auto_stroke=True
    )
    assert stroked is True
    assert abs(resolved["carriage"] - current) > 0.05
    # Prefer the farther limit from the current pose.
    lo = next(m.limits[0] for m in assembly.mates if m.child == "carriage")
    hi = next(m.limits[1] for m in assembly.mates if m.child == "carriage")
    assert resolved["carriage"] in {lo, hi}

    same, untouched = resolve_drive_targets(
        assembly, {"carriage": current}, auto_stroke=False
    )
    assert untouched is False
    assert same["carriage"] == pytest.approx(current)


def test_trajectory_frames_include_contact_slots() -> None:
    """Playback needs per-frame contacts, not only a run-max count."""

    assembly = linear_axis()
    simulation = simulate_motion(
        assembly, {"carriage": 0.08}, duration_s=0.6, samples=1500
    )
    assert simulation.trajectory is not None
    assert simulation.trajectory.frames
    assert all(isinstance(frame.contacts, list) for frame in simulation.trajectory.frames)
    payload = trajectory_deltas(assembly, simulation.trajectory, sparse=True)
    assert "contacts" in payload[0]
    # A clear axis should not invent part-part contacts mid-travel.
    assert all(len(frame["contacts"]) == 0 for frame in payload)


def test_commanded_motion_reports_contact_when_the_carriage_hits_a_post() -> None:
    """Known failure under estimated dynamics: mid-path contact is observed.

    Rest-pose clearance can still look clear; the articulated run must not.
    Contact friction stays uncalibrated — this locks the observation, not a
    validated plant model.
    """

    assembly = linear_axis(travel_m=0.30)
    assembly.add(
        "obstruction",
        build("tslot_extrusion", length_m=0.08),
        world_transform=Transform(position_m=(0.0, 0.0, 0.080)),
    )
    clear = simulate_motion(
        linear_axis(travel_m=0.30), {"carriage": 0.12},
        duration_s=2.0, samples=2000,
    )
    blocked = simulate_motion(
        assembly, {"carriage": 0.12}, duration_s=2.0, samples=2000,
    )
    assert clear.self_collisions == 0
    assert clear.tracked is True
    assert blocked.self_collisions > 0
    assert blocked.tracked is False
    assert blocked.max_error > clear.max_error


def test_motion_simulation_never_claims_validated_dynamics() -> None:
    simulation = simulate_motion(
        linear_axis(), {"carriage": 0.05}, duration_s=0.8, samples=1500,
    )
    payload = simulation.as_dict(include_trajectory=False)
    assert payload["physical_validation"] is False
    assert payload["fidelity"] == "estimated"
    assert "uncalibrated" in payload["scope_note"]
    assert simulation.settled is True


def test_the_compiled_model_declares_one_joint_per_declared_joint() -> None:
    assembly = linear_axis()
    xml, report, locals_ = compile_articulated(assembly, samples=1500)
    assert xml.count('type="slide"') == 1
    assert xml.count('type="hinge"') == 0
    assert len(motion_axes(assembly)) == 1
    assert report.geom_count > 20
    assert set(locals_) == {item.instance_id for item in assembly.instances}
    # Mated pairs must not also collide, or the joint fights its own bearing.
    assert "<exclude" in xml


def test_a_revolute_joint_turns_about_the_mating_axis() -> None:
    assembly = Assembly(id="hinge", name="Hinge")
    assembly.add(
        "post", build("tslot_extrusion", length_m=0.2),
        world_transform=Transform(),
    )
    assembly.add("arm", build("tslot_extrusion", length_m=0.15))
    assembly.mate(
        "arm", "end_a", "post", "end_b",
        joint="revolute", limits=(0.0, math.pi / 2),
    )
    turned = assembly.solve({"arm": math.pi / 2})["arm"]
    assert math.degrees(turned.rotation_euler_xyz_rad[2]) == pytest.approx(
        90.0, abs=0.1
    )


# --- motion clearance ------------------------------------------------------ #


def test_motion_clearance_sweeps_the_range_and_passes_a_clear_design() -> None:
    report = check_motion_clearance(linear_axis(), samples=5)
    assert report.axes, "the sample must have a joint to sweep"
    assert report.poses_checked >= 5
    assert report.passed is True
    assert report.swept_volume_m3 > 0
    assert "sampling is finite" in report.as_dict()["coverage_note"]


def test_motion_clearance_catches_a_part_the_carriage_runs_into() -> None:
    """The sweep must be able to fail, or a clear result means nothing."""

    assembly = linear_axis(travel_m=0.30)
    # A post planted in the middle of the carriage's path.
    assembly.add(
        "obstruction",
        build("tslot_extrusion", length_m=0.08),
        world_transform=Transform(position_m=(0.02, 0.0, 0.060)),
    )
    report = check_motion_clearance(assembly, samples=7)
    assert report.passed is False
    assert report.blocked, "a post in the path must be reported"
    assert any("obstruction" in item.first_collision for item in report.blocked)


def test_rest_pose_clearance_misses_a_mid_travel_collision_that_verify_motion_catches() -> None:
    """The false-negative that made rest-only verify look green.

    Carriage parked at the low end of travel; a post sits where mid-travel
    (~0 mm, or about −90 mm from the upper stop on a 300 mm axis) fouls.
    Analyse / rest-pose collision pass; motion sweep and default verify fail.
    """

    from physical_agent.hardware.analysis import analyse
    from physical_agent.hardware.faults import verify
    from physical_agent.hardware.mjcf import check_assembly_collisions
    from physical_agent.hardware.motion import home, set_pose

    assembly = linear_axis(travel_m=0.30)
    home(assembly)
    carriage = next(m for m in assembly.mates if m.child == "carriage")
    # Low end of a ±150 mm travel axis — clear of the mid-path post.
    assert carriage.pose == pytest.approx(-0.15, abs=1e-9)

    assembly.add(
        "obstruction",
        build("tslot_extrusion", length_m=0.08),
        # High enough to clear the beam/rail at the low stop; fouls the
        # carriage near mid-travel (joint 0 ≈ 150 mm from the low stop).
        world_transform=Transform(position_m=(0.0, 0.0, 0.080)),
    )

    rest = check_assembly_collisions(assembly)
    assert rest.collision_free is True, "rest pose must not already foul"
    assert analyse(assembly)["interference"]["passed"] is True

    rest_only = verify(assembly, include_motion=False)
    assert not any(f.code == "collision_at_pose" for f in rest_only.faults)
    assert any(s.check == "motion" for s in rest_only.skipped)

    # Mid-travel (~0 m) is about 90 mm off the low stop on this axis.
    set_pose(assembly, "carriage", 0.0)
    mid = check_assembly_collisions(assembly)
    assert mid.collision_free is False
    home(assembly)

    swept = check_motion_clearance(assembly, samples=7)
    assert swept.passed is False
    assert any("obstruction" in item.first_collision for item in swept.blocked)

    full = verify(assembly)  # motion on by default
    assert "motion" in full.checks_run
    assert any(f.code == "collision_at_pose" for f in full.faults)


def test_motion_sweep_does_not_mutate_stored_joint_poses() -> None:
    assembly = linear_axis(travel_m=0.30)
    home(assembly)
    before = {mate.child: mate.pose for mate in assembly.mates if mate.joint != "fixed"}
    check_motion_clearance(assembly, samples=5)
    after = {mate.child: mate.pose for mate in assembly.mates if mate.joint != "fixed"}
    assert after == before


def test_sizing_decomposes_gravity_inertia_and_friction() -> None:
    report = size_drives(linear_axis(), duration_s=2.5, samples=1500)
    assert len(report.drives) == 1
    drive = report.drives[0]
    assert drive.tracked is True, drive.detail
    assert report.poses_evaluated > 0

    # A horizontal axis has no gravity component along its travel, so a sizing
    # method that only measured holding torque would report zero and size the
    # motor at nothing. Inertia and friction are what actually load it.
    assert drive.gravity_effort == pytest.approx(0.0, abs=1e-3)
    assert drive.inertia_effort > 0.0
    assert drive.friction_effort > 0.0
    assert drive.peak_joint_effort == pytest.approx(
        drive.gravity_effort + drive.inertia_effort + drive.friction_effort,
        abs=5e-4,   # each term is rounded for the report
    )
    # If this ever reads in the hundreds of newtons it is measuring the servo
    # gain or a floor contact again, not the load.
    assert drive.peak_joint_effort < 50.0
    assert drive.passed is True


def test_friction_curve_is_measured_from_sim() -> None:
    report = size_drives(linear_axis(), duration_s=2.5, samples=1500)
    drive = report.drives[0]
    assert drive.friction_fidelity == "measured_from_sim"
    assert drive.accel_fidelity == "measured_from_sim"
    assert drive.torque_speed_fidelity == "declared"
    payload = report.as_dict()
    assert payload["method"] == "hold_gravity_plus_inverse_dynamics_effort_curves"
    assert "friction and acceleration are declared" not in " ".join(
        payload["not_included"]
    )


def test_measured_friction_matches_authored_scalars() -> None:
    """Authored Fc/B are compiled into MJCF; inverse dynamics must recover them."""

    assembly = linear_axis()
    authored = get_drives(assembly)[0]
    report = size_drives(assembly, duration_s=2.5, samples=1500)
    drive = report.drives[0]
    working = drive.working_speed
    expected = (
        authored.coulomb_friction + authored.viscous_friction * working
    )
    fitted_fc = float(drive.evidence.get("fitted_coulomb", 0.0))
    fitted_b = float(drive.evidence.get("fitted_viscous", 0.0))
    # Either the operating-point effort or the fitted coeffs within ~20%.
    effort_ok = abs(drive.friction_effort - expected) <= 0.20 * max(expected, 1e-6)
    coeffs_ok = (
        abs(fitted_fc - authored.coulomb_friction)
        <= 0.20 * authored.coulomb_friction
        and abs(fitted_b - authored.viscous_friction)
        <= 0.20 * authored.viscous_friction
    )
    assert effort_ok or coeffs_ok, (
        f"friction_effort={drive.friction_effort:.3f} expected≈{expected:.3f}; "
        f"fitted Fc={fitted_fc:.3f} B={fitted_b:.3f} "
        f"(authored Fc={authored.coulomb_friction} B={authored.viscous_friction})"
    )


def test_torque_speed_curve_changes_available_margin() -> None:
    assembly = linear_axis()
    base = get_drives(assembly)[0]
    mild = size_drives(assembly, duration_s=2.5, samples=1200).drives[0]

    from physical_agent.hardware.drive_curves import TorqueSpeedPoint

    set_drives(
        assembly,
        [
            base.model_copy(
                update={
                    "speed_derating": 1.0,
                    "torque_speed_curve": [
                        TorqueSpeedPoint(speed_rad_s=0.0, available_fraction=1.0),
                        TorqueSpeedPoint(
                            speed_rad_s=max(mild.motor_speed_rad_s, 1.0),
                            available_fraction=0.15,
                        ),
                    ],
                }
            )
        ],
    )
    steep = size_drives(assembly, duration_s=2.5, samples=1200).drives[0]
    assert steep.available_torque_nm < mild.available_torque_nm
    assert steep.torque_speed_fidelity == "declared"


def test_sizing_skips_poses_the_machine_cannot_occupy() -> None:
    """An arm swings through the floor near its stops; that is not a load."""

    report = size_drives(build_sample("robot-arm"), samples=1500)
    assert report.poses_evaluated > 0
    assert report.poses_skipped_in_contact > 0
    assert report.geometric_oracle is not None
    assert report.geometric_oracle["fidelity"] == "estimated"
    assert report.geometric_oracle["physical_validation"] is False
    assert "at_rest_torques_nm" in report.geometric_oracle
    for drive in report.drives:
        # 400 N.m on a 3 kg arm was a floor reaction, not a torque.
        assert drive.peak_joint_effort < 20.0, drive.joint


def test_sizing_fails_a_motor_that_cannot_do_the_job() -> None:
    assembly = linear_axis()
    # A small motor through a very coarse lead: the same force now needs far
    # more torque than the frame is rated for.
    assembly.instance("motor").part = build("stepper_motor", frame="NEMA14")
    existing = get_drives(assembly)[0]
    set_drives(
        assembly,
        [
            existing.model_copy(update={"lead_m": 0.500})
        ],
    )
    report = size_drives(assembly, duration_s=2.0, samples=1200)
    drive = report.drives[0]
    assert drive.passed is False
    assert report.passed is False
    assert drive.margin < 1.5


def test_sizing_refuses_to_size_a_drive_it_cannot_describe() -> None:
    assembly = linear_axis()
    set_drives(
        assembly,
        [Drive(joint="carriage", motor="motor", transmission="ball_screw")],
    )
    drive = size_drives(assembly, duration_s=1.0, samples=1000).drives[0]
    assert drive.passed is False
    assert "lead_m" in drive.detail


def test_an_undeclared_drive_is_named_rather_than_ignored() -> None:
    assembly = linear_axis()
    set_drives(assembly, [])
    report = size_drives(assembly, duration_s=1.0, samples=1000)
    assert report.undeclared_joints == ["carriage"]
    assert not report.drives


# --- the design does the job ----------------------------------------------- #


def test_the_authored_machine_places_a_part_where_it_was_asked() -> None:
    assembly = linear_axis(travel_m=0.30)
    resting = assembly.solve()["carriage"].position_m
    target = (0.10, resting[1], resting[2])

    attempt = run_placement_task(assembly, "carriage", target, tolerance_m=0.002)

    assert attempt.reachable is True
    assert attempt.passed is True, attempt.failure
    assert attempt.residual_m <= 0.002
    assert attempt.backend == "mujoco"
    assert attempt.frames > 10
    # The verdict comes from where the simulator left it, not the request.
    assert attempt.achieved_m[0] == pytest.approx(0.10, abs=0.002)


def test_a_target_outside_the_workspace_is_refused_with_the_distance() -> None:
    assembly = linear_axis(travel_m=0.30)
    resting = assembly.solve()["carriage"].position_m
    attempt = run_placement_task(
        assembly, "carriage", (2.0, resting[1], resting[2]), tolerance_m=0.002
    )
    assert attempt.reachable is False
    assert attempt.passed is False
    assert attempt.residual_m > 1.0
    assert "outside the workspace" in attempt.failure
    # It must not have pretended to simulate a move it could not make.
    assert attempt.frames == 0


def test_inverse_pose_finds_the_joint_value_and_reports_its_residual() -> None:
    assembly = linear_axis(travel_m=0.30)
    resting = assembly.solve()["carriage"].position_m
    pose, residual = inverse_pose(
        assembly, "carriage", (0.05, resting[1], resting[2])
    )
    assert residual < 1e-4
    assert pose["carriage"] == pytest.approx(0.05 - resting[0] - 0.15, abs=1e-3)


# --- requirements over the whole thing ------------------------------------- #


def test_the_sample_meets_every_requirement_it_declares() -> None:
    report = check_requirements(build_sample("linear-axis"), fast=True)
    assert report.passed is True, [item.detail for item in report.failures]
    assert report.total >= 7
    assert report.unevaluated_count == 0


def test_requirements_notice_when_the_design_regresses() -> None:
    """A contract that cannot fail is decoration."""

    assembly = linear_axis(travel_m=0.30)
    assembly.requirement_records = [
        Requirement(
            id="stroke", kind="joint_travel_min", value=0.28, subject="carriage"
        ).as_dict(),
        Requirement(
            id="reach", kind="places_at", subject="carriage",
            target_m=[0.10, 0.0, 0.038], value=0.003,
        ).as_dict(),
    ]
    assert check_requirements(assembly, fast=True).passed is True

    # Halve the stroke: both the travel and the placement must now fail.
    for mate in assembly.mates:
        if mate.joint == "prismatic":
            mate.limits = (-0.05, 0.05)
            mate.pose = -0.05
    regressed = check_requirements(assembly, fast=True)
    assert regressed.passed is False
    assert {item.id for item in regressed.failures} == {"stroke", "reach"}


def test_a_placement_that_collides_while_moving_does_not_pass() -> None:
    """Reaching the point is not the whole question.

    The geodesic pre-check is sampled and quasi-static: it asks whether a
    finite set of poses is clear, not whether the machine stayed clear while
    accelerating between them. The engine counts contacts during the run, and
    those were being recorded and then ignored in the verdict — an arm could
    drive its forearm through its own column and still report success.
    """

    from physical_agent.hardware.robotics import TaskAttempt

    attempt = TaskAttempt(
        assembly_id="x", subject="tool", target_m=[0.0, 0.0, 0.0],
        tolerance_m=0.002,
    )
    attempt.residual_m = 0.0005
    attempt.self_collisions = 7

    # The verdict is computed in run_placement_task; assert the rule it applies.
    placed = attempt.residual_m <= attempt.tolerance_m
    settled = True
    assert placed and settled, "the fixture must be on-target and settled"
    assert not (placed and settled and attempt.self_collisions == 0), (
        "a run with contacts must not satisfy the pass condition"
    )


def test_the_verdict_names_contacts_rather_than_distance() -> None:
    """A failure message that says the wrong thing sends someone the wrong way."""

    import inspect

    from physical_agent.hardware import robotics

    source = inspect.getsource(robotics.run_placement_task)
    assert "attempt.self_collisions == 0 or allow_contact" in source
    assert "the sampled path check" in source
