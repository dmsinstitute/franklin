"""Inverse kinematics on a serial chain, and what it refuses to do.

The previous solver searched a grid and walked downhill. That is fine for one
prismatic axis and wrong in two ways for an arm: the grid costs
``samples ** joints`` forward solves, and coordinate descent stalls where the
joints are coupled. These tests pin both the capability and its limits.
"""

from __future__ import annotations

import math
import time

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.kinematics import (
    jacobian,
    solve_ik,
    tool_frame,
    workspace_samples,
)
from physical_agent.hardware.motion import motion_axes
from physical_agent.hardware.robotics import run_placement_task
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Transform

pytestmark = pytest.mark.slow


def test_the_arm_is_a_serial_chain_with_three_revolute_joints() -> None:
    arm = build_sample("robot-arm")
    axes = motion_axes(arm)
    assert [axis.kind for axis in axes] == ["revolute"] * 3
    assert {axis.instance_id for axis in axes} == {
        "turret", "upper_arm", "forearm"
    }
    # Coupled, not independent: one joint moves the tool in several
    # coordinates at once, which is what a grid search cannot follow.
    shoulder = next(a for a in axes if a.instance_id == "upper_arm")
    low = tool_frame(arm, "tool", {"upper_arm": shoulder.lower}).position_m
    high = tool_frame(arm, "tool", {"upper_arm": shoulder.upper}).position_m
    moved = [abs(a - b) for a, b in zip(high, low, strict=True)]
    assert moved[0] > 0.05, moved
    assert moved[2] > 0.05, moved


def test_ik_reaches_points_the_arm_can_actually_reach() -> None:
    arm = build_sample("robot-arm")
    sampled = workspace_samples(arm, "tool", count=60)
    assert sampled["joint_count"] == 3
    assert sampled["max_radius_m"] > 0.1

    for point in sampled["points_m"][:8]:
        result = solve_ik(arm, "tool", tuple(point))
        assert result.converged, result.detail
        assert result.position_error_m <= 1e-4
        # And the joints it returned really do put the tool there.
        achieved = tool_frame(arm, "tool", result.joints).position_m
        assert achieved == pytest.approx(point, abs=2e-4)


def test_ik_reports_a_residual_instead_of_pretending() -> None:
    arm = build_sample("robot-arm")
    result = solve_ik(arm, "tool", (3.0, 0.0, 0.4))
    assert result.converged is False
    assert result.position_error_m > 2.0
    assert "short" in result.detail
    # Pinned against its stops is the signature of asking for too much.
    assert result.at_limit


def test_ik_respects_joint_limits() -> None:
    arm = build_sample("robot-arm")
    axes = {axis.instance_id: axis for axis in motion_axes(arm)}
    sampled = workspace_samples(arm, "tool", count=40)
    for point in sampled["points_m"][:6]:
        result = solve_ik(arm, "tool", tuple(point))
        for name, value in result.joints.items():
            assert axes[name].lower - 1e-9 <= value <= axes[name].upper + 1e-9


def test_ik_scales_where_the_grid_search_could_not() -> None:
    """The reason for the rewrite, measured rather than asserted."""

    arm = build_sample("robot-arm")
    target = tuple(workspace_samples(arm, "tool", count=20)["points_m"][3])

    start = time.perf_counter()
    result = solve_ik(arm, "tool", target)
    elapsed = time.perf_counter() - start

    assert result.converged
    # A 9-sample grid over three joints is 729 forward solves before any
    # refinement; damped least squares converges in tens of iterations.
    assert result.iterations < 100
    assert elapsed < 2.0


def test_collision_aware_ik_rejects_a_pose_that_folds_the_arm_into_itself() -> None:
    """A pose that reaches the point through the column is not a solution."""

    arm = build_sample("robot-arm")
    # Somewhere behind and below the shoulder, where the arm must double back.
    target = (-0.02, 0.0, 0.30)

    blind = solve_ik(arm, "tool", target, avoid_self_collision=False)
    aware = solve_ik(
        arm, "tool", target, avoid_self_collision=True, restarts=8
    )

    assert blind.collision_checked is False
    assert aware.collision_checked is True
    # Either it found a clean branch, or it says why it could not — but it
    # never reports a colliding pose as converged.
    if aware.converged:
        assert aware.collision_free is True
    else:
        assert aware.colliding_pairs or aware.position_error_m > 1e-4


def test_the_jacobian_matches_a_finite_difference_of_the_tool() -> None:
    arm = build_sample("robot-arm")
    axes = motion_axes(arm)
    joints = {axis.instance_id: axis.pose for axis in axes}
    matrix = jacobian(arm, "tool", axes, joints)

    assert matrix.shape == (3, 3)
    step = 1e-4
    for index, axis in enumerate(axes):
        moved = dict(joints)
        moved[axis.instance_id] = joints[axis.instance_id] + step
        delta = (
            tool_frame(arm, "tool", moved).matrix[:3, 3]
            - tool_frame(arm, "tool", joints).matrix[:3, 3]
        ) / step
        assert matrix[:, index] == pytest.approx(delta, abs=2e-3)


def test_a_design_with_no_joints_says_so_rather_than_failing() -> None:
    fixed = Assembly(id="fixed", name="Fixed")
    fixed.add(
        "block", build("linear_carriage"), world_transform=Transform()
    )
    result = solve_ik(fixed, "block", (1.0, 0.0, 0.0))
    assert result.converged is False
    assert "no joints" in result.detail


def test_orientation_on_an_under_actuated_chain_is_reported_not_faked() -> None:
    arm = build_sample("robot-arm")
    result = solve_ik(
        arm, "tool", (0.15, 0.0, 0.40), target_rotation_deg=(0.0, 0.0, 0.0)
    )
    assert result.objective == "pose"
    # Three joints cannot generally satisfy six constraints, and the solver
    # must say that rather than returning a pose that quietly misses.
    assert "cannot generally satisfy" in result.detail


# --- the arm does a job ----------------------------------------------------- #


def test_the_arm_places_its_tool_where_it_was_asked() -> None:
    arm = build_sample("robot-arm")
    reachable = workspace_samples(arm, "tool", count=40)["points_m"]
    target = tuple(reachable[7])

    attempt = run_placement_task(
        arm, "tool", target, tolerance_m=0.005, duration_s=3.0, samples=2500
    )
    assert attempt.reachable is True
    assert attempt.passed is True, attempt.failure
    assert attempt.residual_m <= 0.005
    assert attempt.frames > 10


def test_the_simulated_arm_agrees_with_its_own_kinematics() -> None:
    """A body tree that disagrees with solve() is simulating another machine.

    This caught a real error: the joint was placed at the parent port rather
    than at the mate, so MuJoCo rotated the mate offset too and every link
    below the first offset revolute joint ended up somewhere else.
    """

    from physical_agent.hardware.articulated import simulate_motion

    arm = build_sample("robot-arm")
    solution = solve_ik(arm, "tool", (0.18, 0.0, 0.36))
    assert solution.converged

    simulation = simulate_motion(
        arm, solution.joints, duration_s=3.0, samples=2500
    )
    final = simulation.trajectory.frames[-1]
    for name in ("column", "turret", "upper_arm", "forearm", "tool"):
        recorded = final.poses[name][:3]
        predicted = tool_frame(arm, name, simulation.reached).position_m
        assert recorded == pytest.approx(predicted, abs=1e-3), (
            f"{name}: simulation and kinematics disagree"
        )


def test_a_revolute_joint_with_an_offset_pivots_about_the_mate() -> None:
    """The offset must not rotate with the joint."""

    assembly = Assembly(id="pivot", name="Pivot")
    assembly.add(
        "base", build("tslot_extrusion", length_m=0.20),
        world_transform=Transform(),
    )
    assembly.add("arm", build("tslot_extrusion", length_m=0.20))
    assembly.mate(
        "arm", "slot_yn", "base", "slot_yp",
        slide_m=(0.050, 0.0),
        joint="revolute", limits=(-1.5, 1.5),
    )
    # The pivot sits 50 mm along the base from its centre, so the arm's own
    # centre traces a circle about that point rather than about the origin.
    at_zero = assembly.solve({"arm": 0.0})["arm"].position_m
    turned = assembly.solve({"arm": math.pi / 2})["arm"].position_m
    pivot = (0.0, 0.020, 0.050)
    radius_zero = math.dist(at_zero, pivot)
    radius_turned = math.dist(turned, pivot)
    assert radius_zero == pytest.approx(radius_turned, abs=1e-9)
