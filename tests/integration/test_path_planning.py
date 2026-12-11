"""Geodesic C-space path planning: endpoints clear is not path clear."""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.catalogue import build
from physical_agent.hardware.path_planning import (
    check_path_clearance,
    collisions_at,
    plan_motion_path,
)
from physical_agent.hardware.robotics import run_placement_task
from physical_agent.hardware.samples import build_sample, linear_axis
from physical_agent.hardware.solids import Transform

pytestmark = pytest.mark.slow


def _axis_with_midpath_post(travel_m: float = 0.30):
    """Carriage ends are free; the geodesic midpoint hits a planted post.

    The post sits beside the mid-travel carriage envelope and clears the beam
    and rail, so endpoint collision checks stay empty.
    """

    assembly = linear_axis(travel_m=travel_m)
    assembly.add(
        "obstruction",
        build("tslot_extrusion", length_m=0.05),
        world_transform=Transform(position_m=(0.0, 0.025, 0.042)),
    )
    return assembly


def test_clear_endpoints_with_blocked_midpoint_fail_the_geodesic() -> None:
    assembly = _axis_with_midpath_post()
    low, high = -0.15, 0.15

    assert collisions_at(assembly, {"carriage": low}) == []
    assert collisions_at(assembly, {"carriage": high}) == []

    plan = check_path_clearance(
        assembly, {"carriage": low}, {"carriage": high}, samples=17
    )
    assert plan.collision_free is False
    assert plan.blocked
    assert any("obstruction" in c for s in plan.blocked for c in s.contacts)
    assert "path fouls" in plan.failure
    assert "sampling" in plan.as_dict()["coverage_note"].lower() or (
        "samples" in plan.as_dict()["coverage_note"]
    )


def test_placement_refuses_a_fouling_geodesic_without_simulating() -> None:
    assembly = _axis_with_midpath_post()
    resting = assembly.solve()["carriage"].position_m
    # Start is already at the low stop; ask for the far end of travel.
    target = (resting[0] + 0.30, resting[1], resting[2])

    attempt = run_placement_task(
        assembly, "carriage", target, tolerance_m=0.002
    )

    assert attempt.reachable is True, attempt.failure
    assert attempt.path_checked is True
    assert attempt.path_collision_free is False
    assert attempt.passed is False
    assert attempt.frames == 0
    assert "path fouls" in attempt.failure


def test_a_clear_geodesic_passes_and_placement_still_works() -> None:
    assembly = linear_axis(travel_m=0.30)
    plan = check_path_clearance(
        assembly, {"carriage": -0.15}, {"carriage": 0.12}, samples=13
    )
    assert plan.collision_free is True
    assert plan.sample_count == 13
    assert plan.length_metric >= 0.0
    assert plan.method == "geodesic"

    resting = assembly.solve()["carriage"].position_m
    attempt = run_placement_task(
        assembly,
        "carriage",
        (0.10, resting[1], resting[2]),
        tolerance_m=0.002,
    )
    assert attempt.path_checked is True
    assert attempt.path_collision_free is True
    assert attempt.passed is True, attempt.failure
    assert attempt.frames > 10


def test_geodesic_samples_stay_inside_joint_limits() -> None:
    assembly = linear_axis(travel_m=0.20)
    plan = check_path_clearance(
        assembly, {"carriage": -0.10}, {"carriage": 0.10}, samples=11
    )
    for sample in plan.samples:
        value = sample.joints["carriage"]
        assert -0.10 <= value <= 0.10


def test_mass_matrix_geodesic_on_an_arm_reports_metric_length() -> None:
    assembly = build_sample("robot-arm")
    start = {
        mate.child: mate.pose
        for mate in assembly.mates
        if mate.joint != "fixed"
    }
    goal = dict(start)
    moved = False
    for mate in assembly.mates:
        if mate.child not in goal or mate.joint != "revolute":
            continue
        lo, hi = mate.limits
        # Step a quarter of travel from the current pose, clamped.
        delta = 0.25 * (hi - lo)
        candidate = min(max(mate.pose + delta, lo), hi)
        if abs(candidate - mate.pose) < 1e-6:
            candidate = min(max(mate.pose - delta, lo), hi)
        if abs(candidate - mate.pose) > 1e-6:
            goal[mate.child] = candidate
            moved = True
            break
    assert moved, "robot-arm sample must expose a movable revolute joint"
    plan = plan_motion_path(assembly, start, goal, samples=11)
    assert plan.sample_count == 11
    assert plan.length_euclidean > 0.0
    assert plan.length_metric > 0.0
    assert plan.metric == "mass_matrix"
