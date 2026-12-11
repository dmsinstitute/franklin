"""Specify, test, diagnose, search — the loop an agent needs to design a robot.

The interesting assertions are the ones about *not* passing: a mission with no
waypoints, or one where nothing could be evaluated, must report that rather
than pass vacuously. A verdict that is true only because nothing was checked is
the failure mode worth guarding.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mujoco")

from physical_agent.hardware.mission import (
    Mission,
    Waypoint,
    _blocking_pair,
    run_mission,
    search_parameters,
)
from physical_agent.hardware.samples import build_sample, robot_arm

pytestmark = pytest.mark.slow


def test_a_mission_with_no_waypoints_does_not_pass() -> None:
    report = run_mission(build_sample("robot-arm"), Mission(id="empty"))
    assert not report.passed
    assert "no waypoints" in report.detail


def test_an_unreachable_point_reports_how_far_short_it_fell() -> None:
    """A bare 'unreachable' gives a search nothing to descend."""

    mission = Mission(id="far", waypoints=[
        Waypoint(id="out", subject="tool", target_m=(0.60, 0.0, 0.40)),
    ])
    report = run_mission(build_sample("robot-arm"), mission)

    assert not report.passed
    diagnosis = report.results[0].diagnosis
    assert diagnosis["kind"] == "unreachable"
    assert diagnosis["shortfall_m"] > 0.1, "the arm reaches about 208 mm"
    assert diagnosis["suggests"]


def test_a_missing_subject_is_an_error_not_a_silent_failure() -> None:
    mission = Mission(id="ghost", waypoints=[
        Waypoint(id="w", subject="no_such_part", target_m=(0.1, 0.0, 0.4)),
    ])
    report = run_mission(build_sample("robot-arm"), mission)
    assert not report.passed
    assert report.evaluated_count == 0
    assert report.results[0].diagnosis["kind"] == "error"
    assert "no waypoint could be evaluated" in report.detail


def test_causes_are_rolled_up_so_a_pattern_is_visible() -> None:
    mission = Mission(id="two", waypoints=[
        Waypoint(id="a", subject="tool", target_m=(0.70, 0.0, 0.40)),
        Waypoint(id="b", subject="tool", target_m=(0.0, 0.70, 0.40)),
    ])
    report = run_mission(build_sample("robot-arm"), mission)
    assert not report.passed
    assert report.causes
    top = report.causes[0]
    assert top["kind"] == "unreachable" and top["count"] == 2
    assert sorted(top["waypoints"]) == ["a", "b"]


def test_the_blocking_pair_is_the_parts_not_the_sample_index() -> None:
    """Both are slash-separated; only one of them names geometry."""

    assert _blocking_pair(
        "path fouls at sample 6/16: column/upper_arm"
    ) == "column/upper_arm"
    assert _blocking_pair("nothing here") == ""


# --- search ----------------------------------------------------------------- #


def test_search_finds_a_design_that_reaches_what_the_stock_arm_cannot() -> None:
    mission = Mission(id="reach", waypoints=[
        Waypoint(id="out", subject="tool", target_m=(0.30, 0.0, 0.42),
                 tolerance_m=0.004),
    ])
    stock = run_mission(robot_arm(), mission)
    assert not stock.passed
    shortfall = stock.results[0].diagnosis["shortfall_m"]

    def build(values):
        return robot_arm(
            upper_arm_m=values["upper_arm_m"], forearm_m=values["forearm_m"]
        )

    result = search_parameters(
        build, mission,
        {"upper_arm_m": [0.22, 0.34, 0.46], "forearm_m": [0.18, 0.30, 0.42]},
        duration_s=1.2, samples=2000,
    )
    assert result.passed, result.trail
    assert result.best_parameters["upper_arm_m"] > 0.22, (
        "the stock length was already known not to reach"
    )
    # A 2-D product grid is not ordered by total length, so trail scores are
    # not globally monotonic. Along each fixed forearm, longer upper arm must
    # not score worse — otherwise the search is a lottery.
    scored = [item["score"] for item in result.trail if item.get("built")]
    by_forearm: dict[float, list[float]] = {}
    for item in result.trail:
        if not item.get("built"):
            continue
        forearm = item["parameters"]["forearm_m"]
        by_forearm.setdefault(forearm, []).append(item["score"])
    for forearm, scores in by_forearm.items():
        assert scores == sorted(scores, reverse=True), (forearm, scores)
    assert result.best_score == min(scored)
    assert scored[-1] < shortfall


def test_a_search_over_nothing_is_refused() -> None:
    mission = Mission(id="m", waypoints=[])
    with pytest.raises(ValueError, match="at least one parameter"):
        search_parameters(lambda _: robot_arm(), mission, {})
    with pytest.raises(ValueError, match="no values to try"):
        search_parameters(lambda _: robot_arm(), mission, {"a": []})


def test_a_candidate_that_cannot_be_built_is_recorded_not_swallowed() -> None:
    mission = Mission(id="m", waypoints=[
        Waypoint(id="w", subject="tool", target_m=(0.15, 0.0, 0.42)),
    ])

    def build(values):
        if values["upper_arm_m"] < 0:
            raise ValueError("a negative link is not a link")
        return robot_arm(upper_arm_m=values["upper_arm_m"])

    result = search_parameters(
        build, mission, {"upper_arm_m": [-0.1]}, duration_s=1.0, samples=2000
    )
    assert result.evaluated == 1
    assert result.trail[0]["built"] is False
    assert "not a link" in result.trail[0]["error"]
