"""Shop documents, winding temperature, dynamic balance, and cable length.

Four checks that a design tool owes a physical machine and Franklin did not
make. Each is pinned by a case where the *old* answer was wrong in a specific,
nameable direction rather than merely absent:

* a tapping drill is not the thread diameter, and a schedule that says
  otherwise snaps a tap off in a finished part;
* a blank cut to the sum of the flange lengths is long by a bend deduction
  per bend;
* a continuous torque rating belongs to a motor *in a housing*, and quoting the
  datasheet for one in a printed bracket overstates it by about half;
* projecting the centre of mass onto the floor passes a trajectory that the
  zero-moment point does not, which is the direction that falls over.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from physical_agent.hardware.articulated_structure import (
    compile_articulated_structure,
)
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.shopfloor import (
    bend_allowance_m,
    bend_deduction_m,
    bend_table,
    drill_schedule,
    flat_pattern,
    flat_pattern_dxf,
    k_factor,
)


def _plate_pair() -> object:
    def plate(pid: str, name: str, thickness: float, kind: str) -> dict:
        radius = (0.0045 if kind == "clearance_hole" else 0.0033) / 2
        solids: list[dict] = [
            {
                "shape": "box", "size_m": [0.12, 0.08, thickness],
                "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
            }
        ]
        for x, y in ((0.045, 0.03), (-0.045, 0.03), (0.045, -0.03), (-0.045, -0.03)):
            solids.append(
                {
                    "shape": "cylinder", "radius_m": radius, "height_m": 0.05,
                    "position_m": [x, y, 0], "rotation_euler_xyz_rad": [0, 0, 0],
                    "operation": "cut", "designation": "M4", "hole_kind": kind,
                }
            )
        return {
            "id": pid, "name": name, "material": "5052-H32 aluminium",
            "solids": solids, "geometry_status": "constructive_shell",
            "sites": [
                {
                    "id": "top", "position_m": [0, 0, thickness / 2],
                    "x_axis": [1, 0, 0], "z_axis": [0, 0, 1],
                },
                {
                    "id": "bottom", "position_m": [0, 0, -thickness / 2],
                    "x_axis": [1, 0, 0], "z_axis": [0, 0, -1],
                },
            ],
        }

    assembly, _ = compile_articulated_structure(
        {
            "id": "s", "name": "S", "root_link": "lower", "free_standing": False,
            "root_transform": {
                "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
            },
            "links": [
                plate("lower", "Lower", 0.012, "tapped_hole"),
                plate("upper", "Upper", 0.002, "clearance_hole"),
            ],
            "joints": [
                {
                    "id": "j", "parent": "lower", "parent_site": "top",
                    "child": "upper", "child_site": "bottom",
                    "kind": "fixed", "limits": [0, 0], "pose": 0.0,
                }
            ],
        }
    )
    return assembly


# -- drill schedules -------------------------------------------------------- #


def test_a_tapped_hole_names_the_tapping_drill_not_the_thread() -> None:
    """The failure this prevents is a snapped tap in a finished part."""

    schedule = drill_schedule(_plate_pair())
    tapped = next(
        operation
        for part in schedule["parts"]
        for operation in part["operations"]
        if operation["kind"] == "tapped_hole"
    )
    assert tapped["drill_diameter_m"] == pytest.approx(0.0033)
    assert "M4" in tapped["tap"] and "0.70" in tapped["tap"]
    assert "not the thread diameter" in tapped["note"]


def test_a_clearance_hole_gets_no_tap() -> None:
    schedule = drill_schedule(_plate_pair())
    clearance = next(
        operation
        for part in schedule["parts"]
        for operation in part["operations"]
        if operation["kind"] == "clearance_hole"
    )
    assert clearance["tap"] == ""
    assert clearance["drill_diameter_m"] == pytest.approx(0.0045)


def test_holes_are_grouped_by_tool_and_located_in_the_parts_own_frame() -> None:
    schedule = drill_schedule(_plate_pair())
    assert schedule["hole_count"] == 8
    for part in schedule["parts"]:
        assert part["tool_changes"] == 1, "four identical holes are one setup"
        operation = part["operations"][0]
        assert operation["quantity"] == 4
        assert len(operation["positions_m"]) == 4
        # Part-local, not world: the part is set up in its own frame.
        assert all(abs(position[2]) < 1e-9 for position in operation["positions_m"])


def test_drills_are_ordered_largest_first() -> None:
    """A small drill dropped into a large hole walks; the reverse does not."""

    from physical_agent.hardware.shopfloor import DrillOperation, DrillSchedule

    schedule = DrillSchedule(
        instance_id="p", part_id="p", material="steel",
        operations=[
            DrillOperation(
                kind="clearance_hole", drill_diameter_m=d, depth_m=0.01,
                through=True, quantity=1,
            )
            for d in (0.010, 0.003, 0.006)
        ],
    )
    ordered = sorted(
        schedule.operations, key=lambda item: -item.drill_diameter_m
    )
    assert [item.drill_diameter_m for item in ordered] == [0.010, 0.006, 0.003]


# -- bend tables ------------------------------------------------------------ #


def test_the_bend_formulae_are_the_standard_ones() -> None:
    thickness, radius, angle = 0.002, 0.002, 90.0
    factor = k_factor(radius, thickness)
    assert factor == 0.38  # R/T = 1.0

    expected_ba = math.radians(angle) * (radius + factor * thickness)
    assert bend_allowance_m(angle, radius, thickness) == pytest.approx(expected_ba)

    ossb = (radius + thickness) * math.tan(math.radians(angle) / 2.0)
    assert bend_deduction_m(angle, radius, thickness) == pytest.approx(
        2 * ossb - expected_ba
    )


def test_the_blank_is_shorter_than_the_sum_of_the_flanges() -> None:
    """Cut to the sum and it comes out long by a deduction per bend."""

    table = bend_table(
        [{"id": "b1", "angle_deg": 90, "inside_radius_m": 0.002, "position_m": 0.04}],
        thickness_m=0.002,
        material="5052-H32 aluminium",
        flange_lengths_m=[0.04, 0.03],
    )
    assert table["sum_of_flanges_m"] == pytest.approx(0.070)
    assert table["flat_length_m"] < table["sum_of_flanges_m"]
    assert table["flat_length_m"] == pytest.approx(
        0.070 - table["total_bend_deduction_m"]
    )
    assert table["ok"]


def test_a_radius_too_tight_for_the_alloy_is_refused() -> None:
    """Known failure: bending below the minimum cracks the outside fibre."""

    table = bend_table(
        [{"id": "b1", "angle_deg": 90, "inside_radius_m": 0.0002, "position_m": 0.04}],
        thickness_m=0.002,
        material="Ti-6Al-4V",
    )
    assert not table["ok"]
    problem = " ".join(table["bends"][0]["problems"])
    assert "below 2.5xT" in problem
    assert "crack" in problem


def test_a_flange_a_brake_cannot_hold_is_refused() -> None:
    table = bend_table(
        [{"id": "b1", "angle_deg": 90, "inside_radius_m": 0.003, "position_m": 0.04}],
        thickness_m=0.003,
        material="5052-H32 aluminium",
        flange_lengths_m=[0.040, 0.006],
    )
    assert not table["ok"]
    assert any(
        "press brake cannot hold" in problem
        for bend in table["bends"]
        for problem in bend["problems"]
    )


def test_a_flange_count_that_does_not_match_the_bends_is_refused() -> None:
    with pytest.raises(ValueError, match="flange lengths were given"):
        bend_table(
            [{"id": "b1", "angle_deg": 90, "inside_radius_m": 0.002, "position_m": 0.04}],
            thickness_m=0.002,
            material="5052-H32 aluminium",
            flange_lengths_m=[0.04, 0.03, 0.02],
        )


# -- flat patterns ---------------------------------------------------------- #


def test_a_hole_too_close_to_a_bend_is_reported() -> None:
    pattern = flat_pattern(
        _plate_pair(), "upper", thickness_m=0.002,
        bends=[{"id": "b1", "angle_deg": 90, "inside_radius_m": 0.002, "position_m": 0.028}],
    )
    assert not pattern["ok"]
    assert any("pull oval" in problem for problem in pattern["problems"])


def test_a_flat_pattern_with_no_bends_is_the_footprint() -> None:
    pattern = flat_pattern(_plate_pair(), "upper", thickness_m=0.002)
    assert pattern["ok"]
    assert pattern["outline"]["width_m"] == pytest.approx(0.12, abs=1e-6)
    assert pattern["outline"]["height_m"] == pytest.approx(0.08, abs=1e-6)
    assert len(pattern["holes"]) == 4


def test_the_dxf_has_an_outline_holes_and_a_bend_layer() -> None:
    pattern = flat_pattern(
        _plate_pair(), "upper", thickness_m=0.002,
        bends=[{"id": "b1", "angle_deg": 90, "inside_radius_m": 0.002, "position_m": 0.01}],
    )
    text = flat_pattern_dxf(pattern)
    assert text.startswith("0\nSECTION")
    assert text.rstrip().endswith("EOF")
    assert text.count("CIRCLE") == 4
    assert "OUTLINE" in text and "BEND" in text
    # Millimetres: a blank a thousand times too small is the classic unit bug.
    assert "60.0000" in text  # half of a 120 mm plate


# -- thermal ---------------------------------------------------------------- #


def _motor_session() -> EditSession:
    import physical_agent.hardware.actuators  # noqa: F401 — registers builders

    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    session.add("frameless_bldc", {"size": "d80x25"}, instance_id="motor")
    return session


def test_thermal_refuses_to_invent_a_duty_schedule() -> None:
    from physical_agent.hardware.thermal import check_thermal

    report = check_thermal(_motor_session().assembly)
    assert report["ok"] is False
    assert report["applicable"] is False
    assert "no duty schedule" in report["reason"]


def test_the_same_motor_rates_differently_in_different_housings() -> None:
    """A continuous rating is a property of the motor *in a housing*."""

    from physical_agent.hardware.power_architecture import set_duty_schedule
    from physical_agent.hardware.thermal import check_thermal

    session = _motor_session()
    set_duty_schedule(
        session.assembly,
        [
            {"id": "stand", "duration_s": 8.0, "current_fraction": 0.35},
            {"id": "step", "duration_s": 2.0, "current_fraction": 1.0},
        ],
    )
    printed = check_thermal(session.assembly, mounting="printed_bracket")
    bonded = check_thermal(session.assembly, mounting="aluminium_housing_bonded")

    hot = printed["results"][0]
    cool = bonded["results"][0]
    assert hot["winding_temperature_c"] > cool["winding_temperature_c"]
    assert hot["sustainable_torque_nm"] < cool["sustainable_torque_nm"]
    # The printed bracket cannot deliver the catalogue rating; aluminium can.
    assert hot["sustainable_torque_nm"] < hot["catalogue_torque_nm"]
    assert cool["sustainable_torque_nm"] > cool["catalogue_torque_nm"]
    assert not hot["passed"] and cool["passed"]
    assert "printed bracket" not in bonded["mounting_note"]


def test_rms_not_mean_is_what_heats_a_winding() -> None:
    from physical_agent.hardware.power_architecture import DutySchedule
    from physical_agent.hardware.thermal import duty_rms_fraction

    schedule = DutySchedule.model_validate(
        {
            "phases": [
                {"id": "off", "duration_s": 3.0, "current_fraction": 0.0},
                {"id": "on", "duration_s": 1.0, "current_fraction": 1.0},
            ]
        }
    )
    rms, mean = duty_rms_fraction(schedule)
    assert mean == pytest.approx(0.25)
    assert rms == pytest.approx(0.5)
    assert rms > mean, "loss goes as the square of current"


def test_thermal_runaway_is_reported_as_such_not_as_a_temperature() -> None:
    from physical_agent.hardware.thermal import settle_temperature

    rise, _hot, _loss, converged = settle_temperature(
        rms_current_a=200.0, resistance_cold_ohm=0.5,
        thermal_resistance_k_per_w=3.2,
    )
    assert not converged


def test_the_sustainable_current_exactly_reaches_the_limit() -> None:
    from physical_agent.hardware.thermal import (
        settle_temperature,
        sustainable_current_a,
    )

    cold, resistance, limit, ambient = 0.15, 1.1, 155.0, 25.0
    current = sustainable_current_a(cold, resistance, limit, ambient)
    rise, _hot, _loss, converged = settle_temperature(
        current, cold, resistance, ambient
    )
    assert converged
    assert ambient + rise == pytest.approx(limit, abs=0.5)


# -- dynamic balance -------------------------------------------------------- #


def test_the_zmp_moves_by_h_over_g_times_acceleration() -> None:
    """The closed-form answer, which the whole check reduces to."""

    from physical_agent.hardware.zmp import GRAVITY, com_acceleration, zmp_from_com

    times = np.linspace(0.0, 2.0, 201)
    height, acceleration = 1.0, 2.0
    com = np.column_stack(
        [
            0.5 * acceleration * times**2,
            np.zeros_like(times),
            np.full_like(times, height),
        ]
    )
    measured = com_acceleration(times, com)
    zmp, free_fall = zmp_from_com(com, measured)
    middle = 100
    assert measured[middle][0] == pytest.approx(acceleration, rel=1e-6)
    assert com[middle][0] - zmp[middle][0] == pytest.approx(
        height / GRAVITY * acceleration, rel=1e-6
    )
    assert not free_fall.any()


def test_standing_still_the_dynamic_answer_is_the_static_one() -> None:
    """Which is why the old check was right for standing, and only for it."""

    from physical_agent.hardware.zmp import com_acceleration, zmp_from_com

    times = np.linspace(0.0, 2.0, 201)
    com = np.column_stack(
        [np.zeros_like(times), np.zeros_like(times), np.full_like(times, 1.0)]
    )
    zmp, _ = zmp_from_com(com, com_acceleration(times, com))
    assert np.abs(zmp).max() < 1e-9


def test_free_fall_is_flagged_rather_than_given_a_huge_number() -> None:
    from physical_agent.hardware.zmp import GRAVITY, zmp_from_com

    com = np.array([[0.0, 0.0, 1.0]] * 5)
    falling = np.array([[1.0, 0.0, -GRAVITY]] * 5)
    _zmp, free_fall = zmp_from_com(com, falling)
    assert free_fall.all()


def test_a_short_trajectory_gives_no_dynamic_answer() -> None:
    """Two frames cannot be differentiated twice, and saying so beats guessing."""

    from physical_agent.hardware.zmp import judge_dynamic_balance

    class _Frame:
        def __init__(self, t: float) -> None:
            self.t = t
            self.com_m = [0.0, 0.0, 1.0]
            self.ground_contacts: list = []

    class _Trajectory:
        assembly_id = "x"
        frames = [_Frame(0.0), _Frame(0.1)]

    class _Simulation:
        trajectory = _Trajectory()

    report = judge_dynamic_balance(_Simulation())
    assert report["ok"] is False
    assert "fewer than three frames" in report["reason"]


# -- cable routing ---------------------------------------------------------- #


def _route(diameter_m: float = 0.006, duty: str = "flexing") -> list[dict]:
    return [
        {
            "id": "loom", "net": "can_bus",
            "outside_diameter_m": diameter_m, "duty": duty,
            "waypoints": [
                {"instance_id": "column", "position_m": [0.0, 0.0, 0.05]},
                {"instance_id": "turret", "position_m": [0.03, 0.0, 0.05]},
                {"instance_id": "upper_arm", "position_m": [0.02, 0.0, 0.02]},
                {"instance_id": "forearm", "position_m": [0.05, 0.0, 0.0]},
            ],
        }
    ]


def test_a_route_is_measured_across_the_range_of_motion() -> None:
    """A harness that fits at rest and tears at full extension."""

    from physical_agent.hardware.routing import check_routes

    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    report = check_routes(session.assembly, _route())
    route = report["routes"][0]
    assert len(route["measurements"]) > 1, "more than the rest pose is sampled"
    assert route["maximum_length_m"] > route["minimum_length_m"]
    assert route["travel_m"] > 0.0
    # Cut for the longest pose, with slack and service loops on top.
    assert route["cut_length_m"] > route["maximum_length_m"]


def test_the_bend_radius_scales_with_the_cable_and_its_duty() -> None:
    from physical_agent.hardware.routing import CableRoute

    fixed = CableRoute.model_validate(
        {**_route(0.006, "fixed")[0], "id": "a"}
    )
    flexing = CableRoute.model_validate(
        {**_route(0.006, "continuous_flex")[0], "id": "b"}
    )
    assert fixed.minimum_bend_radius_m == pytest.approx(0.024)
    assert flexing.minimum_bend_radius_m == pytest.approx(0.060)


def test_a_corner_tighter_than_the_cable_will_take_is_reported() -> None:
    from physical_agent.hardware.routing import check_routes

    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    tight = [
        {
            "id": "tight", "net": "n", "outside_diameter_m": 0.006,
            "duty": "continuous_flex",
            "waypoints": [
                {"instance_id": "column", "position_m": [0.0, 0.0, 0.0]},
                {"instance_id": "column", "position_m": [0.008, 0.0, 0.0]},
                {"instance_id": "column", "position_m": [0.008, 0.008, 0.0]},
            ],
        }
    ]
    report = check_routes(session.assembly, tight)
    route = report["routes"][0]
    assert not route["passed"]
    problem = " ".join(route["problems"])
    assert "turns 90°" in problem
    assert "60.0 mm" in problem  # 10 x 6 mm
    # One message per corner, not one per pose that corner is tight at.
    assert len(route["problems"]) == 1


def test_a_route_naming_an_unknown_instance_says_so() -> None:
    from physical_agent.hardware.routing import check_routes

    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    bad = _route()
    bad[0]["waypoints"][0]["instance_id"] = "not_a_part"
    with pytest.raises(KeyError, match="has no instance"):
        check_routes(session.assembly, bad)


# -- what a shop asked for and could not get -------------------------------- #


def _hip_bracket():
    """A real bracket: tapped mounting pattern, a bearing seat, a pocket."""

    thickness = 0.012
    solids = [
        {
            "shape": "box", "size_m": [0.090, 0.070, thickness],
            "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
        }
    ]
    for x, y in ((0.032, 0.024), (-0.032, 0.024), (0.032, -0.024), (-0.032, -0.024)):
        solids.append(
            {
                "shape": "cylinder", "radius_m": 0.0042 / 2, "height_m": 0.05,
                "position_m": [x, y, 0], "rotation_euler_xyz_rad": [0, 0, 0],
                "operation": "cut", "designation": "M5", "hole_kind": "tapped_hole",
            }
        )
    solids.append(
        {
            "shape": "cylinder", "radius_m": 0.014, "height_m": 0.05,
            "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
            "operation": "cut", "fit": "H7/k6", "note": "6001 bearing seat",
        }
    )
    assembly, _ = compile_articulated_structure(
        {
            "id": "hip", "name": "Hip bracket", "root_link": "bracket",
            "free_standing": False,
            "root_transform": {
                "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
            },
            "links": [
                {
                    "id": "bracket", "name": "Hip bracket", "solids": solids,
                    "material": "6061-T6 aluminium",
                    "geometry_status": "constructive_shell",
                    "sites": [
                        {
                            "id": "face", "position_m": [0, 0, thickness / 2],
                            "x_axis": [1, 0, 0], "z_axis": [0, 0, 1],
                        }
                    ],
                }
            ],
            "joints": [],
        }
    )
    return assembly


def test_a_bearing_seat_reaches_the_drill_schedule() -> None:
    """It used to reach the mass integral and no manufacturing document at all.

    A bore carries no thread, so the port was never emitted, so the most
    expensive and tightest-toleranced feature on the part was invisible to the
    drawing, the hole table and the schedule. A shop would have quoted the
    plate without it.
    """

    schedule = drill_schedule(_hip_bracket())
    bores = [
        operation
        for part in schedule["parts"]
        for operation in part["operations"]
        if operation["kind"] == "bore"
    ]
    assert len(bores) == 1
    assert bores[0]["drill_diameter_m"] == pytest.approx(0.028)
    assert bores[0]["tap"] == "", "a bearing seat is bored, not tapped"
    assert "H7/k6" in bores[0]["note"]
    assert "6001 bearing seat" in bores[0]["note"]


def test_a_bearing_seat_is_drawn_and_tabled() -> None:
    from physical_agent.hardware.drawing import part_drawing

    drawing = part_drawing(_hip_bracket(), "bracket", sheet="A4")
    assert drawing["hole_count"] == 5, "four tapped holes and the bore"
    diameters = {round(item["diameter_m"], 4) for item in drawing["hole_table"]}
    assert 0.028 in diameters
    top = drawing["svg"].split('data-view="TOP"')[1].split("</g>")[0]
    assert top.count('class="hole"') == 5


def test_no_screw_is_put_through_a_bearing_seat() -> None:
    """A bore is a machined feature, not a fastener hole."""

    from physical_agent.hardware.fasteners import fastener_schedule

    schedule = fastener_schedule(_hip_bracket())
    assert schedule["pattern_count"] == 4
    assert schedule["specified_count"] == 4


def test_a_bore_can_declare_its_fit() -> None:
    """Without one a press fit is just a diameter, and the shop has to ask."""

    from physical_agent.hardware.fits import analyse_fits

    report = analyse_fits(_hip_bracket())
    assert report.unevaluated == []


def test_a_fit_on_an_additive_primitive_is_refused() -> None:
    from pydantic import ValidationError

    from physical_agent.hardware.articulated_structure import StructureSolidSpec

    with pytest.raises(ValidationError, match="a fit describes a bore"):
        StructureSolidSpec.model_validate(
            {
                "shape": "cylinder", "radius_m": 0.014, "height_m": 0.01,
                "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
                "fit": "H7",
            }
        )
