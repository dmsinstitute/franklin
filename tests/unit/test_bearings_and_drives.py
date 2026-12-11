"""Bearings sized against measured load, and drives that are not servo-only.

Two long-standing shapes of failure are pinned here.

A bearing chosen by bore diameter is not chosen at all: the question is whether
it carries the overturning moment at its joint, and a deep-groove ball bearing
never does at any size. The check has to refuse it rather than derate it.

A drive stack that hardcodes ``frame='standard'`` and mates to a port called
``output`` is a hobby-servo stack wearing a general name. Asking it for a
brushless motor raised ``TypeError``; asking for a stepper failed on a missing
port. Both were reported as Franklin breaking rather than as anything the
author could fix.
"""

from __future__ import annotations

import pytest

import physical_agent.hardware.actuators  # noqa: F401 — registers builders
from physical_agent.hardware.bearings import (
    BEARING_RATINGS,
    JointBearingLoad,
    check_bearings,
    equivalent_load_n,
    l10_life_mrev,
    measure_joint_loads,
    select_bearing,
)
from physical_agent.hardware.drive_stack import (
    actuator_output_port,
    actuator_torque_evidence,
    add_rotary_drive_stack,
    default_builder_parameters,
)
from physical_agent.hardware.editor import EditSession, make_part
from physical_agent.hardware.samples import build_sample


def _arm() -> EditSession:
    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    return session


# -- bearings --------------------------------------------------------------- #


def test_load_is_measured_from_the_design_not_declared() -> None:
    loads = measure_joint_loads(_arm().assembly)
    assert loads, "a three-axis arm has movable joints to weigh"
    for load in loads:
        assert load.supported_mass_kg > 0
        assert load.moment_nm >= 0
        # Weight has to go somewhere: radial plus axial cannot both be zero.
        assert load.radial_force_n + load.axial_force_n > 0


def test_a_longer_moment_arm_raises_the_moment() -> None:
    near = JointBearingLoad(
        joint="j", parent="p", supported_mass_kg=10.0, moment_arm_m=0.05,
        radial_force_n=98.1, axial_force_n=0.0, moment_nm=4.9,
    )
    far = near.model_copy(update={"moment_arm_m": 0.5, "moment_nm": 49.0})
    assert far.moment_nm > near.moment_nm


def test_a_deep_groove_ball_bearing_is_refused_a_moment_load() -> None:
    """Not derated into one: a single one does not take moment at any size."""

    load = JointBearingLoad(
        joint="knee", parent="thigh", supported_mass_kg=8.0, moment_arm_m=0.30,
        radial_force_n=78.5, axial_force_n=0.0, moment_nm=23.5,
    )
    result = select_bearing(load)
    assert result["selected"] is not None
    assert result["selected"]["kind"] in {"angular_contact", "crossed_roller"}
    reasons = {item["reason"] for item in result["rejected"]}
    assert "no_moment_capacity" in reasons or all(
        BEARING_RATINGS[item["designation"]].carries_moment
        for item in result["rejected"]
        if item["designation"] in BEARING_RATINGS
    )


def test_a_load_nothing_carries_says_so_and_says_what_to_do() -> None:
    load = JointBearingLoad(
        joint="hip", parent="pelvis", supported_mass_kg=400.0, moment_arm_m=2.0,
        radial_force_n=3924.0, axial_force_n=0.0, moment_nm=7848.0,
    )
    result = select_bearing(load)
    assert result["selected"] is None
    assert "no catalogued bearing carries" in result["detail"]
    assert "second bearing" in result["detail"]


def test_the_binding_constraint_is_named() -> None:
    """"Run it slower" and "buy a bigger one" are different answers."""

    load = JointBearingLoad(
        joint="j", parent="p", supported_mass_kg=50.0, moment_arm_m=0.10,
        radial_force_n=490.0, axial_force_n=0.0, moment_nm=49.0,
    )
    result = select_bearing(load)
    assert result["selected"]["binding_constraint"] in {
        "static", "life", "moment", "none",
    }


def test_life_falls_as_the_cube_of_load_for_a_ball_bearing() -> None:
    rating = BEARING_RATINGS["6004-2RS"]
    assert l10_life_mrev(rating, rating.dynamic_c_n) == pytest.approx(1.0)
    assert l10_life_mrev(rating, rating.dynamic_c_n / 2) == pytest.approx(8.0)
    assert l10_life_mrev(rating, 0.0) is None


def test_axial_load_costs_more_than_radial_on_a_deep_groove() -> None:
    rating = BEARING_RATINGS["6004-2RS"]
    radial_only = equivalent_load_n(1000.0, 0.0, rating)
    with_axial = equivalent_load_n(1000.0, 1000.0, rating)
    assert with_axial > radial_only


def test_a_joint_with_no_bearing_is_reported() -> None:
    report = check_bearings(_arm().assembly)
    assert report["unbeared_count"] == report["joint_count"]
    assert all(item["fitted"] == [] for item in report["joints"])
    assert "No inertial term" in report["scope"]


def test_the_verifier_reports_bearings_only_when_asked() -> None:
    from physical_agent.hardware.faults import verify

    assembly = _arm().assembly
    loud = verify(assembly, include_motion=False, include_completeness=True)
    assert "bearings" in loud.checks_run
    assert "bearing_missing" in {fault.code for fault in loud.faults}
    quiet = verify(assembly, include_motion=False)
    assert "bearing_missing" not in {fault.code for fault in quiet.faults}


# -- drives ----------------------------------------------------------------- #


def test_a_default_is_chosen_for_the_builder_not_forced_on_it() -> None:
    """``frame='standard'`` on a brushless motor was a raw TypeError."""

    assert default_builder_parameters("hobby_servo", None) == {"frame": "standard"}
    assert default_builder_parameters("brushless_motor", None) == {}
    # A caller's own parameters pass through untouched.
    assert default_builder_parameters("stepper_motor", {"frame": "NEMA23"}) == {
        "frame": "NEMA23"
    }


@pytest.mark.parametrize(
    ("builder", "parameters"),
    [
        ("hobby_servo", None),
        ("stepper_motor", {"frame": "NEMA23"}),
        ("brushless_motor", {"diameter_m": 0.08, "length_m": 0.03, "mass_kg": 0.4}),
        ("frameless_bldc", {"size": "d80x25"}),
    ],
)
def test_every_actuator_kind_mounts_without_a_typeerror(
    builder: str, parameters: dict | None
) -> None:
    session = _arm()
    build = add_rotary_drive_stack(
        session, "forearm", actuator_builder=builder,
        actuator_params=parameters, mount=True,
    )
    assert build.mounted, build.problems
    # Whatever else is missing, it is never a Python error surfaced raw.
    assert not any("TypeError" in item for item in build.problems)


def test_the_output_port_is_found_whatever_it_is_called() -> None:
    assert actuator_output_port(make_part("hobby_servo", {"frame": "standard"})) == "output"
    assert actuator_output_port(make_part("stepper_motor", {"frame": "NEMA17"})) == "shaft"
    assert actuator_output_port(make_part("frameless_bldc", {"size": "d60x20"})) == "rotor"


def test_torque_evidence_comes_from_the_part_and_names_its_source() -> None:
    stepper = make_part("stepper_motor", {"frame": "NEMA23"})
    peak, rated, status, note = actuator_torque_evidence("stepper_motor", stepper)
    assert peak > 0 and rated == pytest.approx(peak * 0.70)
    assert status != "missing"
    assert "holding_nm" in note

    frameless = make_part("frameless_bldc", {"size": "d80x25"})
    peak, _rated, status, note = actuator_torque_evidence("frameless_bldc", frameless)
    assert peak == pytest.approx(2.60)
    assert "continuous" in note


def test_an_actuator_with_no_torque_table_stays_missing() -> None:
    """Nothing is invented to fill the gap."""

    motor = make_part("brushless_motor", {})
    _peak, _rated, status, note = actuator_torque_evidence("brushless_motor", motor)
    assert status == "missing"
    assert "no torque field" in note

    session = _arm()
    build = add_rotary_drive_stack(
        session, "forearm", actuator_builder="brushless_motor", mount=True
    )
    assert build.capability_status == "missing"
    assert any("no declared torque" in item for item in build.problems)


# -- the broadened taxonomy -------------------------------------------------- #


def test_a_frameless_motor_says_its_rating_depends_on_your_housing() -> None:
    """It has no heat path of its own; that is the whole point of frameless."""

    part = make_part("frameless_bldc", {"size": "d110x30"})
    assert part.parameters["topology"] == "frameless"
    assert part.parameters["torque_constant_nm_per_a"] > 0
    assert part.parameters["bore_diameter_m"] > 0
    scope = part.parameters["continuous_torque_scope"]
    assert "no heat path of its own" in scope
    assert "printed bracket" in scope


def test_a_cycloidal_declares_the_shock_capacity_that_selects_it() -> None:
    part = make_part("cycloidal_reducer", {"size": "c80", "ratio": 29})
    assert part.parameters["shock_torque_nm"] == pytest.approx(
        part.parameters["rated_torque_nm"] * 5.0
    )
    assert part.parameters["ratio"] == 29


def test_a_reduction_not_made_in_that_ratio_is_refused() -> None:
    from physical_agent.hardware.editor import EditorError

    with pytest.raises(EditorError, match="not made in"):
        make_part("cycloidal_reducer", {"size": "c50", "ratio": 71})


def test_a_belt_pulley_below_minimum_teeth_is_refused() -> None:
    from physical_agent.hardware.editor import EditorError

    with pytest.raises(EditorError, match="tooth jumping"):
        make_part(
            "belt_reduction",
            {"pitch": "HTD8M", "driver_teeth": 12, "driven_teeth": 40},
        )


@pytest.mark.parametrize(
    ("gearset", "parameters"),
    [
        ("cycloidal_reducer", {"size": "c80", "ratio": 29}),
        ("belt_reduction", {"pitch": "HTD5M", "driver_teeth": 20, "driven_teeth": 60}),
        ("strain_wave_gearset", {"size": "size-17", "ratio": 100}),
    ],
)
def test_a_frameless_motor_drives_every_reduction_topology(
    gearset: str, parameters: dict
) -> None:
    session = _arm()
    build = add_rotary_drive_stack(
        session, "forearm",
        actuator_builder="frameless_bldc", actuator_params={"size": "d80x25"},
        gearset_builder=gearset, gearset_params=parameters, mount=True,
    )
    assert build.mounted, build.problems
    assert build.ratio > 1.0
    assert build.output_nm > 0.0
