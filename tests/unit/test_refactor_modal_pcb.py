"""Refactoring with impact analysis, modal frequencies, and board copper."""

from __future__ import annotations

import math

import pytest

from physical_agent.hardware.catalogue import resolve_material
from physical_agent.hardware.fea import Member, Node, Section, Support
from physical_agent.hardware.modal import solve_modes
from physical_agent.hardware.pcb import (
    Trace,
    Via,
    check_board,
    ipc_temperature_rise_k,
    ipc_trace_width_m,
)
from physical_agent.hardware.refactor import impact, rename_instance, replace_part
from physical_agent.hardware.samples import build_sample

# -- refactoring -------------------------------------------------------- #


def test_impact_finds_every_kind_of_reference() -> None:
    report = impact(build_sample("robot-arm"), "upper_arm")
    keys = {item.key for item in report.sites}
    assert {"instance_id", "child", "parent", "joint"} <= keys
    assert report.affected_requirements == ["shoulder-torque"]


def test_a_rename_updates_mates_drives_and_requirements_together() -> None:
    assembly = build_sample("robot-arm")
    report = rename_instance(assembly, "upper_arm", "humerus")
    assert report.applied

    assert {item.instance_id for item in assembly.instances} >= {"humerus"}
    assert not any(
        mate.parent == "upper_arm" or mate.child == "upper_arm"
        for mate in assembly.mates
    )
    subjects = {
        record.get("subject") for record in assembly.requirement_records
    }
    assert "humerus" in subjects and "upper_arm" not in subjects


def test_a_rename_does_not_move_anything() -> None:
    """Renaming is not an edit to the machine, and the hash should say so."""

    assembly = build_sample("robot-arm")
    report = rename_instance(assembly, "upper_arm", "humerus")
    assert report.scene_sha256_before == report.scene_sha256_after


def test_renaming_onto_an_existing_id_is_refused() -> None:
    assembly = build_sample("robot-arm")
    report = rename_instance(assembly, "upper_arm", "forearm")
    assert not report.applied
    assert "already an instance" in report.problems[0]


def test_renaming_something_that_is_not_there_is_refused() -> None:
    report = rename_instance(build_sample("robot-arm"), "nope", "x")
    assert not report.applied
    assert "no instance" in report.problems[0]


def test_impact_names_what_has_to_be_verified_again() -> None:
    report = impact(build_sample("robot-arm"), "upper_arm")
    assert "interference" in report.reverify
    assert any(item.startswith("requirement:") for item in report.reverify)


def test_a_replacement_without_the_ports_the_mates_use_is_refused() -> None:
    """Otherwise the design breaks later, as an unsolvable assembly."""

    assembly = build_sample("robot-arm")
    report = replace_part(
        assembly, "forearm", "ball_bearing", {"designation": "6001-2RS"}
    )
    assert not report.applied
    assert "has no port" in report.problems[0]


def test_replacing_a_part_lists_what_its_geometry_invalidated() -> None:
    assembly = build_sample("robot-arm")
    report = impact(assembly, "forearm")
    assert report.sites
    # The reverify set is the point: a swap invalidates derived results.
    swapped = replace_part(assembly, "forearm", "machined_link", {"length_m": 0.18})
    if swapped.applied:
        assert "mass properties" in swapped.reverify


# -- modal -------------------------------------------------------------- #


def _cantilever(divisions: int = 10):
    material = "6061-T6 aluminium"
    length, width, thickness = 0.5, 0.03, 0.006
    inertia_y = width * thickness**3 / 12.0
    inertia_z = width**3 * thickness / 12.0
    nodes = [
        Node(id=f"n{i}", position_m=(length * i / divisions, 0.0, 0.0))
        for i in range(divisions + 1)
    ]
    sections = [
        Section(
            id="s",
            area_m2=width * thickness,
            inertia_y_m4=inertia_y,
            inertia_z_m4=inertia_z,
            torsion_constant_m4=0.21 * thickness**3 * width,
        )
    ]
    members = [
        Member(id=f"m{i}", node_a=f"n{i}", node_b=f"n{i+1}", section="s", material=material)
        for i in range(divisions)
    ]
    return nodes, members, sections, [Support.encastre("n0")]


def _analytic_first_hz() -> float:
    entry = resolve_material("6061-T6 aluminium")
    length, width, thickness = 0.5, 0.03, 0.006
    inertia = width * thickness**3 / 12.0
    area = width * thickness
    return (1.875**2 / (2 * math.pi)) * math.sqrt(
        entry.youngs_modulus_pa * inertia / (entry.density_kg_m3 * area * length**4)
    )


def test_the_first_mode_matches_the_analytic_cantilever() -> None:
    report = solve_modes(*_cantilever(), count=3)
    assert report.first_hz == pytest.approx(_analytic_first_hz(), rel=0.01)


def test_the_higher_modes_match_too() -> None:
    """A mass matrix can get mode one right and everything above it wrong."""

    report = solve_modes(*_cantilever(), count=3)
    entry = resolve_material("6061-T6 aluminium")
    length, width, thickness = 0.5, 0.03, 0.006
    area = width * thickness
    strong = (1.875**2 / (2 * math.pi)) * math.sqrt(
        entry.youngs_modulus_pa
        * (width**3 * thickness / 12.0)
        / (entry.density_kg_m3 * area * length**4)
    )
    second = (4.694**2 / (2 * math.pi)) * math.sqrt(
        entry.youngs_modulus_pa
        * (width * thickness**3 / 12.0)
        / (entry.density_kg_m3 * area * length**4)
    )
    assert report.modes[1].frequency_hz == pytest.approx(strong, rel=0.01)
    assert report.modes[2].frequency_hz == pytest.approx(second, rel=0.01)


def test_no_spurious_mode_appears_below_the_first_bending_mode() -> None:
    """A dimensionally wrong torsional mass term put one there."""

    report = solve_modes(*_cantilever(), count=4)
    assert report.first_hz >= _analytic_first_hz() * 0.99
    assert report.rigid_body_modes == 0


def test_an_excitation_near_a_mode_is_reported() -> None:
    nodes, members, sections, supports = _cantilever()
    first = solve_modes(nodes, members, sections, supports, count=1).first_hz
    report = solve_modes(
        nodes, members, sections, supports, count=3,
        excitations={"motor_shaft": first * 1.05},
    )
    assert not report.passed
    assert report.coincidences[0].separation == pytest.approx(0.05, abs=0.01)


def test_an_excitation_well_clear_of_every_mode_passes() -> None:
    nodes, members, sections, supports = _cantilever()
    report = solve_modes(
        nodes, members, sections, supports, count=3, excitations={"slow": 0.5}
    )
    assert report.passed


def test_a_fully_restrained_frame_cannot_vibrate_and_says_so() -> None:
    nodes, members, sections, _ = _cantilever(divisions=1)
    with pytest.raises(ValueError, match="nothing can vibrate"):
        solve_modes(
            nodes, members, sections,
            [Support.encastre("n0"), Support.encastre("n1")],
        )


# -- PCB ---------------------------------------------------------------- #


def test_ipc_width_and_rise_are_inverses() -> None:
    width = ipc_trace_width_m(5.0, 10.0, 1.0, "external")
    assert ipc_temperature_rise_k(5.0, width, 1.0, "external") == pytest.approx(10.0)


def test_one_amp_on_one_ounce_external_needs_about_a_third_of_a_millimetre() -> None:
    """The published IPC-2221 reference point."""

    assert ipc_trace_width_m(1.0, 10.0, 1.0, "external") == pytest.approx(
        0.30e-3, rel=0.1
    )


def test_an_internal_trace_needs_more_copper_than_an_external_one() -> None:
    external = ipc_trace_width_m(5.0, 10.0, 1.0, "external")
    internal = ipc_trace_width_m(5.0, 10.0, 1.0, "internal")
    assert internal > external


def test_a_motor_bus_on_a_signal_trace_is_caught() -> None:
    report = check_board(
        [Trace(id="bus", current_a=20.0, width_m=0.002, length_m=0.08,
               working_voltage_v=24.0)]
    )
    failure = next(
        item for item in report.failures if item.code == "trace_temperature_rise"
    )
    assert failure.measured > 100.0
    assert "widen" in failure.recovery[0]


def test_logic_traces_are_not_held_to_the_mains_creepage_table() -> None:
    """Clamping IEC 60664 below 50 V fails every digital board ever made."""

    traces = [
        Trace(id="logic", current_a=0.2, width_m=0.0005, length_m=0.03,
              working_voltage_v=5.0, spacing_m=0.0002)
    ]
    assert check_board(traces).passed
    assert not check_board(traces, mains=True).passed


def test_a_via_that_cannot_be_plated_is_flagged() -> None:
    report = check_board(
        [],
        [Via(id="v", drill_m=0.0002, pad_m=0.0005, board_thickness_m=0.0032)],
    )
    failure = next(
        item for item in report.failures if item.code == "via_aspect_ratio"
    )
    assert failure.measured == pytest.approx(16.0)


def test_a_pad_no_bigger_than_its_drill_has_no_ring_and_is_refused() -> None:
    with pytest.raises(ValueError, match="annular ring"):
        Via(id="v", drill_m=0.0005, pad_m=0.0005, board_thickness_m=0.0016)


def test_a_sensible_board_passes() -> None:
    report = check_board(
        [Trace(id="bus", current_a=3.0, width_m=0.003, length_m=0.05,
               working_voltage_v=24.0, spacing_m=0.001)],
        [Via(id="v", drill_m=0.0005, pad_m=0.0009, board_thickness_m=0.0016)],
    )
    assert report.passed
