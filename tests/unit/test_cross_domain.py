"""The other half of the machine: components, and the rule that needs them.

Two things under test. First that the electrical library actually declares the
parameters the checkers ask for — an encoder that is a disc of the right
diameter answers nothing. Second that the cross-domain rule is a *conjunction*:
a joint is fully specced when it resolves an encoder, a driver, a rated
conductor, a bus address and a homing procedure, and resolving four of the five
is not most of the way there.
"""

from __future__ import annotations

import pytest

import physical_agent.hardware.electronics  # noqa: F401 — registers builders
from physical_agent.hardware.completeness import (
    REQUIREMENT_DOMAINS,
    check_completeness,
    set_homing,
)
from physical_agent.hardware.electrical import connect
from physical_agent.hardware.editor import EditSession, make_part
from physical_agent.hardware.electronics import electronics_index, pack_energy
from physical_agent.hardware.samples import build_sample


# -- the library ------------------------------------------------------------ #


def test_a_driver_declares_what_it_can_actually_deliver() -> None:
    part = make_part("motor_driver", {"designation": "bldc_can_40a"})
    parameters = part.parameters
    assert parameters["continuous_current_a"] == 40.0
    assert parameters["peak_current_a"] > parameters["continuous_current_a"]
    assert parameters["voltage_min_v"] < parameters["voltage_max_v"]
    assert parameters["bus"] == "can"
    assert parameters["max_devices_on_bus"] > 1
    assert parameters["electrical"]["role"] == "driver"


def test_an_encoder_declares_resolution_and_whether_it_is_absolute() -> None:
    absolute = make_part("encoder", {"designation": "magnetic_abs_14bit"})
    incremental = make_part("encoder", {"designation": "optical_inc_2500ppr"})
    assert absolute.parameters["absolute"] is True
    assert absolute.parameters["counts_per_rev"] == 2**14
    assert incremental.parameters["absolute"] is False
    assert incremental.parameters["resolution_deg"] == pytest.approx(360 / 10000)
    # Being absolute is what decides whether a homing move is needed at all.
    assert "homed" in incremental.parameters["note"]


def test_wire_has_mass_and_a_current_limit() -> None:
    """A humanoid carries kilograms of copper; treating it as free is a lie."""

    cable = make_part("wire", {"awg": 14, "length_m": 2.0, "conductors": 3})
    assert cable.mass_kg > 0.1
    assert cable.parameters["ampacity_a"] == 32.0
    assert cable.parameters["ampacity_status"] == "estimated"
    assert "not a UL/IEC table claim" in cable.parameters["ampacity_scope"]
    thinner = make_part("wire", {"awg": 22, "length_m": 2.0, "conductors": 3})
    assert thinner.mass_kg < cable.mass_kg
    assert thinner.parameters["ampacity_a"] < cable.parameters["ampacity_a"]


def test_a_cell_declares_specific_energy() -> None:
    part = make_part("cell", {"designation": "li_ion_21700_high_energy"})
    # 3.6 V x 4.9 Ah. The Samsung INR21700-50E is 4.9 Ah at 0.2C, not the
    # round 5.0 that was assumed here before the cell record was corrected.
    assert part.parameters["energy_wh"] == pytest.approx(17.64)
    assert part.parameters["specific_energy_wh_per_kg"] > 200
    power = make_part("cell", {"designation": "li_ion_21700_high_power"})
    # The trade is real: the power cell carries less energy and more current.
    assert power.parameters["energy_wh"] < part.parameters["energy_wh"]
    assert (
        power.parameters["max_continuous_current_a"]
        > part.parameters["max_continuous_current_a"]
    )


def test_a_pack_is_heavier_than_its_cells() -> None:
    pack = pack_energy("li_ion_21700_high_energy", series=12, parallel=4)
    assert pack["nominal_voltage_v"] == pytest.approx(43.2)
    assert pack["energy_wh"] == pytest.approx(846.72)  # 48 x 17.64 Wh
    assert pack["pack_mass_kg"] > pack["cell_mass_kg"]
    assert "BMS" in pack["overhead_note"]


def test_an_unknown_designation_is_refused_not_substituted() -> None:
    from physical_agent.hardware.editor import EditorError

    with pytest.raises(EditorError, match="unknown motor driver"):
        make_part("motor_driver", {"designation": "not-a-driver"})


def test_the_index_lists_what_can_be_placed() -> None:
    index = electronics_index()
    assert set(index) >= {
        "motor_drivers", "encoders", "bus_controllers", "connectors",
        "wire_gauges", "cells",
    }
    assert index["evidence_status"] == "catalogue"
    assert "not a substitute for the datasheet" in index["scope"]


# -- the rule --------------------------------------------------------------- #


def _bare_arm() -> EditSession:
    session = EditSession()
    session.replace_assembly(build_sample("robot-arm"))
    return session


def _joint_ids(session: EditSession) -> list[str]:
    return [
        mate.child
        for mate in session.assembly.tree_mates()
        if mate.joint != "fixed"
    ]


def test_a_mechanically_sound_arm_resolves_none_of_the_five() -> None:
    """The gap the rule exists to name: geometry is not a machine."""

    report = check_completeness(_bare_arm().assembly)
    assert report["ok"] is False
    assert report["movable_joint_count"] == 3
    assert report["complete_joint_count"] == 0
    for joint in report["joints"]:
        assert set(joint["unresolved"]) == set(REQUIREMENT_DOMAINS)
    # Every unresolved requirement carries a remedy, or it is not actionable.
    for joint in report["joints"]:
        for resolution in joint["resolutions"]:
            assert resolution["remedy"], resolution


def _fit_out(session: EditSession, *, absolute: bool = True) -> EditSession:
    assembly = session.assembly
    joints = _joint_ids(session)
    session.add("cell", {"designation": "li_ion_21700_high_energy"}, instance_id="pack")
    for index, joint in enumerate(joints):
        encoder = session.add(
            "encoder",
            {
                "designation": "magnetic_abs_14bit"
                if absolute
                else "optical_inc_2500ppr"
            },
            instance_id=f"{joint}_enc",
        )
        driver = session.add(
            "motor_driver", {"designation": "bldc_can_20a"},
            instance_id=f"{joint}_drv",
        )
        assembly.instance(driver).part.parameters["bus_address"] = index + 1
        assembly.mate(encoder, "shaft_face", joint, "end_b", joint="fixed")
        assembly.mate(driver, "dc_in", encoder, "data", joint="fixed")
        connect(
            assembly, f"power_{joint}", ["pack.positive", f"{driver}.dc_in"],
            kind="power", nominal_voltage_v=36.0, awg=14,
        )
    return session


def test_fitting_all_five_resolves_every_joint() -> None:
    report = check_completeness(_fit_out(_bare_arm()).assembly)
    assert report["ok"] is True
    assert report["complete_joint_count"] == report["movable_joint_count"]
    for joint in report["joints"]:
        assert joint["unresolved"] == []


def test_an_absolute_encoder_resolves_homing_on_its_own() -> None:
    """No homing move is needed for a joint that knows where it is."""

    report = check_completeness(_fit_out(_bare_arm()).assembly)
    homing = next(
        item
        for item in report["joints"][0]["resolutions"]
        if item["requirement"] == "homing"
    )
    assert homing["resolved"]
    assert "no homing move is required" in homing["detail"]


def test_an_incremental_encoder_leaves_homing_open_until_declared() -> None:
    session = _fit_out(_bare_arm(), absolute=False)
    report = check_completeness(session.assembly)
    assert report["ok"] is False
    for joint in report["joints"]:
        assert joint["unresolved"] == ["homing"]

    for joint in _joint_ids(session):
        set_homing(
            session.assembly, joint,
            method="drive to the negative limit switch, back off 2 mm, zero",
            reference=f"{joint}_limit",
        )
    assert check_completeness(session.assembly)["ok"] is True


def test_two_devices_on_one_address_is_a_bus_that_does_not_enumerate() -> None:
    session = _fit_out(_bare_arm())
    joints = _joint_ids(session)
    # Give two drivers the same CAN address.
    session.assembly.instance(f"{joints[1]}_drv").part.parameters["bus_address"] = 1
    report = check_completeness(session.assembly)
    assert report["ok"] is False
    clashes = [
        resolution
        for joint in report["joints"]
        for resolution in joint["resolutions"]
        if resolution["requirement"] == "bus_address" and not resolution["resolved"]
    ]
    assert clashes, "an address collision must not resolve"
    assert "claimed by 2 devices" in clashes[0]["detail"]


def test_a_conductor_thinner_than_the_draw_does_not_resolve() -> None:
    session = _bare_arm()
    joints = _joint_ids(session)
    session.add("cell", {"designation": "li_ion_21700_high_energy"}, instance_id="pack")
    driver = session.add(
        "motor_driver", {"designation": "bldc_can_40a"}, instance_id="drv"
    )
    session.assembly.instance(driver).part.parameters["bus_address"] = 1
    session.assembly.mate(driver, "dc_in", joints[0], "end_b", joint="fixed")
    # 24 AWG is estimated at 3.5 A against a 40 A driver.
    connect(
        session.assembly, "power", ["pack.positive", "drv.dc_in"],
        kind="power", nominal_voltage_v=36.0, awg=24,
    )
    report = check_completeness(session.assembly)
    conductor = next(
        item
        for item in report["joints"][0]["resolutions"]
        if item["requirement"] == "conductor"
    )
    assert not conductor["resolved"]
    assert conductor["measured"] < conductor["required"]
    assert "heavier gauge" in conductor["remedy"]


def test_a_point_to_point_bus_needs_no_address() -> None:
    """A checker that demanded one would be inventing a problem."""

    session = _bare_arm()
    joints = _joint_ids(session)
    driver = session.add(
        "motor_driver", {"designation": "stepper_step_dir_3a"}, instance_id="drv"
    )
    session.assembly.mate(driver, "dc_in", joints[0], "end_b", joint="fixed")
    report = check_completeness(session.assembly)
    address = next(
        item
        for item in report["joints"][0]["resolutions"]
        if item["requirement"] == "bus_address"
    )
    assert address["resolved"]
    assert "point to point" in address["detail"]


def test_the_verifier_only_asks_when_asked() -> None:
    """A mechanically sound layout with no electronics is a valid stage."""

    from physical_agent.hardware.faults import verify

    assembly = _bare_arm().assembly
    quiet = verify(assembly, include_motion=False)
    assert not [
        fault for fault in quiet.faults if fault.code.startswith("joint_")
    ]
    assert any(item.check == "completeness" for item in quiet.skipped)

    loud = verify(assembly, include_motion=False, include_completeness=True)
    codes = {fault.code for fault in loud.faults}
    assert "joint_encoder_missing" in codes
    assert "joint_driver_missing" in codes
    assert "completeness" in loud.checks_run
