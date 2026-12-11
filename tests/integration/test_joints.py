"""Revolute joints as one operation, and the arm they make possible.

The failure these prevent is not an exception. It is an assembly that looks
built, reports joints, and carries nothing -- so its torque comes out at
exactly zero and a motor is "sized" against a number that means nothing was
attached.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from physical_agent.hardware.catalogue import BEARINGS, NEMA_FRAMES
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.joints import (
    add_revolute_joint,
    attach_to_joint,
    bearing_housing,
    joint_shaft,
)


def test_a_housing_is_bored_to_the_bearings_outside_diameter():
    """Not to a number someone typed. This is the press fit."""

    spec = BEARINGS["6001-2RS"]
    housing = bearing_housing("6001-2RS")
    bore = housing.port("bore")
    assert bore.parameters["diameter_m"] == pytest.approx(spec["outer"])


def test_a_joint_shaft_is_turned_to_the_bearings_bore():
    spec = BEARINGS["6001-2RS"]
    shaft = joint_shaft("6001-2RS")
    assert shaft.port("shaft").parameters["diameter_m"] == pytest.approx(
        spec["bore"]
    )
    # And it is orderable as ground stock, not an unresolved line.
    assert shaft.parameters["procurement"] == "standard"


def test_an_unknown_bearing_is_refused_by_name():
    with pytest.raises(ValueError, match="unknown bearing"):
        bearing_housing("not-a-bearing")


@pytest.fixture
def arm():
    """Column, shoulder joint, upper arm, elbow joint, forearm."""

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

    # No housing offset: the housing bolts flat to the column. It used to be
    # stood off 30 mm, which no bracket in the design provides -- a mate that
    # leaves a gap is now refused, so the fantasy shows up here rather than in
    # the shop.
    shoulder = add_revolute_joint(
        session, name="shoulder", parent=column, parent_port="slot_yp",
        designation="6001-2RS", limits=(-2.0, 2.0), intent="slide",
    )
    upper = link(0.200, 0.012)
    upper_ok = attach_to_joint(session, shoulder, upper)
    elbow = add_revolute_joint(
        session, name="elbow", parent=upper, parent_port="face_b",
        designation="625-2RS", limits=(-2.4, 2.4), intent="flush",
    )
    fore = link(0.160, 0.005)
    fore_ok = attach_to_joint(session, elbow, fore)
    return session, shoulder, elbow, upper, fore, upper_ok, fore_ok


def test_the_whole_arm_assembles(arm):
    session, shoulder, elbow, _upper, _fore, upper_ok, fore_ok = arm
    assert shoulder.built, shoulder.problems
    assert elbow.built, elbow.problems
    assert upper_ok.passed
    assert fore_ok.passed
    assert len(session.assembly.solve()) == len(session.assembly.instances)


def test_both_joints_are_revolute_and_carry_the_limb(arm):
    """The check that would have caught the empty arm.

    Two joints that move only their own shafts is the failure that reads as
    success: the joint count is right and the mechanism does not exist.
    """

    session, _shoulder, _elbow, _upper, _fore, _a, _b = arm
    from physical_agent.hardware import mechanics
    from physical_agent.hardware.motion import describe_axes

    axes = describe_axes(session.assembly)
    assert len(axes) == 2
    assert all(axis["kind"] == "revolute" for axis in axes)

    chain = mechanics.build_chain(session.assembly)
    for joint, moved in chain.subtree.items():
        carried = sum(
            body.mass_kg for body in chain.bodies if body.instance_id in moved
        )
        assert len(moved) > 1, f"{joint} moves only itself"
        assert carried > 0.05, f"{joint} carries only {carried * 1000:.0f} g"


def test_the_joint_axes_are_horizontal_as_built(arm):
    """Measured by turning each joint, not read off a field.

    A ``MotionAxis`` carries no direction, so anything that claims to read one
    is reporting a default. Rotating the joint and recovering the axis from the
    resulting transform is the only honest answer.
    """

    session, _sh, _el, _upper, _fore, _a, _b = arm
    from physical_agent.hardware.motion import describe_axes

    for axis in describe_axes(session.assembly):
        joint = axis["instance_id"]
        first = session.assembly.solve({joint: 0.0})[joint].matrix[:3, :3]
        second = session.assembly.solve({joint: 0.30})[joint].matrix[:3, :3]
        delta = second @ first.T
        values, vectors = np.linalg.eig(delta)
        direction = np.real(vectors[:, np.argmin(np.abs(values - 1.0))])
        direction /= np.linalg.norm(direction)
        # Horizontal: gravity produces a real moment about it.
        assert abs(direction[2]) < 0.1


def test_gravity_torque_is_real_and_matches_a_hand_calculation(arm):
    """A payload on a horizontal joint must produce m*g*r, near enough."""

    session, _sh, _el, _upper, fore, _a, _b = arm
    from physical_agent.hardware import mechanics
    from physical_agent.hardware.motion import describe_axes

    axes = describe_axes(session.assembly)
    chain = mechanics.build_chain(session.assembly)
    ids = [axis["instance_id"] for axis in axes]
    grids = [
        np.linspace(np.radians(a["lower"]), np.radians(a["upper"]), 7)
        for a in axes
    ]
    samples = [dict(zip(ids, combo, strict=True)) for combo in itertools.product(*grids)]

    worst: dict[str, float] = {}
    for q in samples:
        loaded = mechanics.gravity_torque(
            chain, q, payload_kg=0.5, payload_on=fore
        )
        for key, value in loaded.items():
            worst[key] = max(worst.get(key, 0.0), abs(value))

    shoulder_axis = ids[0]
    reach = mechanics.reach_radius(chain, fore, q_samples=samples)
    # The payload alone accounts for most of it; the arm's own mass adds the
    # rest, so the total sits above the payload term and not far above it.
    payload_only = 0.5 * 9.81 * reach["max_radius_m"]
    assert worst[shoulder_axis] > payload_only * 0.9
    assert worst[shoulder_axis] < payload_only * 2.0


def test_sizing_reports_when_no_stock_motor_is_big_enough(arm):
    """The useful answer is sometimes "this does not work direct-drive"."""

    session, _sh, _el, _upper, fore, _a, _b = arm
    from physical_agent.hardware import mechanics
    from physical_agent.hardware.motion import describe_axes

    axes = describe_axes(session.assembly)
    chain = mechanics.build_chain(session.assembly)
    ids = [axis["instance_id"] for axis in axes]

    def worst_at(resolution: int) -> float:
        grids = [
            np.linspace(np.radians(a["lower"]), np.radians(a["upper"]), resolution)
            for a in axes
        ]
        peak = 0.0
        for combo in itertools.product(*grids):
            loaded = mechanics.gravity_torque(
                chain, dict(zip(ids, combo, strict=True)), payload_kg=0.5, payload_on=fore
            )
            peak = max(peak, abs(loaded[ids[0]]))
        return peak

    coarse, fine = worst_at(5), worst_at(11)

    # A max over a sampled grid is a lower bound, never the true worst case:
    # a coarse sweep can step straight over the pose that loads the joint
    # hardest. Here 5 samples per axis reports 1.84 N.m and 11 reports more --
    # which matters, because 5 samples put this arm inside a NEMA23 and 11 put
    # it outside. Sizing off a coarse sweep is how a design passes on paper.
    assert fine >= coarse

    # Sampled properly, this arm genuinely exceeds a NEMA23 at the shoulder.
    # That is the result, not a failure of the tool: it means direct drive is
    # not viable and a reduction stage is required.
    #
    # Compared against the NEMA23 the comment names, not against
    # ``max(NEMA_FRAMES)``. The max is whichever frame the catalogue happens to
    # carry, so adding a NEMA34 moved the bar from 1.9 to 3.5 N·m and broke a
    # test about sampling resolution for a reason that has nothing to do with
    # this arm. The subject here is that the grid changes the verdict, so
    # assert exactly that: coarse says a NEMA23 fits and fine says it does not.
    nema23 = NEMA_FRAMES["NEMA23"]["holding_nm"]
    assert coarse <= nema23 < fine


def test_the_arm_bom_is_complete(arm):
    session, _sh, _el, _upper, _fore, _a, _b = arm
    from physical_agent.hardware.sourcing import shopping_list

    result = shopping_list(session.assembly)
    assert result["complete"], result["summary"]
    assert not result["unresolved"]
    # The joint's own parts appear: shafts are bought, housings are made.
    ordered = " ".join(line["order_as"] for line in result["order"])
    assert "h6" in ordered
    made = {line["part_id"] for line in result["fabricate"]}
    assert any("housing" in name for name in made)
