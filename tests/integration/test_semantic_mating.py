"""Semantic mates and the checks that run after them.

The bug these exist to prevent is not a crash. It is a mate that applies
cleanly, produces a plausible-looking assembly, and is wrong -- an upright laid
on its side because the parent was rotated, or a bearing seated in a hole five
millimetres too small. Both look fine in a render. Neither raises anything.
"""

from __future__ import annotations

import pytest

from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.mating import (
    HARD_FAULTS,
    INTENTS,
    explain_intents,
    mate_semantic,
    resolve_ports,
)
from physical_agent.hardware.partspec import specs


@pytest.fixture
def rotated_base():
    """A base extrusion turned 90 degrees about Y.

    The rotation is the point: it puts local ``+X`` along world ``-Z``, so the
    upward face is ``slot_xn`` and the obvious-looking ``slot_yp`` faces
    sideways. Any intent that resolves by local name gets this wrong.
    """

    session = EditSession()
    base = session.add(
        "spec:extrusion_2020_300", {},
        position_m=(0.0, 0.0, 0.030), rotation_deg=(0.0, 90.0, 0.0),
    )
    return session, base


# ------------------------------------------------------------------ #
# Resolving intent to ports
# ------------------------------------------------------------------ #


def test_stack_picks_the_face_that_actually_points_up(rotated_base):
    session, base = rotated_base
    child = session.add("spec:extrusion_2020_100", {})

    choice = resolve_ports(session.assembly, child, base, "stack")

    # Not slot_yp, which is what the local frame name suggests.
    assert choice.parent_port == "slot_xn"
    assert "up" in choice.reason


def test_slide_picks_the_upward_slot_not_a_side_one(rotated_base):
    session, base = rotated_base
    child = session.add("spec:extrusion_2020_100", {})

    choice = resolve_ports(session.assembly, child, base, "slide")

    assert choice.parent_port == "slot_xn"


def test_an_upright_mated_by_intent_actually_stands_up(rotated_base):
    """The end-to-end version: the part is where a person would expect."""

    session, base = rotated_base
    child = session.add("spec:extrusion_2020_100", {})

    result = mate_semantic(session, child, base, "slide", slide_m=(-0.10, 0.0))
    assert result.passed

    placement = session.assembly.solve()[child]
    # Base top sits at 40 mm; a 100 mm upright standing on it centres at 90 mm.
    assert placement.position_m[2] == pytest.approx(0.090, abs=1e-4)


def test_insert_picks_an_unoccupied_hole(rotated_base):
    session, base = rotated_base
    plate = session.add("spec:mount_nema17_2020", {})
    mate_semantic(session, plate, base, "stack")

    first = session.add("spec:screw_shcs_m5x16", {})
    a = mate_semantic(session, first, plate, "insert")
    second = session.add("spec:screw_shcs_m5x16", {})
    b = mate_semantic(session, second, plate, "insert")

    assert a.passed and b.passed
    # Two screws must not be put in the same hole.
    assert a.ports.parent_port != b.ports.parent_port


def test_unknown_intent_names_the_ones_that_exist():
    session = EditSession()
    session.add("spec:extrusion_2020_300", {})
    with pytest.raises(ValueError, match="unknown mate intent"):
        resolve_ports(session.assembly, "a", "b", "glue")


def test_every_intent_is_documented():
    assert {item["intent"] for item in explain_intents()} == set(INTENTS)


# ------------------------------------------------------------------ #
# The checks
# ------------------------------------------------------------------ #


def test_a_part_landing_on_top_of_another_is_rejected_and_reverted(rotated_base):
    """Two uprights at the same slot offset occupy the same space."""

    session, base = rotated_base
    first = session.add("spec:extrusion_2020_100", {})
    assert mate_semantic(session, first, base, "slide", slide_m=(-0.10, 0.0)).passed

    second = session.add("spec:extrusion_2020_100", {})
    result = mate_semantic(session, second, base, "slide", slide_m=(-0.10, 0.0))

    assert result.applied and not result.passed and result.reverted
    clash = next(c for c in result.checks if c.code == "mate_interference")
    assert clash.measured["worst_m3"] > 1e-6
    assert first in clash.measured["with"]


def test_a_reverted_mate_leaves_the_assembly_solvable(rotated_base):
    """A rejected mate must be a no-op, not a broken design.

    Mating clears the child's anchor. Restoring only the mate list would leave
    it neither anchored nor mated, and the next solve raises for the *whole*
    assembly -- so one bad suggestion would take the design down with it.
    """

    session, base = rotated_base
    first = session.add("spec:extrusion_2020_100", {})
    mate_semantic(session, first, base, "slide", slide_m=(-0.10, 0.0))
    second = session.add("spec:extrusion_2020_100", {})
    mate_semantic(session, second, base, "slide", slide_m=(-0.10, 0.0))

    placements = session.assembly.solve()
    assert len(placements) == len(session.assembly.instances)

    # And the same part mates fine somewhere clear.
    retry = mate_semantic(session, second, base, "slide", slide_m=(0.10, 0.0))
    assert retry.passed


def test_a_bearing_too_large_for_its_seat_is_caught(rotated_base):
    """A 28 mm bearing does not go into a 23 mm bore.

    This is the case that motivated the whole check. The mate applies, the
    render looks right, and the machine cannot be built.
    """

    session, base = rotated_base
    plate = session.add("spec:mount_nema17_2020", {})
    mate_semantic(session, plate, base, "stack")

    bearing_od = specs()["bearing_6001_2rs"].dimensions["outer"]
    plate_bore = specs()["mount_nema17_2020"].dimensions["bore"]
    assert bearing_od > plate_bore  # the premise, stated not assumed

    bearing = session.add("spec:bearing_6001_2rs", {})
    result = mate_semantic(session, bearing, plate, "concentric")

    assert not result.passed
    assert result.reverted
    assert any(c.code == "mate_interference" for c in result.problems)


def test_a_screw_that_reaches_reports_its_engagement(rotated_base):
    session, base = rotated_base
    plate = session.add("spec:mount_nema17_2020", {})
    mate_semantic(session, plate, base, "stack")

    screw = session.add("spec:screw_shcs_m5x16", {})
    result = mate_semantic(session, screw, plate, "insert")

    grip = next(c for c in result.checks if c.code.startswith("fastener_grip"))
    assert grip.passed
    # 16 mm of shank through a 6 mm plate leaves 10 mm engaged.
    assert grip.measured["engaged_m"] == pytest.approx(0.010, abs=1e-4)


def test_incompatible_port_kinds_are_a_hard_fault():
    """And the compatibility table admits the normal fastening operations.

    A shaft into a clearance hole and a face onto a tapped hole are the two
    most common joints in the catalogue; both were rejected before.
    """

    from physical_agent.hardware.assembly import COMPATIBLE_KINDS

    assert "shaft" in COMPATIBLE_KINDS["clearance_hole"]
    assert "shaft" in COMPATIBLE_KINDS["tapped_hole"]
    assert "face" in COMPATIBLE_KINDS["tapped_hole"]
    assert "mate_kinds_incompatible" in HARD_FAULTS


def test_a_failed_resolution_does_not_apply_anything(rotated_base):
    """No hole to insert into means no mate, not a mate somewhere random.

    A gear is the right parent for this: it has a bore and two faces and no
    threaded or clearance holes at all. An extrusion would *not* be -- its
    tapped ends are genuine holes to screw into, which is why ``insert``
    resolves against one rather than failing.
    """

    session, _ = rotated_base
    gear = session.add("spec:gear_m2_z30", {}, position_m=(0.0, 0.2, 0.05))
    screw = session.add("spec:screw_shcs_m5x16", {})

    before = list(session.assembly.mates)
    result = mate_semantic(session, screw, gear, "insert")

    assert not result.applied
    assert "hole" in result.failure
    assert session.assembly.mates == before


def test_checks_can_be_overridden_deliberately(rotated_base):
    """A designer who means it can keep a mate the checker dislikes."""

    session, base = rotated_base
    first = session.add("spec:extrusion_2020_100", {})
    mate_semantic(session, first, base, "slide", slide_m=(-0.10, 0.0))
    second = session.add("spec:extrusion_2020_100", {})

    result = mate_semantic(
        session, second, base, "slide", slide_m=(-0.10, 0.0),
        revert_on_fault=False,
    )
    assert result.applied and not result.reverted
    # The fault is still reported -- overriding silences the revert, not the check.
    assert any(c.code == "mate_interference" for c in result.problems)
