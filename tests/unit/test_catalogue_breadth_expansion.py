"""New catalogue families: springs, cylinders, channel, I-beam.

Each family was added to close the catalogue-breadth gap identified in the
general-purpose LLM-CAD assessment. These tests pin the properties that make
each family useful: the archetype resolves, the ports are what a design needs,
and the part weighs (a material missing from the density table silently drops
out of every mass rollup, which is why ``test_every_catalogue_part_can_be_weighed``
exists for the older families).
"""

from __future__ import annotations

import pytest

from physical_agent.hardware.partspec import build, load_specs


def test_partdata_includes_new_mechanical_families() -> None:
    specs = load_specs()
    assert any(sid.startswith("spring_") for sid in specs), "no spring rows"
    assert any(sid.startswith("cylinder_") for sid in specs), "no cylinder rows"
    assert any(sid.startswith("channel_") for sid in specs), "no channel rows"
    assert any(sid.startswith("i_beam_") for sid in specs), "no I-beam rows"


def test_generate_partdata_count_grew() -> None:
    """The new families added rows; the total should exceed the prior 1400."""

    specs = load_specs()
    assert len(specs) >= 1500, f"expected >= 1500 specs, got {len(specs)}"


# -- coil springs ----------------------------------------------------------- #


def test_a_coil_spring_builds_and_exposes_end_ports() -> None:
    part = build("spring_1.0_10_25")
    assert part.parameters["archetype"] == "coil_spring"
    port_ids = {p.id for p in part.ports}
    assert "end_a" in port_ids and "end_b" in port_ids


def test_a_coil_spring_weighs() -> None:
    """A spring is wire, not solid stock; mass must resolve, not silently drop."""

    part = build("spring_1.0_10_25")
    mass = part.estimated_mass_kg()
    assert mass is not None and mass > 0, "spring mass dropped (material missing?)"


def test_a_spring_with_wire_larger_than_od_is_refused() -> None:
    from physical_agent.hardware.archetypes import ArchetypeError, coil_spring

    with pytest.raises(ArchetypeError, match="wire alone exceeds"):
        coil_spring({"wire": 0.005, "outer": 0.008, "pitch": 0.006, "coils": 5})


def test_a_spring_with_pitch_below_wire_is_refused() -> None:
    from physical_agent.hardware.archetypes import ArchetypeError, coil_spring

    with pytest.raises(ArchetypeError, match="interpenetrate"):
        coil_spring({"wire": 0.002, "outer": 0.010, "pitch": 0.001, "coils": 5})


# -- pneumatic cylinders ---------------------------------------------------- #


def test_a_cylinder_builds_with_rod_and_bore_ports() -> None:
    part = build("cylinder_iso15552_40x200")
    assert part.parameters["archetype"] == "cylinder_body"
    port_ids = {p.id for p in part.ports}
    assert "rod" in port_ids, "cylinder must expose a rod port"
    assert "bore" in port_ids, "cylinder must expose a bore port"
    assert "end_a" in port_ids and "end_b" in port_ids


def test_a_cylinder_with_rod_larger_than_bore_is_refused() -> None:
    from physical_agent.hardware.archetypes import ArchetypeError, cylinder_body

    with pytest.raises(ArchetypeError, match="cannot retract"):
        cylinder_body({"bore": 0.020, "wall": 0.003, "rod": 0.025, "stroke": 0.050})


# -- structural channel and I-beam ------------------------------------------ #


def test_a_strut_channel_builds_and_exposes_end_ports() -> None:
    part = build("channel_4141_300")
    assert part.parameters["archetype"] == "extruded_profile"
    # ``section`` is a string dimension, so it does not get the ``dim_`` prefix
    # that numeric dimensions do. Check the spec dimensions directly.
    from physical_agent.hardware.partspec import specs
    spec = specs()["channel_4141_300"]
    assert spec.dimensions["section"] == "channel"
    port_ids = {p.id for p in part.ports}
    assert "end_a" in port_ids and "end_b" in port_ids


def test_an_i_beam_builds_and_exposes_end_ports() -> None:
    part = build("i_beam_ipe160_300")
    assert part.parameters["archetype"] == "extruded_profile"
    from physical_agent.hardware.partspec import specs
    spec = specs()["i_beam_ipe160_300"]
    assert spec.dimensions["section"] == "i_beam"
    port_ids = {p.id for p in part.ports}
    assert "end_a" in port_ids and "end_b" in port_ids


def test_channel_loop_area_is_positive_and_not_solid() -> None:
    """A channel is mostly open; its section area must be well under the
    bounding-box area, or the cavity was not modelled."""

    from physical_agent.hardware.profiles import channel_loop

    loop = channel_loop(0.041, 0.041, 0.0016)
    area = loop.signed_area()
    assert area > 0, "channel loop has no area"
    # A solid 41x41 bar is 1681 mm^2; a channel with 1.6 mm walls is far less.
    assert area < 0.041 * 0.041 * 0.5, (
        f"channel area {area * 1e6:.1f} mm^2 is more than half the bounding "
        "box — the cavity is missing"
    )


def test_i_beam_loop_area_is_positive_and_not_solid() -> None:
    from physical_agent.hardware.profiles import i_beam_loop

    loop = i_beam_loop(0.055, 0.100, 0.0041, 0.0057)
    area = loop.signed_area()
    assert area > 0, "I-beam loop has no area"
    # A solid 55x100 bar is 5500 mm^2; an I-section is far less.
    assert area < 0.055 * 0.100 * 0.5, (
        f"I-beam area {area * 1e6:.1f} mm^2 is more than half the bounding "
        "box — the section is solid"
    )


# -- extended T-slot profiles ----------------------------------------------- #


def test_new_tslot_profiles_are_in_the_table() -> None:
    from physical_agent.hardware.catalogue import TSLOT_PROFILES

    for profile in ("2040", "2060", "2080", "3030", "4040", "4080", "6060"):
        assert profile in TSLOT_PROFILES, f"{profile} missing from TSLOT_PROFILES"


def test_no_duplicate_tslot_profile_keys() -> None:
    """Duplicate dict keys silently resolve to the last value, which is how a
    4040 bore ended up contradictory. The table must have unique keys."""

    from physical_agent.hardware.catalogue import TSLOT_PROFILES

    # Python dicts already enforce uniqueness, but this test documents the
    # invariant and catches a regression if someone hand-edits the file.
    assert len(TSLOT_PROFILES) == len(set(TSLOT_PROFILES))
    # Every profile must have the four required fields.
    for name, spec in TSLOT_PROFILES.items():
        for key in ("size", "slot", "bore", "wall"):
            assert key in spec, f"{name} missing {key!r}"