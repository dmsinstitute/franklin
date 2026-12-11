"""The dimension-table catalogue: profiles, archetypes, specs, and the cache.

These check the things that are true by definition rather than by inspection.
A gear's pitch diameter *is* module times teeth; if the generated profile does
not sit between its own root and tip circles, the flank is wrong no matter how
plausible the render looks. That is the failure mode worth testing for, because
a gear with a subtly wrong involute looks completely fine.
"""

from __future__ import annotations

import json
import math

import pytest

from physical_agent.hardware import profiles
from physical_agent.hardware.archetypes import (
    ARCHETYPES,
    ArchetypeError,
    design_from_dimensions,
)
from physical_agent.hardware.partspec import (
    FORBIDDEN_KEYS,
    PartSpec,
    build_spec,
    load_specs,
    specs,
)
from physical_agent.hardware.sketch import Sketch


# ------------------------------------------------------------------ #
# Profiles: geometry that must agree with its own definition
# ------------------------------------------------------------------ #


@pytest.mark.parametrize(
    ("module_m", "teeth"),
    [(0.001, 12), (0.001, 20), (0.0015, 30), (0.002, 40), (0.001, 8)],
)
def test_involute_gear_area_lies_between_root_and_tip(module_m, teeth):
    """A gear is bounded by its own root and tip circles, and close to pitch.

    This is the check that catches a self-intersecting profile. A loop that
    crosses itself has *less* area than the root circle -- the signed integral
    cancels the overlap -- so it fails low rather than looking merely odd.
    """

    loop = profiles.involute_gear_loop(module_m, teeth)
    area = abs(Sketch(id="g", outer=loop).area_m2())
    metrics = profiles.gear_metrics(module_m, teeth)

    root_area = math.pi * (metrics["root_diameter_m"] / 2.0) ** 2
    tip_area = math.pi * (metrics["tip_diameter_m"] / 2.0) ** 2
    pitch_area = math.pi * (metrics["pitch_diameter_m"] / 2.0) ** 2

    assert root_area < area < tip_area
    # Teeth add roughly as much as the spaces remove, so the section lands
    # just under the pitch circle for any sane profile.
    assert 0.90 < area / pitch_area < 1.02


def test_gear_pitch_diameter_is_module_times_teeth():
    """The defining relation. If this drifts, nothing downstream can mesh."""

    metrics = profiles.gear_metrics(0.0015, 24)
    assert metrics["pitch_diameter_m"] == pytest.approx(0.0015 * 24)
    assert metrics["base_diameter_m"] == pytest.approx(
        0.0015 * 24 * math.cos(math.radians(20.0))
    )


def test_tslot_section_linear_mass_is_in_the_right_range():
    """A 2020 profile weighs about 0.45 kg/m. Ours is heavier, knowably so.

    The corner posts are modelled solid because no relief fits inside a 2 mm
    wall at this size, which puts the section around 20% over. That is a stated
    limitation, and this test pins it so it cannot quietly get worse -- or
    quietly get "better" by someone deleting geometry.
    """

    section = profiles.tslot_section(0.020, 0.0062, 0.0042, wall_m=0.002)
    linear_kg_m = section.area_m2() * 2700.0
    assert 0.42 < linear_kg_m < 0.58
    # Mostly cavity: a solid 20 mm bar would be 1.08 kg/m.
    assert section.area_m2() < 0.020 * 0.020 * 0.55


@pytest.mark.parametrize(
    "loop",
    [
        profiles.involute_gear_loop(0.001, 20),
        profiles.sprocket_loop(0.0127, 17, 0.00795),
        profiles.gt2_pulley_loop(20),
        profiles.tslot_section(0.020, 0.0062, 0.0042).outer,
        profiles.hexagon_loop(0.008),
    ],
)
def test_generated_loops_are_simple(loop):
    """No generated profile may cross itself.

    A self-crossing loop is rejected by the kernel, so this is the difference
    between a part that exists and one that silently falls back to a box.
    """

    assert not loop.is_self_intersecting()


def test_hexagon_across_flats_is_what_a_spanner_measures():
    loop = profiles.hexagon_loop(0.008)
    points = [loop.start, *[segment.to for segment in loop.segments]]
    xs = [point[0] for point in points]
    assert max(xs) - min(xs) == pytest.approx(0.008, abs=1e-9)


# ------------------------------------------------------------------ #
# Archetypes: one generator, many parts
# ------------------------------------------------------------------ #


def test_bored_disc_rejects_a_bore_larger_than_the_part():
    with pytest.raises(ArchetypeError, match="does not fit"):
        design_from_dimensions(
            "bad", "Bad", "bored_disc",
            {"outer": 0.010, "bore": 0.012, "width": 0.004},
        )


def test_archetype_reports_the_dimension_it_needs():
    with pytest.raises(ArchetypeError, match="missing required dimension"):
        design_from_dimensions("bad", "Bad", "bored_disc", {"outer": 0.02})


def test_unknown_archetype_names_the_ones_that_exist():
    with pytest.raises(ArchetypeError, match="unknown archetype"):
        design_from_dimensions("bad", "Bad", "not_a_shape", {})


def test_stacked_pads_share_one_bore():
    """The bore is drilled once, after the pads.

    Giving each pad its own bore leaves coincident cylindrical faces that
    OpenCascade unions into a shell tessellating to nothing -- the part
    disappears instead of erroring, which is the worst of both.
    """

    design = design_from_dimensions(
        "nut", "Ball nut", "bored_disc",
        {"outer": 0.022, "bore": 0.012, "width": 0.035,
         "flange_outer": 0.042, "flange_width": 0.010},
    )
    assert not any(sketch.inner for sketch in design.sketches)
    bores = [f for f in design.features if f.kind == "hole"]
    assert len(bores) == 1
    assert bores[0].holes[0]["diameter_m"] == pytest.approx(0.012)


def test_every_archetype_is_exercised_by_the_bundled_tables():
    """No shape family exists that nothing uses."""

    used = {spec.archetype for spec in specs().values()}
    unused = set(ARCHETYPES) - used
    assert not unused, f"archetypes with no parts: {sorted(unused)}"


# ------------------------------------------------------------------ #
# Specs: the rule about what a catalogue may claim
# ------------------------------------------------------------------ #


@pytest.mark.parametrize("field", sorted(FORBIDDEN_KEYS))
def test_commercial_fields_are_refused(field):
    """Vendor, price and availability are not engineering facts.

    Enforced in the schema so it fails at load time rather than at review time.
    """

    with pytest.raises(ValueError, match="commercial"):
        PartSpec(
            id="x", name="X", archetype="bored_disc",
            dimensions={"outer": 0.02, "bore": 0.01, "width": 0.004,
                        field: "anything"},
        )


def test_bundled_specs_state_no_commercial_claims():
    """The shipped tables carry designations and standards, nothing else."""

    blob = json.dumps(
        [spec.model_dump(mode="json") for spec in specs().values()]
    ).lower()
    for term in ("http", "price", "vendor", "in stock", "$"):
        assert term not in blob, f"{term!r} appears in the bundled part data"


def test_specs_load_and_are_uniquely_named():
    table = specs()
    assert len(table) > 100
    assert all(spec.id == key for key, spec in table.items())


def test_loading_a_missing_directory_is_empty_not_an_error(tmp_path):
    assert load_specs(tmp_path / "nothing") == {}


def test_a_bad_row_names_itself(tmp_path):
    (tmp_path / "broken.json").write_text(
        json.dumps({"parts": [{"id": "oops", "name": "Oops"}]}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="oops"):
        load_specs(tmp_path)


def test_duplicate_ids_are_refused(tmp_path):
    row = {"id": "dupe", "name": "D", "archetype": "bored_disc",
           "dimensions": {"outer": 0.02, "bore": 0.01, "width": 0.004}}
    (tmp_path / "a.json").write_text(json.dumps({"parts": [row, row]}),
                                     encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_specs(tmp_path)


# ------------------------------------------------------------------ #
# Building: real geometry where a kernel exists, an honest box where not
# ------------------------------------------------------------------ #


def test_build_reports_which_geometry_it_produced():
    """Never silently substitute an envelope for a modelled part."""

    spec = specs()["bearing_6001_2rs"]
    part = build_spec(spec)
    assert part.parameters["display_geometry"] in {"brep", "envelope"}
    assert part.parameters["source"] == "dimension_table"
    assert part.parameters["designation"] == "6001-2RS"


def test_envelope_fallback_still_produces_a_placeable_part():
    """With the kernel switched off a part still exists, marked as an envelope."""

    part = build_spec(specs()["bearing_6001_2rs"], kernel=False)
    assert part.parameters["display_geometry"] == "envelope"
    assert part.solids
    low, high = part.mesh().bounds()
    assert high[0] - low[0] == pytest.approx(0.028, abs=1e-6)


def test_derived_ports_come_from_the_dimensions():
    part = build_spec(specs()["bearing_6001_2rs"], kernel=False)
    bore = part.port("bore")
    assert bore.parameters["diameter_m"] == pytest.approx(0.012)


def test_overriding_a_dimension_changes_the_part_not_the_table():
    from physical_agent.hardware.partspec import build as build_by_id

    wider = build_by_id("bearing_6001_2rs", width=0.020)
    assert wider.parameters["dim_width"] == pytest.approx(0.020)
    # The table row is untouched for the next caller.
    assert specs()["bearing_6001_2rs"].dimensions["width"] == pytest.approx(0.008)
