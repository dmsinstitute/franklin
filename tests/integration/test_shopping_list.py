"""A design should produce a parts list somebody can actually order from.

The bar is not "the tool can buy things" -- it never will. It is that every
line says how the part is obtained, in text precise enough to put in a search
box, and that anything uncertain says so instead of being padded out.
"""

from __future__ import annotations

import json

import pytest

from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.mating import mate_semantic
from physical_agent.hardware.partspec import specs
from physical_agent.hardware.sourcing import bom_completeness, shopping_list


@pytest.fixture
def axis():
    """A small belt-driven linear axis, built by intent."""

    session = EditSession()
    session.assembly.name = "Belt-driven linear axis"
    base = session.add(
        "spec:extrusion_2020_300", {},
        position_m=(0.0, 0.0, 0.030), rotation_deg=(0.0, 90.0, 0.0),
    )
    for offset in (-0.11, 0.11):
        upright = session.add("spec:extrusion_2020_100", {})
        mate_semantic(session, upright, base, "slide", slide_m=(offset, 0.0))
        plate = session.add("spec:mount_nema17_2020", {})
        mate_semantic(session, plate, upright, "stack")
        for _ in range(4):
            screw = session.add("spec:screw_shcs_m5x16", {})
            mate_semantic(session, screw, plate, "insert")
    session.add("spec:pulley_gt2_20t", {}, position_m=(0.0, 0.08, 0.06))
    session.add("spec:bearing_625_2rs", {}, position_m=(0.05, 0.08, 0.06))
    session.add("spec:rail_mgn12_300", {}, position_m=(0.0, 0.0, 0.05))
    return session


def test_the_axis_bom_is_complete(axis):
    """Every line resolves: nothing is left as an unanswered question."""

    report = bom_completeness(axis.assembly)
    assert report.complete, report.summary()
    assert report.counts["missing"] == 0


def test_every_ordered_line_carries_text_you_could_search(axis):
    for line in shopping_list(axis.assembly)["order"]:
        assert line["order_as"].strip()
        assert line["type_this"] == line["order_as"]
        assert line["quantity"] > 0
        # Enough to identify a part, not just a category.
        assert len(line["order_as"]) > 8
        assert line["order_as_source"] in {
            "stamped", "catalogue_example", "standard", "designation",
            "name", "part_id",
        }


def test_a_standard_designation_counts_as_obtainable():
    """An ISO 4762 M5x16 is orderable from any supplier by that name.

    Requiring a vendor SKU on top of a fully-specifying standard would report
    the most commonly stocked screw in the world as unobtainable -- an
    inaccuracy pointing the other way, not caution.
    """

    session = EditSession()
    session.add("spec:screw_shcs_m5x16", {}, position_m=(0.0, 0.0, 0.03))
    line = bom_completeness(session.assembly).lines[0]
    assert line.resolution == "designation"
    assert line.source == "standard"
    assert "ISO 4762" in line.order_as
    assert not line.examples  # no vendor claimed, and none needed


def test_a_part_needing_a_product_choice_stays_unresolved():
    """An envelope and a hole pattern do not identify one supply.

    A driver or a power supply has to be chosen. Reporting it obtainable
    because it has a size would be the padding this whole layer exists to
    prevent.
    """

    assert specs()["driver_enclosed"].procurement == "select"
    session = EditSession()
    session.add("spec:driver_enclosed", {}, position_m=(0.0, 0.0, 0.03))
    report = bom_completeness(session.assembly)
    assert not report.complete
    assert report.lines[0].resolution == "missing"


def test_cut_to_length_stock_is_flagged_not_presented_as_the_item(axis):
    """A 400 mm bar is not what you order for a 100 mm cut.

    The profile identifies the product; the stock length does not match, and
    the line has to say so or someone orders four times the material.
    """

    orders = shopping_list(axis.assembly)["order"]
    extrusion = next(
        line for line in orders if "100 mm" in line["order_as"]
    )
    assert extrusion["examples"], "the 2020 profile should be grounded"
    assert all("cut to length" in text for text in extrusion["examples"])
    # And the line itself states the length actually wanted.
    assert "100 mm" in extrusion["order_as"]


def test_cut_stock_designations_state_their_length():
    """Rails and screws are cut to order, so the length is part of the ask."""

    for spec_id in ("rail_mgn12_300", "extrusion_2020_100",
                    "ballscrew_sfu1204_200"):
        spec = specs()[spec_id]
        text = spec.order_as or spec.standard
        assert "mm" in text
        expected = spec_id.rsplit("_", 1)[-1]
        assert f"{expected} mm" in text, f"{spec_id}: {text!r} omits its length"


def test_fabricated_parts_are_separated_from_ordered_ones(axis):
    """Two lists, because they go to two different places."""

    result = shopping_list(axis.assembly)
    assert result["fabricate"], "the mount plates are made, not bought"
    made = {item["part_id"] for item in result["fabricate"]}
    assert "mount_nema17_2020" in made
    ordered = {item["order_as"] for item in result["order"]}
    assert not any("mount_nema17" in text for text in ordered)


def test_the_list_asserts_no_price_availability_or_link(axis):
    result = shopping_list(axis.assembly)
    blob = json.dumps(result).lower()
    for term in ("http://", "https://", "www.", "in stock", "add to cart",
                 "checkout", "usd", "$"):
        assert term not in blob, f"{term!r} appears in the shopping list"
    assert "no prices" in result["note"]


def test_type_this_prefers_exact_catalogue_example_when_order_as_empty():
    """With no stamped order_as, the grounded SKU is what you type."""

    line = {
        "part_id": "corner_bracket",
        "name": "Corner bracket",
        "category": "structure",
        "standard": "2020 corner bracket",
        "order_as": "",
        "designation": "",
        "procurement": "",
        "quantity": 2,
        "catalogue_examples": [
            {
                "manufacturer": "MISUMI",
                "part_number": "HBLFSN5",
                "match": "exact",
            }
        ],
    }
    from physical_agent.hardware.sourcing import classify_line, resolve_order_text

    text, source = resolve_order_text(line)
    assert text == "MISUMI HBLFSN5"
    assert source == "catalogue_example"
    resolved = classify_line(line)
    assert resolved.type_this == "MISUMI HBLFSN5"
    assert resolved.order_as_source == "catalogue_example"


def test_profile_match_keeps_length_bearing_standard():
    """Cut-to-length stock: example SKU is advisory; length stays on the line."""

    line = {
        "part_id": "extrusion_2020_100",
        "name": "2020 extrusion",
        "category": "structure",
        "standard": "2020 T-slot profile, 6.2 mm slot, 100 mm",
        "order_as": "",
        "quantity": 1,
        "catalogue_examples": [
            {
                "manufacturer": "MISUMI",
                "part_number": "HFS5-2020-400",
                "match": "profile",
            }
        ],
    }
    from physical_agent.hardware.sourcing import resolve_order_text

    text, source = resolve_order_text(line)
    assert "100 mm" in text
    assert source == "standard"


def test_shopping_list_markdown_is_searchable(axis):
    from physical_agent.hardware.sourcing import shopping_list_markdown

    text = shopping_list_markdown(axis.assembly)
    assert "shopping list" in text.lower()
    assert "Type this" in text or "type this" in text.lower()
    assert "McMaster" in text
    assert "no prices" in text.lower() or "does not price" in text.lower()


def test_an_unresolved_line_is_reported_rather_than_dropped():
    """A short order must be visibly short."""

    session = EditSession()
    session.add("spec:screw_shcs_m5x16", {}, position_m=(0.0, 0.0, 0.03))
    session.add("spec:driver_enclosed", {}, position_m=(0.0, 0.2, 0.03))
    result = shopping_list(session.assembly)
    assert not result["complete"]
    assert len(result["unresolved"]) == 1
    assert result["unresolved"][0]["part_id"] == "driver_enclosed"
