"""Every BOM line resolves to designation, fabricate, or missing.

The claim worth making about a machine is "the parts list is complete and
honest", not "the tool can place an order". These check that the three states
mean different things and that the failing one is reported rather than hidden.
"""

from __future__ import annotations

import json

import pytest

from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.partspec import Pack, load_pack_manifests
from physical_agent.hardware.sourcing import (
    FABRICATED_CATEGORIES,
    bom_completeness,
    classify_line,
)


def test_a_grounded_line_resolves_to_a_designation():
    line = {
        "part_id": "nut_hex_m5", "category": "fastener", "quantity": 4,
        "designation": "M5",
        "catalogue_examples": [
            {"manufacturer": "McMaster-Carr", "part_number": "91828A241"}
        ],
    }
    resolved = classify_line(line)
    assert resolved.resolution == "designation"
    assert resolved.resolved
    assert "McMaster-Carr 91828A241" in resolved.examples


def test_a_printed_part_resolves_to_fabricate_not_missing():
    """Knowing you have to make it is a complete answer, not a gap."""

    line = {"part_id": "printed_gusset", "category": "printed", "quantity": 2}
    resolved = classify_line(line)
    assert resolved.resolution == "fabricate"
    assert resolved.resolved
    assert "STEP" in resolved.fabrication or "STL" in resolved.fabrication


def test_an_unidentified_bought_part_is_missing_and_says_so():
    line = {
        "part_id": "bearing_6001_2rs", "category": "bearing", "quantity": 1,
        "designation": "6001-2RS", "catalogue_examples": [],
    }
    resolved = classify_line(line)
    assert resolved.resolution == "missing"
    assert not resolved.resolved
    # The designation is still the handle to search on.
    assert "6001-2RS" in resolved.detail


def test_real_geometry_does_not_make_a_bought_part_fabricable():
    """The check that stops the whole catalogue reporting itself complete.

    Every catalogue part is modelled now. If a B-rep counted as proof of
    fabricability, an unidentified bearing would resolve to ``fabricate`` and
    the BOM would claim to be finished while nobody could obtain the part.
    """

    line = {
        "part_id": "bearing_6001_2rs", "category": "bearing", "quantity": 1,
        "geometry": "brep", "display_geometry": "brep",
        "catalogue_examples": [],
    }
    assert classify_line(line).resolution == "missing"
    assert "bearing" not in FABRICATED_CATEGORIES


def test_completeness_names_the_lines_that_fail():
    """A part needing a specific product choice is the honest failure case.

    Not a gear or a bearing -- those carry designations that fully specify
    them. An enclosed driver has an envelope and a hole pattern, which
    identifies no single supply.
    """

    session = EditSession()
    session.add("spec:nut_hex_m5", {}, position_m=(0.0, 0.0, 0.03))
    session.add("spec:driver_enclosed", {}, position_m=(0.0, 0.2, 0.03))

    report = bom_completeness(session.assembly)

    assert not report.complete
    assert "driver_enclosed" in [item.part_id for item in report.missing]
    assert "INCOMPLETE" in report.summary()
    assert report.counts["designation"] + report.counts["fabricate"] + report.counts[
        "missing"
    ] == len(report.lines)


def test_a_fully_resolved_design_reports_complete():
    """Grounded plus printed is a complete list even with nothing sourced."""

    session = EditSession()
    session.add("spec:nut_hex_m5", {}, position_m=(0.0, 0.0, 0.03))
    session.add("corner_gusset", {}, position_m=(0.0, 0.2, 0.03))

    report = bom_completeness(session.assembly)

    assert report.complete
    assert report.counts["missing"] == 0
    assert set(report.counts) == {"designation", "fabricate", "missing"}


def test_an_empty_design_is_not_complete():
    """No parts is not a finished parts list."""

    session = EditSession()
    assert not bom_completeness(session.assembly).complete


def test_rollup_carries_the_resolution_on_every_line():
    session = EditSession()
    session.add("spec:nut_hex_m5", {}, position_m=(0.0, 0.0, 0.03))
    for line in session.assembly.rollup():
        assert line["resolution"] in {"designation", "fabricate", "missing"}


def test_no_price_availability_or_link_is_ever_asserted():
    """The rule the whole layer exists under."""

    session = EditSession()
    session.add("spec:extrusion_2020_300", {}, position_m=(0.0, 0.0, 0.03))
    session.add("corner_gusset", {}, position_m=(0.0, 0.2, 0.03))

    rollup = session.assembly.rollup()
    blob = json.dumps([rollup, bom_completeness(session.assembly).as_dict()]).lower()

    # Links and storefront language, which have no innocent form here.
    for term in ("http://", "https://", "www.", "in stock", "add to cart",
                 "checkout", "usd", "eur"):
        assert term not in blob, f"{term!r} appears in the sourcing output"

    # "price" is expected to appear -- inside the disclaimers that say none is
    # being asserted. What must not exist is a field actually carrying one, so
    # check the structure rather than the prose.
    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                assert key.lower() not in {
                    "price", "unit_price", "cost", "currency", "url",
                    "product_url", "availability", "stock",
                }, f"a {key!r} field is present in the BOM"
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(rollup)
    for line in rollup:
        assert line["sourcing"]["status"] == "unsourced"
        note = line["sourcing"]["note"]
        assert "no vendor" in note and "price" in note and "availability" in note


# ------------------------------------------------------------------ #
# Domain packs
# ------------------------------------------------------------------ #


def test_the_bundled_pack_claims_no_machines_it_cannot_complete():
    """``covers`` is a claim someone stands behind, so it starts empty.

    The standard families pack is geometry and dimensions; almost none of it is
    grounded yet. Listing a machine here would read as capability it does not
    have -- the same class of overclaim as unverified dynamics.
    """

    packs = load_pack_manifests()
    assert packs, "the bundled dimension tables should ship a pack manifest"
    standard = next(p for p in packs if p.id == "standard_mechanical")
    assert standard.covers == []
    assert standard.part_count > 100


def test_a_pack_may_declare_what_it_covers(tmp_path):
    (tmp_path / "pack.json").write_text(
        json.dumps({
            "id": "printer_axis", "name": "Printer axis",
            "covers": ["belt-driven linear axis"], "part_count": 12,
        }),
        encoding="utf-8",
    )
    packs = load_pack_manifests(tmp_path)
    assert len(packs) == 1
    assert packs[0].covers == ["belt-driven linear axis"]


def test_a_pack_manifest_rejects_unknown_fields():
    with pytest.raises(ValueError):
        Pack.model_validate(
            {"id": "x", "name": "X", "price_list": "https://example.com"}
        )
