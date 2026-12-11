from __future__ import annotations

import json
from pathlib import Path

import pytest

from physical_agent.hardware.fabrication import (
    KERF_M,
    build_fabrication_package,
    write_fabrication_package,
)
from physical_agent.hardware.samples import SAMPLES, build_sample


@pytest.fixture(scope="module")
def desk_package():
    return build_fabrication_package(build_sample("desk"), samples=8000)


def test_cut_list_groups_identical_lengths(desk_package) -> None:
    lengths = {
        round(item.length_m, 4): item.quantity for item in desk_package.cut_list
    }
    # Four legs, two long rails, two short rails.
    assert lengths[0.684] == 4
    assert lengths[1.06] == 2
    assert lengths[0.46] == 2


def test_cut_list_totals_match_the_assembly(desk_package) -> None:
    assembly = build_sample("desk")
    extrusions = [
        item for item in assembly.instances
        if item.part.category == "structure"
    ]
    assert sum(item.quantity for item in desk_package.cut_list) == len(extrusions)
    assert desk_package.as_dict()["summary"]["cut_length_m"] == pytest.approx(
        sum(item.part.parameters["length_m"] for item in extrusions), rel=1e-6
    )


def test_stock_plan_fits_every_cut_within_the_stick(desk_package) -> None:
    for plan in desk_package.stock_plan:
        assert plan.sticks_required >= 1
        for stick in plan.cuts_per_stick:
            used = sum(stick) + KERF_M * len(stick)
            assert used <= plan.stock_length_m + 1e-9
        assert 0.0 < plan.utilisation <= 1.0


def test_a_cut_longer_than_stock_still_gets_a_plan() -> None:
    """Oversized members must not silently vanish from the plan."""

    from physical_agent.hardware.samples import desk

    package = build_fabrication_package(desk(width_m=3.4), samples=6000)
    longest = max(item.length_m for item in package.cut_list)
    plan = next(item for item in package.stock_plan)
    assert plan.stock_length_m >= longest


def test_printed_parts_are_listed_once_with_their_quantity(desk_package) -> None:
    printed = {item.part_id: item for item in desk_package.printed_parts}
    assert set(printed) == {"printed_foot_36mm", "printed_gusset_40mm"}
    for item in printed.values():
        assert item.quantity == 4
        assert item.triangle_count > 0
        assert item.estimated_mass_kg > 0
        assert item.file.startswith("print/")


def test_purchased_parts_carry_no_commercial_claim(desk_package) -> None:
    assert desk_package.purchased_parts
    for item in desk_package.purchased_parts:
        assert item["sourcing"]["status"] == "unsourced"
    assert "https://" not in json.dumps(desk_package.as_dict())


def test_hole_schedule_covers_every_fastener_port(desk_package) -> None:
    assert desk_package.holes
    for hole in desk_package.holes:
        assert len(hole.position_m) == 3
        assert len(hole.axis) == 3
        assert abs(sum(value * value for value in hole.axis) - 1.0) < 0.02


def test_package_states_what_it_does_not_include(desk_package) -> None:
    excluded = " ".join(desk_package.as_dict()["not_included"]).lower()
    assert "toolpath" in excluded
    assert "tolerance" in excluded
    assert desk_package.as_dict()["human_review_status"] == "required"


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_every_sample_produces_a_package(name: str, tmp_path: Path) -> None:
    result = write_fabrication_package(
        build_sample(name), tmp_path / name, samples=6000
    )
    for relative in result["written_files"]:
        assert (tmp_path / name / relative).is_file()
    assert (tmp_path / name / "fabrication.md").read_text().startswith("#")


def test_printed_stl_files_are_written_per_part(tmp_path: Path) -> None:
    """One mesh per part, not one merged mesh for the whole assembly."""

    result = write_fabrication_package(
        build_sample("desk"), tmp_path, samples=6000
    )
    stls = sorted((tmp_path / "print").glob("*.stl"))
    assert len(stls) == 2
    for path in stls:
        assert path.read_bytes()[:5] != b"solid"  # binary STL
        assert path.stat().st_size > 84
    assert result["package"]["summary"]["printed_parts"] == 8


def test_markdown_lists_cuts_prints_and_purchases(desk_package) -> None:
    text = desk_package.to_markdown()
    assert "## Cut list" in text
    assert "## Stock" in text
    assert "## Printed parts" in text
    assert "## Purchased" in text
    assert "Nothing here has been built" in text
