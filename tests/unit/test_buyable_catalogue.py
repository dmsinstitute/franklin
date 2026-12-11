"""Buyable catalogue grounding: designations without commerce."""

from __future__ import annotations

import json

from physical_agent.hardware.catalogue import catalogue_index
from physical_agent.hardware.editor import make_part
from physical_agent.hardware.grounded_catalogue import (
    examples_for_builder,
    grounded_inventory_summary,
)
from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.solids import Transform


def test_buyable_builders_cite_real_manufacturer_skus() -> None:
    summary = grounded_inventory_summary()
    assert summary["record_count"] >= 24
    assert "corner_bracket" in summary["examples_by_builder"]
    assert "tee_nut" in summary["examples_by_builder"]

    required = {
        "corner_bracket": "HBLFSN5",
        "tee_nut": "HNTT5-5",
        "hex_nut": "91828A241",
        "nyloc_nut": "90582A112",
        "ball_bearing": "625-2RS1",
        "flexible_coupling": "MH2025-5-8",
        "linear_shaft": "PSFJ8-300",
        "linear_bushing": "LMU8",
        "shaft_support": "SK8",
        "stepper_driver": "TMC2209 V1.2",
        "heat_set_insert": "94459A140",
        "power_supply": "LRS-350-24",
        "linear_rail": "MGNR12R400C",
        "stepper_motor": "17HS19-2004S1",
        "tslot_extrusion": "HFS5-2020-400",
        "strain_wave_gearset": "CSF-17-100-2A-R",
        "planetary_gearhead": "PLE040",
        "hobby_servo": "HS-645MG",
        "gear_motor": "3207",
        "crossed_roller_bearing": "CRB4010",
    }
    for builder, part_number in required.items():
        examples = examples_for_builder(builder)
        assert examples, f"{builder} has no buyable examples"
        assert any(ex["part_number"] == part_number for ex in examples), (
            f"{builder} missing {part_number}: {examples}"
        )
        assert all(ex["status"] == "real_component" for ex in examples)


def test_design_rollup_attaches_buyable_designations() -> None:
    assembly = Assembly(id="buyable_stand", name="Buyable stand")
    part = make_part("corner_bracket", {})
    assembly.add(
        "bracket_a",
        part,
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    rollup = assembly.rollup()
    assert len(rollup) == 1
    assert rollup[0]["builder"] == "corner_bracket"
    assert rollup[0]["catalogue_examples"][0]["part_number"] == "HBLFSN5"
    assert rollup[0]["sourcing"]["status"] == "unsourced"
    assert "http" not in json.dumps(rollup)


def test_catalogue_index_still_forbids_commerce_urls() -> None:
    text = json.dumps(catalogue_index())
    assert "http://" not in text
    assert "https://" not in text
    assert '"status": "unsourced"' in text or '"status":"unsourced"' in text


def test_pack_part_count_matches_loaded_specs() -> None:
    from physical_agent.hardware.partspec import load_pack_manifests, load_specs

    import physical_agent.hardware.partspec as ps

    ps._CACHE = None
    loaded = load_specs()
    packs = load_pack_manifests()
    assert packs
    assert packs[0].part_count == len(loaded)
    assert len(loaded) >= 1000
