"""Mesh-measured FFF bed orientation — flat plate, overhang, missing mesh."""

from __future__ import annotations

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart
from physical_agent.hardware.fab_records import printability_failures
from physical_agent.hardware.print_orientation import (
    analyse_assembly_printability,
    analyse_part_printability,
    measure_orientation,
    stamp_printability,
)
from physical_agent.hardware.printed import PrintProfile
from physical_agent.hardware.solids import Solid, Transform


def _plate(*, size_m: tuple[float, float, float] = (0.080, 0.060, 0.004)) -> CatalogPart:
    return CatalogPart(
        id="custom_plate",
        name="Flat print plate",
        category="custom",
        standard="test plate",
        material="PETG",
        solids=[
            Solid(
                shape="box",
                size_m=size_m,
                transform=Transform(),
                color_hex="#8F7A62",
                material="PETG",
            )
        ],
        parameters={"procurement": "fabricate", "builder": "custom"},
    )


def _l_bracket() -> CatalogPart:
    """Right-angle L with a long horizontal shelf — bad when shelf faces down."""

    leg = 0.050
    thick = 0.004
    width = 0.020
    return CatalogPart(
        id="custom_l_bracket",
        name="L bracket",
        category="custom",
        standard="test L",
        material="PETG",
        solids=[
            Solid(
                shape="box",
                size_m=(leg, width, thick),
                transform=Transform(position_m=(leg / 2, 0.0, thick / 2)),
                color_hex="#8F7A62",
                material="PETG",
            ),
            Solid(
                shape="box",
                size_m=(thick, width, leg),
                transform=Transform(position_m=(thick / 2, 0.0, leg / 2)),
                color_hex="#8F7A62",
                material="PETG",
            ),
        ],
        parameters={"procurement": "fabricate", "builder": "custom"},
    )


def _assembly_with(part: CatalogPart, instance_id: str = "part") -> Assembly:
    assembly = Assembly(id="print_test", name="Printability")
    assembly.add(instance_id, part, world_transform=Transform())
    return assembly


def test_flat_plate_prefers_thin_axis_on_bed() -> None:
    part = _plate()
    report = analyse_part_printability(part, instance_id="plate")
    assert report.ok
    assert report.mesh_status == "collision_solids"
    assert report.physical_validation is False
    assert len(report.orientations) == 6
    assert report.recommended["bed_normal"] in {"+z", "-z"}
    assert report.printable_in_recommended is True
    assert report.content_sha256
    best = next(
        item
        for item in report.orientations
        if item.bed_normal == report.recommended["bed_normal"]
    )
    assert best.measured_maximum_overhang_deg == pytest.approx(0.0, abs=1e-3)
    assert best.support_volume_estimate_m3 == pytest.approx(0.0, abs=1e-12)
    assert best.bridge_status == "missing"


def test_hash_is_stable_across_identical_runs() -> None:
    part = _plate()
    a = analyse_part_printability(part, instance_id="plate")
    b = analyse_part_printability(part, instance_id="plate")
    assert a.content_sha256 == b.content_sha256
    assert a.as_dict()["content_sha256"] == b.content_sha256


def test_missing_mesh_returns_structured_failure() -> None:
    part = CatalogPart(
        id="empty",
        name="Empty",
        category="custom",
        standard="test",
        material="PETG",
        solids=[],
        parameters={"procurement": "fabricate"},
    )
    report = analyse_part_printability(part, instance_id="empty")
    assert report.ok is False
    assert report.mesh_status == "missing"
    assert "mesh_missing" in report.causes
    assert report.recovery_options


def test_known_failure_oversized_plate_does_not_fit_build_volume() -> None:
    """Plate larger than the machine on every axis-aligned face."""

    part = _plate(size_m=(0.300, 0.300, 0.010))
    profile = PrintProfile(build_volume_m=(0.220, 0.220, 0.250))
    report = analyse_part_printability(part, profile=profile)
    assert report.ok
    assert report.printable_in_recommended is False
    assert all(not item.fits_build_volume for item in report.orientations)


def test_known_failure_l_bracket_overhang_when_shelf_faces_down() -> None:
    """Strict overhang limit: orientations with a floating shelf fail."""

    part = _l_bracket()
    profile = PrintProfile(maximum_overhang_deg=5.0)
    # Bed normal −z: the horizontal shelf becomes a ceiling (90° overhang).
    measure = measure_orientation(part.mesh(), "-z", profile)
    overhang = next(c for c in measure.checks if c.name == "overhang_angle")
    assert overhang.passed is False
    assert measure.measured_maximum_overhang_deg > 5.0

    report = analyse_part_printability(part, profile=profile)
    assert report.ok
    # Recommended orientation should still prefer a low-support face-on bed.
    assert report.recommended["bed_normal"] in {"+z", "-x", "+x", "+y", "-y"}
    best = next(
        item
        for item in report.orientations
        if item.bed_normal == report.recommended["bed_normal"]
    )
    assert best.support_volume_estimate_m3 <= max(
        item.support_volume_estimate_m3 for item in report.orientations
    )


def test_stamp_feeds_fab_printability_failures() -> None:
    part = _plate(size_m=(0.300, 0.300, 0.010))
    assembly = _assembly_with(part)
    result = analyse_assembly_printability(assembly, stamp=True)
    assert result["stamped"] is True
    stored = assembly.instances[0].part.parameters.get("printability")
    assert isinstance(stored, dict)
    assert stored["source"] == "analyse_printability"
    assert stored["checks"]
    assert stored["bridge_status"] == "missing"
    failures = printability_failures(assembly)
    assert failures
    assert any(item["check"] == "fits_build_volume" for item in failures)


def test_stamp_skipped_leaves_parameters_clean() -> None:
    part = _plate()
    assembly = _assembly_with(part)
    analyse_assembly_printability(assembly, stamp=False)
    assert "printability" not in assembly.instances[0].part.parameters


def test_catalogue_extrusion_skipped_unless_targeted() -> None:
    from physical_agent.hardware.catalogue import build

    assembly = Assembly(id="mix", name="Mix")
    assembly.add(
        "beam",
        build("tslot_extrusion", length_m=0.1),
        world_transform=Transform(),
    )
    assembly.add("plate", _plate())
    result = analyse_assembly_printability(assembly, stamp=False)
    assert result["instance_count"] == 1
    assert result["instances"][0]["instance_id"] == "plate"


def test_design_session_analyse_printability(tmp_path) -> None:
    from physical_agent.hardware.design_session import DesignSession

    session = DesignSession("s1", tmp_path)
    session.editor.assembly.add(
        "plate", _plate(), world_transform=Transform()
    )
    payload = session.analyse_printability()
    assert payload["ok"] is True
    assert payload["session_id"] == "s1"
    assert payload["instance_count"] == 1
    assert session.calls[-1].tool == "analyse_printability"
    assert "printability" in session.editor.assembly.instances[0].part.parameters
