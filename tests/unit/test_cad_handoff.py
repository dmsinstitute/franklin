"""Handoff surfaces: STEP upload/export, DXF fab, imported CAD packages."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("cadquery")

from physical_agent.hardware.cad_export import export_assembly_dxf, export_assembly_step
from physical_agent.hardware.document import list_document_summaries
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.fabrication import (
    build_fabrication_package,
    write_fabrication_package,
)

ROOT = Path(__file__).resolve().parents[2]
BOX_A = ROOT / "benchmarks" / "geometry" / "box_a.step"
BOX_B = ROOT / "benchmarks" / "geometry" / "box_b.step"
BEARING_BOSS = ROOT / "benchmarks" / "geometry" / "bearing_boss.step"


def test_export_assembly_step_writes_hashed_compound(tmp_path: Path) -> None:
    session = EditSession()
    session.import_step(str(BOX_A), instance_id="a", position_m=(0.0, 0.0, 0.0))
    session.import_step(str(BOX_B), instance_id="b", position_m=(0.06, 0.0, 0.0))
    target = tmp_path / "pair.step"
    result = export_assembly_step(session.assembly, target)
    assert target.is_file() and target.stat().st_size > 0
    assert result["status"] == "generated"
    assert result["sha256"]
    assert result["instance_count"] == 2


def test_export_assembly_dxf_has_profiles_and_holes(tmp_path: Path) -> None:
    from physical_agent.hardware.samples import build_sample

    assembly = build_sample("desk")
    package = build_fabrication_package(assembly, samples=2000)
    target = tmp_path / "profiles.dxf"
    result = export_assembly_dxf(assembly, target, holes=package.holes)
    text = target.read_text(encoding="ascii")
    assert "LINE" in text and "PROFILES" in text
    assert result["hole_point_count"] == len(package.holes)
    if package.holes:
        assert "POINT" in text and "HOLES" in text
    assert result["fidelity"] == "estimated"
    assert result["physical_validation"] is False
    assert result["mime_type"] == "image/vnd.dxf"

    # Only the flat parts get a cut profile. A desk's extrusions, feet and
    # screws have no sheet outline, and emitting their bounding rectangles
    # would look like a cut plan while cutting the wrong thing.
    assert 0 < result["profile_count"] < len(assembly.instances)
    assert result["skipped_instances"], "round and prismatic parts must be named"
    flat_ids = set(result["exported_instances"])
    placements = assembly.solve()
    for instance in assembly.instances:
        low, high = instance.part.mesh().transformed(
            placements[instance.instance_id]
        ).bounds()
        size = [hi - lo for lo, hi in zip(low, high, strict=True)]
        is_flat = size[2] <= max(size[0], size[1]) * 0.25
        assert (instance.instance_id in flat_ids) is is_flat


def test_fabrication_writes_dxf_and_imported_cad(tmp_path: Path) -> None:
    session = EditSession()
    session.import_step(str(BEARING_BOSS), instance_id="boss")
    result = write_fabrication_package(session.assembly, tmp_path / "fab")
    written = set(result["written_files"])
    assert "profiles.dxf" in written
    assert any(name.startswith("cad/") and name.endswith(".stl") for name in written)
    assert any(name.startswith("cad/") and name.endswith(".step") for name in written)
    package = result["package"]
    assert package["summary"]["imported_parts"] == 1
    assert package["imported_parts"][0]["triangle_count"] > 200
    assert (tmp_path / "fab" / "profiles.dxf").is_file()


def test_list_document_summaries_includes_metadata(tmp_path: Path) -> None:
    from physical_agent.hardware.document import new_document, save_document

    session = EditSession()
    session.add("hex_nut", {"size": "M5"})
    session.rename("My Bench")
    save_document(new_document(session.assembly, document_id="my_bench"), tmp_path)
    summaries = list_document_summaries(tmp_path)
    assert len(summaries) == 1
    assert summaries[0]["document_id"] == "my_bench"
    assert summaries[0]["name"] == "My Bench"
    assert summaries[0]["instance_count"] == 1
    assert "mtime_utc" in summaries[0]
