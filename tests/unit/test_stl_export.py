"""STL export: triangulated compile output with validation."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

pytest.importorskip("cadquery")

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.editor import make_part
from physical_agent.hardware.solids import Transform
from physical_agent.hardware.stl_export import (
    export_assembly_stl,
    read_stl_binary,
    validate_mesh,
    write_stl,
)


def _stand() -> Assembly:
    assembly = Assembly(id="demo_stand", name="Demo stand")
    legs = [
        ("leg_01", (-0.15, -0.10, 0.10)),
        ("leg_02", (0.15, -0.10, 0.10)),
        ("leg_03", (-0.15, 0.10, 0.10)),
        ("leg_04", (0.15, 0.10, 0.10)),
    ]
    for instance_id, position in legs:
        assembly.add(
            instance_id,
            make_part(
                "tslot_extrusion",
                {"length_m": 0.2, "profile": "2020"},
            ),
            world_transform=Transform(position_m=position),
        )
    assembly.add(
        "panel",
        make_part(
            "panel",
            {"width_m": 0.36, "depth_m": 0.26, "thickness_m": 0.012},
        ),
        world_transform=Transform(position_m=(0.0, 0.0, 0.206)),
    )
    return assembly


def test_box_mesh_validates_as_watertight_solid() -> None:
    part = make_part("panel", {"width_m": 0.1, "depth_m": 0.08, "thickness_m": 0.006})
    report = validate_mesh(part.mesh(), check_self_intersections=True)
    assert report["passed"] is True
    assert report["volume_m3"] > 0


def test_stl_round_trip_preserves_extents_in_mm(tmp_path: Path) -> None:
    mesh = make_part(
        "panel", {"width_m": 0.1, "depth_m": 0.08, "thickness_m": 0.006}
    ).mesh()
    path = tmp_path / "artifacts" / "panel.stl"
    path.parent.mkdir(parents=True)
    written = write_stl(mesh, path, binary=True, units="mm")
    assert written["units"] == "mm"
    count = struct.unpack_from("<I", path.read_bytes(), 80)[0]
    assert count == mesh.triangle_count

    reloaded = read_stl_binary(path, units="mm")
    low, high = mesh.bounds()
    rlow, rhigh = reloaded.bounds()
    for i in range(3):
        assert (high[i] - low[i]) == pytest.approx(
            rhigh[i] - rlow[i], abs=1e-6
        )


def test_export_assembly_and_parts_modes(tmp_path: Path) -> None:
    assembly = _stand()
    out_dir = tmp_path / "artifacts" / "demo_stand"
    combined = export_assembly_stl(
        assembly,
        out_dir / "assembly.stl",
        mode="assembly",
        linear_deflection=0.2,
        angular_deflection=0.5,
    )
    assert combined["ok"] is True
    assert Path(combined["path"]).is_file()
    assert combined["validation"]["passed"] is True
    assert combined["units"] == "mm"
    assert combined["roundtrip_validation"]["ok"] is True

    parts = export_assembly_stl(
        assembly,
        out_dir,
        mode="parts",
        linear_deflection=0.2,
        angular_deflection=0.5,
    )
    assert parts["ok"] is True
    assert parts["file_count"] == 5
    manifest = json.loads(Path(parts["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["units"] == "mm"
    assert len(manifest["parts"]) == 5
    files = {entry["file"] for entry in manifest["parts"]}
    assert files == {
        "leg_01.stl",
        "leg_02.stl",
        "leg_03.stl",
        "leg_04.stl",
        "panel.stl",
    }
    for name in files:
        assert (out_dir / name).is_file()
    # Reload one leg and compare extent to source part.
    leg = next(item for item in assembly.instances if item.instance_id == "leg_01")
    reloaded = read_stl_binary(out_dir / "leg_01.stl", units="mm")
    src_low, src_high = leg.part.mesh().bounds()
    r_low, r_high = reloaded.bounds()
    for i in range(3):
        assert (r_high[i] - r_low[i]) == pytest.approx(
            src_high[i] - src_low[i], abs=1.5e-3
        )
