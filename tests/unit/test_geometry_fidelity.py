"""Geometry fidelity: annular tubes in STEP/MuJoCo, authored DXF profiles."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.cad_export import export_assembly_dxf, export_assembly_step
from physical_agent.hardware.catalogue import build, joining_plate, washer
from physical_agent.hardware.mjcf import (
    TUBE_COLLISION_SEGMENTS,
    check_assembly_collisions,
    compile_assembly,
)
from physical_agent.hardware.solids import Transform


def test_tube_collision_uses_annulus_boxes_not_one_cylinder() -> None:
    assembly = Assembly(id="bearing", name="Bearing")
    assembly.add(
        "bearing",
        build("ball_bearing", designation="608-2RS"),
        world_transform=Transform(),
    )
    _xml, report = compile_assembly(assembly, free=False, samples=2000)
    # Three tube solids × N boxes each (when annulus is valid).
    assert report.approximated.get("tube", 0) == 3
    assert report.geom_count == 3 * TUBE_COLLISION_SEGMENTS
    assert "annulus" in report.as_dict()["substitutions"]["tube"]


def test_bearing_bore_clears_a_coaxial_shaft() -> None:
    """A solid-puck collision would always foul a shaft through the bore."""

    assembly = Assembly(id="fit", name="Fit")
    assembly.add(
        "bearing",
        build("ball_bearing", designation="608-2RS"),
        world_transform=Transform(),
    )
    # 608 bore is 8 mm; a 6 mm shaft must clear the open bore.
    assembly.add(
        "shaft",
        build("linear_shaft", length_m=0.020, diameter_m=0.006),
        world_transform=Transform(),
    )
    report = check_assembly_collisions(assembly)
    foul = any(
        {item.body_a, item.body_b} == {"bearing", "shaft"}
        for item in report.contacts
    )
    assert foul is False, report.as_dict()
    assert report.collision_free is True


def test_l_plate_dxf_is_not_a_single_aabb_rectangle(tmp_path: Path) -> None:
    assembly = Assembly(id="plate", name="Plate")
    assembly.add(
        "plate",
        joining_plate(shape="L", profile="2020"),
        world_transform=Transform(),
    )
    target = tmp_path / "l.dxf"
    result = export_assembly_dxf(assembly, target)
    text = target.read_text(encoding="ascii")
    assert result["profile_count"] == 1
    assert result["solid_profile_count"] == 2  # two boxes
    assert text.count("\n0\nLINE\n") >= 8  # two rectangles
    assert "true sectioning: outlines are XY bounding rectangles" not in result[
        "not_included"
    ]


def test_washer_dxf_emits_outer_and_inner_circles(tmp_path: Path) -> None:
    assembly = Assembly(id="washer", name="Washer")
    assembly.add("w", washer(size="M5"), world_transform=Transform())
    target = tmp_path / "washer.dxf"
    result = export_assembly_dxf(assembly, target)
    text = target.read_text(encoding="ascii")
    assert result["circle_count"] >= 2
    assert text.count("\n0\nCIRCLE\n") >= 2


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("cadquery") is None,
    reason="CadQuery required for STEP bore check",
)
def test_bearing_step_has_smaller_volume_than_solid_puck(tmp_path: Path) -> None:
    cq = pytest.importorskip("cadquery")
    assembly = Assembly(id="bearing", name="Bearing")
    assembly.add(
        "bearing",
        build("ball_bearing", designation="608-2RS"),
        world_transform=Transform(),
    )
    target = tmp_path / "bearing.step"
    export_assembly_step(assembly, target)
    loaded = cq.importers.importStep(str(target))
    shape = loaded.val() if hasattr(loaded, "val") else loaded
    volume_mm3 = float(shape.Volume())
    # 608 envelope: 22 mm OD × 7 mm wide solid cylinder.
    solid_puck_mm3 = math.pi * (11.0**2) * 7.0
    assert volume_mm3 < solid_puck_mm3 * 0.85
