"""Display BREP must not change collision digests or episode hashes."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.catalogue import (
    ball_bearing,
    ball_screw,
    ball_screw_nut,
    corner_bracket,
    flexible_coupling,
    heat_set_insert,
    hex_nut,
    idler_pulley,
    linear_bushing,
    linear_carriage,
    linear_rail,
    linear_shaft,
    nyloc_nut,
    shaft_support,
    socket_head_screw,
    stepper_motor,
    tee_nut,
    tslot_extrusion,
    washer,
)
from physical_agent.hardware.design_session import DesignSession
from physical_agent.hardware.document import load_document
from physical_agent.hardware.editor import EditSession


def test_scene_sha256_ignores_display_mesh(tmp_path: Path) -> None:
    session = DesignSession(
        session_id="brep-hash",
        workspace=tmp_path,
        editor=EditSession(),
    )
    session.editor.add("tslot_extrusion", {"length_m": 0.2}, position_m=(0, 0, 0.1))
    before = session.scene_sha256()
    part = session.editor.assembly.instances[0].part
    assert part.display_mesh is not None or part.parameters.get("display_geometry") in {
        "brep", "primitives"
    }
    # Strip the display mesh: digest must stay put.
    part.display_mesh = None
    part.parameters["display_geometry"] = "primitives"
    assert session.scene_sha256() == before


def test_axis_builders_attach_display_when_kernel_available() -> None:
    parts = [
        linear_rail(0.2, "MGN12"),
        linear_carriage("MGN12"),
        ball_screw(0.25, "SFU1204"),
        ball_screw_nut("SFU1204"),
        stepper_motor("NEMA17", 0.048),
        flexible_coupling(0.005, 0.008),
        tslot_extrusion(0.3, "2020"),
        ball_bearing("608-2RS"),
        linear_shaft(0.2, 0.008),
        linear_bushing("LM8UU"),
        shaft_support(0.008),
        idler_pulley(0.003, toothed=False),
        corner_bracket(0.020),
        socket_head_screw("M5", 0.012),
        hex_nut("M5"),
        tee_nut("M5", "2020"),
        washer("M5"),
        nyloc_nut("M5"),
        heat_set_insert("M3"),
    ]
    with_brep = [
        part for part in parts
        if part.parameters.get("display_geometry") == "brep"
        and part.display_mesh is not None
        and part.display_mesh.triangles
    ]
    # CadQuery is installed in this environment; every builder above should
    # land a BREP display. If the kernel is absent the catalogue still returns
    # parts — that path is covered elsewhere.
    assert len(with_brep) == len(parts)
    for part in parts:
        # Collision digests stay on solids even with a BREP attached.
        assert part.collision_mesh().triangles
        assert part.mesh().triangle_count >= part.collision_mesh().triangle_count


def test_stepper_scene_keeps_multi_material_colours() -> None:
    session = EditSession()
    session.add(
        "stepper_motor",
        {"frame": "NEMA17", "body_length_m": 0.048},
        position_m=(0.0, 0.0, 0.05),
    )
    scene = session.scene()
    colors = {solid["color_hex"] for solid in scene["instances"][0]["solids"]}
    assert len(colors) >= 3
    assert scene["instances"][0]["display_source"] == "display_mesh"


def test_buyable_kit_rehydrates_brep_without_flag() -> None:
    doc = load_document(Path("designs/buyable_axis_kit.json"))
    restored = [
        inst
        for inst in doc.assembly.instances
        if inst.part.display_mesh is not None and inst.part.display_mesh.triangles
    ]
    # Kit parts with known modelled builders should reopen as BREP even when
    # the saved JSON omitted display_geometry.
    assert len(restored) >= 5
    tee = next(inst for inst in doc.assembly.instances if "tee_nut" in inst.part.id)
    assert tee.part.display_mesh is not None
    assert tee.part.parameters.get("display_geometry") == "brep"
    stepper = next(
        inst for inst in doc.assembly.instances if "stepper" in inst.part.id
    )
    assert stepper.part.display_mesh is not None
    assert stepper.part.parameters.get("display_geometry") == "brep"


def test_stepper_frame_designation_survives_spec_dims() -> None:
    part = stepper_motor("NEMA17", 0.048)
    assert part.parameters["frame"] == "NEMA17"
    assert part.parameters["frame_size_m"] == 0.0423
