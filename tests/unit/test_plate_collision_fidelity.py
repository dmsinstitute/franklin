"""Custom plates collide as sketch convex boxes (holes stay open)."""

from __future__ import annotations

import pytest

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart, Port
from physical_agent.hardware.mjcf import check_assembly_collisions
from physical_agent.hardware.plates import build_custom_plate
from physical_agent.hardware.solids import Solid, Transform


def _shaft(diameter_m: float = 0.005, length_m: float = 0.04) -> CatalogPart:
    return CatalogPart(
        id="test_shaft",
        name="test shaft",
        category="linear_motion",
        standard="test",
        material="steel",
        solids=[
            Solid(
                shape="cylinder",
                radius_m=0.5 * diameter_m,
                height_m=length_m,
                color_hex="#888888",
                material="steel",
            )
        ],
        ports=[Port(id="axis", kind="shaft")],
        parameters={"diameter_m": diameter_m, "length_m": length_m},
    )


def test_custom_plate_uses_convex_box_collision() -> None:
    plate = build_custom_plate(
        {
            "width_m": 0.08,
            "depth_m": 0.08,
            "thickness_m": 0.006,
            "pattern": "nema",
            "nema_frame": "NEMA17",
            "fastener": "M3",
        }
    )
    assert plate.parameters.get("collision_kind") == "convex_boxes"
    assert plate.parameters.get("collision_status") == "decomposed"
    assert len(plate.solids) >= 1
    assert "outer plate box" not in str(plate.parameters.get("collision_note") or "")


def test_shaft_through_plate_hole_clears_under_decomposed_collision() -> None:
    pytest.importorskip("mujoco")
    plate = build_custom_plate(
        {
            "width_m": 0.1,
            "depth_m": 0.1,
            "thickness_m": 0.01,
            "pattern": "grid",
            "rows": 1,
            "cols": 1,
            "margin_m": 0.01,
            "fastener": "M8",
            "part_id": "hole_plate",
        }
    )
    assert plate.parameters.get("collision_kind") == "convex_boxes"
    holes = plate.parameters.get("holes") or []
    assert holes
    hole = holes[0]
    diameter = float(hole["diameter_m"])
    shaft = _shaft(diameter_m=diameter * 0.35, length_m=0.05)
    through = Assembly(id="plate_shaft_clear", name="clear")
    through.add("plate", plate, world_transform=Transform())
    through.add(
        "shaft",
        shaft,
        world_transform=Transform(
            position_m=(float(hole["x_m"]), float(hole["y_m"]), 0.0)
        ),
    )
    clear = check_assembly_collisions(through)
    assert clear.collision_free is True
    assert clear.contact_count == 0

    fouling = Assembly(id="plate_shaft_foul", name="foul")
    fouling.add("plate", plate, world_transform=Transform())
    fouling.add(
        "shaft",
        shaft,
        world_transform=Transform(position_m=(0.035, 0.035, 0.0)),
    )
    foul = check_assembly_collisions(fouling)
    assert foul.collision_free is False
    assert foul.contact_count > 0
