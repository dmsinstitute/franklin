"""Parametric custom plates with real hole patterns.

Catalogue panels are blank sheets. A physical IDE also needs plates you
specify yourself: width, depth, thickness, fastener size, and a hole layout
(grid, bolt circle, NEMA pattern, or an explicit list).

Geometry is additive for MuJoCo (plate solid + hole ports). When CadQuery is
available, a B-rep with true cylindrical cuts is tessellated into
``display_mesh`` so the Studio shows actual openings rather than a solid slab.
Collision remains the plate AABB — holes are not subtracted from the MuJoCo
geom, and that limitation is recorded on the part.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .catalogue import CATALOGUE, CatalogPart, Port
from .solids import Mesh, Solid, Transform

ALUMINIUM = "#AEB6BF"
STEEL = "#8A939E"
WOOD = "#C4A574"

PatternKind = Literal["grid", "bolt_circle", "nema", "corners", "custom"]

#: ISO coarse clearance diameters for through-holes (m), approximate medium fit.
CLEARANCE_M: dict[str, float] = {
    "M2": 0.0024,
    "M2.5": 0.0029,
    "M3": 0.0034,
    "M4": 0.0045,
    "M5": 0.0055,
    "M6": 0.0066,
    "M8": 0.0090,
    "M10": 0.0110,
}

NEMA_HOLE_SPACING_M: dict[str, float] = {
    "NEMA11": 0.023,
    "NEMA14": 0.026,
    "NEMA17": 0.031,
    "NEMA23": 0.04714,
    "NEMA34": 0.0696,
}


class HoleSpec(BaseModel):
    """One through-hole in the plate's local frame (origin at plate centre)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    x_m: float
    y_m: float
    diameter_m: float
    designation: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class PlateSpec(BaseModel):
    """Authoring parameters for a custom plate."""

    model_config = ConfigDict(extra="forbid")

    width_m: float
    depth_m: float
    thickness_m: float = 0.006
    material: str = "6061-T6 aluminium"
    fastener: str = "M5"
    pattern: PatternKind = "grid"
    rows: int = 2
    cols: int = 2
    pitch_x_m: float | None = None
    pitch_y_m: float | None = None
    margin_m: float = 0.010
    bolt_circle_diameter_m: float | None = None
    bolt_circle_count: int = 4
    nema_frame: str = "NEMA17"
    custom_holes: list[HoleSpec] = Field(default_factory=list)
    slot_count: int = 0
    slot_length_m: float = 0.020
    slot_width_m: float = 0.0055
    part_id: str | None = None

    @gated("physical_agent.hardware.plates.PlateSpec.validate_geometry")
    def validate_geometry(self) -> None:
        if self.width_m <= 0 or self.depth_m <= 0 or self.thickness_m <= 0:
            raise ValueError("plate dimensions must be positive")
        if self.fastener not in CLEARANCE_M:
            raise ValueError(
                f"unknown fastener {self.fastener!r}; expected {sorted(CLEARANCE_M)}"
            )
        if self.pattern == "nema" and self.nema_frame not in NEMA_HOLE_SPACING_M:
            raise ValueError(
                f"unknown NEMA frame {self.nema_frame!r}; "
                f"expected {sorted(NEMA_HOLE_SPACING_M)}"
            )
        if self.rows < 1 or self.cols < 1:
            raise ValueError("grid rows/cols must be >= 1")
        if self.bolt_circle_count < 2:
            raise ValueError("bolt circle needs at least 2 holes")
        if self.slot_count < 0:
            raise ValueError("slot_count must be >= 0")
        if self.margin_m < 0:
            raise ValueError("margin_m must be >= 0")


def clearance_diameter(fastener: str) -> float:
    if fastener not in CLEARANCE_M:
        raise ValueError(f"unknown fastener {fastener!r}")
    return CLEARANCE_M[fastener]


def _grid_holes(spec: PlateSpec) -> list[HoleSpec]:
    diameter = clearance_diameter(spec.fastener)
    usable_x = spec.width_m - 2.0 * spec.margin_m
    usable_y = spec.depth_m - 2.0 * spec.margin_m
    if usable_x <= 0 or usable_y <= 0:
        raise ValueError("margin leaves no room for a hole grid")
    pitch_x = (
        float(spec.pitch_x_m)
        if spec.pitch_x_m is not None
        else (usable_x / (spec.cols - 1) if spec.cols > 1 else 0.0)
    )
    pitch_y = (
        float(spec.pitch_y_m)
        if spec.pitch_y_m is not None
        else (usable_y / (spec.rows - 1) if spec.rows > 1 else 0.0)
    )
    if spec.cols > 1 and pitch_x * (spec.cols - 1) > usable_x + 1e-9:
        raise ValueError("pitch_x_m does not fit inside the plate margins")
    if spec.rows > 1 and pitch_y * (spec.rows - 1) > usable_y + 1e-9:
        raise ValueError("pitch_y_m does not fit inside the plate margins")

    origin_x = -0.5 * pitch_x * (spec.cols - 1)
    origin_y = -0.5 * pitch_y * (spec.rows - 1)
    holes: list[HoleSpec] = []
    index = 1
    for row in range(spec.rows):
        for col in range(spec.cols):
            holes.append(
                HoleSpec(
                    id=f"h{index}",
                    x_m=origin_x + col * pitch_x,
                    y_m=origin_y + row * pitch_y,
                    diameter_m=diameter,
                    designation=spec.fastener,
                )
            )
            index += 1
    return holes


def _corner_holes(spec: PlateSpec) -> list[HoleSpec]:
    diameter = clearance_diameter(spec.fastener)
    hx = 0.5 * spec.width_m - spec.margin_m
    hy = 0.5 * spec.depth_m - spec.margin_m
    if hx <= 0 or hy <= 0:
        raise ValueError("margin leaves no room for corner holes")
    corners = [(-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)]
    return [
        HoleSpec(
            id=f"corner_{index}",
            x_m=x,
            y_m=y,
            diameter_m=diameter,
            designation=spec.fastener,
        )
        for index, (x, y) in enumerate(corners, start=1)
    ]


def _bolt_circle_holes(spec: PlateSpec) -> list[HoleSpec]:
    diameter = clearance_diameter(spec.fastener)
    circle = spec.bolt_circle_diameter_m
    if circle is None:
        circle = min(spec.width_m, spec.depth_m) - 2.0 * spec.margin_m
    if circle <= 0:
        raise ValueError("bolt circle diameter must be positive")
    if circle + spec.margin_m > min(spec.width_m, spec.depth_m) + 1e-9:
        raise ValueError("bolt circle does not fit inside the plate")
    radius = 0.5 * circle
    holes: list[HoleSpec] = []
    for index in range(spec.bolt_circle_count):
        angle = 2.0 * math.pi * index / spec.bolt_circle_count
        holes.append(
            HoleSpec(
                id=f"bc{index + 1}",
                x_m=radius * math.cos(angle),
                y_m=radius * math.sin(angle),
                diameter_m=diameter,
                designation=spec.fastener,
            )
        )
    return holes


def _nema_holes(spec: PlateSpec) -> list[HoleSpec]:
    spacing = NEMA_HOLE_SPACING_M[spec.nema_frame]
    half = 0.5 * spacing
    if spacing + 2.0 * spec.margin_m > min(spec.width_m, spec.depth_m) + 1e-9:
        raise ValueError(
            f"{spec.nema_frame} hole spacing does not fit this plate"
        )
    diameter = clearance_diameter(spec.fastener)
    corners = [(-half, -half), (half, -half), (half, half), (-half, half)]
    return [
        HoleSpec(
            id=f"nema_{index}",
            x_m=x,
            y_m=y,
            diameter_m=diameter,
            designation=spec.fastener,
        )
        for index, (x, y) in enumerate(corners, start=1)
    ]


@gated("physical_agent.hardware.plates.resolve_holes")
def resolve_holes(spec: PlateSpec) -> list[HoleSpec]:
    """Compute the hole list for a plate specification."""

    spec.validate_geometry()
    if spec.pattern == "grid":
        holes = _grid_holes(spec)
    elif spec.pattern == "corners":
        holes = _corner_holes(spec)
    elif spec.pattern == "bolt_circle":
        holes = _bolt_circle_holes(spec)
    elif spec.pattern == "nema":
        holes = _nema_holes(spec)
    elif spec.pattern == "custom":
        if not spec.custom_holes:
            raise ValueError("custom pattern requires custom_holes")
        holes = list(spec.custom_holes)
    else:  # pragma: no cover
        raise ValueError(f"unknown pattern {spec.pattern!r}")

    half_w, half_d = 0.5 * spec.width_m, 0.5 * spec.depth_m
    for hole in holes:
        if abs(hole.x_m) + 0.5 * hole.diameter_m > half_w + 1e-9:
            raise ValueError(f"hole {hole.id!r} exits the plate in X")
        if abs(hole.y_m) + 0.5 * hole.diameter_m > half_d + 1e-9:
            raise ValueError(f"hole {hole.id!r} exits the plate in Y")
        if hole.diameter_m <= 0:
            raise ValueError(f"hole {hole.id!r} needs a positive diameter")
    return holes


def _slot_solids(spec: PlateSpec) -> list[Solid]:
    """Visual slots as recessed boxes (additive display, not CSG)."""

    if spec.slot_count <= 0:
        return []
    solids: list[Solid] = []
    usable = spec.width_m - 2.0 * spec.margin_m
    if usable <= 0:
        return []
    spacing = usable / (spec.slot_count + 1)
    z = 0.5 * spec.thickness_m - 0.0005
    for index in range(spec.slot_count):
        x = -0.5 * spec.width_m + spec.margin_m + spacing * (index + 1)
        solids.append(
            Solid(
                shape="box",
                size_m=(spec.slot_width_m, spec.slot_length_m, 0.001),
                transform=Transform(position_m=(x, 0.0, z)),
                color_hex="#2A323C",
                material=spec.material,
            )
        )
    return solids


def _color_for(material: str) -> str:
    lowered = material.lower()
    if "steel" in lowered:
        return STEEL
    if "ply" in lowered or "mdf" in lowered or "wood" in lowered:
        return WOOD
    return ALUMINIUM


def _tessellate_plate_with_holes(
    spec: PlateSpec, holes: list[HoleSpec]
) -> Mesh | None:
    """Optional CadQuery B-rep with true holes → SI display mesh."""

    try:
        from physical_agent.adapters.cad import CadQueryAdapter

        adapter = CadQueryAdapter()
        if not adapter.is_available():
            return None
        cq = adapter._load()
    except Exception:
        return None

    try:
        w, d, t = spec.width_m * 1000, spec.depth_m * 1000, spec.thickness_m * 1000
        model = cq.Workplane("XY").box(w, d, t, centered=True)
        for hole in holes:
            model = (
                model.faces(">Z")
                .workplane(centerOption="CenterOfMass")
                .center(hole.x_m * 1000, hole.y_m * 1000)
                .hole(hole.diameter_m * 1000)
            )
        shape = model.val()
        from physical_agent.adapters.cad import _tessellate_shape_si

        vertices, triangles = _tessellate_shape_si(shape)
        from physical_agent.hardware.cad_import import crease_split_mesh

        verts = [tuple(float(v) for v in row) for row in vertices]
        tris = [(int(a), int(b), int(c)) for a, b, c in triangles]
        return crease_split_mesh(verts, tris)
    except Exception:
        return None


@gated("plates.build_custom_plate")
def build_custom_plate(spec: PlateSpec | dict[str, Any]) -> CatalogPart:
    """Build a catalogue part from a plate specification."""

    if isinstance(spec, dict):
        # Drop empty strings from the editor palette.
        cleaned = {
            key: value
            for key, value in spec.items()
            if value not in (None, "")
        }
        # Coerce numeric fields that arrive as strings from JSON.
        for key in (
            "width_m",
            "depth_m",
            "thickness_m",
            "pitch_x_m",
            "pitch_y_m",
            "margin_m",
            "bolt_circle_diameter_m",
            "slot_length_m",
            "slot_width_m",
        ):
            if key in cleaned and cleaned[key] is not None:
                cleaned[key] = float(cleaned[key])
        for key in ("rows", "cols", "bolt_circle_count", "slot_count"):
            if key in cleaned and cleaned[key] is not None:
                cleaned[key] = int(cleaned[key])
        spec = PlateSpec.model_validate(cleaned)

    holes = resolve_holes(spec)
    color = _color_for(spec.material)
    # Collision: sketch convex boxes so clearance holes stay open in MuJoCo
    # (M-GEOM pattern). Display mesh keeps boolean holes separately.
    from .collision import decompose_sketch
    from .sketch import Sketch, circle, rectangle

    outer = rectangle(spec.width_m, spec.depth_m)
    inners = [
        circle(0.5 * hole.diameter_m, centre=(hole.x_m, hole.y_m)) for hole in holes
    ]
    plate_sketch = Sketch(id="custom_plate", outer=outer, inner=inners)
    try:
        solids, decomp = decompose_sketch(
            plate_sketch,
            spec.thickness_m,
            material=spec.material,
            colour_hex=color,
        )
        collision_kind = "convex_boxes"
        collision_status = "decomposed"
        collision_note = decomp.detail
    except Exception as exc:
        solids = [
            Solid(
                shape="box",
                size_m=(spec.width_m, spec.depth_m, spec.thickness_m),
                color_hex=color,
                material=spec.material,
            )
        ]
        collision_kind = "aabb"
        collision_status = "estimated"
        collision_note = f"plate decomposition failed ({exc}); outer AABB only"
        decomp = None

    ports: list[Port] = [
        Port(
            id="top",
            kind="face",
            transform=Transform(position_m=(0.0, 0.0, 0.5 * spec.thickness_m)),
            designation="plate top",
        ),
        Port(
            id="bottom",
            kind="face",
            transform=Transform(
                position_m=(0.0, 0.0, -0.5 * spec.thickness_m),
                rotation_euler_xyz_rad=(math.pi, 0.0, 0.0),
            ),
            designation="plate bottom",
        ),
    ]
    for hole in holes:
        ports.append(
            Port(
                id=hole.id,
                kind="clearance_hole",
                transform=Transform(
                    position_m=(hole.x_m, hole.y_m, 0.5 * spec.thickness_m)
                ),
                designation=hole.designation or spec.fastener,
                parameters={"diameter_m": hole.diameter_m},
            )
        )

    display = _tessellate_plate_with_holes(spec, holes)
    part_id = spec.part_id or (
        f"plate_{int(round(spec.width_m * 1000))}x"
        f"{int(round(spec.depth_m * 1000))}_{spec.pattern}_"
        f"{len(holes)}h"
    )
    fingerprint = hashlib.sha256(
        f"{spec.model_dump_json()}:{[(h.id, h.x_m, h.y_m, h.diameter_m) for h in holes]}".encode()
    ).hexdigest()

    return CatalogPart(
        id=part_id,
        name=(
            f"Custom plate {spec.width_m * 1000:.0f}×{spec.depth_m * 1000:.0f}×"
            f"{spec.thickness_m * 1000:.1f} mm, {spec.pattern}, {len(holes)} holes"
        ),
        category="panel",
        standard="custom_plate",
        material=spec.material,
        solids=solids,
        ports=ports,
        display_mesh=display,
        parameters={
            "width_m": spec.width_m,
            "depth_m": spec.depth_m,
            "thickness_m": spec.thickness_m,
            "pattern": spec.pattern,
            "fastener": spec.fastener,
            "hole_count": len(holes),
            "holes": [hole.as_dict() for hole in holes],
            "slot_count": spec.slot_count,
            "spec_sha256": fingerprint,
            "display_status": "tessellated" if display is not None else "additive",
            "display_triangle_count": (
                display.triangle_count if display is not None else 0
            ),
            "collision_status": collision_status,
            "collision_kind": collision_kind,
            "collision_note": collision_note,
            "collision_box_count": len(solids),
            "boolean_holes": display is not None,
        },
    )


def custom_plate(
    width_m: float = 0.100,
    depth_m: float = 0.080,
    thickness_m: float = 0.006,
    *,
    material: str = "6061-T6 aluminium",
    fastener: str = "M5",
    pattern: PatternKind = "grid",
    rows: int = 2,
    cols: int = 2,
    pitch_x_m: float | None = None,
    pitch_y_m: float | None = None,
    margin_m: float = 0.010,
    bolt_circle_diameter_m: float | None = None,
    bolt_circle_count: int = 4,
    nema_frame: str = "NEMA17",
    slot_count: int = 0,
    slot_length_m: float = 0.020,
    slot_width_m: float = 0.0055,
    part_id: str | None = None,
) -> CatalogPart:
    """Catalogue-facing builder for a parametric custom plate."""

    return build_custom_plate(
        PlateSpec(
            width_m=width_m,
            depth_m=depth_m,
            thickness_m=thickness_m,
            material=material,
            fastener=fastener,
            pattern=pattern,
            rows=rows,
            cols=cols,
            pitch_x_m=pitch_x_m,
            pitch_y_m=pitch_y_m,
            margin_m=margin_m,
            bolt_circle_diameter_m=bolt_circle_diameter_m,
            bolt_circle_count=bolt_circle_count,
            nema_frame=nema_frame,
            slot_count=slot_count,
            slot_length_m=slot_length_m,
            slot_width_m=slot_width_m,
            part_id=part_id,
        )
    )


def register_plate_builders() -> None:
    """Install custom plate builders into the live catalogue registry."""

    CATALOGUE["custom_plate"] = custom_plate


# Register on import so the palette and ``build()`` see the plate.
register_plate_builders()


__all__ = [
    "CLEARANCE_M",
    "NEMA_HOLE_SPACING_M",
    "HoleSpec",
    "PatternKind",
    "PlateSpec",
    "build_custom_plate",
    "clearance_diameter",
    "custom_plate",
    "register_plate_builders",
    "resolve_holes",
]
