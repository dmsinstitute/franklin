"""Geometry generated from dimensions, by shape family.

The catalogue used to be sixty-odd hand-written builders, one per part. That is
the wrong shape for the problem twice over: adding a part meant writing code,
and every builder was a fresh opportunity to draw a bearing that did not match
the bearing next to it. Worse, it meant the dimensions -- which were already
sitting in tables -- were being retyped into geometry by hand.

A catalogue is not sixty shapes. It is about eight, parameterised. A deep-groove
bearing, a linear bushing, a ball-screw nut and a shaft collar are all *a ring
with a bore*; a washer and a spacer are the same ring with different numbers. A
stepper, a driver and a power supply are all *a box with mounting features*. So
the code here is one generator per shape family, and a part is a row of
dimensions naming which family it belongs to.

That inverts the cost. Adding a bearing size becomes adding its bore, outside
diameter and width -- the three numbers a supplier's dimension table already
prints -- and the geometry follows. Nothing is drawn twice, so nothing can
disagree with itself, and a fix to the ring generator fixes every ring.

Each generator returns a ``PartDesign``: a feature tree, not a mesh. The kernel
turns that into real geometry with real holes, and ``brep_cache`` makes it cheap
enough to do for a whole palette. Where no kernel is available the caller keeps
its primitive solids, so the catalogue still works -- it just looks blockier.

The dimension keys are deliberately the ones engineering drawings use: ``bore``,
``outer``, ``width``, ``across_flats``. A generator that invented its own names
would put a translation layer between the supplier's table and the model, and
that layer is exactly where transcription errors live.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from .features import Feature, PartDesign
from .profiles import (
    channel_loop,
    gt2_pulley_loop,
    hexagon_loop,
    i_beam_loop,
    involute_gear_loop,
    knurl_ring_loop,
    sprocket_loop,
    tslot_section,
)
from .sketch import Loop, Sketch, circle, polygon, rounded_rectangle


class ArchetypeError(ValueError):
    """A spec that names dimensions its shape family cannot use."""


def _need(dimensions: dict[str, Any], *names: str) -> tuple[Any, ...]:
    missing = [name for name in names if dimensions.get(name) is None]
    if missing:
        raise ArchetypeError(
            f"missing required dimension(s) {missing}; got {sorted(dimensions)}"
        )
    return tuple(dimensions[name] for name in names)


def _slot(length: float, width: float, centre: tuple[float, float]) -> Loop:
    """An obround slot -- the shape a bolt actually slides along."""

    half = max(length - width, 0.0) / 2.0
    radius = width / 2.0
    points: list[tuple[float, float]] = []
    for index in range(13):
        angle = -math.pi / 2.0 + math.pi * index / 12.0
        points.append((centre[0] + half + radius * math.cos(angle),
                       centre[1] + radius * math.sin(angle)))
    for index in range(13):
        angle = math.pi / 2.0 + math.pi * index / 12.0
        points.append((centre[0] - half + radius * math.cos(angle),
                       centre[1] + radius * math.sin(angle)))
    return polygon(points)


def _holes(entries: list[Any], default_diameter: float = 0.0) -> list[dict[str, Any]]:
    """Normalise hole entries: ``[x, y]`` pairs or full dicts, either way."""

    out: list[dict[str, Any]] = []
    for entry in entries:
        if isinstance(entry, dict):
            diameter = float(entry.get("diameter", entry.get("diameter_m", default_diameter)))
            x = float(entry.get("x", entry.get("x_m", 0.0)))
            y = float(entry.get("y", entry.get("y_m", 0.0)))
        else:
            x, y = (float(value) for value in entry[:2])
            diameter = float(entry[2]) if len(entry) > 2 else default_diameter
        if diameter <= 0:
            raise ArchetypeError(f"hole at ({x}, {y}) has no diameter")
        out.append({
            "diameter_m": diameter, "x_m": x, "y_m": y,
            "designation": f"{diameter * 1000:.1f} mm",
        })
    return out


def _edge_break(dimensions: dict[str, Any], default: float = 0.0) -> list[Feature]:
    size = float(dimensions.get("chamfer", default) or 0.0)
    if size <= 0:
        return []
    return [Feature(id="break_edges", kind="chamfer", radius_m=size)]


# ------------------------------------------------------------------ #
# Shape families
# ------------------------------------------------------------------ #


def bored_disc(dimensions: dict[str, Any]) -> list[Sketch | Feature]:
    """A ring: washers, spacers, plain bushings, collars, bearing races.

    ``outer``, ``bore``, ``width``. Optionally ``flange_outer`` and
    ``flange_width`` for a shouldered bushing, and ``knurl`` for an insert.
    """

    outer, bore, width = _need(dimensions, "outer", "bore", "width")
    outer, bore, width = float(outer), float(bore), float(width)
    if bore >= outer:
        raise ArchetypeError(
            f"a {bore * 1000:.1f} mm bore does not fit inside a "
            f"{outer * 1000:.1f} mm outside diameter"
        )

    if dimensions.get("knurl"):
        outline = knurl_ring_loop(outer / 2.0, depth_m=outer * 0.02)
    else:
        outline = circle(outer / 2.0)

    # The bore is drilled once, after the outside is turned -- which is both
    # how the part is made and the only way the boolean survives. Giving every
    # pad its own bore leaves two pads sharing an exactly coincident
    # cylindrical face, and OpenCascade unions that into a shell it then
    # tessellates to nothing: a part that vanishes rather than one that errors.
    sketches: list[Sketch] = [
        Sketch(id="ring", offset_m=-width / 2.0, outer=outline)
    ]
    features: list[Feature] = [
        Feature(id="pad", kind="pad", sketch="ring", depth_m=width)
    ]

    flange_outer = float(dimensions.get("flange_outer", 0.0) or 0.0)
    flange_width = float(dimensions.get("flange_width", 0.0) or 0.0)
    if flange_outer > outer and flange_width > 0:
        sketches.append(
            Sketch(id="flange", offset_m=-width / 2.0,
                   outer=circle(flange_outer / 2.0))
        )
        features.append(
            Feature(id="shoulder", kind="pad", sketch="flange",
                    depth_m=flange_width)
        )

    if bore > 0:
        features.append(
            Feature(id="bore", kind="hole",
                    holes=[{"diameter_m": bore, "x_m": 0.0, "y_m": 0.0,
                            "designation": f"{bore * 1000:g} mm"}])
        )

    return [*sketches, *features, *_edge_break(dimensions, outer * 0.012)]


def grooved_ring(dimensions: dict[str, Any]) -> list[Sketch | Feature]:
    """A rolling bearing: two races with the seal groove between them.

    A bearing is not a solid annulus -- the visible thing that makes it read as
    a bearing is the step between the outer race, the shield, and the inner
    race. ``outer``, ``bore``, ``width``.
    """

    outer, bore, width = (float(value) for value in _need(dimensions, "outer", "bore", "width"))
    if bore >= outer:
        raise ArchetypeError(
            f"bore {bore * 1000:.1f} mm exceeds outside diameter {outer * 1000:.1f} mm"
        )

    # Race land proportions follow the usual deep-groove split: roughly a
    # quarter of the radial section to each race, the balls between.
    section = (outer - bore) / 2.0
    outer_race = outer / 2.0 - section * 0.30
    inner_race = bore / 2.0 + section * 0.30
    shield_inset = width * 0.12

    return [
        Sketch(id="outer_race", offset_m=-width / 2.0,
               outer=circle(outer / 2.0), inner=[circle(outer_race)]),
        Sketch(id="inner_race", offset_m=-width / 2.0,
               outer=circle(inner_race), inner=[circle(bore / 2.0)]),
        Sketch(id="shield", offset_m=-width / 2.0 + shield_inset,
               outer=circle(outer_race), inner=[circle(inner_race)]),
        Feature(id="outer", kind="pad", sketch="outer_race", depth_m=width),
        Feature(id="inner", kind="pad", sketch="inner_race", depth_m=width),
        Feature(id="seal", kind="pad", sketch="shield",
                depth_m=width - 2.0 * shield_inset),
    ]


def toothed_wheel(dimensions: dict[str, Any]) -> list[Sketch | Feature]:
    """Anything with teeth: spur gears, timing pulleys, chain sprockets.

    ``tooth_form`` picks the profile -- ``involute`` needs ``module`` and
    ``teeth``, ``gt2`` needs ``teeth``, ``sprocket`` needs ``pitch``, ``teeth``
    and ``roller``. All of them take ``bore``, ``face``, and optionally a hub
    and flanges.
    """

    form = str(dimensions.get("tooth_form", "involute"))
    bore, face = (float(value) for value in _need(dimensions, "bore", "face"))
    teeth = int(_need(dimensions, "teeth")[0])

    if form == "involute":
        outline = involute_gear_loop(float(_need(dimensions, "module")[0]), teeth)
    elif form == "gt2":
        outline = gt2_pulley_loop(teeth)
    elif form == "sprocket":
        pitch, roller = (float(value) for value in _need(dimensions, "pitch", "roller"))
        outline = sprocket_loop(pitch, teeth, roller)
    else:
        raise ArchetypeError(
            f"unknown tooth form {form!r}; expected involute, gt2 or sprocket"
        )

    flange_outer = float(dimensions.get("flange_outer", 0.0) or 0.0)
    flange_width = float(dimensions.get("flange_width", 0.0) or 0.0)
    flanged = flange_outer > 0 and flange_width > 0

    base = -face / 2.0
    sketches: list[Sketch] = []
    features: list[Feature] = []
    if flanged:
        # Belt pulley: the teeth sit between two retaining flanges.
        sketches.append(Sketch(id="lower", offset_m=base - flange_width,
                               outer=circle(flange_outer / 2.0)))
        features.append(Feature(id="lower_flange", kind="pad", sketch="lower",
                                depth_m=flange_width))
        sketches.append(Sketch(id="upper", offset_m=base + face,
                               outer=circle(flange_outer / 2.0)))
        features.append(Feature(id="upper_flange", kind="pad", sketch="upper",
                                depth_m=flange_width))

    sketches.append(Sketch(id="teeth", offset_m=base, outer=outline))
    features.append(Feature(id="rim", kind="pad", sketch="teeth", depth_m=face))

    hub_outer = float(dimensions.get("hub_outer", 0.0) or 0.0)
    hub_length = float(dimensions.get("hub_length", 0.0) or 0.0)
    if hub_outer > bore and hub_length > 0:
        sketches.append(Sketch(id="hub", offset_m=base,
                               outer=circle(hub_outer / 2.0)))
        features.append(Feature(id="boss", kind="pad", sketch="hub",
                                depth_m=hub_length))

    # Bored last, through everything -- see ``bored_disc`` for why sharing a
    # bore between stacked pads breaks the union.
    if bore > 0:
        features.append(
            Feature(id="bore", kind="hole",
                    holes=[{"diameter_m": bore, "x_m": 0.0, "y_m": 0.0,
                            "designation": f"{bore * 1000:g} mm"}])
        )

    return [*sketches, *features]


def extruded_profile(dimensions: dict[str, Any]) -> list[Sketch | Feature]:
    """A constant section run to length: extrusion, tube, angle, rail.

    ``section`` picks the cross-section; ``length`` runs it. The section is the
    part -- everything else about an extrusion is just how much you cut off.
    """

    section = str(dimensions.get("section", "tslot"))
    length = float(_need(dimensions, "length")[0])

    if section == "tslot":
        size, slot, bore = (
            float(value) for value in _need(dimensions, "size", "slot", "bore")
        )
        sketch = tslot_section(
            size, slot, bore, wall_m=float(dimensions.get("wall", 0.002))
        )
        outer, inner = sketch.outer, sketch.inner
    elif section == "round_tube":
        outer_d, wall = (float(value) for value in _need(dimensions, "outer", "wall"))
        outer = circle(outer_d / 2.0)
        inner = [circle(max(outer_d / 2.0 - wall, 1e-6))]
    elif section == "square_tube":
        size, wall = (float(value) for value in _need(dimensions, "size", "wall"))
        radius = float(dimensions.get("corner", size * 0.12))
        outer = rounded_rectangle(size, size, radius)
        inner = [rounded_rectangle(size - 2 * wall, size - 2 * wall,
                                   max(radius - wall, size * 0.02))]
    elif section == "angle":
        leg, wall = (float(value) for value in _need(dimensions, "leg", "wall"))
        outer = polygon([(0.0, 0.0), (leg, 0.0), (leg, wall),
                         (wall, wall), (wall, leg), (0.0, leg)])
        inner = []
    elif section == "rectangle":
        width, height = (float(value) for value in _need(dimensions, "width", "height"))
        outer = rounded_rectangle(width, height,
                                  float(dimensions.get("corner", 0.0)) or min(width, height) * 0.06)
        inner = []
    elif section == "channel":
        width, depth, wall = (
            float(value) for value in _need(dimensions, "width", "depth", "wall")
        )
        outer = channel_loop(width, depth, wall)
        inner = []
    elif section == "i_beam":
        width, height, web, flange = (
            float(value) for value in _need(dimensions, "width", "height", "web", "flange")
        )
        outer = i_beam_loop(width, height, web, flange)
        inner = []
    else:
        raise ArchetypeError(f"unknown section {section!r}")

    return [
        Sketch(id="section", offset_m=-length / 2.0, outer=outer, inner=inner),
        Feature(id="run", kind="pad", sketch="section", depth_m=length),
    ]


def bored_plate(dimensions: dict[str, Any]) -> list[Sketch | Feature]:
    """A plate with the features that make it a *particular* plate.

    ``width``, ``depth``, ``thickness``, plus any of ``holes``, ``slots``,
    ``bore``, ``outline``. The hole pattern is what says which motor or board
    the plate fits, so a plate archetype that could not place one would be
    missing the only thing that distinguishes plates from each other.
    """

    width, depth, thickness = (
        float(value) for value in _need(dimensions, "width", "depth", "thickness")
    )

    explicit = dimensions.get("outline")
    if explicit:
        outer = polygon([(float(x), float(y)) for x, y in explicit])
    else:
        radius = float(dimensions.get("corner", 0.0)) or min(width, depth) * 0.06
        outer = rounded_rectangle(width, depth, radius)

    inner: list[Loop] = []
    bore = float(dimensions.get("bore", 0.0) or 0.0)
    if bore > 0:
        inner.append(circle(bore / 2.0))
    for entry in dimensions.get("slots", []) or []:
        inner.append(
            _slot(float(entry["length"]), float(entry["width"]),
                  (float(entry.get("x", 0.0)), float(entry.get("y", 0.0))))
        )

    features: list[Feature] = [
        Feature(id="pad", kind="pad", sketch="plate", depth_m=thickness)
    ]
    holes = dimensions.get("holes") or []
    if holes:
        features.append(
            Feature(id="holes", kind="hole",
                    holes=_holes(holes, float(dimensions.get("hole_diameter", 0.0) or 0.0)))
        )

    return [
        Sketch(id="plate", offset_m=-thickness / 2.0, outer=outer, inner=inner),
        *features,
        *_edge_break(dimensions),
    ]


def stepped_shaft(dimensions: dict[str, Any]) -> list[Sketch | Feature]:
    """A turned part as a stack of diameters: screws, shafts, standoffs, pins.

    ``steps`` is a list of ``{diameter, length}`` from one end. That is how a
    turned part is actually dimensioned on a drawing, and it covers a socket
    screw (head then shank), a shouldered shaft, and a plain dowel with the
    same code.
    """

    steps = dimensions.get("steps")
    if not steps:
        raise ArchetypeError("a stepped shaft needs at least one step")
    bore = float(dimensions.get("bore", 0.0) or 0.0)
    total = sum(float(step["length"]) for step in steps)

    sketches: list[Sketch] = []
    features: list[Feature] = []
    cursor = -total / 2.0
    for index, step in enumerate(steps):
        diameter = float(step["diameter"])
        length = float(step["length"])
        sides = int(step.get("sides", 0) or 0)
        if sides >= 3:
            outline = hexagon_loop(diameter) if sides == 6 else polygon([
                (diameter / 2.0 * math.cos(2 * math.pi * k / sides),
                 diameter / 2.0 * math.sin(2 * math.pi * k / sides))
                for k in range(sides)
            ])
        else:
            outline = circle(diameter / 2.0)
        sketches.append(
            Sketch(id=f"step{index}", offset_m=cursor, outer=outline,
                   inner=[circle(bore / 2.0)] if bore > 0 else [])
        )
        features.append(
            Feature(id=f"turn{index}", kind="pad", sketch=f"step{index}",
                    depth_m=length)
        )
        cursor += length

    return [*sketches, *features, *_edge_break(dimensions)]


def polygon_prism(dimensions: dict[str, Any]) -> list[Sketch | Feature]:
    """A nut or standoff: ``across_flats``, ``height``, optional ``bore``."""

    across, height = (
        float(value) for value in _need(dimensions, "across_flats", "height")
    )
    bore = float(dimensions.get("bore", 0.0) or 0.0)
    sides = int(dimensions.get("sides", 6))
    if sides == 6:
        outline = hexagon_loop(across)
    else:
        radius = across / 2.0 / math.cos(math.pi / sides)
        outline = polygon([
            (radius * math.cos(math.pi / sides + 2 * math.pi * k / sides),
             radius * math.sin(math.pi / sides + 2 * math.pi * k / sides))
            for k in range(sides)
        ])
    return [
        Sketch(id="body", offset_m=-height / 2.0, outer=outline,
               inner=[circle(bore / 2.0)] if bore > 0 else []),
        Feature(id="pad", kind="pad", sketch="body", depth_m=height),
        *_edge_break(dimensions, across * 0.04),
    ]


def housed_body(dimensions: dict[str, Any]) -> list[Sketch | Feature]:
    """A box with mounting features: drivers, supplies, boards, enclosures.

    ``width``, ``depth``, ``height``, plus ``holes`` on the published pattern.
    A controller board's outline and hole positions *are* its specification --
    that is the whole content of the mechanical drawing.
    """

    width, depth, height = (
        float(value) for value in _need(dimensions, "width", "depth", "height")
    )
    radius = float(dimensions.get("corner", 0.0)) or min(width, depth) * 0.04
    features: list[Feature] = [
        Feature(id="pad", kind="pad", sketch="body", depth_m=height)
    ]
    holes = dimensions.get("holes") or []
    if holes:
        features.append(
            Feature(id="mounting", kind="hole",
                    holes=_holes(holes, float(dimensions.get("hole_diameter", 0.0) or 0.0)))
        )
    return [
        Sketch(id="body", offset_m=-height / 2.0,
               outer=rounded_rectangle(width, depth, radius)),
        *features,
        *_edge_break(dimensions),
    ]


def coil_spring(dimensions: dict[str, Any]) -> list[Sketch | Feature]:
    """A coil spring as a stack of toroidal turns.

    ``wire`` (wire diameter), ``outer`` (outside diameter), ``pitch`` (centre
    to centre distance between adjacent coils), ``coils`` (active coils).
    Each turn is a torus of mean radius ``(outer - wire)/2`` and tube radius
    ``wire/2``, spaced at ``pitch`` along the axis. The centre stays open
    because the turns are tori -- nothing fills it, so no bore cut is needed
    and the mass is wire mass, not solid stock.

    The volume of one toroidal turn is ``2 pi^2 R r^2``; the volume of a helix
    of the same wire is ``pi r^2`` times the helix length, which at a pitch
    close to the wire diameter is the same number to within the small extra
    length the helix path adds. So the mass is honest without a sweep feature,
    which the kernel does not have.

    ``closed_ends`` adds a ground-flat ring at each end, for compression
    springs.
    """

    wire, outer, pitch, coils = (
        float(value) for value in _need(dimensions, "wire", "outer", "pitch", "coils")
    )
    wire, outer, pitch = float(wire), float(outer), float(pitch)
    coils = int(coils)
    if wire <= 0:
        raise ArchetypeError("spring wire diameter must be positive")
    if outer <= 2 * wire:
        raise ArchetypeError(
            f"a {outer * 1000:g} mm OD spring cannot have {wire * 1000:g} mm "
            "wire; the wire alone exceeds the envelope"
        )
    if pitch < wire:
        raise ArchetypeError(
            "spring pitch cannot be less than the wire diameter "
            "(coils would interpenetrate)"
        )
    if coils < 1 or coils > 60:
        raise ArchetypeError(
            f"{coils} coils is outside the practical 1..60 range"
        )

    mean_radius = (outer - wire) / 2.0
    wire_radius = wire / 2.0
    closed = bool(dimensions.get("closed_ends", False))
    end_allowance = 2.0 * wire if closed else 0.0
    total = coils * pitch + end_allowance

    sketches: list[Sketch] = []
    features: list[Feature] = []
    cursor = -total / 2.0 + (wire if closed else 0.0)
    for index in range(coils):
        sid = f"coil{index}"
        sketches.append(
            Sketch(
                id=sid,
                offset_m=cursor,
                # The circle sits at ``mean_radius`` along local X, so its
                # revolution about the local Y axis sweeps a torus of the
                # spring's mean radius. In-plane offset is the torus radius;
                # offset_m is where the turn sits along the axis.
                outer=circle(wire_radius, centre=(mean_radius, 0.0)),
            )
        )
        features.append(
            Feature(id=f"turn{index}", kind="revolve", sketch=sid)
        )
        cursor += pitch

    if closed:
        # Ground-flat closed ends: an annulus from the wire inner edge out to
        # the OD, as thick as the wire is wide.
        sketches.append(
            Sketch(
                id="end_a",
                offset_m=-total / 2.0,
                outer=circle(outer / 2.0),
                inner=[circle(max(outer / 2.0 - wire, 1e-6))],
            )
        )
        features.append(
            Feature(id="end_a_pad", kind="pad", sketch="end_a", depth_m=wire)
        )
        sketches.append(
            Sketch(
                id="end_b",
                offset_m=total / 2.0 - wire,
                outer=circle(outer / 2.0),
                inner=[circle(max(outer / 2.0 - wire, 1e-6))],
            )
        )
        features.append(
            Feature(id="end_b_pad", kind="pad", sketch="end_b", depth_m=wire)
        )

    return [*sketches, *features]


def cylinder_body(dimensions: dict[str, Any]) -> list[Sketch | Feature]:
    """A pneumatic / hydraulic cylinder: barrel, end caps, and rod.

    ``bore`` (internal bore), ``wall`` (barrel wall thickness), ``rod`` (rod
    diameter), ``stroke`` (extended rod travel). The barrel runs from ``stroke``
    long and the rod sticks out of the +Z end by ``stroke``, so the overall
    length is ``2 * stroke`` at full extension -- the envelope a design should
    be checked against. The barrel's bore is a real hole through the body.
    """

    bore, wall, rod, stroke = (
        float(value) for value in _need(dimensions, "bore", "wall", "rod", "stroke")
    )
    bore, wall, rod, stroke = float(bore), float(wall), float(rod), float(stroke)
    if bore <= 0 or wall <= 0 or rod <= 0 or stroke <= 0:
        raise ArchetypeError("cylinder dimensions must be positive")
    if rod >= bore:
        raise ArchetypeError(
            f"a {rod * 1000:g} mm rod cannot retract into a {bore * 1000:g} mm bore"
        )
    body = stroke  # compact/tie-rod body between end caps
    outer = bore / 2.0 + wall

    return [
        Sketch(
            id="barrel",
            offset_m=-body / 2.0,
            outer=circle(outer),
            inner=[circle(bore / 2.0)],
        ),
        Sketch(
            id="rod",
            offset_m=body / 2.0,
            outer=circle(rod / 2.0),
        ),
        Feature(id="barrel_pad", kind="pad", sketch="barrel", depth_m=body),
        Feature(id="rod_pad", kind="pad", sketch="rod", depth_m=stroke),
    ]


#: Shape family -> generator. Adding a family is the only reason to add code
#: here; adding a *part* is a row of dimensions somewhere else.
ARCHETYPES: dict[str, Callable[[dict[str, Any]], list[Any]]] = {
    "bored_disc": bored_disc,
    "grooved_ring": grooved_ring,
    "toothed_wheel": toothed_wheel,
    "extruded_profile": extruded_profile,
    "bored_plate": bored_plate,
    "stepped_shaft": stepped_shaft,
    "polygon_prism": polygon_prism,
    "housed_body": housed_body,
    "coil_spring": coil_spring,
    "cylinder_body": cylinder_body,
}


def design_from_dimensions(
    part_id: str,
    name: str,
    archetype: str,
    dimensions: dict[str, Any],
    *,
    material: str = "6061-T6 aluminium",
    colour_hex: str = "#C3CAD2",
) -> PartDesign:
    """Turn a dimension record into a feature tree via its shape family."""

    generator = ARCHETYPES.get(archetype)
    if generator is None:
        raise ArchetypeError(
            f"unknown archetype {archetype!r}; expected {sorted(ARCHETYPES)}"
        )
    produced = generator(dimensions)
    return PartDesign(
        id=part_id,
        name=name,
        material=material,
        colour_hex=colour_hex,
        sketches=[item for item in produced if isinstance(item, Sketch)],
        features=[item for item in produced if isinstance(item, Feature)],
    )


__all__ = [
    "ARCHETYPES",
    "ArchetypeError",
    "bored_disc",
    "bored_plate",
    "coil_spring",
    "cylinder_body",
    "design_from_dimensions",
    "extruded_profile",
    "grooved_ring",
    "housed_body",
    "polygon_prism",
    "stepped_shaft",
    "toothed_wheel",
]
