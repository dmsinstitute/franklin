"""The modelling vocabulary a structural bracket actually needs.

:mod:`associativity` is the substrate: references resolve to boxes, circles and
frames, and derived parts rebuild when their inputs move. It shipped with three
builders — plate, shell, spacer — and that is enough to prove the mechanism and
not enough to design with. A hip bracket is not a plate. It is a shelled body
with ribs where the load path runs, draft so it releases, a lofted transition
between two mounting faces that are neither parallel nor concentric, and a
bearing seat at one end.

None of that was expressible, so the substrate stood unused across a design of
two hundred parts. This module is the vocabulary.

Each feature is a *derived* builder in the same sense as the originals: it takes
references and literals, and rebuilds when what it references changes. What it
adds is that the output is a real structural shape rather than a prism.

``ribbed_bracket``
    Two mounting faces joined by a web, with ribs along the line between them.
    Rib count, thickness and depth are parameters; their *direction* is derived
    from where the two references actually sit, which is the point — move the
    joint and the ribs follow the new load path.

``shelled_body``
    A body hollowed to a wall thickness with an opening face, using the
    kernel's shell operation rather than a cut copy. A cut copy gives a wall
    that is only roughly constant; a shell follows the outer surface.

``drafted_boss``
    A boss with draft per side and a fillet at its root — the two features that
    decide whether a moulded or cast part releases and whether it cracks at the
    corner.

``lofted_transition``
    A body lofted between two referenced frames. This is the one a bracket
    between a hip yaw output and a thigh tube genuinely needs and no prism can
    approximate.

``bearing_seat``
    A bore sized from a referenced shaft with an ISO 286 fit, a shoulder, and a
    circlip groove. Derived because the shaft it seats on is somebody else's
    part and may change.

Every builder writes ``load_path`` into its parameters where it knows one, so
:mod:`fea_fixtures` can restrain and load the part the way it is really held
rather than by grabbing its extreme faces.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

FeatureBuilder = Literal[
    "ribbed_bracket",
    "shelled_body",
    "drafted_boss",
    "lofted_transition",
    "bearing_seat",
]

#: Minimum wall for a structural printed or cast part, metres. Below this a
#: rib stops stiffening and starts being a stress raiser.
MIN_WALL_M = 0.0025

#: Rib proportions that hold across materials: a rib thicker than about 60% of
#: the wall it stands on sinks on a moulding and adds mass without stiffness.
RIB_THICKNESS_RATIO = 0.6

#: Draft that releases a part from a mould or a sand cast, degrees per side.
DEFAULT_DRAFT_DEG = 1.5


class FeatureSpec(BaseModel):
    """A structural feature defined against resolved references."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    builder: FeatureBuilder
    parameters: dict[str, float] = Field(default_factory=dict)
    material: str = "6061-T6 aluminium"
    colour: str = "#AEB6BF"


def _p(spec: FeatureSpec, name: str, default: float) -> float:
    return float(spec.parameters.get(name, default))


@gated("derived_features.build_ribbed_bracket")
def build_ribbed_bracket(
    spec: FeatureSpec, resolved: dict[str, Any]
) -> Any:
    """Two mounting faces, a web between them, and ribs along the load path.

    The web direction is *derived*: it runs from one referenced frame to the
    other, so moving the joint moves the ribs. That is the whole reason this is
    a derived feature rather than a modelled one — a bracket whose ribs point
    the wrong way after a layout change is worse than no ribs, because it looks
    designed.
    """

    import numpy as np

    from .catalogue import CatalogPart, Port
    from .solids import Solid, Transform

    start = np.asarray(resolved["from"].origin_m, dtype=float)
    end = np.asarray(resolved["to"].origin_m, dtype=float)
    span = end - start
    length = float(np.linalg.norm(span))
    if length < 1e-6:
        raise ValueError(
            "the two referenced frames are at the same point; a bracket "
            "between them has no direction and no load path"
        )
    direction = span / length

    wall = max(_p(spec, "wall_m", 0.004), MIN_WALL_M)
    web_depth = _p(spec, "web_depth_m", 0.030)
    pad = _p(spec, "pad_m", 0.022)
    rib_count = max(0, int(_p(spec, "rib_count", 3)))
    rib_thickness = max(wall * RIB_THICKNESS_RATIO, 0.0018)
    rib_depth = _p(spec, "rib_depth_m", web_depth * 0.55)

    # Local frame: x along the span, z the web normal.
    yaw = math.atan2(direction[1], direction[0])
    pitch = -math.asin(max(-1.0, min(1.0, direction[2])))

    solids: list[Solid] = [
        # Web: the sheet carrying shear between the two pads.
        Solid(
            shape="box", size_m=(length, wall, web_depth),
            material=spec.material, color_hex=spec.colour,
            transform=Transform(
                position_m=tuple((start + end) / 2.0),
                rotation_euler_xyz_rad=(0.0, pitch, yaw),
            ),
        )
    ]
    for sign, anchor in ((1.0, start), (-1.0, end)):
        # Pads are pulled *inward* along the span so they overlap the web.
        # Offsetting them outward left three separate bodies that meshed as
        # islands, and an island carrying the load is restrained by nothing.
        solids.append(
            Solid(
                shape="box", size_m=(wall * 4.0, pad * 2.0, pad * 2.0),
                material=spec.material, color_hex=spec.colour,
                transform=Transform(
                    position_m=tuple(anchor + direction * sign * wall * 1.5),
                    rotation_euler_xyz_rad=(0.0, pitch, yaw),
                ),
            )
        )

    # Ribs stand off the web, evenly along the span. They are what turns a
    # sheet into a beam: depth cubed is where bending stiffness comes from.
    for index in range(rib_count):
        fraction = (index + 1) / (rib_count + 1)
        centre = start + span * fraction
        solids.append(
            Solid(
                shape="box",
                size_m=(rib_thickness, rib_depth, web_depth * 0.92),
                material=spec.material, color_hex=spec.colour,
                transform=Transform(
                    position_m=tuple(centre),
                    rotation_euler_xyz_rad=(0.0, pitch, yaw),
                ),
            )
        )

    return CatalogPart(
        id=spec.part_id,
        name=f"{spec.part_id} (ribbed bracket, {length * 1000:.0f} mm span)",
        category="custom",
        standard="derived ribbed bracket",
        material=spec.material,
        solids=solids,
        ports=[
            Port(id="mount_a", kind="face",
                 transform=Transform(position_m=tuple(start))),
            Port(id="mount_b", kind="face",
                 transform=Transform(position_m=tuple(end))),
        ],
        parameters={
            "builder": "derived:ribbed_bracket",
            "span_m": length,
            "rib_count": rib_count,
            "wall_m": wall,
            # Named so the FEA fixtures can hold this part where it is really
            # held instead of guessing at its extreme faces.
            "load_path": {
                "restrain_ports": ["mount_a"],
                "load_ports": ["mount_b"],
                "direction": [float(v) for v in direction],
            },
        },
    )


@gated("derived_features.build_shelled_body")
def build_shelled_body(spec: FeatureSpec, resolved: dict[str, Any]) -> Any:
    """A body hollowed to a wall, opening on one face.

    Uses the kernel shell operation through :mod:`kernel_features`, which
    follows the outer surface. Cutting a scaled copy — the alternative and what
    this codebase did before — leaves a wall that is only roughly constant and
    thins wherever the outer shape curves.
    """

    from .catalogue import CatalogPart, Port
    from .kernel_features import Section, loft_body, section_proxy_solids
    from .solids import Transform

    envelope = resolved["envelope"]
    size = envelope.size_m()
    wall = max(_p(spec, "wall_m", 0.0028), MIN_WALL_M)
    taper = _p(spec, "taper", 0.86)

    sections = [
        Section(station_m=0.0, width_m=size[1], height_m=size[2],
                shape="rounded_rectangle", corner_m=_p(spec, "corner_m", 0.006)),
        Section(station_m=size[0] * 0.5, width_m=size[1] * 1.02,
                height_m=size[2] * 1.02, shape="rounded_rectangle",
                corner_m=_p(spec, "corner_m", 0.006)),
        Section(station_m=size[0], width_m=size[1] * taper,
                height_m=size[2] * taper, shape="rounded_rectangle",
                corner_m=_p(spec, "corner_m", 0.006)),
    ]
    mesh, report = loft_body(
        sections=sections, shell_m=wall, fillet_m=_p(spec, "fillet_m", 0.0),
        axis="x",
    )

    part = CatalogPart(
        id=spec.part_id,
        name=f"{spec.part_id} (shelled body, {wall * 1000:.1f} mm wall)",
        category="custom",
        standard="derived shelled body",
        material=spec.material,
        solids=section_proxy_solids(sections, axis="x", colour=spec.colour,
                                    material=spec.material),
        ports=[Port(id="opening", kind="face",
                    transform=Transform(position_m=(size[0] / 2.0, 0.0, 0.0)))],
        parameters={
            "builder": "derived:shelled_body",
            "wall_m": wall,
            "display_status": "lofted_brep" if mesh is not None else "aabb",
            "kernel_operations": report.operations,
            "kernel_degraded": report.degraded,
            "loft_recipe": {
                "sections": [item.as_dict() for item in sections],
                "shell_m": wall, "fillet_m": _p(spec, "fillet_m", 0.0),
                "axis": "x",
            },
        },
    )
    if mesh is not None:
        part.display_mesh = mesh
    return part


@gated("derived_features.build_drafted_boss")
def build_drafted_boss(spec: FeatureSpec, resolved: dict[str, Any]) -> Any:
    """A boss with draft per side and a root fillet.

    Draft is what lets a moulded or cast part leave its tool; the root fillet is
    what stops it cracking there. Both are invisible on a drawing that shows a
    cylinder, which is why a boss modelled as a cylinder passes review and fails
    in the toolroom.
    """

    from .catalogue import CatalogPart, Port
    from .solids import Solid, Transform

    frame = resolved["at"]
    height = _p(spec, "height_m", 0.014)
    top_diameter = _p(spec, "diameter_m", 0.012)
    draft = _p(spec, "draft_deg", DEFAULT_DRAFT_DEG)
    bore = _p(spec, "bore_m", 0.005)
    fillet = _p(spec, "root_fillet_m", 0.0025)

    # Draft grows the base: each side leans out by height * tan(draft).
    grow = height * math.tan(math.radians(draft))
    base_diameter = top_diameter + 2.0 * grow

    solids = [
        Solid(shape="cone", radius_m=base_diameter / 2.0,
              top_radius_m=top_diameter / 2.0, height_m=height, segments=28,
              material=spec.material, color_hex=spec.colour,
              transform=Transform(position_m=tuple(frame.origin_m))),
        # Root fillet approximated by a short flare; the kernel fillet needs an
        # edge to select and this feature is built from primitives so that its
        # collision proxy stays exact.
        Solid(shape="cone", radius_m=base_diameter / 2.0 + fillet,
              top_radius_m=base_diameter / 2.0, height_m=fillet, segments=28,
              material=spec.material, color_hex=spec.colour,
              transform=Transform(
                  position_m=(frame.origin_m[0], frame.origin_m[1],
                              frame.origin_m[2] - height / 2.0))),
        Solid(shape="cylinder", radius_m=bore / 2.0, height_m=height * 3.0,
              operation="cut", segments=24, material=spec.material,
              color_hex=spec.colour,
              transform=Transform(position_m=tuple(frame.origin_m))),
    ]
    return CatalogPart(
        id=spec.part_id,
        name=f"{spec.part_id} (drafted boss, {draft:.1f} deg/side)",
        category="custom",
        standard="derived drafted boss",
        material=spec.material,
        solids=solids,
        ports=[Port(id="top", kind="face",
                    transform=Transform(
                        position_m=(frame.origin_m[0], frame.origin_m[1],
                                    frame.origin_m[2] + height / 2.0)))],
        parameters={
            "builder": "derived:drafted_boss",
            "draft_deg": draft,
            "base_diameter_m": base_diameter,
            "top_diameter_m": top_diameter,
            "root_fillet_m": fillet,
            "moulding_note": (
                f"{draft:.1f} deg per side over {height * 1000:.0f} mm means "
                f"the base is {grow * 2000:.2f} mm larger than the top; a "
                "drawing dimensioning only the top is dimensioning the wrong end"
            ),
        },
    )


@gated("derived_features.build_lofted_transition")
def build_lofted_transition(spec: FeatureSpec, resolved: dict[str, Any]) -> Any:
    """A body lofted between two referenced frames.

    The case no prism approximates: two mounting faces that are neither
    parallel nor concentric, joined by a surface that has to blend between
    them. A hip bracket between a yaw output and a thigh tube is exactly this.
    """

    import numpy as np

    from .catalogue import CatalogPart, Port
    from .kernel_features import Section, loft_body, section_proxy_solids
    from .solids import Transform

    start = np.asarray(resolved["from"].origin_m, dtype=float)
    end = np.asarray(resolved["to"].origin_m, dtype=float)
    length = float(np.linalg.norm(end - start))
    if length < 1e-6:
        raise ValueError("a loft between coincident frames has no length")

    start_w = _p(spec, "start_width_m", max(resolved["from"].diameter_m, 0.030))
    start_h = _p(spec, "start_height_m", start_w)
    end_w = _p(spec, "end_width_m", max(resolved["to"].diameter_m, 0.026))
    end_h = _p(spec, "end_height_m", end_w)
    waist = _p(spec, "waist", 0.82)

    sections = [
        Section(station_m=0.0, width_m=start_w, height_m=start_h,
                shape="rounded_rectangle", corner_m=_p(spec, "corner_m", 0.005)),
        Section(station_m=length * 0.45,
                width_m=(start_w + end_w) / 2.0 * waist,
                height_m=(start_h + end_h) / 2.0 * waist,
                shape="ellipse"),
        Section(station_m=length, width_m=end_w, height_m=end_h,
                shape="rounded_rectangle", corner_m=_p(spec, "corner_m", 0.005)),
    ]
    mesh, report = loft_body(
        sections=sections, shell_m=_p(spec, "wall_m", 0.0),
        fillet_m=_p(spec, "fillet_m", 0.0), axis="x",
    )

    direction = (end - start) / length
    part = CatalogPart(
        id=spec.part_id,
        name=f"{spec.part_id} (lofted transition, {length * 1000:.0f} mm)",
        category="custom",
        standard="derived lofted transition",
        material=spec.material,
        solids=section_proxy_solids(sections, axis="x", colour=spec.colour,
                                    material=spec.material),
        ports=[
            Port(id="mount_a", kind="face", transform=Transform()),
            Port(id="mount_b", kind="face",
                 transform=Transform(position_m=(length, 0.0, 0.0))),
        ],
        parameters={
            "builder": "derived:lofted_transition",
            "length_m": length,
            "display_status": "lofted_brep" if mesh is not None else "aabb",
            "kernel_operations": report.operations,
            "kernel_degraded": report.degraded,
            "loft_recipe": {
                "sections": [item.as_dict() for item in sections],
                "shell_m": _p(spec, "wall_m", 0.0),
                "fillet_m": _p(spec, "fillet_m", 0.0), "axis": "x",
            },
            "load_path": {
                "restrain_ports": ["mount_a"],
                "load_ports": ["mount_b"],
                "direction": [float(v) for v in direction],
            },
        },
    )
    if mesh is not None:
        part.display_mesh = mesh
    return part


@gated("derived_features.build_bearing_seat")
def build_bearing_seat(spec: FeatureSpec, resolved: dict[str, Any]) -> Any:
    """A bore sized from a referenced shaft, with shoulder and circlip groove.

    Derived because the shaft is somebody else's part. Change the shaft and the
    bore, the shoulder and the groove follow — which is the difference between
    a bearing seat and a hole somebody once measured.
    """

    from .catalogue import CatalogPart, Port
    from .fits import evaluate_fit
    from .solids import Solid, Transform

    shaft = resolved["shaft"]
    nominal = shaft.diameter_m or _p(spec, "nominal_m", 0.012)
    outer = _p(spec, "outer_m", nominal * 2.2)
    width = _p(spec, "width_m", nominal * 0.9)
    shoulder = _p(spec, "shoulder_m", nominal * 0.08)
    fit_class = str(spec.parameters.get("fit", "")) or "H7"

    try:
        fit = evaluate_fit(nominal, "H7/k6")
        bore_note = (
            f"H7/k6 at {nominal * 1000:.1f} mm: "
            f"{fit.get('detail') or fit.get('character') or 'ISO 286 transition fit'}"
        )
    except Exception as exc:
        # Stated rather than silently defaulted: a bearing seat whose fit could
        # not be evaluated is a bore of unknown class, and the drawing has to
        # say so.
        bore_note = f"ISO 286 limits unavailable at this diameter ({exc})"

    solids = [
        Solid(shape="cylinder", radius_m=outer / 2.0, height_m=width,
              segments=32, material=spec.material, color_hex=spec.colour),
        Solid(shape="cylinder", radius_m=nominal / 2.0, height_m=width * 3.0,
              operation="cut", segments=32, material=spec.material,
              color_hex=spec.colour),
        # Shoulder: a step the bearing outer race seats against.
        Solid(shape="cylinder", radius_m=nominal / 2.0 + shoulder,
              height_m=width * 0.18, segments=32, material=spec.material,
              color_hex=spec.colour,
              transform=Transform(position_m=(0.0, 0.0, -width * 0.41))),
        # Circlip groove.
        Solid(shape="tube", radius_m=nominal / 2.0 + 0.0012,
              inner_radius_m=nominal / 2.0, height_m=0.0012, segments=32,
              operation="cut", material=spec.material, color_hex=spec.colour,
              transform=Transform(position_m=(0.0, 0.0, width * 0.36))),
    ]
    return CatalogPart(
        id=spec.part_id,
        name=f"{spec.part_id} (bearing seat, {nominal * 1000:.0f} mm bore)",
        category="custom",
        standard="derived bearing seat",
        material=spec.material,
        solids=solids,
        ports=[
            Port(id="bore", kind="bore",
                 transform=Transform(),
                 parameters={"diameter_m": nominal, "fit": fit_class}),
            Port(id="shoulder", kind="face",
                 transform=Transform(position_m=(0.0, 0.0, -width * 0.41))),
        ],
        parameters={
            "builder": "derived:bearing_seat",
            "bore_m": nominal,
            "outer_m": outer,
            "fit_note": bore_note,
            "load_path": {
                "restrain_ports": ["shoulder"],
                "bearing_ports": ["bore"],
            },
        },
    )


FEATURE_BUILDERS: dict[str, Any] = {
    "ribbed_bracket": build_ribbed_bracket,
    "shelled_body": build_shelled_body,
    "drafted_boss": build_drafted_boss,
    "lofted_transition": build_lofted_transition,
    "bearing_seat": build_bearing_seat,
}

#: What each builder needs resolved before it can run. Declared so a missing
#: reference is refused by name rather than raising a KeyError three frames in.
REQUIRED_REFERENCES: dict[str, tuple[str, ...]] = {
    "ribbed_bracket": ("from", "to"),
    "shelled_body": ("envelope",),
    "drafted_boss": ("at",),
    "lofted_transition": ("from", "to"),
    "bearing_seat": ("shaft",),
}


@gated("derived_features.build_feature")
def build_feature(spec: FeatureSpec, resolved: dict[str, Any]) -> Any:
    """Dispatch to a feature builder, checking its references first."""

    builder = FEATURE_BUILDERS.get(spec.builder)
    if builder is None:
        raise ValueError(
            f"unknown feature builder {spec.builder!r}; known: "
            f"{sorted(FEATURE_BUILDERS)}"
        )
    missing = [
        name
        for name in REQUIRED_REFERENCES.get(spec.builder, ())
        if name not in resolved
    ]
    if missing:
        raise ValueError(
            f"{spec.builder} needs reference(s) {missing}; a feature built "
            "without the geometry it is supposed to follow is a modelled part "
            "wearing a derived part's name"
        )
    return builder(spec, resolved)


__all__ = [
    "DEFAULT_DRAFT_DEG",
    "FEATURE_BUILDERS",
    "MIN_WALL_M",
    "REQUIRED_REFERENCES",
    "RIB_THICKNESS_RATIO",
    "FeatureBuilder",
    "FeatureSpec",
    "build_bearing_seat",
    "build_drafted_boss",
    "build_feature",
    "build_lofted_transition",
    "build_ribbed_bracket",
    "build_shelled_body",
]
