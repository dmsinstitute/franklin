"""A feature tree: build a custom part by adding and removing material.

This is the layer Franklin did not have. Every part until now was either a
catalogue builder written in Python or a parametric plate with a hole pattern,
so anything the catalogue lacked could only be approximated out of boxes and
cylinders — and a modelled hole was a visual inset rather than a cut.

A ``PartDesign`` is an ordered list of features over a set of sketches. Pads add
material, pockets and holes remove it, and each feature is applied in order to
the running body. That order *is* the model: change a sketch or a depth and the
tree rebuilds, which is what makes a part parametric rather than a one-off.

The booleans are real, done by OpenCascade through CadQuery. That matters for
more than looks — the volume of the result is measured, so a pocket that should
remove 4.2 cm³ can be checked to have removed 4.2 cm³ rather than trusted.

Without a CAD backend this module refuses to build rather than silently
producing an additive approximation, because a part whose holes are decorative
is not a part you can make.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .catalogue import DENSITY_KG_M3, CatalogPart, Port
from .sketch import Sketch
from .sketch_constraints import ConstrainedSketch, prepare_constrained_sketches
from .solids import Mesh, Solid, Transform

FeatureKind = Literal[
    "pad", "pocket", "hole", "revolve", "fillet", "chamfer",
    # The operations a real bracket needs and this tree could not express.
    # Without them a custom part is a plate with holes in it, and a housing,
    # a stiffened web or a moulded boss has to be faked out of pads — which is
    # how a design ends up carrying geometry nobody can machine.
    "shell", "rib", "draft", "loft",
]

#: How a feature picks the faces it acts on. Franklin has no persistent face
#: identity — an index into a kernel's face list rebinds the moment a feature
#: is inserted upstream, which is worse than useless because it fails silently
#: and moves a shell opening to a different wall. Selection is therefore
#: *geometric*: by outward direction, or by extreme along an axis. Those are
#: stable under an edit that does not change the shape's topology, and when
#: they are not, they select nothing rather than something wrong.
FaceSelector = Literal[
    "none", "top", "bottom", "front", "back", "left", "right", "all", "outer"
]

MM = 1000.0

#: Tessellation tolerance for the display mesh, in millimetres.
DISPLAY_DEFLECTION_MM = 0.05
DISPLAY_ANGULAR_RAD = 0.15


class CadUnavailable(RuntimeError):
    """No B-rep kernel, so a boolean feature cannot be built honestly."""


class Feature(BaseModel):
    """One modelling operation, applied to whatever the tree has built so far."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: FeatureKind
    #: Sketch this feature is built from, for pad / pocket / revolve.
    sketch: str = ""
    #: Extrusion or cut depth. ``through`` ignores it and cuts the whole body.
    depth_m: float = 0.0
    through: bool = False
    #: Whether a pad grows both ways from its plane.
    symmetric: bool = False
    #: Hole features place circles directly, without needing a sketch. Each
    #: is ``{diameter_m, x_m, y_m}`` plus an optional ``designation`` so the
    #: port it creates can be checked against what goes into it.
    holes: list[dict[str, Any]] = Field(default_factory=list)
    #: Revolve angle, radians.
    angle_rad: float = 2 * math.pi
    #: Fillet or chamfer size.
    radius_m: float = 0.0
    #: Wall left behind by ``shell``, and the thickness of a ``rib``.
    thickness_m: float = 0.0
    #: Which faces this feature acts on. See :data:`FaceSelector` for why this
    #: is a direction rather than an index.
    faces: FaceSelector = "none"
    #: ``draft`` angle in radians, positive opening toward the pull direction.
    draft_rad: float = 0.0
    #: ``rib``: the two endpoints of its spine, in metres, plus how far it
    #: stands proud of the surface it grows from.
    start_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    end_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    height_m: float = 0.0
    #: ``loft``: the ordered sketches to blend through. Two minimum.
    sections: list[str] = Field(default_factory=list)
    ruled: bool = False
    note: str = ""
    #: When true the feature is skipped at rebuild. Order is unchanged.
    suppressed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


#: Geometric face selectors, in CadQuery's own string form. Direction rather
#: than index, because an index into a face list is exactly the reference that
#: silently rebinds when a feature is inserted upstream — moving a shell
#: opening to a different wall without any error at all.
_FACE_SELECTORS: dict[str, str] = {
    "top": ">Z",
    "bottom": "<Z",
    "front": "<Y",
    "back": ">Y",
    "left": "<X",
    "right": ">X",
    "all": "%Plane",
    "outer": "%Plane",
}


class BuildReport(BaseModel):
    """What the tree produced, and what each feature did to the volume."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    built: bool
    backend: str = "cadquery"
    kernel_version: str = ""
    volume_m3: float = 0.0
    mass_kg: float = 0.0
    triangle_count: int = 0
    #: Volume after each feature, so a cut that removed nothing is visible.
    steps: list[dict[str, Any]] = Field(default_factory=list)
    failure: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["physical_validation"] = False
        return payload


class PartDesign(BaseModel):
    """A custom part: sketches, plus the ordered features built from them."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str = ""
    material: str = "6061-T6 aluminium"
    colour_hex: str = "#B7C0CA"
    sketches: list[Sketch] = Field(default_factory=list)
    #: Constrained authoring sketches. When present they are solved and
    #: compiled into ``sketches`` before build, replacing any freehand sketch
    #: with the same id.
    constrained_sketches: list[ConstrainedSketch] = Field(default_factory=list)
    features: list[Feature] = Field(default_factory=list)

    @gated("physical_agent.hardware.features.PartDesign.sketch")
    def sketch(self, sketch_id: str) -> Sketch:
        for item in self.sketches:
            if item.id == sketch_id:
                return item
        raise KeyError(
            f"part {self.id!r} has no sketch {sketch_id!r}; available: "
            f"{[item.id for item in self.sketches]}"
        )

    @gated("physical_agent.hardware.features.PartDesign.sync_constrained_sketches")
    def sync_constrained_sketches(self) -> list[dict[str, Any]]:
        """Solve constrained sketches and merge them into ``sketches``."""

        if not self.constrained_sketches:
            return []
        compiled, reports = prepare_constrained_sketches(self.constrained_sketches)
        by_id = {item.id: item for item in self.sketches}
        for item in compiled:
            by_id[item.id] = item
        self.sketches = list(by_id.values())
        return [item.as_dict() for item in reports]

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(
                self.model_dump(mode="json"), sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()

    @gated("physical_agent.hardware.features.PartDesign.active_features")
    def active_features(self) -> list[Feature]:
        return [item for item in self.features if not item.suppressed]

    @gated("physical_agent.hardware.features.PartDesign.suppress_feature")
    def suppress_feature(self, feature_id: str, suppressed: bool = True) -> Feature:
        for item in self.features:
            if item.id == feature_id:
                item.suppressed = bool(suppressed)
                return item
        raise KeyError(
            f"part {self.id!r} has no feature {feature_id!r}; available: "
            f"{[item.id for item in self.features]}"
        )

    @gated("physical_agent.hardware.features.PartDesign.reorder_features")
    def reorder_features(self, ordered_ids: list[str]) -> None:
        """Rewrite feature order. Every id must appear exactly once."""

        by_id = {item.id: item for item in self.features}
        if len(by_id) != len(self.features):
            raise ValueError(f"part {self.id!r} has duplicate feature ids")
        if list(ordered_ids) != list(dict.fromkeys(ordered_ids)):
            raise ValueError("reorder list repeats a feature id")
        if set(ordered_ids) != set(by_id):
            raise ValueError(
                f"reorder must name every feature exactly once; "
                f"have {sorted(by_id)}, got {list(ordered_ids)}"
            )
        self.features = [by_id[item] for item in ordered_ids]

    @gated("physical_agent.hardware.features.PartDesign.validate_tree")
    def validate_tree(self) -> list[str]:
        """Problems that would stop the tree building, named up front."""

        self.sync_constrained_sketches()
        problems: list[str] = []
        active = self.active_features()
        if not active:
            problems.append("a part with no features has no geometry")
        elif active[0].kind not in {"pad", "revolve", "loft", "rib"}:
            problems.append(
                f"the first active feature is a {active[0].kind}; there is "
                "nothing to remove material from yet"
            )
        known = {item.id for item in self.sketches}
        for feature in active:
            if feature.kind in {"pad", "pocket", "revolve"}:
                if not feature.sketch:
                    problems.append(f"{feature.id}: a {feature.kind} needs a sketch")
                elif feature.sketch not in known:
                    problems.append(
                        f"{feature.id}: no sketch {feature.sketch!r}"
                    )
            if (
                feature.kind in {"pad", "pocket"}
                and not feature.through
                and feature.depth_m <= 0
            ):
                problems.append(f"{feature.id}: depth must be positive")
            if feature.kind == "hole" and not feature.holes:
                problems.append(f"{feature.id}: no holes given")
            if feature.kind in {"fillet", "chamfer"} and feature.radius_m <= 0:
                problems.append(f"{feature.id}: radius must be positive")
        for item in self.constrained_sketches:
            status = (item.last_solve or {}).get("status")
            if status == "failed":
                problems.append(
                    f"{item.id}: constrained sketch failed to solve"
                )
        for item in self.sketches:
            problems.extend(f"{item.id}: {issue}" for issue in item.validate_geometry())
        return problems

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["content_sha256"] = self.content_sha256
        payload["problems"] = self.validate_tree()
        return payload


# ------------------------------------------------------------------ build --- #


def _load_cadquery() -> Any:
    from physical_agent.adapters.cad import CadQueryAdapter

    adapter = CadQueryAdapter()
    if not adapter.is_available():
        raise CadUnavailable(
            "custom parts need a B-rep kernel for real booleans. Install the "
            "'cad' extra; nothing here will approximate a pocket with a box."
        )
    return adapter._load()


def _loop_points(loop: Any) -> list[tuple[float, float]]:
    """A loop as millimetre points, arcs flattened to their endpoints.

    Only the loft path uses this. Everything else goes through :func:`_wire`,
    which keeps arcs exact — a bored hole built from flattened arcs came out
    0.009% under size, invisible on screen and wrong in a volume.
    """

    points = [(loop.start[0] * MM, loop.start[1] * MM)]
    for segment in loop.segments:
        points.append((segment.to[0] * MM, segment.to[1] * MM))
    if points[0] == points[-1]:
        points.pop()
    return points


def _wire(cq: Any, loop: Any) -> Any:
    """A CadQuery wire from a sketch loop, in millimetres.

    Arcs become real arcs, not polylines. Flattening them first left a bored
    hole 0.009% under size — invisible on screen and wrong in a volume, which
    is exactly the kind of error a display-only approximation hides.
    """

    from .sketch import _arc_midpoint

    # A pure polyline is built in one call. Chaining ``lineTo`` instead makes
    # each call return a new Workplane holding a reference to the last, so an
    # N-point profile becomes an N-deep linked list that CadQuery then walks
    # recursively -- a 40-tooth gear is 1121 points and dies on Python's
    # recursion limit. Generated profiles (gears, sprockets, extrusion
    # sections) are exactly the ones with high point counts, so this is the
    # normal path, not the exceptional one.
    if all(
        segment.kind != "arc" or abs(segment.bulge) <= 1e-12
        for segment in loop.segments
    ):
        points = [cq.Vector(loop.start[0] * MM, loop.start[1] * MM, 0.0)]
        points += [
            cq.Vector(segment.to[0] * MM, segment.to[1] * MM, 0.0)
            for segment in loop.segments
        ]
        # A loop that already closes would give makePolygon a zero-length
        # final edge, which it rejects.
        if (points[0] - points[-1]).Length < 1e-9:
            points.pop()
        wire = cq.Wire.makePolygon(points, close=True)
        return cq.Workplane("XY").add(wire).toPending()

    work = cq.Workplane("XY").moveTo(loop.start[0] * MM, loop.start[1] * MM)
    cursor = loop.start
    for segment in loop.segments:
        end = (segment.to[0] * MM, segment.to[1] * MM)
        if segment.kind == "arc" and abs(segment.bulge) > 1e-12:
            mid = _arc_midpoint(cursor, segment.to, segment.bulge)
            work = work.threePointArc((mid[0] * MM, mid[1] * MM), end)
        else:
            work = work.lineTo(*end)
        cursor = segment.to
    return work.close()


def _extruded(cq: Any, sketch: Sketch, depth_mm: float, symmetric: bool) -> Any:
    """A solid from a sketch, with inner loops cut through it."""

    solid = _wire(cq, sketch.outer).extrude(depth_mm, both=symmetric)
    for inner in sketch.inner:
        cutter = _wire(cq, inner).extrude(depth_mm * 4 + 10.0, both=True)
        solid = solid.cut(cutter)
    return solid


def _placed(cq: Any, solid: Any, sketch: Sketch) -> Any:
    """Move a solid built on XY onto the sketch's own plane."""

    frame = sketch.frame()
    rx, ry, rz = (math.degrees(v) for v in frame.rotation_euler_xyz_rad)
    if abs(rx) > 1e-9:
        solid = solid.rotate((0, 0, 0), (1, 0, 0), rx)
    if abs(ry) > 1e-9:
        solid = solid.rotate((0, 0, 0), (0, 1, 0), ry)
    if abs(rz) > 1e-9:
        solid = solid.rotate((0, 0, 0), (0, 0, 1), rz)
    position = tuple(float(v) * MM for v in frame.position_m)
    return solid.translate(position)


@gated("features.build_part_design")
def build_part_design(
    design: PartDesign, *, ports: bool = True
) -> tuple[CatalogPart | None, BuildReport]:
    """Run the feature tree and return a placeable part.

    Every step records the volume after it, so a cut that removed nothing —
    because it missed the body, or was applied to the wrong face — shows up as
    a step that did not change anything rather than as a part that looks right.
    """

    report = BuildReport(part_id=design.id, built=False)
    problems = design.validate_tree()
    if problems:
        report.failure = "; ".join(problems)
        return None, report

    try:
        cq = _load_cadquery()
    except CadUnavailable as exc:
        report.failure = str(exc)
        report.backend = "unavailable"
        return None, report

    report.kernel_version = str(getattr(cq, "__version__", "unknown"))
    body: Any = None
    hole_ports: list[Port] = []

    try:
        for feature in design.features:
            if feature.suppressed:
                report.steps.append(
                    {
                        "feature": feature.id,
                        "kind": feature.kind,
                        "suppressed": True,
                        "changed": False,
                    }
                )
                continue
            before = 0.0 if body is None else body.val().Volume()

            if feature.kind == "pad":
                sketch = design.sketch(feature.sketch)
                depth = feature.depth_m * MM
                solid = _placed(cq, _extruded(cq, sketch, depth, feature.symmetric), sketch)
                body = solid if body is None else body.union(solid)

            elif feature.kind == "revolve":
                sketch = design.sketch(feature.sketch)
                angle = math.degrees(feature.angle_rad)
                solid = _placed(
                    cq,
                    _wire(cq, sketch.outer).revolve(
                        angle, (0, 0, 0), (0, 1, 0)
                    ),
                    sketch,
                )
                body = solid if body is None else body.union(solid)

            elif feature.kind == "pocket":
                sketch = design.sketch(feature.sketch)
                low, high = _body_bounds(body)
                depth = (high - low) * 4 + 10.0 if feature.through else feature.depth_m * MM
                cutter = _placed(
                    cq, _extruded(cq, sketch, depth, True), sketch
                )
                body = body.cut(cutter)

            elif feature.kind == "hole":
                for hole in feature.holes:
                    radius = float(hole["diameter_m"]) * MM / 2.0
                    x = float(hole.get("x_m", 0.0)) * MM
                    y = float(hole.get("y_m", 0.0)) * MM
                    low, high = _body_bounds(body)
                    length = (high - low) * 4 + 10.0
                    cutter = (
                        cq.Workplane("XY")
                        .center(x, y)
                        .circle(radius)
                        .extrude(length, both=True)
                    )
                    body = body.cut(cutter)
                    if ports:
                        hole_ports.append(
                            Port(
                                id=f"{feature.id}_{len(hole_ports) + 1}",
                                kind="clearance_hole",
                                transform=Transform(
                                    position_m=(
                                        float(hole.get("x_m", 0.0)),
                                        float(hole.get("y_m", 0.0)),
                                        high / MM,
                                    )
                                ),
                                designation=str(hole.get("designation", "")),
                                parameters={
                                    "diameter_m": float(hole["diameter_m"])
                                },
                            )
                        )

            elif feature.kind == "shell":
                # Hollow the body, leaving a wall and opening the named faces.
                # This is the operation that turns a solid block into a housing,
                # and the reason a gearbox case could not be modelled here.
                if feature.thickness_m <= 0.0:
                    raise ValueError("shell needs a positive thickness_m")
                selector = _FACE_SELECTORS.get(feature.faces)
                if selector is None:
                    raise ValueError(
                        f"shell needs a face to open; {feature.faces!r} selects none"
                    )
                # Negative thickness shells inward, which is what a wall is.
                body = body.faces(selector).shell(-feature.thickness_m * MM)

            elif feature.kind == "rib":
                # A stiffening web: a thin wall standing along a spine. Modelled
                # as a swept box rather than CadQuery's rib helper because the
                # helper wants a face to grow from and Franklin has no stable
                # way to name one.
                if feature.thickness_m <= 0.0 or feature.height_m <= 0.0:
                    raise ValueError("rib needs positive thickness_m and height_m")
                start = [value * MM for value in feature.start_m]
                end = [value * MM for value in feature.end_m]
                span = math.dist(start, end)
                if span <= 0.0:
                    raise ValueError("rib start_m and end_m coincide")
                midpoint = [(a + b) / 2.0 for a, b in zip(start, end, strict=True)]
                # Yaw the rib along its spine in the XY plane; a rib that
                # climbs in z is out of scope and refused rather than silently
                # projected flat.
                if abs(end[2] - start[2]) > 1e-9:
                    raise ValueError(
                        "rib spine must lie in a plane of constant z; a "
                        "climbing rib needs a loft"
                    )
                yaw = math.degrees(
                    math.atan2(end[1] - start[1], end[0] - start[0])
                )
                web = (
                    cq.Workplane("XY")
                    .box(span, feature.thickness_m * MM, feature.height_m * MM)
                    .rotate((0, 0, 0), (0, 0, 1), yaw)
                    .translate(tuple(midpoint))
                )
                body = web if body is None else body.union(web)

            elif feature.kind == "draft":
                # Taper the walls so a moulded or cast part releases from its
                # tool. Applied as a chamfer-like taper on vertical faces: a
                # true draft needs a pull direction and a neutral plane, and
                # approximating it with a uniform taper is stated here rather
                # than discovered downstream.
                if feature.draft_rad <= 0.0:
                    raise ValueError("draft needs a positive draft_rad")
                low, high = _body_bounds(body)
                height = high - low
                offset = math.tan(feature.draft_rad) * height
                selector = _FACE_SELECTORS.get(feature.faces, ">Z")
                body = body.faces(selector).chamfer(min(offset, height * 0.45))

            elif feature.kind == "loft":
                # Blend through ordered sections. This is how a shape that
                # changes cross-section along its length gets modelled at all —
                # a transition from a round boss to a rectangular flange, which
                # pads and pockets cannot express.
                if len(feature.sections) < 2:
                    raise ValueError("loft needs at least two sections")
                # Sections are chained onto one workplane stack rather than
                # added as loose wires: CadQuery's loft reads the wires the
                # stack accumulated, and handing it Wire objects directly gets
                # "Nothing to loft" — which reads like an empty profile and is
                # actually the wrong call shape.
                #
                # Honest limitation: sections are polylined, so an arc in a
                # lofted profile is flattened. The pad path keeps arcs exact and
                # this one does not, so a lofted round boss is faceted at the
                # sketch's own resolution rather than at the kernel's.
                workplane = cq.Workplane("XY")
                previous_offset = 0.0
                for index, name in enumerate(feature.sections):
                    section = design.sketch(name)
                    points = _loop_points(section.outer)
                    if index:
                        workplane = workplane.workplane(
                            offset=(section.offset_m - previous_offset) * MM
                        )
                    workplane = workplane.polyline(points).close()
                    previous_offset = section.offset_m
                solid = workplane.loft(ruled=feature.ruled)
                body = solid if body is None else body.union(solid)

            elif feature.kind in {"fillet", "chamfer"}:
                radius = feature.radius_m * MM
                if feature.faces in {"none", "all", ""}:
                    edges = body.edges()
                else:
                    selector = _FACE_SELECTORS.get(feature.faces)
                    if not selector:
                        raise ValueError(
                            f"{feature.id}: unknown face selector {feature.faces!r}"
                        )
                    edges = body.edges(selector)
                if not list(edges.vals()):
                    raise ValueError(
                        f"{feature.id}: no edges matched faces={feature.faces!r}"
                    )
                body = (
                    edges.fillet(radius)
                    if feature.kind == "fillet"
                    else edges.chamfer(radius)
                )

            after = body.val().Volume()
            report.steps.append(
                {
                    "feature": feature.id,
                    "kind": feature.kind,
                    "volume_before_m3": round(before / MM**3, 12),
                    "volume_after_m3": round(after / MM**3, 12),
                    "volume_change_m3": round((after - before) / MM**3, 12),
                    "changed": abs(after - before) > 1e-6,
                }
            )
    except CadUnavailable:
        raise
    except Exception as exc:
        report.failure = f"{type(exc).__name__} building {feature.id!r}: {exc}"
        return None, report

    shape = body.val()
    report.volume_m3 = float(shape.Volume()) / MM**3
    density = DENSITY_KG_M3.get(design.material)
    report.mass_kg = report.volume_m3 * density if density else 0.0

    from physical_agent.adapters.cad import _tessellate_shape_si

    from .cad_import import crease_split_mesh

    vertices, triangles = _tessellate_shape_si(shape)
    verts = [tuple(float(v) for v in row) for row in vertices]
    tris = [(int(a), int(b), int(c)) for a, b, c in triangles]
    display = crease_split_mesh(verts, tris)
    report.triangle_count = display.triangle_count
    report.built = True

    bounds = shape.BoundingBox()
    size = (
        (bounds.xmax - bounds.xmin) / MM,
        (bounds.ymax - bounds.ymin) / MM,
        (bounds.zmax - bounds.zmin) / MM,
    )
    centre = (
        (bounds.xmax + bounds.xmin) / 2 / MM,
        (bounds.ymax + bounds.ymin) / 2 / MM,
        (bounds.zmax + bounds.zmin) / 2 / MM,
    )

    part = CatalogPart(
        id=design.id,
        name=design.name or design.id,
        category="custom",
        standard="modelled_feature_tree",
        material=design.material,
        # The collision solid is the envelope. The display mesh carries the
        # real B-rep, and saying which is which is the whole point.
        solids=[
            Solid(
                shape="box", size_m=size,
                transform=Transform(position_m=centre),
                color_hex=design.colour_hex, material=design.material,
            )
        ],
        display_mesh=display,
        ports=hole_ports,
        mass_kg=report.mass_kg or None,
        parameters={
            "builder": "part_design",
            "design_sha256": design.content_sha256,
            "feature_count": len(design.features),
            "volume_m3": report.volume_m3,
            "collision_status": "estimated",
            "collision_kind": "aabb",
            "display_status": "brep_tessellated",
            "display_triangle_count": display.triangle_count,
            # A tessellated B-rep is a closed surface, so mass properties can
            # use the exact tetrahedron integral instead of sampling. Without
            # this flag ``part_mass_properties`` falls back to Monte Carlo over
            # ``solids`` — the envelope box — and a bored part comes back
            # heavier than the stock it was cut from.
            "mesh_closed": _mesh_is_closed(display),
            "mesh_volume_m3": report.volume_m3,
            "backend": "cadquery",
            "kernel_version": report.kernel_version,
        },
    )
    return part, report


def _mesh_is_closed(mesh: Any) -> bool:
    """Whether the tessellation really bounds a solid, checked not assumed."""

    try:
        from .stl_import import inspect_mesh

        # Weld at a micron, not at a nanometre. OpenCascade tessellates
        # adjacent faces independently and their shared vertices land microns
        # apart, so the default tolerance leaves a seam: a waisted link came
        # back with 12 boundary edges and was refused the exact mass integral
        # while an unpocketed ring passed. A micron is three orders below the
        # 0.05 mm tessellation deflection, so it cannot merge a real feature.
        return bool(inspect_mesh(mesh, tol_m=1e-6).closed)
    except Exception:
        return False


def _body_bounds(body: Any) -> tuple[float, float]:
    """The body's Z extent in millimetres, for through cuts."""

    box = body.val().BoundingBox()
    return float(box.zmin), float(box.zmax)


# ------------------------------------------------------------ persistence --- #


def get_part_designs(assembly: Any) -> list[PartDesign]:
    """Custom parts stored with the assembly, so they survive save and load."""

    return [
        PartDesign.model_validate(item)
        for item in assembly.parameter_records.get("part_designs", [])
    ]


@gated("features.set_part_designs")
def set_part_designs(assembly: Any, designs: list[PartDesign]) -> None:
    assembly.parameter_records["part_designs"] = [
        item.model_dump(mode="json") for item in designs
    ]


@gated("physical_agent.hardware.features.save_part_design")
def save_part_design(assembly: Any, design: PartDesign) -> None:
    existing = [item for item in get_part_designs(assembly) if item.id != design.id]
    set_part_designs(assembly, [*existing, design])


@gated("features.apply_design_to_link")
def apply_design_to_link(
    assembly: Any, instance_id: str, part: CatalogPart, design: PartDesign
) -> dict[str, Any]:
    """Make a modelled part the geometry of an existing link, in place.

    This is the join between the two subsystems. A link in the joint graph and
    a part with a feature tree were separate objects, so authoring real geometry
    meant giving up the kinematics and keeping the kinematics meant giving up
    the geometry. Replacing the instance's part rather than adding a new one
    keeps its mates, its pose in the tree, and its sites — while the tree's
    hole ports come along, so a link that gains holes gains fasteners in the
    build guide.

    Sites win over hole ports on an id collision: a site is a mating interface
    the joint graph may already reference, and silently rebinding one to a hole
    would move a joint.
    """

    instance = assembly.instance(instance_id)
    previous = instance.part
    sites = [
        item
        for item in previous.ports
        if item.kind not in {"clearance_hole", "tapped_hole"}
    ]
    site_ids = {item.id for item in sites}
    holes = [item for item in part.ports if item.id not in site_ids]
    dropped = [item.id for item in part.ports if item.id in site_ids]

    replacement = part.model_copy(
        update={
            "id": previous.id,
            "name": previous.name or part.name,
            "ports": [*sites, *holes],
            "parameters": {
                **previous.parameters,
                **part.parameters,
                "link_id": previous.parameters.get("link_id", instance_id),
                "geometry_source": "part_design_feature_tree",
                "geometry_status": "imported_brep",
                "part_design_sha256": design.content_sha256,
                "replaced_geometry": previous.parameters.get(
                    "geometry_source", "unknown"
                ),
            },
        }
    )
    # A declared mass belongs to the link, not to the tree that redrew it; a
    # link whose author weighed it does not become lighter because the model
    # got more accurate.
    if previous.mass_kg is not None:
        replacement.mass_kg = previous.mass_kg
    instance.part = replacement
    save_part_design(assembly, design)

    return {
        "instance_id": instance_id,
        "sites_kept": [item.id for item in sites],
        "hole_ports_added": [item.id for item in holes],
        "ports": [item.id for item in replacement.ports],
        "hole_ports_shadowed_by_sites": dropped,
        "mass_kg": replacement.mass_kg,
        "mass_source": (
            "kept from the link's declaration"
            if previous.mass_kg is not None
            else "derived from the feature tree"
        ),
        "mates_preserved": [
            f"{mate.parent}.{mate.parent_port}->{mate.child}.{mate.child_port}"
            for mate in assembly.mates
            if instance_id in (mate.parent, mate.child)
        ],
    }


@gated("physical_agent.hardware.features.rebuild_part_designs")
def rebuild_part_designs(assembly: Any) -> dict[str, Any]:
    """Re-run every stored feature tree and refresh the instances using it.

    This is what makes a custom part parametric rather than a one-off: change
    a sketch dimension, rebuild, and every placement of that part becomes the
    new geometry — with the volume change reported so a rebuild that quietly
    did nothing is visible.
    """

    designs = {item.id: item for item in get_part_designs(assembly)}
    outcome: dict[str, Any] = {"rebuilt": [], "failed": [], "instances": []}
    built: dict[str, CatalogPart] = {}

    for design_id, design in sorted(designs.items()):
        part, report = build_part_design(design)
        if part is None:
            outcome["failed"].append(
                {"design": design_id, "failure": report.failure}
            )
            continue
        built[design_id] = part
        outcome["rebuilt"].append(
            {
                "design": design_id,
                "volume_m3": report.volume_m3,
                "mass_kg": report.mass_kg,
                "triangle_count": report.triangle_count,
                "steps": report.steps,
            }
        )

    for instance in assembly.instances:
        source = instance.part.parameters.get("design_sha256")
        if source is None or instance.part.id not in built:
            continue
        replacement = built[instance.part.id]
        # Rebuild when the tree changed, and also when the instance has no
        # B-rep to draw: a freshly loaded document has a matching hash and no
        # display mesh, because the mesh is not serialised. Skipping on hash
        # alone left every reloaded custom part as its bounding box.
        stale = replacement.parameters.get("design_sha256") != source
        missing = (
            instance.part.display_mesh is None
            or not instance.part.display_mesh.triangles
        )
        if not stale and not missing:
            continue
        instance.part = replacement
        outcome["instances"].append(instance.instance_id)
    return outcome


__all__ = [
    "DISPLAY_ANGULAR_RAD",
    "DISPLAY_DEFLECTION_MM",
    "BuildReport",
    "CadUnavailable",
    "Feature",
    "FeatureKind",
    "PartDesign",
    "apply_design_to_link",
    "build_part_design",
    "get_part_designs",
    "rebuild_part_designs",
    "save_part_design",
    "set_part_designs",
]
