"""Real modelled geometry attached to catalogue parts.

A catalogue part carries two geometries and they answer different questions.
``solids`` is what the part *collides* as: a handful of convex primitives an
engine can step at rate. ``display_mesh`` is what the part *is*: the B-rep the
kernel built from the part's own dimensions, tessellated.

Keeping them separate is deliberate. A gear needs involute teeth to be looked
at, meshed against a neighbour, or exported; it does not need forty teeth of
contact geometry to sit on a shaft, and giving it that would cost more than it
returns. So the teeth go in the display mesh, the hub goes in the solids, and
each is honest about its own job.

This module is the join. ``modelled`` takes a feature tree and a part that was
already built from primitives, and returns the part with the kernel's mesh
attached. When no kernel is available it returns the part untouched -- the
catalogue has to keep working on a machine with no OpenCascade, and a part that
raises because it could not be beautiful is worse than a part that is blocky.

The rule for what belongs here: a feature is worth modelling when it is already
a number in the spec. A NEMA frame knows its bolt circle, a T-slot profile
knows its slot width, a gear knows its module and tooth count. Those are not
artistic choices, and drawing a part without them is throwing away data the
catalogue already had -- which is exactly what every builder here used to do.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

from .catalogue import CatalogPart
from .features import Feature, PartDesign
from .sketch import Loop, Sketch, circle, polygon, rounded_rectangle

#: Set false to skip every kernel build -- used by tests that care about
#: primitive geometry, and by anyone who wants the catalogue to stay cheap.
ENABLED = True


def _kernel_available() -> bool:
    try:
        from .features import _load_cadquery

        _load_cadquery()
    except Exception:
        return False
    return True


@gated("physical_agent.hardware.detail.modelled")
def modelled(
    part: CatalogPart,
    design: PartDesign,
    *,
    builder: str = "",
    parameters: dict[str, Any] | None = None,
) -> CatalogPart:
    """Attach the kernel's geometry to a part built from primitives.

    The part keeps its own id, ports, solids and mass. Only the display mesh
    changes, plus a note in ``parameters`` saying where the shape came from --
    so a part that silently fell back to primitives can be told from one that
    did not, which matters when a render looks wrong.
    """

    # Recorded whether or not the kernel is available: it is what lets a
    # reloaded document rebuild this part's geometry, and a sample that calls
    # the builder directly (rather than going through the editor) would
    # otherwise carry no record of what made it.
    if builder:
        part.parameters.setdefault("builder", builder)

    if not ENABLED or not _kernel_available():
        part.parameters.setdefault("display_geometry", "primitives")
        return part

    from .brep_cache import cached_build

    # ``cached_build`` already retries without edge breaks when a chamfer will
    # not take, and says so in the report.
    try:
        built, report = cached_build(design)
    except Exception as exc:  # noqa: BLE001 — kernel/tessellation must not kill catalogue
        part.parameters["display_geometry"] = "primitives"
        part.parameters["display_detail"] = f"kernel build failed: {exc}"
        return part
    if built is None or built.display_mesh is None:
        part.parameters["display_geometry"] = "primitives"
        part.parameters["display_detail"] = f"kernel build failed: {report.failure}"
        return part
    if report.failure:
        part.parameters["display_detail"] = report.failure

    part.display_mesh = built.display_mesh
    part.parameters["display_geometry"] = "brep"
    part.parameters["display_triangles"] = len(built.display_mesh.triangles)
    # The modelled volume is the honest one. Reporting it next to the collision
    # primitives' volume is how the gap between them stays visible instead of
    # being averaged into a number nobody can check.
    part.parameters["modelled_volume_m3"] = report.volume_m3
    if parameters:
        part.parameters.update(parameters)
    return part


def rehydrate_modelled_meshes(assembly: Any) -> int:
    """Rebuild kernel geometry for catalogue parts after a document is loaded.

    ``display_mesh`` is excluded from serialisation so documents stay small and
    content hashes stay independent of how a given kernel version tessellates.
    The cost is that a part reloads carrying only its collision primitives --
    so a design saved with real involute teeth came back as a faceted disc, and
    the reloaded document rendered differently from the one that was saved.
    That is the sort of difference nobody notices until they are comparing two
    screenshots and cannot account for it.

    The builder and its parameters *are* in the document, so the geometry is
    reproducible: rebuild the part and lift its mesh across. ``brep_cache``
    makes this a few milliseconds per part after the first time.

    Returns the number of parts restored. Failures are skipped rather than
    raised -- a machine with no kernel should still open the document, with
    parts that are visibly blocky rather than absent.
    """

    if not ENABLED or not _kernel_available():
        return 0

    from .editor import make_part

    restored = 0
    for instance in getattr(assembly, "instances", []):
        part = instance.part
        if part.display_mesh is not None and part.display_mesh.triangles:
            continue
        builder = part.parameters.get("builder")
        if not builder:
            continue
        if builder == "propeller" and part.solids:
            # ``propeller()`` sets its display mesh to exactly the union of its
            # visual solids, and those solids are saved. Without this a
            # propeller reloaded as its swept-disk proxy, so a reopened design
            # checked different overlaps than the one that was verified.
            from .solids import combine

            part.display_mesh = combine(
                item.mesh() for item in part.solids if not item.subtractive
            )
            restored += 1
            continue
        # Rebuild when we know how. Older documents omit display_geometry even
        # though the builder now attaches BREP — a missing flag is not evidence
        # the part should stay an AABB proxy on reopen.
        known = str(builder).startswith("spec:") or str(builder) in _BUILDER_INPUTS
        if not known and part.parameters.get("display_geometry") != "brep":
            continue
        try:
            if str(builder).startswith("spec:"):
                # A dimension-table part rebuilds from its row. Any dimension
                # the designer overrode was recorded under a ``dim_`` prefix,
                # so it has to be replayed or the part reloads at stock size.
                arguments = {
                    key[4:]: value for key, value in part.parameters.items()
                    if key.startswith("dim_")
                    and isinstance(value, (int, float))
                    and not isinstance(value, bool)
                }
            else:
                # The builder's own inputs were recorded when the part was made.
                arguments = {
                    key: value for key, value in part.parameters.items()
                    if key in _BUILDER_INPUTS.get(str(builder), ())
                }
            arguments = _coerce_rehydrate_args(str(builder), arguments, part)
            rebuilt = make_part(str(builder), arguments)
        except Exception:
            continue
        if rebuilt.display_mesh is not None and rebuilt.display_mesh.triangles:
            part.display_mesh = rebuilt.display_mesh
            part.parameters["display_geometry"] = rebuilt.parameters.get(
                "display_geometry", "brep"
            )
            if "display_triangles" in rebuilt.parameters:
                part.parameters["display_triangles"] = rebuilt.parameters[
                    "display_triangles"
                ]
            restored += 1
    return restored


#: Which recorded parameters are actually builder arguments. Everything else in
#: ``parameters`` is output -- measured mass, triangle counts, notes -- and
#: passing those back in would fail the call.
_BUILDER_INPUTS: dict[str, tuple[str, ...]] = {
    "tslot_extrusion": ("profile", "length_m"),
    "spur_gear": ("teeth", "module_m", "face_width_m", "bore_m"),
    "gt2_pulley": ("teeth", "bore_m"),
    "chain_sprocket": ("chain", "teeth"),
    "joining_plate": ("shape", "profile", "thickness_m"),
    "motor_mount_plate": ("frame", "profile", "thickness_m"),
    "linear_rail": ("length_m", "series"),
    "linear_carriage": ("series",),
    "ball_screw": ("length_m", "designation"),
    "ball_screw_nut": ("designation",),
    "stepper_motor": ("frame", "body_length_m"),
    "flexible_coupling": ("bore_a_m", "bore_b_m"),
    "ball_bearing": ("designation",),
    "linear_shaft": ("length_m", "diameter_m"),
    "linear_bushing": ("series",),
    "shaft_support": ("bore_m",),
    "idler_pulley": ("bore_m", "toothed", "teeth"),
    "corner_bracket": ("size_m",),
    "socket_head_screw": ("size", "length_m"),
    "hex_nut": ("size",),
    "tee_nut": ("size", "profile"),
    "washer": ("size",),
    "nyloc_nut": ("size",),
    "heat_set_insert": ("size",),
}


def _coerce_rehydrate_args(
    builder: str, arguments: dict[str, Any], part: CatalogPart
) -> dict[str, Any]:
    """Repair args from older documents that collided with spec keys."""

    fixed = dict(arguments)
    if builder == "stepper_motor":
        frame = fixed.get("frame")
        if isinstance(frame, (int, float)):
            from .catalogue import NEMA_FRAMES

            match = next(
                (
                    name
                    for name, spec in NEMA_FRAMES.items()
                    if abs(float(spec["frame"]) - float(frame)) < 1e-9
                ),
                None,
            )
            if match is None:
                # Fallback: id like stepper_nema17
                token = str(part.id).lower().replace("stepper_", "")
                for name in NEMA_FRAMES:
                    if name.lower() in token:
                        match = name
                        break
            if match is not None:
                fixed["frame"] = match
    return fixed


def bolt_circle(
    count: int,
    circle_diameter_m: float,
    hole_diameter_m: float,
    *,
    phase_rad: float = math.pi / 4.0,
) -> list[dict[str, float]]:
    """Holes on a bolt circle, as ``hole`` feature entries.

    Phase defaults to 45 degrees because that is where a NEMA frame's holes
    sit: on the diagonals of the square, not on its axes.
    """

    radius = circle_diameter_m / 2.0
    return [
        {
            "diameter_m": hole_diameter_m,
            "x_m": radius * math.cos(phase_rad + index * 2.0 * math.pi / count),
            "y_m": radius * math.sin(phase_rad + index * 2.0 * math.pi / count),
            "designation": f"{hole_diameter_m * 1000:.1f} mm clearance",
        }
        for index in range(count)
    ]


def hole_grid(
    positions: list[tuple[float, float]],
    hole_diameter_m: float,
    *,
    offset: tuple[float, float] = (0.0, 0.0),
) -> list[dict[str, float]]:
    """Holes at stated positions -- a published mounting pattern, verbatim."""

    return [
        {
            "diameter_m": hole_diameter_m,
            "x_m": x + offset[0],
            "y_m": y + offset[1],
            "designation": f"{hole_diameter_m * 1000:.1f} mm clearance",
        }
        for x, y in positions
    ]


def slot_loop(
    length_m: float, width_m: float, *, centre: tuple[float, float] = (0.0, 0.0)
) -> Loop:
    """An obround slot: the shape a bolt slides along, not a rectangle."""

    half = max(length_m - width_m, 0.0) / 2.0
    radius = width_m / 2.0
    points: list[tuple[float, float]] = []
    for index in range(13):
        angle = -math.pi / 2.0 + math.pi * index / 12.0
        points.append(
            (centre[0] + half + radius * math.cos(angle),
             centre[1] + radius * math.sin(angle))
        )
    for index in range(13):
        angle = math.pi / 2.0 + math.pi * index / 12.0
        points.append(
            (centre[0] - half + radius * math.cos(angle),
             centre[1] + radius * math.sin(angle))
        )
    return polygon(points)


def plate_design(
    part_id: str,
    name: str,
    width_m: float,
    depth_m: float,
    thickness_m: float,
    *,
    material: str = "6061-T6 aluminium",
    colour_hex: str = "#C3CAD2",
    corner_radius_m: float = 0.0,
    holes: list[dict[str, float]] | None = None,
    slots: list[Loop] | None = None,
    bore_m: float = 0.0,
    edge_chamfer_m: float = 0.0,
) -> PartDesign:
    """A plate with the features a plate has: holes, slots, a bore, a chamfer.

    This is the single most common shape in the catalogue and the one that read
    worst -- a mount plate is a rectangle *with a bolt pattern in it*, and the
    pattern is what tells you which motor it fits.
    """

    radius = corner_radius_m or min(width_m, depth_m) * 0.08
    outline = rounded_rectangle(width_m, depth_m, radius)
    inner: list[Loop] = []
    if bore_m > 0:
        inner.append(circle(bore_m / 2.0))
    if slots:
        inner.extend(slots)

    features: list[Feature] = [
        Feature(id="pad", kind="pad", sketch="plate", depth_m=thickness_m)
    ]
    if holes:
        features.append(Feature(id="holes", kind="hole", holes=list(holes)))
    if edge_chamfer_m > 0:
        features.append(
            Feature(id="break_edges", kind="chamfer", radius_m=edge_chamfer_m)
        )

    return PartDesign(
        id=part_id,
        name=name,
        material=material,
        colour_hex=colour_hex,
        sketches=[Sketch(id="plate", outer=outline, inner=inner)],
        features=features,
    )


def turned_design(
    part_id: str,
    name: str,
    outer_m: float,
    bore_m: float,
    length_m: float,
    *,
    material: str = "carbon steel",
    colour_hex: str = "#AEB6BF",
    chamfer_m: float = 0.0,
    profile: Loop | None = None,
) -> PartDesign:
    """A turned or bored ring: bushings, collars, spacers, pulley blanks."""

    outer_loop = profile or circle(outer_m / 2.0)
    inner = [circle(bore_m / 2.0)] if bore_m > 0 else []
    features: list[Feature] = [
        Feature(id="pad", kind="pad", sketch="ring", depth_m=length_m)
    ]
    if chamfer_m > 0:
        features.append(Feature(id="break_edges", kind="chamfer", radius_m=chamfer_m))
    return PartDesign(
        id=part_id,
        name=name,
        material=material,
        colour_hex=colour_hex,
        sketches=[Sketch(id="ring", outer=outer_loop, inner=inner)],
        features=features,
    )


__all__ = [
    "ENABLED",
    "bolt_circle",
    "hole_grid",
    "modelled",
    "plate_design",
    "slot_loop",
    "turned_design",
]
