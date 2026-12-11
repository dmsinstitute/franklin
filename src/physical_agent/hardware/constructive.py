"""Real booleans over a primitive list, so link geometry can have holes in it.

Franklin already had a feature-tree modeller (:mod:`physical_agent.hardware.features`)
that cuts through OpenCascade. What it did not have was any way to *remove*
material from a link in the articulated-structure graph: links were a union of
parametric primitives and nothing else, so a bolt hole, a bearing bore, a
lightening pocket, or a counterbore could not be expressed at all. A structure
you could simulate was therefore never a structure you could machine.

This module closes that gap without introducing a second modelling language.
A :class:`~physical_agent.hardware.solids.Solid` now carries an ``operation``
of ``add`` or ``cut``; the same list that feeds the collision proxy and the
mass sampler is replayed here against the kernel, in order, to produce a real
B-rep body. What comes back is:

* the exact volume, so a bore that should remove 4.2 cm³ can be checked to have
  removed 4.2 cm³ rather than assumed to have;
* a tessellation of the true surface, which is what gets displayed, exported to
  STEP/STL, and used for the exact mass integral;
* a per-step record, so a cut that removed nothing — because it missed the
  body, or was placed in the wrong frame — is visible as a step that changed
  nothing instead of as a part that merely looks right.

Without a kernel this module refuses. It does not approximate a hole, for the
same reason ``features`` does not: a part whose holes are decorative is not a
part you can make. Callers that only need a conservative envelope keep using
``collision_mesh``, which is honest about being one.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .features import CadUnavailable, _load_cadquery
from .solids import Mesh, Solid

MM = 1000.0


class ConstructiveReport(BaseModel):
    """What the kernel actually did to the primitive list."""

    model_config = ConfigDict(extra="forbid")

    built: bool = False
    backend: str = "cadquery"
    kernel_version: str = ""
    volume_m3: float = 0.0
    #: Volume of the additive primitives alone, before any cut. The difference
    #: against ``volume_m3`` is how much material the cuts removed.
    additive_volume_m3: float = 0.0
    removed_volume_m3: float = 0.0
    triangle_count: int = 0
    steps: list[dict[str, Any]] = Field(default_factory=list)
    failure: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["physical_validation"] = False
        payload["ineffective_steps"] = [
            item["index"] for item in self.steps if not item["changed"]
        ]
        return payload


def _primitive(cq: Any, solid: Solid) -> Any:
    """One primitive as a CadQuery solid, placed by its own transform.

    Dimensions go to the kernel in millimetres because CadQuery's tolerances
    are tuned for that scale; a 3 mm hole expressed as 0.003 lands inside the
    default fuzzy-boolean tolerance and the cut silently does nothing.
    """

    shape = solid.shape
    if shape == "mesh":
        # A sculpted body is triangles. Sewing them into a shell and calling the
        # result a B-rep would produce a "solid" with thousands of planar faces
        # and no analytic surface anywhere, which every downstream consumer of
        # this function — fillets, sections, drill schedules — would then treat
        # as real geometry. Refusing is the honest answer; STL is the export
        # that actually fits a sculpted part.
        raise CadUnavailable(
            "a sculpted mesh has no B-rep: export it as STL, or rebuild the "
            "shape constructively if a STEP body is required"
        )
    if shape == "box":
        sx, sy, sz = (value * MM for value in solid.size_m)
        body = cq.Workplane("XY").box(sx, sy, sz, centered=True)
    elif shape == "sphere":
        body = cq.Workplane("XY").sphere(solid.radius_m * MM)
    elif shape == "cylinder":
        # ``both=True`` extrudes the given length either side of the plane, so
        # half the height gives a solid centred on its own origin — the same
        # convention every other primitive here uses.
        body = (
            cq.Workplane("XY")
            .circle(solid.radius_m * MM)
            .extrude(solid.height_m * MM / 2.0, both=True)
        )
    elif shape == "tube":
        outer = (
            cq.Workplane("XY")
            .circle(solid.radius_m * MM)
            .extrude(solid.height_m * MM / 2.0, both=True)
        )
        bore = (
            cq.Workplane("XY")
            .circle(solid.inner_radius_m * MM)
            .extrude(solid.height_m * MM, both=True)
        )
        body = outer.cut(bore)
    elif shape == "cone":
        # ``top_radius_m`` of zero (or absent) is a true cone; anything else is
        # a frustum. ``makeCone`` handles both from the base plane, so the base
        # starts half a height below the origin to stay centred.
        top = solid.top_radius_m if solid.top_radius_m is not None else 0.0
        body = cq.Workplane("XY").add(
            cq.Solid.makeCone(
                solid.radius_m * MM,
                top * MM,
                solid.height_m * MM,
                cq.Vector(0, 0, -solid.height_m * MM / 2.0),
            )
        )
    elif shape == "wedge":
        # Right triangular prism matching ``massprops._inside``: z runs 0..sz,
        # the hypotenuse falls from (-hx, sz) to (hx, 0).
        sx, sy, sz = (value * MM for value in solid.size_m)
        hx, hy = sx / 2.0, sy / 2.0
        profile = (
            cq.Workplane("XZ")
            .moveTo(-hx, 0.0)
            .lineTo(hx, 0.0)
            .lineTo(-hx, sz)
            .close()
        )
        # The XZ workplane's normal points along -Y, so the extrusion runs from
        # y=0 down to y=-sy; shifting up by half the width re-centres it on the
        # origin, matching the proxy mesh and the containment test.
        body = profile.extrude(sy).translate((0.0, hy, 0.0))
    else:  # pragma: no cover - ShapeKind is closed
        raise ValueError(f"no kernel builder for shape {shape!r}")

    rx, ry, rz = (
        math.degrees(value) for value in solid.transform.rotation_euler_xyz_rad
    )
    if abs(rx) > 1e-12:
        body = body.rotate((0, 0, 0), (1, 0, 0), rx)
    if abs(ry) > 1e-12:
        body = body.rotate((0, 0, 0), (0, 1, 0), ry)
    if abs(rz) > 1e-12:
        body = body.rotate((0, 0, 0), (0, 0, 1), rz)
    return body.translate(tuple(value * MM for value in solid.transform.position_m))


@gated("constructive.build_constructive_body")
def build_constructive_body(
    solids: list[Solid], *, tessellate: bool = True
) -> tuple[Mesh | None, ConstructiveReport]:
    """Replay an add/cut primitive list against the kernel.

    Returns the tessellated true surface and a report. Raises nothing for a
    modelling mistake — a failed boolean comes back as ``built=False`` with the
    reason — but does raise :class:`CadUnavailable` when there is no kernel at
    all, because that is an environment problem rather than a design one.
    """

    report = ConstructiveReport()
    additive = [item for item in solids if not item.subtractive]
    if not additive:
        report.failure = "a part made only of cuts has no material to remove from"
        return None, report
    if not any(item.subtractive for item in solids):
        report.failure = "no subtractive primitives; the primitive union is exact"
        return None, report

    cq = _load_cadquery()
    report.kernel_version = str(getattr(cq, "__version__", "unknown"))

    body: Any = None
    try:
        for index, solid in enumerate(solids):
            before = 0.0 if body is None else body.val().Volume()
            primitive = _primitive(cq, solid)
            if solid.subtractive:
                if body is None:
                    raise ValueError(
                        "the first primitive is a cut; there is nothing to "
                        "remove material from yet"
                    )
                body = body.cut(primitive)
            else:
                body = primitive if body is None else body.union(primitive)
                if index == 0:
                    before = 0.0
            after = body.val().Volume()
            report.steps.append(
                {
                    "index": index,
                    "shape": solid.shape,
                    "operation": solid.operation,
                    "volume_before_m3": before / MM**3,
                    "volume_after_m3": after / MM**3,
                    "volume_change_m3": (after - before) / MM**3,
                    "changed": abs(after - before) > 1e-15,
                }
            )
    except CadUnavailable:
        raise
    except Exception as exc:
        report.failure = f"{type(exc).__name__} on primitive {index}: {exc}"
        return None, report

    shape = body.val()
    report.volume_m3 = float(shape.Volume()) / MM**3
    report.additive_volume_m3 = sum(
        item["volume_change_m3"]
        for item in report.steps
        if item["operation"] == "add"
    )
    report.removed_volume_m3 = -sum(
        item["volume_change_m3"]
        for item in report.steps
        if item["operation"] == "cut"
    )

    if not tessellate:
        report.built = True
        return None, report

    from physical_agent.adapters.cad import _tessellate_shape_si

    from .cad_import import crease_split_mesh

    vertices, triangles = _tessellate_shape_si(shape)
    display = crease_split_mesh(
        [tuple(float(value) for value in row) for row in vertices],
        [(int(a), int(b), int(c)) for a, b, c in triangles],
    )
    report.triangle_count = display.triangle_count
    report.built = True
    return display, report


@gated("physical_agent.hardware.constructive.attach_constructive_display")
def attach_constructive_display(part: Any) -> bool:
    """Give a part with cuts a display mesh that actually shows them.

    ``collision_mesh`` ignores subtractive primitives on purpose — a union of
    primitive surfaces cannot represent a void, and a proxy that claims
    material the part does not have over-reports interference rather than
    under-reporting it. That is the right call for collision.

    What it is not right for is *drawing*. ``mesh()`` falls back to the
    collision proxy whenever no display mesh is attached, so the viewport
    inherited the proxy's void-blindness: every bore, pocket, hollow and louvre
    in the catalogue rendered as solid material. Parts came out looking like
    coloured boxes because, to the renderer, that is exactly what they were.

    This runs the same add/cut list through the kernel and attaches the result
    as ``display_mesh``. Collision, mass and digests are untouched: the proxy
    stays conservative and the mass path already honoured the cuts, so nothing
    that decides anything changes. Only what you see does.

    Returns whether a mesh was attached. A part with no cuts does not need one
    and is left alone.
    """

    if not any(item.subtractive for item in (part.solids or [])):
        return False
    try:
        mesh, report = build_constructive_body(part.solids)
    except Exception as exc:
        part.parameters["display_note"] = (
            f"constructive display unavailable ({type(exc).__name__}); the "
            "part draws as its primitive union, cuts not shown"
        )
        return False
    if mesh is None or not report.built:
        return False

    part.display_mesh = mesh
    part.parameters.update(
        {
            "display_status": "constructive_brep",
            "display_triangle_count": mesh.triangle_count,
            "constructive_removed_volume_m3": report.removed_volume_m3,
            "collision_note": (
                "collision remains the primitive union with voids filled; the "
                "display mesh shows the cuts"
            ),
        }
    )
    return True


def mesh_is_closed(mesh: Mesh) -> bool:
    """Whether a tessellation really bounds a solid, checked not assumed.

    Welds at a micron: OpenCascade tessellates adjacent faces independently and
    their shared vertices land microns apart, so a nanometre tolerance leaves a
    seam and refuses the exact mass integral to a perfectly good body. A micron
    is three orders below the tessellation deflection, so it cannot merge a
    real feature.
    """

    try:
        from .stl_import import inspect_mesh

        return bool(inspect_mesh(mesh, tol_m=1e-6).closed)
    except Exception:
        return False


__all__ = [
    "ConstructiveReport",
    "attach_constructive_display",
    "build_constructive_body",
    "mesh_is_closed",
]
