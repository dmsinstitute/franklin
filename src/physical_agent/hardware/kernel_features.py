"""Loft, fillet and shell — the operations that separate a model from a mock-up.

Franklin builds parts by unioning and cutting primitives. That is enough to be
dimensionally right and not enough to look like anything: a fuselage assembled
from twelve stacked cylinders is visibly twelve stacked cylinders, and no part
anywhere has a rounded edge, because there was no operation that could make one.

The kernel underneath (OpenCascade, through cadquery) has had these operations
all along. This module exposes the three that matter for the parts Franklin
actually generates:

**Loft** turns a list of cross-sections into one continuous surface. A body
described by stations — width and height at each — becomes a smooth hull
instead of a stack of discs. This is the operation a swept fuselage, a tapered
boom and a blended nacelle all want.

**Fillet** rounds edges. Every printed part has them, every moulded part needs
them for release, and their absence is most of what makes constructive geometry
read as programmer art. It is also the operation most likely to fail: a radius
larger than the local geometry can carry throws, and OCCT throws for the whole
solid rather than the offending edge.

**Shell** hollows a body to a wall thickness, following the outer surface. The
alternative — cutting a scaled copy of the outer shape — is what this codebase
does today, and it produces a wall that is only roughly constant.

Every operation degrades rather than raises. A fillet that will not build comes
back as the unfilleted solid with the reason recorded, because a part that is
slightly angular is usable and a part that failed to build is not. What none of
them do is change what the part *is*: these run on display geometry, and the
collision proxy, the mass and the digests are computed from the primitives as
before.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .solids import Mesh, Solid, Transform

#: Tessellation tolerance, metres. Fine enough that a filleted edge reads as
#: curved at viewport scale without producing meshes nobody can load.
TESSELLATION_M = 0.0004

SectionShape = Literal["ellipse", "rectangle", "rounded_rectangle", "airfoil"]


class Section(BaseModel):
    """One cross-section of a lofted body, at a station along its axis."""

    model_config = ConfigDict(extra="forbid")

    #: Distance along the loft axis, metres.
    station_m: float
    width_m: float
    height_m: float
    shape: SectionShape = "ellipse"
    #: Corner radius for ``rounded_rectangle``, metres.
    corner_m: float = 0.004
    #: Vertical offset of this section, so a body can have a curved spine.
    rise_m: float = 0.0
    #: Rotation of this section about the loft axis, degrees. Twist is what
    #: makes a propeller a propeller: without it a blade is a flat paddle, and
    #: no amount of taper hides that.
    twist_deg: float = 0.0
    #: Chordwise offset, metres. A blade's sections are not stacked on their
    #: leading edges; sweeping them is what gives a rotor its curved planform.
    sweep_m: float = 0.0
    #: Maximum thickness as a fraction of chord, for ``airfoil`` sections.
    thickness_ratio: float = 0.12
    #: Maximum camber as a fraction of chord.
    camber_ratio: float = 0.04

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class KernelReport(BaseModel):
    """What the kernel managed, and what it refused."""

    model_config = ConfigDict(extra="forbid")

    built: bool = False
    operations: list[str] = Field(default_factory=list)
    #: Operations that were asked for and could not be done, with the reason.
    degraded: list[str] = Field(default_factory=list)
    volume_m3: float = 0.0
    triangle_count: int = 0
    kernel_version: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class CadUnavailable(RuntimeError):
    """No kernel. An environment problem, not a modelling one."""


def _load_cadquery() -> Any:
    try:
        import cadquery as cq
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise CadUnavailable(
            "loft, fillet and shell need the cadquery kernel; install the "
            "'cad' extra. The part keeps its primitive geometry until then"
        ) from exc
    return cq


def _airfoil_points(section: Section, samples: int = 24) -> list[tuple[float, float]]:
    """A cambered aerofoil outline, upper surface then lower, closed.

    A NACA four-digit thickness distribution on a circular-arc camber line.
    Not a performance aerofoil — chosen because it is defined in closed form,
    so a blade section is reproducible rather than drawn by eye — and the
    section that gets lofted is the one whose chord and twist the caller asked
    for.
    """

    chord = section.width_m
    thickness = section.thickness_ratio
    camber = section.camber_ratio

    upper: list[tuple[float, float]] = []
    lower: list[tuple[float, float]] = []
    for index in range(samples + 1):
        fraction = index / samples
        # NACA 00xx half-thickness.
        half = (
            5.0 * thickness * chord * (
                0.2969 * math.sqrt(fraction)
                - 0.1260 * fraction
                - 0.3516 * fraction**2
                + 0.2843 * fraction**3
                - 0.1015 * fraction**4
            )
        )
        # Circular-arc camber line.
        rise = 4.0 * camber * chord * fraction * (1.0 - fraction)
        station = fraction * chord - chord / 2.0
        upper.append((station, rise + half))
        lower.append((station, rise - half))
    return upper + list(reversed(lower[:-1]))


def _profile(cq: Any, workplane: Any, section: Section) -> Any:
    """Draw one section's outline on the current workplane."""

    if section.shape == "airfoil":
        points = _airfoil_points(section)
        angle = math.radians(section.twist_deg)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        placed = [
            (
                x * cos_a - y * sin_a + section.sweep_m,
                x * sin_a + y * cos_a + section.rise_m,
            )
            for x, y in points
        ]
        return workplane.polyline(placed).close()
    if section.shape == "ellipse":
        return workplane.ellipse(section.width_m / 2.0, section.height_m / 2.0)
    if section.shape == "rounded_rectangle":
        radius = min(
            section.corner_m, section.width_m / 2.1, section.height_m / 2.1
        )
        if radius <= 1e-5:
            return workplane.rect(section.width_m, section.height_m)
        # Drawn as an explicit closed polyline rather than by filleting the
        # vertices of a rect. ``Workplane.fillet`` rounds the edges of a SOLID;
        # applied to a flat sketch there is no solid on the stack, so the loft
        # that consumed this profile failed with an error naming the stack and
        # not the section — which is why every rounded-rectangle loft in this
        # codebase failed while ellipse and airfoil worked.
        half_w = section.width_m / 2.0 - radius
        half_h = section.height_m / 2.0 - radius
        steps = 6
        points: list[tuple[float, float]] = []
        for index, (cx, cy, start) in enumerate((
                (half_w, half_h, 0.0), (-half_w, half_h, math.pi / 2.0),
                (-half_w, -half_h, math.pi), (half_w, -half_h, 3 * math.pi / 2.0))):
            for step in range(steps + 1):
                angle = start + (math.pi / 2.0) * step / steps
                points.append((cx + radius * math.cos(angle),
                               cy + radius * math.sin(angle)))
        angle = math.radians(section.twist_deg)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        placed = [(x * cos_a - y * sin_a + section.sweep_m,
                   x * sin_a + y * cos_a + section.rise_m) for x, y in points]
        return workplane.polyline(placed).close()
    return workplane.rect(section.width_m, section.height_m)


def _loft_body_uncached(
    sections: list[Section],
    *,
    ruled: bool = False,
    fillet_m: float = 0.0,
    shell_m: float = 0.0,
    axis: Literal["x", "y", "z"] = "z",
    tessellation_m: float = TESSELLATION_M,
) -> tuple[Mesh | None, KernelReport]:
    """Loft a smooth body through ordered cross-sections.

    ``ruled=False`` gives a smoothly blended surface; ``True`` gives straight
    transitions between sections, which is what you want for a faceted panel.

    ``fillet_m`` and ``shell_m`` are applied after the loft when they are
    positive. Both are attempted independently, so a fillet that will not build
    does not cost you the shell.
    """

    report = KernelReport()
    ordered = sorted(sections, key=lambda item: item.station_m)
    if len(ordered) < 2:
        report.degraded.append("a loft needs at least two sections")
        return None, report
    if any(item.width_m <= 0 or item.height_m <= 0 for item in ordered):
        report.degraded.append("every section needs positive width and height")
        return None, report

    cq = _load_cadquery()
    report.kernel_version = str(getattr(cq, "__version__", "unknown"))

    try:
        # Sections are drawn on XY planes stacked along +Z, because that is
        # what a workplane offset means. Booms and fuselages are modelled along
        # +X, so the finished body is rotated onto the requested axis rather
        # than leaving every caller to do it — and leaving the default at "z"
        # would have made this function's own docstring wrong.
        work = cq.Workplane("XY")
        first = ordered[0]
        work = _profile(cq, work.workplane(offset=0.0), first)
        for previous, item in zip(ordered, ordered[1:], strict=False):
            step = item.station_m - previous.station_m
            work = _profile(cq, work.workplane(offset=step), item)
        body = work.loft(ruled=ruled)
        report.operations.append(
            f"loft({len(ordered)} sections, ruled={ruled}, axis={axis})"
        )
    except Exception as exc:
        report.degraded.append(f"loft failed: {type(exc).__name__}: {exc}")
        return None, report

    # Shell and fillet run *before* the axis rotation. ``faces(">Z")`` picks
    # the face at the top of the loft, which is only the open end while the
    # body still stands along +Z; rotating first made that selector grab a
    # flank and the shell threw for every fuselage.
    if shell_m > 0:
        try:
            body = body.faces(">Z").shell(-abs(shell_m))
            report.operations.append(f"shell({shell_m * 1000:.2f} mm)")
        except Exception as exc:
            report.degraded.append(
                f"shell failed, body left solid: {type(exc).__name__}: {exc}"
            )

    if fillet_m > 0:
        try:
            body = body.edges().fillet(abs(fillet_m))
            report.operations.append(f"fillet({fillet_m * 1000:.2f} mm)")
        except Exception as exc:
            # Very common and not fatal: a radius the local geometry cannot
            # carry throws for the whole solid. An angular part is usable.
            report.degraded.append(
                f"fillet failed, edges left sharp: {type(exc).__name__}: {exc}"
            )

    if axis == "x":
        body = body.rotate((0, 0, 0), (0, 1, 0), 90)
    elif axis == "y":
        body = body.rotate((0, 0, 0), (1, 0, 0), -90)

    return _tessellate(body, report, tessellation_m)


def fillet_edges(
    body: Any, radius_m: float, *, tessellation_m: float = TESSELLATION_M
) -> tuple[Mesh | None, KernelReport]:
    """Round every edge of an existing kernel body."""

    report = KernelReport(kernel_version="cadquery")
    try:
        rounded = body.edges().fillet(abs(radius_m))
        report.operations.append(f"fillet({radius_m * 1000:.2f} mm)")
    except Exception as exc:
        report.degraded.append(f"fillet failed: {type(exc).__name__}: {exc}")
        rounded = body
    return _tessellate(rounded, report, tessellation_m)


def _tessellate(
    body: Any, report: KernelReport, tolerance: float
) -> tuple[Mesh | None, KernelReport]:
    """Turn a kernel solid into the triangle mesh Franklin draws."""

    try:
        shape = body.val()
        report.volume_m3 = float(shape.Volume())
        vertices, triangles = shape.tessellate(tolerance)
    except Exception as exc:
        report.degraded.append(f"tessellation failed: {type(exc).__name__}: {exc}")
        return None, report

    mesh = Mesh(
        vertices=[(float(v.x), float(v.y), float(v.z)) for v in vertices],
        triangles=[tuple(int(i) for i in tri) for tri in triangles],
    )
    report.triangle_count = mesh.triangle_count
    report.built = True
    return mesh, report


def fuselage_sections(
    *,
    length_m: float,
    width_m: float,
    height_m: float,
    nose_fraction: float = 0.40,
    count: int = 9,
) -> list[Section]:
    """Stations for a camera-multirotor hull: blunt nose, shoulder, tapered tail.

    Returned rather than lofted so a caller can adjust one station without
    reimplementing the profile — which is how a body stops being generic.
    """

    sections: list[Section] = []
    for index in range(count):
        fraction = index / (count - 1)
        if fraction <= nose_fraction:
            local = fraction / max(nose_fraction, 1e-6)
            profile = math.sin(local * math.pi / 2.0) ** 0.55
        else:
            local = (fraction - nose_fraction) / max(1.0 - nose_fraction, 1e-6)
            profile = math.cos(local * math.pi / 2.0) ** 0.5
        profile = max(profile, 0.12)
        sections.append(
            Section(
                station_m=length_m * fraction,
                width_m=width_m * profile,
                height_m=height_m * (0.55 + 0.45 * profile),
                shape="ellipse",
            )
        )
    return sections


def boom_sections(
    *, length_m: float, root_m: float, tip_m: float, count: int = 5
) -> list[Section]:
    """Stations for a tapered boom, root to tip."""

    return [
        Section(
            station_m=length_m * index / (count - 1),
            width_m=root_m + (tip_m - root_m) * index / (count - 1),
            height_m=root_m + (tip_m - root_m) * index / (count - 1),
            shape="ellipse",
        )
        for index in range(count)
    ]


def lofted_propeller_mesh(
    *,
    diameter_m: float,
    pitch_m: float,
    blade_count: int = 2,
    hub_radius_m: float = 0.024,
    hub_height_m: float = 0.014,
    root_chord_ratio: float = 0.17,
    tip_taper: float = 0.55,
    sections_per_blade: int = 9,
    fillet_m: float = 0.0,
    tessellation_m: float = TESSELLATION_M,
) -> tuple[Mesh | None, KernelReport]:
    """A propeller whose blades are lofted aerofoils, not stacked slabs.

    Each blade is a loft through twisted aerofoil sections whose blade angle
    follows the published pitch — ``atan(pitch / 2*pi*r)`` — so the twist is the
    geometry the box claims rather than a look. The blades are unioned onto a
    hub in the kernel, which is what makes the result one continuous surface
    instead of a pile of parts sharing a bounding box.

    Still display geometry: no aerodynamic property follows from it, and the
    thrust comes from the performance record as before.
    """

    report = KernelReport()
    radius = diameter_m / 2.0
    if radius <= hub_radius_m:
        report.degraded.append("hub radius is not smaller than the propeller radius")
        return None, report

    cq = _load_cadquery()
    report.kernel_version = str(getattr(cq, "__version__", "unknown"))

    try:
        body = cq.Workplane("XY").circle(hub_radius_m).extrude(hub_height_m)
        for blade in range(blade_count):
            bearing = 360.0 * blade / blade_count
            sections: list[Section] = []
            for index in range(sections_per_blade):
                fraction = index / (sections_per_blade - 1)
                station = hub_radius_m + (radius - hub_radius_m) * fraction
                chord = (
                    radius * root_chord_ratio
                    * (1.0 - tip_taper * fraction)
                    * math.sqrt(max(0.05, 1.0 - fraction**4))
                )
                sections.append(
                    Section(
                        station_m=station,
                        width_m=chord,
                        height_m=chord * 0.12,
                        shape="airfoil",
                        twist_deg=math.degrees(
                            math.atan2(pitch_m, 2.0 * math.pi * max(station, 1e-4))
                        ),
                        thickness_ratio=0.11,
                        camber_ratio=0.045,
                        sweep_m=radius * 0.06 * fraction**2,
                    )
                )
            work = cq.Workplane("XY")
            work = _profile(cq, work.workplane(offset=sections[0].station_m),
                            sections[0])
            for previous, item in zip(sections, sections[1:], strict=False):
                work = _profile(
                    cq, work.workplane(offset=item.station_m - previous.station_m),
                    item,
                )
            blade_body = work.loft(ruled=False)
            # Lay the blade down along +X, then swing it to its bearing.
            blade_body = blade_body.rotate((0, 0, 0), (0, 1, 0), 90)
            blade_body = blade_body.rotate((0, 0, 0), (0, 0, 1), bearing)
            body = body.union(blade_body)
        report.operations.append(
            f"lofted_propeller({blade_count} blades, {sections_per_blade} sections)"
        )
    except Exception as exc:
        report.degraded.append(f"propeller loft failed: {type(exc).__name__}: {exc}")
        return None, report

    if fillet_m > 0:
        try:
            body = body.edges().fillet(abs(fillet_m))
            report.operations.append(f"fillet({fillet_m * 1000:.2f} mm)")
        except Exception as exc:
            report.degraded.append(
                f"fillet failed, edges left sharp: {type(exc).__name__}: {exc}"
            )

    return _tessellate(body, report, tessellation_m)


def section_proxy_solids(
    sections: list[Section],
    *,
    axis: Literal["x", "y", "z"] = "z",
    colour: str = "#C9CDD2",
    material: str = "nylon",
) -> list[Solid]:
    """Primitive solids approximating a lofted body, for collision and mass.

    A lofted part carries its surface as a display mesh, and a display mesh is
    excluded from documents and ignored by the collision proxy. Giving a part
    *only* a loft therefore leaves it with no collision geometry, no geometric
    mass and no bounds — which does not merely degrade those, it places the
    part at the origin, because an empty mesh has empty bounds.

    So the loft is the surface and these are the substance: one short cylinder
    per section pair, sized to the larger of the two, which is the conservative
    direction for a proxy.
    """

    ordered = sorted(sections, key=lambda item: item.station_m)
    rotation = {
        "x": (0.0, math.pi / 2, 0.0),
        "y": (-math.pi / 2, 0.0, 0.0),
        "z": (0.0, 0.0, 0.0),
    }[axis]

    solids: list[Solid] = []
    for previous, item in zip(ordered, ordered[1:], strict=False):
        length = item.station_m - previous.station_m
        if length <= 0:
            continue
        radius = max(previous.width_m, item.width_m, previous.height_m,
                     item.height_m) / 2.0
        centre = previous.station_m + length / 2.0
        offset = {
            "x": (centre, 0.0, 0.0),
            "y": (0.0, centre, 0.0),
            "z": (0.0, 0.0, centre),
        }[axis]
        solids.append(
            Solid(
                shape="cylinder", radius_m=radius, height_m=length, segments=20,
                color_hex=colour, material=material,
                transform=Transform(position_m=offset,
                                    rotation_euler_xyz_rad=rotation),
            )
        )
    return solids


__all__ = [
    "lofted_propeller_mesh",
    "section_proxy_solids",
    "TESSELLATION_M",
    "CadUnavailable",
    "KernelReport",
    "Section",
    "SectionShape",
    "boom_sections",
    "fillet_edges",
    "fuselage_sections",
    "loft_body",
]


#: Lofted bodies memoised by their definition. A four-legged machine builds the
#: same upper segment four times and the same lower one four times: sections are
#: identical and only the mount transform differs, so the kernel was asked for
#: the same B-rep four times and charged for it four times — at compile, and
#: again at every document load. Keyed on the full argument set, so a changed
#: wall or a moved station is a miss rather than a stale hit.
_LOFT_CACHE: dict[str, Any] = {}
_LOFT_STATS = {"hits": 0, "misses": 0}


def loft_cache_stats() -> dict[str, int]:
    """Hits and misses, so the saving is measurable rather than asserted."""

    return dict(_LOFT_STATS)


def loft_body(
    sections: list[Section],
    *,
    ruled: bool = False,
    fillet_m: float = 0.0,
    shell_m: float = 0.0,
    axis: Literal["x", "y", "z"] = "z",
    tessellation_m: float = TESSELLATION_M,
) -> tuple[Mesh | None, KernelReport]:
    """Loft through ordered cross-sections, reusing an identical earlier build."""

    import json as _json

    key = _json.dumps({"s": [item.as_dict() for item in sections],
                       "r": ruled, "f": fillet_m, "sh": shell_m,
                       "a": axis, "t": tessellation_m}, sort_keys=True)
    hit = _LOFT_CACHE.get(key)
    if hit is not None:
        _LOFT_STATS["hits"] += 1
        return hit
    _LOFT_STATS["misses"] += 1
    result = _loft_body_uncached(
        sections, ruled=ruled, fillet_m=fillet_m, shell_m=shell_m,
        axis=axis, tessellation_m=tessellation_m)
    _LOFT_CACHE[key] = result
    return result
