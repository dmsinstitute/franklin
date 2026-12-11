"""Sketches: closed 2D profiles that a feature tree can build solids from.

Franklin could place catalogue parts and parametric plates, and nothing else.
Anything the catalogue did not already contain had to be approximated out of
boxes and cylinders — which is why a bracket with a slot, a lever with a
non-rectangular outline, or any part with a shaped edge simply could not be
modelled.

A sketch is the missing primitive: an ordered loop of lines and arcs on a plane,
plus optional inner loops that become holes. It is deliberately a *plain data*
description, so it serialises into a document, diffs like the rest of a design,
and can have its dimensions driven by named parameters.

Nothing here builds geometry. The sketch knows its own area and centroid
analytically — which is what lets the solid a feature builds from it be checked
against something rather than merely inspected — and ``features.py`` turns it
into a body.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .solids import Transform

#: Sketch planes, given as the frame the 2D coordinates live in.
PLANES: dict[str, Transform] = {
    "XY": Transform(),
    "XZ": Transform(rotation_euler_xyz_rad=(math.pi / 2, 0.0, 0.0)),
    "YZ": Transform(rotation_euler_xyz_rad=(0.0, math.pi / 2, 0.0)),
}

#: How finely an arc is divided when a loop is flattened to a polygon.
ARC_SEGMENTS_PER_RADIAN = 12.0

#: Two sketch points closer than this are the same point.
WELD_TOLERANCE_M = 1e-9


class Segment(BaseModel):
    """One edge of a loop, starting where the previous one ended."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["line", "arc"] = "line"
    #: Where this segment ends, in sketch coordinates.
    to: tuple[float, float]
    #: Arc bulge: the signed sagitta as a fraction of the chord. Positive bows
    #: left of the chord direction. Zero is a straight line, which is why a
    #: line and an arc can share one representation.
    bulge: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Loop(BaseModel):
    """A closed chain of segments."""

    model_config = ConfigDict(extra="forbid")

    start: tuple[float, float]
    segments: list[Segment] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_closed(self) -> Loop:
        if len(self.segments) < 2:
            raise ValueError(
                "a loop needs at least two segments to enclose an area"
            )
        end = self.segments[-1].to
        if math.dist(end, self.start) > 1e-7:
            raise ValueError(
                f"loop is not closed: it starts at {self.start} and ends at "
                f"{end}. Add a segment back to the start."
            )
        return self

    def points(self) -> list[tuple[float, float]]:
        """Flatten to a polygon, subdividing arcs by their sweep."""

        result: list[tuple[float, float]] = [self.start]
        cursor = self.start
        for segment in self.segments:
            if segment.kind == "line" or abs(segment.bulge) < 1e-12:
                result.append(segment.to)
            else:
                result.extend(_arc_points(cursor, segment.to, segment.bulge))
            cursor = segment.to
        # The closing point duplicates the start; drop it for area maths.
        if math.dist(result[-1], result[0]) <= WELD_TOLERANCE_M:
            result.pop()
        return result

    def chord_points(self) -> list[tuple[float, float]]:
        """Segment endpoints only, with arcs replaced by their chords."""

        return [self.start, *[segment.to for segment in self.segments[:-1]]]

    def signed_area(self) -> float:
        """Exact enclosed area. Positive is counter-clockwise.

        Shoelace over the chord polygon, plus the exact circular-segment area
        each arc adds or removes. Flattening arcs and taking the shoelace of
        the result is off by 0.1% on a circle, which is fine for drawing and
        not fine for checking that a solid built from this sketch has the
        volume it should.
        """

        points = self.chord_points()
        total = 0.0
        for index, (x0, y0) in enumerate(points):
            x1, y1 = points[(index + 1) % len(points)]
            total += x0 * y1 - x1 * y0
        area = total / 2.0

        cursor = self.start
        for segment in self.segments:
            if segment.kind == "arc" and abs(segment.bulge) > 1e-12:
                area += _arc_segment_area(cursor, segment.to, segment.bulge)
            cursor = segment.to
        return area

    def centroid(self) -> tuple[float, float]:
        points = self.points()
        area = self.signed_area()
        if abs(area) < 1e-15:
            average = np.asarray(points, dtype=float).mean(axis=0)
            return (float(average[0]), float(average[1]))
        cx = cy = 0.0
        for index, (x0, y0) in enumerate(points):
            x1, y1 = points[(index + 1) % len(points)]
            cross = x0 * y1 - x1 * y0
            cx += (x0 + x1) * cross
            cy += (y0 + y1) * cross
        return (cx / (6.0 * area), cy / (6.0 * area))

    def is_self_intersecting(self) -> bool:
        """Whether any two non-adjacent edges cross.

        A self-intersecting profile has no well-defined inside, so extruding
        it produces a solid whose volume means nothing. Better to refuse it
        than to build something that looks plausible.
        """

        points = self.points()
        count = len(points)
        for i in range(count):
            a1, a2 = points[i], points[(i + 1) % count]
            for j in range(i + 1, count):
                if j == i or (j + 1) % count == i or j == (i + 1) % count:
                    continue
                b1, b2 = points[j], points[(j + 1) % count]
                if _segments_cross(a1, a2, b1, b2):
                    return True
        return False


class Sketch(BaseModel):
    """An outer profile with optional inner loops, on a plane."""

    model_config = ConfigDict(extra="forbid")

    id: str
    plane: Literal["XY", "XZ", "YZ"] = "XY"
    #: Offset of the sketch plane along its own normal.
    offset_m: float = 0.0
    outer: Loop
    inner: list[Loop] = Field(default_factory=list)

    def area_m2(self) -> float:
        """Enclosed area with inner loops removed."""

        return abs(self.outer.signed_area()) - sum(
            abs(loop.signed_area()) for loop in self.inner
        )

    def centroid_m(self) -> tuple[float, float]:
        outer_area = abs(self.outer.signed_area())
        cx, cy = self.outer.centroid()
        weight = outer_area
        x, y = cx * outer_area, cy * outer_area
        for loop in self.inner:
            area = abs(loop.signed_area())
            lx, ly = loop.centroid()
            x -= lx * area
            y -= ly * area
            weight -= area
        if abs(weight) < 1e-15:
            return (cx, cy)
        return (x / weight, y / weight)

    def frame(self) -> Transform:
        """The sketch plane as a world transform."""

        base = PLANES[self.plane]
        normal = base.matrix[:3, 2]
        return Transform(
            position_m=tuple(float(v) * self.offset_m for v in normal),
            rotation_euler_xyz_rad=base.rotation_euler_xyz_rad,
        )

    @gated("physical_agent.hardware.sketch.Sketch.validate_geometry")
    def validate_geometry(self) -> list[str]:
        """Problems that would make a solid built from this meaningless."""

        problems: list[str] = []
        if abs(self.outer.signed_area()) < 1e-12:
            problems.append("the outer loop encloses no area")
        if self.outer.is_self_intersecting():
            problems.append("the outer loop crosses itself")
        for index, loop in enumerate(self.inner):
            if loop.is_self_intersecting():
                problems.append(f"inner loop {index} crosses itself")
            if abs(loop.signed_area()) >= abs(self.outer.signed_area()):
                problems.append(
                    f"inner loop {index} is not smaller than the outer profile"
                )
        if self.area_m2() <= 0:
            problems.append(
                "the inner loops remove at least as much area as the profile "
                "encloses"
            )
        return problems

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["area_m2"] = self.area_m2()
        payload["centroid_m"] = list(self.centroid_m())
        payload["problems"] = self.validate_geometry()
        return payload


# ---------------------------------------------------------------- helpers --- #


def _arc_points(
    start: tuple[float, float], end: tuple[float, float], bulge: float
) -> list[tuple[float, float]]:
    """Points along an arc from ``start`` to ``end``, excluding the start."""

    chord = math.dist(start, end)
    if chord < WELD_TOLERANCE_M:
        return [end]
    # bulge = tan(theta/4) is the DXF convention, and it makes a half circle
    # exactly 1.0, which is a convenient thing to be able to type.
    theta = 4.0 * math.atan(bulge)
    radius = chord / (2.0 * math.sin(abs(theta) / 2.0))
    mid = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    direction = ((end[0] - start[0]) / chord, (end[1] - start[1]) / chord)
    normal = (-direction[1], direction[0])
    height = radius * math.cos(theta / 2.0)
    centre = (
        mid[0] + normal[0] * height * (1 if theta > 0 else -1),
        mid[1] + normal[1] * height * (1 if theta > 0 else -1),
    )
    start_angle = math.atan2(start[1] - centre[1], start[0] - centre[0])
    steps = max(2, int(abs(theta) * ARC_SEGMENTS_PER_RADIAN) + 1)
    points = []
    for index in range(1, steps + 1):
        angle = start_angle + theta * index / steps
        points.append(
            (centre[0] + radius * math.cos(angle),
             centre[1] + radius * math.sin(angle))
        )
    points[-1] = end
    return points


def _arc_segment_area(
    start: tuple[float, float], end: tuple[float, float], bulge: float
) -> float:
    """Signed area between an arc and its chord.

    The circular segment is ``r^2 (theta - sin theta) / 2``, positive when the
    arc bows to the left of the chord — which is the same sign convention the
    shoelace uses, so the two simply add.
    """

    chord = math.dist(start, end)
    if chord < WELD_TOLERANCE_M:
        return 0.0
    theta = 4.0 * math.atan(bulge)
    radius = chord / (2.0 * math.sin(abs(theta) / 2.0))
    magnitude = radius * radius * (abs(theta) - math.sin(abs(theta))) / 2.0
    return math.copysign(magnitude, theta)


def _arc_midpoint(
    start: tuple[float, float], end: tuple[float, float], bulge: float
) -> tuple[float, float]:
    """The point halfway along an arc, for a three-point arc construction."""

    chord = math.dist(start, end)
    if chord < WELD_TOLERANCE_M:
        return end
    theta = 4.0 * math.atan(bulge)
    radius = chord / (2.0 * math.sin(abs(theta) / 2.0))
    mid = ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0)
    direction = ((end[0] - start[0]) / chord, (end[1] - start[1]) / chord)
    normal = (-direction[1], direction[0])
    # Sagitta: how far the arc bows off its own chord. The centre sits on one
    # side and the arc bows to the *other*, so this subtracts where the centre
    # construction in _arc_points adds. Getting it backwards is invisible on a
    # circle — both arcs flip together and it is still a circle — and shows up
    # as an 8.9% volume error the moment the loop is not symmetric.
    sagitta = radius - math.sqrt(max(radius * radius - (chord / 2.0) ** 2, 0.0))
    sign = 1.0 if theta > 0 else -1.0
    return (mid[0] - normal[0] * sagitta * sign,
            mid[1] - normal[1] * sagitta * sign)


def _orientation(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_cross(a1, a2, b1, b2) -> bool:
    d1 = _orientation(b1, b2, a1)
    d2 = _orientation(b1, b2, a2)
    d3 = _orientation(a1, a2, b1)
    d4 = _orientation(a1, a2, b2)
    return bool(
        ((d1 > 1e-15) != (d2 > 1e-15)) and ((d3 > 1e-15) != (d4 > 1e-15))
    )


# ------------------------------------------------------------ convenience --- #


def rectangle(
    width_m: float, height_m: float, *, centre: tuple[float, float] = (0.0, 0.0)
) -> Loop:
    """A rectangle, counter-clockwise."""

    half_w, half_h = width_m / 2.0, height_m / 2.0
    cx, cy = centre
    corners = [
        (cx - half_w, cy - half_h),
        (cx + half_w, cy - half_h),
        (cx + half_w, cy + half_h),
        (cx - half_w, cy + half_h),
    ]
    return Loop(
        start=corners[0],
        segments=[Segment(to=point) for point in [*corners[1:], corners[0]]],
    )


def circle(
    radius_m: float, *, centre: tuple[float, float] = (0.0, 0.0)
) -> Loop:
    """A circle as two half-circle arcs."""

    cx, cy = centre
    left = (cx - radius_m, cy)
    right = (cx + radius_m, cy)
    return Loop(
        start=left,
        segments=[
            Segment(kind="arc", to=right, bulge=1.0),
            Segment(kind="arc", to=left, bulge=1.0),
        ],
    )


def rounded_rectangle(
    width_m: float, height_m: float, radius_m: float,
    *, centre: tuple[float, float] = (0.0, 0.0),
) -> Loop:
    """A rectangle with filleted corners — the common bracket outline."""

    limit = min(width_m, height_m) / 2.0
    radius = max(0.0, min(radius_m, limit - 1e-9))
    if radius <= 0:
        return rectangle(width_m, height_m, centre=centre)
    half_w, half_h = width_m / 2.0, height_m / 2.0
    cx, cy = centre
    # bulge for a quarter turn is tan(90/4 degrees).
    quarter = math.tan(math.pi / 8.0)
    start = (cx - half_w + radius, cy - half_h)
    return Loop(
        start=start,
        segments=[
            Segment(to=(cx + half_w - radius, cy - half_h)),
            Segment(kind="arc", to=(cx + half_w, cy - half_h + radius),
                    bulge=quarter),
            Segment(to=(cx + half_w, cy + half_h - radius)),
            Segment(kind="arc", to=(cx + half_w - radius, cy + half_h),
                    bulge=quarter),
            Segment(to=(cx - half_w + radius, cy + half_h)),
            Segment(kind="arc", to=(cx - half_w, cy + half_h - radius),
                    bulge=quarter),
            Segment(to=(cx - half_w, cy - half_h + radius)),
            Segment(kind="arc", to=start, bulge=quarter),
        ],
    )


def polygon(points: list[tuple[float, float]]) -> Loop:
    """A closed polygon through the given points."""

    if len(points) < 3:
        raise ValueError("a polygon needs at least three points")
    return Loop(
        start=points[0],
        segments=[Segment(to=point) for point in [*points[1:], points[0]]],
    )


__all__ = [
    "ARC_SEGMENTS_PER_RADIAN",
    "PLANES",
    "Loop",
    "Segment",
    "Sketch",
    "circle",
    "polygon",
    "rectangle",
    "rounded_rectangle",
]
