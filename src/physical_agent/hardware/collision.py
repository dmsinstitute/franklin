"""Collision geometry that has the holes the part has.

A modelled part carries a real B-rep and, until now, collided as a single
envelope box. That made every downstream contact answer wrong in the same
direction: a shaft could not pass through a bore, an approach sweep fouled on a
hole it should have gone into, a fastener could not enter its own clearance
hole. ``collision_kind: "aabb"`` said so honestly, which is better than lying,
but it is still an envelope.

The primitive catalogue does handle one case already — a ``tube`` keeps its
inner radius, so a plain bearing bore was never blocked. What it cannot do is
anything that is not a concentric annulus: a plate with a bolt pattern, an
L-bracket, a link with a bore at each end. Those are exactly the shapes a
feature tree produces, and they are what this is for.

Convex hulls do not help. The hull of an annulus is a disc — it *fills* the
bore, which is the exact opposite of what a bearing needs. Every physics engine
that takes a mesh takes its convex hull, so handing over the tessellation makes
the problem worse, not better.

So the decomposition is done in 2-D, where the part is actually defined. A
feature tree is sketches extruded and cut; a sketch is a closed outer loop with
optional inner loops. Rasterise that region, merge the filled cells into
maximal rectangles, and extrude each one: the result is a set of boxes whose
union approximates the real cross-section, holes included, and every box is
convex so an engine can use it directly.

The approximation is *conservative in shape but not in area* — the boxes tile
the material and stop at the hole boundary, so a bore is slightly under-sized
by up to one cell. That is stated in the report rather than hidden, and the
cell size is the knob: finer cells cost geoms, and geoms cost simulation time.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from .sketch import Loop, Sketch
from .solids import Solid, Transform

#: Cells across the longer side of a sketch's bounding box. 48 keeps a typical
#: bore round to within a couple of percent while producing tens of boxes
#: rather than hundreds.
DEFAULT_RESOLUTION = 48

#: Refuse to emit more than this many boxes for one solid. A part that needs
#: more than this is better served by a coarser grid than by a model an engine
#: cannot step at a useful rate.
MAX_BOXES = 160


class DecompositionReport(BaseModel):
    """What the decomposition produced, and how far off it is."""

    model_config = ConfigDict(extra="forbid")

    box_count: int = 0
    resolution: int = 0
    cell_m: float = 0.0
    #: Area of the sketch region, exactly, from the sketch itself.
    exact_area_m2: float = 0.0
    #: Area the boxes actually cover.
    covered_area_m2: float = 0.0
    holes_preserved: int = 0
    detail: str = ""

    @property
    def area_error(self) -> float:
        if self.exact_area_m2 <= 0:
            return 0.0
        return abs(self.covered_area_m2 / self.exact_area_m2 - 1.0)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["area_error"] = self.area_error
        return payload


def _loop_points(loop: Loop, samples_per_arc: int = 24) -> np.ndarray:
    """Flatten a loop to a polygon. Fine for containment; area comes from the
    sketch's own exact formula, so nothing depends on this being tight."""

    points: list[tuple[float, float]] = [tuple(loop.start)]
    cursor = tuple(loop.start)
    for segment in loop.segments:
        end = tuple(segment.to)
        bulge = float(getattr(segment, "bulge", 0.0) or 0.0)
        if abs(bulge) < 1e-12:
            points.append(end)
        else:
            # DXF bulge: tan(theta/4). Walk the arc rather than chord it, or a
            # bore becomes a polygon with four sides.
            theta = 4.0 * math.atan(bulge)
            chord = np.array(end) - np.array(cursor)
            length = float(np.linalg.norm(chord))
            if length < 1e-15:
                points.append(end)
            else:
                radius = length / (2.0 * math.sin(abs(theta) / 2.0))
                middle = (np.array(cursor) + np.array(end)) / 2.0
                normal = np.array([-chord[1], chord[0]]) / length
                sagitta = radius * math.cos(abs(theta) / 2.0)
                # ``normal`` is the left normal of the chord, and a positive
                # bulge turns left, so the centre lies on the +normal side.
                # Subtracting it mirrored the arc: every fillet bowed outward
                # instead of rounding in, and a 256 x 36 mm link rasterised to
                # a 292 x 73 mm collision proxy. Circles hid it -- a semicircle
                # has cos(theta/2) = 0, so the sign never mattered for a bore.
                centre = middle + normal * sagitta * (1 if theta > 0 else -1)
                start_angle = math.atan2(*(np.array(cursor) - centre)[::-1])
                for index in range(1, samples_per_arc + 1):
                    angle = start_angle + theta * index / samples_per_arc
                    points.append(
                        (
                            float(centre[0] + radius * math.cos(angle)),
                            float(centre[1] + radius * math.sin(angle)),
                        )
                    )
        cursor = end
    return np.asarray(points, dtype=float)


def _inside_polygon(polygon: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Even-odd ray crossing, vectorised over a grid of points."""

    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    count = len(polygon)
    for index in range(count):
        ax, ay = polygon[index]
        bx, by = polygon[(index + 1) % count]
        # Does a ray in +x from the point cross this edge?
        straddles = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing = ax + (y - ay) * (bx - ax) / np.where(
                by - ay == 0, np.nan, by - ay
            )
        hit = straddles & np.isfinite(crossing) & (x < crossing)
        inside ^= hit
    return inside


def sketch_mask(
    sketch: Sketch, resolution: int = DEFAULT_RESOLUTION
) -> tuple[np.ndarray, tuple[float, float], float]:
    """Rasterise a sketch region: filled cells, grid origin, cell size."""

    outer = _loop_points(sketch.outer)
    low = outer.min(axis=0)
    high = outer.max(axis=0)
    span = high - low
    cell = float(max(span) / max(resolution, 4))
    if cell <= 0:
        raise ValueError("sketch has no extent to rasterise")

    columns = max(int(math.ceil(span[0] / cell)), 1)
    rows = max(int(math.ceil(span[1] / cell)), 1)
    # Cell centres.
    xs = low[0] + (np.arange(columns) + 0.5) * cell
    ys = low[1] + (np.arange(rows) + 0.5) * cell
    grid = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1).reshape(-1, 2)

    mask = _inside_polygon(outer, grid)
    for hole in sketch.inner:
        mask &= ~_inside_polygon(_loop_points(hole), grid)
    return mask.reshape(rows, columns), (float(low[0]), float(low[1])), cell


def _largest_rectangle(heights: np.ndarray) -> tuple[int, int, int]:
    """Largest rectangle under a histogram: (area, left, width) at that height.

    The textbook stack scan. Written out rather than improvised, because the
    improvised version silently produced overlapping rectangles that covered
    the bore they were supposed to leave open — a decomposition that reports a
    hole and fills it is worse than no decomposition at all.
    """

    stack: list[int] = []
    best = (0, 0, 0, 0)  # area, left, width, height
    count = len(heights)
    for index in range(count + 1):
        current = int(heights[index]) if index < count else 0
        while stack and int(heights[stack[-1]]) >= current:
            height = int(heights[stack.pop()])
            left = stack[-1] + 1 if stack else 0
            width = index - left
            if height * width > best[0]:
                best = (height * width, left, width, height)
        stack.append(index)
    return best[0], best[1], best[2], best[3]


def _maximal_rectangles(
    mask: np.ndarray, limit: int
) -> list[tuple[int, int, int, int]]:
    """Cover a boolean grid with a few large, *disjoint* rectangles.

    Greedy largest-first. One box per filled cell would be exact and useless —
    a 48x48 grid is 2304 geoms and no engine will step that — while a couple of
    dozen rectangles cover the same region closely enough for contact.
    """

    remaining = mask.copy()
    boxes: list[tuple[int, int, int, int]] = []
    rows, columns = remaining.shape

    while remaining.any() and len(boxes) < limit:
        heights = np.zeros(columns, dtype=int)
        best = (0, 0, 0, 0, 0)  # area, top, left, height, width
        for row in range(rows):
            heights = np.where(remaining[row], heights + 1, 0)
            area, left, width, height = _largest_rectangle(heights)
            if area > best[0]:
                best = (area, row - height + 1, left, height, width)
        area, top, left, height, width = best
        if area <= 0:
            break
        boxes.append((top, left, height, width))
        # Disjoint by construction: cleared before the next pass.
        remaining[top:top + height, left:left + width] = False
    return boxes


def decompose_sketch(
    sketch: Sketch,
    depth_m: float,
    *,
    resolution: int = DEFAULT_RESOLUTION,
    max_boxes: int = MAX_BOXES,
    material: str = "6061-T6 aluminium",
    colour_hex: str = "#9AA5AF",
    z_offset_m: float = 0.0,
) -> tuple[list[Solid], DecompositionReport]:
    """Convex boxes whose union approximates an extruded sketch, holes and all."""

    if depth_m <= 0:
        raise ValueError("depth_m must be positive")
    mask, (x0, y0), cell = sketch_mask(sketch, resolution)
    rectangles = _maximal_rectangles(mask, max_boxes)

    solids = [
        Solid(
            shape="box",
            size_m=(width * cell, height * cell, depth_m),
            transform=Transform(
                position_m=(
                    x0 + (left + width / 2.0) * cell,
                    y0 + (top + height / 2.0) * cell,
                    z_offset_m,
                )
            ),
            color_hex=colour_hex,
            material=material,
        )
        for top, left, height, width in rectangles
    ]

    covered = sum(h * w for _, _, h, w in rectangles) * cell * cell
    report = DecompositionReport(
        box_count=len(solids),
        resolution=resolution,
        cell_m=cell,
        exact_area_m2=abs(sketch.area_m2()),
        covered_area_m2=covered,
        holes_preserved=len(sketch.inner),
        detail=(
            f"{len(solids)} boxes on a {cell * 1000:.2f} mm grid; boxes stop at "
            "the hole boundary, so a bore is under-size by up to one cell"
        ),
    )
    return solids, report


def collision_solids_for_design(
    design: Any,
    *,
    resolution: int = DEFAULT_RESOLUTION,
    max_boxes: int = MAX_BOXES,
) -> tuple[list[Solid], DecompositionReport]:
    """Collision geometry for a feature-tree part.

    Uses the first ``pad`` — the feature that establishes the material — and
    that sketch's holes. Pockets and later cuts are not subtracted, so this is
    an over-approximation of the solid in Z and an accurate one in plan. It is
    the through-features that matter for contact: a bore a shaft must pass, a
    clearance hole a screw must enter.
    """

    from .sketch import Sketch as _Sketch

    pad = next(
        (item for item in design.features if item.kind == "pad" and item.sketch),
        None,
    )
    if pad is None:
        raise ValueError(
            f"{design.id!r} has no pad, so there is no material to collide with"
        )
    sketch = next(
        (item for item in design.sketches if item.id == pad.sketch), None
    )
    if not isinstance(sketch, _Sketch):
        raise ValueError(f"{design.id!r} pad names a sketch that is not defined")

    # Through-holes drilled by a `hole` feature are real openings too.
    drilled = [
        hole for feature in design.features if feature.kind == "hole"
        for hole in feature.holes
    ]
    if drilled:
        from .sketch import circle

        sketch = _Sketch(
            id=sketch.id,
            outer=sketch.outer,
            inner=[
                *sketch.inner,
                *[
                    circle(
                        float(hole["diameter_m"]) / 2.0,
                        centre=(float(hole.get("x_m", 0.0)),
                                float(hole.get("y_m", 0.0))),
                    )
                    for hole in drilled
                ],
            ],
        )

    return decompose_sketch(
        sketch, pad.depth_m,
        resolution=resolution, max_boxes=max_boxes,
        material=design.material,
        colour_hex=getattr(design, "colour_hex", "#9AA5AF"),
        z_offset_m=pad.depth_m / 2.0,
    )


__all__ = [
    "DEFAULT_RESOLUTION",
    "MAX_BOXES",
    "DecompositionReport",
    "collision_solids_for_design",
    "decompose_sketch",
    "sketch_mask",
]
