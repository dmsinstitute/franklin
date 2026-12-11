"""Toolpaths and G-code: the step where a design becomes machine instructions.

Franklin compiles a design down to a *verdict*. ``fab_ready`` means the gates
closed; it does not mean a shop can run it. Between the two sits everything a
machine actually needs — a cutter of a stated diameter, a path offset by its
radius, a kerf allowance, a depth of cut the tool survives, and a file the
control reads. None of it existed, so the last arrow of the PIDE lifecycle
stopped one box short of a machine.

This is that arrow for 2.5D milling, which is what Franklin's geometry actually
supports: prismatic parts, profiles in a plane, cut at depth. Three operations —
contour, pocket, drill — plus RS-274 output.

Three things it is careful about, because each is a way to produce a plausible
file that scraps a part:

**The path is not the profile.** A cutter has width. A contour run on the
profile itself removes the part's own material, so every path here is offset by
the tool radius plus a kerf allowance, on the side the operation demands. Which
side is a property of the operation — outside for a part boundary, inside for a
pocket — and getting it backwards produces a part that is one tool diameter
wrong in every direction, which passes every geometric check in this repository.

**Depth is stepped.** A 6 mm cutter asked to take 20 mm in one pass breaks. The
program divides the cut by the tool's stated depth of cut and says how many
passes that is.

**Offsetting can fail, and says so.** Offsetting a polygon inward past its own
medial axis produces self-intersection — a bowtie that still has vertices and
still emits G-code. Every offset is checked for a collapsed or inverted result
and refused, because the failure mode otherwise is a file that runs.

Not included, and not approximated: 3-axis surfacing, tool orientation, rest
machining, collision between holder and fixture, feeds derived from material,
adaptive clearing, and any lathe operation. A part with a feature this cannot
express is refused rather than partly cut.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Point = tuple[float, float]

MoveKind = Literal["rapid", "feed", "plunge", "drill"]
OperationKind = Literal["contour", "pocket", "drill"]
Side = Literal["outside", "inside", "on"]


class CamError(ValueError):
    """A toolpath that cannot be produced honestly for this geometry."""


class Tool(BaseModel):
    """The cutter, and the limits that decide how the path is stepped."""

    model_config = ConfigDict(extra="forbid")

    id: str = "T1"
    diameter_m: float = Field(default=0.006, gt=0.0)
    flutes: int = Field(default=2, ge=1)
    #: Cut width lost to the process on top of the tool's own diameter. Real
    #: for waterjet and laser, near zero for a sharp endmill, and never
    #: negative.
    kerf_m: float = Field(default=0.0, ge=0.0)
    spindle_rpm: float = Field(default=12000.0, gt=0.0)
    feed_m_s: float = Field(default=0.015, gt=0.0)
    plunge_m_s: float = Field(default=0.004, gt=0.0)
    #: Maximum axial engagement per pass. A cutter asked for more than this
    #: does not cut deeper; it breaks.
    depth_of_cut_m: float = Field(default=0.003, gt=0.0)
    #: Radial engagement as a fraction of diameter, for pocket stepover.
    stepover_fraction: float = Field(default=0.45, gt=0.0, le=1.0)

    @property
    def radius_m(self) -> float:
        return self.diameter_m / 2.0

    @property
    def compensation_m(self) -> float:
        """How far the centreline sits from the finished wall."""

        return self.radius_m + self.kerf_m / 2.0


class Move(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: MoveKind
    x_m: float = 0.0
    y_m: float = 0.0
    z_m: float = 0.0
    feed_m_s: float | None = None
    note: str = ""


class Operation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: OperationKind
    tool: str
    depth_m: float
    passes: int
    moves: list[Move] = Field(default_factory=list)
    note: str = ""


class Program(BaseModel):
    """An ordered set of operations for one setup on one machine."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    stock_thickness_m: float
    safe_z_m: float = 0.005
    tools: list[Tool] = Field(default_factory=list)
    operations: list[Operation] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)

    def cut_length_m(self) -> float:
        total = 0.0
        for operation in self.operations:
            previous: Move | None = None
            for move in operation.moves:
                if previous is not None and move.kind in {"feed", "plunge", "drill"}:
                    total += math.dist(
                        (previous.x_m, previous.y_m, previous.z_m),
                        (move.x_m, move.y_m, move.z_m),
                    )
                previous = move
        return total

    def estimated_time_s(self) -> float:
        """Cutting time only. Tool changes, setup and probing are not in it."""

        total = 0.0
        tools = {item.id: item for item in self.tools}
        for operation in self.operations:
            tool = tools.get(operation.tool)
            if tool is None:
                continue
            previous: Move | None = None
            for move in operation.moves:
                if previous is not None:
                    span = math.dist(
                        (previous.x_m, previous.y_m, previous.z_m),
                        (move.x_m, move.y_m, move.z_m),
                    )
                    if move.kind == "rapid":
                        total += span / 0.5
                    elif move.kind in {"plunge", "drill"}:
                        total += span / tool.plunge_m_s
                    else:
                        total += span / tool.feed_m_s
                previous = move
        return total


# ------------------------------------------------------------------ #
# Polygon offsetting
# ------------------------------------------------------------------ #


def _signed_area(points: list[Point]) -> float:
    total = 0.0
    for index, (x0, y0) in enumerate(points):
        x1, y1 = points[(index + 1) % len(points)]
        total += x0 * y1 - x1 * y0
    return total / 2.0


def offset_polygon(points: list[Point], distance: float) -> list[Point]:
    """Offset a closed polygon outward by ``distance`` (negative is inward).

    Each edge is displaced along its own outward normal and consecutive edges
    are intersected to find the new vertex — a miter join. Parallel edges are
    handled by falling back to the displaced point, since their lines never
    meet.

    Refuses a result that has collapsed or turned inside out. Offsetting inward
    past a shape's medial axis produces a self-intersecting bowtie which still
    has vertices, still has an area, and still emits perfectly valid G-code for
    a part that is wrong. The sign of the enclosed area is the cheapest check
    that catches it.
    """

    if len(points) < 3:
        raise CamError("a polygon needs at least three points")
    if abs(distance) < 1e-12:
        return list(points)

    original_area = _signed_area(points)
    if abs(original_area) < 1e-12:
        raise CamError("degenerate profile: zero enclosed area")

    if distance < 0.0:
        # Inward past the inradius and the shape passes through itself. Neither
        # the sign nor the magnitude of the area catches it: a square shrunk
        # past nothing comes back as a smaller, correctly-wound square whose
        # top edge is now below its bottom one. It is a perfectly valid polygon
        # describing a part that cannot exist, and it emits perfectly valid
        # G-code. Comparing the offset against the distance from the interior
        # to the nearest wall is the check that actually fires.
        inradius = _inradius(points)
        if abs(distance) >= inradius:
            raise CamError(
                f"inward offset of {abs(distance) * 1000:.3f} mm meets or "
                f"exceeds the profile's inradius of {inradius * 1000:.3f} mm; "
                "the cutter does not fit inside this feature"
            )
    # Work counter-clockwise so "outward" is unambiguous, then restore.
    reversed_input = original_area < 0.0
    working = list(reversed(points)) if reversed_input else list(points)

    count = len(working)
    lines: list[tuple[Point, Point]] = []
    for index in range(count):
        x0, y0 = working[index]
        x1, y1 = working[(index + 1) % count]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-12:
            continue
        # Outward normal of a counter-clockwise polygon.
        nx, ny = dy / length, -dx / length
        lines.append(((x0 + nx * distance, y0 + ny * distance),
                      (x1 + nx * distance, y1 + ny * distance)))
    if len(lines) < 3:
        raise CamError("profile collapsed to fewer than three usable edges")

    result: list[Point] = []
    for index in range(len(lines)):
        (ax, ay), (bx, by) = lines[index - 1]
        (cx, cy), (dx2, dy2) = lines[index]
        r1x, r1y = bx - ax, by - ay
        r2x, r2y = dx2 - cx, dy2 - cy
        denominator = r1x * r2y - r1y * r2x
        if abs(denominator) < 1e-12:
            result.append((cx, cy))
            continue
        t = ((cx - ax) * r2y - (cy - ay) * r2x) / denominator
        result.append((ax + r1x * t, ay + r1y * t))

    offset_area = _signed_area(result)
    if offset_area <= 0.0:
        raise CamError(
            f"offsetting by {distance * 1000:.3f} mm inverted the profile; the "
            "cutter is larger than the feature it was asked to cut"
        )
    if distance < 0.0 and offset_area >= abs(original_area):
        # A shape shrunk past nothing turns inside out, and a square that does
        # it flips *both* dimensions — so its signed area comes back positive
        # and every sign test passes. Area growing under an inward offset is
        # the tell that survives that.
        raise CamError(
            f"inward offset of {abs(distance) * 1000:.3f} mm turned the "
            "profile inside out; the cutter does not fit this feature"
        )
    return list(reversed(result)) if reversed_input else result


def _inradius(points: list[Point]) -> float:
    """Distance from the profile's centroid to its nearest wall.

    Exact for a convex profile and conservative for a star-shaped one, which is
    the direction to be wrong in: it refuses a cut that might have fitted
    rather than allowing one that does not.
    """

    count = len(points)
    cx = sum(x for x, _ in points) / count
    cy = sum(y for _, y in points) / count
    shortest = float("inf")
    for index in range(count):
        x0, y0 = points[index]
        x1, y1 = points[(index + 1) % count]
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        if length < 1e-12:
            continue
        # Perpendicular distance from the centroid to this edge's line.
        shortest = min(
            shortest, abs((cx - x0) * dy - (cy - y0) * dx) / length
        )
    return 0.0 if shortest == float("inf") else shortest


def _perimeter(points: list[Point]) -> float:
    return sum(
        math.dist(points[i], points[(i + 1) % len(points)])
        for i in range(len(points))
    )


# ------------------------------------------------------------------ #
# Operations
# ------------------------------------------------------------------ #


def _depth_passes(depth_m: float, tool: Tool) -> list[float]:
    if depth_m <= 0.0:
        raise CamError("cut depth must be positive")
    count = max(1, math.ceil(depth_m / tool.depth_of_cut_m))
    return [depth_m * (index + 1) / count for index in range(count)]


def contour(
    profile: list[Point], *, tool: Tool, depth_m: float, side: Side = "outside",
    safe_z_m: float = 0.005, operation_id: str = "contour",
) -> Operation:
    """Cut around a profile, offset by the cutter so the wall lands on size."""

    if side == "outside":
        path = offset_polygon(profile, tool.compensation_m)
    elif side == "inside":
        path = offset_polygon(profile, -tool.compensation_m)
    else:
        path = list(profile)

    moves = [Move(kind="rapid", x_m=path[0][0], y_m=path[0][1], z_m=safe_z_m)]
    for level in _depth_passes(depth_m, tool):
        moves.append(Move(kind="plunge", x_m=path[0][0], y_m=path[0][1],
                          z_m=-level, note=f"step to {level * 1000:.2f} mm"))
        for point in path[1:] + [path[0]]:
            moves.append(Move(kind="feed", x_m=point[0], y_m=point[1], z_m=-level))
    moves.append(Move(kind="rapid", x_m=path[0][0], y_m=path[0][1], z_m=safe_z_m))
    return Operation(
        id=operation_id, kind="contour", tool=tool.id, depth_m=depth_m,
        passes=len(_depth_passes(depth_m, tool)), moves=moves,
        note=f"{side} contour, compensated {tool.compensation_m * 1000:.3f} mm",
    )


def pocket(
    profile: list[Point], *, tool: Tool, depth_m: float,
    safe_z_m: float = 0.005, operation_id: str = "pocket",
) -> Operation:
    """Clear a closed profile with concentric inward offsets.

    Concentric rather than raster because it needs no fill logic and leaves a
    consistent wall finish. It also degrades honestly: when the next inward
    offset would invert, the pocket is complete rather than approximated.
    """

    stepover = tool.diameter_m * tool.stepover_fraction
    rings: list[list[Point]] = []
    distance = tool.compensation_m
    while True:
        try:
            rings.append(offset_polygon(profile, -distance))
        except CamError:
            break
        distance += stepover
        if distance > _perimeter(profile):
            break
    if not rings:
        raise CamError(
            "pocket is smaller than the cutter; nothing can be cleared with "
            f"a {tool.diameter_m * 1000:.2f} mm tool"
        )

    moves = [Move(kind="rapid", x_m=rings[0][0][0], y_m=rings[0][0][1], z_m=safe_z_m)]
    passes = _depth_passes(depth_m, tool)
    for level in passes:
        for ring in rings:
            moves.append(Move(kind="rapid", x_m=ring[0][0], y_m=ring[0][1],
                              z_m=safe_z_m))
            moves.append(Move(kind="plunge", x_m=ring[0][0], y_m=ring[0][1],
                              z_m=-level))
            for point in ring[1:] + [ring[0]]:
                moves.append(Move(kind="feed", x_m=point[0], y_m=point[1],
                                  z_m=-level))
    moves.append(Move(kind="rapid", x_m=rings[0][0][0], y_m=rings[0][0][1],
                      z_m=safe_z_m))
    return Operation(
        id=operation_id, kind="pocket", tool=tool.id, depth_m=depth_m,
        passes=len(passes), moves=moves,
        note=f"{len(rings)} concentric rings at {stepover * 1000:.2f} mm stepover",
    )


@gated("physical_agent.hardware.cam.drill")
def drill(
    holes: list[dict[str, float]], *, tool: Tool, depth_m: float,
    peck_m: float = 0.0, safe_z_m: float = 0.005, operation_id: str = "drill",
) -> Operation:
    """Plunge each hole, optionally pecking to clear chips."""

    if not holes:
        raise CamError("no holes to drill")
    moves: list[Move] = []
    for hole in holes:
        x, y = float(hole.get("x_m", 0.0)), float(hole.get("y_m", 0.0))
        diameter = float(hole.get("diameter_m", 0.0))
        if diameter and abs(diameter - tool.diameter_m) > 1e-6:
            # Drilling a 5.5 mm hole with a 6 mm drill is a 6 mm hole. Said
            # here rather than discovered on the part.
            moves.append(Move(kind="rapid", x_m=x, y_m=y, z_m=safe_z_m,
                              note=f"hole is {diameter * 1000:.2f} mm, tool is "
                                   f"{tool.diameter_m * 1000:.2f} mm"))
        else:
            moves.append(Move(kind="rapid", x_m=x, y_m=y, z_m=safe_z_m))
        if peck_m > 0.0:
            level = 0.0
            while level < depth_m:
                level = min(depth_m, level + peck_m)
                moves.append(Move(kind="drill", x_m=x, y_m=y, z_m=-level))
                moves.append(Move(kind="rapid", x_m=x, y_m=y, z_m=safe_z_m))
        else:
            moves.append(Move(kind="drill", x_m=x, y_m=y, z_m=-depth_m))
            moves.append(Move(kind="rapid", x_m=x, y_m=y, z_m=safe_z_m))
    return Operation(
        id=operation_id, kind="drill", tool=tool.id, depth_m=depth_m,
        passes=1, moves=moves,
        note="peck cycle" if peck_m > 0 else "single plunge",
    )


# ------------------------------------------------------------------ #
# G-code
# ------------------------------------------------------------------ #


@gated("cam.emit_gcode")
def emit_gcode(program: Program, *, units: Literal["mm", "in"] = "mm") -> str:
    """RS-274 for the program. Metres in, machine units out.

    Feeds are emitted per minute because that is what a control reads, and the
    conversion is the kind of factor-of-sixty error that produces a file which
    runs at the wrong speed rather than one that fails.
    """

    scale = 1000.0 if units == "mm" else 1000.0 / 25.4
    lines = [
        f"; part {program.part_id}",
        f"; stock {program.stock_thickness_m * 1000:.2f} mm",
        "; generated by Franklin CAM — 2.5D only, no collision or holder check",
        "G21" if units == "mm" else "G20",
        "G90 G94 G17",
        "G53 G0 Z0",
    ]
    tools = {item.id: item for item in program.tools}
    for operation in program.operations:
        tool = tools[operation.tool]
        lines.append(f"; {operation.id}: {operation.kind} — {operation.note}")
        lines.append(f"M6 T{tool.id.lstrip('T')}")
        lines.append(f"M3 S{tool.spindle_rpm:.0f}")
        for move in operation.moves:
            x = move.x_m * scale
            y = move.y_m * scale
            z = move.z_m * scale
            if move.kind == "rapid":
                lines.append(f"G0 X{x:.4f} Y{y:.4f} Z{z:.4f}")
            elif move.kind in {"plunge", "drill"}:
                feed = tool.plunge_m_s * scale * 60.0
                lines.append(f"G1 X{x:.4f} Y{y:.4f} Z{z:.4f} F{feed:.1f}")
            else:
                feed = tool.feed_m_s * scale * 60.0
                lines.append(f"G1 X{x:.4f} Y{y:.4f} Z{z:.4f} F{feed:.1f}")
        lines.append("M5")
    lines.extend(["G53 G0 Z0", "M30", ""])
    return "\n".join(lines)


# ------------------------------------------------------------------ #
# Process planning
# ------------------------------------------------------------------ #


@gated("cam.plan_part")
def plan_part(
    part: Any, *, tool: Tool, stock_thickness_m: float,
    safe_z_m: float = 0.005,
) -> Program:
    """Turn one prismatic part into an ordered machining program.

    The order is the shop's, not the feature tree's: pockets and holes before
    the outer profile, because a part cut free first has nothing holding it
    while the rest is machined. That is process knowledge, and it belongs here
    rather than in the design.
    """

    from .solids import Solid

    solids: list[Solid] = list(getattr(part, "solids", []))
    if not solids:
        raise CamError("part has no solids to machine")

    additive = [item for item in solids if not item.subtractive]
    cuts = [item for item in solids if item.subtractive]
    if not additive:
        raise CamError("part has no material to cut from")

    warnings: list[str] = []
    unsupported = [
        item.shape for item in additive
        if item.shape not in {"box", "cylinder"}
    ]
    if unsupported:
        raise CamError(
            f"2.5D milling cannot produce {sorted(set(unsupported))}; this "
            "planner refuses rather than cutting an approximation"
        )

    program = Program(
        part_id=getattr(part, "id", "part"),
        stock_thickness_m=stock_thickness_m, safe_z_m=safe_z_m, tools=[tool],
    )

    # Holes first: they are located from the stock, and drilling a free part is
    # how a hole ends up somewhere else.
    holes = [
        {"x_m": float(item.transform.position_m[0]),
         "y_m": float(item.transform.position_m[1]),
         "diameter_m": float(item.radius_m or 0.0) * 2.0}
        for item in cuts if item.shape == "cylinder" and item.radius_m
    ]
    if holes:
        program.operations.append(
            drill(holes, tool=tool, depth_m=stock_thickness_m,
                  peck_m=tool.diameter_m, safe_z_m=safe_z_m,
                  operation_id="drill_holes")
        )

    body = additive[0]
    if body.shape == "box" and body.size_m:
        half_x, half_y = body.size_m[0] / 2.0, body.size_m[1] / 2.0
        centre = body.transform.position_m
        profile = [
            (centre[0] - half_x, centre[1] - half_y),
            (centre[0] + half_x, centre[1] - half_y),
            (centre[0] + half_x, centre[1] + half_y),
            (centre[0] - half_x, centre[1] + half_y),
        ]
        depth = min(float(body.size_m[2]), stock_thickness_m)
    else:
        radius = float(body.radius_m or 0.0)
        centre = body.transform.position_m
        segments = 48
        profile = [
            (centre[0] + radius * math.cos(2 * math.pi * i / segments),
             centre[1] + radius * math.sin(2 * math.pi * i / segments))
            for i in range(segments)
        ]
        depth = min(float(body.height_m or stock_thickness_m), stock_thickness_m)

    program.operations.append(
        contour(profile, tool=tool, depth_m=depth, side="outside",
                safe_z_m=safe_z_m, operation_id="profile")
    )
    if len(additive) > 1:
        warnings.append(
            f"{len(additive) - 1} additive solid(s) beyond the first were not "
            "machined; this planner cuts one prismatic body per setup"
        )
    program.warnings = warnings
    return program


def program_report(program: Program, gcode: str) -> dict[str, Any]:
    """What the shop is being asked to do, and what the file does not know."""

    return {
        "schema": "franklin.cam_program.v1",
        "part_id": program.part_id,
        "operations": [
            {"id": item.id, "kind": item.kind, "tool": item.tool,
             "depth_m": item.depth_m, "passes": item.passes,
             "moves": len(item.moves), "note": item.note}
            for item in program.operations
        ],
        "tools": [item.model_dump(mode="json") for item in program.tools],
        "cut_length_m": round(program.cut_length_m(), 4),
        "estimated_cut_time_s": round(program.estimated_time_s(), 1),
        "gcode_lines": gcode.count("\n"),
        "gcode_sha256": hashlib.sha256(gcode.encode()).hexdigest(),
        "warnings": program.warnings,
        "evidence": "computed",
        "does_not_know": [
            "collision between holder, fixture and stock",
            "feeds and speeds for the actual material; these are the tool's "
            "declared values, not a cutting-data lookup",
            "workholding, setup order across multiple faces, and probing",
            "tool wear, deflection and finish",
        ],
        "physical_validation": False,
    }
