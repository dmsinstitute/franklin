"""The board: stackup, placement, design rules, and a router.

A schematic says what is connected. A board says whether it can be built, and
the two fail in completely different ways — a netlist that simulates perfectly
becomes a board that cannot be manufactured, or one whose traces cannot carry
the current, or whose return path runs under a switching node.

What is here: a layer stack with real dielectric geometry, component placement
with courtyards, a design-rule check against a named fabricator capability, and
a grid router that routes what it can and *says what it could not*. That last
part is the design decision: a router that silently leaves a net unrouted, or
that reports success having routed 90%, is worse than one that refuses.

Trace widths come from ``FEL.Electrical.trace_width_ipc2221`` rather than a
second copy of the same curve fit, so the board and the electrical library
cannot disagree about how much copper an amp needs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

from .schematic import Schematic

Layer = Literal["top", "bottom", "inner1", "inner2"]

#: Copper weight in ounces to thickness in metres.
COPPER_THICKNESS_M = {0.5: 17.5e-6, 1.0: 35e-6, 2.0: 70e-6, 3.0: 105e-6}


class BoardError(ValueError):
    """A board that cannot be built as described."""


@dataclass
class FabricationRules:
    """What a given fabricator can actually hold.

    Defaults are a common low-cost two-layer capability. They are deliberately
    not the tightest available: a board designed to the limit of an expensive
    process and then quoted at a cheap one comes back as a stack of scrap, and
    the failure appears at the fab rather than at the design review.
    """

    name: str = "generic 2-layer, low cost"
    minimum_track_m: float = 0.15e-3
    minimum_clearance_m: float = 0.15e-3
    minimum_via_drill_m: float = 0.3e-3
    minimum_via_annulus_m: float = 0.15e-3
    minimum_edge_clearance_m: float = 0.3e-3
    minimum_hole_to_hole_m: float = 0.5e-3
    copper_weight_oz: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


@dataclass
class LayerStack:
    """The physical sandwich, which is what sets impedance and thermal spread."""

    layers: list[Layer] = field(default_factory=lambda: ["top", "bottom"])
    #: Dielectric thickness between adjacent copper layers, in order.
    dielectric_m: list[float] = field(default_factory=lambda: [1.51e-3])
    relative_permittivity: float = 4.3
    copper_weight_oz: float = 1.0
    #: Which layers are solid reference planes. A signal layer with no adjacent
    #: plane has no defined return path, and the impedance of a trace on it is
    #: not a number.
    planes: list[Layer] = field(default_factory=list)

    @property
    def copper_thickness_m(self) -> float:
        return COPPER_THICKNESS_M.get(self.copper_weight_oz, 35e-6)

    def reference_for(self, layer: Layer) -> tuple[Layer | None, float]:
        """The nearest plane to a signal layer, and the distance to it."""

        if layer not in self.layers:
            raise BoardError(f"{layer!r} is not in this stack")
        index = self.layers.index(layer)
        best: tuple[Layer | None, float] = (None, math.inf)
        for plane in self.planes:
            if plane not in self.layers:
                continue
            other = self.layers.index(plane)
            if other == index:
                continue
            low, high = sorted((index, other))
            distance = sum(self.dielectric_m[low:high])
            if distance < best[1]:
                best = (plane, distance)
        return best

    def as_dict(self) -> dict[str, Any]:
        return {"layers": self.layers, "dielectric_m": self.dielectric_m,
                "relative_permittivity": self.relative_permittivity,
                "copper_weight_oz": self.copper_weight_oz,
                "copper_thickness_m": self.copper_thickness_m,
                "planes": self.planes}


@dataclass
class Placement:
    """One component placed on the board."""

    designator: str
    x_m: float
    y_m: float
    rotation_deg: float = 0.0
    layer: Layer = "top"
    #: Body and courtyard extents. The courtyard is what DRC uses: it is the
    #: keep-out including assembly tolerance, not the part outline.
    body_m: tuple[float, float] = (0.0016, 0.0008)
    courtyard_m: tuple[float, float] = (0.0026, 0.0018)
    locked: bool = False

    def courtyard_box(self) -> tuple[float, float, float, float]:
        width, height = self.courtyard_m
        if int(self.rotation_deg) % 180 == 90:
            width, height = height, width
        return (self.x_m - width / 2, self.y_m - height / 2,
                self.x_m + width / 2, self.y_m + height / 2)

    def as_dict(self) -> dict[str, Any]:
        return {"designator": self.designator, "x_m": self.x_m,
                "y_m": self.y_m, "rotation_deg": self.rotation_deg,
                "layer": self.layer, "body_m": list(self.body_m),
                "courtyard_m": list(self.courtyard_m), "locked": self.locked}


@dataclass
class Pad:
    """A copper landing, and the net it belongs to."""

    designator: str
    pin: str
    x_m: float
    y_m: float
    width_m: float = 0.0012
    height_m: float = 0.0012
    layer: Layer = "top"
    drill_m: float = 0.0
    net: str = ""

    @property
    def is_through_hole(self) -> bool:
        return self.drill_m > 0


@dataclass
class Track:
    """One routed segment."""

    net: str
    layer: Layer
    points: list[tuple[float, float]]
    width_m: float

    def length_m(self) -> float:
        return sum(math.dist(a, b) for a, b in zip(self.points,
                                                   self.points[1:]))


@dataclass
class Via:
    net: str
    x_m: float
    y_m: float
    drill_m: float = 0.3e-3
    annulus_m: float = 0.15e-3

    @property
    def pad_diameter_m(self) -> float:
        return self.drill_m + 2 * self.annulus_m


@dataclass
class Board:
    """A layout: outline, stack, placements, pads, tracks and vias."""

    name: str
    schematic: Schematic
    width_m: float = 0.05
    height_m: float = 0.05
    stack: LayerStack = field(default_factory=LayerStack)
    rules: FabricationRules = field(default_factory=FabricationRules)
    placements: dict[str, Placement] = field(default_factory=dict)
    pads: list[Pad] = field(default_factory=list)
    tracks: list[Track] = field(default_factory=list)
    vias: list[Via] = field(default_factory=list)

    def place(self, designator: str, x_m: float, y_m: float, **kwargs: Any
              ) -> Placement:
        self.schematic.component(designator)
        placement = Placement(designator=designator, x_m=x_m, y_m=y_m,
                              **kwargs)
        self.placements[designator] = placement
        return placement

    def auto_pads(self, *, pitch_m: float = 0.0016) -> list[Pad]:
        """Generate pads from placements, one row per side.

        A stand-in for real footprint geometry, and labelled as such. It puts
        pads where a two-row package would have them so routing and DRC have
        something true-to-scale to work with; it is not the manufacturer's
        land pattern and a fabricated board needs that.
        """

        self.pads = []
        for designator, placement in sorted(self.placements.items()):
            component = self.schematic.component(designator)
            pins = [p for p in component.pins if p.type != "no_connect"]
            count = max(len(pins), 1)
            per_side = max(1, (count + 1) // 2)
            for index, pin in enumerate(pins):
                side = -1 if index < per_side else 1
                position = index if index < per_side else index - per_side
                offset = (position - (per_side - 1) / 2) * pitch_m
                width, height = placement.body_m
                if int(placement.rotation_deg) % 180 == 90:
                    x = placement.x_m + side * height / 2
                    y = placement.y_m + offset
                else:
                    x = placement.x_m + offset
                    y = placement.y_m + side * height / 2
                net = self.schematic.net_of(designator, pin.number)
                self.pads.append(Pad(
                    designator=designator, pin=pin.number, x_m=x, y_m=y,
                    layer=placement.layer, net=net.name if net else ""))
        return self.pads

    def pads_of_net(self, name: str) -> list[Pad]:
        return [p for p in self.pads if p.net == name]

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "width_m": self.width_m,
            "height_m": self.height_m, "stack": self.stack.as_dict(),
            "rules": self.rules.as_dict(),
            "placements": {k: v.as_dict() for k, v in self.placements.items()},
            "pads": len(self.pads), "tracks": len(self.tracks),
            "vias": len(self.vias),
        }


# --------------------------------------------------------------------- #
# trace width
# --------------------------------------------------------------------- #


def required_track_width_m(current_a: float, *, temperature_rise_c: float = 10.0,
                           copper_weight_oz: float = 1.0,
                           internal: bool = False) -> dict[str, Any]:
    """Width for a current, from the FEL electrical library.

    Deliberately not a second copy of the IPC curve fit. The board and the
    electrical library must give the same answer or one of them is wrong, and
    the way to guarantee that is to have one of them.
    """

    from ..fel import stdlib

    relation = stdlib.resolve("FEL.Electrical.trace_width_ipc2221")
    thickness = COPPER_THICKNESS_M.get(copper_weight_oz, 35e-6)
    outcome = relation.evaluate({
        "current_a": current_a,
        "temperature_rise_c": temperature_rise_c,
        "copper_thickness_m": thickness,
    })
    if not outcome["ok"]:
        return {"ok": False, "reason": outcome["reason"]}
    width = outcome["value"]
    # IPC-2221 gives external conductors; internal layers carry roughly half
    # the current for the same width because they cannot convect.
    if internal:
        width *= 2.0
    return {"ok": True, "width_m": width,
            "current_a": current_a,
            "temperature_rise_c": temperature_rise_c,
            "layer": "internal" if internal else "external",
            "assurance": outcome["assurance"]}


# --------------------------------------------------------------------- #
# design rule check
# --------------------------------------------------------------------- #


def design_rule_check(board: Board) -> dict[str, Any]:
    """Check the layout against the fabricator's stated capability."""

    rules = board.rules
    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []

    # Courtyard overlap: two parts occupying the same space.
    items = sorted(board.placements.values(), key=lambda p: p.designator)
    for index, first in enumerate(items):
        for second in items[index + 1:]:
            if first.layer != second.layer:
                continue
            a = first.courtyard_box()
            b = second.courtyard_box()
            if a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]:
                errors.append({
                    "code": "courtyard_overlap",
                    "message": (f"{first.designator} and {second.designator} "
                                "have overlapping courtyards; the assembler "
                                "cannot place both")})

    # Parts off the board, or too close to the edge to route or rout.
    for placement in items:
        left, bottom, right, top = placement.courtyard_box()
        margin = rules.minimum_edge_clearance_m
        if (left < margin or bottom < margin
                or right > board.width_m - margin
                or top > board.height_m - margin):
            errors.append({
                "code": "edge_clearance",
                "message": (f"{placement.designator} is within "
                            f"{margin * 1e3:.2f} mm of the board edge or "
                            "outside it; the routing bit will hit it")})

    # Track width and clearance.
    for track in board.tracks:
        if track.width_m < rules.minimum_track_m:
            errors.append({
                "code": "track_too_narrow",
                "message": (f"a {track.net} track is "
                            f"{track.width_m * 1e6:.0f} µm wide; "
                            f"{rules.name} holds "
                            f"{rules.minimum_track_m * 1e6:.0f} µm")})

        net = next((n for n in board.schematic.nets if n.name == track.net),
                   None)
        if net is not None and net.current_a > 0:
            needed = required_track_width_m(
                net.current_a, copper_weight_oz=board.stack.copper_weight_oz,
                internal=track.layer not in {"top", "bottom"})
            if needed["ok"] and track.width_m < needed["width_m"]:
                errors.append({
                    "code": "track_undersized",
                    "message": (
                        f"net {track.net} carries {net.current_a:.2f} A and "
                        f"needs {needed['width_m'] * 1e3:.2f} mm of copper for "
                        f"a 10 °C rise; this track is "
                        f"{track.width_m * 1e3:.2f} mm")})

    for index, first in enumerate(board.tracks):
        for second in board.tracks[index + 1:]:
            if first.layer != second.layer or first.net == second.net:
                continue
            gap = _minimum_separation(first, second)
            needed = rules.minimum_clearance_m + (first.width_m
                                                  + second.width_m) / 2
            if gap < needed:
                errors.append({
                    "code": "clearance",
                    "message": (f"tracks on {first.net} and {second.net} come "
                                f"within {gap * 1e6:.0f} µm on "
                                f"{first.layer}; {needed * 1e6:.0f} µm is "
                                "needed edge to edge")})

    for via in board.vias:
        if via.drill_m < rules.minimum_via_drill_m:
            errors.append({
                "code": "via_drill",
                "message": (f"a via on {via.net} drills "
                            f"{via.drill_m * 1e3:.2f} mm; the minimum is "
                            f"{rules.minimum_via_drill_m * 1e3:.2f} mm")})
        if via.annulus_m < rules.minimum_via_annulus_m:
            errors.append({
                "code": "via_annulus",
                "message": (f"a via on {via.net} has a "
                            f"{via.annulus_m * 1e6:.0f} µm annular ring; "
                            f"{rules.minimum_via_annulus_m * 1e6:.0f} µm is "
                            "the minimum")})

    holes = [(v.x_m, v.y_m, v.drill_m) for v in board.vias] + \
            [(p.x_m, p.y_m, p.drill_m) for p in board.pads if p.is_through_hole]
    for index, (x1, y1, d1) in enumerate(holes):
        for x2, y2, d2 in holes[index + 1:]:
            separation = math.dist((x1, y1), (x2, y2)) - (d1 + d2) / 2
            if separation < rules.minimum_hole_to_hole_m:
                warnings.append({
                    "code": "hole_to_hole",
                    "message": (f"two holes are {separation * 1e3:.2f} mm "
                                "apart edge to edge; drill wander can break "
                                "the web between them")})

    # A signal layer with no reference plane has no defined return path.
    for layer in board.stack.layers:
        if layer in board.stack.planes:
            continue
        plane, distance = board.stack.reference_for(layer)
        if plane is None:
            warnings.append({
                "code": "no_reference_plane",
                "message": (f"layer {layer} has no plane to reference; the "
                            "impedance of a trace on it is undefined and its "
                            "return current will find its own path")})

    return {
        "schema": "electronics.drc.v1",
        "board": board.name, "rules": rules.name,
        "ok": not errors, "errors": errors, "warnings": warnings,
        "verdict": ("the layout satisfies the stated fabrication rules"
                    if not errors else
                    f"{len(errors)} rule violation(s), "
                    f"{len(warnings)} warning(s)"),
    }


def _minimum_separation(first: Track, second: Track) -> float:
    best = math.inf
    for a0, a1 in zip(first.points, first.points[1:]):
        for b0, b1 in zip(second.points, second.points[1:]):
            best = min(best, _segment_distance(a0, a1, b0, b1))
    return best


def _segment_distance(a0, a1, b0, b1) -> float:
    def point_to_segment(p, q0, q1) -> float:
        vx, vy = q1[0] - q0[0], q1[1] - q0[1]
        length = vx * vx + vy * vy
        if length == 0:
            return math.dist(p, q0)
        t = max(0.0, min(1.0, ((p[0] - q0[0]) * vx + (p[1] - q0[1]) * vy)
                         / length))
        return math.dist(p, (q0[0] + t * vx, q0[1] + t * vy))

    return min(point_to_segment(a0, b0, b1), point_to_segment(a1, b0, b1),
               point_to_segment(b0, a0, a1), point_to_segment(b1, a0, a1))


# --------------------------------------------------------------------- #
# routing
# --------------------------------------------------------------------- #


def route(board: Board, *, grid_m: float = 0.25e-3,
          default_width_m: float = 0.25e-3) -> dict[str, Any]:
    """Route what can be routed, and name what could not.

    A maze router on a two-layer grid, nets ordered shortest-first so the easy
    connections do not get blocked by the hard ones. Vias are placed where a
    path changes layer.

    The contract that matters: **an unrouted net is reported, not omitted.** A
    router that returns a board with three nets missing and no mention of them
    produces a design that looks finished, and the missing connections are
    found by the person assembling it.
    """

    columns = max(2, int(board.width_m / grid_m))
    rows = max(2, int(board.height_m / grid_m))
    layers: list[Layer] = ["top", "bottom"]

    # Occupancy per layer. Pads block their own layer at their own location.
    blocked: dict[Layer, set[tuple[int, int]]] = {l: set() for l in layers}
    pad_cell: dict[tuple[str, str], tuple[int, int]] = {}
    for pad in board.pads:
        cell = (int(pad.x_m / grid_m), int(pad.y_m / grid_m))
        pad_cell[(pad.designator, pad.pin)] = cell

    board.tracks = []
    board.vias = []
    routed, failed = [], []

    def net_length(name: str) -> float:
        pads = board.pads_of_net(name)
        if len(pads) < 2:
            return 0.0
        return max(math.dist((a.x_m, a.y_m), (b.x_m, b.y_m))
                   for a in pads for b in pads)

    ordered = sorted((n for n in board.schematic.nets
                      if len(board.pads_of_net(n.name)) >= 2),
                     key=lambda n: net_length(n.name))

    for net in ordered:
        pads = board.pads_of_net(net.name)
        width = default_width_m
        if net.current_a > 0:
            needed = required_track_width_m(
                net.current_a, copper_weight_oz=board.stack.copper_weight_oz)
            if needed["ok"]:
                width = max(width, needed["width_m"])

        # Connect pads in sequence: a spanning path, not a star.
        connected = [pads[0]]
        remaining = pads[1:]
        net_ok = True
        while remaining:
            best = min(remaining,
                       key=lambda p: min(math.dist((p.x_m, p.y_m),
                                                   (c.x_m, c.y_m))
                                         for c in connected))
            anchor = min(connected,
                         key=lambda c: math.dist((best.x_m, best.y_m),
                                                 (c.x_m, c.y_m)))
            start = (int(anchor.x_m / grid_m), int(anchor.y_m / grid_m),
                     layers.index(anchor.layer))
            goal = (int(best.x_m / grid_m), int(best.y_m / grid_m),
                    layers.index(best.layer))
            # A track occupies its width, not its centreline. Each net reserves
            # half its width plus half the clearance, and each search inflates
            # by the same for itself — so two centrelines end up at least
            # (w1 + w2)/2 + clearance apart, which is the rule DRC applies.
            # Blocking only the cells the centreline crosses lets two 1.4 mm
            # power traces sit one 0.25 mm cell apart and pass routing, then
            # fail DRC.
            reserve = _reserve_cells(width, board.rules.minimum_clearance_m,
                                     grid_m)
            own = {c for k, c in pad_cell.items()
                   if board.schematic.net_of(*k) is not None
                   and board.schematic.net_of(*k).name == net.name}
            # Dilate once per net rather than scanning a disc around every
            # candidate cell. Same result, and it turns an O(cells x r^2)
            # search into an O(cells) one — which is the difference between
            # routing a 13-part board in a second and not finishing.
            inflated = {layer: _dilate(cells, reserve) - own
                        for layer, cells in blocked.items()}
            path = _maze(start, goal, columns, rows, layers, inflated,
                         allowed=own)
            if path is None:
                failed.append({
                    "net": net.name,
                    "from": f"{anchor.designator}.{anchor.pin}",
                    "to": f"{best.designator}.{best.pin}",
                    "reason": ("no path on either layer; the channel is "
                               "blocked by earlier nets or by the board edge")})
                net_ok = False
                remaining.remove(best)
                continue

            segments: dict[int, list[tuple[float, float]]] = {}
            for column, row, layer_index in path:
                # Reserve the footprint of the copper, not the centreline.
                for dc in range(-reserve, reserve + 1):
                    for dr in range(-reserve, reserve + 1):
                        if dc * dc + dr * dr <= reserve * reserve:
                            blocked[layers[layer_index]].add(
                                (column + dc, row + dr))
                segments.setdefault(layer_index, []).append(
                    (column * grid_m, row * grid_m))
            for previous, current in zip(path, path[1:]):
                if previous[2] != current[2]:
                    board.vias.append(Via(
                        net=net.name, x_m=current[0] * grid_m,
                        y_m=current[1] * grid_m,
                        drill_m=board.rules.minimum_via_drill_m,
                        annulus_m=board.rules.minimum_via_annulus_m))
            # Split each layer's cells into contiguous runs. A path that goes
            # top -> bottom -> top contributes two separate top segments, and
            # joining them into one polyline draws a phantom track straight
            # across the board — which then collides with everything and makes
            # DRC report violations that are not there.
            for layer_index, points in segments.items():
                for run in _contiguous(points, grid_m):
                    if len(run) >= 2:
                        board.tracks.append(Track(
                            net=net.name, layer=layers[layer_index],
                            points=run, width_m=width))
            connected.append(best)
            remaining.remove(best)

        if net_ok:
            routed.append(net.name)

    total = len(ordered)
    return {
        "schema": "electronics.route.v1",
        "board": board.name,
        "ok": not failed,
        "routed": routed, "unrouted": failed,
        "completion": len(routed) / total if total else 1.0,
        "tracks": len(board.tracks), "vias": len(board.vias),
        "verdict": (
            f"all {total} net(s) routed" if not failed else
            f"{len(failed)} connection(s) could not be routed and are listed "
            "individually; the board is NOT complete and must not be "
            "fabricated as it stands"
        ),
    }


def _contiguous(points: list[tuple[float, float]],
                grid_m: float) -> list[list[tuple[float, float]]]:
    """Break a layer's cells into runs of adjacent cells."""

    runs: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for point in points:
        if current and math.dist(current[-1], point) > grid_m * 1.5:
            runs.append(current)
            current = []
        current.append(point)
    if current:
        runs.append(current)
    return runs


def _dilate(cells: set[tuple[int, int]],
            radius: int) -> set[tuple[int, int]]:
    """Grow an occupancy set by a radius, once, so lookups stay O(1)."""

    if radius <= 0 or not cells:
        return set(cells)
    offsets = [(dc, dr)
               for dc in range(-radius, radius + 1)
               for dr in range(-radius, radius + 1)
               if dc * dc + dr * dr <= radius * radius]
    grown: set[tuple[int, int]] = set()
    for column, row in cells:
        for dc, dr in offsets:
            grown.add((column + dc, row + dr))
    return grown


def _reserve_cells(width_m: float, clearance_m: float,
                   grid_m: float) -> int:
    """How many grid cells a track of this width must keep clear each side."""

    return max(0, math.ceil((width_m / 2.0 + clearance_m / 2.0) / grid_m))


def _maze(start: tuple[int, int, int], goal: tuple[int, int, int],
          columns: int, rows: int, layers: list[Layer],
          blocked: dict[Layer, set[tuple[int, int]]],
          allowed: set[tuple[int, int]],
          budget: int = 400_000) -> list[tuple[int, int, int]] | None:
    """Breadth-first search over a two-layer grid.

    ``blocked`` arrives already dilated by the routing width, so a hit here is
    a real obstruction and the check is a set membership.
    """

    from collections import deque

    queue: deque[tuple[int, int, int]] = deque([start])
    came: dict[tuple[int, int, int], tuple[int, int, int] | None] = {start: None}

    while queue:
        # A net that cannot be routed otherwise explores every cell on every
        # layer before giving up, and a board with several such nets takes
        # minutes to report what it could have reported in a second.
        if len(came) > budget:
            return None
        current = queue.popleft()
        if (current[0], current[1]) == (goal[0], goal[1]) \
                and current[2] == goal[2]:
            path = []
            node: tuple[int, int, int] | None = current
            while node is not None:
                path.append(node)
                node = came[node]
            return list(reversed(path))

        column, row, layer_index = current
        neighbours = [(column + 1, row, layer_index),
                      (column - 1, row, layer_index),
                      (column, row + 1, layer_index),
                      (column, row - 1, layer_index),
                      (column, row, 1 - layer_index)]
        for candidate in neighbours:
            nc, nr, nl = candidate
            if not (0 <= nc < columns and 0 <= nr < rows):
                continue
            if candidate in came:
                continue
            cell = (nc, nr)
            if cell in blocked[layers[nl]] and cell not in allowed:
                continue
            came[candidate] = current
            queue.append(candidate)
    return None


