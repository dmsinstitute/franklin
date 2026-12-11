"""Constrained 2D sketcher: entities, constraints, and a discrete solver.

A plain ``Sketch`` is a finished loop of segments — fine for MCP payloads, not
an authoring tool. This module is the authoring layer: named points, lines and
arcs plus constraints (coincident, horizontal, vertical, distance, parallel,
perpendicular). A small iterative solver updates free point coordinates; the
result compiles into a closed ``Sketch`` that ``features.build_part_design``
already understands.

This is not a full variational CAD kernel. Residuals and an estimated DOF are
reported; overconstrained systems fail rather than inventing a compromise.
Fidelity of the solve is ``estimated``.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .sketch import Loop, Segment, Sketch

SketchConstraintKind = Literal[
    "coincident",
    "horizontal",
    "vertical",
    "distance",
    "parallel",
    "perpendicular",
    "fixed",
]

_STEP = 0.55


class SketchPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    x_m: float
    y_m: float
    fixed: bool = False

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SketchLine(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    a: str
    b: str

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SketchArc(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    a: str
    b: str
    bulge: float = 1.0

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SketchConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: SketchConstraintKind
    a: str
    b: str | None = None
    value_m: float | None = None
    tolerance_m: float = 1e-6
    enabled: bool = True

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ConstraintViolation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    constraint_id: str
    kind: SketchConstraintKind
    residual: float
    passed: bool
    detail: str


class SketchSolveReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    status: Literal["solved", "underconstrained", "failed"] = "failed"
    iterations: int = 0
    dof_estimate: int = 0
    constraint_count: int = 0
    free_point_count: int = 0
    violations: list[ConstraintViolation] = Field(default_factory=list)
    fidelity: str = "estimated"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["note"] = (
            "Successive-projection solve on free sketch points; not a full "
            "variational kernel. Continuous uniqueness is unproven."
        )
        return payload


class ConstrainedSketch(BaseModel):
    """Editable sketch: points + edges + constraints, compilable to a Sketch."""

    model_config = ConfigDict(extra="forbid")

    id: str
    plane: Literal["XY", "XZ", "YZ"] = "XY"
    offset_m: float = 0.0
    points: list[SketchPoint] = Field(default_factory=list)
    lines: list[SketchLine] = Field(default_factory=list)
    arcs: list[SketchArc] = Field(default_factory=list)
    constraints: list[SketchConstraint] = Field(default_factory=list)
    outer_loop: list[str] = Field(default_factory=list)
    inner_loops: list[list[str]] = Field(default_factory=list)
    last_solve: dict[str, Any] = Field(default_factory=dict)

    def point(self, point_id: str) -> SketchPoint:
        for item in self.points:
            if item.id == point_id:
                return item
        raise KeyError(f"sketch {self.id!r} has no point {point_id!r}")

    def line(self, line_id: str) -> SketchLine:
        for item in self.lines:
            if item.id == line_id:
                return item
        raise KeyError(f"sketch {self.id!r} has no line {line_id!r}")

    def edge_endpoints(self, edge_id: str) -> tuple[str, str]:
        for item in self.lines:
            if item.id == edge_id:
                return item.a, item.b
        for item in self.arcs:
            if item.id == edge_id:
                return item.a, item.b
        raise KeyError(f"sketch {self.id!r} has no edge {edge_id!r}")

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def constrained_rectangle(
    sketch_id: str,
    width_m: float,
    height_m: float,
    *,
    plane: Literal["XY", "XZ", "YZ"] = "XY",
    origin_m: tuple[float, float] = (0.0, 0.0),
) -> ConstrainedSketch:
    """A rectangle defined by distance + H/V constraints, not freehand corners."""

    if width_m <= 0 or height_m <= 0:
        raise ValueError("width_m and height_m must be positive")
    ox, oy = origin_m
    points = [
        SketchPoint(id="p0", x_m=ox, y_m=oy, fixed=True),
        SketchPoint(id="p1", x_m=ox + width_m * 0.7, y_m=oy),
        SketchPoint(id="p2", x_m=ox + width_m * 0.7, y_m=oy + height_m * 0.7),
        SketchPoint(id="p3", x_m=ox, y_m=oy + height_m * 0.7),
    ]
    lines = [
        SketchLine(id="e0", a="p0", b="p1"),
        SketchLine(id="e1", a="p1", b="p2"),
        SketchLine(id="e2", a="p2", b="p3"),
        SketchLine(id="e3", a="p3", b="p0"),
    ]
    constraints = [
        SketchConstraint(id="h0", kind="horizontal", a="e0"),
        SketchConstraint(id="h1", kind="horizontal", a="e2"),
        SketchConstraint(id="v0", kind="vertical", a="e1"),
        SketchConstraint(id="v1", kind="vertical", a="e3"),
        SketchConstraint(id="w", kind="distance", a="p0", b="p1", value_m=width_m),
        SketchConstraint(id="h", kind="distance", a="p0", b="p3", value_m=height_m),
    ]
    sketch = ConstrainedSketch(
        id=sketch_id,
        plane=plane,
        points=points,
        lines=lines,
        constraints=constraints,
        outer_loop=["e0", "e1", "e2", "e3"],
    )
    report = solve_sketch(sketch)
    if not report.passed:
        raise ValueError(
            "constrained rectangle failed to solve: "
            + "; ".join(item.detail for item in report.violations)
        )
    return sketch


def _coords(sketch: ConstrainedSketch) -> dict[str, np.ndarray]:
    return {
        item.id: np.array([item.x_m, item.y_m], dtype=float)
        for item in sketch.points
    }


def _write_coords(sketch: ConstrainedSketch, coords: dict[str, np.ndarray]) -> None:
    for item in sketch.points:
        if item.fixed:
            continue
        xy = coords[item.id]
        item.x_m = float(xy[0])
        item.y_m = float(xy[1])


def _line_direction(
    sketch: ConstrainedSketch, coords: dict[str, np.ndarray], line_id: str
) -> np.ndarray:
    line = sketch.line(line_id)
    return coords[line.b] - coords[line.a]


@gated("sketch_constraints.measure_constraint")
def measure_constraint(
    sketch: ConstrainedSketch,
    constraint: SketchConstraint,
    coords: dict[str, np.ndarray] | None = None,
) -> tuple[float, str]:
    coords = coords or _coords(sketch)
    kind = constraint.kind
    if kind == "fixed":
        return 0.0, f"{constraint.a} is anchored"
    if kind == "coincident":
        if constraint.b is None:
            raise ValueError(f"{constraint.id}: coincident needs two points")
        delta = coords[constraint.a] - coords[constraint.b]
        return float(np.linalg.norm(delta)), (
            f"|{constraint.a}-{constraint.b}|={float(np.linalg.norm(delta)):.6g} m"
        )
    if kind == "horizontal":
        direction = _line_direction(sketch, coords, constraint.a)
        return abs(float(direction[1])), f"dy={float(direction[1]):.6g} m"
    if kind == "vertical":
        direction = _line_direction(sketch, coords, constraint.a)
        return abs(float(direction[0])), f"dx={float(direction[0]):.6g} m"
    if kind == "distance":
        if constraint.b is None or constraint.value_m is None:
            raise ValueError(f"{constraint.id}: distance needs two points and value_m")
        actual = float(np.linalg.norm(coords[constraint.a] - coords[constraint.b]))
        return abs(actual - constraint.value_m), (
            f"|{constraint.a}-{constraint.b}|={actual:.6g} m "
            f"(want {constraint.value_m:.6g})"
        )
    if kind == "parallel":
        if constraint.b is None:
            raise ValueError(f"{constraint.id}: parallel needs two lines")
        u = _line_direction(sketch, coords, constraint.a)
        v = _line_direction(sketch, coords, constraint.b)
        cross = float(u[0] * v[1] - u[1] * v[0])
        scale = max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12)
        return abs(cross) / scale, f"sin(theta)={abs(cross) / scale:.6g}"
    if kind == "perpendicular":
        if constraint.b is None:
            raise ValueError(f"{constraint.id}: perpendicular needs two lines")
        u = _line_direction(sketch, coords, constraint.a)
        v = _line_direction(sketch, coords, constraint.b)
        dot = float(u @ v)
        scale = max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12)
        return abs(dot) / scale, f"cos(theta)={abs(dot) / scale:.6g}"
    raise ValueError(f"unknown constraint kind {kind!r}")


def _apply_constraint(
    sketch: ConstrainedSketch,
    constraint: SketchConstraint,
    coords: dict[str, np.ndarray],
) -> None:
    fixed = {item.id for item in sketch.points if item.fixed}
    kind = constraint.kind

    def movable(point_id: str) -> bool:
        return point_id not in fixed

    if kind == "fixed":
        for item in sketch.points:
            if item.id == constraint.a:
                item.fixed = True
        return

    if kind == "coincident":
        assert constraint.b is not None
        a, b = constraint.a, constraint.b
        if movable(a) and movable(b):
            mid = 0.5 * (coords[a] + coords[b])
            coords[a] = coords[a] + _STEP * (mid - coords[a])
            coords[b] = coords[b] + _STEP * (mid - coords[b])
        elif movable(a):
            coords[a] = coords[a] + _STEP * (coords[b] - coords[a])
        elif movable(b):
            coords[b] = coords[b] + _STEP * (coords[a] - coords[b])
        return

    if kind in {"horizontal", "vertical"}:
        line = sketch.line(constraint.a)
        a, b = line.a, line.b
        if not (movable(a) or movable(b)):
            return
        pa, pb = coords[a].copy(), coords[b].copy()
        # Snap free endpoints to the fixed endpoint; average when both free.
        if kind == "horizontal":
            if movable(a) and not movable(b):
                target_y = pb[1]
            elif movable(b) and not movable(a):
                target_y = pa[1]
            else:
                target_y = 0.5 * (pa[1] + pb[1])
            if movable(a):
                coords[a][1] += _STEP * (target_y - pa[1])
            if movable(b):
                coords[b][1] += _STEP * (target_y - pb[1])
        else:
            if movable(a) and not movable(b):
                target_x = pb[0]
            elif movable(b) and not movable(a):
                target_x = pa[0]
            else:
                target_x = 0.5 * (pa[0] + pb[0])
            if movable(a):
                coords[a][0] += _STEP * (target_x - pa[0])
            if movable(b):
                coords[b][0] += _STEP * (target_x - pb[0])
        return

    if kind == "distance":
        assert constraint.b is not None and constraint.value_m is not None
        a, b = constraint.a, constraint.b
        delta = coords[b] - coords[a]
        length = float(np.linalg.norm(delta))
        if length < 1e-15:
            delta = np.array([1.0, 0.0])
            length = 1.0
        unit = delta / length
        target = constraint.value_m
        if movable(a) and movable(b):
            mid = 0.5 * (coords[a] + coords[b])
            new_a = mid - 0.5 * target * unit
            new_b = mid + 0.5 * target * unit
            old_a = mid - 0.5 * length * unit
            old_b = mid + 0.5 * length * unit
            coords[a] = (1 - _STEP) * old_a + _STEP * new_a
            coords[b] = (1 - _STEP) * old_b + _STEP * new_b
        elif movable(b):
            coords[b] = coords[a] + unit * ((1 - _STEP) * length + _STEP * target)
        elif movable(a):
            coords[a] = coords[b] - unit * ((1 - _STEP) * length + _STEP * target)
        return

    if kind in {"parallel", "perpendicular"}:
        assert constraint.b is not None
        line_a = sketch.line(constraint.a)
        line_b = sketch.line(constraint.b)
        u = coords[line_a.b] - coords[line_a.a]
        if float(np.linalg.norm(u)) < 1e-15:
            return
        u = u / np.linalg.norm(u)
        if kind == "perpendicular":
            u = np.array([-u[1], u[0]])
        for point_id, anchor_id in ((line_b.b, line_b.a), (line_b.a, line_b.b)):
            if not movable(point_id):
                continue
            span = coords[point_id] - coords[anchor_id]
            length = float(np.linalg.norm(span))
            if length < 1e-15:
                continue
            target_dir = u if float(span @ u) >= 0 else -u
            desired = coords[anchor_id] + target_dir * length
            coords[point_id] = coords[point_id] + _STEP * (desired - coords[point_id])
            break


@gated("sketch_constraints.solve_sketch")
def solve_sketch(
    sketch: ConstrainedSketch,
    *,
    iterations: int = 48,
) -> SketchSolveReport:
    """Move free points until constraints are within tolerance."""

    enabled = [item for item in sketch.constraints if item.enabled]
    free = [item for item in sketch.points if not item.fixed]
    equation_like = sum(1 for item in enabled if item.kind != "fixed")
    dof = max(len(free) * 2 - equation_like, 0)

    coords = _coords(sketch)
    for _ in range(max(iterations, 1)):
        before = {key: value.copy() for key, value in coords.items()}
        for constraint in enabled:
            _apply_constraint(sketch, constraint, coords)
        _write_coords(sketch, coords)
        coords = _coords(sketch)
        drift = sum(float(np.linalg.norm(coords[key] - before[key])) for key in coords)
        if drift < 1e-12:
            break

    violations: list[ConstraintViolation] = []
    for constraint in enabled:
        if constraint.kind == "fixed":
            continue
        residual, detail = measure_constraint(sketch, constraint)
        violations.append(
            ConstraintViolation(
                constraint_id=constraint.id,
                kind=constraint.kind,
                residual=residual,
                passed=residual <= constraint.tolerance_m,
                detail=detail,
            )
        )

    failed = [item for item in violations if not item.passed]
    if failed:
        status: Literal["solved", "underconstrained", "failed"] = "failed"
        passed = False
    elif dof > 0:
        status = "underconstrained"
        passed = True
    else:
        status = "solved"
        passed = True

    report = SketchSolveReport(
        passed=passed,
        status=status,
        iterations=iterations,
        dof_estimate=dof,
        constraint_count=len(enabled),
        free_point_count=len(free),
        violations=violations,
    )
    sketch.last_solve = report.as_dict()
    return report


def _loop_from_edges(sketch: ConstrainedSketch, edge_ids: list[str]) -> Loop:
    if len(edge_ids) < 2:
        raise ValueError("a loop needs at least two edges")
    coords = _coords(sketch)
    ordered: list[tuple[str, str, str, float]] = []
    prev_end: str | None = None
    unused = list(edge_ids)
    while unused:
        matched = None
        for edge_id in unused:
            a, b = sketch.edge_endpoints(edge_id)
            bulge = 0.0
            kind = "line"
            for arc in sketch.arcs:
                if arc.id == edge_id:
                    bulge = arc.bulge
                    kind = "arc"
                    break
            if prev_end is None:
                matched = (edge_id, a, b, bulge if kind == "arc" else 0.0)
                break
            if a == prev_end:
                matched = (edge_id, a, b, bulge if kind == "arc" else 0.0)
                break
            if b == prev_end:
                matched = (edge_id, b, a, -bulge if kind == "arc" else 0.0)
                break
        if matched is None:
            raise ValueError(
                f"edges {edge_ids} do not form a connected loop (stuck after {prev_end})"
            )
        ordered.append(matched)
        unused.remove(matched[0])
        prev_end = matched[2]

    start_id = ordered[0][1]
    start = (float(coords[start_id][0]), float(coords[start_id][1]))
    segments: list[Segment] = []
    for _, _, end_id, bulge in ordered:
        end = (float(coords[end_id][0]), float(coords[end_id][1]))
        if abs(bulge) > 1e-12:
            segments.append(Segment(kind="arc", to=end, bulge=float(bulge)))
        else:
            segments.append(Segment(kind="line", to=end))
    return Loop(start=start, segments=segments)


@gated("sketch_constraints.compile_to_sketch")
def compile_to_sketch(sketch: ConstrainedSketch) -> Sketch:
    """Turn a solved constrained sketch into a buildable ``Sketch``."""

    if not sketch.outer_loop:
        raise ValueError(f"constrained sketch {sketch.id!r} has no outer_loop")
    outer = _loop_from_edges(sketch, sketch.outer_loop)
    inners = [_loop_from_edges(sketch, loop) for loop in sketch.inner_loops]
    return Sketch(
        id=sketch.id,
        plane=sketch.plane,
        offset_m=sketch.offset_m,
        outer=outer,
        inner=inners,
    )


def prepare_constrained_sketches(
    constrained: list[ConstrainedSketch],
) -> tuple[list[Sketch], list[SketchSolveReport]]:
    compiled: list[Sketch] = []
    reports: list[SketchSolveReport] = []
    for item in constrained:
        report = solve_sketch(item)
        reports.append(report)
        if report.status == "failed":
            continue
        compiled.append(compile_to_sketch(item))
    return compiled, reports


__all__ = [
    "ConstrainedSketch",
    "ConstraintViolation",
    "SketchArc",
    "SketchConstraint",
    "SketchConstraintKind",
    "SketchLine",
    "SketchPoint",
    "SketchSolveReport",
    "compile_to_sketch",
    "constrained_rectangle",
    "measure_constraint",
    "prepare_constrained_sketches",
    "solve_sketch",
]
