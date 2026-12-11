"""Constrained sketcher: constraints must move geometry, not decorate it."""

from __future__ import annotations

import json

import pytest

from physical_agent.hardware.sketch_constraints import (
    ConstrainedSketch,
    SketchConstraint,
    SketchLine,
    SketchPoint,
    compile_to_sketch,
    constrained_rectangle,
    measure_constraint,
    solve_sketch,
)


def test_horizontal_moves_endpoint_y() -> None:
    sketch = ConstrainedSketch(
        id="s",
        points=[
            SketchPoint(id="a", x_m=0.0, y_m=0.0, fixed=True),
            SketchPoint(id="b", x_m=0.05, y_m=0.01),
        ],
        lines=[SketchLine(id="e", a="a", b="b")],
        constraints=[SketchConstraint(id="h", kind="horizontal", a="e")],
    )
    report = solve_sketch(sketch)
    assert report.passed is True
    assert abs(sketch.point("b").y_m) <= 1e-6


def test_distance_sets_exact_separation() -> None:
    sketch = ConstrainedSketch(
        id="s",
        points=[
            SketchPoint(id="a", x_m=0.0, y_m=0.0, fixed=True),
            SketchPoint(id="b", x_m=0.02, y_m=0.0),
        ],
        constraints=[
            SketchConstraint(
                id="d", kind="distance", a="a", b="b", value_m=0.080
            )
        ],
    )
    report = solve_sketch(sketch)
    assert report.passed is True
    span = abs(sketch.point("b").x_m - sketch.point("a").x_m)
    assert span == pytest.approx(0.080, abs=1e-5)


def test_coincident_merges_within_tolerance() -> None:
    sketch = ConstrainedSketch(
        id="s",
        points=[
            SketchPoint(id="a", x_m=0.0, y_m=0.0, fixed=True),
            SketchPoint(id="b", x_m=0.01, y_m=-0.004),
        ],
        constraints=[
            SketchConstraint(id="c", kind="coincident", a="a", b="b")
        ],
    )
    report = solve_sketch(sketch)
    assert report.passed is True
    assert sketch.point("b").x_m == pytest.approx(0.0, abs=1e-6)
    assert sketch.point("b").y_m == pytest.approx(0.0, abs=1e-6)


def test_perpendicular_residual_zero() -> None:
    sketch = ConstrainedSketch(
        id="s",
        points=[
            SketchPoint(id="a", x_m=0.0, y_m=0.0, fixed=True),
            SketchPoint(id="b", x_m=0.04, y_m=0.0, fixed=True),
            SketchPoint(id="c", x_m=0.01, y_m=0.03),
        ],
        lines=[
            SketchLine(id="e0", a="a", b="b"),
            SketchLine(id="e1", a="a", b="c"),
        ],
        constraints=[
            SketchConstraint(id="p", kind="perpendicular", a="e0", b="e1")
        ],
    )
    report = solve_sketch(sketch)
    assert report.passed is True
    residual, _ = measure_constraint(sketch, sketch.constraints[0])
    assert residual <= 1e-5


def test_parallel_lines_share_direction() -> None:
    sketch = ConstrainedSketch(
        id="s",
        points=[
            SketchPoint(id="a", x_m=0.0, y_m=0.0, fixed=True),
            SketchPoint(id="b", x_m=0.05, y_m=0.0, fixed=True),
            SketchPoint(id="c", x_m=0.0, y_m=0.02, fixed=True),
            SketchPoint(id="d", x_m=0.04, y_m=0.03),
        ],
        lines=[
            SketchLine(id="e0", a="a", b="b"),
            SketchLine(id="e1", a="c", b="d"),
        ],
        constraints=[
            SketchConstraint(id="p", kind="parallel", a="e0", b="e1")
        ],
    )
    report = solve_sketch(sketch)
    assert report.passed is True
    residual, _ = measure_constraint(sketch, sketch.constraints[0])
    assert residual <= 1e-5


def test_overconstrained_reports_failure_not_silent() -> None:
    sketch = ConstrainedSketch(
        id="s",
        points=[
            SketchPoint(id="a", x_m=0.0, y_m=0.0, fixed=True),
            SketchPoint(id="b", x_m=0.05, y_m=0.0, fixed=True),
        ],
        constraints=[
            SketchConstraint(
                id="d1", kind="distance", a="a", b="b", value_m=0.05
            ),
            SketchConstraint(
                id="d2", kind="distance", a="a", b="b", value_m=0.08,
                tolerance_m=1e-6,
            ),
        ],
    )
    report = solve_sketch(sketch)
    assert report.passed is False
    assert report.status == "failed"
    assert any(not item.passed for item in report.violations)


def test_underconstrained_reports_dof() -> None:
    sketch = ConstrainedSketch(
        id="s",
        points=[
            SketchPoint(id="a", x_m=0.0, y_m=0.0, fixed=True),
            SketchPoint(id="b", x_m=0.03, y_m=0.01),
        ],
        lines=[SketchLine(id="e", a="a", b="b")],
        constraints=[SketchConstraint(id="h", kind="horizontal", a="e")],
    )
    report = solve_sketch(sketch)
    assert report.passed is True
    assert report.status == "underconstrained"
    assert report.dof_estimate > 0


def test_constrained_rectangle_compiles_to_closed_loop() -> None:
    sketch = constrained_rectangle("plate", 0.100, 0.060)
    built = compile_to_sketch(sketch)
    assert abs(built.outer.signed_area()) == pytest.approx(0.006, rel=1e-3)
    assert built.validate_geometry() == []


def test_round_trip_json_keeps_constraints() -> None:
    sketch = constrained_rectangle("plate", 0.080, 0.040)
    payload = json.loads(json.dumps(sketch.as_dict()))
    restored = ConstrainedSketch.model_validate(payload)
    assert len(restored.constraints) == len(sketch.constraints)
    assert restored.constraints[0].kind == "horizontal"
