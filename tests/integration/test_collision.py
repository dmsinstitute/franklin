"""Collision geometry that keeps the holes the part has.

The property under test is narrow: a bore modelled in the B-rep must be a bore
an engine can see. A convex hull cannot do this — the hull of an annulus is a
disc, so handing a physics engine the tessellation *fills* the very hole the
part was modelled with.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from physical_agent.hardware.collision import (
    DEFAULT_RESOLUTION,
    decompose_sketch,
    sketch_mask,
)
from physical_agent.hardware.massprops import _inside
from physical_agent.hardware.sketch import Sketch, circle, rectangle

pytestmark = pytest.mark.slow


def _covers(solids, points: np.ndarray) -> np.ndarray:
    hit = np.zeros(len(points), dtype=bool)
    for solid in solids:
        hit |= _inside(solid, points)
    return hit


# --- the decomposition is right ---------------------------------------------- #


def test_a_plain_rectangle_needs_exactly_one_box() -> None:
    """The greedy cover must not shatter a shape that is already convex."""

    solids, report = decompose_sketch(
        Sketch(id="p", outer=rectangle(0.10, 0.06)), 0.008
    )
    assert report.box_count == 1
    assert report.area_error < 0.01


def test_boxes_are_disjoint() -> None:
    """Overlapping boxes double-count material and mis-state contact.

    The first version of the histogram scan produced overlapping rectangles and
    reported 581% area, which is how this test came to exist.
    """

    ring = Sketch(id="r", outer=circle(0.014), inner=[circle(0.006)])
    solids, report = decompose_sketch(ring, 0.008)
    assert report.covered_area_m2 <= report.exact_area_m2 * 1.02, (
        "covering more area than the sketch has means the boxes overlap"
    )
    assert report.area_error < 0.05


def test_the_bore_of_an_annulus_stays_open() -> None:
    """The case a convex hull destroys."""

    bore, outer = 0.006, 0.014
    ring = Sketch(id="r", outer=circle(outer), inner=[circle(bore)])
    solids, report = decompose_sketch(ring, 0.008)

    assert report.holes_preserved == 1
    # Along the axis, and anywhere well inside the bore, there must be nothing.
    axis = np.array([[0.0, 0.0, z] for z in np.linspace(-0.003, 0.003, 9)])
    assert not _covers(solids, axis).any()

    ring_of_probes = np.array(
        [
            [0.7 * bore * math.cos(a), 0.7 * bore * math.sin(a), 0.0]
            for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)
        ]
    )
    assert not _covers(solids, ring_of_probes).any()

    # And the material itself is covered.
    mid = (bore + outer) / 2.0
    material = np.array(
        [
            [mid * math.cos(a), mid * math.sin(a), 0.0]
            for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)
        ]
    )
    assert _covers(solids, material).mean() > 0.85


def test_finer_cells_track_the_shape_more_closely() -> None:
    ring = Sketch(id="r", outer=circle(0.02), inner=[circle(0.008)])
    coarse = decompose_sketch(ring, 0.006, resolution=16)[1]
    fine = decompose_sketch(ring, 0.006, resolution=64)[1]
    assert fine.area_error < coarse.area_error
    assert fine.cell_m < coarse.cell_m


def test_the_box_budget_is_respected() -> None:
    """An engine cannot step a thousand geoms, so the cover is capped."""

    ring = Sketch(id="r", outer=circle(0.05), inner=[circle(0.02)])
    solids, report = decompose_sketch(ring, 0.01, resolution=96, max_boxes=20)
    assert len(solids) <= 20 and report.box_count <= 20


def test_a_zero_depth_extrusion_is_refused() -> None:
    with pytest.raises(ValueError, match="depth_m must be positive"):
        decompose_sketch(Sketch(id="p", outer=rectangle(0.1, 0.1)), 0.0)


def test_the_mask_has_the_hole_in_it() -> None:
    mask, _, _ = sketch_mask(
        Sketch(id="r", outer=circle(0.014), inner=[circle(0.006)]),
        DEFAULT_RESOLUTION,
    )
    rows, columns = mask.shape
    assert not mask[rows // 2, columns // 2], "the bore centre must be empty"
    assert mask.any(), "and the material must not be"


# --- what it fixes on a real part -------------------------------------------- #


def test_a_machined_bearing_collides_as_a_ring_not_a_puck() -> None:
    pytest.importorskip("cadquery")
    from physical_agent.hardware.machined import bored_bearing

    part = bored_bearing("6001-2RS")
    assert part.parameters["collision_kind"] == "convex_boxes"
    assert part.parameters["collision_box_count"] > 8
    assert part.parameters["collision_area_error"] < 0.05

    axis = np.array([[0.0, 0.0, z] for z in np.linspace(-0.003, 0.003, 9)])
    assert not _covers(part.solids, axis).any(), (
        "a shaft must be able to pass through the bore"
    )


def test_a_machined_link_leaves_both_pivot_bores_open() -> None:
    pytest.importorskip("cadquery")
    from physical_agent.hardware.machined import machined_link

    length = 0.200
    part = machined_link(length, bore_m=0.008)
    pivots = np.array(
        [[-length / 2, 0.0, 0.005], [length / 2, 0.0, 0.005]]
    )
    assert not _covers(part.solids, pivots).any()
    # The material between them is still there.
    assert _covers(part.solids, np.array([[0.0, 0.0, 0.003]])).all()


def test_the_primitive_bearing_bore_was_already_open() -> None:
    """The control, and it corrects an overclaim.

    A ``tube`` primitive keeps its inner radius, so the catalogue bearing never
    blocked its own bore. What the primitives cannot represent is a hole that
    is not a concentric annulus — which is why this module is keyed to sketch
    regions rather than to bearings.
    """

    from physical_agent.hardware.catalogue import build

    part = build("ball_bearing", designation="6001-2RS")
    axis = np.array([[0.0, 0.0, z] for z in np.linspace(-0.003, 0.003, 9)])
    assert not _covers(part.solids, axis).any()
    assert part.parameters.get("collision_kind") != "convex_boxes"


def test_an_envelope_box_would_block_a_bore_and_the_decomposition_does_not() -> None:
    """The comparison that is actually about this change.

    A feature-tree part used to carry one box covering its whole extent. That
    is what filled the holes, and it is what the decomposition replaces.
    """

    pytest.importorskip("cadquery")
    from physical_agent.hardware.machined import machined_link
    from physical_agent.hardware.solids import Solid, Transform

    part = machined_link(0.200, bore_m=0.008)
    low, high = part.mesh().bounds()
    envelope = [
        Solid(
            shape="box",
            size_m=tuple(float(high[i] - low[i]) for i in range(3)),
            transform=Transform(
                position_m=tuple(float((high[i] + low[i]) / 2) for i in range(3))
            ),
        )
    ]
    pivots = np.array([[-0.1, 0.0, 0.005], [0.1, 0.0, 0.005]])
    assert _covers(envelope, pivots).all(), "the old envelope filled both bores"
    assert not _covers(part.solids, pivots).any(), "the decomposition does not"
