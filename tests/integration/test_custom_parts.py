"""Modelling a part the catalogue does not contain.

The bar here is volume, not appearance. A pocket that draws an inset and
removes nothing looks identical on screen to one that cuts, so every test
compares the built solid against a volume worked out by hand. That is also how
two real errors were found: sketch arcs were being flattened to polylines
before extrusion (0.009% under size on a bore), and arc midpoints were placed
on the wrong side of their chord (8.9% under on a rounded outline, invisible on
a circle because both arcs flipped together).
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("cadquery")

from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.features import (
    Feature,
    PartDesign,
    build_part_design,
    get_part_designs,
    rebuild_part_designs,
    save_part_design,
)
from physical_agent.hardware.sketch import (
    Sketch,
    circle,
    polygon,
    rectangle,
    rounded_rectangle,
)

pytestmark = pytest.mark.slow

CM3 = 1e6


def build(design: PartDesign):
    part, report = build_part_design(design)
    assert report.built, report.failure
    assert part is not None
    return part, report


# --- sketches know their own area exactly ---------------------------------- #


@pytest.mark.parametrize(
    ("loop", "expected"),
    [
        (rectangle(0.10, 0.06), 0.10 * 0.06),
        (circle(0.03), math.pi * 0.03**2),
        (
            rounded_rectangle(0.10, 0.06, 0.015),
            0.10 * 0.06 - (4 - math.pi) * 0.015**2,
        ),
        (polygon([(0, 0), (0.08, 0), (0.08, 0.02), (0.02, 0.02),
                  (0.02, 0.06), (0, 0.06)]), 0.08 * 0.02 + 0.02 * 0.04),
    ],
)
def test_sketch_area_is_exact_not_tessellated(loop, expected: float) -> None:
    """Flattening arcs to a polygon is 0.1% out, which is no use as an oracle."""

    area = Sketch(id="s", outer=loop).area_m2()
    assert area == pytest.approx(expected, rel=1e-9)


def test_a_sketch_reports_why_it_cannot_be_built() -> None:
    bowtie = Sketch(
        id="x", outer=polygon([(0, 0), (0.1, 0.1), (0.1, 0), (0, 0.1)])
    )
    problems = bowtie.validate_geometry()
    assert any("crosses itself" in item for item in problems)


def test_an_inner_loop_larger_than_the_profile_is_rejected() -> None:
    bad = Sketch(id="s", outer=circle(0.01), inner=[circle(0.02)])
    assert bad.validate_geometry()


def test_an_unclosed_loop_is_refused_at_construction() -> None:
    from physical_agent.hardware.sketch import Loop, Segment

    with pytest.raises(ValueError, match="not closed"):
        Loop(start=(0.0, 0.0), segments=[Segment(to=(0.1, 0.0)),
                                         Segment(to=(0.1, 0.1))])


# --- the solid has the volume the sketch says ------------------------------ #


def test_a_pad_has_the_volume_of_its_profile_times_its_depth() -> None:
    design = PartDesign(
        id="pad", sketches=[Sketch(id="s", outer=rectangle(0.10, 0.06))],
        features=[Feature(id="p", kind="pad", sketch="s", depth_m=0.008)],
    )
    _, report = build(design)
    assert report.volume_m3 * CM3 == pytest.approx(48.0, rel=1e-9)


def test_an_arc_profile_extrudes_to_its_exact_area() -> None:
    """Arcs must reach CadQuery as arcs, not as polylines."""

    design = PartDesign(
        id="cyl", sketches=[Sketch(id="s", outer=circle(0.02))],
        features=[Feature(id="p", kind="pad", sketch="s", depth_m=0.01)],
    )
    _, report = build(design)
    assert report.volume_m3 * CM3 == pytest.approx(math.pi * 4.0, rel=1e-6)


def test_a_rounded_outline_is_not_bowed_the_wrong_way() -> None:
    """Regression: arc midpoints on the wrong side of the chord.

    A circle hides this because both arcs flip together and it is still a
    circle. A rounded rectangle came out 8.9% under volume.
    """

    design = PartDesign(
        id="rr",
        sketches=[Sketch(id="s", outer=rounded_rectangle(0.10, 0.06, 0.015))],
        features=[Feature(id="p", kind="pad", sketch="s", depth_m=0.008)],
    )
    _, report = build(design)
    expected = (0.10 * 0.06 - (4 - math.pi) * 0.015**2) * 0.008
    assert report.volume_m3 == pytest.approx(expected, rel=1e-6)


def test_an_inner_loop_becomes_a_real_hole() -> None:
    design = PartDesign(
        id="washer",
        sketches=[
            Sketch(id="s", outer=rectangle(0.10, 0.06), inner=[circle(0.012)])
        ],
        features=[Feature(id="p", kind="pad", sketch="s", depth_m=0.008)],
    )
    _, report = build(design)
    expected = (0.10 * 0.06 - math.pi * 0.012**2) * 0.008
    assert report.volume_m3 == pytest.approx(expected, rel=1e-6)


def test_a_pocket_removes_exactly_what_it_should() -> None:
    design = PartDesign(
        id="pocketed",
        sketches=[
            Sketch(id="body", outer=rectangle(0.10, 0.06)),
            Sketch(id="cut", outer=rectangle(0.04, 0.02)),
        ],
        features=[
            Feature(id="pad", kind="pad", sketch="body", depth_m=0.010),
            Feature(id="pocket", kind="pocket", sketch="cut", depth_m=0.004),
        ],
    )
    _, report = build(design)
    assert report.volume_m3 == pytest.approx(
        0.10 * 0.06 * 0.010 - 0.04 * 0.02 * 0.004, rel=1e-6
    )
    cut = report.steps[1]
    assert cut["changed"] is True
    assert cut["volume_change_m3"] == pytest.approx(-0.04 * 0.02 * 0.004, rel=1e-6)


def test_drilled_holes_remove_their_own_volume_and_become_ports() -> None:
    holes = [
        {"diameter_m": 0.0055, "x_m": x, "y_m": y, "designation": "M5"}
        for x in (-0.04, 0.04)
        for y in (-0.02, 0.02)
    ]
    design = PartDesign(
        id="drilled", sketches=[Sketch(id="s", outer=rectangle(0.10, 0.06))],
        features=[
            Feature(id="pad", kind="pad", sketch="s", depth_m=0.008),
            Feature(id="bolts", kind="hole", holes=holes),
        ],
    )
    part, report = build(design)
    removed = 4 * math.pi * 0.00275**2 * 0.008
    assert report.steps[1]["volume_change_m3"] == pytest.approx(-removed, rel=1e-4)
    # A hole is a mating feature, so it becomes a port rather than just a void.
    assert len(part.ports) == 4
    assert {item.designation for item in part.ports} == {"M5"}
    assert all(item.kind == "clearance_hole" for item in part.ports)


def test_every_feature_reports_whether_it_changed_anything() -> None:
    """A cut that missed the body is the failure mode worth catching."""

    design = PartDesign(
        id="miss",
        sketches=[
            Sketch(id="body", outer=rectangle(0.05, 0.05)),
            # Far outside the body, so this pocket removes nothing.
            Sketch(id="away", outer=rectangle(0.01, 0.01, centre=(0.4, 0.4))),
        ],
        features=[
            Feature(id="pad", kind="pad", sketch="body", depth_m=0.005),
            Feature(id="nothing", kind="pocket", sketch="away", depth_m=0.002),
        ],
    )
    _, report = build(design)
    assert report.steps[0]["changed"] is True
    assert report.steps[1]["changed"] is False, (
        "a pocket that removed nothing must be visible in the report"
    )


def test_a_fillet_removes_material_from_the_edges() -> None:
    design = PartDesign(
        id="soft", sketches=[Sketch(id="s", outer=rectangle(0.04, 0.04))],
        features=[
            Feature(id="pad", kind="pad", sketch="s", depth_m=0.010),
            Feature(id="round", kind="fillet", radius_m=0.002),
        ],
    )
    _, report = build(design)
    assert report.steps[1]["volume_change_m3"] < 0
    assert report.volume_m3 < 0.04 * 0.04 * 0.010


# --- the tree is validated before it is built ------------------------------ #


def test_a_tree_that_starts_by_cutting_is_refused() -> None:
    design = PartDesign(
        id="bad", sketches=[Sketch(id="s", outer=rectangle(0.05, 0.05))],
        features=[Feature(id="cut", kind="pocket", sketch="s", depth_m=0.002)],
    )
    part, report = build_part_design(design)
    assert part is None
    assert "nothing to remove material from" in report.failure


def test_a_feature_naming_a_missing_sketch_is_refused() -> None:
    design = PartDesign(
        id="bad", sketches=[Sketch(id="s", outer=rectangle(0.05, 0.05))],
        features=[Feature(id="pad", kind="pad", sketch="ghost", depth_m=0.002)],
    )
    part, report = build_part_design(design)
    assert part is None
    assert "ghost" in report.failure


def test_a_zero_depth_pad_is_refused() -> None:
    design = PartDesign(
        id="flat", sketches=[Sketch(id="s", outer=rectangle(0.05, 0.05))],
        features=[Feature(id="pad", kind="pad", sketch="s", depth_m=0.0)],
    )
    part, report = build_part_design(design)
    assert part is None
    assert "depth" in report.failure


# --- parametric: change a dimension, rebuild ------------------------------- #


def test_a_stored_design_rebuilds_and_replaces_what_uses_it() -> None:
    design = PartDesign(
        id="plate", name="Plate",
        sketches=[Sketch(id="s", outer=rectangle(0.10, 0.06))],
        features=[Feature(id="pad", kind="pad", sketch="s", depth_m=0.006)],
    )
    part, _ = build(design)

    session = EditSession()
    save_part_design(session.assembly, design)
    instance_id = session.add_imported(part, position_m=(0.0, 0.0, 0.0))
    first = session.assembly.mesh().content_sha256

    # Widen the plate and rebuild the tree.
    stored = get_part_designs(session.assembly)[0]
    stored.sketches[0].outer = rectangle(0.16, 0.06)
    save_part_design(session.assembly, stored)
    outcome = rebuild_part_designs(session.assembly)

    assert not outcome["failed"], outcome["failed"]
    assert instance_id in outcome["instances"]
    rebuilt = outcome["rebuilt"][0]
    assert rebuilt["volume_m3"] == pytest.approx(0.16 * 0.06 * 0.006, rel=1e-6)
    # And the geometry the viewer would draw really changed.
    assert session.assembly.mesh().content_sha256 != first


def test_a_design_survives_a_document_round_trip(tmp_path) -> None:
    from physical_agent.hardware.document import (
        load_document,
        new_document,
        save_document,
    )

    design = PartDesign(
        id="bracket",
        sketches=[Sketch(id="s", outer=rounded_rectangle(0.06, 0.04, 0.006))],
        features=[Feature(id="pad", kind="pad", sketch="s", depth_m=0.005)],
    )
    part, report = build(design)
    session = EditSession()
    save_part_design(session.assembly, design)
    session.add_imported(part, position_m=(0.0, 0.0, 0.0))

    path = save_document(new_document(session.assembly, document_id="d"), tmp_path)
    restored = load_document(path).assembly

    designs = get_part_designs(restored)
    assert len(designs) == 1
    assert designs[0].content_sha256 == design.content_sha256
    # Rebuilding from the restored document gives the same volume.
    _, again = build_part_design(designs[0])
    assert again.volume_m3 == pytest.approx(report.volume_m3, rel=1e-9)
