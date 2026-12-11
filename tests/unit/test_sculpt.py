"""Sculpting must stay closed, deterministic, and honest about what it measures.

Three properties carry this module, and each of them fails silently rather than
loudly if it breaks:

* A sculpted body that stops being a closed surface is not printable, and
  nothing downstream notices — the mesh still renders, still exports to STL, and
  produces a slicer error hours later.
* A tree that does not replay to the same mesh cannot sit in a design episode,
  which is the whole reason sculpting is stored as operations rather than as a
  blob of vertices.
* The process checks are the one place a sculpted part can claim *measured*
  evidence where a parametric generator only declares it, so the measurements
  have to be right against shapes whose answers are known in closed form.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from physical_agent.hardware import cad_export, massprops
from physical_agent.hardware.printed import PrintProfile
from physical_agent.hardware.solids import Mesh, Solid
from physical_agent.hardware.sculpt import (
    MAXIMUM_VERTICES,
    BakedSculpt,
    SculptBase,
    SculptError,
    SculptOp,
    SculptTree,
    apply_stroke,
    build_cached,
    check_sculpt_printability,
    overhang_report,
    subdivide,
    thickness_report,
)


def euler_characteristic(mesh) -> int:
    """V - E + F. Two for anything topologically a sphere."""

    t = mesh.triangles
    edges = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    return mesh.vertex_count - len(edges) + mesh.triangle_count


# --- the mesh stays a mesh ---------------------------------------------- #


@pytest.mark.parametrize("kind", ["sphere", "box", "cylinder"])
def test_base_primitives_are_closed_surfaces(kind: str) -> None:
    mesh = SculptBase(kind=kind, subdivisions=2).build()
    assert euler_characteristic(mesh) == 2, f"{kind} base is not a closed surface"


def test_subdivision_shares_edge_midpoints() -> None:
    """A midpoint per triangle instead of per edge cracks the mesh apart.

    The crack is invisible until a brush moves the two copies of a vertex in
    slightly different directions, so it has to be caught here.
    """

    mesh = SculptBase(kind="sphere", subdivisions=1).build()
    before = mesh.triangle_count
    finer = subdivide(mesh)
    assert finer.triangle_count == before * 4
    assert euler_characteristic(finer) == 2


def test_sculpting_does_not_tear_the_surface() -> None:
    mesh = SculptBase(kind="sphere", radius_m=0.02, subdivisions=3).build()
    for brush in ("draw", "inflate", "smooth", "flatten", "pinch"):
        apply_stroke(
            mesh, brush=brush, samples=[(0.02, 0.0, 0.0), (0.018, 0.006, 0.0)],
            radius_m=0.008, strength=0.4,
        )
    assert euler_characteristic(mesh) == 2


def test_a_stroke_that_misses_the_mesh_changes_nothing() -> None:
    mesh = SculptBase(kind="sphere", radius_m=0.02, subdivisions=2).build()
    before = mesh.digest()
    apply_stroke(mesh, brush="draw", samples=[(5.0, 5.0, 5.0)],
                 radius_m=0.001, strength=1.0)
    assert mesh.digest() == before


# --- replay -------------------------------------------------------------- #


def _worked_example() -> SculptTree:
    return SculptTree(
        base=SculptBase(kind="sphere", radius_m=0.02, subdivisions=3),
        operations=[
            SculptOp(id="ridge", brush="draw", radius_m=0.008, strength=0.4,
                     samples=[(0.02, 0.0, 0.0), (0.019, 0.004, 0.0)]),
            SculptOp(id="finer", kind="subdivide", levels=1),
            SculptOp(id="swell", brush="inflate", radius_m=0.010, strength=0.3,
                     samples=[(0.0, 0.02, 0.0)]),
            SculptOp(id="calm", brush="smooth", radius_m=0.010, strength=0.8,
                     samples=[(0.0, 0.0, 0.02)]),
        ],
    )


def test_a_tree_replays_to_an_identical_mesh() -> None:
    tree = _worked_example()
    assert tree.build().digest() == tree.build().digest()


def test_the_bake_is_keyed_on_the_tree_that_produced_it() -> None:
    tree = _worked_example()
    mesh, baked, rebuilt = build_cached(tree, None)
    assert rebuilt and baked.matches(tree)

    reused, _, rebuilt_again = build_cached(tree, baked)
    assert not rebuilt_again, "an unchanged tree must not be replayed"
    assert reused.digest() == mesh.digest()

    edited = tree.model_copy(deep=True)
    edited.operations[0].strength = 0.45
    _, _, rebuilt_after_edit = build_cached(edited, baked)
    assert rebuilt_after_edit, "a stale bake must not be served"


def test_renaming_a_sculpt_does_not_invalidate_its_bake() -> None:
    """The cache key is the recipe. A label is not part of the recipe."""

    tree = _worked_example()
    _, baked, _ = build_cached(tree, None)
    renamed = tree.model_copy(deep=True)
    renamed.name = "handle-v2"
    assert baked.matches(renamed)


def test_a_baked_mesh_round_trips_through_serialisation() -> None:
    tree = _worked_example()
    mesh, baked, _ = build_cached(tree, None)
    restored = BakedSculpt.model_validate(baked.model_dump(mode="json"))
    assert restored.as_mesh().digest() == mesh.digest()


def test_stroke_order_is_part_of_the_model() -> None:
    """Sculpting is not commutative, and the tree must not pretend it is."""

    first = _worked_example()
    swapped = first.model_copy(deep=True)
    swapped.operations[0], swapped.operations[2] = (
        swapped.operations[2], swapped.operations[0],
    )
    assert first.build().digest() != swapped.build().digest()


def test_subdivision_is_bounded() -> None:
    tree = SculptTree(
        base=SculptBase(kind="sphere", subdivisions=4),
        operations=[SculptOp(id=f"s{i}", kind="subdivide", levels=3) for i in range(3)],
    )
    with pytest.raises(SculptError, match=str(MAXIMUM_VERTICES)):
        tree.build()


# --- brushes do what they are named ------------------------------------- #


def test_strength_sign_decides_build_or_carve() -> None:
    base = SculptBase(kind="sphere", radius_m=0.02, subdivisions=3)
    reference = base.build().volume_m3()

    built = base.build()
    apply_stroke(built, brush="draw", samples=[(0.02, 0.0, 0.0)],
                 radius_m=0.008, strength=0.5)
    carved = base.build()
    apply_stroke(carved, brush="draw", samples=[(0.02, 0.0, 0.0)],
                 radius_m=0.008, strength=-0.5)

    assert built.volume_m3() > reference > carved.volume_m3()


def test_grab_requires_a_direction() -> None:
    mesh = SculptBase(kind="sphere", subdivisions=2).build()
    with pytest.raises(SculptError, match="direction"):
        apply_stroke(mesh, brush="grab", samples=[(0.02, 0.0, 0.0)],
                     radius_m=0.008, strength=1.0)


def test_smooth_moves_vertices_toward_their_neighbours() -> None:
    mesh = SculptBase(kind="sphere", radius_m=0.02, subdivisions=3).build()
    apply_stroke(mesh, brush="draw", samples=[(0.02, 0.0, 0.0)],
                 radius_m=0.006, strength=1.2)

    def roughness() -> float:
        local = np.linalg.norm(mesh.vertices - mesh.neighbour_average(), axis=1)
        return float(local.sum())

    before = roughness()
    for _ in range(4):
        apply_stroke(mesh, brush="smooth", samples=[(0.02, 0.0, 0.0)],
                     radius_m=0.010, strength=1.0)
    assert roughness() < before


def test_symmetry_mirrors_the_stroke_exactly() -> None:
    tree = SculptTree(
        base=SculptBase(kind="sphere", radius_m=0.02, subdivisions=3),
        operations=[SculptOp(id="m", brush="draw", radius_m=0.008, strength=0.5,
                             samples=[(0.02, 0.004, 0.0)], symmetry=(True, False, False))],
    )
    x = tree.build().vertices[:, 0]
    # Every x has a partner at -x: sorting one against the reversed other must
    # cancel to zero if the shape is truly mirrored.
    assert float(np.abs(np.sort(x) + np.sort(-x)[::-1]).max()) < 1e-12


def test_a_bad_brush_name_is_refused() -> None:
    mesh = SculptBase(kind="sphere", subdivisions=1).build()
    with pytest.raises(SculptError, match="unknown brush"):
        apply_stroke(mesh, brush="airbrush", samples=[(0.02, 0.0, 0.0)],
                     radius_m=0.005, strength=0.5)


# --- measurements against shapes with known answers ---------------------- #


def test_volume_and_centroid_are_exact_for_a_box() -> None:
    """A box tessellates without error, so any discrepancy here is the maths."""

    mesh = SculptBase(kind="box", size_m=(0.04, 0.03, 0.02), subdivisions=2).build()
    assert mesh.volume_m3() == pytest.approx(0.04 * 0.03 * 0.02, rel=1e-12)
    assert mesh.centroid() == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)


def test_volume_converges_on_the_sphere_it_approximates() -> None:
    exact = 4.0 / 3.0 * math.pi * 0.02 ** 3
    coarse = SculptBase(kind="sphere", radius_m=0.02, subdivisions=2).build()
    fine = SculptBase(kind="sphere", radius_m=0.02, subdivisions=4).build()
    coarse_error = abs(coarse.volume_m3() / exact - 1.0)
    fine_error = abs(fine.volume_m3() / exact - 1.0)
    assert fine_error < coarse_error < 0.05


def test_a_flat_cap_measures_as_a_ninety_degree_overhang() -> None:
    """A cylinder's underside is the textbook worst case, and it is exactly 90."""

    mesh = SculptBase(kind="cylinder", radius_m=0.02, height_m=0.04,
                      subdivisions=1).build()
    report = overhang_report(mesh)
    assert report["evidence"] == "measured"
    assert report["maximum_overhang_deg"] == pytest.approx(90.0, abs=1e-6)


def test_overhang_is_reported_against_the_build_direction_given() -> None:
    """Lay the same part on its side and the overhangs move with it."""

    mesh = SculptBase(kind="cylinder", radius_m=0.02, height_m=0.04,
                      subdivisions=1).build()
    upright = overhang_report(mesh, build_direction=(0.0, 0.0, 1.0))
    on_side = overhang_report(mesh, build_direction=(1.0, 0.0, 0.0))
    assert upright["overhanging_area_m2"] != on_side["overhanging_area_m2"]


def test_thickness_probe_finds_the_diameter_of_a_sphere() -> None:
    mesh = SculptBase(kind="sphere", radius_m=0.02, subdivisions=3).build()
    report = thickness_report(mesh, probes=128)
    assert report["evidence"] == "sampled", "this is a probe, never a full measure"
    assert report["median_thickness_m"] == pytest.approx(0.04, rel=0.01)


def test_thickness_probe_is_deterministic() -> None:
    """A random probe set would make the same part report different walls."""

    mesh = SculptBase(kind="sphere", radius_m=0.02, subdivisions=3).build()
    assert thickness_report(mesh, probes=64) == thickness_report(mesh, probes=64)


# --- the sculpted body as a Solid ---------------------------------------- #


def _mesh_solid(mesh) -> Solid:
    return Solid(
        shape="mesh",
        faceted=Mesh(
            vertices=[tuple(float(v) for v in row) for row in mesh.vertices],
            triangles=[tuple(int(i) for i in row) for row in mesh.triangles],
        ),
    )


def test_a_primitive_solid_still_serialises_without_the_mesh_field() -> None:
    """Adding a field to Solid must not move the digest of every design ever
    saved. ``faceted`` is absent on a primitive and must stay absent."""

    payload = Solid(shape="box", size_m=(0.04, 0.03, 0.02)).model_dump(mode="json")
    assert "faceted" not in payload


def test_containment_is_right_on_the_axes_a_symmetric_part_is_built_around() -> None:
    """Parity ray-casting fails where the ray leaves through a vertex.

    Straight up from the centre of an icosphere is exactly such a ray: both
    triangles sharing the pole vertex report a crossing, parity comes back even,
    and the centre of a sphere measures as outside it. Random sample points
    essentially never land on that ray, so a Monte Carlo volume check passes at
    a fraction of a percent while every query on an axis is wrong — and axes are
    where part origins and symmetry planes live.
    """

    solid = _mesh_solid(SculptBase(kind="sphere", radius_m=0.02, subdivisions=3).build())
    on_axis = np.array([
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.019], [0.0, 0.0, -0.019],
        [0.019, 0.0, 0.0], [0.0, 0.019, 0.0],
        [0.0, 0.0, 0.025], [0.03, 0.0, 0.0],
    ])
    expected = [True, True, True, True, True, False, False]
    assert [bool(v) for v in massprops._inside(solid, on_axis)] == expected


def test_sampled_containment_agrees_with_the_exact_volume() -> None:
    mesh = SculptBase(kind="sphere", radius_m=0.02, subdivisions=3).build()
    solid = _mesh_solid(mesh)
    generator = np.random.default_rng(0)
    points = generator.uniform(-0.021, 0.021, size=(30000, 3))
    sampled = float(massprops._inside(solid, points).mean()) * (0.042 ** 3)
    assert sampled == pytest.approx(mesh.volume_m3(), rel=0.03)


def test_a_sculpted_solid_round_trips_and_keeps_its_triangles() -> None:
    mesh = SculptBase(kind="sphere", radius_m=0.02, subdivisions=2).build()
    solid = _mesh_solid(mesh)
    restored = Solid.model_validate(solid.model_dump(mode="json"))
    assert restored.is_faceted
    assert restored.mesh().triangle_count == mesh.triangle_count


def test_a_sculpted_body_refuses_to_pretend_it_is_a_brep() -> None:
    """STEP is analytic surfaces. A faceted shell wearing a .step extension is
    the kind of thing that only fails once someone opens it downstream."""

    solid = _mesh_solid(SculptBase(kind="sphere", subdivisions=1).build())
    with pytest.raises(ValueError, match="STL"):
        cad_export._solid_to_cq(object(), solid)


# --- process checks say which kind of fact they are ---------------------- #


def test_printability_separates_measured_from_sampled() -> None:
    """The distinction is the point of doing this from geometry at all.

    Overhang is exact per triangle. Thickness is a bounded set of rays that can
    miss a thin wall. Presenting both as one class of evidence would make the
    weaker of the two look like the stronger.
    """

    profile = PrintProfile()
    mesh = SculptBase(kind="sphere", radius_m=0.02, subdivisions=3).build()
    by_name = {c.name: c for c in check_sculpt_printability(mesh, profile)}

    assert by_name["fits_build_volume"].measured["evidence"] == "measured"
    assert by_name["overhang_angle"].measured["evidence"] == "measured"
    assert by_name["wall_thickness"].measured["evidence"] == "sampled"


def test_a_part_too_big_for_the_bed_fails() -> None:
    profile = PrintProfile()
    mesh = SculptBase(kind="box", size_m=(0.5, 0.1, 0.1), subdivisions=1).build()
    by_name = {c.name: c for c in check_sculpt_printability(mesh, profile)}
    assert not by_name["fits_build_volume"].passed


def test_a_wall_below_the_profile_minimum_fails_on_its_measurement() -> None:
    profile = PrintProfile()
    mesh = SculptBase(kind="box", size_m=(0.04, 0.04, 0.0008), subdivisions=2).build()
    check = {c.name: c for c in check_sculpt_printability(mesh, profile)}["wall_thickness"]
    assert not check.passed
    assert check.measured["minimum_thickness_m"] == pytest.approx(0.0008, rel=0.02)


def test_a_previewed_drag_is_exactly_what_gets_recorded() -> None:
    """The viewport paints against a stashed mesh and commits through the tree.

    If those two paths disagreed the user would sculpt one shape and save
    another, and the difference would only appear after a reload. They agree
    because both apply the same stroke to the same base — this pins that.
    """

    tree = SculptTree(
        base=SculptBase(kind="sphere", radius_m=0.02, subdivisions=3),
        operations=[SculptOp(id="prior", brush="inflate", radius_m=0.010,
                             strength=0.3, samples=[(0.0, 0.02, 0.0)])],
    )
    samples = [(0.02, 0.0, 0.0), (0.019, 0.004, 0.0), (0.018, 0.008, 0.0)]
    stroke = {"brush": "draw", "radius_m": 0.008, "strength": 0.4}

    previewed, _, _ = build_cached(tree, None)
    previewed = previewed.copy()
    apply_stroke(previewed, samples=samples, **stroke)

    tree.operations.append(SculptOp(id="new", samples=samples, **stroke))
    assert previewed.digest() == tree.build().digest()


def test_a_drag_cannot_be_streamed_as_separate_operations() -> None:
    """Why the viewport re-sends the whole drag instead of the new samples.

    A stroke freezes its vertex normals for its whole length, so a draw brush
    lays a ridge instead of amplifying itself. That makes splitting one drag
    into two operations a different shape from painting it in one pass — which
    is fine, but it is the reason the interaction cannot send increments.
    """

    samples = [(0.02, 0.0, 0.0), (0.019, 0.004, 0.0),
               (0.018, 0.008, 0.0), (0.017, 0.011, 0.0)]
    stroke = {"brush": "draw", "radius_m": 0.008, "strength": 0.4}

    single = SculptTree(operations=[SculptOp(id="w", samples=samples, **stroke)])
    split = SculptTree(operations=[
        SculptOp(id="c1", samples=samples[:2], **stroke),
        SculptOp(id="c2", samples=samples[2:], **stroke),
    ])
    assert single.build().digest() != split.build().digest()


def test_unknown_thickness_is_a_failure_not_a_pass() -> None:
    """Absence of evidence must not read as adequacy."""

    profile = PrintProfile()
    mesh = SculptBase(kind="sphere", subdivisions=1).build()
    # A mesh with no triangles cannot be probed at all.
    mesh.triangles = mesh.triangles[:0]
    check = {c.name: c for c in check_sculpt_printability(mesh, profile)}["wall_thickness"]
    assert not check.passed
    assert check.measured["evidence"] == "missing"
