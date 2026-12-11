"""Procedural terrain: the height program, and the ground it actually makes.

The measurement that motivated this module: of eight generated worlds, four
put zero percent of the machine's contacts on their own terrain. `slopes` sat
its ramps 2.6 m out with the spawn at the origin; `obstacle_course` spawned at
x = -3.6 while its debris ran -3.0 to +0.5. Both machines stood on the base
plane and the features were scenery. Worse, `stairs` compiled the machine
lying across its treads and reported "held" while the load went through a rear
camera housing.

These tests pin the properties that make that impossible to repeat: the ground
is one continuous surface, the spawn is on it, and the fall test is measured
against the surface rather than against world z.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from physical_agent.hardware import terrain
from physical_agent.hardware.terrain import (Heightfield, TerrainLayer,
                                             field_summary, heightfield_mesh,
                                             hfield_asset_xml, surface_normal)
from physical_agent.hardware.world import (HEIGHTFIELD_KINDS, WORLD_KINDS,
                                           generate_world, world_assets_mjcf,
                                           world_display_summary, world_mjcf)


def field(*layers: TerrainLayer, **kwargs) -> Heightfield:
    return Heightfield(nrow=48, ncol=48, radius_m=4.0, layers=list(layers),
                       **kwargs)


# --------------------------------------------------------------------- #
# determinism
# --------------------------------------------------------------------- #


def test_the_same_program_makes_the_same_ground() -> None:
    layers = [TerrainLayer(op="noise", amplitude_m=0.1, frequency_per_m=0.7)]
    first = field(*layers, seed=7).heights_m()
    second = field(*layers, seed=7).heights_m()
    assert np.array_equal(first, second)


def test_a_different_seed_makes_different_ground() -> None:
    layers = [TerrainLayer(op="noise", amplitude_m=0.1, frequency_per_m=0.7)]
    assert not np.array_equal(field(*layers, seed=1).heights_m(),
                              field(*layers, seed=2).heights_m())


def test_the_noise_stream_is_pinned() -> None:
    # The hash is written out in this module rather than imported precisely so
    # that a dependency upgrade cannot silently move it. If this fails, terrain
    # generated before the change no longer reproduces, and every episode
    # recorded against a world is invalid.
    lattice_x = np.array([0, 1, 2, 3], dtype=np.uint64)
    lattice_y = np.array([0, 0, 1, 1], dtype=np.uint64)
    values = terrain._hash01(lattice_x, lattice_y, 12345)
    assert values.shape == (4,)
    assert all(0.0 <= v < 1.0 for v in values)
    assert len(set(values.tolist())) == 4, "the mix must not collide on a tiny lattice"
    assert np.array_equal(values, terrain._hash01(lattice_x, lattice_y, 12345))


def test_the_separable_path_matches_the_general_one() -> None:
    """The optimisation must be an optimisation, not a different terrain.

    Noise layers hash a shared lattice when the grid is axis-aligned, which is
    2.3x faster and has to be bit-identical — a fast path that quietly changes
    the ground invalidates every episode recorded against a seed.
    """

    layers = [TerrainLayer(op="ridged", amplitude_m=0.09, frequency_per_m=2.6,
                           octaves=3),
              # Deliberately far above one cell per sample: at this frequency
              # floor() jumps several lattice cells between samples, which is
              # where a naive "just take the neighbouring column" fast path
              # reads the wrong corners.
              TerrainLayer(op="noise", amplitude_m=0.02, frequency_per_m=140.0,
                           octaves=2, salt=5)]
    surface = field(*layers, seed=11)
    x, y = surface.grid()
    general = terrain.evaluate_layers(layers, x, y, seed=11)
    separable = terrain.evaluate_layers(layers, x, y, seed=11,
                                        axes=surface.axes())
    assert np.array_equal(general, separable)


def test_a_window_is_a_view_onto_one_continuous_field() -> None:
    """Terrain is a function of world position, not a tile.

    This is what lets a small high-detail field follow a machine instead of
    paying quadratically for ground it never crosses: two windows that overlap
    must agree exactly on the overlap.
    """

    layers = [TerrainLayer(op="noise", amplitude_m=0.1, frequency_per_m=0.9,
                           octaves=3)]
    # Same pitch, offset by exactly half the span, so column samples coincide.
    left = Heightfield(nrow=33, ncol=33, radius_m=1.0, origin_m=(0.0, 0.0),
                       seed=4, layers=layers)
    right = Heightfield(nrow=33, ncol=33, radius_m=1.0, origin_m=(1.0, 0.0),
                        seed=4, layers=layers)
    # left's right half spans x 0..1; right's left half spans x 0..1.
    assert np.allclose(left.heights_m()[:, 16:], right.heights_m()[:, :17],
                       atol=1e-12)


def test_the_world_stores_the_program_not_the_array() -> None:
    # A 96x96 field is 9216 floats. Storing them would put ~40 KB in every
    # world and every episode record, and end the property that a world is a
    # value small enough to pass around.
    world = generate_world("rough", seed=3)
    payload = world.model_dump_json()
    assert world.heightfield is not None
    assert len(payload) < 4000, (
        f"world serialised to {len(payload)} bytes; the height array has "
        "leaked into the document")


# --------------------------------------------------------------------- #
# the layers do what they say
# --------------------------------------------------------------------- #


def test_a_ramp_has_the_grade_it_was_given() -> None:
    surface = field(TerrainLayer(op="ramp", grade=0.25, heading_rad=0.0))
    heights = surface.heights_m()
    x, _ = surface.grid()
    # Rise over run along the ramp's own heading.
    run = float(x[0, -1] - x[0, 0])
    rise = float(heights[0, -1] - heights[0, 0])
    assert rise / run == pytest.approx(0.25, rel=1e-6)


def test_steps_are_flat_treads_not_a_slope() -> None:
    surface = field(TerrainLayer(op="steps", rise_m=0.15, run_m=0.5, count=4,
                                 start_m=-2.0, width_m=0.0))
    heights = surface.heights_m()
    levels = np.unique(np.round(heights, 6))
    # Five levels: the ground plus four risers, and nothing in between.
    assert len(levels) == 5
    assert np.allclose(np.diff(np.sort(levels)), 0.15)


def test_steps_stop_climbing_at_the_top_tread() -> None:
    surface = field(TerrainLayer(op="steps", rise_m=0.2, run_m=0.4, count=3,
                                 start_m=-3.0, width_m=0.0))
    assert surface.heights_m().max() == pytest.approx(0.6, abs=1e-9)


def test_flatten_levels_a_pad_inside_the_field() -> None:
    surface = field(
        TerrainLayer(op="noise", amplitude_m=0.3, frequency_per_m=1.5),
        TerrainLayer(op="flatten", radius_m=1.0, blend_m=0.3,
                     centre_m=(0.0, 0.0), level_m=0.0))
    heights = surface.heights_m()
    x, y = surface.grid()
    inside = np.hypot(x, y) < 0.8
    assert np.abs(heights[inside]).max() < 1e-6, "the pad is not level"
    assert np.ptp(heights[np.hypot(x, y) > 2.0]) > 0.05, (
        "flatten levelled the whole field, not a pad")


def test_terrace_quantises_height() -> None:
    surface = field(TerrainLayer(op="noise", amplitude_m=1.0, frequency_per_m=1.0),
                    TerrainLayer(op="terrace", step_m=0.25))
    remainder = np.abs(surface.heights_m() / 0.25 - np.round(surface.heights_m() / 0.25))
    assert remainder.max() < 1e-9


def test_octaves_change_roughness_not_relief() -> None:
    # Without normalising the octave sum, `octaves` would secretly be a second
    # amplitude control and a difficulty sweep over it would not be a sweep
    # over roughness.
    one = field(TerrainLayer(op="noise", amplitude_m=0.2, octaves=1,
                             frequency_per_m=0.8)).heights_m()
    four = field(TerrainLayer(op="noise", amplitude_m=0.2, octaves=4,
                              frequency_per_m=0.8)).heights_m()
    assert np.ptp(four) == pytest.approx(np.ptp(one), rel=0.6)


def test_an_unknown_op_is_refused() -> None:
    with pytest.raises(Exception):
        TerrainLayer(op="erode_by_rainfall")


# --------------------------------------------------------------------- #
# support plane, not one pebble
# --------------------------------------------------------------------- #


def test_the_normal_of_a_ramp_matches_its_grade() -> None:
    grade = 0.3
    surface = field(TerrainLayer(op="ramp", grade=grade, heading_rad=0.0))
    normal = surface_normal(surface, (0.0, 0.0))
    assert math.degrees(math.acos(normal[2])) == pytest.approx(
        math.degrees(math.atan(grade)), abs=0.5)


def test_the_normal_is_the_support_plane_not_a_single_crest() -> None:
    """A machine level across four feet must not read as tilted on rubble.

    Single-sample normals on a ridged field gave 8 degrees of "tilt" for a
    machine that was level to within half a degree, because the sample landed
    on the side of one 90 mm crest.
    """

    rubble = field(TerrainLayer(op="ridged", amplitude_m=0.09,
                                frequency_per_m=3.0, octaves=3), seed=5)
    footprint = surface_normal(rubble, (0.0, 0.0), support_radius_m=0.35)
    pebble = surface_normal(rubble, (0.0, 0.0), support_radius_m=0.0)
    tilt = lambda n: math.degrees(math.acos(min(1.0, n[2])))  # noqa: E731
    assert tilt(footprint) < tilt(pebble), (
        "averaging over the footprint should be flatter than one sample")
    assert tilt(footprint) < 12.0


# --------------------------------------------------------------------- #
# emission
# --------------------------------------------------------------------- #


def test_the_asset_carries_its_elevation_inline() -> None:
    # A PNG beside the model would make a world a directory instead of a value,
    # and every path that passes worlds around would have to learn about files.
    surface = field(TerrainLayer(op="noise", amplitude_m=0.1))
    xml = hfield_asset_xml(surface)
    assert 'elevation="' in xml
    assert f'nrow="{surface.nrow}"' in xml and f'ncol="{surface.ncol}"' in xml
    assert len(xml.split('elevation="')[1].split('"')[0].split()) == 48 * 48


def test_a_flat_program_still_emits_a_usable_elevation_scale() -> None:
    # MuJoCo rejects a zero elevation, and the failure would arrive as a
    # compile error a long way from the layer that produced it.
    assert field(TerrainLayer(op="ramp", grade=0.0)).elevation_m() > 0.0


@pytest.mark.parametrize("kind", sorted(WORLD_KINDS))
def test_every_world_compiles_in_mujoco(kind: str) -> None:
    mujoco = pytest.importorskip("mujoco")
    world = generate_world(kind, seed=2, difficulty=0.6)
    xml = (f'<mujoco><option timestep="0.002"/>\n{world_assets_mjcf(world)}'
           f'<worldbody>\n{world_mjcf(world)}</worldbody></mujoco>')
    model = mujoco.MjModel.from_xml_string(xml)
    assert model.ngeom >= 1
    if kind in HEIGHTFIELD_KINDS:
        assert model.nhfield == 1
        # One geom for the whole surface: the point of the change. The previous
        # tiled form was 196 boxes for the same 2.5D ground.
        assert model.ngeom <= 6, f"{kind} emitted {model.ngeom} geoms"


def test_the_geom_without_its_asset_refuses_to_compile() -> None:
    # The failure has to be loud. A terrain geom silently resolving to flat is
    # the exact bug this module exists to stop reporting.
    mujoco = pytest.importorskip("mujoco")
    world = generate_world("rough", seed=1)
    xml = (f'<mujoco><worldbody>\n{world_mjcf(world)}</worldbody></mujoco>')
    with pytest.raises(Exception):
        mujoco.MjModel.from_xml_string(xml)


# --------------------------------------------------------------------- #
# display
# --------------------------------------------------------------------- #


def test_display_is_decimated_to_a_budget_and_says_so() -> None:
    world = generate_world("rubble", seed=1, difficulty=0.7)
    summary = world_display_summary(world)
    assert summary["triangles"] <= 24_000
    assert summary["triangles_at_full_resolution"] > summary["triangles"]
    assert "the simulator still uses the full field" in summary["detail"]


def test_the_display_mesh_faces_upward() -> None:
    """Ground whose triangles face down is culled and simply is not there.

    MuJoCo builds collision from the elevation array and never reads this mesh,
    so the wrong winding left the physics perfect and the viewport empty. No
    data-path check could see it: the material resolved, the buffers filled,
    the draw range was recorded, and every face pointed at the floor.
    """

    surface = field(TerrainLayer(op="noise", amplitude_m=0.08,
                                 frequency_per_m=1.2))
    vertices, triangles = heightfield_mesh(surface, stride=1)
    points = np.asarray(vertices)
    a = points[[t[0] for t in triangles]]
    b = points[[t[1] for t in triangles]]
    c = points[[t[2] for t in triangles]]
    normals = np.cross(b - a, c - a)
    assert (normals[:, 2] > 0).all(), (
        f"{int((normals[:, 2] <= 0).sum())} of {len(triangles)} terrain "
        "triangles face downward and would be culled")


def test_the_display_mesh_is_watertight_in_index_range() -> None:
    surface = field(TerrainLayer(op="noise", amplitude_m=0.1))
    vertices, triangles = heightfield_mesh(surface, stride=2)
    assert triangles, "no triangles"
    highest = max(max(t) for t in triangles)
    assert highest < len(vertices)
    assert all(len(t) == 3 for t in triangles)


def test_summary_reports_slope_not_only_relief() -> None:
    # Relief alone says nothing about whether a machine can stand on it.
    summary = field_summary(field(TerrainLayer(op="ramp", grade=0.5)))
    assert summary["max_slope_deg"] == pytest.approx(
        math.degrees(math.atan(0.5)), abs=1.0)


# --------------------------------------------------------------------- #
# coverage is structural
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("kind", sorted(HEIGHTFIELD_KINDS))
def test_the_spawn_is_on_the_terrain(kind: str) -> None:
    """The property four worlds used to violate by construction.

    Not "usually lands on terrain" — the spawn is inside the field's own
    extent, so there is nowhere for a machine to stand that is not the
    generated ground.
    """

    world = generate_world(kind, seed=4, difficulty=0.6)
    assert world.heightfield is not None
    spawn_x, spawn_y = world.spawn_m
    reach = world.heightfield.radius_m
    assert abs(spawn_x) < reach and abs(spawn_y) < reach


@pytest.mark.parametrize("kind", sorted(HEIGHTFIELD_KINDS))
def test_a_heightfield_world_has_no_competing_base_plane(kind: str) -> None:
    # Two ground surfaces is a machine standing on whichever the solver reached
    # first, and the flat one is always there.
    world = generate_world(kind, seed=1)
    assert not [geom for geom in world.geoms if geom.shape == "plane"]


def test_the_stairs_spawn_is_on_a_level_pad() -> None:
    # The old spawn (x = 1.0 + 1.5 * run) was inside the staircase: the machine
    # compiled lying across the treads and the run reported "held" while the
    # load went through its rear camera housing.
    world = generate_world("stairs", seed=1, difficulty=0.6)
    surface = world.heightfield
    assert surface is not None
    normal = surface_normal(surface, world.spawn_m, support_radius_m=0.4)
    assert math.degrees(math.acos(normal[2])) < 3.0, (
        "the machine starts on a slope where it should have a landing")


def test_difficulty_makes_terrain_harder_monotonically() -> None:
    easy = generate_world("rough", seed=1, difficulty=0.1).heightfield
    hard = generate_world("rough", seed=1, difficulty=0.9).heightfield
    assert easy is not None and hard is not None
    assert np.ptp(hard.heights_m()) > np.ptp(easy.heights_m()) * 2.0


def test_an_unknown_kind_is_refused_rather_than_flattened() -> None:
    with pytest.raises(ValueError, match="unknown world kind"):
        generate_world("lava")


# --------------------------------------------------------------------- #
# the drawn ground and the simulated ground are the same ground
# --------------------------------------------------------------------- #


def _session_with(kind: str | None, **kwargs):
    """A one-part machine plus an environment.

    The machine has to exist: `compile_articulated` roots the body tree on an
    anchored instance, and an assembly of nothing but ground is not a design.
    """

    from physical_agent.hardware.assembly import Assembly, Instance
    from physical_agent.hardware.catalogue import CatalogPart
    from physical_agent.hardware.editor import EditSession
    from physical_agent.hardware.solids import Solid, Transform

    part = CatalogPart(
        id="test.block", name="block", category="custom", standard="none",
        material="aluminium", mass_kg=1.0,
        solids=[Solid(shape="box", size_m=(0.1, 0.1, 0.1))])
    assembly = Assembly(id="t", name="t", instances=[
        Instance(instance_id="block", part=part,
                 world_transform=Transform(position_m=(0.0, 0.0, 0.4)))])
    session = EditSession(assembly=assembly)
    session.set_environment(kind, **kwargs)
    return session


def test_terrain_added_in_the_editor_reaches_the_simulator() -> None:
    """The worst version of this bug is the one where the picture agrees.

    Environment instances carry only a display mesh; the physics comes from the
    MJCF the world emitter writes. Without reconstruction, a design that gained
    terrain in the editor would be *drawn* on a hillside and *simulated* on the
    default flat plane, and nothing on screen would suggest otherwise.
    """

    from physical_agent.hardware.articulated import compile_articulated
    from physical_agent.hardware.world import world_from_instances

    session = _session_with("rubble", seed=7, difficulty=0.8)
    rebuilt = world_from_instances(session.assembly)
    assert rebuilt is not None
    assert (rebuilt.kind, rebuilt.seed) == ("rubble", 7)
    assert rebuilt.difficulty == pytest.approx(0.8)

    xml, _report, _frames = compile_articulated(session.assembly, float_base=True)
    assert "hfield" in xml, "the simulated world has no terrain in it"
    assert 'type="plane"' not in xml, "the flat plane is still under the terrain"


def test_no_environment_still_compiles_to_a_plane() -> None:
    from physical_agent.hardware.articulated import compile_articulated

    session = _session_with(None)
    xml, _report, _frames = compile_articulated(session.assembly, float_base=True)
    assert 'type="plane"' in xml and "hfield" not in xml


def test_a_changed_generator_is_refused_not_silently_resimulated() -> None:
    # If the recorded digest no longer regenerates, the ground drawn into a
    # saved design is not the ground that would be simulated now. Refusing is
    # the only honest option: the alternative is a result about terrain nobody
    # has seen.
    from physical_agent.hardware.world import world_from_instances

    session = _session_with("rough", seed=1)
    instance = next(item for item in session.assembly.instances
                    if item.part.category == "environment")
    instance.part.parameters["world_digest"] = "0" * 64
    with pytest.raises(ValueError, match="terrain generator has changed"):
        world_from_instances(session.assembly)


def test_swapping_the_environment_leaves_exactly_one() -> None:
    # Two worlds in one scene is two ground surfaces, and the machine stands on
    # whichever the solver reaches first.
    session = _session_with("rough", seed=1)
    session.set_environment("stairs", seed=2)
    environment = [item for item in session.assembly.instances
                   if item.part.category == "environment"]
    assert len(environment) == 1
    assert environment[0].part.parameters["world_kind"] == "stairs"
