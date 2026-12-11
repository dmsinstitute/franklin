"""The generated world, and the claims it makes about itself.

Two of these matter more than the rest. ``test_a_seed_regenerates_the_same
_world`` is what makes a world storable as a seed instead of an asset, and
``test_replay_reproduces_the_run`` is what makes an episode storable as a state
and an input trace instead of a pile of frames. If either fails, the compact
representations are not representations, they are lossy summaries.
"""

from __future__ import annotations

import pytest

from physical_agent.hardware.world import (
    SURFACES,
    EpisodeRecord,
    World,
    generate_world,
    world_mjcf,
    world_scope,
)

KINDS = ["flat", "rubble", "stairs", "slopes", "gaps", "friction_patches",
         "obstacle_course"]


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_generates_and_emits(kind: str) -> None:
    world = generate_world(kind, seed=1, difficulty=0.5)
    assert world.kind == kind
    # Ground is either a scatter of primitives or one heightfield. This used to
    # require `world.geoms`, which was a test of the representation rather than
    # of the world: three kinds became a single hfield geom and the assertion
    # failed on worlds that had gained terrain, not lost it.
    assert world.geoms or world.heightfield is not None, (
        "a world with no geometry is not a world")
    xml = world_mjcf(world)
    assert "<geom" in xml
    # Every geom must name a friction, or the surface vocabulary is decorative.
    surfaces = len(world.geoms) + (1 if world.heightfield else 0)
    assert xml.count("friction=") >= surfaces


def test_a_seed_regenerates_the_same_world() -> None:
    import numpy as np

    first = generate_world("rubble", seed=99, difficulty=0.7)
    second = generate_world("rubble", seed=99, difficulty=0.7)
    assert first.digest == second.digest
    assert [g.position_m for g in first.geoms] == [g.position_m for g in second.geoms]
    assert first.heightfield is not None and second.heightfield is not None
    assert np.array_equal(first.heightfield.heights_m(),
                          second.heightfield.heights_m())


def test_different_seeds_give_different_worlds() -> None:
    assert generate_world("rubble", seed=1).digest != generate_world("rubble", seed=2).digest


def test_difficulty_changes_the_world() -> None:
    easy = generate_world("stairs", seed=4, difficulty=0.0)
    hard = generate_world("stairs", seed=4, difficulty=1.0)
    assert easy.digest != hard.digest
    # The rise is the thing difficulty is supposed to move. Read from the
    # terrain's own relief rather than from geom z positions, which the
    # heightfield form does not have.
    assert easy.heightfield is not None and hard.heightfield is not None
    assert hard.heightfield.elevation_m() > easy.heightfield.elevation_m()


def test_an_unknown_kind_is_refused_not_flattened() -> None:
    # A silently flat "stairs" world reports a machine climbing stairs it
    # never met, which is worse than an error.
    with pytest.raises(ValueError, match="unknown world kind"):
        generate_world("canyon", seed=0)


def test_friction_patches_actually_vary_friction() -> None:
    world = generate_world("friction_patches", seed=5)
    values = {geom.friction for geom in world.geoms}
    assert len(values) > 1, "the point of this world is that mu is not constant"
    assert min(values) < 0.3, "no low-friction patch means no friction test"


def test_surfaces_are_plausible_coefficients() -> None:
    for name, value in SURFACES.items():
        assert 0.0 < value <= 1.5, f"{name} has an implausible friction"


def test_hazard_worlds_spawn_the_machine_on_clear_ground() -> None:
    """Clear ground means level, not absent.

    This test used to assert ``obstacle_course`` spawned at x < -3.0. That was
    the defect written down as a requirement: the course ran from -3.0 to +0.5,
    so a spawn beyond -3.0 was a spawn OFF the terrain. The machine stood on
    the base plane, none of its contacts touched a hazard, and the run reported
    an obstacle-course pass. The property that was actually wanted is that the
    machine starts somewhere level and on the ground — which is now checked
    against the terrain rather than against a coordinate.
    """

    import math

    from physical_agent.hardware.terrain import surface_normal

    assert generate_world("gaps", seed=0).spawn_m[0] < -1.0

    course = generate_world("obstacle_course", seed=0)
    assert course.heightfield is not None
    spawn_x, spawn_y = course.spawn_m
    reach = course.heightfield.radius_m
    assert abs(spawn_x) < reach and abs(spawn_y) < reach, "spawned off the field"
    normal = surface_normal(course.heightfield, course.spawn_m,
                            support_radius_m=0.4)
    assert math.degrees(math.acos(normal[2])) < 5.0, (
        "the start pad is not level")


def test_props_are_free_bodies_with_a_joint() -> None:
    world = generate_world("obstacle_course", seed=2)
    assert world.props, "this world is supposed to contain loose objects"
    xml = world_mjcf(world)
    assert "<freejoint" in xml, "a prop without a joint is scenery, not a prop"


def test_a_world_round_trips_through_json() -> None:
    world = generate_world("slopes", seed=8, difficulty=0.3)
    restored = World.model_validate(world.model_dump(mode="json"))
    assert restored.digest == world.digest


def test_the_scope_is_stated_not_implied() -> None:
    scope = world_scope()
    assert any("indeterminate" in line for line in scope)
    assert any("seed" in line for line in scope)


def test_an_episode_record_is_small_and_hashed() -> None:
    record = EpisodeRecord(world_digest="a" * 64, world_kind="flat",
                           world_seed=0, assembly_id="x",
                           qpos0=[0.0] * 20, qvel0=[0.0] * 19,
                           duration_s=1.0)
    assert len(record.digest) == 64
    assert record.summary()["state_numbers"] == 39
    assert any("indeterminate" in line for line in record.scope())
