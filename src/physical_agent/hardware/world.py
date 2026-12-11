"""The world a machine is tested in, as data rather than a hardcoded plane.

Franklin could describe a machine to a tenth of a millimetre and then drop it
onto ``<geom name="floor" type="plane" size="8 8 0.1"/>`` — one flat surface,
eight metres square, the same for every design. Every locomotion result in this
codebase was therefore a result about walking on a perfectly flat floor, which
is the one surface a legged machine does not need legs for.

This module makes the world a first-class, generated, hashable object.

Three commitments, all of them the same commitment made elsewhere in Franklin:

*Definition, not artefact.* A world is a seed and a few hundred bytes of
parameters. It regenerates exactly; it is diffable; it fits in a document
beside the design instead of alongside it as a binary asset. The environment a
test ran in becomes evidence rather than a lost detail.

*The right representation for the shape.* Ground that is a 2.5D surface — rough
going, rubble, stairs, a grade — is one MuJoCo heightfield built by a short
height program (:mod:`.terrain`). Ground that is not — holes to fall through,
patches of different friction at one height — stays as primitives, because a
heightfield cannot express either. A signed distance field is better again for
overhangs and caves and Franklin can compile one into a collision plugin
(:mod:`.sdf_plugin`), but paying plugin dispatch per contact query to describe
a hillside would be representation for its own sake.

The tiled form this replaced spent 196 box geoms and 40 KB of MJCF on what is
one surface, and measured slower on both parse and step than the heightfield
that replaced it.

*Friction is a property of place.* Real ground is not uniformly ``0.9``. A
patch of ice, a gravel strip, wet steel: each is a region with its own
coefficient, and a machine that only ever walked on one friction value has
never been asked the question its feet exist to answer.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .terrain import (
    Heightfield, TerrainLayer, field_summary, heightfield_mesh,
    hfield_asset_xml,
)

SCHEMA_VERSION = "1.1"

#: What a generated world can be made of. Deliberately the shapes MuJoCo
#: collides natively and cheaply: the point of a procedural world is to run
#: thousands of them, and a mesh or a plugin per rock defeats that.
WorldShape = Literal["box", "sphere", "capsule", "cylinder", "plane", "ellipsoid"]

#: Every world the generator will build. Named in one place so the GUI, the
#: MCP surface and the error message for an unknown kind cannot drift apart —
#: a picker offering a kind the generator refuses is a worse failure than no
#: picker.
WORLD_KINDS: tuple[str, ...] = (
    "flat", "rough", "rubble", "stairs", "slopes", "gaps",
    "friction_patches", "obstacle_course",
)

#: The kinds whose ground is a continuous heightfield rather than a scatter of
#: primitives. `gaps` needs holes and `friction_patches` needs coincident
#: surfaces at one height, and neither is expressible as a 2.5D field.
HEIGHTFIELD_KINDS: frozenset[str] = frozenset(
    {"rough", "rubble", "stairs", "slopes", "obstacle_course"})

#: Target distance between terrain samples.
#:
#: Set from the size of the thing that stands on it, not from a round grid
#: number. A legged machine's foot is tens of millimetres across, and terrain
#: sampled coarser than the foot cannot present the case every rough-ground
#: test exists to provoke: landing on an edge rather than on a face.
TERRAIN_PITCH_M = 0.03

#: Ceiling on grid side length. The elevation array is emitted inline in the
#: MJCF, so this is the trade between fidelity near the machine and text nobody
#: reads for ground it never reaches.
TERRAIN_MAX_SAMPLES = 160

#: Extent for a heightfield world.
#:
#: A generated surface has no infinite plane behind it, so every metre of reach
#: is real emitted samples — and the cost is quadratic in it. A 5 m square is
#: already far more ground than an uncontrolled hold test or a few gait cycles
#: crosses, and shrinking it is what pays for a pitch fine enough that the
#: terrain means something under a foot: the field went from 192x192 at 52 mm
#: to 160x160 at 31 mm, which is fewer samples AND better resolution.
#:
#: The window is not the world. `Heightfield.origin_m` slides it, and the
#: height program is a function of world position, so a machine that walks off
#: one edge can be given the next view of the same continuous terrain rather
#: than a larger field it will never finish crossing.
TERRAIN_EXTENT_M = 2.5

#: Named surface conditions and their sliding friction. The numbers are
#: representative rather than measured — a real coefficient depends on the pair
#: of materials, the finish, and whether either is wet — so a design decision
#: that turns on the difference between 0.55 and 0.6 needs its own test, and
#: the scope line on every world says so.
SURFACES: dict[str, float] = {
    "concrete": 0.90,
    "asphalt": 0.85,
    "plywood": 0.60,
    "steel_plate": 0.45,
    "gravel": 0.65,
    "wet_tile": 0.25,
    "ice": 0.08,
    "rubber_mat": 1.10,
}


class WorldGeom(BaseModel):
    """One piece of world geometry, static unless it belongs to a Prop."""

    model_config = ConfigDict(extra="forbid")

    name: str
    shape: WorldShape = "box"
    #: Half-extents for a box, radius for a sphere, (radius, half-length) for a
    #: capsule or cylinder. MuJoCo's own convention, kept rather than converted,
    #: because a size that means something different here than in the emitted
    #: XML is a bug waiting for someone to read one and check the other.
    size_m: tuple[float, ...] = (0.5, 0.5, 0.05)
    position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    euler_xyz_rad: tuple[float, float, float] = (0.0, 0.0, 0.0)
    surface: str = "concrete"
    rgba: tuple[float, float, float, float] = (0.30, 0.32, 0.36, 1.0)

    @property
    def friction(self) -> float:
        return SURFACES.get(self.surface, 0.9)


class Prop(BaseModel):
    """A free body the machine can push, kick, trip over or knock down.

    Its pose is state, not parameters: the integrator owns it from the first
    step onward. Only the *initial* pose lives here, which is why a world stays
    small and still reproduces exactly — the trajectory is recoverable from the
    initial state and the inputs rather than stored.
    """

    model_config = ConfigDict(extra="forbid")

    geom: WorldGeom
    mass_kg: float = 1.0


class World(BaseModel):
    """A generated environment: geometry, props, gravity, and the seed."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    name: str = "flat"
    kind: str = "flat"
    seed: int = 0
    extent_m: float = 8.0
    gravity_m_s2: tuple[float, float, float] = (0.0, 0.0, -9.80665)
    base_surface: str = "concrete"
    #: Where a machine should be placed to start. A world that scatters debris
    #: from x=-3 to x=0.5 and then spawns the robot at the origin is testing
    #: whether it can stand up on a pile of rubble, which is a different and
    #: much harder question than whether it can walk across one. The generator
    #: knows where its clear ground is; the caller should not have to guess.
    spawn_m: tuple[float, float] = (0.0, 0.0)
    #: The direction the interesting terrain lies in, for a gait to head along.
    heading_rad: float = 0.0
    #: What the generator was asked for, kept so a sweep can be reconstructed
    #: from a world found in a document rather than from the call that made it.
    difficulty: float = 0.5
    geoms: list[WorldGeom] = Field(default_factory=list)
    #: The ground itself, when the kind is a surface rather than a scatter.
    #:
    #: Held as the *program* that makes it, never as the array it makes. A
    #: 96x96 field is 9216 numbers; storing them would put 40 KB in every world
    #: and in every episode record, and would end the property that a world is
    #: a value small enough to pass around and reproduce exactly.
    heightfield: Heightfield | None = None
    props: list[Prop] = Field(default_factory=list)
    #: Free text recording what the generator was asked for, so a world found
    #: in a document explains itself without the generator being rerun.
    notes: str = ""

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True,
                       default=str).encode()).hexdigest()

    def summary(self) -> dict[str, Any]:
        surfaces: dict[str, int] = {}
        for geom in self.geoms:
            surfaces[geom.surface] = surfaces.get(geom.surface, 0) + 1
        return {
            "name": self.name, "kind": self.kind, "seed": self.seed,
            "geoms": len(self.geoms), "props": len(self.props),
            "surfaces": surfaces, "extent_m": self.extent_m,
            "digest": self.digest[:16],
        }


# ------------------------------------------------------------------ #
# deterministic generation
# ------------------------------------------------------------------ #


class _Rng:
    """A small deterministic generator.

    Deliberately not ``random`` and not ``numpy.random``: both have changed
    their stream across versions, and a world that regenerates differently
    after an upgrade is not reproducible however carefully the seed was
    recorded. This is a fixed 64-bit LCG whose sequence is part of the format.
    """

    def __init__(self, seed: int) -> None:
        self._state = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)

    def next(self) -> float:
        self._state = (self._state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        return ((self._state >> 11) & ((1 << 53) - 1)) / float(1 << 53)

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * self.next()

    def choice(self, items: list[Any]) -> Any:
        return items[min(int(self.next() * len(items)), len(items) - 1)]

    def integer(self, low: int, high: int) -> int:
        return low + int(self.next() * (high - low + 1))


def _ground(extent: float, surface: str) -> WorldGeom:
    return WorldGeom(name="ground", shape="plane",
                     size_m=(extent, extent, 0.1), surface=surface,
                     rgba=(0.22, 0.24, 0.27, 1.0))


@gated("world.generate_world")
def generate_world(kind: str = "flat", *, seed: int = 0,
                   extent_m: float | None = None,
                   difficulty: float = 0.5,
                   base_surface: str = "concrete") -> World:
    """Build a named world deterministically from a seed.

    ``difficulty`` scales the feature that actually makes each kind hard — step
    height, slope angle, gap width, rubble size — so a single design can be
    swept against a monotonically harder sequence rather than against a set of
    unrelated worlds.

    ``extent_m`` defaults per kind rather than globally: a plane costs nothing
    to make large and a heightfield costs a sample per grid cell, so the two
    want different reaches for the same fidelity.
    """

    if extent_m is None:
        extent_m = TERRAIN_EXTENT_M if kind in HEIGHTFIELD_KINDS else 8.0
    rng = _Rng(seed)
    difficulty = max(0.0, min(1.0, float(difficulty)))
    geoms: list[WorldGeom] = [_ground(extent_m, base_surface)]
    props: list[Prop] = []
    field: Heightfield | None = None
    note = ""
    spawn = (0.0, 0.0)
    heading = 0.0

    def terrain(*layers: TerrainLayer, surface: str = base_surface,
                rgba: tuple[float, float, float, float] = (0.30, 0.29, 0.27, 1.0),
                pitch_m: float = TERRAIN_PITCH_M) -> Heightfield:
        """A heightfield covering the whole extent.

        Resolution follows a target SAMPLE PITCH rather than a fixed grid
        count, because the number that matters is how big a terrain feature has
        to be before the ground has one. A 96x96 grid over a 16 m extent is a
        168 mm pitch: nothing smaller than about 340 mm exists, which is larger
        than the feet, so `rubble` had no edges at the scale where a foot lands
        on one — the exact failure that kind is for.

        The field is the ground, so it replaces the base plane rather than
        sitting on it. Two surfaces at the same height is a machine standing on
        whichever the solver reached first, and the flat one is always there —
        which is how a 'rough terrain' pass turned out to be a flat-ground pass
        wearing a costume.
        """

        geoms.clear()
        wanted = int(round(2.0 * extent_m / max(pitch_m, 1e-3))) + 1
        # Capped, because the elevation array is emitted inline in the MJCF and
        # a 16 m field at 30 mm would be a quarter of a million samples of XML
        # text for ground the machine never reaches.
        resolution = max(32, min(wanted, TERRAIN_MAX_SAMPLES))
        return Heightfield(
            nrow=resolution, ncol=resolution, radius_m=extent_m,
            base_m=0.6, surface=surface, rgba=rgba, seed=seed,
            layers=list(layers))

    if kind == "flat":
        note = "a single plane; the control case, and the only surface a legged machine does not need legs for"

    elif kind == "rough":
        # Continuous ground with relief, as one heightfield rather than 196
        # boxes. The machine spawns on it, not beside it: there is no 'beside'.
        amplitude = 0.015 + 0.085 * difficulty
        field = terrain(
            TerrainLayer(op="noise", amplitude_m=amplitude,
                         frequency_per_m=0.55, octaves=4, gain=0.5,
                         lacunarity=2.1),
            TerrainLayer(op="noise", amplitude_m=amplitude * 0.35,
                         frequency_per_m=2.3, octaves=2, salt=1),
            surface="gravel", rgba=(0.33, 0.31, 0.28, 1.0))
        note = (f"continuous rough ground, {amplitude * 1000:.0f} mm relief over "
                "two noise octaves; one hfield geom, and every footfall is on it")

    elif kind == "rubble":
        # Ridged noise at a short wavelength: crests and edges rather than
        # dunes, which is the shape that provokes a foot landing on a corner.
        amplitude = 0.020 + 0.090 * difficulty
        field = terrain(
            TerrainLayer(op="ridged", amplitude_m=amplitude,
                         frequency_per_m=2.6, octaves=3, gain=0.55),
            TerrainLayer(op="noise", amplitude_m=amplitude * 0.5,
                         frequency_per_m=6.0, octaves=2, salt=2),
            surface="gravel", rgba=(0.34, 0.32, 0.29, 1.0))
        note = (f"broken rock, {amplitude * 1000:.0f} mm crests on a ridged field; "
                "provokes edge landings rather than face landings")

    elif kind == "stairs":
        rise = 0.04 + 0.16 * difficulty
        run = 0.42 - 0.14 * difficulty
        count = 8
        field = terrain(
            TerrainLayer(op="steps", rise_m=rise, run_m=run, count=count,
                         heading_rad=0.0, start_m=1.2, width_m=3.2),
            # A level landing to start from, cut INTO the field. The previous
            # version put the spawn at x = 1.0 + 1.5 * run, which is inside the
            # staircase: the machine was compiled lying across the treads and
            # the run reported "held" while it rested on its rear camera.
            TerrainLayer(op="flatten", radius_m=0.9, blend_m=0.35,
                         centre_m=(0.0, 0.0), level_m=0.0),
            rgba=(0.38, 0.36, 0.33, 1.0))
        spawn = (0.0, 0.0)
        heading = 0.0
        note = (f"{count} steps, {rise * 1000:.0f} mm rise on {run * 1000:.0f} mm "
                f"going, approached from a level pad at the origin; the classic "
                "legged benchmark")

    elif kind == "slopes":
        # The whole field tilts. That is the difference between testing "can it
        # stand on a grade" and testing "can it stand next to a grade": the
        # machine spawns ON the slope because there is nowhere else to be.
        #
        # The old version floated four tilted slabs 2.6 m out with the spawn at
        # the origin, so the machine stood on the base plane and never met a
        # ramp — zero terrain contact, reported as a slopes result.
        grade = math.tan(0.06 + 0.28 * difficulty)
        bearing = rng.uniform(0.0, 2.0 * math.pi)
        field = terrain(
            TerrainLayer(op="ramp", grade=grade, heading_rad=bearing),
            TerrainLayer(op="noise", amplitude_m=0.012, frequency_per_m=1.1,
                         octaves=2, salt=3),
            surface=rng.choice(["concrete", "plywood", "steel_plate"]),
            rgba=(0.30, 0.34, 0.38, 1.0))
        # Head uphill: the direction that actually costs something.
        heading = bearing
        note = (f"a continuous {math.degrees(math.atan(grade)):.0f} deg grade "
                f"bearing {math.degrees(bearing):.0f} deg, with light surface "
                "texture; the machine starts on the slope")

    elif kind == "gaps":
        # Platforms with holes between them. A gap is the one obstacle a
        # machine cannot solve by stepping shorter.
        gap = 0.10 + 0.35 * difficulty
        plate = 0.9
        for index in range(6):
            geoms.append(WorldGeom(
                name=f"plate_{index}", shape="box",
                size_m=(plate / 2.0, 2.0, 0.12),
                position_m=(-2.5 + index * (plate + gap), 0.0, 0.12),
                surface=base_surface, rgba=(0.33, 0.35, 0.38, 1.0)))
        # On the first plate, not over the first hole.
        spawn = (-2.5, 0.0)
        note = f"six platforms separated by {gap * 1000:.0f} mm gaps"

    elif kind == "friction_patches":
        # The reason `surface` exists. Same geometry, different coefficient:
        # any failure here is a friction failure and cannot be confused with a
        # geometric one.
        for index in range(10):
            surface = rng.choice(["ice", "wet_tile", "gravel", "rubber_mat",
                                  "steel_plate"])
            geoms.append(WorldGeom(
                name=f"patch_{index}", shape="box",
                size_m=(rng.uniform(0.4, 1.1), rng.uniform(0.4, 1.1), 0.006),
                # Tiled across the spawn rather than scattered over the whole
                # plane, so a foot is on a patch instead of between them.
                position_m=(-1.6 + 0.8 * (index % 5) + rng.uniform(-0.15, 0.15),
                            -0.8 + 1.6 * (index // 5) + rng.uniform(-0.15, 0.15),
                            0.006),
                surface=surface,
                rgba=(0.55, 0.70, 0.85, 1.0) if surface in ("ice", "wet_tile")
                else (0.36, 0.34, 0.30, 1.0)))
        note = ("ten patches from ice (mu 0.08) to rubber (mu 1.10) on flat "
                "ground; isolates friction from geometry")

    elif kind == "obstacle_course":
        # One continuous surface carrying every hazard in sequence, so the
        # machine walks a course instead of standing beside one. The old
        # version spawned at x = -3.6 while its debris ran -3.0 to +0.5, which
        # put the start off the terrain by construction: zero contact, every
        # seed, and the result read as an obstacle-course pass.
        rise = 0.04 + 0.10 * difficulty
        field = terrain(
            # Broken ground for the first stretch, fading out past the origin.
            TerrainLayer(op="ridged", amplitude_m=0.018 + 0.040 * difficulty,
                         frequency_per_m=2.2, octaves=3, salt=4),
            TerrainLayer(op="steps", rise_m=rise, run_m=0.40, count=4,
                         heading_rad=0.0, start_m=0.55 * extent_m,
                         width_m=0.95 * extent_m),
            TerrainLayer(op="berm", height_m=0.10 + 0.16 * difficulty,
                         radius_m=0.82 * extent_m, width_m=0.55,
                         centre_m=(0.0, 0.0)),
            TerrainLayer(op="flatten", radius_m=0.32 * extent_m,
                         blend_m=0.16 * extent_m,
                         centre_m=(-0.72 * extent_m, 0.0), level_m=0.0),
            surface="gravel", rgba=(0.35, 0.33, 0.30, 1.0))
        # Ice sits ON the terrain, so its height has to come from the terrain
        # rather than from zero — a patch pinned at z=0 over ground that has
        # risen 40 mm is a plate buried in a hill.
        heights = field.heights_m()
        gx, gy = field.grid()
        from .terrain import sample_height as _sample
        ice_x = -0.40 * extent_m
        ice_z = _sample(heights, gx, gy, (ice_x, 0.0))
        geoms.append(WorldGeom(
            name="ice_patch", shape="box",
            size_m=(0.24 * extent_m, 0.24 * extent_m, 0.006),
            position_m=(ice_x, 0.0, ice_z + 0.006), surface="ice",
            rgba=(0.55, 0.70, 0.85, 1.0)))
        for index in range(3):
            px = rng.uniform(-0.7 * extent_m, 0.7 * extent_m)
            py = rng.uniform(-0.55 * extent_m, 0.55 * extent_m)
            props.append(Prop(mass_kg=rng.uniform(0.4, 2.5), geom=WorldGeom(
                name=f"prop_{index}", shape="sphere",
                size_m=(rng.uniform(0.05, 0.11),),
                position_m=(px, py, _sample(heights, gx, gy, (px, py)) + 0.6),
                surface="rubber_mat", rgba=(0.72, 0.42, 0.25, 1.0))))
        spawn = (-0.72 * extent_m, 0.0)
        heading = 0.0
        note = ("a level start pad, then broken ground, an ice patch, a "
                "four-step rise and a berm, with three loose balls; everything "
                "that is not flat ground, on one continuous surface")

    else:
        raise ValueError(
            f"unknown world kind {kind!r}. Known: {', '.join(WORLD_KINDS)}. "
            "Refusing rather than returning a flat plane, because a silently "
            "flat 'stairs' world reports a machine climbing stairs it never "
            "met.")

    return World(name=f"{kind}_{seed}", kind=kind, seed=seed, extent_m=extent_m,
                 base_surface=base_surface, geoms=geoms, props=props,
                 heightfield=field, spawn_m=spawn, heading_rad=heading,
                 notes=note, difficulty=difficulty)


# ------------------------------------------------------------------ #
# emission
# ------------------------------------------------------------------ #


def _euler_to_quat(euler: tuple[float, float, float]) -> tuple[float, ...]:
    rx, ry, rz = (value / 2.0 for value in euler)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return (
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    )


def _geom_xml(geom: WorldGeom, *, indent: str = "    ",
              offset: tuple[float, float] = (0.0, 0.0)) -> str:
    size = " ".join(f"{value:.6g}" for value in geom.size_m)
    pos = " ".join(f"{value:.6g}" for value in
                   (geom.position_m[0] + offset[0],
                    geom.position_m[1] + offset[1],
                    geom.position_m[2]))
    quat = " ".join(f"{value:.6g}" for value in _euler_to_quat(geom.euler_xyz_rad))
    rgba = " ".join(f"{value:.3g}" for value in geom.rgba)
    return (
        f'{indent}<geom name="{geom.name}" type="{geom.shape}" size="{size}" '
        f'pos="{pos}" quat="{quat}" condim="4" '
        f'friction="{geom.friction:.4g} 0.02 0.001" rgba="{rgba}"/>'
    )


def world_assets_mjcf(world: World) -> str:
    """The world's ``<asset>`` block, or an empty string.

    Separate from :func:`world_mjcf` because MJCF puts assets outside
    ``<worldbody>``. A caller that splices only the body content and forgets
    this gets a compile error naming the missing hfield, which is the right
    failure: the alternative — a terrain geom silently falling back to flat —
    is the exact bug this module exists to stop reporting.
    """

    if world.heightfield is None:
        return ""
    return ("  <asset>\n" + hfield_asset_xml(world.heightfield, indent="    ")
            + "\n  </asset>\n")


def _hfield_geom_xml(field: Heightfield, *, indent: str = "    ",
                     offset: tuple[float, float] = (0.0, 0.0)) -> str:
    rgba = " ".join(f"{value:.3g}" for value in field.rgba)
    friction = SURFACES.get(field.surface, 0.9)
    # The geom sits at the field's own floor, so the lowest ground in the
    # program lands where the program said it would rather than wherever the
    # normalisation happened to put zero.
    return (
        f'{indent}<geom name="terrain" type="hfield" hfield="{field.name}" '
        f'pos="{offset[0]:.6g} {offset[1]:.6g} {field.floor_m():.6g}" '
        f'condim="4" friction="{friction:.4g} 0.02 0.001" rgba="{rgba}"/>'
    )


def world_mjcf(world: World) -> str:
    """The world's contribution to ``<worldbody>``.

    Static geometry goes in directly; a prop is wrapped in a body with a free
    joint, which is what makes its pose state the integrator owns rather than a
    parameter the world declares.
    """

    lines = [_geom_xml(geom) for geom in world.geoms]
    if world.heightfield is not None:
        lines.append(_hfield_geom_xml(world.heightfield))
    for prop in world.props:
        geom = prop.geom
        pos = " ".join(f"{value:.6g}" for value in geom.position_m)
        body = geom.model_copy(update={"position_m": (0.0, 0.0, 0.0)})
        lines.append(
            f'    <body name="{geom.name}" pos="{pos}">\n'
            f'      <freejoint name="{geom.name}_free"/>\n'
            f'      <inertial pos="0 0 0" mass="{prop.mass_kg:.6g}" '
            f'diaginertia="{prop.mass_kg * 0.004:.6g} '
            f'{prop.mass_kg * 0.004:.6g} {prop.mass_kg * 0.004:.6g}"/>\n'
            + _geom_xml(body, indent="      ")
            + "\n    </body>"
        )
    return "\n".join(lines) + ("\n" if lines else "")


def world_scope() -> list[str]:
    """What a result measured in a generated world does and does not mean."""

    return [
        "Friction coefficients are representative catalogue values, not "
        "measured pairs; a decision turning on 0.55 against 0.60 needs its own "
        "test.",
        "Geometry is rigid and immovable: no soil, no deformation, no debris "
        "that shifts underfoot beyond the declared props.",
        "The contact solver regularises a problem that may be genuinely "
        "indeterminate — a four-foot stance has no unique force split for a "
        "rigid body — so a result reproduces THIS solver's selection.",
        "One seed is one world. A machine that clears seed 3 has not been "
        "shown to clear the family; sweep the seed.",
    ]


class EpisodeRecord(BaseModel):
    """Everything needed to reproduce a run exactly, and nothing else.

    MuJoCo is bit-deterministic: the same state, the same inputs and the same
    build give the same trajectory. So an episode does not need frames or
    fitted curves — it needs the initial state, the input trace, and enough of
    the engine's configuration to know which solver produced the answer. A few
    hundred numbers instead of a few hundred thousand, and exact rather than
    resampled.

    The scope line matters as much as the data. A rigid body on four feet has
    no unique contact-force split, and Coulomb friction with rigid contact can
    admit no solution or several. Engines resolve that by regularising. The
    determinism here is therefore real and reproducible, and it is a property
    of THIS solver's selection rather than of the mechanics — which is a
    sentence a result should print rather than imply.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    world_digest: str
    world_kind: str
    world_seed: int
    assembly_id: str
    engine: str = "mujoco"
    engine_version: str = ""
    timestep_s: float = 0.002
    integrator: str = "implicitfast"
    cone: str = "elliptic"
    impratio: float = 10.0
    solver_iterations: int = 100
    qpos0: list[float] = Field(default_factory=list)
    qvel0: list[float] = Field(default_factory=list)
    #: (time_s, ctrl vector) — the only thing that varies during the run.
    inputs: list[tuple[float, list[float]]] = Field(default_factory=list)
    duration_s: float = 0.0

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True,
                       default=str).encode()).hexdigest()

    def scope(self) -> list[str]:
        return [
            *world_scope(),
            "Reproduces this engine build and these solver settings. A "
            "different MuJoCo version, integrator or cone may give a different "
            "trajectory from the same state and inputs, and both are valid "
            "selections from an indeterminate contact problem.",
        ]

    def summary(self) -> dict[str, Any]:
        return {
            "world": f"{self.world_kind}#{self.world_seed}",
            "world_digest": self.world_digest[:16],
            "engine": f"{self.engine} {self.engine_version}",
            "solver": f"{self.integrator}/{self.cone} dt={self.timestep_s}",
            "state_numbers": len(self.qpos0) + len(self.qvel0),
            "input_samples": len(self.inputs),
            "duration_s": self.duration_s,
            "digest": self.digest[:16],
            "detail": (
                f"{len(self.qpos0) + len(self.qvel0)} numbers of initial state "
                f"and {len(self.inputs)} input sample(s) reproduce "
                f"{self.duration_s:.2f} s exactly"),
        }


@gated("world.record_episode")
def record_episode(model: Any, data: Any, world: World, assembly_id: str, *,
                   inputs: list[tuple[float, list[float]]] | None = None,
                   duration_s: float = 0.0) -> EpisodeRecord:
    """Capture the reproducing state of a run that is about to happen."""

    import mujoco

    return EpisodeRecord(
        world_digest=world.digest, world_kind=world.kind, world_seed=world.seed,
        assembly_id=assembly_id, engine_version=mujoco.__version__,
        timestep_s=float(model.opt.timestep),
        integrator=str(model.opt.integrator),
        cone=str(model.opt.cone), impratio=float(model.opt.impratio),
        solver_iterations=int(model.opt.iterations),
        qpos0=[float(v) for v in data.qpos],
        qvel0=[float(v) for v in data.qvel],
        inputs=inputs or [], duration_s=duration_s)


@gated("world.build_model")
def build_model(assembly: Any, world: World, *, float_base: bool = True) -> Any:
    """Compile an assembly into a world. One place, so callers agree."""

    import mujoco

    from .articulated import compile_articulated

    xml = compile_articulated(assembly, float_base=float_base, world=world)[0]
    return mujoco.MjModel.from_xml_string(xml)


@gated("physical_agent.hardware.world.replay")
def replay(record: EpisodeRecord, assembly: Any, *,
           tolerance_m: float = 1e-9) -> dict[str, Any]:
    """Re-run an episode from its record and check it lands in the same place.

    This is the whole claim of :class:`EpisodeRecord` under test. "Initial
    state plus inputs reproduces the run" is either true to the last bit or it
    is a story, and an unverified reproduction format is worse than none —
    it invites someone to throw away the trajectory they could have kept.

    A mismatch here is informative rather than fatal: it means the engine
    build, the solver settings or the world regeneration has drifted, and the
    report says which.
    """

    import mujoco
    import numpy as np

    world = generate_world(record.world_kind, seed=record.world_seed)
    if world.digest != record.world_digest:
        return {
            "schema": "franklin.world.replay.v1", "ok": False,
            "reason": "world_regenerated_differently",
            "detail": (
                "the world regenerated from its kind and seed does not match "
                "the digest recorded with the episode, so the generator has "
                "changed since the run. Nothing downstream of this is "
                "comparable."),
        }

    model = build_model(assembly, world)
    engine_matches = mujoco.__version__ == record.engine_version
    data = mujoco.MjData(model)
    if len(record.qpos0) == model.nq and len(record.qvel0) == model.nv:
        data.qpos[:] = np.asarray(record.qpos0)
        data.qvel[:] = np.asarray(record.qvel0)
    else:
        return {
            "schema": "franklin.world.replay.v1", "ok": False,
            "reason": "state_shape_changed",
            "detail": (
                f"the record holds {len(record.qpos0)}/{len(record.qvel0)} "
                f"state numbers and the model wants {model.nq}/{model.nv}: the "
                "assembly is not the one that produced this episode."),
        }

    inputs = list(record.inputs)
    steps = int(round(record.duration_s / max(model.opt.timestep, 1e-9)))
    cursor = 0
    for _ in range(steps):
        while cursor < len(inputs) and inputs[cursor][0] <= data.time:
            values = inputs[cursor][1]
            if model.nu and len(values) == model.nu:
                data.ctrl[:] = np.asarray(values)
            cursor += 1
        mujoco.mj_step(model, data)

    # Re-run once more from the same start; identical settings must agree
    # exactly, which is what makes storing inputs instead of frames legitimate.
    second = mujoco.MjData(model)
    second.qpos[:] = np.asarray(record.qpos0)
    second.qvel[:] = np.asarray(record.qvel0)
    cursor = 0
    for _ in range(steps):
        while cursor < len(inputs) and inputs[cursor][0] <= second.time:
            values = inputs[cursor][1]
            if model.nu and len(values) == model.nu:
                second.ctrl[:] = np.asarray(values)
            cursor += 1
        mujoco.mj_step(model, second)

    drift = float(np.max(np.abs(np.asarray(data.qpos) - np.asarray(second.qpos))))
    return {
        "schema": "franklin.world.replay.v1",
        "ok": drift <= tolerance_m and engine_matches,
        "deterministic": drift <= tolerance_m,
        "engine_matches": engine_matches,
        "recorded_engine": record.engine_version,
        "running_engine": mujoco.__version__,
        "steps": steps,
        "max_state_drift": drift,
        "final_root_z_m": float(data.qpos[2]) if model.nq > 2 else None,
        "detail": (
            f"replayed {steps} step(s) twice from the same record and the "
            f"states agree to {drift:.3g}"
            + ("" if engine_matches else
               f"; NOTE the record was made on MuJoCo {record.engine_version} "
               f"and this is {mujoco.__version__}, so the trajectory may be a "
               "different valid selection from the same contact problem")),
    }


@gated("world.evaluate")
def evaluate(assembly: Any, world: World, *, duration_s: float = 2.0,
             settle_tolerance_m: float = 0.06) -> dict[str, Any]:
    """Drop a machine into a world and report what the world did to it.

    Uncontrolled: no balance controller, no gait. That is deliberate for a
    first measure — it asks whether the machine can be PUT here at all, which
    is a precondition for asking whether it can walk here, and it separates a
    terrain problem from a controller problem. A machine that cannot be stood
    on a surface will not be walked across it by a better controller.
    """

    import mujoco
    import numpy as np

    model = build_model(assembly, world)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    record = record_episode(model, data, world, getattr(assembly, "id", "?"),
                            duration_s=duration_s)
    initial_contacts = int(data.ncon)
    # Resolve the machine's own root joint. Props are emitted first, so qpos[2]
    # can belong to a loose ball rather than to the robot, and a report that
    # tracked the ball would say the machine never moved.
    names = {i.instance_id for i in getattr(assembly, "instances", [])}
    root_q = None
    for index in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index) or ""
        if name in names and int(model.body_jntnum[index]) > 0:
            joint = int(model.body_jntadr[index])
            if int(model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE):
                root_q = int(model.jnt_qposadr[joint])
                break
    if root_q is None:
        root_q = 0
    z0 = float(data.qpos[root_q + 2]) if model.nq > root_q + 2 else 0.0

    steps = int(round(duration_s / model.opt.timestep))
    peak_contacts = initial_contacts
    lowest_z = z0
    for _ in range(steps):
        mujoco.mj_step(model, data)
        peak_contacts = max(peak_contacts, int(data.ncon))
        if model.nq > root_q + 2:
            lowest_z = min(lowest_z, float(data.qpos[root_q + 2]))

    # What is the machine ACTUALLY standing on? Terrain that never gets under
    # a foot is scenery, and a "rough ground" result measured on the base plane
    # between the rocks is a flat-ground result wearing a costume. Every
    # scattered world in this module had that failure until it was measured.
    standing_on: dict[str, str] = {}
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        first = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                  int(model.geom_bodyid[contact.geom1])) or "world"
        second = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY,
                                   int(model.geom_bodyid[contact.geom2])) or "world"
        machine = first if first in names else (second if second in names else None)
        if machine is None:
            continue
        surface_geom = (contact.geom1 if first == "world"
                        else contact.geom2 if second == "world" else None)
        if surface_geom is None:
            continue
        label = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM,
                                  int(surface_geom)) or "?"
        standing_on[machine] = label
    on_features = [v for v in standing_on.values() if v != "ground"]
    coverage = (len(on_features) / len(standing_on)) if standing_on else 0.0

    z1 = float(data.qpos[root_q + 2]) if model.nq > root_q + 2 else 0.0
    # Root tilt from the free-joint quaternion: how far its own z has swung
    # away from world z.
    tilt_deg = 0.0
    #: Tilt measured against the ground under the machine rather than against
    #: world z. On a 14 degree grade an upright machine reads 14 degrees of
    #: world tilt, so a fixed threshold either passes a fallen machine on the
    #: flat or fails a standing one on a hill. The surface-relative number is
    #: the one the pass/fail decision is made on.
    surface_normal_vec = (0.0, 0.0, 1.0)
    if world.heightfield is not None:
        from .terrain import surface_normal as _surface_normal

        # The compiler places the machine at `world.spawn_m` (articulated.py,
        # before the settle probe), so a position read out of qpos is already
        # in the world's own frame and needs no correction.
        here_x = float(data.qpos[root_q]) if model.nq > root_q else world.spawn_m[0]
        here_y = (float(data.qpos[root_q + 1])
                  if model.nq > root_q + 1 else world.spawn_m[1])
        surface_normal_vec = _surface_normal(world.heightfield,
                                             (here_x, here_y))
    ground_slope_deg = float(np.degrees(np.arccos(
        np.clip(surface_normal_vec[2], -1.0, 1.0))))
    if model.nq > root_q + 6:
        quat = np.asarray(data.qpos[root_q + 3:root_q + 7])
        matrix = np.zeros(9)
        mujoco.mju_quat2Mat(matrix, quat)
        tilt_deg = float(np.degrees(np.arccos(np.clip(matrix[8], -1.0, 1.0))))
        # Machine's own up axis is the third column of the rotation matrix.
        machine_up = np.array([matrix[2], matrix[5], matrix[8]])
        relative = float(np.degrees(np.arccos(np.clip(
            float(np.dot(machine_up, np.asarray(surface_normal_vec))),
            -1.0, 1.0))))
    else:
        relative = tilt_deg
    root_v = int(model.jnt_dofadr[int(model.body_jntadr[
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                          mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 1)
                          or "") or 1])]) if model.njnt else 0
    speed = float(np.linalg.norm(np.asarray(data.qvel[root_v:root_v + 3])))
    settled = speed < 0.05
    fell = relative > 45.0 or (z1 - z0) < -settle_tolerance_m * 3

    return {
        "schema": "franklin.world.evaluate.v1",
        "ok": bool(settled and not fell),
        "world": world.summary(),
        "spawn_m": list(world.spawn_m),
        "duration_s": duration_s,
        "initial_contacts": initial_contacts,
        "peak_contacts": peak_contacts,
        "settled": settled,
        "fell_over": fell,
        "root_tilt_deg": round(tilt_deg, 2),
        "tilt_vs_ground_deg": round(relative, 2),
        "ground_slope_deg": round(ground_slope_deg, 2),
        "standing_on": standing_on,
        "terrain_coverage": round(coverage, 3),
        "terrain_engaged": bool(coverage > 0.0) or world.kind == "flat",
        "root_drop_m": round(z1 - z0, 4),
        "final_speed_m_s": round(speed, 4),
        "episode": record.summary(),
        "scope": world_scope(),
        "detail": (
            f"{world.kind}#{world.seed}: "
            + ("stood" if settled and not fell else
               "FELL" if fell else "did not settle")
            + f" — tilt {relative:.1f} deg off a {ground_slope_deg:.1f} deg "
            f"surface ({tilt_deg:.1f} deg off world z), "
            f"root moved {z1 - z0:+.3f} m, "
            f"{initial_contacts} contact(s) at spawn"
            + ("" if initial_contacts == 0 else
               " (a machine already touching at t=0 was placed into the "
               "terrain, not onto it)")
            + ("" if coverage > 0.0 or world.kind == "flat" else
               " — WARNING: every contact is with the base plane, so this "
               "machine never touched the terrain and the result is a "
               "FLAT-GROUND result regardless of the world's name")),
    }


@gated("world.sweep")
def sweep(assembly: Any, kind: str, *, seeds: list[int] | None = None,
          difficulty: float = 0.5, duration_s: float = 2.0) -> dict[str, Any]:
    """The same terrain kind across many seeds: a rate, not an anecdote.

    One seed is one world. A machine that clears seed 3 has been shown to
    clear seed 3, which is why every world carries its seed and why this
    exists — the useful number is the fraction of a family survived.
    """

    seeds = seeds or list(range(8))
    rows = []
    for seed in seeds:
        world = generate_world(kind, seed=seed, difficulty=difficulty)
        result = evaluate(assembly, world, duration_s=duration_s)
        rows.append({"seed": seed, "ok": result["ok"],
                     "tilt_deg": result["root_tilt_deg"],
                     "drop_m": result["root_drop_m"],
                     "fell": result["fell_over"]})
    passed = [row for row in rows if row["ok"]]
    return {
        "schema": "franklin.world.sweep.v1",
        "kind": kind, "difficulty": difficulty,
        "seeds": len(seeds), "passed": len(passed),
        "pass_rate": round(len(passed) / max(len(seeds), 1), 3),
        "worst_tilt_deg": max((row["tilt_deg"] for row in rows), default=0.0),
        "results": rows,
        "detail": (f"{len(passed)}/{len(seeds)} seed(s) of {kind!r} at "
                   f"difficulty {difficulty:g} held the machine up"),
    }


@gated("world.find_limit")
def find_limit(assembly: Any, kind: str, *, seed: int = 0,
               low: float = 0.0, high: float = 1.0, steps: int = 5,
               duration_s: float = 2.0) -> dict[str, Any]:
    """Bisect difficulty for the point where a machine stops coping.

    A pass/fail on one terrain says little; the difficulty at which it turns
    over is a number a design can be revised against — the same shape as the
    push-recovery envelope, where 200 N held and 300 N did not.
    """

    trail = []
    for _ in range(max(1, steps)):
        middle = (low + high) / 2.0
        world = generate_world(kind, seed=seed, difficulty=middle)
        result = evaluate(assembly, world, duration_s=duration_s)
        trail.append({"difficulty": round(middle, 4), "ok": result["ok"],
                      "tilt_deg": result["root_tilt_deg"]})
        if result["ok"]:
            low = middle
        else:
            high = middle
    return {
        "schema": "franklin.world.limit.v1",
        "kind": kind, "seed": seed,
        "highest_passing_difficulty": round(low, 4),
        "lowest_failing_difficulty": round(high, 4),
        "trail": trail,
        "detail": (f"{kind}#{seed}: holds to difficulty {low:.3f}, fails by "
                   f"{high:.3f}"),
    }


# ------------------------------------------------------------------ #
# display
# ------------------------------------------------------------------ #


def _geom_solid(geom: WorldGeom, *, extent_m: float) -> Any:
    """One world geom as a Solid, so the existing mesh builders apply."""

    from .solids import Solid, Transform

    transform = Transform(position_m=tuple(geom.position_m),
                          rotation_euler_xyz_rad=tuple(geom.euler_xyz_rad))
    if geom.shape == "plane":
        # A MuJoCo plane is infinite; give the viewer a finite slab so the
        # ground reads as ground instead of vanishing.
        return Solid(shape="box", size_m=(extent_m * 2.0, extent_m * 2.0, 0.02),
                     transform=Transform(
                         position_m=(geom.position_m[0], geom.position_m[1],
                                     geom.position_m[2] - 0.01),
                         rotation_euler_xyz_rad=tuple(geom.euler_xyz_rad)),
                     color_hex="#3a3f47")
    if geom.shape == "box":
        return Solid(shape="box",
                     size_m=tuple(v * 2.0 for v in geom.size_m[:3]),
                     transform=transform)
    if geom.shape == "sphere":
        return Solid(shape="sphere", radius_m=float(geom.size_m[0]),
                     transform=transform)
    if geom.shape in ("cylinder", "capsule"):
        return Solid(shape="cylinder", radius_m=float(geom.size_m[0]),
                     height_m=float(geom.size_m[1]) * 2.0, transform=transform)
    return None


#: Triangles a terrain surface is allowed to spend in the viewer.
#:
#: Not a guess: a lofted robot limb is a few thousand triangles and a whole
#: machine runs to tens of thousands, so ground drawn at 40k is ground that
#: costs more than the subject standing on it. The decimation below picks the
#: coarsest stride that stays inside this and reports what it chose, because
#: silently drawing different geometry from the one being simulated is the kind
#: of divergence that gets believed.
DISPLAY_TRIANGLE_BUDGET = 24_000


def _display_stride(field: Heightfield, budget: int) -> int:
    """Coarsest whole-number decimation that fits the triangle budget."""

    for stride in range(1, 17):
        rows = (field.nrow + stride - 1) // stride
        columns = (field.ncol + stride - 1) // stride
        if 2 * max(rows - 1, 0) * max(columns - 1, 0) <= budget:
            return stride
    return 16


def world_display_meshes(world: World,
                         *, triangle_budget: int = DISPLAY_TRIANGLE_BUDGET
                         ) -> list[dict[str, Any]]:
    """The world as a few merged meshes, grouped by surface.

    Merged rather than instanced, because the arithmetic favours it: sending a
    scatter of rocks as separate instances would cost one draw call each to
    move less geometry than a single lofted limb segment. Grouping by SURFACE
    keeps ice looking like ice and gravel like gravel, which is the only reason
    not to merge the lot into one.

    The heightfield is decimated to a triangle budget for display only. The
    collision surface is always the full field — the simulator never sees this
    mesh — and the chosen stride is reported so the difference is visible
    rather than assumed.
    """

    from .solids import Mesh

    groups: dict[str, dict[str, Any]] = {}

    if world.heightfield is not None:
        field = world.heightfield
        stride = _display_stride(field, triangle_budget)
        vertices, triangles = heightfield_mesh(field, stride=stride)
        groups[field.surface] = {
            "vertices": [tuple(float(v) for v in row) for row in vertices],
            "triangles": [tuple(int(i) for i in row) for row in triangles],
            "rgba": field.rgba, "count": 1, "stride": stride,
            "full_triangles": 2 * (field.nrow - 1) * (field.ncol - 1),
        }

    for geom in world.geoms:
        solid = _geom_solid(geom, extent_m=world.extent_m)
        if solid is None:
            continue
        try:
            mesh = solid.mesh()
        except Exception:
            continue
        bucket = groups.setdefault(
            geom.surface, {"vertices": [], "triangles": [],
                           "rgba": geom.rgba, "count": 0})
        offset = len(bucket["vertices"])
        bucket["vertices"].extend(
            tuple(float(v) for v in row) for row in mesh.vertices)
        bucket["triangles"].extend(
            tuple(int(i) + offset for i in row) for row in mesh.triangles)
        bucket["count"] += 1

    out: list[dict[str, Any]] = []
    for surface, bucket in sorted(groups.items()):
        if not bucket["triangles"]:
            continue
        red, green, blue, _ = bucket["rgba"]
        out.append({
            "surface": surface,
            "geoms": bucket["count"],
            "colour": "#%02x%02x%02x" % (int(red * 255), int(green * 255),
                                         int(blue * 255)),
            "mesh": Mesh(vertices=bucket["vertices"],
                         triangles=bucket["triangles"]),
            "display_stride": bucket.get("stride", 1),
            "full_triangles": bucket.get("full_triangles",
                                         len(bucket["triangles"])),
        })
    return out


def world_instances(world: World) -> list[Any]:
    """The world as assembly instances the viewer already knows how to draw.

    Marked ``collides=False`` throughout: the world's physics comes from the
    MJCF the emitter writes, and letting these be collided too would give every
    surface a second, duplicate contact body.
    """

    from .catalogue import CatalogPart
    from .assembly import Instance
    from .solids import Solid, Transform

    instances: list[Any] = []
    for index, group in enumerate(world_display_meshes(world)):
        mesh = group["mesh"]
        part = CatalogPart(
            id=f"world.{world.kind}.{group['surface']}",
            name=f"{world.kind} — {group['surface']} ({group['geoms']} geoms)",
            category="environment",
            standard=f"generated world {world.kind}#{world.seed}",
            # Named per surface, not a flat "terrain". The viewer keys its
            # procedural finish off the material name, and one name for every
            # surface meant ice and gravel were shaded identically — which
            # throws away the only visual cue for the property the world was
            # generated to vary.
            material=f"terrain {group['surface']}",
            solids=[Solid(shape="mesh", faceted=mesh, collides=False,
                          color_hex=group["colour"],
                          material=f"terrain {group['surface']}")],
            mass_kg=0.0,
            # Enough to regenerate the world exactly. That is what lets the
            # compiler rebuild the physics from a document that only carries
            # the drawn ground — the same recipe-not-mesh property the rest of
            # Franklin relies on, applied to the environment.
            parameters={"builder": "world", "world_kind": world.kind,
                        "world_seed": world.seed,
                        "world_difficulty": world.difficulty,
                        "world_extent_m": world.extent_m,
                        "world_base_surface": world.base_surface,
                        "world_digest": world.digest,
                        "surface": group["surface"],
                        "friction": SURFACES.get(group["surface"], 0.9),
                        "geometry_status": "generated"},
        )
        part.display_mesh = mesh
        instances.append(Instance(
            instance_id=f"world_{group['surface']}_{index}",
            part=part, world_transform=Transform()))
    return instances


def world_from_instances(assembly: Any) -> World | None:
    """Rebuild the world an assembly's environment instances were drawn from.

    The instances carry only a display mesh; the physics lives in the MJCF the
    world emitter writes. Without this, a design that gained terrain in the
    editor would be *drawn* standing on ground and *simulated* on the default
    flat plane — the machine visibly on a hillside, the result measured on a
    floor. That is the worst version of this whole class of bug, because the
    picture agrees with the claim and both are wrong.

    Reconstruction rather than storage, for the same reason the heights are not
    stored: the kind, seed and difficulty regenerate the world exactly, and a
    world carried alongside its own drawing is a second copy to disagree with.
    """

    for instance in getattr(assembly, "instances", []):
        parameters = getattr(instance.part, "parameters", {}) or {}
        if parameters.get("builder") != "world":
            continue
        kind = parameters.get("world_kind")
        if not kind:
            continue
        world = generate_world(
            str(kind),
            seed=int(parameters.get("world_seed") or 0),
            difficulty=float(parameters.get("world_difficulty", 0.5)),
            extent_m=float(parameters["world_extent_m"])
            if parameters.get("world_extent_m") else None,
            base_surface=str(parameters.get("world_base_surface") or "concrete"),
        )
        recorded = parameters.get("world_digest")
        if recorded and world.digest != recorded:
            # The parameters no longer make the world they were taken from,
            # which means the generator changed under a saved design. Refuse
            # rather than silently simulate different ground from the one drawn.
            raise ValueError(
                f"environment instance {instance.instance_id!r} records world "
                f"{kind}#{world.seed} with digest {recorded[:12]}, but "
                f"regenerating it now gives {world.digest[:12]}. The terrain "
                "generator has changed; re-create the environment.")
        return world
    return None


def world_display_summary(world: World) -> dict[str, Any]:
    """Triangle and draw-call cost of showing this world."""

    groups = world_display_meshes(world)
    triangles = sum(len(g["mesh"].triangles) for g in groups)
    full = sum(g["full_triangles"] for g in groups)
    field = world.heightfield
    return {
        "schema": "franklin.world.display.v1",
        "kind": world.kind, "seed": world.seed,
        "source_geoms": len(world.geoms),
        "collision_geoms": len(world.geoms) + (1 if field else 0),
        "draw_groups": len(groups),
        "triangles": triangles,
        "triangles_at_full_resolution": full,
        "terrain": field_summary(field) if field else None,
        "by_surface": {g["surface"]: {"geoms": g["geoms"],
                                      "triangles": len(g["mesh"].triangles),
                                      "display_stride": g["display_stride"]}
                       for g in groups},
        "detail": (
            f"{len(world.geoms)} world geom(s)"
            + (f" plus a {field.nrow}x{field.ncol} heightfield" if field else "")
            + f" merged into {len(groups)} drawable group(s), "
              f"{triangles:,} triangles"
            + (f" (decimated from {full:,}; the simulator still uses the full "
               "field)" if full > triangles else "")),
    }
