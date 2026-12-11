"""Procedural terrain as a composed height program.

A world used to be a list of boxes. That works, and it costs: the `rough` kind
was 196 box geoms and 40 KB of MJCF for what is a single 2.5D surface, every
one of those boxes entered the broadphase, and the renderer got a field of
cubes rather than ground.

This module replaces the tiling with a *program*: a short list of layers —
noise, a ramp, a staircase, a levelled pad — evaluated over a grid to produce
one MuJoCo heightfield. The consequences are the point:

* **One geom.** A 96x96 field is one `mjGEOM_HFIELD`, with exact
  primitive-against-triangle collision, instead of two hundred box pairs.
* **The world stays small.** The height data is *not* stored. A world carries
  the layers and the seed — a few hundred bytes — and regenerates the array
  bit-for-bit. That property is why an episode is reproducible from a record
  rather than from a saved scene, and a stored 9216-float array would have
  quietly ended it.
* **Coverage becomes structural.** ``flatten`` levels a disc *within* the
  field, so a machine starts on ground that is still terrain. The previous
  generator kept the spawn clear by placing it *off* the features, which is
  why `slopes` and `obstacle_course` measured zero terrain contact: the
  machine stood on the base plane and the terrain was scenery.

Determinism is load-bearing and is not delegated. The hash below is a fixed
integer mix evaluated in ``uint64``; ``numpy.random`` has changed its stream
across releases, and a world that regenerates differently after an upgrade is
not reproducible however carefully its seed was recorded.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from collections import OrderedDict
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

#: Evaluated surfaces, keyed by the digest of the program that made them.
_HEIGHT_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_HEIGHT_CACHE_LIMIT = 64

__all__ = [
    "TerrainLayer", "Heightfield", "evaluate_layers", "hfield_asset_xml",
    "heightfield_mesh", "sample_height", "LAYER_OPS",
]

LayerOp = Literal["noise", "ridged", "ramp", "steps", "bowl", "berm",
                  "terrace", "flatten", "clamp"]

#: Every op, with the parameters that mean something to it. Reported by the
#: MCP layer so a caller can build a terrain program without reading this file.
LAYER_OPS: dict[str, tuple[str, ...]] = {
    "noise": ("amplitude_m", "frequency_per_m", "octaves", "gain", "lacunarity"),
    "ridged": ("amplitude_m", "frequency_per_m", "octaves", "gain", "lacunarity"),
    "ramp": ("grade", "heading_rad", "centre_m", "width_m"),
    "steps": ("rise_m", "run_m", "count", "heading_rad", "start_m", "width_m"),
    "bowl": ("depth_m", "radius_m", "centre_m"),
    "berm": ("height_m", "radius_m", "width_m", "centre_m"),
    "terrace": ("step_m",),
    "flatten": ("radius_m", "centre_m", "blend_m", "level_m"),
    "clamp": ("low_m", "high_m"),
}


class TerrainLayer(BaseModel):
    """One operation in a height program.

    Layers compose in order and each reads the surface the previous one left,
    which is what makes a short list expressive: noise over a ramp is a rough
    hillside, ``terrace`` over that is a hillside cut into benches, and
    ``flatten`` last is any of those with somewhere to stand.
    """

    model_config = ConfigDict(extra="forbid")

    op: LayerOp = "noise"
    amplitude_m: float = 0.08
    frequency_per_m: float = 0.6
    octaves: int = 3
    gain: float = 0.5
    lacunarity: float = 2.0
    grade: float = 0.10
    heading_rad: float = 0.0
    centre_m: tuple[float, float] = (0.0, 0.0)
    width_m: float = 0.0
    rise_m: float = 0.12
    run_m: float = 0.30
    count: int = 6
    start_m: float = 1.0
    depth_m: float = 0.4
    height_m: float = 0.3
    radius_m: float = 1.0
    blend_m: float = 0.4
    level_m: float | None = None
    step_m: float = 0.15
    low_m: float = -10.0
    high_m: float = 10.0
    #: Offsets this layer's own noise so two noise layers in one program do not
    #: come out identical. Part of the reproducible stream, not a nonce.
    salt: int = 0


class Heightfield(BaseModel):
    """A grid of ground, described by the program that makes it."""

    model_config = ConfigDict(extra="forbid")

    name: str = "terrain"
    #: Grid resolution. Collision cost goes with the triangles actually touched,
    #: not with the total, so this is mostly a fidelity-versus-memory choice.
    nrow: int = 96
    ncol: int = 96
    #: Half-extent in x and y. The field is a square centred on ``origin_m``.
    radius_m: float = 8.0
    #: Where this window sits in the world.
    #:
    #: The height program is a function of world position, so a field is a
    #: *view* onto terrain that is defined everywhere, not a tile that exists
    #: only where it was made. Moving the window shows different ground and the
    #: overlap agrees exactly, which is what lets a small high-detail field
    #: follow a machine instead of paying for a large one it never crosses.
    origin_m: tuple[float, float] = (0.0, 0.0)
    #: How deep the solid goes below the lowest point. Without it a foot that
    #: reaches the floor of the field falls through the bottom of the world.
    base_m: float = 0.5
    surface: str = "concrete"
    rgba: tuple[float, float, float, float] = (0.30, 0.29, 0.27, 1.0)
    seed: int = 0
    layers: list[TerrainLayer] = Field(default_factory=list)

    def cache_key(self) -> str:
        """Identity of the surface this program produces."""

        return hashlib.sha256(
            json.dumps(self.model_dump(mode="json"), sort_keys=True,
                       default=str).encode()).hexdigest()

    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        """World x and y at each sample, as (nrow, ncol) arrays."""

        # MuJoCo walks a heightfield row-major with rows along y and columns
        # along x. Getting this backwards transposes the terrain, which is
        # invisible on symmetric noise and obvious the moment a ramp appears.
        xs, ys = self.axes()
        return np.meshgrid(xs, ys)

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """The 1-D world coordinates of the columns and rows."""

        return (np.linspace(self.origin_m[0] - self.radius_m,
                            self.origin_m[0] + self.radius_m, self.ncol),
                np.linspace(self.origin_m[1] - self.radius_m,
                            self.origin_m[1] + self.radius_m, self.nrow))

    def heights_m(self) -> np.ndarray:
        """Elevation in metres at each sample.

        Memoised on the program's own digest. Every other method here needs the
        array — ``elevation_m``, ``normalised``, ``floor_m``, the display mesh,
        the summary — and re-running the layer stack for each of them made a
        single display rebuild evaluate the same noise four times over. Keyed
        on content rather than on identity, so editing a layer in the GUI
        invalidates it without anyone having to remember to.
        """

        key = self.cache_key()
        cached = _HEIGHT_CACHE.get(key)
        if cached is not None:
            return cached
        x, y = self.grid()
        heights = evaluate_layers(self.layers, x, y, seed=self.seed,
                                  axes=self.axes())
        heights.flags.writeable = False
        if len(_HEIGHT_CACHE) >= _HEIGHT_CACHE_LIMIT:
            # A sweep walks through hundreds of worlds; an unbounded cache of
            # 96x96 float arrays would quietly become the largest thing in the
            # process.
            _HEIGHT_CACHE.pop(next(iter(_HEIGHT_CACHE)))
        _HEIGHT_CACHE[key] = heights
        return heights

    def elevation_m(self) -> float:
        """The z-scale MuJoCo needs: the full relief of the field.

        Never zero. A flat program would otherwise emit ``size`` with a zero
        elevation, which MuJoCo rejects, and the failure would arrive as a
        compile error a long way from the layer that produced it.
        """

        heights = self.heights_m()
        return max(float(heights.max() - heights.min()), 1e-4)

    def normalised(self) -> np.ndarray:
        """Heights mapped to [0, 1], which is the format MuJoCo stores."""

        heights = self.heights_m()
        low = float(heights.min())
        return (heights - low) / self.elevation_m()

    def floor_m(self) -> float:
        """World z of the field's lowest point.

        The geom sits at this height, so a program whose minimum is zero puts
        its lowest ground exactly on the base plane and everything above it is
        relief the machine has to deal with.
        """

        return float(self.heights_m().min())


# ------------------------------------------------------------------ #
# deterministic value noise
# ------------------------------------------------------------------ #

_MIX_A = np.uint64(0x9E3779B97F4A7C15)
_MIX_B = np.uint64(0xC2B2AE3D27D4EB4F)
_MIX_C = np.uint64(0x165667B19E3779F9)
_MIX_D = np.uint64(0xFF51AFD7ED558CCD)
_MIX_E = np.uint64(0xC4CEB9FE1A85EC53)
_SHIFT = np.uint64(33)
_ELEVEN = np.uint64(11)
_SCALE = float(1 << 53)


def _hash01(ix: np.ndarray, iy: np.ndarray, seed: int) -> np.ndarray:
    """A deterministic value in [0, 1) per integer lattice point.

    Fixed 64-bit integer mix. It is written out rather than imported so the
    stream is part of this file's contract: terrain that regenerates
    differently after a dependency upgrade is not reproducible terrain.

    Callers pass ``uint64`` already. The conversion used to happen here, and
    ``astype`` was a third of the whole generation cost — 720 array copies for
    one world, because every octave hashed four lattice corners and each corner
    converted both axes.
    """

    with np.errstate(over="ignore"):
        h = (ix * _MIX_A) ^ (iy * _MIX_B)
        h = h ^ (np.uint64(seed & 0xFFFFFFFFFFFFFFFF) * _MIX_C)
        h ^= h >> _SHIFT
        h *= _MIX_D
        h ^= h >> _SHIFT
        h *= _MIX_E
        h ^= h >> _SHIFT
    return (h >> _ELEVEN).astype(np.float64) / _SCALE


def _lattice_noise(xs: np.ndarray, ys: np.ndarray, seed: int) -> np.ndarray:
    """Value noise over a separable grid, hashing each lattice point once.

    ``xs`` and ``ys`` are the 1-D axes of an axis-aligned grid, so the integer
    lattice under it is separable too: the corner at (row+1, col+1) of one cell
    is the corner at (row, col) of the next. Hashing a single (rows+1, cols+1)
    lattice and slicing four views out of it does a quarter of the work of
    hashing four full-size corner arrays, which is what this did before.
    """

    x0 = np.floor(xs)
    y0 = np.floor(ys)
    fx = _smoothstep(xs - x0)[None, :]
    fy = _smoothstep(ys - y0)[:, None]
    ix = x0.astype(np.int64)
    iy = y0.astype(np.int64)

    # The lattice covers every integer either corner of every cell lands on.
    # Taking `ix` and appending one is only right while consecutive samples
    # fall in adjacent cells; above about one cell per sample — which the
    # high-frequency octaves are, at 140 cycles per metre against a 30 mm
    # pitch — floor() jumps by several and the slices would read the wrong
    # corners. The union is correct at any frequency and costs a sort of two
    # short 1-D arrays, not of the grid.
    ux, cols = np.unique(np.concatenate([ix, ix + 1]), return_inverse=True)
    uy, rows = np.unique(np.concatenate([iy, iy + 1]), return_inverse=True)
    lattice = _hash01(ux.astype(np.uint64)[None, :],
                      uy.astype(np.uint64)[:, None], seed)

    col0, col1 = cols[:ix.size], cols[ix.size:]
    row0, row1 = rows[:iy.size], rows[iy.size:]
    n00 = lattice[np.ix_(row0, col0)]
    n10 = lattice[np.ix_(row0, col1)]
    n01 = lattice[np.ix_(row1, col0)]
    n11 = lattice[np.ix_(row1, col1)]

    top = n00 + (n10 - n00) * fx
    bottom = n01 + (n11 - n01) * fx
    return top + (bottom - top) * fy


def _smoothstep(t: np.ndarray) -> np.ndarray:
    # Hermite, so the surface has a continuous normal across cell boundaries.
    # Linear interpolation leaves creases that a foot catches on and that read
    # as faceting in the render.
    return t * t * (3.0 - 2.0 * t)


def _value_noise(x: np.ndarray, y: np.ndarray, seed: int) -> np.ndarray:
    """Smooth value noise in [0, 1) at world coordinates already scaled."""

    x0 = np.floor(x)
    y0 = np.floor(y)
    fx = _smoothstep(x - x0)
    fy = _smoothstep(y - y0)
    # uint64 here rather than inside _hash01: the separable path already has
    # its indices in that type, and converting per corner was the cost this
    # change removes.
    ix = x0.astype(np.int64).astype(np.uint64)
    iy = y0.astype(np.int64).astype(np.uint64)
    one = np.uint64(1)

    n00 = _hash01(ix, iy, seed)
    n10 = _hash01(ix + one, iy, seed)
    n01 = _hash01(ix, iy + one, seed)
    n11 = _hash01(ix + one, iy + one, seed)

    top = n00 + (n10 - n00) * fx
    bottom = n01 + (n11 - n01) * fx
    return top + (bottom - top) * fy


def _fbm_axes(xs: np.ndarray, ys: np.ndarray, layer: TerrainLayer, seed: int,
              *, ridged: bool) -> np.ndarray:
    """Summed octaves over a separable grid. Same result as :func:`_fbm`."""

    total: np.ndarray | None = None
    weight = 0.0
    frequency = max(layer.frequency_per_m, 1e-6)
    gain = 1.0
    for octave in range(max(1, int(layer.octaves))):
        sample = _lattice_noise(xs * frequency, ys * frequency,
                                seed + layer.salt * 7919 + octave * 104729)
        if ridged:
            sample = 1.0 - np.abs(sample * 2.0 - 1.0)
        total = sample * gain if total is None else total + sample * gain
        weight += gain
        gain *= layer.gain
        frequency *= layer.lacunarity
    assert total is not None
    return (total / max(weight, 1e-9)) * layer.amplitude_m


def _fbm(x: np.ndarray, y: np.ndarray, layer: TerrainLayer, seed: int,
         *, ridged: bool) -> np.ndarray:
    """Summed octaves, normalised so amplitude means what it says.

    Without the normalisation, adding an octave would raise the total relief,
    so `octaves` would secretly be a second amplitude control and a difficulty
    sweep over it would not be a sweep over roughness.
    """

    total = np.zeros_like(x)
    weight = 0.0
    frequency = max(layer.frequency_per_m, 1e-6)
    gain = 1.0
    for octave in range(max(1, int(layer.octaves))):
        sample = _value_noise(x * frequency, y * frequency,
                              seed + layer.salt * 7919 + octave * 104729)
        if ridged:
            # Ridged noise folds the signal about its midpoint, which turns
            # smooth hills into crests — the shape of broken rock and rubble
            # rather than of dunes.
            sample = 1.0 - np.abs(sample * 2.0 - 1.0)
        total = total + sample * gain
        weight += gain
        gain *= layer.gain
        frequency *= layer.lacunarity
    return (total / max(weight, 1e-9)) * layer.amplitude_m


def _along(x: np.ndarray, y: np.ndarray, heading: float,
           centre: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Distance along and across a heading, from a centre point."""

    dx = x - centre[0]
    dy = y - centre[1]
    cos_h, sin_h = math.cos(heading), math.sin(heading)
    return dx * cos_h + dy * sin_h, -dx * sin_h + dy * cos_h


def _corridor(across: np.ndarray, width: float) -> np.ndarray:
    """1 inside a corridor of the given width, falling off outside it.

    A width of zero means "everywhere", which is what a full-field ramp wants.
    """

    if width <= 0.0:
        return np.ones_like(across)
    half = width / 2.0
    # Blend over a quarter of the width so a ramp does not end in a cliff the
    # machine can fall off sideways without ever meeting the feature.
    blend = max(half * 0.5, 1e-6)
    return np.clip((half + blend - np.abs(across)) / blend, 0.0, 1.0)


@gated("terrain.evaluate_layers")
def evaluate_layers(layers: list[TerrainLayer], x: np.ndarray, y: np.ndarray,
                    *, seed: int = 0, axes: tuple[np.ndarray, np.ndarray] | None = None
                    ) -> np.ndarray:
    """Run a height program over a coordinate grid.

    ``axes`` are the 1-D coordinate vectors when the grid is axis-aligned,
    which lets the noise layers hash a separable lattice instead of four
    full-size corner arrays. Callers that build a grid any other way simply
    omit it and get the general path.
    """

    height = np.zeros_like(x, dtype=np.float64)

    for index, layer in enumerate(layers):
        salted = seed + index * 2654435761

        if layer.op in ("noise", "ridged"):
            if axes is not None:
                height = height + _fbm_axes(axes[0], axes[1], layer, salted,
                                            ridged=layer.op == "ridged")
            else:
                height = height + _fbm(x, y, layer, salted,
                                       ridged=layer.op == "ridged")

        elif layer.op == "ramp":
            along, across = _along(x, y, layer.heading_rad, layer.centre_m)
            height = height + (along * layer.grade
                               * _corridor(across, layer.width_m))

        elif layer.op == "steps":
            along, across = _along(x, y, layer.heading_rad, layer.centre_m)
            # floor() of the distance past the first riser, capped at the top
            # tread so the staircase becomes a plateau rather than climbing to
            # the edge of the world.
            tread = np.floor((along - layer.start_m)
                             / max(layer.run_m, 1e-6)) + 1.0
            tread = np.clip(tread, 0.0, float(max(1, int(layer.count))))
            height = height + (tread * layer.rise_m
                               * _corridor(across, layer.width_m))

        elif layer.op == "bowl":
            radial = np.hypot(x - layer.centre_m[0], y - layer.centre_m[1])
            inside = np.clip(1.0 - radial / max(layer.radius_m, 1e-6), 0.0, 1.0)
            height = height - layer.depth_m * inside ** 2

        elif layer.op == "berm":
            radial = np.hypot(x - layer.centre_m[0], y - layer.centre_m[1])
            offset = np.abs(radial - layer.radius_m)
            band = np.clip(1.0 - offset / max(layer.width_m, 1e-6), 0.0, 1.0)
            height = height + layer.height_m * _smoothstep(band)

        elif layer.op == "terrace":
            step = max(layer.step_m, 1e-6)
            height = np.floor(height / step) * step

        elif layer.op == "flatten":
            # The op that makes coverage structural. A disc of the field is
            # driven to one level and blended out, so the machine starts on
            # ground that is part of the terrain instead of beside it.
            radial = np.hypot(x - layer.centre_m[0], y - layer.centre_m[1])
            weight = np.clip(
                (layer.radius_m + layer.blend_m - radial)
                / max(layer.blend_m, 1e-6), 0.0, 1.0)
            weight = _smoothstep(weight)
            if layer.level_m is None:
                # Level to the terrain's own height at the centre, so flatten
                # cuts a pad without also raising or dropping the whole area.
                level = float(sample_height(height, x, y, layer.centre_m))
            else:
                level = float(layer.level_m)
            height = height * (1.0 - weight) + level * weight

        elif layer.op == "clamp":
            height = np.clip(height, layer.low_m, layer.high_m)

        else:  # pragma: no cover - the model's Literal already refuses these
            raise ValueError(f"unknown terrain op {layer.op!r}")

    return height


def surface_normal(field: Heightfield, point: tuple[float, float],
                   *, support_radius_m: float = 0.35
                   ) -> tuple[float, float, float]:
    """Unit normal of the ground supporting a machine at a world point.

    Needed because "did it fall over?" is a question about the machine's
    attitude *relative to the ground it is standing on*, not relative to world
    z. On a 14 degree grade a perfectly upright machine reads 14 degrees of
    tilt, and a threshold that does not know about the slope either passes a
    fallen machine on the flat or fails a standing one on the hill.

    Averaged over the footprint rather than read at one sample. A single-sample
    normal on rubble is the slope of one 90 mm crest, and a machine standing
    perfectly level across four feet measured 8 degrees of "tilt" against a
    pebble it happened to be centred on. What holds a machine up is the support
    plane under all of its feet, so that is what it is compared against.
    """

    heights = field.heights_m()
    x, y = field.grid()
    spacing_x = 2.0 * field.radius_m / max(field.ncol - 1, 1)
    spacing_y = 2.0 * field.radius_m / max(field.nrow - 1, 1)

    if support_radius_m <= 0.0:
        half_rows = half_columns = 0
    else:
        half_rows = int(max(1, round(support_radius_m / max(spacing_y, 1e-6))))
        half_columns = int(max(1, round(support_radius_m / max(spacing_x, 1e-6))))

    row = int(np.argmin(np.abs(y[:, 0] - point[1])))
    column = int(np.argmin(np.abs(x[0, :] - point[0])))
    row0 = min(max(row - half_rows, 0), field.nrow - 2)
    row1 = min(max(row + half_rows + 1, row0 + 2), field.nrow)
    col0 = min(max(column - half_columns, 0), field.ncol - 2)
    col1 = min(max(column + half_columns + 1, col0 + 2), field.ncol)

    patch = heights[row0:row1, col0:col1]
    px = x[row0:row1, col0:col1]
    py = y[row0:row1, col0:col1]

    # Least-squares plane through the footprint: z = a*x + b*y + c. The fitted
    # gradient is the support plane's, which is the thing that decides whether
    # the machine is upright on it.
    design = np.stack([px.ravel(), py.ravel(), np.ones(px.size)], axis=1)
    try:
        coefficients, *_ = np.linalg.lstsq(design, patch.ravel(), rcond=None)
        dzdx, dzdy = float(coefficients[0]), float(coefficients[1])
    except np.linalg.LinAlgError:  # pragma: no cover - degenerate patch
        dzdx = dzdy = 0.0

    normal = np.array([-dzdx, -dzdy, 1.0])
    normal = normal / np.linalg.norm(normal)
    return (float(normal[0]), float(normal[1]), float(normal[2]))


@gated("physical_agent.hardware.terrain.sample_height")
def sample_height(height: np.ndarray, x: np.ndarray, y: np.ndarray,
                  point: tuple[float, float]) -> float:
    """Height at a world point, by nearest sample on the grid."""

    row = int(np.argmin(np.abs(y[:, 0] - point[1])))
    column = int(np.argmin(np.abs(x[0, :] - point[0])))
    return float(height[row, column])


# ------------------------------------------------------------------ #
# emission
# ------------------------------------------------------------------ #


def hfield_asset_xml(field: Heightfield, *, indent: str = "    ") -> str:
    """The `<hfield>` asset, elevation inline.

    MuJoCo 3.10 accepts the array in the XML, which is what keeps a world
    self-contained. The alternative — a PNG beside the model — would make a
    world a directory instead of a value, and every path that passes worlds
    around would have to learn about files.
    """

    # Integers, not decimals. MuJoCo rescales the array by its own maximum, so
    # the numbers only have to carry *relative* height — which means the whole
    # field can be sent as counts of one quantum instead of as formatted
    # floats. At 12 bits over a 100 mm relief that is 24 micrometres per step,
    # far finer than the 30 mm sample pitch resolves, and it makes the asset
    # roughly half the size and several times quicker to write: formatting
    # 36,864 floats with %.6g cost more than generating the terrain did.
    quantised = np.rint(field.normalised().reshape(-1) * 4095.0).astype(np.int32)
    elevation = " ".join(map(str, quantised.tolist()))
    size = (f"{field.radius_m:.6g} {field.radius_m:.6g} "
            f"{field.elevation_m():.6g} {max(field.base_m, 1e-3):.6g}")
    return (f'{indent}<hfield name="{field.name}" nrow="{field.nrow}" '
            f'ncol="{field.ncol}" size="{size}" elevation="{elevation}"/>')


def heightfield_mesh(field: Heightfield, *, stride: int = 1
                     ) -> tuple[list[tuple[float, float, float]],
                                list[tuple[int, int, int]]]:
    """A triangle mesh of the surface, for the viewer.

    ``stride`` decimates for display. The collision surface is always the full
    field; this is only what gets drawn, and a 96x96 field drawn at full
    resolution is 18k triangles for ground that is mostly flat.
    """

    stride = max(1, int(stride))
    x, y = field.grid()
    z = field.heights_m()
    x, y, z = x[::stride, ::stride], y[::stride, ::stride], z[::stride, ::stride]
    rows, columns = z.shape

    # Built with array arithmetic rather than a double loop. At 96x96 the loop
    # form took 42 ms per rebuild, which is the whole frame budget when the GUI
    # regenerates terrain live on a slider.
    vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)

    corner = (np.arange(rows - 1)[:, None] * columns
              + np.arange(columns - 1)[None, :]).ravel()
    # Counter-clockwise seen from above, so the face normal is +z.
    #
    # The other winding is invisible rather than wrong-looking: MuJoCo builds
    # its own collision geometry from the elevation array and never reads this
    # mesh, so the physics was correct throughout while the viewer culled every
    # terrain triangle as a backface. The only symptom was ground that was not
    # there, and no check in the data path could have found it — the material
    # resolved, the buffers filled, the range was recorded, and the surface
    # faced the floor.
    lower = np.stack([corner, corner + 1, corner + columns], axis=1)
    upper = np.stack([corner + 1, corner + columns + 1,
                      corner + columns], axis=1)
    # Interleaved so the two triangles of a quad stay adjacent, which keeps the
    # vertex cache doing something useful when this is drawn.
    triangles = np.empty((lower.shape[0] * 2, 3), dtype=np.int64)
    triangles[0::2] = lower
    triangles[1::2] = upper

    # .tolist() converts in C. Building the same lists with a comprehension of
    # generator expressions cost more than generating the terrain did.
    return (vertices.tolist(), triangles.tolist())


def field_summary(field: Heightfield) -> dict[str, Any]:
    """What the terrain actually is, in numbers a reader can check."""

    heights = field.heights_m()
    x, y = field.grid()
    # Grade at each sample, which is the number that decides whether a machine
    # can stand on it at all — relief alone says nothing about steepness.
    spacing_x = 2.0 * field.radius_m / max(field.ncol - 1, 1)
    spacing_y = 2.0 * field.radius_m / max(field.nrow - 1, 1)
    gy, gx = np.gradient(heights, spacing_y, spacing_x)
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    return {
        "nrow": field.nrow, "ncol": field.ncol,
        "radius_m": field.radius_m,
        "sample_pitch_m": round(spacing_x, 4),
        "relief_m": round(float(heights.max() - heights.min()), 4),
        "floor_m": round(float(heights.min()), 4),
        "mean_slope_deg": round(float(slope_deg.mean()), 2),
        "max_slope_deg": round(float(slope_deg.max()), 2),
        # Fractal noise has detail at every scale, so the steepest slope a grid
        # can show is a property of the grid as much as of the terrain: the
        # same program measured 21 degrees at a 159 mm pitch and 37 degrees at
        # 39 mm. Comparing max slope between worlds is only meaningful at equal
        # pitch, and saying so here is cheaper than someone deriving a false
        # trend from a difficulty sweep that changed resolution.
        "slope_is_resolution_dependent": True,
        "layers": [layer.op for layer in field.layers],
        "surface": field.surface,
    }
