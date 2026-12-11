"""Direct mesh sculpting for printed parts, recorded as a replayable tree.

Everything else in Franklin builds geometry constructively: a hole exists
because a cut removed material, and a fastener is on the schedule because a
bore was measured. That is the right model for a machined bracket and the wrong
one for a handle, a grip, a fairing or an ergonomic shell — shapes whose defining
quality is a surface someone judged by eye, and which are painful to reach
through pads and pockets.

This module is the other end of that trade, and it is deliberately confined to
the printed-part path. A sculpted body is a mesh. It has no ports, no bores and
no feature tree, so it cannot produce a drill schedule or a fastener schedule,
and it does not pretend to: :func:`sculpt_solid` marks the result so the rest of
the system can see what it is holding.

What it does keep is Franklin's actual requirement — that a design be replayable.
A :class:`SculptTree` is a base primitive plus an ordered list of operations, the
same way :mod:`physical_agent.hardware.features` is a set of sketches plus an
ordered list of features. The order *is* the model. Rebuilding is deterministic:
identical operations produce a bit-identical mesh and therefore an identical
digest, which is what lets a sculpted part sit inside a design episode. The baked
mesh is cached alongside the tree so loading a document does not have to replay
every stroke, and the cache is keyed on the tree's own hash so it cannot go
stale silently.

The brushes are the familiar set — draw, inflate, grab, smooth, flatten, pinch —
implemented as closed-form vertex displacements under a radial falloff. This is
not a voxel or multiresolution sculptor: there is no dynamic topology, so detail
finer than the current tessellation needs an explicit ``subdivide`` operation,
and a stroke cannot change the genus of the surface. Those are real limits and
they are stated rather than hidden.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Vector3 = tuple[float, float, float]

#: Brushes. ``draw`` and ``inflate`` differ only in the direction they push:
#: draw follows the surface normal at the point of contact so a stroke lays a
#: ridge along the surface, inflate follows each vertex's own normal so a region
#: swells outward. ``grab`` is the only brush that ignores normals entirely.
BrushKind = Literal["draw", "inflate", "grab", "smooth", "flatten", "pinch"]
OpKind = Literal["stroke", "subdivide"]
BaseKind = Literal["sphere", "box", "cylinder"]

#: Subdivision is quadrilateral in triangle count: each level multiplies faces
#: by four. Past six levels from a coarse base a laptop is moving millions of
#: vertices per stroke, which is not interactive, so the tree refuses.
MAXIMUM_SUBDIVISION_LEVEL = 6
MAXIMUM_VERTICES = 400_000


class SculptError(ValueError):
    """A sculpt operation that cannot be carried out as asked."""


# ------------------------------------------------------------------ #
# Mesh
# ------------------------------------------------------------------ #


class SculptMesh:
    """A closed triangle mesh under active deformation.

    Held as numpy arrays rather than the pydantic :class:`Mesh` because a stroke
    touches thousands of vertices and the round-trip through a validated model
    per stroke dominated everything else.
    """

    __slots__ = ("vertices", "triangles", "_normals", "_adjacency")

    def __init__(self, vertices: np.ndarray, triangles: np.ndarray) -> None:
        self.vertices = np.ascontiguousarray(vertices, dtype=np.float64)
        self.triangles = np.ascontiguousarray(triangles, dtype=np.int32)
        self._normals: np.ndarray | None = None
        self._adjacency: tuple[np.ndarray, np.ndarray] | None = None

    def copy(self) -> SculptMesh:
        return SculptMesh(self.vertices.copy(), self.triangles.copy())

    def touch(self) -> None:
        """Invalidate cached normals after moving vertices.

        Adjacency survives: a stroke moves vertices but never changes which
        vertex neighbours which, and rebuilding it per stroke was the single
        largest cost in an early version.
        """

        self._normals = None

    @property
    def vertex_count(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def triangle_count(self) -> int:
        return int(self.triangles.shape[0])

    def face_normals(self) -> np.ndarray:
        """Unnormalised face normals; the length is twice the triangle area."""

        v = self.vertices
        t = self.triangles
        return np.cross(v[t[:, 1]] - v[t[:, 0]], v[t[:, 2]] - v[t[:, 0]])

    def normals(self) -> np.ndarray:
        """Area-weighted vertex normals, unit length."""

        if self._normals is not None:
            return self._normals
        raw = self.face_normals()
        out = np.zeros_like(self.vertices)
        # Area weighting falls out of using the unnormalised face normal: a
        # large triangle should have more say in the vertex normal than a sliver.
        for column in range(3):
            np.add.at(out, self.triangles[:, column], raw)
        lengths = np.linalg.norm(out, axis=1, keepdims=True)
        self._normals = np.divide(out, np.maximum(lengths, 1e-18))
        return self._normals

    def adjacency(self) -> tuple[np.ndarray, np.ndarray]:
        """Neighbour lists as a flat CSR-style (offsets, indices) pair."""

        if self._adjacency is not None:
            return self._adjacency
        t = self.triangles
        edges = np.vstack([
            t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]],
            t[:, [1, 0]], t[:, [2, 1]], t[:, [0, 2]],
        ])
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        edges = edges[order]
        keep = np.ones(len(edges), dtype=bool)
        keep[1:] = np.any(edges[1:] != edges[:-1], axis=1)
        edges = edges[keep]
        counts = np.bincount(edges[:, 0], minlength=self.vertex_count)
        offsets = np.zeros(self.vertex_count + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        self._adjacency = (offsets, np.ascontiguousarray(edges[:, 1]))
        return self._adjacency

    def neighbour_average(self) -> np.ndarray:
        """Umbrella (uniform Laplacian) position for every vertex."""

        offsets, indices = self.adjacency()
        summed = np.zeros_like(self.vertices)
        owner = np.repeat(np.arange(self.vertex_count), np.diff(offsets))
        np.add.at(summed, owner, self.vertices[indices])
        counts = np.maximum(np.diff(offsets), 1).reshape(-1, 1)
        return summed / counts

    def bounds(self) -> tuple[Vector3, Vector3]:
        low = self.vertices.min(axis=0)
        high = self.vertices.max(axis=0)
        return (tuple(float(v) for v in low), tuple(float(v) for v in high))

    def volume_m3(self) -> float:
        """Exact enclosed volume by the divergence theorem.

        For a closed mesh this is not an estimate and not a sample: it is the
        signed sum of tetrahedra from the origin, which is why a sculpted part
        can report a *measured* mass where a voxel sampler would report an
        approximation with an error bar.
        """

        v = self.vertices
        t = self.triangles
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        return float(np.abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum()) / 6.0)

    def centroid(self) -> Vector3:
        """Centre of volume, again exactly rather than by sampling."""

        v = self.vertices
        t = self.triangles
        a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
        signed = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
        total = signed.sum()
        if abs(total) < 1e-18:
            return (0.0, 0.0, 0.0)
        centres = (a + b + c) / 4.0
        weighted = (centres * signed.reshape(-1, 1)).sum(axis=0) / total
        return tuple(float(value) for value in weighted)

    def digest(self) -> str:
        """Content hash of the geometry, quantised to a nanometre.

        Quantising is what makes the hash usable. Raw float64 bits would make
        the digest depend on the summation order inside numpy, so an identical
        replay on a different BLAS could produce a different hash for the same
        shape. A nanometre is four orders of magnitude below anything this tool
        claims to resolve.
        """

        quantised = np.round(self.vertices * 1e9).astype(np.int64)
        hasher = hashlib.sha256()
        hasher.update(quantised.tobytes())
        hasher.update(self.triangles.astype(np.int64).tobytes())
        return hasher.hexdigest()


# ------------------------------------------------------------------ #
# Base primitives
# ------------------------------------------------------------------ #


def _icosphere(radius_m: float, subdivisions: int) -> SculptMesh:
    """A geodesic sphere: an icosahedron with every triangle split in four.

    Preferred over a UV sphere because the triangles stay near-equilateral. A UV
    sphere's poles crowd hundreds of slivers into a point, and a brush passing
    over one moves a great many tiny triangles and almost no surface, which
    reads to the user as the brush mysteriously losing strength.
    """

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    raw = np.array([
        (-1, phi, 0), (1, phi, 0), (-1, -phi, 0), (1, -phi, 0),
        (0, -1, phi), (0, 1, phi), (0, -1, -phi), (0, 1, -phi),
        (phi, 0, -1), (phi, 0, 1), (-phi, 0, -1), (-phi, 0, 1),
    ], dtype=np.float64)
    faces = np.array([
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ], dtype=np.int32)
    mesh = SculptMesh(raw, faces)
    for _ in range(max(0, int(subdivisions))):
        mesh = subdivide(mesh)
    # Project onto the sphere after every level, or the result is a subdivided
    # icosahedron rather than a sphere.
    lengths = np.linalg.norm(mesh.vertices, axis=1, keepdims=True)
    mesh.vertices = mesh.vertices / np.maximum(lengths, 1e-18) * float(radius_m)
    mesh.touch()
    return mesh


def _box(size_m: Vector3, subdivisions: int) -> SculptMesh:
    half = np.asarray(size_m, dtype=np.float64) / 2.0
    corners = np.array([
        (-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
        (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
    ], dtype=np.float64) * half
    faces = np.array([
        (0, 2, 1), (0, 3, 2), (4, 5, 6), (4, 6, 7),
        (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5),
        (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7),
    ], dtype=np.int32)
    mesh = SculptMesh(corners, faces)
    for _ in range(max(0, int(subdivisions))):
        mesh = subdivide(mesh)
    return mesh


def _cylinder(radius_m: float, height_m: float, subdivisions: int) -> SculptMesh:
    segments = 24
    angles = np.arange(segments) * (2.0 * math.pi / segments)
    ring = np.stack([np.cos(angles) * radius_m, np.sin(angles) * radius_m], axis=1)
    half = float(height_m) / 2.0
    lower = np.column_stack([ring, np.full(segments, -half)])
    upper = np.column_stack([ring, np.full(segments, half)])
    centre_low = np.array([[0.0, 0.0, -half]])
    centre_high = np.array([[0.0, 0.0, half]])
    vertices = np.vstack([lower, upper, centre_low, centre_high])
    low_centre = 2 * segments
    high_centre = low_centre + 1
    faces: list[tuple[int, int, int]] = []
    for i in range(segments):
        j = (i + 1) % segments
        faces.append((i, j, segments + j))
        faces.append((i, segments + j, segments + i))
        faces.append((low_centre, j, i))
        faces.append((high_centre, segments + i, segments + j))
    mesh = SculptMesh(vertices, np.asarray(faces, dtype=np.int32))
    for _ in range(max(0, int(subdivisions))):
        mesh = subdivide(mesh)
    return mesh


def subdivide(mesh: SculptMesh) -> SculptMesh:
    """Split every triangle into four at its edge midpoints.

    Midpoints are shared between the two triangles that own the edge, keyed on
    the sorted vertex pair, so the result stays watertight. A non-shared version
    quadruples the vertex count and produces a mesh that looks identical and
    cracks apart the first time a brush touches it.
    """

    v = mesh.vertices
    t = mesh.triangles
    edges = np.vstack([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]])
    keys = np.sort(edges, axis=1)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    midpoints = (v[unique[:, 0]] + v[unique[:, 1]]) / 2.0
    offset = len(v)
    count = len(t)
    ab = inverse[:count] + offset
    bc = inverse[count:2 * count] + offset
    ca = inverse[2 * count:] + offset
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    faces = np.vstack([
        np.stack([a, ab, ca], axis=1),
        np.stack([b, bc, ab], axis=1),
        np.stack([c, ca, bc], axis=1),
        np.stack([ab, bc, ca], axis=1),
    ]).astype(np.int32)
    return SculptMesh(np.vstack([v, midpoints]), faces)


# ------------------------------------------------------------------ #
# Brushes
# ------------------------------------------------------------------ #


def _falloff(distance: np.ndarray, radius: float) -> np.ndarray:
    """Smooth radial weight, 1 at the centre and 0 with zero slope at the rim.

    ``(1 - x^2)^2`` rather than a cosine or a linear ramp: the zero derivative
    at the rim is what stops a stroke leaving a visible circular crease at the
    edge of the brush, which is the most common artefact of a naive falloff.
    """

    x = np.clip(distance / max(radius, 1e-12), 0.0, 1.0)
    return (1.0 - x * x) ** 2


def _mirror_points(point: np.ndarray, symmetry: tuple[bool, bool, bool]) -> list[np.ndarray]:
    """A stroke sample plus its reflections in the enabled symmetry planes."""

    points = [point]
    for axis, enabled in enumerate(symmetry):
        if not enabled:
            continue
        reflected = []
        for existing in points:
            mirror = existing.copy()
            mirror[axis] = -mirror[axis]
            reflected.append(mirror)
        points.extend(reflected)
    return points


def apply_stroke(
    mesh: SculptMesh,
    *,
    brush: BrushKind,
    samples: list[Vector3],
    radius_m: float,
    strength: float,
    direction: Vector3 | None = None,
    symmetry: tuple[bool, bool, bool] = (False, False, False),
) -> None:
    """Deform ``mesh`` in place along one stroke.

    Samples are applied in order, and each one is a separate displacement, so a
    slow stroke that reports many samples cuts deeper than a fast one over the
    same path. That is how a sculpting tool is expected to behave, and it is
    also why the sample list has to be stored verbatim for replay rather than
    resampled to a canonical spacing.
    """

    if radius_m <= 0:
        raise SculptError("brush radius must be positive")
    if not samples:
        return
    scale = float(strength) * float(radius_m)
    for sample in samples:
        centre = np.asarray(sample, dtype=np.float64)
        if centre.shape != (3,):
            raise SculptError("a stroke sample must be an (x, y, z) point")
        for point in _mirror_points(centre, symmetry):
            _apply_dab(mesh, brush, point, float(radius_m), scale, direction)
    mesh.touch()


def _apply_dab(
    mesh: SculptMesh,
    brush: BrushKind,
    point: np.ndarray,
    radius: float,
    scale: float,
    direction: Vector3 | None,
) -> None:
    delta = mesh.vertices - point
    distance = np.linalg.norm(delta, axis=1)
    hit = distance <= radius
    if not np.any(hit):
        return
    weight = _falloff(distance[hit], radius).reshape(-1, 1)
    index = np.nonzero(hit)[0]

    if brush == "grab":
        if direction is None:
            raise SculptError("the grab brush needs a direction")
        move = np.asarray(direction, dtype=np.float64).reshape(1, 3)
        mesh.vertices[index] += move * weight
        return

    if brush == "smooth":
        target = mesh.neighbour_average()[index]
        # Strength is a fraction of the way to the umbrella position, so a
        # smooth stroke converges instead of overshooting into a fold.
        blend = np.clip(weight * abs(scale) / max(radius, 1e-12), 0.0, 1.0)
        mesh.vertices[index] += (target - mesh.vertices[index]) * blend
        return

    if brush == "flatten":
        # Fit the affected patch to the plane through its own weighted centroid,
        # then move vertices onto it. Using the patch's own average normal
        # rather than the normal at the stroke centre keeps a flatten stroke
        # stable when it straddles an edge.
        normals = mesh.normals()[index]
        average = normals.mean(axis=0)
        length = float(np.linalg.norm(average))
        if length < 1e-12:
            return
        plane_normal = average / length
        centre_of_patch = (mesh.vertices[index] * weight).sum(axis=0) / max(
            float(weight.sum()), 1e-18
        )
        offset = ((mesh.vertices[index] - centre_of_patch) @ plane_normal).reshape(-1, 1)
        blend = np.clip(weight * abs(scale) / max(radius, 1e-12), 0.0, 1.0)
        mesh.vertices[index] -= plane_normal.reshape(1, 3) * offset * blend
        return

    if brush == "pinch":
        lateral = point.reshape(1, 3) - mesh.vertices[index]
        normals = mesh.normals()[index]
        # Remove the component along the normal so pinch slides vertices across
        # the surface rather than denting it.
        lateral -= normals * np.einsum("ij,ij->i", lateral, normals).reshape(-1, 1)
        mesh.vertices[index] += lateral * weight * (scale / max(radius, 1e-12))
        return

    if brush == "inflate":
        mesh.vertices[index] += mesh.normals()[index] * weight * scale
        return

    if brush == "draw":
        # One direction for the whole dab, taken from the surface under the
        # stroke centre: that is what makes draw lay a smooth ridge where
        # inflate would swell each vertex along its own normal and round off.
        nearest = index[int(np.argmin(distance[hit]))]
        push = mesh.normals()[nearest].reshape(1, 3)
        mesh.vertices[index] += push * weight * scale
        return

    raise SculptError(f"unknown brush {brush!r}")


# ------------------------------------------------------------------ #
# The tree
# ------------------------------------------------------------------ #


class SculptBase(BaseModel):
    """The primitive a sculpt starts from."""

    model_config = ConfigDict(extra="forbid")

    kind: BaseKind = "sphere"
    radius_m: float = Field(default=0.020, gt=0)
    height_m: float = Field(default=0.040, gt=0)
    size_m: Vector3 = (0.040, 0.040, 0.040)
    #: Starting subdivision level. Three gives ~1280 faces on a sphere, which is
    #: enough to feel continuous under a brush without being slow to load.
    subdivisions: int = Field(default=3, ge=0, le=MAXIMUM_SUBDIVISION_LEVEL)

    def build(self) -> SculptMesh:
        if self.kind == "sphere":
            return _icosphere(self.radius_m, self.subdivisions)
        if self.kind == "box":
            return _box(self.size_m, self.subdivisions)
        if self.kind == "cylinder":
            return _cylinder(self.radius_m, self.height_m, self.subdivisions)
        raise SculptError(f"unknown base primitive {self.kind!r}")


class SculptOp(BaseModel):
    """One recorded operation: a brush stroke, or a change of resolution."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: OpKind = "stroke"
    brush: BrushKind = "draw"
    #: World-space points along the stroke, in the order they were painted.
    samples: list[Vector3] = Field(default_factory=list)
    radius_m: float = Field(default=0.005, gt=0)
    #: Signed and dimensionless. Negative carves instead of building.
    strength: float = 0.5
    direction: Vector3 | None = None
    #: Mirror across the yz, xz and xy planes respectively.
    symmetry: tuple[bool, bool, bool] = (False, False, False)
    #: ``subdivide`` only.
    levels: int = Field(default=1, ge=1, le=MAXIMUM_SUBDIVISION_LEVEL)


class SculptTree(BaseModel):
    """A base primitive plus the ordered operations applied to it."""

    model_config = ConfigDict(extra="forbid")

    name: str = "sculpt"
    base: SculptBase = Field(default_factory=SculptBase)
    operations: list[SculptOp] = Field(default_factory=list)
    material: str = "PLA"
    color_hex: str = "#C8722F"

    def tree_sha256(self) -> str:
        """Hash of the recipe, not of the result.

        This is what the baked cache is keyed on: if the operations are
        unchanged the cached mesh is still the mesh they produce, and if any of
        them changes the cache is by definition stale.
        """

        payload = json.dumps(
            self.model_dump(mode="json", exclude={"name"}),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def build(self) -> SculptMesh:
        """Replay every operation in order."""

        mesh = self.base.build()
        for op in self.operations:
            if op.kind == "subdivide":
                for _ in range(op.levels):
                    if mesh.vertex_count * 4 > MAXIMUM_VERTICES:
                        raise SculptError(
                            f"subdivision would exceed {MAXIMUM_VERTICES} vertices; "
                            "sculpt the shape at this level or start from a "
                            "coarser base"
                        )
                    mesh = subdivide(mesh)
                continue
            apply_stroke(
                mesh,
                brush=op.brush,
                samples=op.samples,
                radius_m=op.radius_m,
                strength=op.strength,
                direction=op.direction,
                symmetry=op.symmetry,
            )
        return mesh


class BakedSculpt(BaseModel):
    """A built mesh stored next to the tree that produced it."""

    model_config = ConfigDict(extra="forbid")

    #: The ``tree_sha256`` this was baked from. A mismatch means rebuild.
    tree_sha256: str
    #: Digest of the geometry itself, for replay checks.
    mesh_sha256: str
    vertices: list[Vector3] = Field(default_factory=list)
    triangles: list[tuple[int, int, int]] = Field(default_factory=list)

    def as_mesh(self) -> SculptMesh:
        return SculptMesh(
            np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3),
            np.asarray(self.triangles, dtype=np.int32).reshape(-1, 3),
        )

    @classmethod
    def from_mesh(cls, tree: SculptTree, mesh: SculptMesh) -> BakedSculpt:
        return cls(
            tree_sha256=tree.tree_sha256(),
            mesh_sha256=mesh.digest(),
            vertices=[tuple(float(v) for v in row) for row in mesh.vertices],
            triangles=[tuple(int(i) for i in row) for row in mesh.triangles],
        )

    def matches(self, tree: SculptTree) -> bool:
        return self.tree_sha256 == tree.tree_sha256()


def build_cached(
    tree: SculptTree, baked: BakedSculpt | None
) -> tuple[SculptMesh, BakedSculpt, bool]:
    """Return the tree's mesh, reusing ``baked`` when it is still current.

    The third element reports whether a rebuild happened, so a caller can tell
    the difference between "loaded" and "replayed" rather than guessing.
    """

    if baked is not None and baked.matches(tree):
        return baked.as_mesh(), baked, False
    mesh = tree.build()
    return mesh, BakedSculpt.from_mesh(tree, mesh), True


# ------------------------------------------------------------------ #
# Measured process checks
# ------------------------------------------------------------------ #


def overhang_report(
    mesh: SculptMesh, *, build_direction: Vector3 = (0.0, 0.0, 1.0)
) -> dict[str, Any]:
    """Overhang angles measured from the mesh, not declared by a generator.

    This is the one printability figure a sculpted body can state better than a
    parametric one: every downward-facing triangle has an exact angle, so the
    worst overhang and the area needing support are measurements rather than a
    number the author typed in.

    The angle is from vertical: a vertical wall is 0 degrees, a flat ceiling is
    90. Area is reported alongside the maximum because one sliver at 89 degrees
    is a very different part from a broad flat roof at 60.
    """

    up = np.asarray(build_direction, dtype=np.float64)
    up = up / max(float(np.linalg.norm(up)), 1e-18)
    raw = mesh.face_normals()
    twice_area = np.linalg.norm(raw, axis=1)
    keep = twice_area > 1e-18
    if not np.any(keep):
        return {"evidence": "missing", "reason": "mesh has no non-degenerate faces"}
    normals = raw[keep] / twice_area[keep].reshape(-1, 1)
    areas = twice_area[keep] / 2.0
    downward = -(normals @ up)
    facing = downward > 0.0
    total_area = float(areas.sum())
    if not np.any(facing):
        return {
            "evidence": "measured",
            "maximum_overhang_deg": 0.0,
            "overhanging_area_m2": 0.0,
            "total_area_m2": round(total_area, 9),
        }
    angles = np.degrees(np.arcsin(np.clip(downward[facing], 0.0, 1.0)))
    return {
        "evidence": "measured",
        "maximum_overhang_deg": round(float(angles.max()), 3),
        "area_weighted_overhang_deg": round(
            float((angles * areas[facing]).sum() / max(areas[facing].sum(), 1e-18)), 3
        ),
        "overhanging_area_m2": round(float(areas[facing].sum()), 9),
        "total_area_m2": round(total_area, 9),
    }


# ------------------------------------------------------------------ #
# Storage on the assembly, and the part a tree becomes
# ------------------------------------------------------------------ #


def build_sculpt_part(
    tree: SculptTree, baked: BakedSculpt | None = None
) -> tuple[Any, BakedSculpt, bool]:
    """Turn a tree into a placeable part carrying one faceted solid.

    The part is categorised ``printed`` rather than ``custom`` on purpose: a
    custom part in this codebase means a feature tree, and a consumer that finds
    a ``custom`` part reasonably expects sketches, features and hole ports to be
    there to read. A sculpt has none of those.

    It carries no ports either, and that is not an omission to be fixed later.
    A port is a mating interface with a frame and an axis; nothing on a sculpted
    surface supplies one, so inventing a port would put a joint on a face that
    was never designed to locate anything.
    """

    from .catalogue import CatalogPart
    from .solids import Mesh, Solid

    mesh, fresh, rebuilt = build_cached(tree, baked)
    solid = Solid(
        shape="mesh",
        material=tree.material,
        color_hex=tree.color_hex,
        faceted=Mesh(
            vertices=[tuple(float(v) for v in row) for row in mesh.vertices],
            triangles=[tuple(int(i) for i in row) for row in mesh.triangles],
        ),
    )
    part = CatalogPart(
        id=tree.name,
        name=tree.name,
        category="printed",
        standard="sculpted mesh; no standard applies",
        material=tree.material,
        solids=[solid],
        parameters={
            "builder": "sculpt",
            "sculpt_tree_sha256": tree.tree_sha256(),
            "sculpt_mesh_sha256": fresh.mesh_sha256,
            "triangle_count": mesh.triangle_count,
            "geometry": "sculpted_mesh",
        },
    )
    return part, fresh, rebuilt


def get_sculpts(assembly: Any) -> list[SculptTree]:
    """Sculpt trees stored with the assembly, so they survive save and load."""

    return [
        SculptTree.model_validate(item)
        for item in assembly.parameter_records.get("sculpts", [])
    ]


def set_sculpts(assembly: Any, trees: list[SculptTree]) -> None:
    assembly.parameter_records["sculpts"] = [
        item.model_dump(mode="json") for item in trees
    ]


def get_sculpt_bakes(assembly: Any) -> dict[str, BakedSculpt]:
    """Cached meshes, keyed by tree name.

    Stored beside the trees rather than inside them because a bake is derived
    data: it is large, it is reproducible, and a document that loses it is still
    a complete document — it just has to replay the strokes once.
    """

    raw = assembly.parameter_records.get("sculpt_bakes", {})
    out: dict[str, BakedSculpt] = {}
    for name, payload in raw.items():
        try:
            out[name] = BakedSculpt.model_validate(payload)
        except Exception:
            # A malformed cache entry is a cache miss, never an error: the tree
            # is the source of truth and can always rebuild it.
            continue
    return out


def set_sculpt_bake(assembly: Any, name: str, baked: BakedSculpt) -> None:
    store = dict(assembly.parameter_records.get("sculpt_bakes", {}))
    store[name] = baked.model_dump(mode="json")
    assembly.parameter_records["sculpt_bakes"] = store


def save_sculpt(assembly: Any, tree: SculptTree, baked: BakedSculpt | None = None) -> None:
    existing = [item for item in get_sculpts(assembly) if item.name != tree.name]
    set_sculpts(assembly, [*existing, tree])
    if baked is not None:
        set_sculpt_bake(assembly, tree.name, baked)


def rebuild_sculpts(assembly: Any) -> dict[str, Any]:
    """Replay every stored tree and refresh the instances placed from it.

    The mirror of :func:`physical_agent.hardware.features.rebuild_part_designs`,
    and it exists for the same reason: a stored recipe that is never re-run is
    not parametric, it is just a comment next to a mesh.
    """

    trees = {item.name: item for item in get_sculpts(assembly)}
    bakes = get_sculpt_bakes(assembly)
    outcome: dict[str, Any] = {"rebuilt": [], "reused": [], "failed": [], "instances": []}

    for name in sorted(trees):
        tree = trees[name]
        try:
            part, baked, was_rebuilt = build_sculpt_part(tree, bakes.get(name))
        except SculptError as exc:
            outcome["failed"].append({"sculpt": name, "failure": str(exc)})
            continue
        set_sculpt_bake(assembly, name, baked)
        (outcome["rebuilt"] if was_rebuilt else outcome["reused"]).append(
            {"sculpt": name, "triangles": part.solids[0].mesh().triangle_count}
        )
        for instance in assembly.instances:
            if instance.part.parameters.get("sculpt_tree_sha256") is None:
                continue
            if instance.part.id != name:
                continue
            instance.part = part
            outcome["instances"].append(instance.instance_id)
    return outcome


def check_sculpt_printability(
    mesh: SculptMesh,
    profile: Any,
    *,
    build_direction: Vector3 = (0.0, 0.0, 1.0),
    probes: int = 512,
) -> list[Any]:
    """Printability checks for a sculpted body, taken from the geometry.

    The parametric generators in :mod:`physical_agent.hardware.printed` pass
    their own wall thickness and overhang angle into ``check_printability`` —
    the author states them and the check compares the statement to the profile.
    That is honest for a shape whose author knows its wall by construction, and
    it is unavailable here: nobody knows the wall thickness of a sculpt.

    So these are taken from the mesh instead. That makes them stronger evidence
    on overhang, where every triangle has an exact angle, and weaker on wall
    thickness, where a bounded set of rays can miss a thin spot it did not
    happen to hit. Each check says which it is rather than presenting both as
    the same kind of fact.
    """

    from .printed import PrintCheck  # local: printed imports nothing from here

    low, high = mesh.bounds()
    size = tuple(hi - lo for lo, hi in zip(low, high, strict=True))
    fits = all(
        dimension <= limit
        for dimension, limit in zip(size, profile.build_volume_m, strict=True)
    )
    overhang = overhang_report(mesh, build_direction=build_direction)
    thickness = thickness_report(mesh, probes=probes)

    checks = [
        PrintCheck(
            name="fits_build_volume",
            passed=fits,
            measured={"size_m": [round(value, 4) for value in size],
                      "evidence": "measured"},
            limit={"build_volume_m": list(profile.build_volume_m)},
            detail="the part must fit the machine in its printed orientation",
        )
    ]

    if overhang.get("evidence") == "measured":
        worst = float(overhang["maximum_overhang_deg"])
        checks.append(
            PrintCheck(
                name="overhang_angle",
                passed=worst <= profile.maximum_overhang_deg,
                measured=overhang,
                limit={"maximum_overhang_deg": profile.maximum_overhang_deg},
                detail=(
                    "measured per triangle against the build direction; the "
                    "overhanging area matters as much as the worst angle, "
                    "because one sliver and a broad flat roof are different parts"
                ),
            )
        )

    if thickness.get("evidence") == "sampled":
        thinnest = float(thickness["minimum_thickness_m"])
        checks.append(
            PrintCheck(
                name="wall_thickness",
                passed=thinnest >= profile.minimum_wall_m,
                measured=thickness,
                limit={"minimum_wall_m": profile.minimum_wall_m},
                detail=(
                    "sampled by inward ray probe, not a full thickness field: "
                    "a thin wall no probe happened to cross is not reported"
                ),
            )
        )
        checks.append(
            PrintCheck(
                name="wall_is_nozzle_multiple",
                passed=thinnest >= 2 * profile.nozzle_diameter_m,
                measured={"minimum_thickness_m": thinnest,
                          "evidence": "sampled"},
                limit={"two_perimeters_m": 2 * profile.nozzle_diameter_m},
                detail="a load-bearing wall needs at least two perimeters",
            )
        )
    else:
        checks.append(
            PrintCheck(
                name="wall_thickness",
                passed=False,
                measured=thickness,
                limit={"minimum_wall_m": profile.minimum_wall_m},
                detail=(
                    "no probe found an opposite wall, so thickness is unknown "
                    "rather than adequate"
                ),
            )
        )
    return checks


def thickness_report(
    mesh: SculptMesh, *, probes: int = 512, seed: int = 0
) -> dict[str, Any]:
    """Sampled wall thickness by casting each probe inward along its normal.

    Honestly ``sampled``, not ``measured``: this fires a bounded number of rays
    from a deterministic subset of vertices, so it finds a thin wall it happens
    to hit and can miss one it does not. A full medial-axis thickness would be
    the real answer and is not what this is.
    """

    count = mesh.vertex_count
    if count == 0 or mesh.triangle_count == 0:
        return {"evidence": "missing", "reason": "empty mesh"}
    # A fixed stride rather than a random sample, so the probe set is a pure
    # function of the mesh and the report replays identically.
    stride = max(1, count // max(1, probes))
    index = np.arange(0, count, stride)[:probes]
    origins = mesh.vertices[index]
    directions = -mesh.normals()[index]

    v = mesh.vertices
    t = mesh.triangles
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    edge1, edge2 = b - a, c - a

    # Move the origin off the surface it starts on, or every ray immediately
    # reports a hit distance of zero against its own triangle.
    epsilon = float(np.linalg.norm(mesh.vertices.max(axis=0) - mesh.vertices.min(axis=0))) * 1e-6
    hits: list[float] = []
    for origin, direction in zip(origins, directions, strict=True):
        start = origin + direction * epsilon
        pvec = np.cross(direction, edge2)
        det = np.einsum("ij,ij->i", edge1, pvec)
        parallel = np.abs(det) < 1e-18
        safe = np.where(parallel, 1.0, det)
        tvec = start - a
        u = np.einsum("ij,ij->i", tvec, pvec) / safe
        qvec = np.cross(tvec, edge1)
        w = np.einsum("j,ij->i", direction, qvec) / safe
        distance = np.einsum("ij,ij->i", edge2, qvec) / safe
        ok = (~parallel) & (u >= 0.0) & (w >= 0.0) & (u + w <= 1.0) & (distance > epsilon)
        if np.any(ok):
            hits.append(float(distance[ok].min()))
    if not hits:
        return {"evidence": "missing", "reason": "no probe found an opposite wall"}
    values = np.asarray(hits)
    return {
        "evidence": "sampled",
        "probes": int(len(index)),
        "hits": int(len(hits)),
        "minimum_thickness_m": round(float(values.min()), 6),
        "median_thickness_m": round(float(np.median(values)), 6),
    }
