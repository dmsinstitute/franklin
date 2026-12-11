"""A small deterministic solid kernel: primitives, transforms, tessellation.

Parts are built by *composing* primitives rather than by boolean subtraction, so
there is no CSG engine here and none is needed. A 2020 extrusion is four corner
posts, four outer lips, four webs, and a central tube — which is what a 2020
extrusion physically is. Additive composition keeps the kernel exact, pure
Python, and fast enough to tessellate a whole assembly in milliseconds.

Everything is SI. Meshes are triangle soups suitable for STL export and for the
offline viewer. CadQuery remains available behind the existing adapter when a
B-rep and a STEP file are actually required; this module is for geometry that
has to be inspectable, hashable, and cheap.
"""

from __future__ import annotations

import hashlib
import math
import struct
from collections.abc import Iterable, Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_serializer

Vector3 = tuple[float, float, float]


def _rows(array: "np.ndarray") -> list[Vector3]:
    """An (n, 3) float array as a list of tuples, converted in C.

    ``[tuple(float(v) for v in row) for row in array]`` builds three Python
    floats and a generator per vertex. On a scene digest that walks every
    instance's proxy it was the second largest cost after deep copying, and
    ``tolist()`` does the same conversion inside numpy.
    """

    return [tuple(row) for row in array.tolist()]

#: ``mesh`` is the one kind that is not a primitive with parameters: it carries
#: its own triangles. It exists for sculpted printed parts, whose defining
#: surface cannot be composed out of boxes and cylinders. It is deliberately the
#: odd one out and several places in the codebase refuse it rather than
#: approximating — see ``Solid.is_faceted``.
ShapeKind = Literal["box", "cylinder", "tube", "cone", "wedge", "sphere", "mesh"]

#: Sample spacing when a recipe is rebuilt for VIEWING. Deliberately coarser
#: than the kernel's export default: a curve that is smooth to the eye at
#: 1.5 mm costs a fraction of the triangles it costs at 0.4 mm, and nothing
#: downstream of the viewport reads this mesh.
DISPLAY_TESSELLATION_M = 0.0015
#: Whether a primitive adds material or removes it from the primitives before it.
SolidOperation = Literal["add", "cut"]

#: ``segments=0`` means "choose from the chord tolerance below".
DEFAULT_SEGMENTS = 0

#: Maximum deviation between the tessellated surface and the true curve. At
#: 15 microns a facet edge is well below the 0.1 mm the rest of the tool works
#: to, so a curved part reads as curved rather than as a prism.
CHORD_TOLERANCE_M = 0.000015

#: Bounds on the resolved count: enough for a small bore, not unbounded for a
#: large diameter.
MINIMUM_SEGMENTS = 12
MAXIMUM_SEGMENTS = 96


def segments_for(radius_m: float, requested: int = 0) -> int:
    """Segments needed to hold a curve within ``CHORD_TOLERANCE_M``.

    A requested count is honoured verbatim, because some counts are semantic
    rather than cosmetic: a hex nut is exactly six sides and a pulley has
    exactly as many facets as it has teeth.
    """

    if requested and requested > 0:
        return max(3, int(requested))
    radius = abs(float(radius_m))
    if radius <= CHORD_TOLERANCE_M:
        return MINIMUM_SEGMENTS
    ratio = max(-1.0, min(1.0, 1.0 - CHORD_TOLERANCE_M / radius))
    angle = math.acos(ratio)
    if angle <= 1e-9:
        return MAXIMUM_SEGMENTS
    return max(MINIMUM_SEGMENTS,
               min(MAXIMUM_SEGMENTS, int(math.ceil(math.pi / angle))))


def rotation_matrix(euler_xyz_rad: Sequence[float]) -> np.ndarray:
    """Intrinsic X-then-Y-then-Z rotation matrix."""

    rx, ry, rz = (float(value) for value in euler_xyz_rad)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=float)
    return mz @ my @ mx


class Transform(BaseModel):
    """A rigid placement: rotate about the local origin, then translate."""

    model_config = ConfigDict(extra="forbid")

    position_m: Vector3 = (0.0, 0.0, 0.0)
    rotation_euler_xyz_rad: Vector3 = (0.0, 0.0, 0.0)

    @property
    def matrix(self) -> np.ndarray:
        result = np.eye(4)
        result[:3, :3] = rotation_matrix(self.rotation_euler_xyz_rad)
        result[:3, 3] = np.asarray(self.position_m, dtype=float)
        return result

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> Transform:
        rotation = np.asarray(matrix)[:3, :3]
        # Recover intrinsic XYZ Euler angles.
        sy = -rotation[2, 0]
        sy = max(-1.0, min(1.0, float(sy)))
        ry = math.asin(sy)
        if abs(sy) < 1.0 - 1e-9:
            rx = math.atan2(rotation[2, 1], rotation[2, 2])
            rz = math.atan2(rotation[1, 0], rotation[0, 0])
        else:  # gimbal lock
            rx = math.atan2(-rotation[1, 2], rotation[1, 1])
            rz = 0.0
        return cls(
            position_m=tuple(float(value) for value in np.asarray(matrix)[:3, 3]),
            rotation_euler_xyz_rad=(rx, ry, rz),
        )

    @classmethod
    def from_basis(
        cls,
        x_axis: Sequence[float],
        z_axis: Sequence[float],
        position: Sequence[float] = (0.0, 0.0, 0.0),
    ) -> Transform:
        """Build a frame from its local +X and +Z directions.

        Deriving Euler angles by hand for six face orientations is how axis
        conventions silently flip between one face and the next. Stating the
        axes directly makes the intent checkable.
        """

        z = np.asarray(z_axis, dtype=float)
        z = z / np.linalg.norm(z)
        x = np.asarray(x_axis, dtype=float)
        x = x - z * float(np.dot(x, z))
        norm = float(np.linalg.norm(x))
        if norm < 1e-12:
            raise ValueError("x_axis must not be parallel to z_axis")
        x = x / norm
        y = np.cross(z, x)
        matrix = np.eye(4)
        matrix[:3, 0] = x
        matrix[:3, 1] = y
        matrix[:3, 2] = z
        matrix[:3, 3] = np.asarray(position, dtype=float)
        return cls.from_matrix(matrix)

    def compose(self, other: Transform) -> Transform:
        """``self`` applied after ``other`` (i.e. self ∘ other)."""

        return Transform.from_matrix(self.matrix @ other.matrix)

    def apply(self, points: np.ndarray) -> np.ndarray:
        matrix = self.matrix
        homogeneous = np.hstack([points, np.ones((len(points), 1))])
        return (homogeneous @ matrix.T)[:, :3]


IDENTITY = Transform()


class Mesh(BaseModel):
    """A triangle soup in a single frame."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    vertices: list[Vector3] = Field(default_factory=list)
    triangles: list[tuple[int, int, int]] = Field(default_factory=list)
    #: Per-vertex surface normals. Analytic where the primitive has a smooth
    #: surface, so a tessellated cylinder shades as a cylinder rather than as a
    #: prism. Empty for meshes built before normals existed.
    normals: list[Vector3] = Field(default_factory=list)

    @property
    def triangle_count(self) -> int:
        return len(self.triangles)

    def as_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(self.vertices, dtype=float).reshape(-1, 3),
            np.asarray(self.triangles, dtype=int).reshape(-1, 3),
        )

    def transformed(self, transform: Transform) -> Mesh:
        if not self.vertices:
            return Mesh()
        points, faces = self.as_arrays()
        moved = transform.apply(points)
        rotated: list[Vector3] = []
        if self.normals:
            rotation = rotation_matrix(transform.rotation_euler_xyz_rad)
            spun = np.asarray(self.normals, dtype=float) @ rotation.T
            rotated = _rows(spun)
        return Mesh(
            vertices=_rows(moved),
            # The face table is untouched by a rigid transform, so the source
            # list is reused rather than rebuilt. It is the larger of the two
            # and rebuilding it was pure copying.
            triangles=list(self.triangles),
            normals=rotated,
        )

    def merged(self, other: Mesh) -> Mesh:
        # An empty mesh carries no normals, so merging into one must not be
        # read as "this side has no normals" and drop the other side's.
        if not self.vertices:
            return other.model_copy(deep=True)
        if not other.vertices:
            return self.model_copy(deep=True)
        offset = len(self.vertices)
        return Mesh(
            vertices=[*self.vertices, *other.vertices],
            triangles=[
                *self.triangles,
                *[
                    (a + offset, b + offset, c + offset)
                    for a, b, c in other.triangles
                ],
            ],
            normals=(
                [*self.normals, *other.normals]
                if self.normals and other.normals
                else []
            ),
        )

    def bounds(self) -> tuple[Vector3, Vector3]:
        if not self.vertices:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        points, _ = self.as_arrays()
        return (
            tuple(float(v) for v in points.min(axis=0)),
            tuple(float(v) for v in points.max(axis=0)),
        )

    def volume_m3(self) -> float:
        """Signed volume via the divergence theorem; absolute value returned."""

        if not self.triangles:
            return 0.0
        points, faces = self.as_arrays()
        a = points[faces[:, 0]]
        b = points[faces[:, 1]]
        c = points[faces[:, 2]]
        return float(abs(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0))

    def to_stl_binary(self, *, scale: float = 1.0) -> bytes:
        """Binary STL. ``scale`` maps mesh coordinates (default SI metres).

        Written whole-array rather than triangle by triangle. This is on the
        digest path — ``content_sha256`` hashes these exact bytes and
        ``scene_sha256`` hashes a whole assembly — so a per-triangle loop
        calling ``np.cross`` and ``np.linalg.norm`` 640,000 times was costing
        26 s per hash on a 28-instance quadcopter, while the same arithmetic
        vectorised takes about 30 ms.

        Byte-for-byte identical to the loop it replaces, which it has to be:
        every recorded scene hash in the repository is one of these digests.
        ``np.cross`` and the length are elementwise either way (checked over
        2.4M random triangles), and float64 to float32 conversion rounds the
        same in numpy as in ``struct.pack``.
        """

        points, faces = self.as_arrays()
        if scale != 1.0:
            points = points * float(scale)
        count = len(faces)
        payload = bytearray(b"\0" * 80)
        payload += struct.pack("<I", count)
        if count == 0:
            return bytes(payload)

        a = points[faces[:, 0]]
        b = points[faces[:, 1]]
        c = points[faces[:, 2]]
        normals = np.cross(b - a, c - a)
        # Sequential rather than np.linalg.norm(axis=1): same value, and it
        # cannot pick up a BLAS-dependent summation order on the digest path.
        lengths = np.sqrt(
            normals[:, 0] ** 2 + normals[:, 1] ** 2 + normals[:, 2] ** 2
        )
        # A degenerate triangle has no normal; the loop wrote zeros for it.
        usable = lengths > 1e-15
        normals = np.where(
            usable[:, None],
            normals / np.where(usable, lengths, 1.0)[:, None],
            0.0,
        )

        # 50 bytes per facet: normal, three vertices, then a zero attribute
        # word that never had a meaning and must still be there.
        record = np.empty((count, 12), dtype="<f4")
        record[:, 0:3] = normals
        record[:, 3:6] = a
        record[:, 6:9] = b
        record[:, 9:12] = c
        facets = np.zeros((count, 50), dtype=np.uint8)
        facets[:, :48] = record.view(np.uint8).reshape(count, 48)
        payload += facets.tobytes()
        return bytes(payload)

    def to_stl_ascii(self, *, name: str = "solid", scale: float = 1.0) -> str:
        """ASCII STL. ``scale`` maps mesh coordinates (default SI metres)."""

        safe = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in name)
        points, faces = self.as_arrays()
        if scale != 1.0:
            points = points * float(scale)
        lines = [f"solid {safe or 'solid'}"]
        for index in faces:
            a, b, c = points[index[0]], points[index[1]], points[index[2]]
            normal = np.cross(b - a, c - a)
            length = float(np.linalg.norm(normal))
            normal = normal / length if length > 1e-15 else np.zeros(3)
            lines.append(
                f"  facet normal {normal[0]:.6e} {normal[1]:.6e} {normal[2]:.6e}"
            )
            lines.append("    outer loop")
            for vertex in (a, b, c):
                lines.append(
                    f"      vertex {vertex[0]:.6e} {vertex[1]:.6e} {vertex[2]:.6e}"
                )
            lines.append("    endloop")
            lines.append("  endfacet")
        lines.append(f"endsolid {safe or 'solid'}")
        lines.append("")
        return "\n".join(lines)

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(self.to_stl_binary()).hexdigest()


class Solid(BaseModel):
    """One primitive with a placement, a colour, and a material.

    ``operation`` makes the primitive list constructive rather than purely
    additive: a ``cut`` primitive removes material from everything declared
    before it. That is what lets a bolt hole, a counterbore, or a lightening
    pocket exist in link geometry without a sketch-and-feature tree.

    A cut is honoured exactly where the geometry is real: in mass properties
    (the containment sampler tests it analytically) and in the B-rep display
    body built by :mod:`physical_agent.hardware.constructive`. It is *not*
    honoured by ``collision_mesh``, which stays a union of primitive surfaces —
    a triangle soup cannot represent a hole, and quietly leaving the hole out
    of the collision proxy keeps that proxy conservative (it claims more
    material than the part has) rather than optimistic.
    """

    model_config = ConfigDict(extra="forbid")

    shape: ShapeKind
    #: Interpretation depends on ``shape``:
    #: box/wedge -> size_m; cylinder/cone -> radius_m, height_m;
    #: tube -> radius_m, inner_radius_m, height_m; sphere -> radius_m.
    size_m: Vector3 | None = None
    radius_m: float | None = None
    inner_radius_m: float | None = None
    height_m: float | None = None
    top_radius_m: float | None = None
    #: ``mesh`` only: the triangles themselves, in the solid's local frame.
    #: Optional so every existing solid serialises exactly as it did before and
    #: no design digest moves for a field it does not use.
    faceted: Mesh | None = None
    segments: int = DEFAULT_SEGMENTS
    transform: Transform = Field(default_factory=Transform)
    color_hex: str = "#9AA5AF"
    material: str = "unspecified"
    #: ``add`` contributes material; ``cut`` removes it from everything
    #: declared before it in the same part.
    operation: SolidOperation = "add"
    #: Whether this solid is part of the physical envelope or only the visible
    #: surface. A cosmetic fairing is not a load path and not a contact surface,
    #: and putting a three-million-triangle skin into the collision model makes
    #: a simulation that ran in seconds take minutes while answering the same
    #: question. Visual-only solids are rendered and exported; the simulator
    #: sees the structure underneath them.
    collides: bool = True
    #: Whether this tube's BORE stays clear in the collision proxy.
    #:
    #: Default TRUE, and the default matters: a bearing exists to have a shaft
    #: through it, and filling its bore makes the shaft collide with the race
    #: it turns inside. Keeping the bore open costs twelve boxes per tube
    #: rather than one cylinder — on one legged machine that was 192 of 275
    #: geoms — so a STRUCTURAL tube with nothing passing through it should set
    #: this False and take the saving. That is a statement only the designer
    #: can make; the library guessing it broke every bearing in the suite.
    bore_clear: bool = True
    #: For a mesh solid built from an equation: the field definition and the
    #: sample spacing. Carrying it makes the solid self-describing — a saved
    #: document can drop the triangles and still rebuild them, which is the
    #: difference between a 0.3 MB file and a 140 MB one. Stripping `faceted`
    #: without this produced a solid that validated and then failed the moment
    #: anything asked it for geometry.
    recipe: dict[str, Any] | None = None
    resolution_m: float | None = None

    @property
    def subtractive(self) -> bool:
        return self.operation == "cut"

    @model_serializer(mode="wrap")
    def _serialise(self, handler: Any) -> dict[str, Any]:
        """Omit ``operation`` when it is ``add``, and ``faceted`` when absent.

        Design digests cover the whole assembly, including non-geometric
        evidence, so a new field with a default would otherwise change the hash
        of every design ever saved — including committed replay episodes whose
        geometry did not move by a nanometre. ``add`` is the absence of a
        constructive operation, and the absence of a thing should not be
        recorded as a change to it. A ``cut`` is a real fact and is always
        serialised.

        ``faceted`` is the same argument for sculpted geometry: only a ``mesh``
        solid has any, so every primitive ever written must keep serialising
        without the key.
        """

        payload = handler(self)
        if payload.get("operation") == "add":
            payload.pop("operation", None)
        if payload.get("faceted") is None:
            payload.pop("faceted", None)
        return payload

    @property
    def is_faceted(self) -> bool:
        """True when this solid is stored as triangles rather than parameters.

        Callers that need an analytic surface — the B-rep display body, the STEP
        writer, the mass-property containment sampler — must branch on this and
        say so, rather than falling through to a primitive case that would
        silently describe a different shape.
        """

        return self.shape == "mesh"

    def mesh(self) -> Mesh:
        if self.shape == "mesh":
            if self.faceted is None and (self.recipe or {}).get("op") == "kernel_loft":
                from .kernel_features import Section, loft_body

                # Display tessellation, not export tessellation. The kernel
                # default is 0.4 mm, which is why a 218 mm lofted link costs 53,000
                # triangles: correct for an STL, absurd for a viewport where the
                # part is 200 px tall. Export re-meshes at full resolution; this
                # path only has to look right.
                rebuilt, _ = loft_body(
                    sections=[Section(**s) for s in self.recipe["sections"]],
                    ruled=self.recipe.get("ruled", False),
                    fillet_m=self.recipe.get("fillet_m", 0.0),
                    shell_m=self.recipe.get("shell_m", 0.0),
                    axis=self.recipe.get("axis", "z"),
                    tessellation_m=DISPLAY_TESSELLATION_M)
                self.faceted = rebuilt
            elif self.faceted is None and self.recipe is not None:
                # Rebuild from the definition and keep the result, so a
                # document that stored parameters instead of triangles costs
                # one rebuild rather than one per query.
                from .implicit import from_recipe, mesh as mesh_field

                built = mesh_field(from_recipe(self.recipe),
                                   resolution_m=self.resolution_m or 0.002)
                self.faceted = Mesh(
                    vertices=[tuple(float(v) for v in row)
                              for row in built.vertices],
                    triangles=[tuple(int(i) for i in row)
                               for row in built.triangles])
            if self.faceted is None:
                raise ValueError(
                    "a mesh solid needs either faceted geometry or a recipe to "
                    "rebuild it from; this one has neither, so there is nothing "
                    "to draw or measure")
            return self.faceted.transformed(self.transform)
        builder = {
            "box": _box_mesh,
            "cylinder": _cylinder_mesh,
            "tube": _tube_mesh,
            "cone": _cone_mesh,
            "wedge": _wedge_mesh,
            "sphere": _sphere_mesh,
        }[self.shape]
        return builder(self).transformed(self.transform)


# ------------------------------------------------------------------ #
# Primitive tessellation
# ------------------------------------------------------------------ #


def _require(value: Any, name: str, shape: str) -> Any:
    if value is None:
        raise ValueError(f"{shape} requires {name}")
    return value


class _Builder:
    """Accumulates vertices with explicit normals, so surfaces shade correctly.

    Vertices are never shared between faces with different normals: a box gets
    four vertices per face and a cylinder keeps its side and cap rings separate.
    That costs a few more vertices and buys a cylinder that reads as round.
    """

    def __init__(self) -> None:
        self.vertices: list[Vector3] = []
        self.normals: list[Vector3] = []
        self.triangles: list[tuple[int, int, int]] = []

    def add(self, position: Sequence[float], normal: Sequence[float]) -> int:
        self.vertices.append(
            (float(position[0]), float(position[1]), float(position[2]))
        )
        self.normals.append(
            (float(normal[0]), float(normal[1]), float(normal[2]))
        )
        return len(self.vertices) - 1

    def triangle(self, a: int, b: int, c: int) -> None:
        self.triangles.append((a, b, c))

    def quad(self, a: int, b: int, c: int, d: int) -> None:
        self.triangles.append((a, b, c))
        self.triangles.append((a, c, d))

    def face(self, corners: Sequence[Sequence[float]],
             normal: Sequence[float]) -> None:
        indices = [self.add(point, normal) for point in corners]
        for offset in range(1, len(indices) - 1):
            self.triangle(indices[0], indices[offset], indices[offset + 1])

    def mesh(self) -> Mesh:
        return Mesh(
            vertices=self.vertices,
            normals=self.normals,
            triangles=self.triangles,
        )


def _box_mesh(solid: Solid) -> Mesh:
    size = _require(solid.size_m, "size_m", "box")
    hx, hy, hz = (float(value) / 2.0 for value in size)
    builder = _Builder()
    corners = {
        "-z": ([(-hx,-hy,-hz), (-hx,hy,-hz), (hx,hy,-hz), (hx,-hy,-hz)], (0,0,-1)),
        "+z": ([(-hx,-hy,hz), (hx,-hy,hz), (hx,hy,hz), (-hx,hy,hz)], (0,0,1)),
        "-y": ([(-hx,-hy,-hz), (hx,-hy,-hz), (hx,-hy,hz), (-hx,-hy,hz)], (0,-1,0)),
        "+x": ([(hx,-hy,-hz), (hx,hy,-hz), (hx,hy,hz), (hx,-hy,hz)], (1,0,0)),
        "+y": ([(hx,hy,-hz), (-hx,hy,-hz), (-hx,hy,hz), (hx,hy,hz)], (0,1,0)),
        "-x": ([(-hx,hy,-hz), (-hx,-hy,-hz), (-hx,-hy,hz), (-hx,hy,hz)], (-1,0,0)),
    }
    for face, normal in corners.values():
        builder.face(face, normal)
    return builder.mesh()


def _wedge_mesh(solid: Solid) -> Mesh:
    size = _require(solid.size_m, "size_m", "wedge")
    sx, sy, sz = (float(value) for value in size)
    hx, hy = sx / 2.0, sy / 2.0
    builder = _Builder()
    a, b = (-hx, -hy, 0.0), (hx, -hy, 0.0)
    c, d = (hx, hy, 0.0), (-hx, hy, 0.0)
    top_near, top_far = (-hx, -hy, sz), (-hx, hy, sz)

    builder.face([a, d, c, b], (0, 0, -1))
    builder.face([b, c, top_far, top_near], _normalise((sz, 0.0, sx)))
    builder.face([a, top_near, top_far, d], (-1, 0, 0))
    builder.face([a, b, top_near], (0, -1, 0))
    builder.face([d, top_far, c], (0, 1, 0))
    return builder.mesh()


def _normalise(vector: Sequence[float]) -> Vector3:
    length = math.sqrt(sum(float(v) * float(v) for v in vector)) or 1.0
    return (
        float(vector[0]) / length,
        float(vector[1]) / length,
        float(vector[2]) / length,
    )


def _cylinder_mesh(solid: Solid) -> Mesh:
    radius = float(_require(solid.radius_m, "radius_m", "cylinder"))
    height = float(_require(solid.height_m, "height_m", "cylinder"))
    return _revolved(radius, radius, height,
                     segments_for(radius, solid.segments))


def _cone_mesh(solid: Solid) -> Mesh:
    radius = float(_require(solid.radius_m, "radius_m", "cone"))
    height = float(_require(solid.height_m, "height_m", "cone"))
    top = float(solid.top_radius_m if solid.top_radius_m is not None else 0.0)
    return _revolved(radius, max(top, 1e-6), height,
                     segments_for(max(radius, top), solid.segments))


def _revolved(
    bottom_radius: float, top_radius: float, height: float, segments: int
) -> Mesh:
    """A cylinder or frustum with radial side normals and flat caps."""

    builder = _Builder()
    half = height / 2.0
    slant = _normalise((height, 0.0, bottom_radius - top_radius))

    side_lower, side_upper = [], []
    for index in range(segments + 1):
        angle = 2 * math.pi * (index % segments) / segments
        cos, sin = math.cos(angle), math.sin(angle)
        normal = (cos * slant[0], sin * slant[0], slant[2])
        side_lower.append(
            builder.add((bottom_radius*cos, bottom_radius*sin, -half), normal)
        )
        side_upper.append(
            builder.add((top_radius*cos, top_radius*sin, half), normal)
        )
    for index in range(segments):
        builder.quad(side_lower[index], side_lower[index+1],
                     side_upper[index+1], side_upper[index])

    for z, radius, normal, flip in (
        (-half, bottom_radius, (0.0, 0.0, -1.0), True),
        (half, top_radius, (0.0, 0.0, 1.0), False),
    ):
        centre = builder.add((0.0, 0.0, z), normal)
        ring = [
            builder.add(
                (radius*math.cos(2*math.pi*i/segments),
                 radius*math.sin(2*math.pi*i/segments), z),
                normal,
            )
            for i in range(segments)
        ]
        for index in range(segments):
            a, b = ring[index], ring[(index+1) % segments]
            builder.triangle(centre, b, a) if flip else builder.triangle(
                centre, a, b
            )
    return builder.mesh()


def _tube_mesh(solid: Solid) -> Mesh:
    radius = float(_require(solid.radius_m, "radius_m", "tube"))
    inner = float(_require(solid.inner_radius_m, "inner_radius_m", "tube"))
    height = float(_require(solid.height_m, "height_m", "tube"))
    if inner <= 0 or inner >= radius:
        raise ValueError("tube inner_radius_m must be positive and < radius_m")
    segments = segments_for(radius, solid.segments)
    builder = _Builder()
    half = height / 2.0

    outer_low, outer_high, inner_low, inner_high = [], [], [], []
    for index in range(segments + 1):
        angle = 2 * math.pi * (index % segments) / segments
        cos, sin = math.cos(angle), math.sin(angle)
        outward = (cos, sin, 0.0)
        inward = (-cos, -sin, 0.0)
        outer_low.append(builder.add((radius*cos, radius*sin, -half), outward))
        outer_high.append(builder.add((radius*cos, radius*sin, half), outward))
        inner_low.append(builder.add((inner*cos, inner*sin, -half), inward))
        inner_high.append(builder.add((inner*cos, inner*sin, half), inward))
    for index in range(segments):
        builder.quad(outer_low[index], outer_low[index+1],
                     outer_high[index+1], outer_high[index])
        builder.quad(inner_high[index], inner_high[index+1],
                     inner_low[index+1], inner_low[index])

    for z, normal, reverse in ((half, (0.0,0.0,1.0), False),
                               (-half, (0.0,0.0,-1.0), True)):
        ring_out, ring_in = [], []
        for index in range(segments + 1):
            angle = 2 * math.pi * (index % segments) / segments
            cos, sin = math.cos(angle), math.sin(angle)
            ring_out.append(builder.add((radius*cos, radius*sin, z), normal))
            ring_in.append(builder.add((inner*cos, inner*sin, z), normal))
        for index in range(segments):
            if reverse:
                builder.quad(ring_in[index], ring_in[index+1],
                             ring_out[index+1], ring_out[index])
            else:
                builder.quad(ring_out[index], ring_out[index+1],
                             ring_in[index+1], ring_in[index])
    return builder.mesh()


def _sphere_mesh(solid: Solid) -> Mesh:
    radius = float(_require(solid.radius_m, "radius_m", "sphere"))
    segments = segments_for(radius, solid.segments)
    rings = max(2, segments // 2)
    builder = _Builder()
    grid = []
    for ring in range(rings + 1):
        phi = math.pi * ring / rings
        row = []
        for index in range(segments + 1):
            theta = 2 * math.pi * (index % segments) / segments
            normal = (math.sin(phi)*math.cos(theta),
                      math.sin(phi)*math.sin(theta), math.cos(phi))
            row.append(builder.add(
                (radius*normal[0], radius*normal[1], radius*normal[2]), normal
            ))
        grid.append(row)
    for ring in range(rings):
        for index in range(segments):
            builder.quad(grid[ring][index], grid[ring][index+1],
                         grid[ring+1][index+1], grid[ring+1][index])
    return builder.mesh()


def combine(meshes: Iterable[Mesh]) -> Mesh:
    """Concatenate meshes into one, in order.

    One pass rather than a fold of :meth:`Mesh.merged`. Folding re-copied the
    whole accumulated soup on every step and deep-copied the first mesh into
    the empty accumulator, which made joining a 28-instance assembly quadratic
    in the vertices already merged: 4 million ``deepcopy`` calls for 320,000
    vertices. The result is the same soup in the same order — the digest
    depends on it, so it must be.

    Normals follow ``merged``: they survive only when *every* contributing mesh
    carries them, because a soup with normals for some triangles and not others
    cannot be indexed.
    """

    vertices: list[Vector3] = []
    triangles: list[tuple[int, int, int]] = []
    normals: list[Vector3] = []
    keep_normals = True
    for item in meshes:
        if not item.vertices:
            continue
        offset = len(vertices)
        vertices.extend(item.vertices)
        if offset:
            triangles.extend(
                (a + offset, b + offset, c + offset) for a, b, c in item.triangles
            )
        else:
            triangles.extend(item.triangles)
        if keep_normals and item.normals:
            normals.extend(item.normals)
        else:
            keep_normals = False
            normals = []
    return Mesh(vertices=vertices, triangles=triangles, normals=normals)


__all__ = [
    "CHORD_TOLERANCE_M",
    "DEFAULT_SEGMENTS",
    "segments_for",
    "IDENTITY",
    "Mesh",
    "ShapeKind",
    "Solid",
    "SolidOperation",
    "Transform",
    "Vector3",
    "combine",
    "rotation_matrix",
]
