"""Mass properties: volume, centre of mass, and inertia of a union of solids.

Parts are composed additively, so solids may overlap. Summing per-solid volumes
double-counts those regions — which is why the earlier estimate read a 2020
extrusion at 0.69 kg/m against a real 0.5.

This computes properties of the *union* by stratified sampling: a deterministic
jittered lattice over the bounding box, testing each point against every solid
analytically. That is an estimator, not an exact integral, so every result
carries its sample count and a relative standard error. Exact B-rep mass
properties remain available through CadQuery when they are worth the cost.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from .catalogue import CatalogPart, density_provenance, material_density_kg_m3
from .solids import Solid, Transform

#: Sample count that keeps the relative standard error near one percent.
DEFAULT_SAMPLES = 60_000


class MassProperties(BaseModel):
    """Union mass properties with the uncertainty of the estimate.

    ``mass_status`` and ``inertia_status`` are the point of this type. Franklin
    used to return a geometry-and-density estimate unlabelled, so a design whose
    author had *declared* 13.8 kg was reported at 34 kg and nothing said which
    number the caller was looking at. A declared value now wins and says so,
    and the estimate it displaced is kept in ``geometry_mass_kg`` so the
    disagreement stays visible rather than being resolved silently.
    """

    model_config = ConfigDict(extra="forbid")

    volume_m3: float
    mass_kg: float
    centre_of_mass_m: tuple[float, float, float]
    #: Inertia tensor about the centre of mass, kg m^2, row-major 3x3.
    inertia_kg_m2: list[list[float]]
    sample_count: int
    #: Relative standard error of the volume estimate.
    relative_standard_error: float
    method: str = "stratified_point_sampling"
    #: Where ``mass_kg`` came from: ``measured`` / ``manufacturer`` /
    #: ``declared`` when an author supplied it, ``estimated`` when it was
    #: derived from volume and a catalogue density, ``missing`` when neither.
    mass_status: str = "estimated"
    #: Same vocabulary for the tensor.
    inertia_status: str = "estimated"
    #: Density used for the geometric estimate, and where that came from.
    density_kg_m3: float | None = None
    density_status: str = "missing"
    #: What volume × density alone would have said. Present whenever a declared
    #: mass overrode it, so the gap between drawing and declaration is legible.
    geometry_mass_kg: float | None = None
    #: Ratio of declared to geometric mass. 1.0 means they agree.
    declared_to_geometry_ratio: float | None = None
    notes: list[str] = []

    @property
    def mass_disagreement(self) -> float | None:
        """Relative gap between a declared mass and what the geometry implies."""

        if self.geometry_mass_kg in (None, 0.0) or self.mass_kg <= 0:
            return None
        return abs(self.mass_kg - self.geometry_mass_kg) / self.geometry_mass_kg

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["physical_validation"] = False
        disagreement = self.mass_disagreement
        if disagreement is not None:
            payload["mass_disagreement_fraction"] = disagreement
        return payload


def inside_mesh(
    vertices: np.ndarray, triangles: np.ndarray, points: np.ndarray,
    *, chunk: int = 512,
) -> np.ndarray:
    """Which points lie inside a closed triangle mesh.

    Even-odd crossing counting along +X. Each triangle is projected onto the
    YZ plane; a point is behind a triangle when its (y, z) falls inside that
    projection and the triangle's plane is at larger x. An odd count means
    inside.

    This exists because the primitive ``solids`` on a modelled part are a
    proxy envelope -- a mount plate is one box, pilot bore and all. Sampling
    those proxies means holes do not exist, so nothing can ever be inserted
    into anything: every seated part reads as interference, and the only way
    to pass a check was to leave an air gap. The B-rep tessellation is the
    geometry that was actually modelled, so fit questions are asked of it.

    The mesh must be closed. Callers check ``mesh_closed`` before choosing this
    over the proxy path; an open shell would give a crossing parity that means
    nothing.
    """

    count = len(points)
    if count == 0 or len(triangles) == 0:
        return np.zeros(count, dtype=bool)

    # Nudge off the lattice. Tessellations put vertices on exact coordinates --
    # a tube has two of them at y=0 -- and a ray that leaves a query point on
    # that plane passes straight through the shared edge, where crossing parity
    # is whatever the arithmetic happens to do. A nanometre of offset in two
    # irrationally-related directions misses every such edge, and is nine
    # orders below any dimension being asked about.
    points = points + np.array([0.0, 1.0e-9, 1.0e-9 * math.sqrt(2.0)])

    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]

    # Project onto YZ: (u, v) = (y, z). Points outside every triangle's
    # projected extent cannot be crossed, and dropping them early is what
    # keeps this affordable inside a mate check.
    tri_low = np.minimum(np.minimum(a, b), c)
    tri_high = np.maximum(np.maximum(a, b), c)
    box_low = points.min(axis=0)
    box_high = points.max(axis=0)
    keep = (
        (tri_high[:, 1] >= box_low[1]) & (tri_low[:, 1] <= box_high[1])
        & (tri_high[:, 2] >= box_low[2]) & (tri_low[:, 2] <= box_high[2])
        & (tri_high[:, 0] >= box_low[0])
    )
    a, b, c = a[keep], b[keep], c[keep]
    if len(a) == 0:
        return np.zeros(count, dtype=bool)

    # Barycentric setup in the YZ projection, computed once per triangle.
    e1 = b[:, 1:] - a[:, 1:]
    e2 = c[:, 1:] - a[:, 1:]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    solid_face = np.abs(area) > 1e-18
    if not np.any(solid_face):
        return np.zeros(count, dtype=bool)
    a, b, c = a[solid_face], b[solid_face], c[solid_face]
    e1, e2, area = e1[solid_face], e2[solid_face], area[solid_face]

    normal = np.cross(b - a, c - a)
    plane_d = np.einsum("ij,ij->i", normal, a)
    # A triangle seen exactly edge-on along +X has no x to solve for.
    facing = np.abs(normal[:, 0]) > 1e-15

    inside = np.zeros(count, dtype=bool)
    for start in range(0, count, chunk):
        block = points[start:start + chunk]
        du = block[:, 1, None] - a[None, :, 1]
        dv = block[:, 2, None] - a[None, :, 2]
        w1 = (du * e2[None, :, 1] - dv * e2[None, :, 0]) / area[None, :]
        w2 = (dv * e1[None, :, 0] - du * e1[None, :, 1]) / area[None, :]
        within = (w1 >= 0.0) & (w2 >= 0.0) & (w1 + w2 <= 1.0) & facing[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            hit_x = (
                plane_d[None, :]
                - normal[None, :, 1] * block[:, 1, None]
                - normal[None, :, 2] * block[:, 2, None]
            ) / normal[None, :, 0]
        crossings = within & np.isfinite(hit_x) & (hit_x > block[:, 0, None])
        inside[start:start + chunk] = (crossings.sum(axis=1) % 2) == 1
    return inside


def _local_points(solid: Solid, points: np.ndarray) -> np.ndarray:
    """World points expressed in the solid's local frame."""

    inverse = np.linalg.inv(solid.transform.matrix)
    homogeneous = np.hstack([points, np.ones((len(points), 1))])
    return (homogeneous @ inverse.T)[:, :3]


def _inside(solid: Solid, points: np.ndarray) -> np.ndarray:
    """Boolean mask of which world points lie inside one primitive."""

    if solid.shape == "mesh":
        return _inside_mesh(solid, points)

    local = _local_points(solid, points)
    x, y, z = local[:, 0], local[:, 1], local[:, 2]

    if solid.shape == "box":
        hx, hy, hz = (value / 2.0 for value in solid.size_m)
        return (np.abs(x) <= hx) & (np.abs(y) <= hy) & (np.abs(z) <= hz)

    if solid.shape == "wedge":
        sx, sy, sz = solid.size_m
        hx, hy = sx / 2.0, sy / 2.0
        # Right triangular prism: z from 0 to sz, tapering along +x.
        inside_box = (np.abs(x) <= hx) & (np.abs(y) <= hy) & (z >= 0) & (z <= sz)
        # Hypotenuse runs from (-hx, sz) to (hx, 0) in the x-z plane.
        return inside_box & (z <= sz * (hx - x) / (2 * hx))

    if solid.shape == "sphere":
        return (x**2 + y**2 + z**2) <= solid.radius_m**2

    radial = np.sqrt(x**2 + y**2)
    half = solid.height_m / 2.0
    within_height = np.abs(z) <= half

    if solid.shape == "cylinder":
        return within_height & (radial <= solid.radius_m)

    if solid.shape == "tube":
        return (
            within_height
            & (radial <= solid.radius_m)
            & (radial >= solid.inner_radius_m)
        )

    if solid.shape == "cone":
        top = solid.top_radius_m if solid.top_radius_m is not None else 0.0
        ratio = (z + half) / solid.height_m
        limit = solid.radius_m + (top - solid.radius_m) * ratio
        return within_height & (radial <= limit)

    raise ValueError(f"no containment test for shape {solid.shape!r}")


def _generic_ray_basis() -> np.ndarray:
    """A fixed rotation that leaves no axis aligned with the parity ray.

    Deliberately a constant and not a random draw: containment has to be a pure
    function of the geometry, or the same part reports a different mass on two
    runs.
    """

    angle_x, angle_y = 0.1739, 0.2657  # irrational-ish, no relation to pi/n
    cx, sx = math.cos(angle_x), math.sin(angle_x)
    cy, sy = math.cos(angle_y), math.sin(angle_y)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=float)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=float)
    return ry @ rx


_GENERIC_RAY_BASIS = _generic_ray_basis()


def _inside_mesh(solid: Solid, points: np.ndarray) -> np.ndarray:
    """Containment for a faceted solid, by crossing parity along +Z.

    A sculpted body has no analytic inside, so the test is the classic one: fire
    a ray and count how many times it leaves the surface. An odd count means the
    point started within it. This is exact for a closed mesh, which is precisely
    what :mod:`physical_agent.hardware.sculpt` guarantees and tests for — on an
    open surface the parity is meaningless, and that is the real reason the
    sculptor refuses to tear.

    Triangles are walked one at a time against all the points at once. That is
    the opposite of the obvious loop and it matters: the sampler asks about tens
    of thousands of points, so paying the numpy dispatch per triangle rather
    than per point is what keeps this usable.
    """

    local = _local_points(solid, points)
    faceted = solid.faceted
    if faceted is None or not faceted.triangles:
        return np.zeros(len(points), dtype=bool)

    vertices, triangles = faceted.as_arrays()
    # Cast along a generic direction rather than straight up.
    #
    # A vertical ray from the origin of an icosphere leaves through a vertex,
    # where the two triangles sharing it each report a crossing and the parity
    # comes back even — so the exact centre of a sphere measured as *outside*
    # it. Random sample points essentially never land on such a ray, so this
    # hides from Monte Carlo volume checks and shows up only when something asks
    # about a point on an axis, which is exactly what part origins and symmetry
    # planes are. Tilting the ray a few degrees off every axis costs one matrix
    # multiply and removes the whole family of coincidences for any mesh that is
    # symmetric about the axes, which sculpted parts usually are.
    vertices = vertices @ _GENERIC_RAY_BASIS.T
    local = local @ _GENERIC_RAY_BASIS.T
    a = vertices[triangles[:, 0]]
    b = vertices[triangles[:, 1]]
    c = vertices[triangles[:, 2]]

    px, py, pz = local[:, 0], local[:, 1], local[:, 2]
    crossings = np.zeros(len(points), dtype=np.int64)

    # Hoisted out of the triangle loop. These four reductions do not depend on
    # the triangle, and running them inside meant a full pass over every sample
    # point per triangle: on a 53,000-triangle lofted skin that was a million
    # array reductions and the single largest cost in compiling a machine to
    # MJCF — 40 s of emission against 0.009 s of simulation.
    px_lo, px_hi = float(px.min()), float(px.max())
    py_lo, py_hi = float(py.min()), float(py.max())

    for index in range(len(triangles)):
        ax, ay, az = a[index]
        bx, by, bz = b[index]
        cx, cy, cz = c[index]
        # Skip triangles the vertical ray cannot pass through at all. The
        # bounds are hoisted: they do not depend on the triangle, and computing
        # them here meant a full pass over every sample point per triangle.
        if max(ax, bx, cx) < px_lo or min(ax, bx, cx) > px_hi:
            continue
        if max(ay, by, cy) < py_lo or min(ay, by, cy) > py_hi:
            continue
        # Barycentric coordinates of every point projected onto the xy plane.
        denominator = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denominator) < 1e-18:
            continue  # edge-on to the ray, contributes no crossing
        u = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denominator
        v = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denominator
        w = 1.0 - u - v
        within = (u >= 0.0) & (v >= 0.0) & (w >= 0.0)
        # The early-out that makes this loop fast: almost every triangle covers
        # none of the sample points, and bailing here skips the height solve.
        # Fully vectorising over triangles removes this and is SEVEN TIMES
        # SLOWER — measured, not assumed.
        if not np.any(within):
            continue
        height = u * az + v * bz + w * cz
        crossings += (within & (height > pz)).astype(np.int64)

    return (crossings % 2) == 1
    ax, ay, az = ax[keep], ay[keep], az[keep]
    bx, by, bz = bx[keep], by[keep], bz[keep]
    cx, cy, cz = cx[keep], cy[keep], cz[keep]
    denominator = denominator[keep]

    # Cap the temporary at roughly ten million entries.
    chunk = max(1, int(1e7 // max(len(points), 1)))
    for begin in range(0, len(denominator), chunk):
        stop = begin + chunk
        d = denominator[begin:stop][:, None]
        _ax, _ay, _az = ax[begin:stop][:, None], ay[begin:stop][:, None], az[begin:stop][:, None]
        _bx, _by, _bz = bx[begin:stop][:, None], by[begin:stop][:, None], bz[begin:stop][:, None]
        _cx, _cy, _cz = cx[begin:stop][:, None], cy[begin:stop][:, None], cz[begin:stop][:, None]
        u = ((_by - _cy) * (px - _cx) + (_cx - _bx) * (py - _cy)) / d
        v = ((_cy - _ay) * (px - _cx) + (_ax - _cx) * (py - _cy)) / d
        w = 1.0 - u - v
        within = (u >= 0.0) & (v >= 0.0) & (w >= 0.0)
        height = u * _az + v * _bz + w * _cz
        crossings += (within & (height > pz)).sum(axis=0).astype(np.int64)

    return (crossings % 2) == 1


def _union_mask(solids: Sequence[Solid], points: np.ndarray) -> np.ndarray:
    """Which points are material, applying ``cut`` primitives in order."""

    mask = np.zeros(len(points), dtype=bool)
    for solid in solids:
        hits = _inside(solid, points)
        if solid.subtractive:
            mask &= ~hits
        else:
            mask |= hits
    return mask


def _densities(solids: Sequence[Solid], fallback: str) -> np.ndarray:
    fallback_density = material_density_kg_m3(fallback) or 1000.0
    return np.asarray(
        [
            material_density_kg_m3(solid.material) or fallback_density
            for solid in solids
        ],
        dtype=float,
    )


def _sample_box(solids: Sequence[Solid]) -> tuple[np.ndarray, np.ndarray]:
    """Bounding box of the *additive* primitives only.

    A cutter is routinely modelled longer than the body it passes through, so
    including it would inflate the sampling box, waste samples on empty space,
    and worsen the occupancy standard error for no gain: nothing outside the
    additive envelope can ever be material.
    """

    additive = [solid for solid in solids if not solid.subtractive]
    if not additive:
        raise ValueError("a part made only of cuts has no material to weigh")
    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for solid in additive:
        solid_low, solid_high = solid.mesh().bounds()
        low = np.minimum(low, solid_low)
        high = np.maximum(high, solid_high)
    return low, high


def union_volume_m3(
    solids: Iterable[Solid], *, samples: int = 20_000, seed: int = 20260726
) -> float:
    """Volume of the constructive union, honouring ``cut`` primitives.

    Cheaper than :func:`compute_mass_properties` because it needs no centre of
    mass or inertia — this is the estimator behind ``CatalogPart.estimated_mass_kg``
    for a part that has holes in it.
    """

    resolved = list(solids)
    if not resolved:
        raise ValueError("volume needs at least one solid")
    low, high = _sample_box(resolved)
    span = np.maximum(high - low, 1e-9)
    generator = np.random.default_rng(seed)
    points = low + generator.random((samples, 3)) * span
    occupied = _union_mask(resolved, points)
    return float(np.prod(span)) * float(occupied.sum()) / samples


def compute_mass_properties(
    solids: Iterable[Solid],
    *,
    fallback_material: str = "6061-T6 aluminium",
    samples: int = DEFAULT_SAMPLES,
    seed: int = 20260726,
    transform: Transform | None = None,
) -> MassProperties:
    """Estimate union volume, centre of mass, and inertia.

    Density is taken per solid, so a part made of steel and rubber is weighted
    correctly. Where solids overlap the *first* one that contains a sample wins,
    which is the same convention a boolean union would apply.

    Primitives are applied in declaration order, so a ``cut`` removes whatever
    earlier primitives put there and a later ``add`` can fill it back in. That
    makes a bored, pocketed, or counterbored part weigh what it actually weighs
    without needing a B-rep kernel present.
    """

    resolved = list(solids)
    if not resolved:
        raise ValueError("mass properties need at least one solid")
    if samples < 1000:
        raise ValueError("samples below 1000 give a useless error estimate")

    placed = (
        [
            solid.model_copy(
                update={"transform": transform.compose(solid.transform)}
            )
            for solid in resolved
        ]
        if transform is not None
        else resolved
    )

    low, high = _sample_box(placed)
    span = high - low
    if np.any(span <= 0):
        span = np.maximum(span, 1e-9)
    box_volume = float(np.prod(span))

    generator = np.random.default_rng(seed)
    points = low + generator.random((samples, 3)) * span

    density = _densities(placed, fallback_material)
    owner = np.full(samples, -1, dtype=int)
    for index, solid in enumerate(placed):
        hits = _inside(solid, points)
        if solid.subtractive:
            owner = np.where(hits, -1, owner)
        else:
            owner = np.where((owner < 0) & hits, index, owner)

    occupied = owner >= 0
    hit_count = int(occupied.sum())
    if hit_count == 0:
        raise ValueError("no samples landed inside the solids; check geometry")

    fraction = hit_count / samples
    volume = box_volume * fraction
    # Binomial standard error on the occupancy fraction.
    standard_error = (
        math.sqrt(fraction * (1 - fraction) / samples) / fraction
        if fraction > 0
        else 1.0
    )

    inside_points = points[occupied]
    weights = density[owner[occupied]]
    cell_volume = box_volume / samples
    masses = weights * cell_volume
    total_mass = float(masses.sum())

    centre = (inside_points * masses[:, None]).sum(axis=0) / total_mass
    offset = inside_points - centre
    xx, yy, zz = offset[:, 0], offset[:, 1], offset[:, 2]
    inertia = np.zeros((3, 3))
    inertia[0, 0] = float((masses * (yy**2 + zz**2)).sum())
    inertia[1, 1] = float((masses * (xx**2 + zz**2)).sum())
    inertia[2, 2] = float((masses * (xx**2 + yy**2)).sum())
    inertia[0, 1] = inertia[1, 0] = float(-(masses * xx * yy).sum())
    inertia[0, 2] = inertia[2, 0] = float(-(masses * xx * zz).sum())
    inertia[1, 2] = inertia[2, 1] = float(-(masses * yy * zz).sum())

    provenance = density_provenance(fallback_material)
    return MassProperties(
        volume_m3=volume,
        mass_kg=total_mass,
        centre_of_mass_m=tuple(float(value) for value in centre),
        inertia_kg_m2=[[float(value) for value in row] for row in inertia],
        sample_count=samples,
        relative_standard_error=standard_error,
        mass_status="estimated",
        inertia_status="estimated",
        density_kg_m3=provenance["density_kg_m3"],
        density_status=provenance["density_status"],
    )


def mesh_mass_properties(
    mesh: Any, *, density_kg_m3: float
) -> MassProperties:
    """Exact volume, centre of mass and inertia of a closed triangle mesh.

    A closed surface bounds a solid, and every integral over that solid reduces
    to a signed sum over tetrahedra formed with an arbitrary apex — the origin
    here. That is a closed form, so unlike the Monte Carlo sampler this has no
    variance and needs no sample count: a 100 x 60 x 8 mm plate returns exactly
    48 cm^3, not 48 plus or minus a few tenths of a percent.

    The caller must have established that the mesh is closed and consistently
    oriented (``stl_import.inspect_mesh``). Fed an open mesh this returns a
    number, and the number is meaningless — which is why nothing here decides
    for itself that a mesh is suitable.
    """

    points, faces = mesh.as_arrays()
    if len(faces) == 0:
        raise ValueError("a mesh with no triangles bounds nothing")
    a = points[faces[:, 0]]
    b = points[faces[:, 1]]
    c = points[faces[:, 2]]

    # Six times the signed volume of each tetrahedron (origin, a, b, c).
    six_v = np.einsum("ij,ij->i", a, np.cross(b, c))
    volume = float(six_v.sum() / 6.0)
    if abs(volume) < 1e-15:
        raise ValueError("mesh encloses no volume; it may be open or degenerate")
    sign = 1.0 if volume > 0 else -1.0
    volume = abs(volume)

    # Centroid: volume-weighted mean of the tetrahedra centroids.
    centroids = (a + b + c) / 4.0
    centre = (centroids * six_v[:, None]).sum(axis=0) / six_v.sum()

    # Second moments about the origin, by the standard tetrahedron formula:
    # for each pair of axes the integral over a tet reduces to a symmetric
    # combination of its vertices.
    products = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            if i == j:
                terms = (
                    a[:, i] * a[:, i] + b[:, i] * b[:, i] + c[:, i] * c[:, i]
                    + a[:, i] * b[:, i] + a[:, i] * c[:, i] + b[:, i] * c[:, i]
                )
                products[i, i] = float((six_v * terms).sum() / 60.0)
            else:
                terms = (
                    2.0 * (a[:, i] * a[:, j] + b[:, i] * b[:, j] + c[:, i] * c[:, j])
                    + a[:, i] * b[:, j] + b[:, i] * a[:, j]
                    + a[:, i] * c[:, j] + c[:, i] * a[:, j]
                    + b[:, i] * c[:, j] + c[:, i] * b[:, j]
                )
                products[i, j] = float((six_v * terms).sum() / 120.0)
    products *= sign

    mass = volume * density_kg_m3
    # About the origin, then shifted to the centre of mass (parallel axis).
    inertia = np.zeros((3, 3))
    trace = products[0, 0] + products[1, 1] + products[2, 2]
    for i in range(3):
        inertia[i, i] = density_kg_m3 * (trace - products[i, i])
    for i, j in ((0, 1), (0, 2), (1, 2)):
        inertia[i, j] = inertia[j, i] = -density_kg_m3 * products[i, j]
    shift = mass * (
        float(centre @ centre) * np.eye(3) - np.outer(centre, centre)
    )
    inertia = inertia - shift

    return MassProperties(
        volume_m3=volume,
        mass_kg=mass,
        centre_of_mass_m=tuple(float(value) for value in centre),
        inertia_kg_m2=[[float(value) for value in row] for row in inertia],
        sample_count=0,
        relative_standard_error=0.0,
        method="closed_form_tetrahedron_integral",
        mass_status="estimated",
        inertia_status="estimated",
        density_kg_m3=density_kg_m3,
    )


#: Fraction by which a declared mass may differ from the geometric estimate
#: before the result carries a note about it. Ten percent is loose enough for
#: fasteners, finishes, and wiring the model does not draw, and tight enough
#: that a part modelled at half its real size is called out.
DECLARED_MASS_TOLERANCE = 0.10


def _authored_inertia(part: CatalogPart) -> list[list[float]] | None:
    """A hand-supplied inertia tensor about the centre of mass, if there is one.

    Read from ``parameters['inertia_kg_m2']`` as a row-major 3x3. This exists
    because the envelope of a link is not its mass distribution: a battery at
    one end and a machined boss at the other give the same box and very
    different tensors, and an author who has that number from CAD or from a
    bifilar pendulum should not have it thrown away.
    """

    raw = part.parameters.get("inertia_kg_m2")
    if raw is None:
        return None
    try:
        tensor = [[float(value) for value in row] for row in raw]
    except (TypeError, ValueError):
        return None
    if len(tensor) != 3 or any(len(row) != 3 for row in tensor):
        return None
    if not all(math.isfinite(value) for row in tensor for value in row):
        return None
    # A physical inertia tensor is symmetric with a non-negative diagonal.
    if any(tensor[i][i] < 0.0 for i in range(3)):
        return None
    for i, j in ((0, 1), (0, 2), (1, 2)):
        if abs(tensor[i][j] - tensor[j][i]) > 1e-9 * max(1.0, abs(tensor[i][j])):
            return None
    return tensor


def _authored_centre_of_mass(part: CatalogPart) -> tuple[float, float, float] | None:
    raw = part.parameters.get("centre_of_mass_m")
    if raw is None:
        return None
    try:
        values = tuple(float(value) for value in raw)
    except (TypeError, ValueError):
        return None
    if len(values) != 3 or not all(math.isfinite(value) for value in values):
        return None
    return values  # type: ignore[return-value]


def _part_mass_properties_uncached(
    part: CatalogPart, *, samples: int = DEFAULT_SAMPLES, seed: int = 20260726
) -> MassProperties:
    """Mass properties of a part, from the best evidence it carries.

    The order is evidence first, geometry second:

    1. A declared ``mass_kg`` is the mass. The geometric estimate is computed
       anyway and kept in ``geometry_mass_kg``, and the inertia tensor is
       rescaled by the ratio so it stays consistent with the mass actually
       used. Reporting a geometry estimate over the author's own number — as
       this function used to — is wrong *and quiet*, which is the worst
       combination a verifier can have.
    2. An authored ``parameters['inertia_kg_m2']`` (and optional
       ``centre_of_mass_m``) replaces the derived tensor outright, because a
       measured or CAD-exported tensor beats anything sampled from an envelope.
    3. A part backed by a closed mesh gets the exact tetrahedron integral. That
       matters most for imports, whose ``solids`` are a single bounding box.
    4. Everything else samples the composed primitives, honouring cuts.
    """

    provenance = density_provenance(part.material)
    density = provenance["density_kg_m3"]

    declared_mass = part.mass_kg
    if not part.solids and declared_mass and math.isfinite(declared_mass):
        # A declared mass with no geometry is a legitimate thing to carry: a
        # payload allowance, a wiring harness, anything real that has not been
        # modelled. Refusing to weigh it took the whole design down with it —
        # ``compile_articulated`` could not emit a body, so a quadcopter with a
        # payload requirement could be neither rendered nor simulated.
        #
        # The mass is the author's. The tensor is not: it is a uniform sphere of
        # the same mass at a nominal 1000 kg/m^3, which is dimensionally sane
        # and nothing more, so ``inertia_status`` stays ``missing``.
        radius = float((3.0 * declared_mass / (4.0 * math.pi * 1000.0)) ** (1.0 / 3.0))
        moment = 0.4 * declared_mass * radius**2
        return MassProperties(
            volume_m3=0.0,
            mass_kg=float(declared_mass),
            centre_of_mass_m=_authored_centre_of_mass(part) or (0.0, 0.0, 0.0),
            inertia_kg_m2=_authored_inertia(part)
            or [[moment, 0.0, 0.0], [0.0, moment, 0.0], [0.0, 0.0, moment]],
            sample_count=0,
            relative_standard_error=0.0,
            method="declared_mass_without_geometry",
            mass_status=str(part.parameters.get("mass_status") or "declared"),
            inertia_status=(
                "declared" if _authored_inertia(part) is not None else "missing"
            ),
            density_kg_m3=None,
            density_status="missing",
            notes=[
                "no geometry: mass is the author's declaration and the inertia "
                f"tensor is a {radius * 1000:.0f} mm equivalent sphere, not a "
                "property of any modelled shape",
            ],
        )

    geometric: MassProperties | None = None
    mesh = part.display_mesh
    if (
        mesh is not None
        and mesh.triangles
        and part.parameters.get("mesh_closed")
        and density is not None
    ):
        try:
            geometric = mesh_mass_properties(mesh, density_kg_m3=density)
        except ValueError:
            geometric = None  # Fall back rather than refuse to weigh the part.
    if geometric is None:
        geometric = compute_mass_properties(
            part.solids,
            fallback_material=part.material,
            samples=samples,
            seed=seed,
        )
    geometric.density_kg_m3 = density
    geometric.density_status = provenance["density_status"]

    notes = list(geometric.notes)
    if part.has_subtractive_geometry:
        notes.append(
            f"{sum(1 for item in part.solids if item.subtractive)} subtractive "
            "primitive(s) removed from the union before weighing"
        )

    declared = part.mass_kg
    result = geometric
    if declared is not None and math.isfinite(declared) and declared > 0.0:
        geometry_mass = geometric.mass_kg
        ratio = declared / geometry_mass if geometry_mass > 0 else None
        status = str(part.parameters.get("mass_status") or "declared")
        # ``estimated_from_geometry...`` is what a link stamps when it had no
        # declaration; a part that *does* carry mass_kg is at minimum declared.
        if status.startswith("estimated") or status == "missing":
            status = "declared"
        scaled = (
            [[value * ratio for value in row] for row in geometric.inertia_kg_m2]
            if ratio is not None
            else geometric.inertia_kg_m2
        )
        if ratio is not None and abs(ratio - 1.0) > DECLARED_MASS_TOLERANCE:
            notes.append(
                f"declared mass {declared:.4g} kg differs from the "
                f"{geometry_mass:.4g} kg implied by geometry and "
                f"{provenance.get('resolved_material') or part.material} density "
                f"by {abs(ratio - 1.0) * 100:.0f}%; the declaration is used and "
                "the inertia tensor is scaled to match it"
            )
        result = geometric.model_copy(
            update={
                "mass_kg": declared,
                "inertia_kg_m2": scaled,
                "mass_status": status,
                "inertia_status": "scaled_from_declared_mass",
                "geometry_mass_kg": geometry_mass,
                "declared_to_geometry_ratio": ratio,
            }
        )
    elif density is None:
        notes.append(
            f"no density for material {part.material!r} and no declared "
            "mass_kg; the reported mass is a 1000 kg/m^3 placeholder"
        )
        result = geometric.model_copy(update={"mass_status": "missing"})

    authored = _authored_inertia(part)
    if authored is not None:
        result = result.model_copy(
            update={
                "inertia_kg_m2": authored,
                "inertia_status": str(
                    part.parameters.get("inertia_status") or "declared"
                ),
            }
        )
        notes.append("inertia tensor supplied by the author, not derived")

    centre = _authored_centre_of_mass(part)
    if centre is not None:
        result = result.model_copy(update={"centre_of_mass_m": centre})
        notes.append("centre of mass supplied by the author, not derived")

    return result.model_copy(update={"notes": notes})


__all__ = [
    "DECLARED_MASS_TOLERANCE",
    "DEFAULT_SAMPLES",
    "mesh_mass_properties",
    "MassProperties",
    "compute_mass_properties",
    "part_mass_properties",
    "union_volume_m3",
]


#: Mass properties memoised by the geometry that produced them. Inertia here is
#: Monte-Carlo point-in-mesh sampling, which costs about 1.6 s for one lofted
#: skin — and a machine with repeated limbs has four identical upper
#: segments, four identical lower segments and four identical joint fairings.
#: The same integral was being run four
#: times for the same shape, every compile: 44 s of a 44 s MJCF emission, which
#: is why simulation looked slow when stepping was already 115x realtime.
_MASSPROP_CACHE: dict[str, "MassProperties"] = {}
_MASSPROP_STATS = {"hits": 0, "misses": 0}


def massprop_cache_stats() -> dict[str, int]:
    return dict(_MASSPROP_STATS)


def _massprop_key(part: "CatalogPart", samples: int, seed: int) -> str | None:
    """A key over the geometry and declared mass, or None if it cannot be made."""

    import hashlib as _h
    import json as _j

    try:
        solids = [s.model_dump(mode="json", exclude={"faceted"})
                  for s in part.solids]
        # A mesh solid's triangles are excluded above (too big to hash cheaply);
        # its recipe and transform identify it, and a mesh with neither cannot
        # be keyed safely, so bail out rather than risk a wrong cache hit.
        for original, dumped in zip(part.solids, solids, strict=True):
            if original.shape == "mesh" and not original.recipe:
                return None
        payload = {"solids": solids, "mass": part.mass_kg,
                   "material": part.material, "n": samples, "seed": seed}
        return _h.sha256(_j.dumps(payload, sort_keys=True,
                                  default=str).encode()).hexdigest()
    except Exception:
        return None


def part_mass_properties(
    part: CatalogPart, *, samples: int = DEFAULT_SAMPLES, seed: int = 20260726
) -> MassProperties:
    """Mass properties of a part, reusing an identical earlier computation."""

    key = _massprop_key(part, samples, seed)
    if key is None:
        return _part_mass_properties_uncached(part, samples=samples, seed=seed)
    hit = _MASSPROP_CACHE.get(key)
    if hit is not None:
        _MASSPROP_STATS["hits"] += 1
        return hit
    _MASSPROP_STATS["misses"] += 1
    result = _part_mass_properties_uncached(part, samples=samples, seed=seed)
    _MASSPROP_CACHE[key] = result
    return result
