"""Shapes defined by equations, meshed into printable parts.

Franklin has had two ways to make geometry and a hole between them.

Constructive modelling — primitives, cuts, bores — is right for a machined
bracket, and it is what produces a drill schedule and a fastener schedule. It is
the wrong tool for a fairing, a shell, a grip or a blended structural member,
because those are defined by *continuity*: a surface that flows from one feature
into another with a stated blend, not a stack of pockets.

Sculpting fills that gap by hand. It works, and it needs a person dragging a
brush, which means a shape nobody can regenerate from its own definition. Change
a dimension and the strokes are wrong.

This is the third path. A shape is a **signed distance field** — one function
that answers "how far outside the surface is this point, and which side am I
on?" — assembled from primitives and combinators, and then meshed. That buys
three things the other two paths cannot give together:

**Blends are a parameter, not a technique.** ``smooth_union(a, b, blend=8mm)``
is a fillet of stated radius between two arbitrary shapes, including shapes with
no shared edge to fillet. In constructive modelling that is a hard operation; by
brush it is forty strokes and not reproducible.

**Shells are exact.** ``shell(field, wall=2mm)`` hollows any shape to a uniform
wall, which is the single most common thing a printed enclosure needs and the
thing that is most tedious to reach by cuts.

**The definition is the model.** A recipe is data — serialisable, diffable, and
deterministic — so changing a coefficient regenerates the part instead of
invalidating it. That is the same property the sculpt tree has and the reason it
was built that way.

What this deliberately does not do is pretend to be a machining model. The
output is a mesh: no ports, no bores, no feature tree, so it cannot produce a
drill schedule, and :func:`part` marks it so the rest of the system can see what
it is holding — exactly as sculpted parts are marked.

One honesty note that matters for blends. A true distance field lets a blend
radius mean millimetres. Non-uniform scaling, twisting and tapering break that
property: the result is still a valid surface with the correct sign, but
distances are no longer metric, so a blend radius inside a deformed region is
approximate. Every operation that does this reports it, and :func:`check` says
whether the field it was handed is still metric.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field as dataclass_field
from typing import Any, Callable, Sequence

import numpy as np

from .sculpt import SculptMesh

Vector3 = tuple[float, float, float]

#: Below this a wall or feature is thinner than any common nozzle can lay down.
MINIMUM_PRINTABLE_M = 0.4e-3


@dataclass(frozen=True)
class Field:
    """A signed distance field: negative inside, zero on the surface.

    ``evaluate`` takes an ``(n, 3)`` array of points and returns ``(n,)``
    distances. ``bounds`` is a conservative axis-aligned box containing the
    surface — the mesher only samples inside it, so a wrong bound silently
    truncates a part, and every constructor here computes it rather than
    guessing.

    ``metric`` records whether distances are still true millimetres. It goes
    false the moment a non-uniform deformation is applied, and stays false
    downstream, because a blend radius means nothing once it is untrue.
    """

    name: str
    evaluate: Callable[[np.ndarray], np.ndarray]
    lower: Vector3
    upper: Vector3
    recipe: dict[str, Any] = dataclass_field(default_factory=dict)
    metric: bool = True

    def __call__(self, points: np.ndarray) -> np.ndarray:
        return self.evaluate(np.asarray(points, dtype=np.float64))

    @property
    def digest(self) -> str:
        return hashlib.sha256(
            json.dumps(self.recipe, sort_keys=True, default=str).encode()
        ).hexdigest()


def _pad(lower: Vector3, upper: Vector3, amount: float) -> tuple[Vector3, Vector3]:
    return (tuple(v - amount for v in lower),  # type: ignore[return-value]
            tuple(v + amount for v in upper))  # type: ignore[return-value]


# --------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------- #


def sphere(radius_m: float, centre: Vector3 = (0., 0., 0.)) -> Field:
    c = np.asarray(centre, dtype=np.float64)

    def f(p: np.ndarray) -> np.ndarray:
        return np.linalg.norm(p - c, axis=1) - radius_m

    return Field("sphere", f,
                 tuple(v - radius_m for v in centre),  # type: ignore[arg-type]
                 tuple(v + radius_m for v in centre),  # type: ignore[arg-type]
                 {"op": "sphere", "radius_m": radius_m, "centre": list(centre)})


def box(size_m: Vector3, centre: Vector3 = (0., 0., 0.)) -> Field:
    """Exact distance to a box — the standard SDF, correct inside and out."""

    half = np.asarray(size_m, dtype=np.float64) / 2.0
    c = np.asarray(centre, dtype=np.float64)

    def f(p: np.ndarray) -> np.ndarray:
        q = np.abs(p - c) - half
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        inside = np.minimum(np.max(q, axis=1), 0.0)
        return outside + inside

    return Field("box", f,
                 tuple(centre[i] - half[i] for i in range(3)),  # type: ignore[arg-type]
                 tuple(centre[i] + half[i] for i in range(3)),  # type: ignore[arg-type]
                 {"op": "box", "size_m": list(size_m), "centre": list(centre)})


def rounded_box(size_m: Vector3, radius_m: float,
                centre: Vector3 = (0., 0., 0.)) -> Field:
    """A box with every edge and corner rounded to one radius.

    Cheaper and more robust than filleting twelve edges, and the reason most
    enclosure shells want to start here rather than at a sharp box.
    """

    inner = tuple(max(s - 2 * radius_m, 1e-9) for s in size_m)
    base = box(inner, centre)  # type: ignore[arg-type]

    def f(p: np.ndarray) -> np.ndarray:
        return base.evaluate(p) - radius_m

    return Field("rounded_box", f,
                 tuple(centre[i] - size_m[i] / 2 for i in range(3)),  # type: ignore[arg-type]
                 tuple(centre[i] + size_m[i] / 2 for i in range(3)),  # type: ignore[arg-type]
                 {"op": "rounded_box", "size_m": list(size_m),
                  "radius_m": radius_m, "centre": list(centre)})


def cylinder(radius_m: float, height_m: float,
             centre: Vector3 = (0., 0., 0.), axis: str = "z") -> Field:
    index = {"x": 0, "y": 1, "z": 2}[axis]
    lateral = [i for i in range(3) if i != index]
    c = np.asarray(centre, dtype=np.float64)
    half = height_m / 2.0

    def f(p: np.ndarray) -> np.ndarray:
        q = p - c
        radial = np.linalg.norm(q[:, lateral], axis=1) - radius_m
        axial = np.abs(q[:, index]) - half
        outside = np.linalg.norm(
            np.stack([np.maximum(radial, 0.0), np.maximum(axial, 0.0)], axis=1),
            axis=1)
        return outside + np.minimum(np.maximum(radial, axial), 0.0)

    extent = [radius_m, radius_m, radius_m]
    extent[index] = half
    return Field("cylinder", f,
                 tuple(centre[i] - extent[i] for i in range(3)),  # type: ignore[arg-type]
                 tuple(centre[i] + extent[i] for i in range(3)),  # type: ignore[arg-type]
                 {"op": "cylinder", "radius_m": radius_m,
                  "height_m": height_m, "centre": list(centre), "axis": axis})


def capsule(start: Vector3, end: Vector3, radius_m: float) -> Field:
    """A swept sphere — the natural primitive for a strut or a limb core."""

    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    span = b - a
    length_sq = float(span @ span) or 1e-18

    def f(p: np.ndarray) -> np.ndarray:
        rel = p - a
        t = np.clip((rel @ span) / length_sq, 0.0, 1.0)[:, None]
        return np.linalg.norm(rel - t * span, axis=1) - radius_m

    lower = tuple(min(a[i], b[i]) - radius_m for i in range(3))
    upper = tuple(max(a[i], b[i]) + radius_m for i in range(3))
    return Field("capsule", f, lower, upper,  # type: ignore[arg-type]
                 {"op": "capsule", "start": list(start), "end": list(end),
                  "radius_m": radius_m})


def torus(major_m: float, minor_m: float,
          centre: Vector3 = (0., 0., 0.)) -> Field:
    c = np.asarray(centre, dtype=np.float64)

    def f(p: np.ndarray) -> np.ndarray:
        q = p - c
        radial = np.linalg.norm(q[:, :2], axis=1) - major_m
        return np.linalg.norm(np.stack([radial, q[:, 2]], axis=1), axis=1) - minor_m

    reach = major_m + minor_m
    return Field("torus", f,
                 (centre[0]-reach, centre[1]-reach, centre[2]-minor_m),
                 (centre[0]+reach, centre[1]+reach, centre[2]+minor_m),
                 {"op": "torus", "major_m": major_m, "minor_m": minor_m,
                  "centre": list(centre)})


def superquadric(size_m: Vector3, east_west: float = 1.0,
                 north_south: float = 1.0,
                 centre: Vector3 = (0., 0., 0.)) -> Field:
    """One equation for the whole family from box to sphere to pinched star.

    ``|x/a|^(2/e2) + |y/b|^(2/e2)`` raised to ``e2/e1``, plus ``|z/c|^(2/e1)``.
    Exponents near 0 give a box, 1 gives an ellipsoid, above 1 pinches inward.
    Being able to sweep that exponent is the point: it is a single continuous
    knob across shapes that are separate primitives in a constructive modeller.

    The field is normalised to be *approximately* metric near the surface — an
    exact distance has no closed form here — so blends against it are good to a
    few percent of the blend radius, not exact.
    """

    a = np.asarray(size_m, dtype=np.float64) / 2.0
    c = np.asarray(centre, dtype=np.float64)
    e1 = max(north_south, 1e-3)
    e2 = max(east_west, 1e-3)

    def f(p: np.ndarray) -> np.ndarray:
        q = np.abs(p - c) / a
        planar = (q[:, 0] ** (2.0 / e2) + q[:, 1] ** (2.0 / e2)) ** (e2 / e1)
        value = planar + q[:, 2] ** (2.0 / e1)
        # Raise to e1/2 so the level set is close to a distance, then scale by
        # the smallest semi-axis, which is the worst case for the error.
        return (np.power(np.maximum(value, 1e-12), e1 / 2.0) - 1.0) * float(np.min(a))

    return Field("superquadric", f,
                 tuple(centre[i] - a[i] for i in range(3)),  # type: ignore[arg-type]
                 tuple(centre[i] + a[i] for i in range(3)),  # type: ignore[arg-type]
                 {"op": "superquadric", "size_m": list(size_m),
                  "east_west": east_west, "north_south": north_south,
                  "centre": list(centre)},
                 metric=False)


def gyroid(period_m: float, thickness_m: float, size_m: Vector3,
           centre: Vector3 = (0., 0., 0.)) -> Field:
    """A triply-periodic minimal surface, as an infill or a lightweight core.

    ``sin x cos y + sin y cos z + sin z cos x = 0``. Self-supporting in every
    build orientation, which is why it prints where a honeycomb needs support,
    and it is one equation rather than a generated lattice of struts.
    """

    k = 2.0 * math.pi / period_m
    c = np.asarray(centre, dtype=np.float64)
    envelope = box(size_m, centre)

    def f(p: np.ndarray) -> np.ndarray:
        q = (p - c) * k
        g = (np.sin(q[:, 0]) * np.cos(q[:, 1])
             + np.sin(q[:, 1]) * np.cos(q[:, 2])
             + np.sin(q[:, 2]) * np.cos(q[:, 0]))
        wall = (np.abs(g) - thickness_m * k / 2.0) / k
        return np.maximum(wall, envelope.evaluate(p))

    return Field("gyroid", f, envelope.lower, envelope.upper,
                 {"op": "gyroid", "period_m": period_m,
                  "thickness_m": thickness_m, "size_m": list(size_m),
                  "centre": list(centre)},
                 metric=False)


def plane(normal: Vector3, offset_m: float = 0.0,
          extent_m: float = 1.0) -> Field:
    n = np.asarray(normal, dtype=np.float64)
    n = n / (np.linalg.norm(n) or 1.0)

    def f(p: np.ndarray) -> np.ndarray:
        return p @ n - offset_m

    return Field("plane", f, (-extent_m,) * 3, (extent_m,) * 3,
                 {"op": "plane", "normal": list(normal),
                  "offset_m": offset_m})


# --------------------------------------------------------------------- #
# combinators
# --------------------------------------------------------------------- #


def _combine(name: str, fields: Sequence[Field],
             reduce: Callable[[np.ndarray, np.ndarray], np.ndarray],
             lower: Vector3, upper: Vector3, extra: dict[str, Any],
             metric: bool | None = None) -> Field:
    parts = list(fields)

    def f(p: np.ndarray) -> np.ndarray:
        value = parts[0].evaluate(p)
        for other in parts[1:]:
            value = reduce(value, other.evaluate(p))
        return value

    return Field(name, f, lower, upper,
                 {"op": name, "of": [x.recipe for x in parts], **extra},
                 all(x.metric for x in parts) if metric is None else metric)


def union(*fields: Field) -> Field:
    lower = tuple(min(x.lower[i] for x in fields) for i in range(3))
    upper = tuple(max(x.upper[i] for x in fields) for i in range(3))
    return _combine("union", fields, np.minimum, lower, upper, {})  # type: ignore[arg-type]


def intersection(*fields: Field) -> Field:
    lower = tuple(max(x.lower[i] for x in fields) for i in range(3))
    upper = tuple(min(x.upper[i] for x in fields) for i in range(3))
    return _combine("intersection", fields, np.maximum, lower, upper, {})  # type: ignore[arg-type]


def difference(base: Field, *cutters: Field) -> Field:
    def reduce(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.maximum(a, -b)

    return _combine("difference", [base, *cutters], reduce,
                    base.lower, base.upper, {})


def _smooth_min(a: np.ndarray, b: np.ndarray, blend: float) -> np.ndarray:
    """Polynomial smooth minimum: a union with a fillet of radius ``blend``.

    The quadratic form rather than the exponential one because it reaches the
    unblended value exactly outside the blend zone, so a shape is unchanged
    away from the joint — an exponential smin perturbs the whole field, which
    shows up as a part that is subtly the wrong size everywhere.
    """

    if blend <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / blend, 0.0, 1.0)
    return b * (1 - h) + a * h - blend * h * (1 - h)


def smooth_union(*fields: Field, blend_m: float) -> Field:
    """Join shapes with a fillet of stated radius, edge or no edge.

    This is the operation the other two geometry paths cannot give cheaply: a
    constructive modeller needs a shared edge to fillet, and a brush needs a
    person. Here the radius is a number in the recipe.
    """

    lower, upper = _pad(
        tuple(min(x.lower[i] for x in fields) for i in range(3)),  # type: ignore[arg-type]
        tuple(max(x.upper[i] for x in fields) for i in range(3)),  # type: ignore[arg-type]
        blend_m)
    return _combine("smooth_union", fields,
                    lambda a, b: _smooth_min(a, b, blend_m),
                    lower, upper, {"blend_m": blend_m})


def smooth_difference(base: Field, *cutters: Field, blend_m: float) -> Field:
    """Subtract with a fillet — a relieved pocket rather than a sharp one."""

    def reduce(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return -_smooth_min(-a, b, blend_m)

    lower, upper = _pad(base.lower, base.upper, blend_m)
    return _combine("smooth_difference", [base, *cutters], reduce,
                    lower, upper, {"blend_m": blend_m})


def smooth_intersection(*fields: Field, blend_m: float) -> Field:
    def reduce(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return -_smooth_min(-a, -b, blend_m)

    return _combine("smooth_intersection", fields, reduce,
                    tuple(max(x.lower[i] for x in fields) for i in range(3)),  # type: ignore[arg-type]
                    tuple(min(x.upper[i] for x in fields) for i in range(3)),  # type: ignore[arg-type]
                    {"blend_m": blend_m})


def shell(inner: Field, wall_m: float) -> Field:
    """Hollow a solid to a uniform wall.

    ``|f| - t/2`` — the single most useful thing about carrying a distance
    field rather than a boundary. Every printed enclosure wants this and it is
    the most tedious operation to reach by cuts, because an offset surface is
    not a scaled one.
    """

    def f(p: np.ndarray) -> np.ndarray:
        return np.abs(inner.evaluate(p)) - wall_m / 2.0

    lower, upper = _pad(inner.lower, inner.upper, wall_m)
    return Field("shell", f, lower, upper,
                 {"op": "shell", "of": inner.recipe, "wall_m": wall_m},
                 inner.metric)


def offset(base: Field, distance_m: float) -> Field:
    """Grow or shrink a shape normal to its surface everywhere."""

    def f(p: np.ndarray) -> np.ndarray:
        return base.evaluate(p) - distance_m

    lower, upper = _pad(base.lower, base.upper, max(distance_m, 0.0))
    return Field("offset", f, lower, upper,
                 {"op": "offset", "of": base.recipe,
                  "distance_m": distance_m}, base.metric)


# --------------------------------------------------------------------- #
# transforms and deformations
# --------------------------------------------------------------------- #


def translate(base: Field, delta: Vector3) -> Field:
    d = np.asarray(delta, dtype=np.float64)

    def f(p: np.ndarray) -> np.ndarray:
        return base.evaluate(p - d)

    return Field("translate", f,
                 tuple(base.lower[i] + delta[i] for i in range(3)),  # type: ignore[arg-type]
                 tuple(base.upper[i] + delta[i] for i in range(3)),  # type: ignore[arg-type]
                 {"op": "translate", "of": base.recipe, "delta": list(delta)},
                 base.metric)


def rotate(base: Field, axis: str, angle_rad: float) -> Field:
    c, s = math.cos(-angle_rad), math.sin(-angle_rad)
    matrices = {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }
    m = matrices[axis]

    def f(p: np.ndarray) -> np.ndarray:
        return base.evaluate(p @ m.T)

    reach = max(max(abs(v) for v in base.lower), max(abs(v) for v in base.upper))
    return Field("rotate", f, (-reach,) * 3, (reach,) * 3,
                 {"op": "rotate", "of": base.recipe, "axis": axis,
                  "angle_rad": angle_rad}, base.metric)


def scale(base: Field, factors: Vector3) -> Field:
    """Scale the domain. Uniform keeps distances metric; anything else does not."""

    s = np.asarray(factors, dtype=np.float64)
    uniform = bool(np.allclose(s, s[0]))
    smallest = float(np.min(np.abs(s))) or 1.0

    def f(p: np.ndarray) -> np.ndarray:
        # Dividing by the smallest factor keeps the result a lower bound on the
        # true distance, so blends stay conservative rather than overshooting.
        return base.evaluate(p / s) * smallest

    return Field("scale", f,
                 tuple(base.lower[i] * s[i] for i in range(3)),  # type: ignore[arg-type]
                 tuple(base.upper[i] * s[i] for i in range(3)),  # type: ignore[arg-type]
                 {"op": "scale", "of": base.recipe, "factors": list(factors)},
                 base.metric and uniform)


def taper(base: Field, along: str = "z", start: float = 1.0,
          end: float = 0.6) -> Field:
    """Shrink the cross-section along an axis — a strut that thins toward its tip."""

    index = {"x": 0, "y": 1, "z": 2}[along]
    low, high = base.lower[index], base.upper[index]
    span = (high - low) or 1.0

    def f(p: np.ndarray) -> np.ndarray:
        t = np.clip((p[:, index] - low) / span, 0.0, 1.0)
        k = start + (end - start) * t
        q = p.copy()
        for axis in range(3):
            if axis != index:
                q[:, axis] = q[:, axis] / k
        return base.evaluate(q) * np.minimum(k, 1.0)

    widest = max(abs(start), abs(end))
    lower = list(base.lower); upper = list(base.upper)
    for axis in range(3):
        if axis != index:
            lower[axis] *= widest; upper[axis] *= widest
    return Field("taper", f, tuple(lower), tuple(upper),  # type: ignore[arg-type]
                 {"op": "taper", "of": base.recipe, "along": along,
                  "start": start, "end": end}, False)


def twist(base: Field, turns_per_m: float, axis: str = "z") -> Field:
    """Rotate the cross-section progressively along an axis."""

    index = {"x": 0, "y": 1, "z": 2}[axis]
    other = [i for i in range(3) if i != index]

    def f(p: np.ndarray) -> np.ndarray:
        angle = -2.0 * math.pi * turns_per_m * p[:, index]
        c, s = np.cos(angle), np.sin(angle)
        q = p.copy()
        q[:, other[0]] = c * p[:, other[0]] - s * p[:, other[1]]
        q[:, other[1]] = s * p[:, other[0]] + c * p[:, other[1]]
        return base.evaluate(q)

    reach = max(max(abs(v) for v in base.lower), max(abs(v) for v in base.upper))
    return Field("twist", f, (-reach,) * 3, (reach,) * 3,
                 {"op": "twist", "of": base.recipe,
                  "turns_per_m": turns_per_m, "axis": axis}, False)


def revolve(profile: Callable[[np.ndarray, np.ndarray], np.ndarray],
            radius_m: float, height_m: float, note: str = "") -> Field:
    """Sweep a 2D profile ``f(r, z)`` about the z axis.

    The profile is the equation: give it as a function of radius and height and
    the surface of revolution follows, which is how a nozzle, a dome, a bell or
    a fairing section is most naturally stated.
    """

    def f(p: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(p[:, :2], axis=1)
        return profile(r, p[:, 2])

    return Field("revolve", f,
                 (-radius_m, -radius_m, -height_m / 2),
                 (radius_m, radius_m, height_m / 2),
                 {"op": "revolve", "radius_m": radius_m,
                  "height_m": height_m, "note": note}, False)


def loft(spine: Sequence[Vector3], radii_m: Sequence[float],
         blend_m: float = 0.0) -> Field:
    """A tube of varying radius through a sequence of points.

    Built as smoothly-unioned capsules, so the result is continuous through the
    joints rather than faceted — which is what makes it usable for a limb
    fairing or a duct rather than only for a diagram.
    """

    if len(spine) < 2 or len(radii_m) != len(spine):
        raise ValueError("loft needs at least two points and one radius each")

    segments = [capsule(spine[i], spine[i + 1],
                        (radii_m[i] + radii_m[i + 1]) / 2.0)
                for i in range(len(spine) - 1)]
    joined = (smooth_union(*segments, blend_m=blend_m) if blend_m > 0
              else union(*segments))
    return Field("loft", joined.evaluate, joined.lower, joined.upper,
                 {"op": "loft", "spine": [list(v) for v in spine],
                  "radii_m": list(radii_m), "blend_m": blend_m},
                 joined.metric)


def mirror(base: Field, axis: str = "x") -> Field:
    index = {"x": 0, "y": 1, "z": 2}[axis]

    def f(p: np.ndarray) -> np.ndarray:
        q = p.copy()
        q[:, index] = np.abs(q[:, index])
        return base.evaluate(q)

    lower = list(base.lower); upper = list(base.upper)
    lower[index] = -abs(upper[index]); upper[index] = abs(upper[index])
    return Field("mirror", f, tuple(lower), tuple(upper),  # type: ignore[arg-type]
                 {"op": "mirror", "of": base.recipe, "axis": axis},
                 base.metric)


def repeat(base: Field, spacing: Vector3, counts: tuple[int, int, int]) -> Field:
    """Tile a shape on a lattice, evaluated without instantiating copies."""

    step = np.asarray(spacing, dtype=np.float64)
    n = np.asarray(counts, dtype=np.int64)

    def f(p: np.ndarray) -> np.ndarray:
        cell = np.round(p / np.where(step == 0, 1.0, step))
        limit = (n - 1) / 2.0
        cell = np.clip(cell, -limit, limit)
        cell[:, step == 0] = 0.0
        return base.evaluate(p - cell * step)

    reach = [(counts[i] - 1) / 2.0 * spacing[i] for i in range(3)]
    return Field("repeat", f,
                 tuple(base.lower[i] - reach[i] for i in range(3)),  # type: ignore[arg-type]
                 tuple(base.upper[i] + reach[i] for i in range(3)),  # type: ignore[arg-type]
                 {"op": "repeat", "of": base.recipe,
                  "spacing": list(spacing), "counts": list(counts)},
                 base.metric)


# --------------------------------------------------------------------- #
# meshing
# --------------------------------------------------------------------- #

#: The six tetrahedra a cube is cut into, by corner index. Every tetrahedron
#: shares the 0-6 body diagonal, which is what makes the decomposition
#: consistent between neighbouring cubes — inconsistent splits leave cracks.
_TETS = ((0, 5, 1, 6), (0, 1, 2, 6), (0, 2, 3, 6),
         (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6))

#: Cube corner offsets in (i, j, k).
_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
            (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))

#: The six edges of a tetrahedron, as pairs of local vertex indices.
_TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _tetra_table() -> list[list[tuple[int, int, int]]]:
    """Build the case table by construction rather than transcribing it.

    A tetrahedron cut by a plane gives a triangle (one vertex on its own) or a
    quadrilateral (two against two) — sixteen cases, all derivable. Deriving
    them removes the single most common source of holes in a mesher, which is
    a mistyped lookup table, and the quad ordering is chosen so the two
    triangles never cross.
    """

    table: list[list[tuple[int, int, int]]] = []
    for case in range(16):
        inside = [v for v in range(4) if case & (1 << v)]
        outside = [v for v in range(4) if not case & (1 << v)]
        if not inside or not outside:
            table.append([])
            continue
        edge_of = {pair: index for index, pair in enumerate(_TET_EDGES)}

        def edge(a: int, b: int) -> int:
            return edge_of[(a, b)] if (a, b) in edge_of else edge_of[(b, a)]

        if len(inside) == 1 or len(outside) == 1:
            lone = inside[0] if len(inside) == 1 else outside[0]
            others = [v for v in range(4) if v != lone]
            table.append([(edge(lone, others[0]), edge(lone, others[1]),
                           edge(lone, others[2]))])
        else:
            a, b = inside
            c, d = outside
            # Walk the quad around its perimeter: each edge shares one inside
            # vertex with the next, so consecutive entries are adjacent and the
            # fan cannot self-intersect.
            quad = [edge(a, c), edge(a, d), edge(b, d), edge(b, c)]
            table.append([(quad[0], quad[1], quad[2]),
                          (quad[0], quad[2], quad[3])])
    return table


_TETRA_TABLE = _tetra_table()


def mesh(field: Field, *, resolution_m: float,
         bounds: tuple[Vector3, Vector3] | None = None,
         margin_m: float = 0.0) -> SculptMesh:
    """Extract the zero level set as a closed triangle mesh.

    Marching *tetrahedra* rather than marching cubes. Cubes have ambiguous
    faces — configurations where two valid triangulations disagree about
    whether a passage is open — and neighbouring cells that resolve them
    differently leave a hole. A tetrahedron has no ambiguous case, so the
    result is watertight by construction, at the cost of roughly twice the
    triangles. For a part that has to be printed, a mesh that is definitely
    closed is worth more than one that is smaller.
    """

    if resolution_m <= 0:
        raise ValueError("resolution must be positive")

    low, high = bounds if bounds else (field.lower, field.upper)
    low = np.asarray(low, dtype=np.float64) - margin_m - resolution_m
    high = np.asarray(high, dtype=np.float64) + margin_m + resolution_m
    counts = np.maximum(np.ceil((high - low) / resolution_m).astype(int), 2)
    if int(np.prod(counts + 1)) > 12_000_000:
        raise ValueError(
            f"{int(np.prod(counts + 1)):,} sample points at {resolution_m*1000:.2f} mm "
            "over this bounding box. Coarsen the resolution or tighten the "
            "bounds — silently sampling less would return a part that is "
            "smooth because it is under-resolved, which is worse than a refusal.")

    axes = [np.linspace(low[i], low[i] + counts[i] * resolution_m,
                        counts[i] + 1) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    values = field.evaluate(grid.reshape(-1, 3)).reshape(grid.shape[:3])

    nx, ny, nz = counts
    # Corner values for every cube at once.
    corner_value = np.empty((8, nx, ny, nz), dtype=np.float64)
    corner_index = np.empty((8, nx, ny, nz), dtype=np.int64)
    strides = np.array([(ny + 1) * (nz + 1), nz + 1, 1], dtype=np.int64)
    base_i, base_j, base_k = np.meshgrid(np.arange(nx), np.arange(ny),
                                         np.arange(nz), indexing="ij")
    for c, (di, dj, dk) in enumerate(_CORNERS):
        corner_value[c] = values[di:di + nx, dj:dj + ny, dk:dk + nz]
        corner_index[c] = ((base_i + di) * strides[0]
                           + (base_j + dj) * strides[1]
                           + (base_k + dk) * strides[2])

    flat_points = grid.reshape(-1, 3)
    flat_values = values.reshape(-1)
    triangles: list[np.ndarray] = []
    vertex_of_edge: dict[tuple[int, int], int] = {}
    vertices: list[np.ndarray] = []

    def vertex_for(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Interpolate crossings on shared edges once, so the mesh is sealed."""

        out = np.empty(a.shape[0], dtype=np.int64)
        keys = np.stack([np.minimum(a, b), np.maximum(a, b)], axis=1)
        for row in range(a.shape[0]):
            key = (int(keys[row, 0]), int(keys[row, 1]))
            found = vertex_of_edge.get(key)
            if found is None:
                va, vb = flat_values[key[0]], flat_values[key[1]]
                t = 0.5 if abs(vb - va) < 1e-18 else va / (va - vb)
                found = len(vertices)
                vertices.append(flat_points[key[0]]
                                + t * (flat_points[key[1]] - flat_points[key[0]]))
                vertex_of_edge[key] = found
            out[row] = found
        return out

    for tet in _TETS:
        vals = np.stack([corner_value[c].reshape(-1) for c in tet], axis=1)
        idx = np.stack([corner_index[c].reshape(-1) for c in tet], axis=1)
        case = ((vals[:, 0] < 0).astype(np.int64)
                | ((vals[:, 1] < 0).astype(np.int64) << 1)
                | ((vals[:, 2] < 0).astype(np.int64) << 2)
                | ((vals[:, 3] < 0).astype(np.int64) << 3))
        for value, faces in enumerate(_TETRA_TABLE):
            if not faces:
                continue
            picked = np.flatnonzero(case == value)
            if picked.size == 0:
                continue
            for tri in faces:
                columns = []
                for e in tri:
                    p, q = _TET_EDGES[e]
                    columns.append(vertex_for(idx[picked, p], idx[picked, q]))
                triangles.append(np.stack(columns, axis=1))

    if not triangles:
        return SculptMesh(np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int32))

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.concatenate(triangles, axis=0).astype(np.int32)
    # Drop degenerate faces produced where the surface grazes a grid vertex.
    keep = ((tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2])
            & (tris[:, 0] != tris[:, 2]))
    tris = tris[keep]
    return _orient(SculptMesh(verts, tris), field, resolution_m)


def _orient(m: SculptMesh, field: Field, step_m: float) -> SculptMesh:
    """Point every face along the outward gradient, one face at a time.

    Flipping the whole mesh when its net volume comes out negative only works
    if the winding is already consistent. The case table produces triangles
    whose winding depends on which vertices fell inside, so a mesh straight out
    of it is a mix — and a mix does not look wrong, it integrates to a volume
    that is quietly far too small, because opposed faces cancel. A sphere came
    out at an eighth of its true volume that way.

    The field itself settles it: outside is where the value increases, so a
    face whose normal opposes the local gradient is inverted.
    """

    if m.triangle_count == 0:
        return m
    a = m.vertices[m.triangles[:, 0]]
    b = m.vertices[m.triangles[:, 1]]
    c = m.vertices[m.triangles[:, 2]]
    centre = (a + b + c) / 3.0
    normal = np.cross(b - a, c - a)

    h = step_m * 0.25
    gradient = np.empty_like(centre)
    for axis in range(3):
        shift = np.zeros(3)
        shift[axis] = h
        gradient[:, axis] = (field.evaluate(centre + shift)
                             - field.evaluate(centre - shift)) / (2 * h)

    inverted = np.einsum("ij,ij->i", normal, gradient) < 0.0
    fixed = m.triangles.copy()
    fixed[inverted] = fixed[inverted][:, ::-1]
    m.triangles = np.ascontiguousarray(fixed)
    m.touch()
    return m


def signed_volume(m: SculptMesh) -> float:
    """Volume by the divergence theorem — also the orientation test."""

    if m.triangle_count == 0:
        return 0.0
    a = m.vertices[m.triangles[:, 0]]
    b = m.vertices[m.triangles[:, 1]]
    c = m.vertices[m.triangles[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)


# --------------------------------------------------------------------- #
# checking what came out
# --------------------------------------------------------------------- #


def check(field: Field, m: SculptMesh, *, resolution_m: float,
          nozzle_m: float = 0.4e-3,
          build_direction: Vector3 = (0., 0., 1.)) -> dict[str, Any]:
    """Is this mesh actually printable, and does it still mean what it says?

    Four questions, because a field that evaluates cleanly can still produce a
    part that cannot be made:

    *Closed.* Every edge must be shared by exactly two triangles. An open edge
    is a hole, and a slicer will either refuse it or fill it with something
    nobody designed.

    *Resolved.* If the surface has detail near the sample spacing, the mesh is
    smooth because it is under-sampled, not because the shape is smooth. Judged
    by how far the meshed vertices sit from the true zero level set.

    *Thick enough.* A wall thinner than the nozzle cannot be laid down. Sampled
    from the field rather than measured off the triangles, which is the whole
    advantage of carrying a distance function.

    *Metric.* If a deformation broke the distance property, blend radii in the
    recipe are approximate and the caller should be told rather than left to
    assume millimetres.
    """

    findings: list[dict[str, Any]] = []

    edges: dict[tuple[int, int], int] = {}
    for tri in m.triangles:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            key = (int(min(a, b)), int(max(a, b)))
            edges[key] = edges.get(key, 0) + 1
    open_edges = sum(1 for n in edges.values() if n != 2)
    if open_edges:
        findings.append({
            "code": "not_closed", "open_edges": open_edges,
            "detail": (f"{open_edges} edge(s) are not shared by exactly two "
                       "triangles, so the surface has a hole and does not "
                       "enclose a volume")})

    residual = 0.0
    if m.vertex_count:
        residual = float(np.max(np.abs(field.evaluate(m.vertices))))
        if residual > resolution_m * 0.25:
            findings.append({
                "code": "under_resolved", "worst_residual_m": residual,
                "detail": (f"a meshed vertex sits {residual*1000:.3f} mm from the "
                           f"true surface at a {resolution_m*1000:.2f} mm sample "
                           "spacing — the shape has detail finer than the grid, "
                           "so this mesh is smooth because it was under-sampled")})

    # Thinnest section. Inside a distance field, -f is the distance to the
    # nearest surface, so 2*(-f) is the local thickness — but only at points on
    # the medial axis. Taking it anywhere else measures how close that sample
    # happens to sit to a wall, which is why a first version reported a 2 mm
    # shell as 0.00 mm thick: it found a point next to the surface and called
    # it the thickness. Local maxima of -f on the sample grid approximate the
    # medial axis, and the thinnest of those is the thinnest section.
    thinnest = thickest = None
    if m.vertex_count:
        low = np.asarray(field.lower); high = np.asarray(field.upper)
        n = 48
        axes = [np.linspace(low[i], high[i], n) for i in range(3)]
        probe = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
        depth = -field.evaluate(probe.reshape(-1, 3)).reshape(n, n, n)
        core = depth[1:-1, 1:-1, 1:-1]
        ridge = (core > 0)
        for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
            ridge &= core >= np.roll(depth, shift, axis=axis)[1:-1, 1:-1, 1:-1]
        on_axis = core[ridge]
        if on_axis.size:
            thinnest = float(np.min(on_axis) * 2.0)
            thickest = float(np.max(on_axis) * 2.0)
            if thinnest < max(nozzle_m, MINIMUM_PRINTABLE_M):
                findings.append({
                    "code": "below_nozzle", "thinnest_m": thinnest,
                    "detail": (f"the thinnest section is about {thinnest*1000:.2f} mm "
                               f"against a {nozzle_m*1000:.2f} mm nozzle; it will "
                               "not be laid down")})

    # The two findings above are usually one fault. A grid coarser than the
    # thinnest wall cannot represent that wall, so it shows up both as a large
    # surface residual and as a thickness that reads far below what was asked
    # for. Saying so directly saves the caller from chasing the wrong one.
    if (thinnest is not None and residual > resolution_m * 0.25
            and thinnest < resolution_m * 2.0):
        findings.append({
            "code": "grid_coarser_than_wall",
            "wall_m": thinnest, "resolution_m": resolution_m,
            "detail": (f"the sample spacing is {resolution_m*1000:.2f} mm and the "
                       f"thinnest section reads {thinnest*1000:.2f} mm. A wall "
                       "needs roughly three samples across it to survive "
                       "meshing, so re-mesh at "
                       f"{thinnest/3*1000:.2f} mm or thicker the wall — the "
                       "under-resolution and the thin reading are one fault, "
                       "not two")})

    if not field.metric:
        findings.append({
            "code": "non_metric_field",
            "detail": ("a non-uniform scale, taper or twist is in this recipe, so "
                       "distances are no longer true millimetres. The surface is "
                       "correct; blend radii inside the deformed region are "
                       "approximate")})

    from .sculpt import overhang_report
    overhang = overhang_report(m, build_direction=build_direction)

    return {
        "schema": "franklin.implicit.check.v1",
        "ok": not any(f["code"] in ("not_closed", "below_nozzle") for f in findings),
        "closed": open_edges == 0,
        "triangles": m.triangle_count, "vertices": m.vertex_count,
        "volume_m3": signed_volume(m),
        "worst_surface_residual_m": residual,
        "thinnest_section_m": thinnest,
        "thickest_section_m": thickest,
        "metric_field": field.metric,
        "findings": findings,
        "overhang": {k: v for k, v in overhang.items()
                     if not isinstance(v, (list, dict))},
        "detail": ("closed, resolved and printable"
                   if not findings else
                   "; ".join(f["code"] for f in findings)),
    }


def part(field: Field, *, name: str, resolution_m: float,
         material: str = "pla", note: str = "") -> dict[str, Any]:
    """Mesh a field and hand back a part plus the evidence for it.

    Marked ``equation_defined`` so the rest of the system can see it is a mesh
    with no feature tree: it will not produce a drill schedule or a fastener
    schedule, and anything that needs those should say so rather than silently
    return an empty list.
    """

    m = mesh(field, resolution_m=resolution_m)
    report = check(field, m, resolution_m=resolution_m)
    return {
        "schema": "franklin.implicit.part.v1",
        "ok": report["ok"],
        "name": name, "material": material, "note": note,
        "geometry_status": "equation_defined",
        "recipe": field.recipe,
        "recipe_sha256": field.digest,
        "resolution_m": resolution_m,
        "mesh": {"vertices": m.vertices.tolist(),
                 "triangles": m.triangles.tolist()},
        "check": report,
        "scope": ("a mesh, not a feature model: no ports, no bores, no drill or "
                  "fastener schedule. Rebuildable from `recipe` alone, so a "
                  "dimension change regenerates it rather than invalidating it."),
    }


def to_stl(m: SculptMesh, name: str = "part") -> str:
    """ASCII STL, so a field can go straight to a slicer."""

    a = m.vertices[m.triangles[:, 0]]
    b = m.vertices[m.triangles[:, 1]]
    c = m.vertices[m.triangles[:, 2]]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(lengths == 0, 1.0, lengths)
    out = [f"solid {name}"]
    for i in range(m.triangle_count):
        out.append("  facet normal %.6e %.6e %.6e" % tuple(normals[i]))
        out.append("    outer loop")
        for v in (a[i], b[i], c[i]):
            out.append("      vertex %.6e %.6e %.6e" % tuple(v))
        out.append("    endloop")
        out.append("  endfacet")
    out.append(f"endsolid {name}")
    return "\n".join(out)


def to_binary_stl(m: SculptMesh, name: str = "part") -> bytes:
    """Binary STL — about a twentieth the size of the ASCII form.

    Worth having as the default: a shell meshed finely enough to resolve its
    own wall runs to a million triangles, and 274 MB of text is not a file
    anyone wants to hand a slicer.
    """

    import struct

    a = m.vertices[m.triangles[:, 0]]
    b = m.vertices[m.triangles[:, 1]]
    c = m.vertices[m.triangles[:, 2]]
    normals = np.cross(b - a, c - a)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(lengths == 0, 1.0, lengths)

    out = bytearray()
    out += name.encode()[:80].ljust(80, b"\0")
    out += struct.pack("<I", m.triangle_count)
    block = np.empty((m.triangle_count, 12), dtype=np.float32)
    block[:, 0:3] = normals
    block[:, 3:6] = a
    block[:, 6:9] = b
    block[:, 9:12] = c
    for row in block:
        out += row.tobytes()
        out += b"\0\0"
    return bytes(out)


def cost(field: Field, resolution_m: float) -> dict[str, Any]:
    """What meshing this field at this spacing will cost, before doing it.

    Sampling is a volume, so halving the spacing multiplies the work by eight.
    A thin wall on a large part is therefore genuinely expensive — the wall
    sets the spacing and the part sets the extent — and that ratio is worth
    knowing before starting rather than after a refusal.
    """

    span = np.asarray(field.upper) - np.asarray(field.lower) + 2 * resolution_m
    counts = np.maximum(np.ceil(span / resolution_m).astype(int), 2)
    samples = int(np.prod(counts + 1))
    return {
        "samples": samples,
        "grid": [int(v) for v in counts],
        "feasible": samples <= 12_000_000,
        "extent_m": [float(v) for v in span],
        "detail": (f"{samples:,} sample points on a {'x'.join(str(int(v)) for v in counts)} "
                   f"grid at {resolution_m*1000:.2f} mm"
                   + ("" if samples <= 12_000_000 else
                      " — over the limit; coarsen, or split the part and mesh "
                      "the thin-walled region on its own bounds")),
    }


# --------------------------------------------------------------------- #
# round trip: a recipe is the part
# --------------------------------------------------------------------- #

#: Constructors keyed by the ``op`` their recipe records. Rebuilding from the
#: recipe rather than storing the mesh is what makes an equation-defined part a
#: *definition* — a document holds a few hundred bytes of parameters instead of
#: a million triangles, and a dimension change regenerates rather than
#: invalidates.
_LEAF = {
    "sphere": lambda r: sphere(r["radius_m"], tuple(r["centre"])),
    "box": lambda r: box(tuple(r["size_m"]), tuple(r["centre"])),
    "rounded_box": lambda r: rounded_box(tuple(r["size_m"]), r["radius_m"],
                                         tuple(r["centre"])),
    "cylinder": lambda r: cylinder(r["radius_m"], r["height_m"],
                                   tuple(r["centre"]), r.get("axis", "z")),
    "capsule": lambda r: capsule(tuple(r["start"]), tuple(r["end"]),
                                 r["radius_m"]),
    "torus": lambda r: torus(r["major_m"], r["minor_m"], tuple(r["centre"])),
    "superquadric": lambda r: superquadric(tuple(r["size_m"]), r["east_west"],
                                           r["north_south"], tuple(r["centre"])),
    "gyroid": lambda r: gyroid(r["period_m"], r["thickness_m"],
                               tuple(r["size_m"]), tuple(r["centre"])),
    "plane": lambda r: plane(tuple(r["normal"]), r["offset_m"]),
    "loft": lambda r: loft([tuple(v) for v in r["spine"]], r["radii_m"],
                           r.get("blend_m", 0.0)),
}


def from_recipe(recipe: dict[str, Any]) -> Field:
    """Rebuild a field from its serialised definition.

    Refuses an unknown operation rather than skipping it. A silently dropped
    combinator returns a shape that is plausible and wrong — a fairing without
    its shell is a solid block that still meshes, still passes every check, and
    weighs four times what the design said.
    """

    op = recipe.get("op")
    if op in _LEAF:
        return _LEAF[op](recipe)

    if op in ("union", "intersection", "smooth_union", "smooth_intersection"):
        parts = [from_recipe(r) for r in recipe["of"]]
        if op == "union":
            return union(*parts)
        if op == "intersection":
            return intersection(*parts)
        if op == "smooth_union":
            return smooth_union(*parts, blend_m=recipe["blend_m"])
        return smooth_intersection(*parts, blend_m=recipe["blend_m"])

    if op in ("difference", "smooth_difference"):
        parts = [from_recipe(r) for r in recipe["of"]]
        if op == "difference":
            return difference(parts[0], *parts[1:])
        return smooth_difference(parts[0], *parts[1:], blend_m=recipe["blend_m"])

    unary = {
        "shell": lambda b, r: shell(b, r["wall_m"]),
        "offset": lambda b, r: offset(b, r["distance_m"]),
        "translate": lambda b, r: translate(b, tuple(r["delta"])),
        "rotate": lambda b, r: rotate(b, r["axis"], r["angle_rad"]),
        "scale": lambda b, r: scale(b, tuple(r["factors"])),
        "taper": lambda b, r: taper(b, r["along"], r["start"], r["end"]),
        "twist": lambda b, r: twist(b, r["turns_per_m"], r["axis"]),
        "mirror": lambda b, r: mirror(b, r["axis"]),
        "repeat": lambda b, r: repeat(b, tuple(r["spacing"]),
                                      tuple(r["counts"])),
    }
    if op in unary:
        return unary[op](from_recipe(recipe["of"]), recipe)

    raise ValueError(
        f"no constructor for implicit operation {op!r}. Refusing rather than "
        "skipping it: a dropped combinator yields a shape that still meshes and "
        "still passes every check while being wrong — a fairing missing its "
        "shell is a solid block that weighs four times the design.")


def solid(field: Field, *, resolution_m: float, colour: str = "#8a8f98",
          material: str = "pa12_sls", mesh_cache: dict | None = None) -> Any:
    """Mesh a field into a ``Solid`` the rest of Franklin can place and render."""

    from .solids import Mesh, Solid

    key = f"{field.digest}:{resolution_m}"
    if mesh_cache is not None and key in mesh_cache:
        m = mesh_cache[key]
    else:
        m = mesh(field, resolution_m=resolution_m)
        if mesh_cache is not None:
            mesh_cache[key] = m

    return Solid(
        shape="mesh", material=material, color_hex=colour,
        recipe=field.recipe, resolution_m=resolution_m,
        faceted=Mesh(vertices=[tuple(float(v) for v in row) for row in m.vertices],
                     triangles=[tuple(int(i) for i in row) for row in m.triangles]),
    )


# --------------------------------------------------------------------- #
# contact, without tessellating anything
# --------------------------------------------------------------------- #


def gradient(field: Field, points: np.ndarray, *,
             step_m: float = 1e-5) -> np.ndarray:
    """Outward surface normal at each point — central differences on the field.

    A mesh gets its normals from triangle winding and has to interpolate them
    across a face, so a curved surface has normals that are piecewise wrong by
    however coarse the tessellation was. The field's gradient is the true
    normal at the true point, at any point, with no mesh involved.
    """

    p = np.atleast_2d(np.asarray(points, dtype=np.float64))
    out = np.empty_like(p)
    for axis in range(3):
        shift = np.zeros(3)
        shift[axis] = step_m
        out[:, axis] = (field.evaluate(p + shift)
                        - field.evaluate(p - shift)) / (2 * step_m)
    length = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(length < 1e-12, 1.0, length)


def contact(field: Field, centres: np.ndarray, radii: np.ndarray | float, *,
            margin_m: float = 0.0) -> dict[str, Any]:
    """Sphere-against-field contact, computed exactly and stored nowhere.

    This is the case a legged machine actually has, and it needs no geometry at
    all. A sphere touches a surface when the field at its centre is less than
    its radius, so the signed gap is ``f(c) - r`` and the contact normal is the
    field's gradient there. Both are exact. Nothing was tessellated, no bounding
    hierarchy was built, and the accuracy does not depend on a resolution
    somebody chose earlier.

    Compare what a mesh has to do for the same answer: tessellate the surface,
    build a BVH over the triangles, find candidate faces, run point-triangle
    tests, and get a penetration depth that is wrong by the sagitta of whatever
    facet it landed on. On a 230 mm part meshed at 2 mm that error is around
    5 µm on a flat face and far worse across a fillet — and every one of those
    triangles has to be stored and reloaded.

    The honest limit is in ``field.metric``. Penetration depth is a *distance*,
    so it only means millimetres while the field is a true distance function. A
    taper, twist or non-uniform scale breaks that, and the result is reported
    rather than quietly returned as though it were metres.
    """

    c = np.atleast_2d(np.asarray(centres, dtype=np.float64))
    r = np.broadcast_to(np.asarray(radii, dtype=np.float64), (c.shape[0],))

    distance = field.evaluate(c)
    gap = distance - r - margin_m
    touching = gap < 0.0

    normals = np.zeros_like(c)
    if np.any(touching):
        normals[touching] = gradient(field, c[touching])
    # The witness point on the surface: step from the centre along the inward
    # normal by the distance the field reports.
    points = c - normals * distance[:, None]

    return {
        "schema": "franklin.implicit.contact.v1",
        "count": int(np.count_nonzero(touching)),
        "in_contact": touching.tolist(),
        "gap_m": gap.tolist(),
        "penetration_m": np.where(touching, -gap, 0.0).tolist(),
        "normal": normals.tolist(),
        "position_m": points.tolist(),
        "metric": field.metric,
        "detail": (
            f"{int(np.count_nonzero(touching))} of {c.shape[0]} sphere(s) in "
            f"contact; deepest penetration "
            f"{float(np.max(np.where(touching, -gap, 0.0))) * 1000:.4f} mm"
            + ("" if field.metric else
               " — WARNING: a taper, twist or non-uniform scale is in this "
               "field, so it is not a true distance function and the "
               "penetration depths above are not millimetres")),
    }


def ray_march(field: Field, origin: Vector3, direction: Vector3, *,
              maximum_m: float = 10.0, tolerance_m: float = 1e-6,
              steps: int = 128) -> dict[str, Any]:
    """Where a ray first meets the surface, by sphere tracing.

    The field tells you the distance to the nearest surface, so you may always
    advance by exactly that much without passing through anything. That is the
    whole algorithm, and it is why a distance function is the natural thing to
    trace against: no acceleration structure, no triangle list, and it converges
    on the true surface rather than on a facet of it.
    """

    p = np.asarray(origin, dtype=np.float64)
    d = np.asarray(direction, dtype=np.float64)
    d = d / (np.linalg.norm(d) or 1.0)

    travelled = 0.0
    for step in range(steps):
        distance = float(field.evaluate(p[None, :])[0])
        if distance < tolerance_m:
            return {"hit": True, "distance_m": travelled,
                    "position_m": p.tolist(),
                    "normal": gradient(field, p[None, :])[0].tolist(),
                    "steps": step + 1}
        if travelled > maximum_m:
            break
        # Advancing by the distance is safe: nothing is nearer than that.
        travelled += distance
        p = p + d * distance
    return {"hit": False, "distance_m": travelled, "steps": steps}
