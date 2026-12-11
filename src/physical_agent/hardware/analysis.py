"""Design rules: interference, standing stability, deflection, and buckling.

Questions an assembly should be able to answer about itself before anyone cuts
metal:

* Do any two parts occupy the same space? (An IDE without this has no compiler
  error for the most basic mistake in a design.)
* Will it stand up, and how much margin is there before it tips?
* Do the members that carry load bend further than they should?
* Will a slender upright crush under compression before it yields?

The stability, deflection, and buckling results are closed-form engineering
estimates with their assumptions stated, not a finite-element analysis. They
are worth having because the alternative in this repository was the sentence
"not load-analysed".
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.spatial import ConvexHull, QhullError

from .assembly import Assembly
from .massprops import _inside, _union_mask, compute_mass_properties, inside_mesh
from .solids import Solid

#: Young's modulus, pascals. Nominal handbook values for the alloy or grade.
YOUNGS_MODULUS_PA: dict[str, float] = {
    "6063-T5 aluminium": 68.9e9,
    "6061-T6 aluminium": 68.9e9,
    "carbon steel": 200e9,
    "stainless A2": 193e9,
    "bearing steel": 210e9,
    "brass": 100e9,
    "PETG": 2.1e9,
    "PLA": 3.5e9,
    "ABS": 2.3e9,
    "nylon": 2.0e9,
    "birch plywood": 10.0e9,
    "MDF": 3.0e9,
    "electrical steel": 200e9,
    "NBR rubber": 0.01e9,
}

#: Deflection limit for a span, as a fraction of its length. L/360 is the
#: ordinary serviceability limit for a floor or a worktop.
DEFAULT_DEFLECTION_LIMIT = 1.0 / 360.0

#: Euler buckling: applied load must stay below P_cr / this factor. Three is
#: the ordinary handbook allowance for idealised end conditions and geometric
#: imperfections that the estimate does not model.
DEFAULT_BUCKLING_SAFETY_FACTOR = 3.0

#: Effective-length factor K in P_cr = π²EI/(K L)². K=1 is pinned–pinned.
DEFAULT_BUCKLING_END_CONDITION_K = 1.0


class InterferenceFinding(BaseModel):
    """Two parts occupying the same space."""

    model_config = ConfigDict(extra="forbid")

    instance_a: str
    instance_b: str
    penetration_volume_m3: float
    overlap_box_m: list[float]
    mated: bool
    passed: bool
    detail: str


class InterferenceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    passed: bool
    checked_pairs: int
    findings: list[InterferenceFinding] = Field(default_factory=list)
    tolerance_m3: float
    method: str = "aabb_broad_phase_then_point_sampling"

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class StabilityReport(BaseModel):
    """Static tipping margin from the support polygon."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    passed: bool
    mass_kg: float
    centre_of_mass_m: tuple[float, float, float]
    support_points: int
    support_polygon_area_m2: float
    margin_m: float
    #: Tilt angle at which the centre of mass leaves the support polygon.
    tipping_angle_deg: float
    detail: str
    #: False for a design that mounts to a host structure. The margin is still
    #: reported — it is useful to know how off-centre a module is — but it does
    #: not decide the verdict, because nothing was ever going to stand on it.
    applicable: bool = True

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["scope_note"] = (
            "Static rigid-body tipping about the support polygon edge. Assumes "
            "the floor does not slip and the structure does not deform."
        )
        return payload


class DeflectionFinding(BaseModel):
    """One horizontal member checked against a span limit."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    part_id: str
    span_m: float
    material: str
    youngs_modulus_pa: float
    second_moment_m4: float
    distributed_load_n: float
    deflection_m: float
    limit_m: float
    passed: bool


class DeflectionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    passed: bool
    applied_load_kg: float
    limit_ratio: str
    findings: list[DeflectionFinding] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["scope_note"] = (
            "Simply supported beam under a uniform load, delta = 5wL^4/384EI. "
            "Ignores joint stiffness, shear deflection, and load sharing "
            "between members, so it is indicative rather than a design "
            "calculation."
        )
        return payload


class BucklingFinding(BaseModel):
    """One vertical member checked against Euler critical load."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    part_id: str
    length_m: float
    material: str
    youngs_modulus_pa: float
    second_moment_m4: float
    end_condition_k: float
    critical_load_n: float
    applied_load_n: float
    safety_factor: float
    capacity_n: float
    utilization: float
    passed: bool


class BucklingReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    passed: bool
    applied_load_kg: float
    safety_factor: float
    end_condition_k: float
    findings: list[BucklingFinding] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["scope_note"] = (
            "Euler buckling P_cr = pi^2 E I_min / (K L)^2 with K="
            f"{self.end_condition_k:g} (pinned-pinned when K=1) and capacity "
            f"P_cr/{self.safety_factor:g}. Ignores eccentricity, residual "
            "stress, local plate buckling, and frame restraint, so it is "
            "indicative rather than a design calculation."
        )
        return payload


def _placed_solids(assembly: Assembly) -> dict[str, list[Solid]]:
    placements = assembly.solve()
    result: dict[str, list[Solid]] = {}
    for instance in assembly.instances:
        world = placements[instance.instance_id]
        result[instance.instance_id] = [
            solid.model_copy(
                update={"transform": world.compose(solid.transform)}
            )
            for solid in instance.part.solids
        ]
    return result


def _bounds(solids: list[Solid]) -> tuple[np.ndarray, np.ndarray]:
    """The extent of the material, which a cutter is not part of.

    A cut primitive is routinely modelled far longer than the stock it passes
    through, so including it here inflated a 16 mm frame deck to a 72 mm box
    and put every part bolted to it inside that box.
    """

    low = np.full(3, np.inf)
    high = np.full(3, -np.inf)
    for solid in solids:
        if solid.subtractive:
            continue
        solid_low, solid_high = solid.mesh().bounds()
        low = np.minimum(low, solid_low)
        high = np.maximum(high, solid_high)
    if not np.all(np.isfinite(low)):
        return np.zeros(3), np.zeros(3)
    return low, high


#: Whether a part's display tessellation is watertight, by part id and triangle
#: count. Deciding it walks every edge, and the answer cannot change for a given
#: part, so it is worked out once.
_CLOSED_MESH: dict[tuple[str, int], bool] = {}

#: Untransformed vertex and triangle arrays, by the same key. Converting the
#: stored lists costs more than the geometry test that follows it.
_MESH_ARRAYS: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}


def _modelled_mesh(instance: Any, placement: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """World-space triangles for a part whose real geometry was modelled.

    ``None`` when the part has only its primitive proxy, or when its mesh is
    not closed -- crossing parity through an open shell is meaningless, and
    guessing would be worse than falling back to the envelope.
    """

    part = instance.part
    mesh = getattr(part, "display_mesh", None)
    if mesh is None or not mesh.triangles:
        return None

    key = (part.id, len(mesh.triangles))
    closed = part.parameters.get("mesh_closed")
    if closed is None:
        closed = _CLOSED_MESH.get(key)
        if closed is None:
            from .features import _mesh_is_closed

            closed = bool(_mesh_is_closed(mesh))
            _CLOSED_MESH[key] = closed
    if not closed:
        return None

    # Transformed in numpy rather than through ``Mesh.transformed``: that
    # rebuilds a pydantic model with every vertex as a Python tuple, and this
    # runs on every pair of every interference check.
    cached = _MESH_ARRAYS.get(key)
    if cached is None:
        cached = mesh.as_arrays()
        _MESH_ARRAYS[key] = cached
    vertices, triangles = cached
    matrix = np.asarray(placement.matrix)
    return (vertices @ matrix[:3, :3].T + matrix[:3, 3], triangles)


@gated("analysis.check_interference")
def check_interference(
    assembly: Assembly,
    *,
    tolerance_m3: float = 2e-8,
    mated_tolerance_m3: float = 5e-7,
    samples: int = 4000,
    seed: int = 20260726,
) -> InterferenceReport:
    """Find pairs of parts that occupy the same space.

    Mated parts are allowed a larger tolerance: a screw shank inside a tapped
    hole is intended overlap, not a mistake. Anything beyond that is reported.

    Parts whose geometry was modelled are sampled against that geometry rather
    than against their primitive proxy. The proxy for a mount plate is one solid
    box -- pilot bore, clearance holes and all -- so asking it about fit said
    that a motor boss seated in its own pilot was interference. The only way
    past that was to leave the motor floating off its plate, which is how the
    drivetrain came to bolt a stepper to 50 mm of air.
    """

    placements = assembly.solve()
    placed = _placed_solids(assembly)
    meshes: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    boxes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for instance in assembly.instances:
        name = instance.instance_id
        arrays = _modelled_mesh(instance, placements[name])
        meshes[name] = arrays
        if arrays is not None and len(arrays[0]):
            boxes[name] = (arrays[0].min(axis=0), arrays[0].max(axis=0))
        else:
            boxes[name] = _bounds(placed[name])

    def occupied(name: str, points: np.ndarray) -> np.ndarray:
        arrays = meshes.get(name)
        if arrays is not None:
            return inside_mesh(arrays[0], arrays[1], points)
        # ``_union_mask`` applies cut primitives in declaration order. ORing
        # ``_inside`` over every solid instead treated each hole's cutter as
        # material, so a motor seated flush on a drilled pad read as 1400 mm3
        # of interference against the very holes it bolts through.
        return _union_mask(placed[name], points)

    mated_pairs = {
        frozenset({mate.child, mate.parent}) for mate in assembly.mates
    }
    # Contacts the design has declared legitimate. `Assembly.allowed_contacts`
    # existed as a field and nothing read it here, so a motor bolted to a boom
    # end and a clip clamped round a tube were reported as interference no
    # matter how the design described them — on one quadcopter, 37 findings of
    # which every single one was a part correctly seated against another. A
    # checker that cannot be told "these two are meant to touch" reports its
    # own noise, and a report that is mostly noise stops being read.
    mated_pairs |= {
        frozenset(pair) for pair in getattr(assembly, "allowed_contacts", ())
        if len(set(pair)) == 2
    }
    # Pairs joined by putting one part *through* the other. A shaft in a bore,
    # a hub clamped on a shaft, a screw in its tapped hole: the shared volume
    # is the joint, and its size is set by how long the shaft is, not by any
    # fixed allowance. A flat tolerance said a 12 mm shaft could share 500 mm3
    # with the pulley keyed to it and no more, so a pulley with any face width
    # to speak of read as interference with the shaft it drives.
    _HOLES = {"bore", "clearance_hole", "tapped_hole"}
    seated_pairs: set[frozenset[str]] = set()
    for mate in assembly.mates:
        try:
            kinds = {
                assembly._port(mate.parent, mate.parent_port).kind,
                assembly._port(mate.child, mate.child_port).kind,
            }
        except Exception:
            continue
        if kinds & _HOLES and kinds & (_HOLES | {"shaft"}):
            seated_pairs.add(frozenset({mate.child, mate.parent}))

    # A mate carrying a *declared* ISO 286 fit is an engineered joint, and its
    # shared volume is the engagement — that is what the fit is for. Reporting
    # it as interference meant the only way to pass the check was to hold mated
    # parts apart, which is exactly the design nobody can build. The fit itself
    # is judged by ``fits.analyse_fits``, which is where a press fit that
    # should have been a slip fit gets caught; here it only makes the pair
    # intentional.
    fit_pairs: dict[frozenset[str], dict[str, Any]] = {}
    try:
        from .fits import analyse_fits

        for item in analyse_fits(assembly).fits:
            if not item.declared:
                continue
            fit_pairs[frozenset({item.child, item.parent})] = {
                "designation": item.designation,
                "kind": item.kind,
                "minimum_clearance_m": item.minimum_clearance_m,
                "maximum_clearance_m": item.maximum_clearance_m,
            }
    except Exception:
        # A design with no dimensioned fits is the normal case, and a fits
        # module failure must not turn into a false interference verdict.
        fit_pairs = {}

    generator = np.random.default_rng(seed)
    findings: list[InterferenceFinding] = []
    names = [item.instance_id for item in assembly.instances]
    checked = 0

    for index, first in enumerate(names):
        for second in names[index + 1:]:
            low_a, high_a = boxes[first]
            low_b, high_b = boxes[second]
            low = np.maximum(low_a, low_b)
            high = np.minimum(high_a, high_b)
            if np.any(high <= low):
                continue
            checked += 1

            span = high - low
            box_volume = float(np.prod(span))
            pair = frozenset({first, second})
            mated = pair in mated_pairs
            seated = pair in seated_pairs
            limit = mated_tolerance_m3 if mated else tolerance_m3

            # Sample only as finely as the question needs. What is being asked
            # is whether the shared volume exceeds ``limit``; in an overlap box
            # a few times that size, a few hundred points settle it, and the
            # full count buys precision nobody reads. Sampling every pair at
            # 4000 made a mate check the slowest thing in the toolbox once fit
            # started being decided on real geometry.
            count = int(min(samples, max(256, 10.0 * box_volume / max(limit, 1e-12))))
            points = low + generator.random((count, 3)) * span
            in_a = occupied(first, points)
            hits = int(in_a.sum())
            if hits == 0:
                continue
            # Only the points already inside the first part can be inside both,
            # and in an overlap box that is mostly air there are few of them.
            # Testing the whole cloud against the second part as well was the
            # larger half of the cost of every mate check.
            both = int(occupied(second, points[in_a]).sum())
            if both == 0:
                continue

            volume = box_volume * both / count
            fit = fit_pairs.get(pair)
            passed = seated or fit is not None or volume <= limit
            if fit is not None:
                reason = (
                    f" across a declared {fit['designation']} "
                    f"{fit['kind']} fit "
                    f"({fit['minimum_clearance_m'] * 1e6:+.0f} to "
                    f"{fit['maximum_clearance_m'] * 1e6:+.0f} µm); the "
                    "engagement is the joint"
                )
            elif seated:
                reason = " where one part is seated in the other"
            elif mated:
                reason = " between mated parts"
            else:
                reason = ""
            findings.append(
                InterferenceFinding(
                    instance_a=first,
                    instance_b=second,
                    penetration_volume_m3=volume,
                    overlap_box_m=[round(float(value), 5) for value in span],
                    mated=mated,
                    passed=passed,
                    detail=f"{volume * 1e9:.1f} mm^3 of shared volume{reason}",
                )
            )

    return InterferenceReport(
        assembly_id=assembly.id,
        passed=all(item.passed for item in findings),
        checked_pairs=checked,
        findings=sorted(
            findings, key=lambda item: -item.penetration_volume_m3
        ),
        tolerance_m3=tolerance_m3,
    )


@gated("analysis.check_stability")
def check_stability(
    assembly: Assembly,
    *,
    contact_tolerance_m: float = 0.004,
    minimum_margin_m: float = 0.020,
    samples: int = 40_000,
) -> StabilityReport:
    """Will it stand, and how far can it lean before it tips?"""

    placed = _placed_solids(assembly)
    all_solids = [solid for solids in placed.values() for solid in solids]
    properties = compute_mass_properties(all_solids, samples=samples)

    low, _ = _bounds(all_solids)
    floor = float(low[2])

    # Support points: mesh vertices within a tolerance of the lowest plane.
    contacts: list[tuple[float, float]] = []
    for solid in all_solids:
        mesh = solid.mesh()
        if not mesh.vertices:
            continue
        points, _ = mesh.as_arrays()
        touching = points[points[:, 2] <= floor + contact_tolerance_m]
        contacts.extend((float(p[0]), float(p[1])) for p in touching)

    centre = properties.centre_of_mass_m
    if len(contacts) < 3:
        return StabilityReport(
            assembly_id=assembly.id,
            passed=False,
            mass_kg=properties.mass_kg,
            centre_of_mass_m=centre,
            support_points=len(contacts),
            support_polygon_area_m2=0.0,
            margin_m=0.0,
            tipping_angle_deg=0.0,
            detail="fewer than three ground contacts; nothing to stand on",
        )

    array = np.asarray(contacts, dtype=float)
    try:
        hull = ConvexHull(array)
    except QhullError:
        return StabilityReport(
            assembly_id=assembly.id,
            passed=False,
            mass_kg=properties.mass_kg,
            centre_of_mass_m=centre,
            support_points=len(contacts),
            support_polygon_area_m2=0.0,
            margin_m=0.0,
            tipping_angle_deg=0.0,
            detail="ground contacts are collinear; the base has no width",
        )

    vertices = array[hull.vertices]
    point = np.array(centre[:2])
    # Signed distance to the nearest hull edge; negative means outside.
    margin = math.inf
    inside = True
    count = len(vertices)
    for index in range(count):
        a = vertices[index]
        b = vertices[(index + 1) % count]
        edge = b - a
        length = float(np.linalg.norm(edge))
        if length < 1e-12:
            continue
        normal = np.array([edge[1], -edge[0]]) / length
        distance = float(np.dot(point - a, normal))
        if distance > 0:
            inside = False
        margin = min(margin, -distance)

    height = max(centre[2] - floor, 1e-6)
    tipping_angle = math.degrees(math.atan2(max(margin, 0.0), height))
    applicable = assembly.free_standing
    passed = (inside and margin >= minimum_margin_m) if applicable else True

    return StabilityReport(
        assembly_id=assembly.id,
        passed=passed,
        applicable=applicable,
        mass_kg=properties.mass_kg,
        centre_of_mass_m=centre,
        support_points=len(contacts),
        support_polygon_area_m2=float(hull.volume),
        margin_m=float(margin),
        tipping_angle_deg=tipping_angle,
        detail=(
            (
                f"centre of mass is {margin * 1000:.0f} mm inside the support "
                f"polygon; tips at {tipping_angle:.1f} degrees"
                if inside
                else "centre of mass lies outside the support polygon"
            )
            if applicable
            else (
                "mounts to a host structure, so standing stability is not "
                f"judged; its centre of mass sits {abs(margin) * 1000:.0f} mm "
                f"{'inside' if inside else 'outside'} its own footprint"
            )
        ),
    )


def _section_moments_m4(
    solids: list[Solid], axis: int, samples: int = 30_000, seed: int = 7
) -> tuple[float, float, float]:
    """Second moments about both lateral axes, and the member's length.

    Slices perpendicular to ``axis`` at the section midpoint. Returns
    ``(I_about_lateral0, I_about_lateral1, length_m)`` where lateral axes are
    the two coordinates that are not ``axis``, in ascending index order.
    """

    low, high = _bounds(solids)
    length = float(high[axis] - low[axis])
    lateral = [index for index in range(3) if index != axis]

    mid = (low[axis] + high[axis]) / 2.0
    span = high - low
    generator = np.random.default_rng(seed)
    points = low + generator.random((samples, 3)) * span
    points[:, axis] = mid

    mask = np.zeros(samples, dtype=bool)
    for solid in solids:
        mask |= _inside(solid, points)
    if not mask.any():
        return 0.0, 0.0, length

    section = points[mask][:, lateral]
    cell = float(span[lateral[0]] * span[lateral[1]]) / samples
    centroid = section.mean(axis=0)
    about_0 = float(((section[:, 1] - centroid[1]) ** 2).sum() * cell)
    about_1 = float(((section[:, 0] - centroid[0]) ** 2).sum() * cell)
    return about_0, about_1, length


def _second_moment_m4(
    solids: list[Solid], axis: int, samples: int = 30_000, seed: int = 7
) -> tuple[float, float]:
    """Second moment for gravity bending of a horizontal member, and length.

    For a beam along X or Y the second lateral coordinate is Z, so this returns
    the I that resists vertical deflection — the same quantity the original
    single-axis helper computed.
    """

    _about_0, about_1, length = _section_moments_m4(
        solids, axis, samples=samples, seed=seed
    )
    return about_1, length


def _min_second_moment_m4(
    solids: list[Solid], axis: int, samples: int = 30_000, seed: int = 7
) -> tuple[float, float]:
    """Smaller principal second moment of a cross-section, and member length."""

    about_0, about_1, length = _section_moments_m4(
        solids, axis, samples=samples, seed=seed
    )
    return min(about_0, about_1), length


@gated("analysis.check_deflection")
def check_deflection(
    assembly: Assembly,
    *,
    applied_load_kg: float = 30.0,
    limit_ratio: float = DEFAULT_DEFLECTION_LIMIT,
    minimum_span_m: float = 0.150,
) -> DeflectionReport:
    """Check horizontal load-carrying members against a span/limit ratio.

    The applied load is shared equally between qualifying members, which is a
    simplification: a real frame distributes load by stiffness.
    """

    placed = _placed_solids(assembly)
    candidates: list[tuple[str, str, int, list[Solid], float]] = []
    for instance in assembly.instances:
        solids = placed[instance.instance_id]
        if instance.part.category not in {"structure", "panel"}:
            continue
        low, high = _bounds(solids)
        span = high - low
        axis = int(np.argmax(span))
        if axis == 2 or float(span[axis]) < minimum_span_m:
            continue  # vertical members carry compression, not bending here
        candidates.append(
            (instance.instance_id, instance.part.id, axis, solids,
             float(span[axis]))
        )

    findings: list[DeflectionFinding] = []
    if candidates:
        share = applied_load_kg * 9.81 / len(candidates)
        for instance_id, part_id, axis, solids, _span in candidates:
            material = next(
                (solid.material for solid in solids), "6063-T5 aluminium"
            )
            modulus = YOUNGS_MODULUS_PA.get(material, 68.9e9)
            second_moment, length = _second_moment_m4(solids, axis)
            if second_moment <= 0:
                continue
            deflection = (
                5 * share * length**3 / (384 * modulus * second_moment)
            )
            limit = length * limit_ratio
            findings.append(
                DeflectionFinding(
                    instance_id=instance_id,
                    part_id=part_id,
                    span_m=length,
                    material=material,
                    youngs_modulus_pa=modulus,
                    second_moment_m4=second_moment,
                    distributed_load_n=share,
                    deflection_m=deflection,
                    limit_m=limit,
                    passed=deflection <= limit,
                )
            )

    return DeflectionReport(
        assembly_id=assembly.id,
        passed=all(item.passed for item in findings),
        applied_load_kg=applied_load_kg,
        limit_ratio=f"L/{int(round(1 / limit_ratio))}",
        findings=sorted(findings, key=lambda item: -item.deflection_m),
    )


@gated("analysis.check_buckling")
def check_buckling(
    assembly: Assembly,
    *,
    applied_load_kg: float = 30.0,
    safety_factor: float = DEFAULT_BUCKLING_SAFETY_FACTOR,
    end_condition_k: float = DEFAULT_BUCKLING_END_CONDITION_K,
    minimum_length_m: float = 0.150,
) -> BucklingReport:
    """Check vertical compression members against Euler critical load.

    Complements :func:`check_deflection`, which skips verticals. The applied
    load is shared equally between qualifying uprights — a real frame shares
    by stiffness and path, which this does not model.
    """

    if safety_factor <= 0:
        raise ValueError("safety_factor must be positive")
    if end_condition_k <= 0:
        raise ValueError("end_condition_k must be positive")

    placed = _placed_solids(assembly)
    candidates: list[tuple[str, str, list[Solid]]] = []
    for instance in assembly.instances:
        solids = placed[instance.instance_id]
        if instance.part.category not in {"structure", "panel"}:
            continue
        low, high = _bounds(solids)
        span = high - low
        axis = int(np.argmax(span))
        if axis != 2 or float(span[2]) < minimum_length_m:
            continue  # horizontals bend; short stubs are not columns here
        candidates.append((instance.instance_id, instance.part.id, solids))

    findings: list[BucklingFinding] = []
    if candidates:
        share = applied_load_kg * 9.81 / len(candidates)
        for instance_id, part_id, solids in candidates:
            material = next(
                (solid.material for solid in solids), "6063-T5 aluminium"
            )
            modulus = YOUNGS_MODULUS_PA.get(material, 68.9e9)
            second_moment, length = _min_second_moment_m4(solids, axis=2)
            if second_moment <= 0 or length <= 0:
                continue
            effective = end_condition_k * length
            critical = (
                (math.pi ** 2) * modulus * second_moment / (effective ** 2)
            )
            capacity = critical / safety_factor
            utilization = share / capacity if capacity > 0 else math.inf
            findings.append(
                BucklingFinding(
                    instance_id=instance_id,
                    part_id=part_id,
                    length_m=length,
                    material=material,
                    youngs_modulus_pa=modulus,
                    second_moment_m4=second_moment,
                    end_condition_k=end_condition_k,
                    critical_load_n=critical,
                    applied_load_n=share,
                    safety_factor=safety_factor,
                    capacity_n=capacity,
                    utilization=utilization,
                    passed=share <= capacity,
                )
            )

    return BucklingReport(
        assembly_id=assembly.id,
        passed=all(item.passed for item in findings),
        applied_load_kg=applied_load_kg,
        safety_factor=safety_factor,
        end_condition_k=end_condition_k,
        findings=sorted(findings, key=lambda item: -item.utilization),
    )


@gated("physical_agent.hardware.analysis.analyse")
def analyse(
    assembly: Assembly, *, applied_load_kg: float = 30.0
) -> dict[str, Any]:
    """Run every design rule and summarise."""

    interference = check_interference(assembly)
    stability = check_stability(assembly)
    deflection = check_deflection(assembly, applied_load_kg=applied_load_kg)
    buckling = check_buckling(assembly, applied_load_kg=applied_load_kg)
    # Pose balance is pose-aware static CoM-over-support. Rest-pose
    # check_stability already covers free-standing furniture at the drawn pose;
    # this answer is reported for free-standing designs so a later commanded
    # pose can be judged without promoting it to validated dynamics.
    if assembly.free_standing:
        from .mechanics import pose_balance

        pose = pose_balance(assembly, samples=8_000)
    else:
        pose = {
            "assembly_id": assembly.id,
            "applicable": False,
            "passed": True,
            "balanced": True,
            "fidelity": "estimated",
            "joint_pose": {},
            "note": (
                "mounts to a host structure; pose balance is not judged "
                "(static criterion, estimated)"
            ),
        }
    return {
        "assembly_id": assembly.id,
        "passed": (
            interference.passed
            and stability.passed
            and deflection.passed
            and buckling.passed
            and bool(pose.get("passed", True))
        ),
        "interference": interference.as_dict(),
        "stability": stability.as_dict(),
        "deflection": deflection.as_dict(),
        "buckling": buckling.as_dict(),
        "pose_balance": pose,
        "human_review_status": "required",
        "physical_validation": False,
    }


__all__ = [
    "DEFAULT_BUCKLING_END_CONDITION_K",
    "DEFAULT_BUCKLING_SAFETY_FACTOR",
    "DEFAULT_DEFLECTION_LIMIT",
    "YOUNGS_MODULUS_PA",
    "BucklingFinding",
    "BucklingReport",
    "DeflectionFinding",
    "DeflectionReport",
    "InterferenceFinding",
    "InterferenceReport",
    "StabilityReport",
    "analyse",
    "check_buckling",
    "check_deflection",
    "check_interference",
    "check_stability",
]
