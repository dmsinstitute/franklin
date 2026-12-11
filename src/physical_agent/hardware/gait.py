"""Gait generation for floating-base machines, with no morphology in it.

The balance controller in :mod:`wbc` holds a machine up where it stands. The
schedule verifier in :mod:`contact_schedule` grades a sequence of support
phases somebody else wrote. Between them was the thing that decides *where the
feet go and when* — so "can this machine walk?" had no path to an answer, in
the same way "will it stand?" had none before the controller existed.

This is that piece, and like the structure compiler it contains no robot. A
biped, quadruped and hexapod differ here only in how many limbs the assembly
turns out to have and where they sit on the body. Everything else is one set of
laws:

**Which links are feet** is discovered, not declared. A contact limb is a leaf
of the kinematic tree whose lowest geometry sits in the band nearest the floor
in the nominal pose. A machine with two such leaves is a biped by consequence,
not by configuration.

**Which limbs swing together** comes from geometry through a single rule:
``(longitudinal_rank + lateral_side) % 2``. Rank limbs front-to-back, split
them left of centreline and right of it, and alternate. For two limbs that is
left-then-right; for four it selects the diagonal pairs, which is the trot; for
six it selects the alternating tripod. Those are the gaits animals use, and
they fall out of one expression rather than three tables — which matters,
because a table only covers the morphologies somebody thought of.

**Where a foot lands** is the Raibert law: the hip travels at the commanded
velocity, and the foot is placed half a stance period ahead of where the hip
will be at mid-stance, so that over one stance the body passes over the foot
symmetrically. Add the capture-point term ``v/ω`` and the same expression also
places a step that arrests a disturbance.

**Whether the gait is any good** is not asserted. A plan is a hypothesis about
timing; it is graded by support-polygon geometry at every sample, and the
grading distinguishes the two regimes honestly. Below a duty factor of
``1 - 1/limbs`` there is no instant with enough feet down for static support,
so the machine is falling forwards on purpose between footfalls and only a
dynamic criterion means anything. Reporting a static margin there would be
reporting a number that does not govern.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from .assembly import Assembly

#: Standard gravity, for the linear inverted pendulum's natural frequency.
GRAVITY_M_S2 = 9.80665

#: A leaf whose lowest point is within this of the lowest point of all leaves
#: counts as touching the same floor. Wide enough to admit feet that differ by
#: a sole thickness, narrow enough to exclude a hand hanging at knee height.
GROUND_BAND_M = 0.12

#: Below this a support polygon is a point or a line: it has no interior, so
#: "inside the polygon" is not a question with an answer.
DEGENERATE_AREA_M2 = 1e-6


@dataclass(frozen=True)
class Limb:
    """One contact limb: what to move, and where it hangs off the body."""

    name: str
    #: The instance whose position the planner commands.
    tip_instance: str
    #: Tip position in the nominal pose, world frame. The plan is expressed as
    #: displacements from here, so the planner never needs to know where inside
    #: the foot the sole is.
    nominal_tip_m: tuple[float, float, float]
    #: Tip position relative to the body centroid, used only for grouping and
    #: for the nominal stance the Raibert law places steps around.
    body_offset_m: tuple[float, float, float]
    #: Half-extents of the contact patch, from the tip link's own geometry. A
    #: foot is a surface, not a point: a flat sole holds a machine up on its own
    #: and a ball-ended leg does not, and that difference is the whole reason a
    #: biped can stand on one leg. Treating every contact as a point makes any
    #: single-support instant ungradeable, because a point has no interior for
    #: the centre of mass to be inside of.
    contact_half_extents_m: tuple[float, float] = (0.01, 0.01)

    @property
    def longitudinal(self) -> float:
        return self.body_offset_m[0]

    @property
    def lateral(self) -> float:
        return self.body_offset_m[1]


@dataclass(frozen=True)
class GaitPattern:
    """When each limb is on the ground, as fractions of one cycle."""

    name: str
    #: Fraction of the cycle a limb spends in stance. 1.0 is standing still.
    duty_factor: float
    cycle_time_s: float
    #: Limb name -> phase at which its stance begins, in [0, 1).
    phase_offsets: dict[str, float]

    def in_stance(self, limb: str, phase: float) -> bool:
        """Is this limb loaded at this point in the cycle?"""

        start = self.phase_offsets[limb]
        # Stance wraps past the end of the cycle, so compare in a frame where
        # this limb's touchdown is at zero.
        return ((phase - start) % 1.0) < self.duty_factor

    @property
    def statically_supportable(self) -> bool:
        """Whether some instant could lack the feet for static support.

        With ``n`` limbs at duty ``d`` the expected number down is ``n*d``. Three
        non-collinear contacts are the minimum for a static support polygon with
        an interior, so ``n*d < 3`` means the machine must be caught dynamically.
        """

        return len(self.phase_offsets) * self.duty_factor >= 3.0


@dataclass
class Foothold:
    """One placement of one limb: where it lands and how long it stays."""

    limb: str
    index: int
    touchdown_s: float
    liftoff_s: float
    position_m: tuple[float, float, float]


@dataclass
class GaitPlan:
    """A timed hypothesis about walking, and how it was arrived at."""

    pattern: GaitPattern
    limbs: list[Limb]
    footholds: list[Foothold]
    #: Sampled body path, world frame.
    body_path_m: list[tuple[float, float, float]]
    sample_times_s: list[float]
    #: Per sample, which limbs are loaded.
    stance_sets: list[tuple[str, ...]]
    #: Per sample, commanded tip position for every limb.
    tip_targets_m: list[dict[str, tuple[float, float, float]]]
    velocity_m_s: tuple[float, float]
    step_height_m: float
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------- #
# discovery: what is a foot, without being told
# --------------------------------------------------------------------- #


def _leaf_instances(assembly: Assembly) -> list[str]:
    """Instances that are nobody's parent in the mate tree."""

    parents: set[str] = set()
    children: set[str] = set()
    for mate in assembly.mates:
        parents.add(str(mate.parent))
        children.add(str(mate.child))
    every = {instance.instance_id for instance in assembly.instances}
    # A leaf is a link that is somebody's child and nobody's parent. A machine
    # with one link has no leaves by this definition and also cannot walk.
    return sorted(every & children - parents)


def _contact_patch(assembly: Assembly, instance_id: str) -> tuple[float, float]:
    """The ground footprint of a tip link, from its own solids.

    Read off the geometry rather than declared, so a foot that gets wider in
    CAD gets a wider support polygon here without anyone restating it.
    """

    try:
        part = assembly.instance(instance_id).part
    except Exception:
        return (0.01, 0.01)
    half_x = half_y = 0.0
    for solid in getattr(part, "solids", []) or []:
        if getattr(solid, "operation", "add") == "cut":
            continue
        size = getattr(solid, "size_m", None)
        radius = getattr(solid, "radius_m", None)
        if size is not None:
            half_x = max(half_x, abs(float(size[0])) / 2.0)
            half_y = max(half_y, abs(float(size[1])) / 2.0)
        elif radius is not None:
            half_x = max(half_x, abs(float(radius)))
            half_y = max(half_y, abs(float(radius)))
    return (max(half_x, 0.005), max(half_y, 0.005))


@gated("physical_agent.hardware.gait.discover_limbs")
def discover_limbs(assembly: Assembly, *,
                   ground_band_m: float = GROUND_BAND_M) -> list[Limb]:
    """Find the contact limbs by looking at the machine, not its name.

    Returns them ordered front-to-back then left-to-right, which is the order
    the grouping rule expects and the order a person would read them in.
    """

    world = assembly.solve(None)
    leaves = _leaf_instances(assembly)
    if not leaves:
        return []

    heights = {leaf: float(world[leaf].position_m[2]) for leaf in leaves}
    floor = min(heights.values())
    touching = [leaf for leaf in leaves
                if heights[leaf] - floor <= ground_band_m]

    positions = {leaf: tuple(float(v) for v in world[leaf].position_m)
                 for leaf in touching}
    patches = {leaf: _contact_patch(assembly, leaf) for leaf in touching}
    # The body centroid the offsets are measured from is the mean of the
    # contacts themselves. Using the root link instead would make the grouping
    # depend on where somebody chose to put the origin.
    centre = tuple(
        sum(positions[leaf][axis] for leaf in touching) / len(touching)
        for axis in range(3)) if touching else (0.0, 0.0, 0.0)

    limbs = [
        Limb(name=leaf, tip_instance=leaf,
             nominal_tip_m=positions[leaf],  # type: ignore[arg-type]
             body_offset_m=tuple(positions[leaf][axis] - centre[axis]
                                 for axis in range(3)),  # type: ignore[arg-type]
             contact_half_extents_m=patches[leaf])
        for leaf in touching
    ]
    return sorted(limbs, key=lambda limb: (-limb.longitudinal, -limb.lateral))


# --------------------------------------------------------------------- #
# patterns
# --------------------------------------------------------------------- #


def _longitudinal_rank(limbs: Sequence[Limb],
                       tolerance_m: float = 0.05) -> dict[str, int]:
    """Number the limbs front to back, tying limbs at the same station.

    A quadruped has two stations and a hexapod three. Ties matter: a left and
    right foot at the same station must share a rank or the alternation rule
    puts them in the same group and the machine tries to lift both.
    """

    ordered = sorted(limbs, key=lambda limb: -limb.longitudinal)
    ranks: dict[str, int] = {}
    rank = 0
    previous: float | None = None
    for limb in ordered:
        if previous is not None and abs(limb.longitudinal - previous) > tolerance_m:
            rank += 1
        ranks[limb.name] = rank
        previous = limb.longitudinal
    return ranks


def alternating_pattern(limbs: Sequence[Limb], *, duty_factor: float = 0.6,
                        cycle_time_s: float = 1.0) -> GaitPattern:
    """The two-group gait for any morphology, from one expression.

    ``(longitudinal_rank + lateral_side) % 2``: rank limbs front to back, note
    which side of the centreline each is on, alternate. Two limbs give
    left-then-right. Four give the diagonal pairs — a trot. Six give the
    alternating tripod. No table, so a morphology nobody anticipated is still
    handled.
    """

    ranks = _longitudinal_rank(limbs)
    offsets: dict[str, float] = {}
    for limb in limbs:
        side = 0 if limb.lateral >= 0.0 else 1
        offsets[limb.name] = 0.5 * ((ranks[limb.name] + side) % 2)
    groups = len({round(v, 6) for v in offsets.values()})
    return GaitPattern(
        name=f"alternating ({len(limbs)} limbs, {groups} group(s))",
        duty_factor=duty_factor, cycle_time_s=cycle_time_s,
        phase_offsets=offsets)


def wave_pattern(limbs: Sequence[Limb], *, duty_factor: float | None = None,
                 cycle_time_s: float = 1.5) -> GaitPattern:
    """One limb at a time, evenly spread — the most statically stable gait.

    The default duty is ``1 - 1/n``, which is exactly the value at which one
    limb is in swing at any instant and every other limb is down. Asking for
    less makes it dynamic; asking for more makes limbs overlap in swing for no
    benefit.
    """

    count = len(limbs)
    duty = duty_factor if duty_factor is not None else max(1.0 - 1.0 / count,
                                                           0.5)
    offsets = {limb.name: (index / count) % 1.0
               for index, limb in enumerate(limbs)}
    return GaitPattern(name=f"wave ({count} limbs)", duty_factor=duty,
                       cycle_time_s=cycle_time_s, phase_offsets=offsets)


def suggest_pattern(limbs: Sequence[Limb], **kwargs: Any) -> GaitPattern:
    """The gait a machine of this shape can actually hold up.

    Two or three limbs cannot keep three feet down while lifting one, so they
    get the alternating gait and must be caught dynamically. Four or more get
    the wave gait, which never leaves them statically unsupported.
    """

    if len(limbs) <= 3:
        return alternating_pattern(limbs, **kwargs)
    return wave_pattern(limbs, **kwargs)


# --------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------- #


def _swing_height(progress: float, height: float) -> float:
    """A lift that starts and ends at zero with zero vertical velocity.

    ``sin^2`` rather than a parabola: the parabola arrives at the ground with
    finite downward speed, which is a stamp rather than a step and shows up in
    the contact solver as an impulse the friction cone cannot take.
    """

    return height * math.sin(math.pi * min(max(progress, 0.0), 1.0)) ** 2


@gated("gait.plan_gait")
def plan_gait(assembly: Assembly, *,
              velocity_m_s: tuple[float, float] = (0.2, 0.0),
              cycles: float = 2.0,
              pattern: GaitPattern | None = None,
              limbs: Sequence[Limb] | None = None,
              step_height_m: float = 0.05,
              samples_per_cycle: int = 40,
              body_height_m: float | None = None,
              capture_gain: float = 1.0,
              sway_gain: float = 0.9) -> GaitPlan:
    """Place footholds and sample the body and tip trajectories they imply.

    The body is commanded to travel at ``velocity_m_s``. Each foot is placed
    where the Raibert law says it must go for the body to pass over it
    symmetrically: half a stance period of travel ahead of the hip's position at
    mid-stance, plus the capture-point term that makes the same expression
    arrest a disturbance rather than only sustain a cruise.
    """

    found = list(limbs) if limbs is not None else discover_limbs(assembly)
    if len(found) < 2:
        raise ValueError(
            "a gait needs at least two contact limbs; this assembly presents "
            f"{len(found)}. A machine with one foot does not walk, and one "
            "with none is not free-standing.")

    gait = pattern or suggest_pattern(found)
    notes: list[str] = []

    height = body_height_m
    if height is None:
        # The pendulum height is the body's mass above the feet, and it sets
        # omega, which sets every step length. Measuring it from the machine
        # rather than assuming a constant is what lets one planner drive a
        # 1.7 m biped and a 0.3 m quadruped without being told which it has.
        world = assembly.solve(None)
        foot_z = sum(limb.nominal_tip_m[2] for limb in found) / len(found)
        masses = [(instance.instance_id,
                   float(getattr(instance.part, "mass_kg", 0.0) or 0.0))
                  for instance in assembly.instances]
        total = sum(mass for _, mass in masses)
        if total > 0:
            body_z = sum(float(world[name].position_m[2]) * mass
                         for name, mass in masses) / total
        else:
            body_z = sum(float(world[name].position_m[2])
                         for name, _ in masses) / max(len(masses), 1)
        height = max(body_z - foot_z, 0.05)

    omega = math.sqrt(GRAVITY_M_S2 / max(height, 0.05))
    stance_time = gait.duty_factor * gait.cycle_time_s
    velocity = (float(velocity_m_s[0]), float(velocity_m_s[1]))

    # Raibert placement plus the capture term. At steady state the second term
    # is the whole of the difference between a step that sustains the motion
    # and one that stops it.
    lead = (0.5 * stance_time * velocity[0]
            + capture_gain * velocity[0] / omega,
            0.5 * stance_time * velocity[1]
            + capture_gain * velocity[1] / omega)

    total_time = gait.cycle_time_s * cycles
    step_count = max(1, int(math.ceil(cycles)))

    footholds: list[Foothold] = []
    for limb in found:
        start_phase = gait.phase_offsets[limb.name]
        # Indices start below zero on purpose. At t=0 a limb that is already
        # loaded was placed by a touchdown in the past, and its foothold is
        # therefore *behind* the body. Starting at zero puts every foothold
        # ahead of a body that has not moved yet, which reads as the machine
        # standing behind its own feet — a support polygon it is falling out of
        # before the first step.
        for index in range(-2, step_count + 1):
            touchdown = (start_phase + index) * gait.cycle_time_s
            if touchdown > total_time + gait.cycle_time_s:
                break
            mid_stance = touchdown + 0.5 * stance_time
            footholds.append(Foothold(
                limb=limb.name, index=index,
                touchdown_s=touchdown, liftoff_s=touchdown + stance_time,
                position_m=(limb.nominal_tip_m[0] + velocity[0] * mid_stance
                            + lead[0] - 0.5 * stance_time * velocity[0],
                            limb.nominal_tip_m[1] + velocity[1] * mid_stance
                            + lead[1] - 0.5 * stance_time * velocity[1],
                            limb.nominal_tip_m[2])))

    by_limb: dict[str, list[Foothold]] = {limb.name: [] for limb in found}
    for hold in footholds:
        by_limb[hold.limb].append(hold)
    for holds in by_limb.values():
        holds.sort(key=lambda h: h.touchdown_s)

    sample_count = max(2, int(samples_per_cycle * cycles))
    times = [total_time * index / (sample_count - 1)
             for index in range(sample_count)]

    body_path: list[tuple[float, float, float]] = []
    stance_sets: list[tuple[str, ...]] = []
    tip_targets: list[dict[str, tuple[float, float, float]]] = []

    for now in times:
        phase = (now / gait.cycle_time_s) % 1.0

        loaded: list[str] = []
        targets: dict[str, tuple[float, float, float]] = {}
        for limb in found:
            holds = by_limb[limb.name]
            standing = gait.in_stance(limb.name, phase)
            # The foothold governing this instant is the last one touched down.
            current = None
            for hold in holds:
                if hold.touchdown_s <= now:
                    current = hold
            if current is None:
                current = holds[0]
            following = next((h for h in holds
                              if h.touchdown_s > current.touchdown_s), current)

            if standing:
                loaded.append(limb.name)
                targets[limb.name] = current.position_m
            else:
                span = max(following.touchdown_s - current.liftoff_s, 1e-6)
                progress = min(max((now - current.liftoff_s) / span, 0.0), 1.0)
                targets[limb.name] = (
                    current.position_m[0] + progress
                    * (following.position_m[0] - current.position_m[0]),
                    current.position_m[1] + progress
                    * (following.position_m[1] - current.position_m[1]),
                    current.position_m[2]
                    + _swing_height(progress, step_height_m))
        # The body does not travel down the centreline. It moves over whichever
        # feet are currently down — which is why a walking biped rolls side to
        # side, and why a crawling quadruped shifts its body across the support
        # triangle before it picks a foot up. Without this the centre of mass
        # sits on the centreline while the machine stands on one foot beside
        # it, and the plan is infeasible by exactly the distance from the
        # centreline to the inner edge of that foot.
        nominal = (velocity[0] * now, velocity[1] * now)
        if loaded:
            support_y = sum(targets[name][1] for name in loaded) / len(loaded)
            support_x = sum(targets[name][0] for name in loaded) / len(loaded)
        else:
            support_x, support_y = nominal
        body_path.append((
            nominal[0] + sway_gain * (support_x - nominal[0]) * 0.0,
            nominal[1] + sway_gain * (support_y - nominal[1]),
            height))

        stance_sets.append(tuple(loaded))
        tip_targets.append(targets)

    if not gait.statically_supportable:
        notes.append(
            f"{len(found)} limbs at duty {gait.duty_factor:.2f} average "
            f"{len(found) * gait.duty_factor:.1f} feet down, below the three a "
            "static support polygon needs. This gait is dynamic by "
            "construction and a static margin does not govern it.")
    if any(not names for names in stance_sets):
        notes.append(
            "the schedule contains a flight phase with no limb loaded; the "
            "machine is ballistic there and the contact solver has nothing to "
            "push against.")

    return GaitPlan(pattern=gait, limbs=found, footholds=footholds,
                    body_path_m=body_path, sample_times_s=times,
                    stance_sets=stance_sets, tip_targets_m=tip_targets,
                    velocity_m_s=velocity, step_height_m=step_height_m,
                    notes=notes)


# --------------------------------------------------------------------- #
# grading
# --------------------------------------------------------------------- #


def _polygon_area(points: Sequence[tuple[float, float]]) -> float:
    if len(points) < 3:
        return 0.0
    ordered = _convex_hull(points)
    total = 0.0
    for index in range(len(ordered)):
        x1, y1 = ordered[index]
        x2, y2 = ordered[(index + 1) % len(ordered)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2.0


def _convex_hull(points: Sequence[tuple[float, float]]
                 ) -> list[tuple[float, float]]:
    unique = sorted(set(points))
    if len(unique) < 3:
        return list(unique)

    def cross(o, a, b) -> float:
        return ((a[0] - o[0]) * (b[1] - o[1])
                - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[tuple[float, float]] = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper: list[tuple[float, float]] = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    return lower[:-1] + upper[:-1]


def _margin_to_polygon(point: tuple[float, float],
                       polygon: Sequence[tuple[float, float]]) -> float:
    """Signed distance into the polygon; negative outside."""

    hull = _convex_hull(polygon)
    if len(hull) < 3:
        return -float("inf")
    best = float("inf")
    inside = True
    for index in range(len(hull)):
        x1, y1 = hull[index]
        x2, y2 = hull[(index + 1) % len(hull)]
        edge = (x2 - x1, y2 - y1)
        length = math.hypot(*edge)
        if length < 1e-12:
            continue
        normal = (edge[1] / length, -edge[0] / length)
        offset = ((point[0] - x1) * normal[0] + (point[1] - y1) * normal[1])
        if offset > 0:
            inside = False
        best = min(best, abs(offset))
    return best if inside else -best


@gated("physical_agent.hardware.gait.evaluate")
def evaluate(plan: GaitPlan) -> dict[str, Any]:
    """Grade a plan on the criterion that actually governs it.

    A statically supportable gait is graded on whether the body's ground
    projection stays inside the support polygon. A dynamic gait is graded on
    whether the capture point does — because for a machine that is deliberately
    falling between footfalls, the centre of mass leaving the polygon is the
    gait working, and only the capture point leaving it is the gait failing.
    """

    static = plan.pattern.statically_supportable
    omega = math.sqrt(GRAVITY_M_S2 / max(plan.body_path_m[0][2], 0.05))

    margins: list[float] = []
    areas: list[float] = []
    worst_at = 0.0
    worst = float("inf")
    unsupported: list[float] = []

    for index, now in enumerate(plan.sample_times_s):
        loaded = plan.stance_sets[index]
        extents = {limb.name: limb.contact_half_extents_m for limb in plan.limbs}
        polygon = []
        for name in loaded:
            centre_x = plan.tip_targets_m[index][name][0]
            centre_y = plan.tip_targets_m[index][name][1]
            half_x, half_y = extents[name]
            polygon.extend([(centre_x - half_x, centre_y - half_y),
                            (centre_x + half_x, centre_y - half_y),
                            (centre_x + half_x, centre_y + half_y),
                            (centre_x - half_x, centre_y + half_y)])
        area = _polygon_area(polygon)
        areas.append(area)
        if not loaded:
            unsupported.append(now)
            continue

        body = plan.body_path_m[index]
        if static:
            probe = (body[0], body[1])
        else:
            probe = (body[0] + plan.velocity_m_s[0] / omega,
                     body[1] + plan.velocity_m_s[1] / omega)
        margin = _margin_to_polygon(probe, polygon)
        margins.append(margin)
        if margin < worst:
            worst, worst_at = margin, now

    criterion = ("centre of mass inside the support polygon" if static
                 else "capture point inside the support polygon")
    degenerate = sum(1 for area in areas if area < DEGENERATE_AREA_M2)
    ok = bool(margins) and worst > 0.0 and not unsupported

    if not margins:
        detail = "no sample had a loaded limb; nothing was supported at any point"
    elif unsupported:
        detail = (f"{len(unsupported)} sample(s) had no limb loaded, first at "
                  f"t={unsupported[0]:.3f} s — a flight phase, which this "
                  "quasi-static criterion cannot grade")
    elif worst <= 0.0:
        detail = (f"the {criterion.split(' inside')[0]} left the support "
                  f"polygon by {abs(worst) * 1000:.0f} mm at t={worst_at:.3f} s")
    else:
        detail = (f"{criterion}, worst margin {worst * 1000:.0f} mm at "
                  f"t={worst_at:.3f} s")

    return {
        "schema": "franklin.gait.plan.v1",
        "ok": ok,
        "pattern": plan.pattern.name,
        "duty_factor": plan.pattern.duty_factor,
        "limb_count": len(plan.limbs),
        "limbs": [limb.name for limb in plan.limbs],
        "phase_offsets": plan.pattern.phase_offsets,
        "regime": "static" if static else "dynamic",
        "criterion": criterion,
        "minimum_margin_m": None if not margins else round(worst, 6),
        "minimum_margin_at_s": None if not margins else round(worst_at, 4),
        "mean_support_area_m2": round(sum(areas) / len(areas), 6) if areas else 0.0,
        "degenerate_polygon_samples": degenerate,
        "flight_samples": len(unsupported),
        "footholds": len(plan.footholds),
        "distance_travelled_m": round(
            math.hypot(plan.body_path_m[-1][0] - plan.body_path_m[0][0],
                       plan.body_path_m[-1][1] - plan.body_path_m[0][1]), 4),
        "notes": plan.notes,
        "detail": detail,
        "fidelity": "kinematic_plan",
        "physical_validation": False,
        "scope": ("a timing and placement plan graded on support geometry. It "
                  "does not show the actuators can produce it, or that the "
                  "contacts hold — run the plan through the balance controller "
                  "and the schedule verifier for that."),
    }


def to_contact_phases(plan: GaitPlan, *,
                      joint_targets: dict[float, dict[str, float]] | None = None
                      ) -> list[dict[str, Any]]:
    """Collapse the sampled plan into the phases the schedule verifier takes.

    A phase boundary is any change in which limbs are loaded, which is the only
    thing the verifier reasons about. Sampling finer than that produces phases
    that differ in nothing.
    """

    phases: list[dict[str, Any]] = []
    previous: tuple[str, ...] | None = None
    started = 0.0
    for index, now in enumerate(plan.sample_times_s):
        loaded = plan.stance_sets[index]
        if previous is None:
            previous, started = loaded, now
            continue
        if loaded != previous:
            phases.append({
                "id": f"phase_{len(phases):02d}",
                "duration_s": round(now - started, 4),
                "joint_targets": (joint_targets or {}).get(started, {}),
                "allowed_contact_bodies": list(previous),
                "required_contact_bodies": list(previous),
            })
            previous, started = loaded, now
    if previous is not None:
        phases.append({
            "id": f"phase_{len(phases):02d}",
            "duration_s": round(plan.sample_times_s[-1] - started, 4),
            "joint_targets": (joint_targets or {}).get(started, {}),
            "allowed_contact_bodies": list(previous),
            "required_contact_bodies": list(previous),
        })
    return [phase for phase in phases if phase["duration_s"] > 1e-6]


# --------------------------------------------------------------------- #
# from a plan to something a controller can execute
# --------------------------------------------------------------------- #


@gated("physical_agent.hardware.gait.joint_trajectory")
def joint_trajectory(assembly: Assembly, plan: GaitPlan, *,
                     tolerance_m: float = 0.002,
                     restarts: int = 3) -> dict[str, Any]:
    """Turn commanded tip positions into joint angles, or say why it cannot.

    ``to_contact_phases`` has always accepted joint targets and nothing produced
    them, so a plan could be graded on support geometry and then went nowhere: a
    schedule with no joint commands cannot be executed, which left "does it
    walk" unanswerable for a different reason than it looked.

    This is the bridge, and its failures are the useful part. A foothold the
    inverse kinematics cannot reach is a step longer than the leg, which is a
    real and common gait failure that support-polygon geometry cannot see — the
    plan is perfectly stable and the machine physically cannot take it. Those
    samples are reported as unreachable rather than silently clamped, because a
    clamped foot lands somewhere other than where the stability was computed.
    """

    from .kinematics import solve_ik

    frames: list[dict[str, Any]] = []
    unreachable: list[dict[str, Any]] = []
    seed: dict[str, float] = {}
    worst_error = 0.0

    # The plan is written in the world, where the body travels. The assembly
    # is solved with its base wherever it was compiled, so a world foothold
    # walks away from the machine as the plan advances and every limb reports
    # out of reach after the first second. What the limb actually has to
    # achieve is the foothold *relative to the body*, so the body's own
    # displacement comes back out before the solve.
    origin = plan.body_path_m[0]

    for index, now in enumerate(plan.sample_times_s):
        targets = plan.tip_targets_m[index]
        body = plan.body_path_m[index]
        shift = (body[0] - origin[0], body[1] - origin[1], body[2] - origin[2])
        angles: dict[str, float] = {}
        for limb in plan.limbs:
            world = targets[limb.name]
            target = (world[0] - shift[0], world[1] - shift[1],
                      world[2] - shift[2])
            result = solve_ik(assembly, limb.tip_instance,
                              (float(target[0]), float(target[1]),
                               float(target[2])),
                              seed=seed or None, tolerance_m=tolerance_m,
                              restarts=restarts)
            reached = getattr(result, "converged", False)
            error = float(getattr(result, "position_error_m", 0.0) or 0.0)
            worst_error = max(worst_error, error)
            solved = dict(getattr(result, "joints", {}) or {})
            if reached:
                # Warm-start the next sample from this one. A gait is a
                # continuous motion, so the previous pose is always the best
                # available guess and it also keeps the solver on one branch
                # rather than flipping the knee between samples.
                seed.update(solved)
                angles.update(solved)
            else:
                unreachable.append({
                    "t": round(now, 4), "limb": limb.name,
                    "target_m": [round(v, 4) for v in target],
                    "error_m": round(error, 5),
                    "stance": limb.name in plan.stance_sets[index],
                    "why": ("the foothold is outside this limb's reach at this "
                            "body position — the step is longer than the leg"),
                })
        frames.append({"t": round(now, 4), "joints": angles,
                       "stance": list(plan.stance_sets[index])})

    reachable_fraction = 1.0 - len(unreachable) / max(
        len(plan.sample_times_s) * len(plan.limbs), 1)
    stance_failures = [row for row in unreachable if row["stance"]]

    return {
        "schema": "franklin.gait.trajectory.v1",
        "ok": not unreachable,
        "frames": frames,
        "sample_count": len(frames),
        "unreachable": unreachable[:20],
        "unreachable_count": len(unreachable),
        "stance_unreachable_count": len(stance_failures),
        "reachable_fraction": round(reachable_fraction, 4),
        "worst_position_error_m": round(worst_error, 5),
        "detail": (
            f"every commanded tip position is reachable; {len(frames)} frame(s) "
            f"of joint commands, worst residual {worst_error * 1000:.2f} mm"
            if not unreachable else
            f"{len(unreachable)} of {len(frames) * len(plan.limbs)} commanded "
            f"positions are out of reach"
            + (f", {len(stance_failures)} of them while the limb is loaded — "
               "a stance foot that cannot be placed is not a gait"
               if stance_failures else
               "; all of them in swing, so shortening the step or lowering the "
               "lift would recover it")),
        "scope": ("kinematic reachability only. A reachable pose may still "
                  "demand more torque than the actuator has, which the balance "
                  "controller decides and this does not."),
    }


@gated("physical_agent.hardware.gait.executable_schedule")
def executable_schedule(assembly: Assembly, plan: GaitPlan,
                        **kwargs: Any) -> dict[str, Any]:
    """A gait plan as contact phases with the joint commands filled in.

    The whole chain in one call: plan, solve the limbs, and emit the schedule
    the verifier takes. Refuses where a stance foot is unreachable, because a
    schedule that commands an impossible pose is not a plan the machine failed
    to execute — it is not a plan.
    """

    trajectory = joint_trajectory(assembly, plan, **kwargs)
    if trajectory["stance_unreachable_count"]:
        return {"schema": "franklin.gait.schedule.v1", "ok": False,
                "reason": (f"{trajectory['stance_unreachable_count']} loaded "
                           "foothold(s) are outside the limb's reach; the "
                           "machine cannot stand where this gait requires it "
                           "to"),
                "trajectory": trajectory}

    by_time = {frame["t"]: frame["joints"] for frame in trajectory["frames"]}
    phases = to_contact_phases(plan, joint_targets=by_time)
    return {
        "schema": "franklin.gait.schedule.v1", "ok": True,
        "phases": phases, "phase_count": len(phases),
        "commanded_joints": sorted({name for frame in trajectory["frames"]
                                    for name in frame["joints"]}),
        "trajectory": {k: v for k, v in trajectory.items() if k != "frames"},
        "detail": (f"{len(phases)} contact phase(s) with joint commands for "
                   f"{len({n for f in trajectory['frames'] for n in f['joints']})} "
                   "joint(s), ready for run_contact_schedule"),
    }


def schedule_frames(schedule: dict[str, Any]) -> list[dict[str, Any]]:
    """Timed joint commands from a schedule, as the controller wants them."""

    elapsed = 0.0
    frames: list[dict[str, Any]] = []
    for phase in schedule.get("phases", []):
        if phase.get("joint_targets"):
            frames.append({"t": round(elapsed, 4),
                           "joints": dict(phase["joint_targets"])})
        elapsed += float(phase.get("duration_s", 0.0) or 0.0)
    return frames


@gated("gait.verify_gait")
def verify_gait(assembly: Assembly, plan: GaitPlan, *,
                torque_limit_nm: float = 200.0,
                friction: float = 0.7,
                samples: int = 1500,
                controlled: bool = False,
                **kwargs: Any) -> dict[str, Any]:
    """Run a gait plan against physics, not against its own geometry.

    :func:`evaluate` grades a plan on support polygons, which is a statement
    about where the feet are and none at all about whether the machine can get
    them there. This is the rest of the chain: solve the limbs, emit the
    schedule, and hand it to the open-loop contact verifier, which holds each
    phase on the floating-base plant and grades it with the same balance oracle
    used everywhere else — one that does not know a gait planner was involved,
    so the verdict is about the machine.

    Three verdicts are possible and they mean different things, which is why
    they are reported separately rather than collapsed to a pass:

    *Kinematically impossible* — a loaded foothold is outside the limb's reach.
    Nothing downstream runs, because a schedule commanding an unreachable pose
    is not a plan that failed, it is not a plan.

    *Kinematically fine, dynamically not* — the poses are reachable and the
    machine still falls, slides or exceeds its torque. This is the answer the
    support-polygon criterion structurally cannot give.

    *Holds* — every phase was held. Which is evidence about this schedule on
    this plant at this friction, and is stated that narrowly.
    """

    schedule = executable_schedule(assembly, plan, **kwargs)
    if not schedule["ok"]:
        return {
            "schema": "franklin.gait.verify.v1", "ok": False,
            "stage": "kinematics",
            "reason": schedule["reason"],
            "trajectory": schedule.get("trajectory"),
            "detail": ("the gait is kinematically impossible, so nothing was "
                       "simulated: " + schedule["reason"]),
        }

    if controlled:
        # The open-loop verifier holds each pose and sees whether the machine
        # falls. That answers a narrower question than it appears to: a gait
        # nothing is balancing is not the gait the machine would execute, and
        # failing it says the poses are not self-stable, not that the design
        # cannot walk. Handing the same schedule to the balance controller
        # asks the real question — can a controller of this class hold the
        # machine up *while* tracking the motion.
        from . import wbc

        posture = [(frame["t"], frame["joints"])
                   for frame in schedule_frames(schedule)]
        run = wbc.run_balance_controller(
            assembly, duration_s=plan.sample_times_s[-1] or 1.0,
            posture_schedule=posture, torque_limit_nm=torque_limit_nm,
            friction=friction)
        return {
            "schema": "franklin.gait.verify.v1",
            "ok": bool(run.get("ok")),
            "stage": "controlled",
            "pattern": plan.pattern.name,
            "velocity_m_s": list(plan.velocity_m_s),
            "kinematics": {k: v for k, v in schedule["trajectory"].items()
                           if k in ("reachable_fraction",
                                    "worst_position_error_m")},
            "posture_entries": len(posture),
            "controller": {k: v for k, v in run.items()
                           if not isinstance(v, (list, dict))},
            "detail": run.get("detail", ""),
            "scope": ("a balance controller tracking the planned posture "
                      "against an uncalibrated plant. It shows a controller of "
                      "this class can hold the machine through the motion at "
                      "this torque limit — not that hardware will walk."),
        }

    from .contact_schedule import judge_contact_schedule, run_contact_schedule

    report = run_contact_schedule(assembly, schedule["phases"],
                                  samples=samples)
    judgement = judge_contact_schedule(report)

    held = [p for p in report.get("phases", []) if p.get("passed")]
    total = len(report.get("phases", []))
    failed = [p for p in report.get("phases", []) if not p.get("passed")]

    return {
        "schema": "franklin.gait.verify.v1",
        "ok": bool(judgement.get("passed")),
        "stage": "dynamics",
        "pattern": plan.pattern.name,
        "velocity_m_s": list(plan.velocity_m_s),
        "phases_total": total, "phases_held": len(held),
        "first_failure": (failed[0].get("id") if failed else None),
        "kinematics": {k: v for k, v in schedule["trajectory"].items()
                       if k in ("reachable_fraction",
                                "worst_position_error_m")},
        "schedule": {"phase_count": schedule["phase_count"],
                     "commanded_joints": len(schedule["commanded_joints"])},
        "contact_report": {k: v for k, v in report.items()
                           if not isinstance(v, (list, dict))},
        "judgement": {k: v for k, v in judgement.items()
                      if not isinstance(v, (list, dict))},
        "detail": (
            f"every commanded pose is reachable and {len(held)} of {total} "
            f"phase(s) held on the plant"
            + (f"; the first to fail is {failed[0].get('id')!r}"
               if failed else "")),
        "scope": (f"open-loop phases at friction {friction:g} against an "
                  "uncalibrated plant, with no balance controller closing the "
                  "loop. A gait that holds here is not shown to walk — it is "
                  "shown not to fall over while being posed."),
    }
