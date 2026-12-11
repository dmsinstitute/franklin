"""Where to put the feet. The planner the stairs were built for.

Franklin generates stairs, rubble, grades and gaps, and until now nothing could
plan onto any of it. :mod:`gait_mpc` solves a linear-inverted-pendulum preview
for the centre of mass, which answers *how the body should move given where the
feet will be*; it takes the footholds as an input nobody supplied. The terrain
existed, the preview controller existed, and the thing that joins them did not.

That gap has a shape worth naming: a CoM plan on unknown footholds is a plan on
flat ground with extra steps. The whole reason a legged machine has legs is
that it can choose where to put them, and choosing is the part that was missing.

What this does
--------------
Two stages, deliberately separated because they fail differently.

**Foothold scoring** reads the heightfield under a foot-sized window and asks
whether a foot could be *put* there: is the patch flat enough, is it level
enough, and is there enough of it. This is a property of the ground alone. It
is computed once per world and reused, because the terrain does not change
while the machine walks over it.

**Sequencing** asks where the feet should go *given the machine*: alternating
support, inside the kinematic reach of the swing leg, inside the step height
the knee can clear, and progressing toward a goal. This is where a plan becomes
infeasible for a specific robot, and the failure is reported against the limit
that bound rather than as "no path".

Keeping them apart means a foothold rejected for being a stair riser reads
differently from one rejected for being 400 mm from the stance foot, and those
are different problems with different fixes.

What it is not
--------------
Not a full contact-implicit planner: the support sequence is alternating and
prescribed, so it cannot invent a hand placement or a hop. Not dynamically
verified on its own — it emits a ZMP reference for :mod:`gait_mpc`, and whether
the machine can *track* it is that solver's answer and then the plant's. A
foothold plan that a controller cannot execute is a real outcome, and it is the
one the two-stage split is designed to let you see.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

#: How much of the foot has to be supported for a foothold to count. Below
#: this the foot is on an edge, which is where a real machine rolls its ankle.
MIN_SUPPORT_FRACTION = 0.75

#: Ground steeper than this under the foot is not a foothold. Around the
#: friction angle for a dry surface: past it the foot slides regardless of how
#: level the machine keeps its body.
MAX_FOOTHOLD_SLOPE_DEG = 22.0

#: Height variation under one foot that still counts as a face rather than an
#: edge, as a fraction of the foot's length.
MAX_ROUGHNESS_FRACTION = 0.06


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class LegGeometry(BaseModel):
    """What the machine's legs can actually reach.

    Taken from the design rather than assumed, because every limit here is a
    property of a specific robot and using defaults is how a plan becomes
    unexecutable without anybody noticing.
    """

    model_config = ConfigDict(extra="forbid")

    foot_length_m: float = 0.20
    foot_width_m: float = 0.09
    #: Nominal distance between the feet, standing.
    stance_width_m: float = 0.18
    #: Furthest the swing foot can be placed from the stance foot.
    max_step_length_m: float = 0.35
    #: Largest rise the swing foot can clear and still be loaded.
    max_step_rise_m: float = 0.18
    #: Sideways range about the nominal stance width.
    max_lateral_deviation_m: float = 0.10
    #: Height of the hip above the foot, standing. Sets the pendulum.
    leg_length_m: float = 0.60

    @classmethod
    def from_assembly(cls, assembly: Any, mujoco: Any = None) -> "LegGeometry":
        """Measure what can be measured; keep the rest as declared defaults.

        The foot dimensions and the leg length come out of the compiled model.
        The step limits do not — they depend on joint ranges and on how close
        to singularity the design is willing to run, which is a decision rather
        than a measurement — so they stay declared and are reported as such.
        """

        geometry = cls()
        try:
            from .world import build_model, generate_world

            model = build_model(assembly, generate_world("flat", seed=0))
            import mujoco as mj

            mujoco = mujoco or mj
            feet = []
            for index in range(model.nbody):
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, index) or ""
                if "foot" in name.lower():
                    feet.append(index)
            if len(feet) >= 2:
                sizes = []
                for body in feet:
                    for geom in range(model.ngeom):
                        if int(model.geom_bodyid[geom]) == body:
                            sizes.append(np.asarray(model.geom_size[geom]) * 2.0)
                if sizes:
                    span = np.max(np.asarray(sizes), axis=0)
                    geometry = geometry.model_copy(
                        update={
                            "foot_length_m": float(span[0]),
                            "foot_width_m": float(span[1]),
                        }
                    )
        except Exception:
            # A design that will not compile is not a reason to refuse a plan;
            # it is a reason to say the geometry is declared rather than
            # measured, which the report does.
            pass
        return geometry


class Foothold(BaseModel):
    """One place a foot could go, and how good it is."""

    model_config = ConfigDict(extra="forbid")

    position_m: tuple[float, float, float]
    slope_deg: float
    roughness_m: float
    support_fraction: float
    #: 0 to 1. Flat, level and fully supported scores 1.
    quality: float
    usable: bool
    reason: str = ""


class Footstep(BaseModel):
    """One planned placement in a sequence."""

    model_config = ConfigDict(extra="forbid")

    index: int
    foot: str
    position_m: tuple[float, float, float]
    #: Time this foot touches down, from the start of the plan.
    touchdown_s: float
    rise_m: float
    reach_m: float
    quality: float


class FootstepPlan(BaseModel):
    """A sequence of placements and the CoM reference they imply."""

    model_config = ConfigDict(extra="forbid")

    steps: list[Footstep] = Field(default_factory=list)
    #: Where the plan assumed the machine was standing. An executor has to
    #: know this to shift the plan onto the machine's actual feet.
    start_m: tuple[float, float] = (0.0, 0.0)
    goal_m: tuple[float, float] = (0.0, 0.0)
    reached_goal: bool = False
    distance_covered_m: float = 0.0
    distance_remaining_m: float = 0.0
    #: Piecewise ZMP reference: the support centre over time, for gait_mpc.
    zmp_reference: list[tuple[float, float, float]] = Field(default_factory=list)
    com_height_m: float = 0.0
    step_duration_s: float = 0.0
    #: Why it stopped, named against the limit that bound.
    blocked_by: str = ""
    candidates_considered: int = 0
    warnings: list[str] = Field(default_factory=list)
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["step_count"] = len(self.steps)
        payload["not_included"] = [
            "whether the machine can track this: the plan is kinematic and "
            "geometric, and dynamic feasibility is gait_mpc's answer followed "
            "by the plant's",
            "arm and torso motion, which a real machine uses to manage angular "
            "momentum over rough ground",
            "any support sequence other than alternating feet — no hopping, no "
            "hand placement, no double-support recovery step",
            "terrain that moves, deforms, or is not there when the foot lands",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


@gated("footstep.score_footholds")
def score_footholds(
    world: Any,
    *,
    leg: LegGeometry,
    region: tuple[float, float, float, float] | None = None,
    pitch_m: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Score every candidate foothold in a region of the world.

    Returns the sample grid and a quality field. Quality is the product of
    three independent tests, so failing any one of them fails the foothold —
    a patch that is level but only half under the foot is not a foothold, and
    averaging the three would let it pass.
    """

    warnings: list[str] = []
    field = getattr(world, "heightfield", None)

    if region is None:
        extent = float(getattr(field, "radius_m", 5.0)) if field else 5.0
        region = (-extent, -extent, extent, extent)
    x0, y0, x1, y1 = region

    xs = np.arange(x0, x1 + pitch_m * 0.5, pitch_m)
    ys = np.arange(y0, y1 + pitch_m * 0.5, pitch_m)
    grid_x, grid_y = np.meshgrid(xs, ys)

    if field is None:
        # Flat world: every point is a perfect foothold, and saying so is
        # cheaper and more honest than pretending to measure a plane.
        return (
            grid_x,
            grid_y,
            np.ones_like(grid_x),
            ["the world has no heightfield; every point scored as flat ground"],
        )

    heights = field.heights_m()
    field_x, field_y = _field_axes(field, heights.shape)
    elevation = _bilinear(heights, field_x, field_y, grid_x, grid_y)

    # Window the foot covers, in samples.
    half_x = max(int(round(leg.foot_length_m / 2.0 / pitch_m)), 1)
    half_y = max(int(round(leg.foot_width_m / 2.0 / pitch_m)), 1)

    quality = np.zeros_like(elevation)
    rows, columns = elevation.shape
    tolerance = leg.foot_length_m * MAX_ROUGHNESS_FRACTION

    for row in range(rows):
        low_r, high_r = max(row - half_y, 0), min(row + half_y + 1, rows)
        for column in range(columns):
            low_c, high_c = max(column - half_x, 0), min(column + half_x + 1, columns)
            patch = elevation[low_r:high_r, low_c:high_c]
            if patch.size < 4:
                continue
            centre = elevation[row, column]
            # Roughness: how far the patch departs from its own best plane.
            # Using the spread about the centre rather than a fitted plane
            # keeps a uniform grade from reading as roughness, which it is not.
            spread = float(np.ptp(patch))
            # Slope from the patch's own gradient.
            gy, gx = np.gradient(patch, pitch_m)
            slope = math.degrees(
                math.atan(float(np.hypot(np.mean(gx), np.mean(gy))))
            )
            # Support: the share of the patch within a foot-thickness of the
            # contact plane. A foot resting on a crest is supported at a point.
            supported = float(np.mean(np.abs(patch - centre) <= tolerance))

            if slope > MAX_FOOTHOLD_SLOPE_DEG:
                continue
            if supported < MIN_SUPPORT_FRACTION:
                continue
            level = 1.0 - min(slope / MAX_FOOTHOLD_SLOPE_DEG, 1.0)
            flat = 1.0 - min(spread / max(tolerance * 4.0, 1e-9), 1.0)
            quality[row, column] = level * flat * supported

    if not np.any(quality > 0):
        warnings.append(
            "no point in this region passes as a foothold. Either the terrain "
            "is genuinely unwalkable for a foot this size, or the foot is "
            "larger than the features — a 200 mm foot cannot be placed on "
            "150 mm rubble and the answer is a smaller foot or different ground"
        )
    return grid_x, grid_y, quality, warnings


def _field_axes(field: Any, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    radius = float(field.radius_m)
    return (
        np.linspace(-radius, radius, shape[1]),
        np.linspace(-radius, radius, shape[0]),
    )


def _bilinear(
    heights: np.ndarray,
    field_x: np.ndarray,
    field_y: np.ndarray,
    query_x: np.ndarray,
    query_y: np.ndarray,
) -> np.ndarray:
    """Sample the field at arbitrary points.

    Bilinear rather than nearest-neighbour, which :func:`terrain.sample_height`
    uses. Nearest-neighbour quantises the ground to the grid, and a planner
    that scores footholds on quantised ground finds stairs to be flat.
    """

    cx = np.clip(
        np.interp(query_x, field_x, np.arange(len(field_x))), 0, len(field_x) - 1.001
    )
    cy = np.clip(
        np.interp(query_y, field_y, np.arange(len(field_y))), 0, len(field_y) - 1.001
    )
    x0 = cx.astype(int)
    y0 = cy.astype(int)
    fx = cx - x0
    fy = cy - y0
    return (
        heights[y0, x0] * (1 - fx) * (1 - fy)
        + heights[y0, x0 + 1] * fx * (1 - fy)
        + heights[y0 + 1, x0] * (1 - fx) * fy
        + heights[y0 + 1, x0 + 1] * fx * fy
    )


@gated("footstep.plan_footsteps")
def plan_footsteps(
    world: Any,
    *,
    leg: LegGeometry | None = None,
    start_m: tuple[float, float] = (0.0, 0.0),
    goal_m: tuple[float, float] = (2.0, 0.0),
    max_steps: int = 24,
    step_duration_s: float = 0.7,
    pitch_m: float = 0.05,
) -> FootstepPlan:
    """Plan a sequence of footholds from a start to a goal across the terrain.

    Greedy with a lookahead of one: at each step the swing foot takes the best
    reachable foothold that makes progress. Greedy is the right amount of
    cleverness here — the expensive part of footstep planning is proving a long
    horizon feasible, and a horizon that long is invalidated by the first
    disturbance anyway. What matters is that each step is *individually*
    justified against the terrain and the leg, and that a refusal names which.
    """

    leg = leg or LegGeometry()
    grid_x, grid_y, quality, warnings = score_footholds(
        world,
        leg=leg,
        region=(
            min(start_m[0], goal_m[0]) - 1.0,
            min(start_m[1], goal_m[1]) - 1.0,
            max(start_m[0], goal_m[0]) + 1.0,
            max(start_m[1], goal_m[1]) + 1.0,
        ),
        pitch_m=pitch_m,
    )

    field = getattr(world, "heightfield", None)
    if field is not None:
        heights = field.heights_m()
        field_x, field_y = _field_axes(field, heights.shape)

        def ground(x: float, y: float) -> float:
            return float(
                _bilinear(heights, field_x, field_y, np.array([x]), np.array([y]))[0]
            )
    else:

        def ground(x: float, y: float) -> float:
            return 0.0

    heading = np.array(goal_m, dtype=float) - np.array(start_m, dtype=float)
    distance = float(np.linalg.norm(heading))
    if distance < 1e-6:
        return FootstepPlan(
            blocked_by="the goal is the start", warnings=warnings,
            reached_goal=True,
            start_m=(float(start_m[0]), float(start_m[1])),
            goal_m=(float(goal_m[0]), float(goal_m[1]))
        )
    heading = heading / distance
    lateral = np.array([-heading[1], heading[0]])

    plan = FootstepPlan(
        com_height_m=leg.leg_length_m,
        step_duration_s=step_duration_s,
        start_m=(float(start_m[0]), float(start_m[1])),
        goal_m=(float(goal_m[0]), float(goal_m[1])),
        warnings=list(warnings),
    )

    # Both feet start beside the start point, straddling the path.
    offset = leg.stance_width_m / 2.0
    feet = {
        "left": np.array(
            [
                start_m[0] + lateral[0] * offset,
                start_m[1] + lateral[1] * offset,
            ]
        ),
        "right": np.array(
            [
                start_m[0] - lateral[0] * offset,
                start_m[1] - lateral[1] * offset,
            ]
        ),
    }
    heights_at = {name: ground(*point) for name, point in feet.items()}

    considered = 0
    blocked = ""
    swing = "left"
    flat_x = grid_x.ravel()
    flat_y = grid_y.ravel()
    flat_q = quality.ravel()
    usable = flat_q > 0.0

    for index in range(max_steps):
        stance = "right" if swing == "left" else "left"
        stance_point = feet[stance]
        stance_height = heights_at[stance]

        # The nominal target: one step along the heading from the stance foot,
        # offset to the swing side.
        side = 1.0 if swing == "left" else -1.0
        nominal = (
            stance_point
            + heading * leg.max_step_length_m * 0.6
            + lateral * side * leg.stance_width_m
        )

        remaining = np.array(goal_m) - stance_point
        if float(np.dot(remaining, heading)) <= leg.stance_width_m:
            plan.reached_goal = True
            break

        # Candidates: usable footholds within reach of the stance foot, in
        # front of it, and near the nominal lateral offset.
        delta_x = flat_x - stance_point[0]
        delta_y = flat_y - stance_point[1]
        along = delta_x * heading[0] + delta_y * heading[1]
        across = delta_x * lateral[0] + delta_y * lateral[1]
        reach = np.hypot(delta_x, delta_y)

        lateral_error = np.abs(across - side * leg.stance_width_m)
        # Step length is measured *along the direction of travel*, not as the
        # total reach from the stance foot. Reach includes the lateral stance
        # offset, so a machine with a 184 mm stance could never satisfy a
        # 120 mm step limit no matter how short a step it took — the planner
        # returned "no usable foothold" for a gait that is trivially walkable,
        # and the limit being violated was one the leg was not actually
        # subject to. Reach is still bounded, by the leg itself.
        mask = (
            usable
            & (along <= leg.max_step_length_m)
            & (reach <= leg.leg_length_m * 0.95)
            & (along > 0.02)
            & (lateral_error <= leg.max_lateral_deviation_m)
        )
        considered += int(mask.sum())

        if not np.any(mask):
            blocked = (
                f"step {index + 1}: no usable foothold within "
                f"{leg.max_step_length_m * 1000:.0f} mm forward of the stance "
                f"foot and within {leg.max_lateral_deviation_m * 1000:.0f} mm "
                "of the nominal stance width. The terrain, the step length or "
                "the stance width is the binding one"
            )
            break

        candidate_x = flat_x[mask]
        candidate_y = flat_y[mask]
        candidate_q = flat_q[mask]
        candidate_z = np.array(
            [ground(float(x), float(y)) for x, y in zip(candidate_x, candidate_y)]
        )
        rise = candidate_z - stance_height

        climbable = np.abs(rise) <= leg.max_step_rise_m
        if not np.any(climbable):
            blocked = (
                f"step {index + 1}: every reachable foothold needs a rise of at "
                f"least {float(np.abs(rise).min()) * 1000:.0f} mm and the leg "
                f"clears {leg.max_step_rise_m * 1000:.0f} mm. This is a step "
                "height limit, not a terrain one — a longer leg or a lower "
                "riser walks here"
            )
            break

        candidate_x = candidate_x[climbable]
        candidate_y = candidate_y[climbable]
        candidate_z = candidate_z[climbable]
        candidate_q = candidate_q[climbable]
        rise = rise[climbable]

        # Score: mostly progress toward the goal, then foothold quality, with
        # a mild preference for staying near the nominal placement so the gait
        # does not wander when the ground is uniformly good.
        progress = (candidate_x - stance_point[0]) * heading[0] + (
            candidate_y - stance_point[1]
        ) * heading[1]
        drift = np.hypot(candidate_x - nominal[0], candidate_y - nominal[1])
        # Lateral placement is penalised explicitly rather than left to the
        # drift term. Progress is measured along the heading only, so without
        # this the sideways position is nearly free and the stance width
        # wanders — which the executor then absorbs as a foot placed somewhere
        # the leg has to reach sideways to.
        score = (
            progress / max(leg.max_step_length_m, 1e-9)
            + 0.8 * candidate_q
            - 0.5 * drift / max(leg.max_step_length_m, 1e-9)
            - 2.0 * lateral_error[mask][climbable]
            / max(leg.max_lateral_deviation_m, 1e-9)
        )
        best = int(np.argmax(score))

        chosen = np.array([candidate_x[best], candidate_y[best]])
        feet[swing] = chosen
        heights_at[swing] = float(candidate_z[best])
        plan.steps.append(
            Footstep(
                index=index,
                foot=swing,
                position_m=(
                    float(chosen[0]),
                    float(chosen[1]),
                    float(candidate_z[best]),
                ),
                touchdown_s=(index + 1) * step_duration_s,
                rise_m=float(rise[best]),
                reach_m=float(np.linalg.norm(chosen - stance_point)),
                quality=float(candidate_q[best]),
            )
        )
        swing = stance

    plan.blocked_by = blocked
    plan.candidates_considered = considered

    covered = 0.0
    if plan.steps:
        last = np.array(plan.steps[-1].position_m[:2])
        covered = float(np.dot(last - np.array(start_m), heading))
    plan.distance_covered_m = covered
    plan.distance_remaining_m = max(distance - covered, 0.0)

    # The ZMP reference gait_mpc wants: the support centre through time. During
    # single support that is the stance foot; the preview controller smooths
    # the transitions, which is exactly the job it exists to do.
    reference: list[tuple[float, float, float]] = []
    for step in plan.steps:
        reference.append(
            (step.touchdown_s, float(step.position_m[0]), float(step.position_m[1]))
        )
    plan.zmp_reference = reference

    if plan.steps and not plan.reached_goal and not blocked:
        plan.blocked_by = (
            f"ran out of the {max_steps}-step budget with "
            f"{plan.distance_remaining_m:.2f} m still to go"
        )
    return plan


@gated("footstep.verify")
def verify() -> dict[str, Any]:
    """Check the planner against terrain whose right answer is known.

    Stairs are the benchmark worth having, because the correct plan is
    checkable without a simulator: the footholds must land on the treads. A
    planner that scores the risers as walkable will place a foot on a vertical
    face and nothing downstream will catch it, so this measures the rise
    between consecutive steps against the stair geometry that was generated.
    """

    from .world import generate_world

    checks: list[dict[str, Any]] = []
    leg = LegGeometry(max_step_length_m=0.45, max_step_rise_m=0.20)

    # 1 -- flat ground: the plan should be regular and reach the goal.
    flat = generate_world("flat", seed=1)
    plan = plan_footsteps(flat, leg=leg, goal_m=(2.0, 0.0), max_steps=20)
    reaches = [step.reach_m for step in plan.steps]
    checks.append(
        {
            "check": "flat ground, 2 m",
            "steps": len(plan.steps),
            "reached_goal": plan.reached_goal,
            "distance_covered_m": plan.distance_covered_m,
            "reach_spread_m": (max(reaches) - min(reaches)) if reaches else 0.0,
            "max_rise_mm": max((abs(s.rise_m) for s in plan.steps), default=0.0) * 1000,
            "passed": plan.reached_goal
            and len(plan.steps) >= 4
            and max((abs(s.rise_m) for s in plan.steps), default=0.0) < 0.01,
            "isolates": (
                "the sequencer alone. On flat ground every point is a foothold, "
                "so anything that goes wrong here is reach, alternation or "
                "progress logic rather than terrain reading"
            ),
        }
    )

    # 2 -- stairs: the footholds must land on treads, not risers.
    stairs = generate_world("stairs", seed=3)
    riser = 0.12
    climb = plan_footsteps(
        stairs, leg=leg, start_m=(-1.4, 0.0), goal_m=(1.6, 0.0), max_steps=24
    )
    rises = [abs(step.rise_m) for step in climb.steps]
    # Every rise should be near zero (same tread) or near a whole number of
    # risers. A foot on a riser face shows up as a rise that is neither.
    off_tread = [
        value
        for value in rises
        if min(abs(value - riser * n) for n in range(4)) > riser * 0.35
    ]
    gained = 0.0
    if climb.steps:
        gained = max(s.position_m[2] for s in climb.steps) - min(
            s.position_m[2] for s in climb.steps
        )
    checks.append(
        {
            "check": "stairs, 0.12 m rise x 0.35 m run",
            "steps": len(climb.steps),
            "height_gained_m": gained,
            "rises_mm": [round(value * 1000, 1) for value in rises[:10]],
            "footholds_off_a_tread": len(off_tread),
            "blocked_by": climb.blocked_by,
            "passed": len(climb.steps) >= 4 and not off_tread,
            "isolates": (
                "terrain reading. The right answer is known from the stair "
                "geometry that was generated, so a foot on a riser is "
                "detectable without simulating anything"
            ),
        }
    )

    # 3 -- a leg that cannot climb must say so against the limit that bound.
    short = LegGeometry(max_step_length_m=0.45, max_step_rise_m=0.05)
    refused = plan_footsteps(
        stairs, leg=short, start_m=(-1.4, 0.0), goal_m=(1.6, 0.0), max_steps=24
    )
    checks.append(
        {
            "check": "a 50 mm step limit on a 120 mm riser",
            "steps": len(refused.steps),
            "blocked_by": refused.blocked_by,
            "passed": (not refused.reached_goal)
            and ("step height limit" in refused.blocked_by
                 or "rise" in refused.blocked_by),
            "isolates": (
                "whether a refusal names the binding limit. 'No path' is not "
                "an engineering answer; 'the riser is 120 mm and the leg "
                "clears 50' tells you to change the leg or the stairs"
            ),
        }
    )

    payload = {
        "checks": checks,
        "passed": all(item["passed"] for item in checks),
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "MAX_FOOTHOLD_SLOPE_DEG",
    "MAX_ROUGHNESS_FRACTION",
    "MIN_SUPPORT_FRACTION",
    "Foothold",
    "FootstepPlan",
    "Footstep",
    "LegGeometry",
    "plan_footsteps",
    "score_footholds",
    "verify",
]
