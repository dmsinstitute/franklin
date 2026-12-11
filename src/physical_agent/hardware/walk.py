"""Executing a footstep plan. The handoff that was written but never run.

Three pieces existed and never met. :mod:`footstep` chooses where the feet go.
:mod:`gait_mpc` solves the centre-of-mass preview those footholds imply.
:mod:`wbc` turns a desired centroidal wrench into joint torques against a real
plant. Each was verified on its own and the composition had never been run, so
"it stands and a plan exists" was as far as the evidence went — which is not
walking, and saying it was would have been the kind of claim this codebase
exists to prevent.

This is the composition, and it is where the three of them stop being
independently correct.

What has to be added to make them compose
-----------------------------------------
**A contact schedule.** The balance controller distributes its wrench over
every contact it can find. During single support half of those contacts belong
to a foot that is supposed to be in the air, and a controller that pushes
through a swinging foot is not walking, it is falling over slowly while
reporting good contact forces. So the stance set is *prescribed by the phase*
and the contacts are filtered to it, rather than read from whatever is touching.

**A swing trajectory.** Nothing in the standing controller moves a foot
anywhere. The swing foot follows a raised arc from its last foothold to its
next, tracked in task space by the same Jacobian-transpose machinery the
contacts use — which keeps one mechanism rather than adding an inverse
kinematics solver that would then disagree with it at the margins.

**A moving centre-of-mass target.** This is the part that makes it walk rather
than shuffle. The DCM controller regulates toward a target; if that target is
the current support centre, the machine holds still perfectly. The target has
to *lead* — toward the next support polygon, before the foot gets there — and
that lead is exactly what the preview controller computes. A gait is not a
sequence of balanced poses; it is a controlled fall, caught.

Measured status: still does not walk. Two steps, then it falls
--------------------------------------------------------------
**On flat ground the FH-1 takes 2 steps, travels 0.26 m, and falls at 35
degrees of tilt.** The planar biped in :mod:`planar_biped` takes 2 steps and
0.44 m before doing the same. Standing is unaffected and verified on both.

``Adot qdot`` — named here for a long time as the one remaining task — is now
implemented in :meth:`controller._BiasCache.centroidal_angular` and validated
against Newton-Euler about the centroid to 2e-13 N.m on a machine in free
flight, where the true rate is exactly zero. It did what was predicted of it:
commanded torque fell from 477,000 N.m to about 900, the wrench residual sits
at 1e-10, and the momentum task can now be left switched on, which is worth one
extra step. **It was not sufficient, and the prediction that it would be was
wrong.** That is the sixth time a defect in this stack has been called the
blocker and turned out to be one of several.

Six further defects were found and fixed on the way, each real:

* the body inertia was rotated into world by ``xmat``, the *body* frame,
  instead of ``ximat``, the *inertial* frame — they differ whenever a link's
  principal axes are not its joint axes, and it put the centroidal momentum
  rate 126% wrong on a machine with skewed inertias;
* tilt was read as a quaternion out of ``qpos[3:7]``, which is only a
  quaternion when the root joint is free, so a planar machine standing
  perfectly still reported 180 degrees of tilt on its first tick;
* the posture target was sliced at ``qpos[7:]``, the free-joint coordinate
  count, silently removing four real joints from a planar machine;
* ``base_dof`` was hardcoded to "6 if free else 0", which made a planar test
  machine impossible to run through this function at all;
* **a straight leg is an exact kinematic singularity for placing a foot.**
  The FH-1 stands with hip, knee and ankle collinear and the foot-position
  Jacobian's smallest singular value at 1e-5 against a largest of 0.63. The
  swing foot travelled 6 mm while its target travelled 250 mm — indistinguishable
  from a controller with no authority, and actually a controller asked for a
  motion the pose cannot make. See :func:`crouch`;
* internal contact force in double support was under-regularised, letting the
  two feet squeeze against each other at 84,801 N.m of joint torque without
  any task objecting, because the squeeze cancels in the net wrench.

Generalised, because none of these defects were about legs
----------------------------------------------------------
The failures above are properties of task-space control, not of humanoids, and
the fixes now live in :mod:`controller` where every machine gets them:

* :func:`controller.damp_unreachable` — a task demanding motion the current
  pose cannot produce is given up on rather than chased to infinity. A leg at a
  straight knee, an arm at full stretch and a gantry asked to rotate are one
  case with one arithmetic.
* :class:`controller.TaskReach` — and the solver now *says* how much of each
  task it declined, instead of silently saturating. On the planar biped this
  immediately reported the balance task giving up 68.8% of its demand, which
  was its structurally dead lateral axis; on the FH-1 it reports nothing, which
  is the correct answer for a machine that can move in every direction asked.
* :func:`controller.internal_force_basis` — contact forces that cancel are
  penalised where they live. Any closed contact chain has them: two feet, two
  fingers, a hand and a knee. This cured the conditioning rather than masking
  it, and the evidence is that peak torque is now flat across four orders of
  ``FORCE_RIDGE`` (644, 659, 674 N.m) where it used to swing from 84,801 to
  417,666 to 1,119.
* :func:`controller.escape_singularity` and :func:`controller.manipulability` —
  a morphology-neutral way off a singular pose, which lifted the FH-1's legs
  *and its hands* off zero through the same call with nothing in it that knows
  what a leg is.

The honest part: on this machine the general escape still walks worse than the
leg-specific `crouch` beside it, 1 step against 2, because the shortest way off
a singularity is not necessarily a direction that suits walking. The general
routine is the fallback and the gap is an open problem.

What is still wrong, measured rather than guessed
--------------------------------------------------
* **A foot lands about 300 mm from where it was planned.** The centre-of-mass
  reference is computed for the planned footholds, so once the feet are
  elsewhere the reference is for a machine that does not exist. Crouching
  improved this and did not fix it.
* **Torque saturates on roughly half of all ticks** on the planar biped at a
  200 N.m limit, on a machine that stands on 6.4 N.m.
* **The walking QP is poorly conditioned.** Its behaviour is not monotonic in
  ``FORCE_RIDGE`` — 1e-4 is far worse than either 1e-6 or 1e-2 — which says the
  regulariser is masking a conditioning problem rather than curing it. Several
  task Jacobians are rank-deficient by construction on a planar machine, and
  nothing currently notices.

The next thing to look at is the foot placement error, because the reference
and the plan disagreeing about where the machine is makes every other
measurement here hard to interpret. It is *not* being claimed as the last one.

Honest scope
------------
Flat and gently graded ground, a prescribed alternating gait, and no push
recovery during swing: a disturbance large enough to need an unplanned step
will not get one, because the footholds were chosen before the disturbance
happened. Re-planning mid-stride is not here either. The report says how far it
got and what stopped it, which is the useful output while this is unfinished.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..harness_gate import gated

#: Height the swing foot lifts, as a fraction of the step it is taking. Enough
#: to clear ground the planner already declared level; a machine crossing
#: rubble needs more and should say so rather than discovering it.
SWING_HEIGHT_FRACTION = 0.28

#: Share of each step spent with both feet down. Double support is what makes
#: a gait robust — it is the only time the machine can correct without
#: committing to a foothold — and shrinking it toward zero is what makes fast
#: walking hard.
DOUBLE_SUPPORT_FRACTION = 0.25

#: Task-space gains for the swing foot, per unit mass. Sized like the posture
#: task, from the machine rather than tuned: the swing foot has to get there
#: within the step and not oscillate when it does.
SWING_NATURAL_HZ = 4.0

#: Standard gravity, m/s^2.
GRAVITY = 9.80665


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class WalkPhase(BaseModel):
    """One interval of the gait, and who is holding the machine up."""

    model_config = ConfigDict(extra="forbid")

    index: int
    kind: str
    start_s: float
    duration_s: float
    #: Bodies in contact for this whole phase.
    stance: list[str] = Field(default_factory=list)
    swing: str = ""
    swing_from_m: tuple[float, float, float] | None = None
    swing_to_m: tuple[float, float, float] | None = None
    support_centre_m: tuple[float, float] = (0.0, 0.0)
    support_polygon_m: list[tuple[float, float]] = Field(default_factory=list)


class WalkResult(BaseModel):
    """What the machine did when the plan was executed."""

    model_config = ConfigDict(extra="forbid")

    completed: bool = False
    fell_over: bool = False
    duration_s: float = 0.0
    phases_planned: int = 0
    phases_completed: int = 0
    steps_taken: int = 0
    distance_travelled_m: float = 0.0
    distance_planned_m: float = 0.0
    maximum_tilt_deg: float = 0.0
    peak_torque_nm: float = 0.0
    saturated_tick_count: int = 0
    tick_count: int = 0
    #: Worst distance between where a foot landed and where it was planned to.
    worst_foot_placement_error_m: float = 0.0
    #: Worst gap between the commanded and achieved centroidal wrench, relative.
    worst_wrench_residual: float = 0.0
    mean_com_tracking_error_m: float = 0.0
    #: Per-joint torque trace, for legged_duty.
    joint_torque_nm: list[list[float]] = Field(default_factory=list)
    control_rate_hz: float = 500.0
    detail: str = ""
    warnings: list[str] = Field(default_factory=list)
    fidelity: str = "estimated"
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["steps"] = [
            {"joint_torque_nm": row} for row in self.joint_torque_nm
        ]
        payload["not_included"] = [
            "re-planning during a stride: the footholds were chosen before the "
            "disturbance, so a push that needs an unplanned step will not get "
            "one",
            "arm and torso motion for angular-momentum management",
            "actuator dynamics beyond a flat torque limit",
            "any claim about hardware: this is a MuJoCo plant with declared "
            "friction and no calibration behind it",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def schedule_from_plan(
    plan: Any,
    *,
    foot_bodies: tuple[str, str] = ("l_foot", "r_foot"),
    initial_feet: dict[str, tuple[float, float, float]] | None = None,
    double_support_fraction: float = DOUBLE_SUPPORT_FRACTION,
    shift_m: Any = None,
) -> list[WalkPhase]:
    """Turn a footstep plan into an alternating contact schedule.

    Every step becomes a double-support interval followed by a single-support
    interval in which one foot travels to its planned foothold. The double
    support comes first because that is when the machine shifts its weight onto
    the foot that is about to take the load — doing it the other way round
    lifts a foot the centre of mass is still over, which is a fall.
    """

    left, right = foot_bodies
    name_of = {"left": left, "right": right}
    steps = list(getattr(plan, "steps", []))
    if not steps:
        return []

    duration = float(getattr(plan, "step_duration_s", 0.7)) or 0.7
    feet: dict[str, tuple[float, float, float]] = dict(initial_feet or {})
    for key, body in name_of.items():
        feet.setdefault(body, (0.0, 0.0, 0.0))

    phases: list[WalkPhase] = []
    now = 0.0
    for index, step in enumerate(steps):
        swing_body = name_of[step.foot]
        stance_body = right if swing_body == left else left
        double = duration * double_support_fraction
        single = duration - double

        both = [left, right]
        centre = tuple(
            float(np.mean([feet[body][axis] for body in both])) for axis in (0, 1)
        )
        phases.append(
            WalkPhase(
                index=len(phases),
                kind="double_support",
                start_s=now,
                duration_s=double,
                stance=both,
                support_centre_m=centre,
                support_polygon_m=[
                    (float(feet[body][0]), float(feet[body][1])) for body in both
                ],
            )
        )
        now += double

        target = tuple(float(value) for value in step.position_m)
        if shift_m is not None:
            offset = np.asarray(shift_m, dtype=float)
            target = (target[0] + float(offset[0]),
                      target[1] + float(offset[1]),
                      target[2])
        phases.append(
            WalkPhase(
                index=len(phases),
                kind="single_support",
                start_s=now,
                duration_s=single,
                stance=[stance_body],
                swing=swing_body,
                swing_from_m=feet[swing_body],
                swing_to_m=target,
                support_centre_m=(
                    float(feet[stance_body][0]),
                    float(feet[stance_body][1]),
                ),
                support_polygon_m=[
                    (float(feet[stance_body][0]), float(feet[stance_body][1]))
                ],
            )
        )
        now += single
        feet[swing_body] = target

    both = [left, right]
    phases.append(
        WalkPhase(
            index=len(phases),
            kind="double_support",
            start_s=now,
            duration_s=duration * double_support_fraction,
            stance=both,
            support_centre_m=tuple(
                float(np.mean([feet[body][axis] for body in both])) for axis in (0, 1)
            ),
            support_polygon_m=[
                (float(feet[body][0]), float(feet[body][1])) for body in both
            ],
        )
    )
    return phases



def _sole_offsets(
    model: Any, data: Any, mujoco: Any, body_id: dict[str, int]
) -> dict[str, float]:
    """How far each foot's origin sits above its own sole, while standing.

    Measured from the contacts the machine is actually resting on. The obvious
    alternative — the geom's lowest surface — needs the half-extent along the
    *world vertical*, and reaching for ``max(geom_size)`` instead gives half the
    foot's length on a foot that is longer than it is thick. That put the
    offset at 149 mm on a foot whose origin is 52 mm up, so every swing target
    was commanded a hundred millimetres into the air, the foot never touched
    down, and the machine walked two steps on one leg before falling. The
    contact points have no such ambiguity: they are where the machine is
    touching, in world coordinates.
    """

    lowest: dict[str, float] = {}
    by_body = {index: name for name, index in body_id.items()}
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        for geom in (int(contact.geom1), int(contact.geom2)):
            name = by_body.get(int(model.geom_bodyid[geom]))
            if name is None:
                continue
            lowest[name] = min(
                lowest.get(name, float("inf")), float(contact.pos[2])
            )

    offsets: dict[str, float] = {}
    for name, index in body_id.items():
        origin = float(data.xpos[index][2])
        if name in lowest:
            offsets[name] = origin - lowest[name]
        else:
            # Not touching at t=0. Fall back to the vertical half-extent of the
            # body's geoms, rotated into the world, rather than guessing.
            drop = 0.0
            for geom in range(int(model.ngeom)):
                if int(model.geom_bodyid[geom]) != index:
                    continue
                rotation = np.asarray(data.geom_xmat[geom]).reshape(3, 3)
                half = np.asarray(model.geom_size[geom], dtype=float)
                vertical = float(np.abs(rotation[2, :] * half).sum())
                # The origin's height above the geom's *underside*. Taking the
                # topside instead returns zero for a foot whose sole sits below
                # its frame, which is every foot — and it only shows on a
                # machine that starts clear of the ground, because a machine
                # already touching takes the contact branch above.
                bottom = float(data.geom_xpos[geom][2]) - vertical
                drop = max(drop, origin - bottom)
            offsets[name] = max(drop, 0.0)
    return offsets


def zmp_reference(
    phases: list[WalkPhase], rate_hz: float
) -> tuple[np.ndarray, np.ndarray]:
    """Sample the centre-of-pressure the schedule implies, at the control rate.

    During single support the pressure must act through the stance foot, so the
    reference is that foot. During double support it travels from the outgoing
    foot to the incoming one, which is what weight transfer physically is.
    """

    samples: list[np.ndarray] = []
    times: list[float] = []
    total = sum(phase.duration_s for phase in phases)
    count = max(int(round(total * rate_hz)), 2)
    boundaries = np.cumsum([phase.duration_s for phase in phases])

    centres = [np.asarray(phase.support_centre_m, dtype=float) for phase in phases]
    for index in range(count):
        now = index / rate_hz
        phase_index = int(np.searchsorted(boundaries, now, side="right"))
        phase_index = min(phase_index, len(phases) - 1)
        phase = phases[phase_index]
        here = centres[phase_index]
        if phase.kind == "double_support" and phase_index + 1 < len(phases):
            progress = (now - phase.start_s) / max(phase.duration_s, 1e-9)
            there = centres[phase_index + 1]
            samples.append(here + (there - here) * min(max(progress, 0.0), 1.0))
        else:
            samples.append(here)
        times.append(now)
    return np.asarray(times), np.asarray(samples)


def dcm_reference(
    phases: list[WalkPhase],
    *,
    com_height_m: float,
    initial_com_xy: np.ndarray,
    rate_hz: float,
    inertia_ratio: float = 1.0,
) -> dict[str, np.ndarray]:
    """A centre-of-mass trajectory that is trackable by construction.

    This replaces interpolating between support centres, which was the single
    largest error in the previous attempt. A legged machine's centre of mass
    accelerates only through its contact forces, so a reference is trackable
    only if the centre of pressure it implies stays inside the foot. Linear
    interpolation has no such property, and the measured consequence was a
    centre of mass travelling to -0.28 m while being commanded to +0.09 m —
    moving backwards under a forward command, which is what an infeasible
    reference looks like from inside the loop.

    The construction here is the standard one and it is analytic rather than
    iterative, which is why it can be relied on. Under the linear inverted
    pendulum the divergent component of motion obeys

        xi_dot = omega (xi - p)

    with ``p`` the centre of pressure. That is unstable forward in time and
    therefore stable *backward*, so integrating it backward from a terminal
    condition over a known pressure profile gives the one bounded solution.
    The centre of mass then follows from ``c_dot = omega (xi - c)``, which is
    stable forward. Every point of the result is consistent with the pressure
    staying where the support actually is, so the machine is never asked for an
    acceleration its feet cannot produce.

    Returns position and velocity, because the velocity is feedforward: giving
    the balance task only a position target makes it chase, and chasing is a
    lag the machine pays for in centre-of-pressure margin it does not have.
    """

    # The pendulum frequency, corrected for the machine not being a point mass.
    #
    # ``sqrt(g/h)`` is the linear inverted pendulum, which assumes all the mass
    # sits at one height. A real machine has rotational inertia about the
    # contact, so the same centre-of-pressure offset produces *less* centre-of-
    # mass acceleration — by the factor ``I_cop / (M h^2)``, which is 1 for a
    # point mass and more for anything real.
    #
    # Measured on a planar test machine small enough to check by hand: the
    # controller asked for 1.32 times the point-mass torque, and the inertia
    # ratio for that machine is 1.39. So the point-mass reference asks for a
    # centre of pressure roughly a third further out than the geometry can
    # deliver — a systematic error that no amount of feedback gain fixes,
    # because the reference itself is outside the foot.
    omega = math.sqrt(
        GRAVITY / (max(com_height_m, 1e-3) * max(inertia_ratio, 1e-6))
    )
    times, pressure = zmp_reference(phases, rate_hz)
    step = 1.0 / rate_hz
    decay = math.exp(-omega * step)

    # Backward: the terminal divergent component sits on the final pressure
    # point, which is the statement that the machine ends up standing still
    # over its last support.
    divergent = np.zeros_like(pressure)
    divergent[-1] = pressure[-1]
    for index in range(len(pressure) - 2, -1, -1):
        divergent[index] = pressure[index] + (
            divergent[index + 1] - pressure[index]
        ) * decay

    # Forward: the centre of mass chases the divergent component, stably.
    position = np.zeros_like(pressure)
    velocity = np.zeros_like(pressure)
    position[0] = np.asarray(initial_com_xy, dtype=float)
    for index in range(len(pressure) - 1):
        velocity[index] = omega * (divergent[index] - position[index])
        position[index + 1] = position[index] + velocity[index] * step
    velocity[-1] = omega * (divergent[-1] - position[-1])

    # The pendulum's own acceleration, analytically: c_ddot = omega^2 (c - p).
    # Feeding this forward is what lets the machine track the reference without
    # having to lag behind it to generate the acceleration by feedback.
    acceleration = (omega**2) * (position - pressure)

    return {
        "time_s": times,
        "acceleration_m_s2": acceleration,
        "pressure_m": pressure,
        "divergent_m": divergent,
        "position_m": position,
        "velocity_m_s": velocity,
        "omega": np.asarray([omega]),
    }



def contact_inertia_ratio(model: Any, data: Any, ground_z: float = 0.0) -> float:
    """``I_cop / (M h^2)``: how far the machine is from a point mass.

    One for a point mass at the centre of mass height, larger for anything with
    real limbs. It is the factor by which the linear inverted pendulum
    over-estimates the centre-of-mass acceleration a given centre of pressure
    can produce, so it is the factor by which a point-mass reference asks for a
    centre of pressure further out than the foot can reach.
    """

    total = 0.0
    inertia = 0.0
    centre = np.asarray(data.subtree_com[0], dtype=float)
    for body in range(1, int(model.nbody)):
        mass = float(model.body_mass[body])
        if mass <= 0:
            continue
        rotation = np.asarray(data.xmat[body], dtype=float).reshape(3, 3)
        position = np.asarray(data.xpos[body], dtype=float) + rotation @ np.asarray(
            model.body_ipos[body], dtype=float
        )
        local = rotation @ np.diag(
            np.asarray(model.body_inertia[body], dtype=float)
        ) @ rotation.T
        offset = position - np.array([centre[0], centre[1], ground_z])
        inertia += local[1, 1] + mass * (offset[0] ** 2 + offset[2] ** 2)
        total += mass
    height = max(float(centre[2]) - ground_z, 1e-6)
    reference = total * height**2
    return float(inertia / reference) if reference > 0 else 1.0


def _limb_dofs(model: Any, mujoco: Any, body: int, base_dof: int) -> np.ndarray:
    """Velocity indices of every joint between the root and this body.

    Needed because the posture task and the swing task are otherwise in direct
    opposition: posture holds each joint where it started, and on a machine
    whose nominal pose is a straight leg that means holding the leg straight
    while the swing task tries to fold it. The posture gains are sized from
    joint inertia and reach into the hundreds of newton-metres per radian,
    while the swing task pushes with tens — so the leg does not swing, the foot
    lands hundreds of millimetres from its foothold, and the plan and the
    machine part company on the first step.

    A whole-body controller resolves this by projecting posture into the null
    space of the higher-priority tasks. Releasing the swinging limb's joints
    outright is the same idea applied bluntly, and it is honest about being
    blunt: the limb is unconstrained while it swings, so it is the swing task
    alone that puts the foot down.
    """

    chain: list[int] = []
    cursor = int(body)
    guard = 0
    while cursor > 0 and guard < 64:
        start = int(model.body_jntadr[cursor])
        count = int(model.body_jntnum[cursor])
        for joint in range(start, start + count):
            if joint < 0:
                continue
            if int(model.jnt_type[joint]) == int(mujoco.mjtJoint.mjJNT_FREE):
                continue
            chain.append(int(model.jnt_dofadr[joint]))
        cursor = int(model.body_parentid[cursor])
        guard += 1
    return np.array(sorted(index for index in chain if index >= base_dof), dtype=int)


def _swing_point(
    phase: WalkPhase, progress: float, lift_m: float
) -> np.ndarray:
    """Where the swing foot should be, a fraction through its phase.

    A cosine ease in the horizontal and a single sine arch in the vertical.
    The ease matters: a constant-velocity swing has a step change in velocity
    at touchdown, which is an impulse into the plant at exactly the moment the
    foot is meant to start carrying load.
    """

    start = np.asarray(phase.swing_from_m, dtype=float)
    end = np.asarray(phase.swing_to_m, dtype=float)
    blend = 0.5 - 0.5 * math.cos(math.pi * min(max(progress, 0.0), 1.0))
    point = start + (end - start) * blend
    point[2] += lift_m * math.sin(math.pi * min(max(progress, 0.0), 1.0))
    return point


@gated("walk.execute_plan")
def execute_plan(
    assembly: Any,
    plan: Any,
    world: Any = None,
    *,
    foot_bodies: tuple[str, str] = ("l_foot", "r_foot"),
    control_rate_hz: float = 500.0,
    torque_limit_nm: float = 200.0,
    friction: float = 0.7,
    tilt_limit_deg: float = 35.0,
    double_support_fraction: float = DOUBLE_SUPPORT_FRACTION,
    swing_natural_hz: float = SWING_NATURAL_HZ,
    balance_natural_hz: float = 1.0,
    momentum_natural_hz: float = 1.0,
    crouch_rad: float = 0.25,
    disable: set[str] | None = None,
    model: Any = None,
    base_dof: int | None = None,
) -> WalkResult:
    """Walk the plan on the plant, and report what actually happened.

    Runs on the general task-space controller in :mod:`controller`, so the
    walking problem is posed the same way a reaching or holding problem is: a
    list of tasks and a contact set. What makes it walking is which tasks are
    in the list, and nothing else.
    """

    import mujoco

    from .controller import TASK_WEIGHT, ContactPoint, Task, solve_whole_body
    from .world import build_model, generate_world

    disable = set(disable or ())
    world = world or generate_world("flat", seed=0)
    # A prebuilt plant, so a machine small enough to check by hand can go
    # through *this* code path rather than a parallel one written to resemble
    # it. Every bug found in this module was found by dropping to such a
    # machine, and a second implementation that drifts from this one would
    # have made each of those findings unfalsifiable.
    if model is None:
        model = build_model(assembly, world)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Bend the knees before anything else. See `crouch`: a straight leg cannot
    # place a foot, and every symptom of that looks like a control fault.
    # No uncontrolled settling afterwards: stepping the plant with no torque
    # applied simply drops whatever pose was just set, which is how a correct
    # crouch first looked like a machine falling over at 145 degrees of tilt.
    # Get off the singularity before asking the machine to place a foot.
    #
    # Two mechanisms, and the general one is currently the weaker. `crouch`
    # knows what a hip, knee and ankle are and bends them by a fixed pattern;
    # `controller.escape_singularity` knows nothing about legs and climbs
    # manipulability by finite differences, which works on an arm, a gantry or
    # a gimbal and was measured lifting both the FH-1's legs *and its hands*
    # off zero with the same call.
    #
    # On this machine the specific one still walks better — 2 steps against 1 —
    # because leaving a singularity by the shortest route is not the same as
    # leaving it in a direction that suits walking, and nothing in a
    # manipulability gradient knows the difference. So the general routine is
    # the fallback for machines whose limbs are not hip-knee-ankle, and the
    # gap between them is a real open problem rather than a tidy result.
    from .controller import escape_singularity, place_on_ground

    posture_report: dict[str, Any] = {"method": "crouch"}
    if crouch(model, data, mujoco, tuple(foot_bodies), crouch_rad) == 0:
        posture_report = {
            "method": "manipulability ascent",
            **escape_singularity(
                model, data, mujoco, tuple(foot_bodies),
                base_dofs=(
                    np.arange(base_dof) if base_dof else np.zeros(0, dtype=int)
                ),
            ),
        }
        place_on_ground(model, data, mujoco)

    body_id = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        for name in foot_bodies
    }
    missing = [name for name, index in body_id.items() if index < 0]
    if missing:
        raise ValueError(
            f"the model has no body named {missing}. A walking controller has "
            "to know which bodies are feet, and guessing from geometry is how "
            "a machine ends up walking on its shins"
        )
    root_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 1) or ""

    initial = {
        name: tuple(float(v) for v in data.xpos[index])
        for name, index in body_id.items()
    }
    sole_offset = _sole_offsets(model, data, mujoco, body_id)

    # Orientation targets are the rest attitudes, not world identity. A foot
    # frame is rarely axis-aligned — on this machine it sits at a 120 degree
    # permutation — so "keep the foot flat" against an identity target
    # commands a 120 degree rotation and asks for a thousand newton-metres.
    rest_orientation = {
        name: _orientation_vector(data, index)
        for name, index in {**body_id, root_name: 1}.items()
        if index >= 0
    }

    stance_centre = np.mean(
        [np.asarray(initial[name][:2]) for name in foot_bodies], axis=0
    )
    shift = stance_centre - np.asarray(getattr(plan, "start_m", (0.0, 0.0)))
    phases = schedule_from_plan(
        plan,
        foot_bodies=foot_bodies,
        initial_feet=initial,
        shift_m=shift,
        double_support_fraction=double_support_fraction,
    )
    if not phases:
        return WalkResult(
            detail="the plan has no steps, so there is nothing to execute",
            warnings=["an empty footstep plan is a planning failure, not a walk"],
        )

    # A free root joint is six unactuated freedoms; anything else has to say
    # so. A planar base is three slides and a hinge on the root body, which is
    # indistinguishable from a shoulder and an elbow, so it cannot be detected
    # and must be declared — the same reason controller.unactuated_dofs refuses
    # to guess. Leaving it undeclared silently drove the base freedoms as if
    # they had motors on them.
    if base_dof is None:
        base_dof = (
            6 if int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE) else 0
        )
    # How many *coordinates* the base occupies, which is not how many freedoms
    # it has: a free joint is 6 velocities but 7 coordinates, because attitude
    # is stored as a quaternion. Hardcoding 7 worked for the humanoid and
    # silently sliced four real joints off a planar machine's posture target.
    base_qpos = 0
    for joint in range(int(model.njnt)):
        if int(model.jnt_dofadr[joint]) >= base_dof:
            break
        kind = int(model.jnt_type[joint])
        base_qpos += (
            7 if kind == int(mujoco.mjtJoint.mjJNT_FREE)
            else 4 if kind == int(mujoco.mjtJoint.mjJNT_BALL)
            else 1
        )
    posture_target = (
        np.asarray(data.qpos[base_qpos:], dtype=float).copy()
        if base_dof else np.zeros(0)
    )
    start_com = np.asarray(data.subtree_com[0], dtype=float).copy()
    reference = dcm_reference(
        phases,
        com_height_m=float(start_com[2]),
        initial_com_xy=start_com[:2],
        rate_hz=control_rate_hz,
        inertia_ratio=contact_inertia_ratio(model, data),
    )
    com_position = reference["position_m"]
    com_velocity = reference["velocity_m_s"]
    com_acceleration = reference["acceleration_m_s2"]

    steps_per_tick = max(1, int(round(1.0 / (control_rate_hz * model.opt.timestep))))
    horizon = sum(phase.duration_s for phase in phases)
    ticks = max(1, int(round(horizon * control_rate_hz)))
    boundaries = np.cumsum([phase.duration_s for phase in phases])

    result = WalkResult(
        phases_planned=len(phases),
        control_rate_hz=control_rate_hz,
        duration_s=horizon,
        distance_planned_m=float(getattr(plan, "distance_covered_m", 0.0)),
    )
    tracking: list[float] = []
    placement_error = 0.0
    worst_residual = 0.0
    peak_torque = 0.0
    saturated = 0
    max_tilt = 0.0
    completed_phases = 0
    steps_taken = 0
    fell = False
    stopped_in = ""
    last_phase = -1
    swing_origin: np.ndarray | None = None
    tick = 0

    for tick in range(ticks):
        now = tick / control_rate_hz
        index = int(np.searchsorted(boundaries, now, side="right"))
        if index >= len(phases):
            break
        phase = phases[index]

        if index != last_phase:
            if last_phase >= 0 and phases[last_phase].kind == "single_support":
                steps_taken += 1
                previous = phases[last_phase]
                landed = np.asarray(data.xpos[body_id[previous.swing]], dtype=float)
                placement_error = max(
                    placement_error,
                    float(
                        np.linalg.norm(
                            landed[:2] - np.asarray(previous.swing_to_m)[:2]
                        )
                    ),
                )
            # Re-anchoring the plan to the measured state was tried here and
            # made things worse, which is worth recording because it is the
            # obvious next move and it is wrong.
            #
            # A foot lands about 250 mm from its planned foothold, so shifting
            # the remaining footholds by that drift looks like the fix. It is
            # not: the drift is almost entirely *backward lag*, the machine
            # trailing a reference that leads it on purpose. Shifting the
            # footholds back to meet the machine shortens every remaining step
            # toward zero and removes the forward drive, taking the FH-1 from
            # 2 steps to 1 and the planar biped from 2 to 1. Re-anchoring the
            # centre-of-mass reference to the measured centre of mass is worse
            # still — 0 steps — because it says "you are where you should be"
            # once per phase and cancels the lead that makes a gait a
            # controlled fall.
            #
            # So the placement error is a *symptom* of lag rather than an
            # independent fault, and correcting the plan to match the lag
            # removes the thing that drives the walk. Whatever fixes this has
            # to make the machine keep up, not lower the bar to meet it.
            last_phase = index
            completed_phases = index
            if phase.kind == "single_support" and phase.swing:
                # Start the arc from where the foot actually is, not from the
                # foothold the planner assumed it reached. Those differ, and
                # the difference enters the swing task as a step change in
                # error at the exact moment the leg is meant to start moving.
                actual = np.asarray(data.xpos[body_id[phase.swing]], dtype=float)
                swing_origin = actual.copy()
                phase.swing_from_m = (
                    float(actual[0]),
                    float(actual[1]),
                    float(actual[2] - sole_offset.get(phase.swing, 0.0)),
                )

        progress = (now - phase.start_s) / max(phase.duration_s, 1e-9)
        sample = min(tick, len(com_position) - 1)

        tasks = [
            Task(
                name="balance",
                kind="centre_of_mass",
                weight=TASK_WEIGHT["balance"],
                target=[
                    float(com_position[sample][0]),
                    float(com_position[sample][1]),
                    float(start_com[2]),
                ],
                target_velocity=[
                    float(com_velocity[sample][0]),
                    float(com_velocity[sample][1]),
                    0.0,
                ],
                target_acceleration=[
                    float(com_acceleration[sample][0]),
                    float(com_acceleration[sample][1]),
                    0.0,
                ],
                natural_hz=balance_natural_hz,
            )
        ]
        if "momentum" not in disable:
            # Regulate centroidal angular momentum toward zero. This is the
            # other three of the six centroidal degrees of freedom; the balance
            # task above pins the linear three. Double support resists a
            # pitching moment passively through the contact distribution, which
            # is why standing never needed this and why a machine that stands
            # to 2 mm falls at its first single-support phase.
            #
            # The task was tried before ``Adot qdot`` existed and had to be
            # taken out again: without the bias the actuators were asked for
            # the whole centripetal momentum rate, which reached 477,000 N.m.
            tasks.append(
                Task(
                    name="momentum",
                    kind="momentum",
                    weight=TASK_WEIGHT["momentum"],
                    target=[0.0, 0.0, 0.0],
                    natural_hz=momentum_natural_hz,
                )
            )
        if root_name and root_name in rest_orientation and "upright" not in disable:
            tasks.append(
                Task(
                    name="upright",
                    kind="body_orientation",
                    body=root_name,
                    weight=TASK_WEIGHT["end_effector"],
                    target=[float(v) for v in rest_orientation[root_name]],
                    natural_hz=1.2,
                )
            )
        # Hold every stance foot flat. Without this the foot rolls onto a
        # corner, the contact set collapses to a single point, and a point
        # contact can make no moment at all — the centre of pressure freezes
        # and the centre of mass becomes uncontrollable however good the
        # reference is. Measured: ncon fell to 1 during single support.
        for stance in phase.stance:
            if stance in rest_orientation and "flat" not in disable:
                tasks.append(
                    Task(
                        name=f"flat_{stance}",
                        kind="body_orientation",
                        body=stance,
                        weight=TASK_WEIGHT["end_effector"],
                        target=[float(v) for v in rest_orientation[stance]],
                        natural_hz=1.5,
                    )
                )
        if phase.kind == "single_support" and phase.swing and "swing" not in disable:
            lift = SWING_HEIGHT_FRACTION * float(
                np.linalg.norm(
                    np.asarray(phase.swing_to_m)[:2]
                    - np.asarray(phase.swing_from_m)[:2]
                )
            )
            want = _swing_point(phase, progress, max(lift, 0.03))
            want[2] += sole_offset.get(phase.swing, 0.0)
            tasks.append(
                Task(
                    name="swing",
                    kind="body_position",
                    body=phase.swing,
                    weight=TASK_WEIGHT["end_effector"] * 2.0,
                    target=[float(v) for v in want],
                    natural_hz=swing_natural_hz,
                )
            )
        if base_dof and "posture" not in disable:
            tasks.append(
                Task(
                    name="posture",
                    kind="posture",
                    weight=TASK_WEIGHT["posture"],
                    target=[float(v) for v in posture_target],
                    natural_hz=0.6,
                )
            )

        allowed = set(phase.stance)
        contacts: list[ContactPoint] = []
        for slot in range(int(data.ncon)):
            contact = data.contact[slot]
            for geom in (int(contact.geom1), int(contact.geom2)):
                name = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])
                )
                if name in allowed:
                    contacts.append(
                        ContactPoint(
                            body=name,
                            position_m=tuple(float(v) for v in contact.pos),
                            friction=friction,
                        )
                    )
                    break

        solution = solve_whole_body(
            model, data, mujoco,
            tasks=tasks, contacts=contacts, torque_limit_nm=torque_limit_nm,
            unactuated_dofs_override=(
                np.arange(base_dof) if base_dof else None
            ),
        )
        worst_residual = max(worst_residual, solution.dynamics_residual)
        peak_torque = max(peak_torque, solution.peak_torque_nm)
        if solution.saturated:
            saturated += 1

        torque = np.asarray(solution.torque_nm, dtype=float)
        data.qfrc_applied[base_dof:] = torque
        result.joint_torque_nm.append([round(float(v), 4) for v in torque])

        for _ in range(steps_per_tick):
            mujoco.mj_step(model, data)

        tilt = _tilt_from_root(data)
        max_tilt = max(max_tilt, tilt)
        centre = np.asarray(data.subtree_com[0], dtype=float)
        tracking.append(float(np.linalg.norm(centre[:2] - com_position[sample])))
        if tilt > tilt_limit_deg:
            fell = True
            stopped_in = f"{phase.kind} phase {phase.index}"
            break

    result.tick_count = tick + 1
    result.phases_completed = completed_phases
    result.steps_taken = steps_taken
    result.fell_over = fell
    result.completed = (not fell) and completed_phases >= len(phases) - 1
    result.maximum_tilt_deg = max_tilt
    result.peak_torque_nm = peak_torque
    result.saturated_tick_count = saturated
    result.worst_foot_placement_error_m = placement_error
    result.worst_wrench_residual = worst_residual
    result.mean_com_tracking_error_m = float(np.mean(tracking)) if tracking else 0.0
    final = np.asarray(data.subtree_com[0], dtype=float)
    result.distance_travelled_m = float(np.linalg.norm(final[:2] - start_com[:2]))

    if fell:
        result.detail = (
            f"fell during {stopped_in} after {steps_taken} step(s) and "
            f"{result.distance_travelled_m:.2f} m: tilt reached "
            f"{max_tilt:.1f} deg past the {tilt_limit_deg:.0f} deg threshold"
        )
    elif result.completed:
        result.detail = (
            f"walked {steps_taken} step(s), {result.distance_travelled_m:.2f} m, "
            f"peak tilt {max_tilt:.1f} deg, mean centre-of-mass tracking error "
            f"{result.mean_com_tracking_error_m * 1000:.0f} mm, worst foot "
            f"placement error {placement_error * 1000:.0f} mm"
        )
    else:
        result.detail = (
            f"ran out of ticks in phase {completed_phases} of {len(phases)} "
            f"after {result.distance_travelled_m:.2f} m"
        )

    if saturated > 0.05 * max(result.tick_count, 1):
        result.warnings.append(
            f"the torque limit bound on {saturated / result.tick_count:.0%} of "
            "ticks. A gait that only works with unlimited torque is not a gait"
        )
    if placement_error > 0.05:
        result.warnings.append(
            f"a foot landed {placement_error * 1000:.0f} mm from where it was "
            "planned, so the footholds chosen against the terrain are not the "
            "ones being used"
        )
    if worst_residual > 0.05:
        result.warnings.append(
            f"the underactuated rows were violated by up to {worst_residual:.1%}: "
            "the tasks asked for motion the contacts could not produce"
        )
    return result


def _orientation_vector(data: Any, body: int) -> np.ndarray:
    """A body's attitude as a rotation vector, for use as a task target."""

    matrix = np.asarray(data.xmat[body], dtype=float).reshape(3, 3)
    angle = math.acos(max(min((np.trace(matrix) - 1.0) / 2.0, 1.0), -1.0))
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1],
    ]) / (2.0 * math.sin(angle))
    return axis * angle


def leg_pitch_joints(model: Any, data: Any, mujoco: Any, foot_body: str) -> list[int]:
    """The pitch joints of one leg, hip first, ankle last.

    Found by walking the kinematic chain from the foot to the root and keeping
    the joints whose *world* axis is lateral. It has to be the world axis:
    ``model.jnt_axis`` is expressed in each body's own frame, and on the FH-1
    every leg joint reads ``[0, 0, 1]`` there while the world axes are yaw,
    roll, pitch, pitch, pitch, roll. Filtering on the local value silently
    matched nothing and left the machine standing straight-legged — those are the ones that flex the
    leg in the sagittal plane. Hip yaw, hip roll and the foot roll are left
    alone; they do not change the leg's *length*, which is the quantity that
    matters here.
    """

    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, foot_body)
    if body < 0:
        return []
    chain: list[int] = []
    while body > 0:
        for joint in range(int(model.njnt)):
            if int(model.jnt_bodyid[joint]) != body:
                continue
            if int(model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_HINGE):
                continue
            axis = np.asarray(data.xaxis[joint], dtype=float)
            if abs(float(axis[1])) > 0.9:
                chain.append(joint)
        body = int(model.body_parentid[body])
    return list(reversed(chain))


@gated("physical_agent.hardware.walk.crouch")
def crouch(model: Any, data: Any, mujoco: Any, foot_bodies: tuple[str, ...],
           radians: float) -> int:
    """Bend the knees before asking the machine to step.

    A straight leg is an exact kinematic singularity for placing a foot: the
    three sagittal joints sit on one line, and no combination of them moves
    the foot along the leg's own axis. Measured on the FH-1 as it stands —
    hip, knee and ankle anchored at z = 0.604, 0.344 and 0.084, all collinear —
    the foot-position Jacobian's smallest singular value is 1e-5 against a
    largest of 0.63, a condition number of 1.2e5. The swing task then commands
    an enormous joint acceleration and the foot travels 6 mm while its target
    travels 250 mm, which reads exactly like a controller with no authority
    and is instead a controller being asked for a motion the pose cannot make.

    The same defect appeared independently on the planar test biped, where the
    second singular value was 0 to twelve figures. Two machines, one cause.

    Applied as hip ``+a``, knee ``-2a``, ankle ``+a``, which shortens the leg
    while leaving the sole parallel to the ground. Real bipeds walk with bent
    knees for this reason and not for comfort.
    """

    if radians <= 0.0:
        return 0
    touched = 0
    for foot in foot_bodies:
        joints = leg_pitch_joints(model, data, mujoco, foot)
        if len(joints) != 3:
            # Not a hip-knee-ankle leg. Bending an unknown chain by a guessed
            # pattern would be worse than leaving it straight and saying so.
            continue
        for joint, share in zip(joints, (1.0, -2.0, 1.0)):
            sign = float(np.sign(data.xaxis[joint][1])) or 1.0
            address = int(model.jnt_qposadr[joint])
            value = data.qpos[address] + sign * share * radians
            low, high = model.jnt_range[joint]
            if int(model.jnt_limited[joint]):
                value = float(np.clip(value, low, high))
            data.qpos[address] = value
        touched += 1
    if not touched:
        return 0
    mujoco.mj_forward(model, data)
    # Bending the knees pulls the feet up toward a base that has not moved, so
    # the machine is now standing in the air. Put it back on the floor: drop
    # the root by however far the lowest geom ended up above the ground. A free
    # base has its height at qpos[2]; anything else is a declared planar base
    # whose vertical slide is the second coordinate.
    lowest = min(
        float(data.geom_xpos[geom][2] - model.geom_rbound[geom])
        for geom in range(int(model.ngeom))
        if int(model.geom_bodyid[geom]) > 0
    )
    if int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE):
        data.qpos[2] -= lowest
    else:
        data.qpos[1] -= lowest
    mujoco.mj_forward(model, data)
    return touched


def _tilt_from_root(data: Any, root_body: int = 1) -> float:
    """Angle between the root body's own up-axis and world up, in degrees.

    Read off the body's orientation matrix rather than out of ``qpos``. The
    coordinate slice ``qpos[3:7]`` is a quaternion only when the root joint is
    free; on a planar machine those same four numbers are joint angles, and
    interpreting them as an attitude reported 180 degrees of tilt on the first
    tick of a machine that was standing perfectly still.
    """

    rotation = np.asarray(data.xmat[root_body], dtype=float).reshape(3, 3)
    upright = float(np.clip(rotation[2, 2], -1.0, 1.0))
    return float(np.degrees(np.arccos(upright)))


@gated("walk.verify")
def verify() -> dict[str, Any]:
    """Walk a real machine and report the result, whatever it is.

    There is no analytic answer to check against here — the value of this
    benchmark is that it is the composition, and the composition either carries
    a machine across the ground or it does not. What is checked is that the
    schedule is well formed (which is arithmetic) and then that the plant
    actually moves, which is the claim the previous session could not make.
    """

    import json as _json
    from pathlib import Path

    from .assembly import Assembly
    from .footstep import LegGeometry, plan_footsteps
    from .world import generate_world

    checks: list[dict[str, Any]] = []

    leg = LegGeometry(max_step_length_m=0.30, max_step_rise_m=0.15)
    plan = plan_footsteps(
        generate_world("flat", seed=1), leg=leg, goal_m=(1.0, 0.0), max_steps=8
    )
    phases = schedule_from_plan(plan)
    single = [item for item in phases if item.kind == "single_support"]
    doubles = [item for item in phases if item.kind == "double_support"]
    alternating = all(
        single[i].swing != single[i + 1].swing for i in range(len(single) - 1)
    )
    checks.append(
        {
            "check": "the schedule alternates feet and never swings a stance foot",
            "phases": len(phases),
            "single_support": len(single),
            "double_support": len(doubles),
            "alternating": alternating,
            "swing_never_in_stance": all(
                item.swing not in item.stance for item in single
            ),
            "passed": alternating
            and all(item.swing not in item.stance for item in single)
            and len(doubles) == len(single) + 1,
            "isolates": (
                "the schedule alone, which is arithmetic. A foot that is both "
                "swinging and load-bearing is the specific bug that makes a "
                "standing controller look like it is walking"
            ),
        }
    )

    path = Path("designs/fh1_humanoid.json")
    if path.exists():
        raw = _json.loads(path.read_text())
        assembly = Assembly.model_validate(raw.get("assembly", raw))
        outcome = execute_plan(assembly, plan, generate_world("flat", seed=1))
        checks.append(
            {
                "check": "the plan executes on the plant",
                "steps_taken": outcome.steps_taken,
                "distance_travelled_m": outcome.distance_travelled_m,
                "fell_over": outcome.fell_over,
                "maximum_tilt_deg": outcome.maximum_tilt_deg,
                "peak_torque_nm": outcome.peak_torque_nm,
                "worst_foot_placement_error_mm": (
                    outcome.worst_foot_placement_error_m * 1000
                ),
                "worst_wrench_residual": outcome.worst_wrench_residual,
                "detail": outcome.detail,
                "warnings": outcome.warnings,
                "passed": outcome.steps_taken >= 1 and not outcome.fell_over,
                "isolates": (
                    "the composition. Each of the three parts is verified "
                    "separately; this is the only thing that tests whether they "
                    "compose, and it is the claim that could not previously be "
                    "made"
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
    "DOUBLE_SUPPORT_FRACTION",
    "SWING_HEIGHT_FRACTION",
    "SWING_NATURAL_HZ",
    "WalkPhase",
    "WalkResult",
    "execute_plan",
    "schedule_from_plan",
    "verify",
]
