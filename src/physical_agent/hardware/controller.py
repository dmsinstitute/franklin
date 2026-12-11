"""One controller for every machine Franklin builds.

Franklin compiles humanoids, quadrupeds, arms, gantries, folding mechanisms and
gimbals through a single morphology-neutral pipeline, and then had exactly one
controller: a standing balance controller with a humanoid's assumptions welded
into its structure. A gantry could not use it. An arm could not use it. And it
was *itself* structurally wrong in a way that only showed up when the machine
moved, because the posture task was added to the contact task rather than
ranked against it — so on a walking machine the two competed over the stance
leg and no choice of gain could resolve a priority that was never posed.

Both problems have the same answer, which is why this module replaces rather
than patches. Every robot control problem has the same shape:

    find joint torques such that the machine obeys its own dynamics,
    respects its contacts, and satisfies a list of objectives in priority
    order

Nothing in that sentence mentions legs. A gantry holding a position, an arm
tracking a trajectory, a quadruped standing on three feet, a humanoid stepping
— they differ only in which tasks are in the list and which bodies are in
contact. Writing the general problem once and posing each machine as a task
list is both the correct engineering and, here, considerably less code than the
special cases it removes.

The formulation
---------------
Unknowns are the generalised accelerations and the contact forces, the latter
parameterised in the generator rays of their own linearised friction cones so
that "inside the cone" is the same statement as "coefficients are
non-negative". That turns a constrained quadratic program into a bounded
least-squares problem, which scipy solves directly and exactly.

Rows, in descending weight:

* **Underactuated dynamics.** A floating base has six degrees of freedom no
  motor can reach; whatever moves them must come from contact. These rows are
  the physics and are weighted so they cannot be traded away. On a fixed-base
  machine there are none, and the formulation degrades to ordinary inverse
  dynamics without a special case — which is what makes a gantry and a
  humanoid the same problem.
* **Contact.** A foot that is bearing load does not accelerate.
* **Tasks**, at whatever weights the caller ranks them.

Torques then follow from the dynamics: ``tau = M qddot + h - J_c^T f``, taken
on the actuated rows only.

Soft priority, and saying so
----------------------------
This is a weighted least-squares problem with separated weights, not a strict
null-space cascade. A strict hierarchy guarantees a low-priority task can never
disturb a high-priority one; weights merely make it expensive. The difference
matters when tasks genuinely conflict, and the honest description is that a
sufficiently large low-priority error can still perturb balance here.

Weights are separated by four orders, which puts the crossover far outside the
range these tasks operate in — and unlike the arrangement it replaces, posture
*is* ranked below balance rather than summed with it, which was the actual
defect.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

#: Weight on the underactuated dynamics rows. These are not an objective, they
#: are the equations of motion, and they are weighted to be effectively a
#: constraint.
DYNAMICS_WEIGHT = 1.0e6

#: Weight on the no-slip condition at a loaded contact.
CONTACT_WEIGHT = 1.0e4

#: Suggested weights for common tasks, four orders apart so the ranking is
#: unambiguous. Callers may override; these exist so that "balance outranks
#: posture" is a default rather than something every caller re-derives.
TASK_WEIGHT: dict[str, float] = {
    "balance": 1.0e2,
    "end_effector": 1.0e1,
    "posture": 1.0e-2,
    # Centroidal angular momentum. Lower than balance because its residual is
    # a moment rather than an acceleration — the two are weighted against each
    # other inside one least-squares problem, so the number here is not
    # comparable to the others by eye and was set by measurement.
    "momentum": 1.0e0,
}

#: Ridge on the generalised accelerations, and on the contact-force
#: coefficients.
#:
#: Not a detail. Nothing in the problem costs ``qddot`` itself, so without a
#: ridge the solution is free to take any value in the null space of the tasks
#: — dynamics and contacts stay satisfied, every residual the solver reports
#: stays small, and the accelerations are nonsense. Measured on a standing
#: humanoid whose balance task wanted roughly zero: the solver planned a base
#: acceleration of -8.4 m/s^2, asked the ground for 25 N of lateral force to
#: back it, and the plant delivered 0.1 N. The controller could not tell,
#: because it was answering the question it had been asked.
#:
#: Kept small deliberately. Tikhonov regularisation only has to break ties: at
#: this size it selects the minimum-acceleration member of the null space
#: without perturbing any task that is actually determined. Raising it to 100
#: does stop a walking humanoid falling over — by stopping it moving at all,
#: 0.01 m in seven steps, which is a brake rather than a controller. If a large
#: ridge is what makes a machine stable, the tasks are asking for something the
#: contacts cannot deliver and the ridge is hiding it.
ACCELERATION_RIDGE = 1.0e-4
#: Tie-breaker on contact force, and nothing more. It was briefly raised to
#: 1e-2 to control the self-squeeze described under INTERNAL_FORCE_WEIGHT, which
#: worked and was the wrong place to fix it: a ridge large enough to bound the
#: squeeze also fights the load-bearing force the machine needs, and the result
#: was non-monotonic — 1e-4 behaved worse than either 1e-6 or 1e-2. With the
#: internal component penalised where it actually lives, peak torque across
#: 1e-6, 1e-4 and 1e-2 is 644, 659 and 674 N.m: flat, so this constant is back
#: to breaking ties and no longer hides anything.
FORCE_RIDGE = 1.0e-6

#: Rays used to linearise each friction cone. Four is the standard pyramid and
#: under-approximates the cone, so a solution inside it is inside the real one.
FRICTION_RAYS = 4

#: Damping for task directions the current pose can barely produce, as a
#: fraction of the task's own largest singular value.
#:
#: Every machine has poses where some task direction costs almost nothing to
#: ask for and almost everything to deliver. A two-link arm at full extension
#: cannot move its hand along its own axis. A gantry cannot rotate its carriage.
#: A leg with hip, knee and ankle collinear cannot place its foot along the leg.
#: These are the same fact, and the arithmetic is identical: the task Jacobian
#: has a singular value near zero, so satisfying that direction needs a joint
#: acceleration near infinity.
#:
#: Undamped, the solver does exactly as asked. Measured on the FH-1 standing
#: straight-legged, the foot Jacobian's singular values were 0.63, 0.59 and
#: 1e-5; the swing task then demanded torques that saturated every actuator
#: while the foot moved 6 mm in a 250 mm step. Nothing in the report said the
#: pose was the problem — the solver's own residuals stayed small, because it
#: was answering the question it was asked.
#:
#: The demand is projected onto the task's own singular directions and each is
#: scaled by ``s^2 / (s^2 + lambda^2)``: directions the machine can produce pass
#: through untouched, directions it cannot are given up rather than chased. This
#: is Levenberg-Marquardt damping applied to the target instead of the matrix,
#: which keeps the problem a plain least squares and keeps every other task's
#: weighting meaningful.
SINGULARITY_DAMPING = 0.02

#: A task direction below this fraction of the task's largest singular value is
#: reported as unreachable. Reporting is separate from damping on purpose:
#: damping keeps the machine safe, reporting is what tells the caller their
#: request was impossible in this pose rather than merely hard.
UNREACHABLE_FRACTION = 0.01

#: Report a task once this share of its demand has been given up. Low, because
#: a task quietly losing a tenth of what it asked for is exactly the kind of
#: thing that reads as a tuning problem for a week.
REPORT_GIVEN_UP = 0.05

#: Weight on contact forces that produce no net wrench.
#:
#: Whenever two or more contacts form a closed chain through the machine — two
#: feet on the ground, two fingers on an object, a hand and a knee braced
#: against a wall — the map from contact forces to net wrench acquires a null
#: space. Forces in it squeeze the machine against itself and cancel exactly, so
#: no task and no dynamics row objects to them at any magnitude. Measured on a
#: 28.6 kg planar biped in double support: 84,801 N.m of commanded joint torque
#: from a squeeze that contributed nothing.
#:
#: Penalising it specifically is better than the blunt ridge on all forces that
#: stood here before. A ridge that is large enough to control the squeeze also
#: fights the load-bearing forces the machine genuinely needs, which is why the
#: old constant behaved non-monotonically: 1e-4 was worse than either 1e-6 or
#: 1e-2, because it traded one failure for the other.
INTERNAL_FORCE_WEIGHT = 1.0e1

TaskKind = Literal[
    "centre_of_mass", "body_position", "body_orientation", "posture", "momentum"
]


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class Task(BaseModel):
    """One objective in the controller's list.

    A task is a desired acceleration of some quantity, plus how much it matters
    relative to the others. That is the whole vocabulary, and it is enough to
    express standing, walking, reaching, pointing and holding still.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    kind: TaskKind
    weight: float = 1.0
    #: For ``body_position`` and ``body_orientation``: which body.
    body: str = ""
    #: Target, in the units of the quantity: metres for a position, radians for
    #: an orientation error vector, radians per joint for a posture.
    target: list[float] = Field(default_factory=list)
    #: Target velocity. Zero means "arrive and stop", which is usually right.
    target_velocity: list[float] = Field(default_factory=list)
    #: Feedforward acceleration of the reference itself.
    #:
    #: Not optional when the reference is curved, and its absence is subtle:
    #: with only position and velocity terms the task commands zero
    #: acceleration whenever the error is zero, so the only way it can produce
    #: the acceleration a trajectory needs is by first falling behind it. The
    #: lag settles at exactly ``a_reference / kp``. On a walking humanoid that
    #: was 2.35 / 25.3 = 93 mm of standing centre-of-mass error against a foot
    #: half-width of 45 mm — the machine tracked as well as it possibly could
    #: and fell over anyway, with the solver reporting a small residual
    #: throughout because it was meeting the task it had been given.
    target_acceleration: list[float] = Field(default_factory=list)
    #: Proportional and derivative gains on the task error. Derived from a
    #: natural frequency rather than typed when ``natural_hz`` is set.
    kp: float = 0.0
    kd: float = 0.0
    natural_hz: float = 0.0
    damping_ratio: float = 1.0
    #: Restrict the task to these axes, e.g. (0, 1) to control x and y only.
    axes: list[int] | None = None

    def gains(self) -> tuple[float, float]:
        if self.natural_hz > 0:
            omega = 2.0 * math.pi * self.natural_hz
            return omega**2, 2.0 * self.damping_ratio * omega
        return self.kp, self.kd


class ContactPoint(BaseModel):
    """A point the machine is pushing through."""

    model_config = ConfigDict(extra="forbid")

    body: str
    position_m: tuple[float, float, float]
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    friction: float = 0.7


class TaskReach(BaseModel):
    """A task the current pose cannot fully satisfy, whatever the torques.

    Reported rather than inferred. A task whose demand lies partly in a
    direction the Jacobian cannot produce is not a tuning problem and will not
    respond to gains; the caller has to change the pose, the machine, or the
    request. Saying which of the three is not the controller's business, but
    saying that one of them is needed very much is.
    """

    model_config = ConfigDict(extra="forbid")

    task: str
    #: Share of the demanded acceleration the solver declined to chase, because
    #: this pose would need a near-infinite joint acceleration to produce it.
    given_up_fraction: float = 0.0
    #: The part of that lying in directions which are unreachable outright
    #: rather than merely expensive.
    unreachable_fraction: float = 0.0


class ControlSolution(BaseModel):
    """What the controller decided, and how well it could do it."""

    model_config = ConfigDict(extra="forbid")

    torque_nm: list[float] = Field(default_factory=list)
    contact_force_n: list[list[float]] = Field(default_factory=list)
    #: Per task: the acceleration error left after the solve, relative to what
    #: was asked for. A task that cannot be met says so by name.
    task_residual: dict[str, float] = Field(default_factory=dict)
    #: How far the underactuated rows were violated. This is the one number
    #: that says whether the answer is physical: large means the solver bought
    #: task performance with forces the contacts cannot supply.
    dynamics_residual: float = 0.0
    contact_residual: float = 0.0
    saturated: bool = False
    peak_torque_nm: float = 0.0
    solver_iterations: int = 0
    #: Tasks asking for motion this pose cannot make. Empty is the normal case.
    unreachable: list[TaskReach] = Field(default_factory=list)
    #: Dimension of the contact-force null space — how many independent ways
    #: this contact set lets the machine squeeze itself for free.
    internal_force_modes: int = 0
    feasible: bool = True
    note: str = ""


def friction_basis(normal: np.ndarray, friction: float) -> np.ndarray:
    """Generator rays of a linearised friction cone about a normal."""

    normal = np.asarray(normal, dtype=float)
    length = float(np.linalg.norm(normal))
    if length < 1e-12:
        raise ValueError("a contact normal cannot be zero length")
    normal = normal / length
    reference = np.array([1.0, 0.0, 0.0])
    if abs(float(normal @ reference)) > 0.9:
        reference = np.array([0.0, 1.0, 0.0])
    first = np.cross(normal, reference)
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    rays = []
    for index in range(FRICTION_RAYS):
        angle = 2.0 * math.pi * index / FRICTION_RAYS
        tangent = math.cos(angle) * first + math.sin(angle) * second
        rays.append(normal + friction * tangent)
    return np.column_stack(rays)


def unactuated_dofs(model: Any, mujoco: Any) -> np.ndarray:
    """Velocity indices no motor can reach.

    Free and ball joints only. Those are unambiguous: nothing spans them, so
    whatever moves them comes from contact.

    A *planar* float — two slides and a hinge on the root body — is also a set
    of base freedoms, and it is deliberately not detected here, because the
    same three joints are indistinguishable from a shoulder and an elbow. A
    two-link arm's first hinge also sits on the root body, and a rule that
    guessed would have declared it unactuated and refused to drive it. Pass
    ``unactuated_dofs_override`` to declare a planar base.

    The previous rule was "the first joint is free, therefore exactly six",
    which is right for a humanoid and wrong for everything else. It was wrong
    in the direction that mattered most: it made a planar test machine
    impossible to build, so this controller could only ever be exercised on
    machines too large to check by hand.
    """

    free: list[int] = []
    for joint in range(int(model.njnt)):
        kind = int(model.jnt_type[joint])
        address = int(model.jnt_dofadr[joint])
        if kind == int(mujoco.mjtJoint.mjJNT_FREE):
            free.extend(range(address, address + 6))
        elif kind == int(mujoco.mjtJoint.mjJNT_BALL):
            free.extend(range(address, address + 3))
    return np.array(sorted(set(free)), dtype=int)



def damp_unreachable(
    jacobian: np.ndarray,
    desired: np.ndarray,
    *,
    damping: float = SINGULARITY_DAMPING,
    report_below: float = UNREACHABLE_FRACTION,
) -> tuple[np.ndarray, float, float]:
    """Give up on task directions this pose cannot produce, and say how much.

    Morphology-neutral by construction: it only looks at the task's own
    Jacobian, so a leg at a straight knee, an arm at full stretch and a gantry
    asked to rotate are the same case and get the same treatment.

    Returns the damped demand, the fraction of the demand that was given up,
    and the share of it that lay in outright unreachable directions.
    """

    if jacobian.size == 0 or desired.size == 0:
        return desired, 0.0, 1.0
    left, singular, _ = np.linalg.svd(np.atleast_2d(jacobian), full_matrices=False)
    if singular.size == 0 or float(singular[0]) <= 0.0:
        # No direction is reachable at all; asking for anything is hopeless.
        return np.zeros_like(desired), 1.0, math.inf
    largest = float(singular[0])
    lam = damping * largest
    # Components of the demand along each of the task's own singular directions.
    along = left.T @ desired
    scale = singular**2 / (singular**2 + lam**2)
    damped = left @ (along * scale)

    # How much of the request was given up. This, and not the Jacobian's
    # condition number, is the number worth reporting: a machine always has
    # structurally dead task directions — a planar biped can never accelerate
    # sideways — and their presence makes the condition number infinite whether
    # or not anything was actually asked of them. What matters is whether the
    # *demand* had a component the pose could not deliver.
    magnitude = float(np.linalg.norm(desired))
    if magnitude <= 1e-12:
        return damped, 0.0, 0.0
    given_up = 1.0 - float(np.linalg.norm(damped)) / magnitude
    # The share sitting in directions that are unreachable outright, as opposed
    # to merely expensive.
    dead = float(np.linalg.norm(along[singular < report_below * largest])) / magnitude
    return damped, float(np.clip(given_up, 0.0, 1.0)), float(np.clip(dead, 0.0, 1.0))


def chain_dofs(model: Any, mujoco: Any, body_name: str,
               exclude: set[int] | None = None) -> list[int]:
    """Velocity indices between a body and the world, root excluded.

    Morphology-neutral: it follows whatever chain the model actually has, so
    the "limb" of a leg, an arm, a gantry carriage or a gimbal is found the
    same way and none of them is named here.
    """

    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body < 0:
        return []
    skip = exclude or set()
    found: list[int] = []
    while body > 0:
        for joint in range(int(model.njnt)):
            if int(model.jnt_bodyid[joint]) != body:
                continue
            kind = int(model.jnt_type[joint])
            width = 6 if kind == int(mujoco.mjtJoint.mjJNT_FREE) else (
                3 if kind == int(mujoco.mjtJoint.mjJNT_BALL) else 1
            )
            address = int(model.jnt_dofadr[joint])
            found.extend(
                index for index in range(address, address + width)
                if index not in skip
            )
        body = int(model.body_parentid[body])
    return sorted(set(found))


def manipulability(model: Any, data: Any, mujoco: Any, body_name: str,
                   dofs: list[int]) -> float:
    """How well a limb can still move its tip, in its worst direction.

    The smallest singular value of the tip's position Jacobian restricted to
    the limb's own freedoms. Zero means the limb is at a singularity and some
    direction of tip motion is unavailable at any joint speed whatsoever.

    This is the quantity behind a straight knee, a fully extended arm and a
    gantry asked to rotate. One number, one meaning, every machine.
    """

    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    if body < 0 or not dofs:
        return 0.0
    jacp = np.zeros((3, int(model.nv)))
    jacr = np.zeros((3, int(model.nv)))
    mujoco.mj_jac(model, data, jacp, jacr, data.xpos[body], body)

    # Measured inside the directions the *whole machine* can move this tip at
    # all. A planar machine cannot move anything sideways, so the plain
    # smallest singular value of a 3-row Jacobian is zero for it in every pose,
    # singular or not — the metric would report a permanent emergency and have
    # no gradient to climb. Projecting onto the machine's own reachable
    # directions first asks the question that was meant: of the motions this
    # tip can have, how well can this limb produce its worst one.
    whole = np.linalg.svd(jacp, compute_uv=False)
    if whole.size == 0 or float(whole[0]) <= 0.0:
        return 0.0
    basis, scales, _ = np.linalg.svd(jacp, full_matrices=False)
    live = basis[:, scales > float(whole[0]) * 1e-6]
    if live.shape[1] == 0:
        return 0.0
    singular = np.linalg.svd(live.T @ jacp[:, dofs], compute_uv=False)
    return float(singular[-1]) if singular.size else 0.0


def escape_singularity(
    model: Any, data: Any, mujoco: Any, bodies: tuple[str, ...], *,
    iterations: int = 60, rate: float = 0.15, epsilon: float = 1e-4,
    margin: float = 0.05, base_dofs: Any = None,
) -> dict[str, Any]:
    """Move the machine off its singular poses, whatever shape it is.

    The general replacement for "bend the knees". A machine parked where a limb
    cannot move its own tip will fail any task that asks it to, and will fail
    in the most misleading way available: the solver reports small residuals,
    the actuators saturate, and the tip does not move. Measured on the FH-1
    standing straight-legged, the swing foot travelled 6 mm while its target
    travelled 250 mm.

    Rather than encode what a leg is, this climbs :func:`manipulability` by
    finite differences over each limb's own freedoms, so it works on an arm at
    full stretch and a leg at a straight knee without knowing which it has. The
    objective is the *worst* limb, because a machine is only as placeable as
    its least placeable end.

    It stops as soon as the worst limb clears ``margin``, and that bound is the
    difference between a fix and a new problem. Run to convergence it maximises
    manipulability, which is not what anyone wants: the most placeable pose for
    a humanoid's feet is a deep splayed crouch that cannot then walk, and
    letting it run took the FH-1 from 2 steps to 0. What is wanted is the
    smallest change that leaves the singularity, so the nominal pose — which
    somebody chose for other good reasons — is disturbed as little as possible.

    Joint limits are respected, and the base is left alone: moving a floating
    base is not a pose change, it is teleportation.
    """

    # Base freedoms are excluded, and a planar base has to be declared for the
    # same reason unactuated_dofs refuses to guess it. Left in, they dominate
    # the metric completely: a prismatic base moves the tip with unit gain, so
    # every pose scores 1.0 and every singularity is invisible.
    if base_dofs is None:
        base_dofs = unactuated_dofs(model, mujoco)
    base = {int(index) for index in np.asarray(base_dofs, dtype=int).ravel()}
    limbs = {name: chain_dofs(model, mujoco, name, base) for name in bodies}
    limbs = {name: dofs for name, dofs in limbs.items() if dofs}
    if not limbs:
        return {"moved": False, "reason": "no limb chains found", "bodies": list(bodies)}

    dof_to_qpos: dict[int, int] = {}
    for joint in range(int(model.njnt)):
        if int(model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_HINGE) and \
           int(model.jnt_type[joint]) != int(mujoco.mjtJoint.mjJNT_SLIDE):
            continue
        dof_to_qpos[int(model.jnt_dofadr[joint])] = int(model.jnt_qposadr[joint])

    # Climb the *sum* and report the *minimum*. A hard minimum has no usable
    # gradient here: with two legs both exactly singular, perturbing one joint
    # improves that leg while the other stays at zero, so the minimum does not
    # move and every finite difference comes back as zero. Measured — the first
    # version of this reported "moved: False, manipulability 0.0 -> 0.0" on
    # every machine tried, which looks like a machine that cannot be helped and
    # was an objective that could not see help arriving. The sum separates the
    # limbs, and each climbs on its own.
    def total() -> float:
        mujoco.mj_forward(model, data)
        return float(sum(
            manipulability(model, data, mujoco, name, dofs)
            for name, dofs in limbs.items()
        ))

    def worst() -> float:
        mujoco.mj_forward(model, data)
        return min(
            manipulability(model, data, mujoco, name, dofs)
            for name, dofs in limbs.items()
        )

    movable = sorted({d for dofs in limbs.values() for d in dofs if d in dof_to_qpos})
    before = worst()
    current = total()
    if before >= margin:
        return {
            "moved": False, "reason": "already clear of any singularity",
            "manipulability_before": round(before, 8),
            "manipulability_after": round(before, 8),
            "limbs": {name: len(dofs) for name, dofs in limbs.items()},
        }
    for _ in range(iterations):
        if worst() >= margin:
            break
        gradient = np.zeros(len(movable))
        for slot, dof in enumerate(movable):
            address = dof_to_qpos[dof]
            saved = float(data.qpos[address])
            data.qpos[address] = saved + epsilon
            gradient[slot] = (total() - current) / epsilon
            data.qpos[address] = saved
        norm = float(np.linalg.norm(gradient))
        if norm < 1e-9:
            break
        for slot, dof in enumerate(movable):
            address = dof_to_qpos[dof]
            joint = int(np.argmax(model.jnt_dofadr == dof))
            value = float(data.qpos[address]) + rate * gradient[slot] / norm
            if int(model.jnt_limited[joint]):
                low, high = model.jnt_range[joint]
                value = float(np.clip(value, low, high))
            data.qpos[address] = value
        improved = total()
        if improved <= current + 1e-9:
            break
        current = improved
    mujoco.mj_forward(model, data)
    after = worst()
    return {
        "moved": after > before + 1e-9,
        "manipulability_before": round(before, 8),
        "manipulability_after": round(after, 8),
        "limbs": {name: len(dofs) for name, dofs in limbs.items()},
    }


@gated("physical_agent.hardware.controller.place_on_ground")
def place_on_ground(model: Any, data: Any, mujoco: Any) -> float:
    """Drop the machine until its lowest geometry rests at z = 0.

    General, and needed after any pose change: shortening a limb pulls the tip
    up toward a base that has not moved, so the machine ends up standing in the
    air and the first uncontrolled instant of the episode is a fall. Applied to
    a free base's height coordinate, or to a declared planar base's vertical
    slide.
    """

    mujoco.mj_forward(model, data)
    lowest = min(
        (float(data.geom_xpos[geom][2] - model.geom_rbound[geom])
         for geom in range(int(model.ngeom))
         if int(model.geom_bodyid[geom]) > 0),
        default=0.0,
    )
    kind = int(model.jnt_type[0])
    if kind == int(mujoco.mjtJoint.mjJNT_FREE):
        data.qpos[2] -= lowest
    elif kind == int(mujoco.mjtJoint.mjJNT_SLIDE) and int(model.njnt) > 1:
        data.qpos[1] -= lowest
    else:
        return 0.0
    mujoco.mj_forward(model, data)
    return float(lowest)


def internal_force_basis(
    contact_map: np.ndarray, wrench_map: np.ndarray
) -> np.ndarray:
    """Contact-force directions that produce no net wrench on the machine.

    General to any machine with a closed contact chain — two feet, two fingers,
    a hand and a knee. ``wrench_map`` takes the ray coefficients to the net
    wrench; anything in its null space is the machine squeezing itself, cancels
    exactly, and is therefore invisible to every other row in the problem.

    Returns a matrix whose rows span that null space, or an empty array when
    there is only one contact and no squeeze is possible.
    """

    if wrench_map.size == 0 or wrench_map.shape[1] == 0:
        return np.zeros((0, contact_map.shape[1] if contact_map.size else 0))
    _, singular, right = np.linalg.svd(wrench_map, full_matrices=True)
    rank = int(np.sum(singular > max(singular[0], 1e-12) * 1e-9)) if singular.size else 0
    return right[rank:]


def _world_inertia(model: Any, data: Any, body: int) -> np.ndarray:
    """A body's rotational inertia about its own centre, in world axes.

    ``model.body_inertia`` is diagonal in the body's *inertial* frame, which is
    not its body frame — MuJoCo stores the rotation between them in
    ``body_iquat`` and the composed world orientation in ``data.ximat``.
    Rotating the diagonal by ``xmat`` instead treats a link's principal axes as
    if they lined up with its joint frame. For a symmetric test body they do,
    which is how the substitution survives every simple fixture; for a humanoid
    thigh they do not. On a three-body flyer with skewed inertial frames it put
    the centroidal momentum rate 126% wrong, and being airborne — where the
    true rate about the centroid is exactly zero — is what made that visible.
    """

    rotation = np.asarray(data.ximat[body], dtype=float).reshape(3, 3)
    diagonal = np.diag(np.asarray(model.body_inertia[body], dtype=float))
    return rotation @ diagonal @ rotation.T


class _BiasCache:
    """Bias accelerations for every body, computed once per control tick.

    ``Jdot qdot`` is the centripetal term: the acceleration a point already has
    because the machine is moving, before any actuator does anything. It is
    zero at rest and grows with the square of velocity, which is why a
    controller that omits it tracks perfectly standing still and drifts under
    motion in a way that reads as a tuning problem and is not one.

    It is obtained from MuJoCo's own recursion rather than by differencing
    Jacobians. The first attempt here did difference them, a hundred-thousandth
    of a second apart, and drove commanded torque to 497,000 N.m on a walking
    humanoid while the solver's own residual stayed at 1e-8 — a correct answer
    to a corrupted question.

    The identity, established by measurement rather than by reading the
    convention off a docstring:

        Jdot qdot  =  mj_objectAcceleration(with qacc zeroed).linear + gravity

    The gravity term is there because MuJoCo initialises the world body's
    acceleration to minus gravity, so a body in free fall reads zero. At rest
    this returns exactly zero, and in motion it matches a finite-difference
    ground truth to about 3e-6.
    """

    def __init__(self, model: Any, data: Any, mujoco: Any) -> None:
        self._model = model
        self._data = data
        self._mujoco = mujoco
        self._gravity = np.asarray(model.opt.gravity, dtype=float)
        self._linear: dict[int, np.ndarray] = {}
        self._angular: dict[int, np.ndarray] = {}
        self._omega: dict[int, np.ndarray] = {}

        saved = np.asarray(data.qacc, dtype=float).copy()
        data.qacc[:] = 0.0
        mujoco.mj_rnePostConstraint(model, data)
        acceleration = np.zeros(6)
        velocity = np.zeros(6)
        for body in range(int(model.nbody)):
            mujoco.mj_objectAcceleration(
                model, data, mujoco.mjtObj.mjOBJ_BODY, body, acceleration, 0
            )
            mujoco.mj_objectVelocity(
                model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0
            )
            self._linear[body] = acceleration[3:].copy() + self._gravity
            self._angular[body] = acceleration[:3].copy()
            self._omega[body] = velocity[:3].copy()
        data.qacc[:] = saved
        mujoco.mj_rnePostConstraint(model, data)

    def at_point(self, body: int, point: np.ndarray | None = None) -> np.ndarray:
        """Linear bias acceleration of a point rigidly attached to a body.

        A contact point is not a body origin. Carrying the point across needs
        both the angular bias acting through the offset and the centripetal
        term of the body's own rotation about it — omitting the second is the
        classic way a controller works on a slow machine and not a quick one.
        """

        linear = self._linear[body]
        if point is None:
            return linear
        offset = np.asarray(point, dtype=float) - np.asarray(
            self._data.xpos[body], dtype=float
        )
        omega = self._omega[body]
        return (
            linear
            + np.cross(self._angular[body], offset)
            + np.cross(omega, np.cross(omega, offset))
        )

    def angular(self, body: int) -> np.ndarray:
        return self._angular[body]

    def centroidal_angular(self) -> np.ndarray:
        """``Adot qdot`` for angular momentum about the centre of mass.

        The term that was missing, and the reason adding an angular-momentum
        task tripled the step count and then drove commanded torque to 477,000
        N.m: the task asked for ``A qddot = hdot_desired`` while the true
        relation is ``hdot = A qddot + Adot qdot``, so the whole bias was being
        demanded of the actuators.

        It is *not* the centre-of-mass bias, which is why substituting that was
        refused. It comes from the same recursion the point bias does, summed
        as Newton-Euler about the centroid. Centroidal angular momentum is

            h = sum_i [ I_i w_i + m_i (c_i - c_G) x v_i ]

        and differentiating gives four groups, one of which vanishes::

            sum_i m_i (v_i - v_G) x v_i
              = sum_i m_i v_i x v_i - v_G x sum_i m_i v_i
              = 0 - v_G x (m v_G) = 0

        The gyroscopic group survives because a rotating body's world-frame
        inertia is not constant: with ``I = R I_body R^T``, ``Idot = [w x] I -
        I [w x]``, so ``Idot w = w x (I w)``. What is left is

            Adot qdot = sum_i [ w_i x (I_i w_i)
                                + I_i alpha_i + m_i (c_i - c_G) x a_i ]

        evaluated with ``qddot = 0``, which is exactly what this cache holds.
        Each body's acceleration is taken at *its own* centre of mass, not its
        frame origin — those differ by the inertial offset, and for a humanoid
        thigh that offset is most of the link.
        """

        model = self._model
        data = self._data
        centre = np.asarray(data.subtree_com[0], dtype=float)
        total = np.zeros(3)
        for body in range(1, int(model.nbody)):
            mass = float(model.body_mass[body])
            if mass <= 0:
                continue
            body_centre = np.asarray(data.xipos[body], dtype=float)
            inertia = _world_inertia(model, data, body)
            omega = self._omega[body]
            total += (
                np.cross(omega, inertia @ omega)
                + inertia @ self._angular[body]
                + mass * np.cross(body_centre - centre, self.at_point(body, body_centre))
            )
        return total

    def centre_of_mass(self) -> np.ndarray:
        """Bias acceleration of the whole machine's centre of mass.

        The mass-weighted average of every body's, taken at each body's own
        centre of mass rather than its frame origin — those differ by the
        inertial offset, and using the frame origin quietly mis-weights every
        link whose mass is not at its joint.
        """

        model = self._model
        total = 0.0
        moment = np.zeros(3)
        for body in range(1, int(model.nbody)):
            mass = float(model.body_mass[body])
            if mass <= 0:
                continue
            rotation = np.asarray(self._data.xmat[body], dtype=float).reshape(3, 3)
            centre = np.asarray(self._data.xpos[body], dtype=float) + rotation @ np.asarray(
                model.body_ipos[body], dtype=float
            )
            moment += mass * self.at_point(body, centre)
            total += mass
        return moment / total if total > 0 else np.zeros(3)



def _task_bias(
    model: Any, data: Any, mujoco: Any, task: Task, cache: Any
) -> np.ndarray | None:
    """The ``Jdot qdot`` term for one task, or None when it does not have one."""

    if cache is None:
        return None
    if task.kind == "centre_of_mass":
        return cache.centre_of_mass()
    if task.kind == "momentum":
        # Adot qdot, from the same recursion the point bias uses. This was the
        # one term the walking composition was missing; without it the task
        # demanded the entire centripetal momentum rate of the actuators and
        # drove commanded torque to 477,000 N.m. Validated against Newton-Euler
        # about the centroid to 2e-13 N.m on a machine in free flight.
        return cache.centroidal_angular()
    if task.kind in {"body_position", "body_orientation"}:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, task.body)
        if body < 0:
            return None
        if task.kind == "body_position":
            return cache.at_point(body)
        return cache.angular(body)
    # A posture task's Jacobian is a constant selection matrix, so its
    # derivative is exactly zero. Saying so beats computing it.
    return None


@gated("controller.solve_whole_body")
def solve_whole_body(
    model: Any,
    data: Any,
    mujoco: Any,
    *,
    tasks: list[Task],
    contacts: list[ContactPoint] | None = None,
    torque_limit_nm: float = 200.0,
    unactuated_dofs_override: Any = None,
    scratch: Any = None,
    include_bias_acceleration: bool = True,
) -> ControlSolution:
    """Solve one control tick for any machine.

    No morphology appears here. A humanoid, an arm and a gantry differ only in
    their task lists and their contacts, which is the point.
    """

    from scipy.optimize import lsq_linear

    contacts = list(contacts or [])
    nv = int(model.nv)
    passive = (
        np.asarray(unactuated_dofs_override, dtype=int)
        if unactuated_dofs_override is not None
        else unactuated_dofs(model, mujoco)
    )
    driven = np.array(
        [index for index in range(nv) if index not in set(passive.tolist())],
        dtype=int,
    )

    mass = np.zeros((nv, nv), dtype=np.float64)
    mujoco.mj_fullM(model, data, mass)
    bias = np.asarray(data.qfrc_bias, dtype=float)

    bias_cache = _BiasCache(model, data, mujoco) if include_bias_acceleration else None

    # Contact force basis and the map from ray coefficients to generalised
    # force. Parameterising in the cone's own rays is what makes the friction
    # constraint a simple non-negativity, so the whole problem stays a bounded
    # least squares.
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    contact_map = np.zeros((nv, 0))
    contact_jacobians: list[np.ndarray] = []
    bases: list[np.ndarray] = []
    columns: list[np.ndarray] = []
    for contact in contacts:
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, contact.body)
        if body < 0:
            raise ValueError(f"no body named {contact.body!r} to contact through")
        mujoco.mj_jac(
            model, data, jacp, jacr,
            np.asarray(contact.position_m, dtype=float), body,
        )
        jacobian = jacp.copy()
        contact_jacobians.append(jacobian)
        basis = friction_basis(np.asarray(contact.normal, dtype=float), contact.friction)
        bases.append(basis)
        columns.append(jacobian.T @ basis)
    if columns:
        contact_map = np.hstack(columns)
    rays = contact_map.shape[1]

    rows: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    labels: list[tuple[str, int, int]] = []
    unreachable_tasks: list[TaskReach] = []

    def _add(block: np.ndarray, right: np.ndarray, weight: float, label: str) -> None:
        start = sum(item.shape[0] for item in rows)
        rows.append(block * weight)
        targets.append(np.asarray(right, dtype=float) * weight)
        labels.append((label, start, start + block.shape[0]))

    # 1. Underactuated dynamics: the base rows have no actuator behind them.
    if len(passive):
        block = np.zeros((len(passive), nv + rays))
        block[:, :nv] = mass[passive, :]
        if rays:
            block[:, nv:] = -contact_map[passive, :]
        _add(block, -bias[passive], DYNAMICS_WEIGHT, "dynamics")

    # 2. Contacts do not accelerate while they carry load.
    for index, jacobian in enumerate(contact_jacobians):
        block = np.zeros((3, nv + rays))
        block[:, :nv] = jacobian
        drift = None
        if bias_cache is not None:
            body = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, contacts[index].body
            )
            drift = bias_cache.at_point(
                body, np.asarray(contacts[index].position_m, dtype=float)
            )
        _add(
            block,
            -drift if drift is not None else np.zeros(3),
            CONTACT_WEIGHT,
            f"contact_{index}",
        )

    # 3. The task list.
    for task in tasks:
        kp, kd = task.gains()
        jacobian, error, velocity = _task_error(
            model, data, mujoco, task, nv, driven
        )
        target_velocity = (
            np.asarray(task.target_velocity, dtype=float)
            if task.target_velocity
            else np.zeros_like(error)
        )
        feedforward = (
            np.asarray(task.target_acceleration, dtype=float)
            if task.target_acceleration
            else np.zeros_like(error)
        )
        desired = feedforward + kp * error + kd * (target_velocity - velocity)

        drift = _task_bias(model, data, mujoco, task, bias_cache)
        if drift is not None:
            desired = desired - drift

        keep = task.axes if task.axes is not None else list(range(len(error)))
        rows_kept = jacobian[keep, :]
        wanted = desired[keep]
        # Ask only for what this pose can deliver. See SINGULARITY_DAMPING.
        wanted, given_up, dead = damp_unreachable(rows_kept, wanted)
        if given_up > REPORT_GIVEN_UP:
            unreachable_tasks.append(TaskReach(
                task=task.name,
                given_up_fraction=round(float(given_up), 6),
                unreachable_fraction=round(float(dead), 6),
            ))
        block = np.zeros((len(keep), nv + rays))
        block[:, :nv] = rows_kept
        _add(block, wanted, task.weight, task.name)

    # 4. Contact forces that cancel. With two or more contacts the machine can
    # squeeze itself arbitrarily hard for free, because the squeeze produces no
    # net wrench and nothing above notices. Penalise exactly that component
    # rather than all contact force; see INTERNAL_FORCE_WEIGHT.
    internal_rank = 0
    if rays and len(contacts) > 1:
        centre = np.asarray(data.subtree_com[0], dtype=float)
        wrench_map = np.zeros((6, rays))
        column = 0
        for index, basis in enumerate(bases):
            point = np.asarray(contacts[index].position_m, dtype=float)
            for ray in range(basis.shape[1]):
                direction = basis[:, ray]
                wrench_map[:3, column] = direction
                wrench_map[3:, column] = np.cross(point - centre, direction)
                column += 1
        internal = internal_force_basis(contact_map, wrench_map)
        internal_rank = int(internal.shape[0])
        if internal_rank:
            block = np.zeros((internal_rank, nv + rays))
            block[:, nv:] = internal
            _add(block, np.zeros(internal_rank), INTERNAL_FORCE_WEIGHT, "internal")

    # Regularisation: prefer the smallest accelerations and the smallest
    # contact forces that do the job. This is what makes the null space
    # well-posed; see ACCELERATION_RIDGE.
    ridge = np.zeros((nv + rays, nv + rays))
    ridge[:nv, :nv] = np.eye(nv) * ACCELERATION_RIDGE
    if rays:
        ridge[nv:, nv:] = np.eye(rays) * FORCE_RIDGE
    _add(ridge, np.zeros(nv + rays), 1.0, "regularisation")

    matrix = np.vstack(rows)
    right = np.concatenate(targets)

    lower = np.full(nv + rays, -np.inf)
    upper = np.full(nv + rays, np.inf)
    lower[nv:] = 0.0  # friction cone: ray coefficients are non-negative

    outcome = lsq_linear(matrix, right, bounds=(lower, upper), max_iter=60)
    solution = outcome.x
    acceleration = solution[:nv]
    coefficients = solution[nv:]

    forces = np.zeros((len(contacts), 3))
    cursor = 0
    for index, basis in enumerate(bases):
        width = basis.shape[1]
        forces[index] = basis @ coefficients[cursor : cursor + width]
        cursor += width

    generalised = contact_map @ coefficients if rays else np.zeros(nv)
    torque_all = mass @ acceleration + bias - generalised
    torque = torque_all[driven]
    peak = float(np.max(np.abs(torque))) if torque.size else 0.0
    saturated = peak > torque_limit_nm
    torque = np.clip(torque, -torque_limit_nm, torque_limit_nm)

    residual = matrix @ solution - right
    per_task: dict[str, float] = {}
    dynamics_residual = 0.0
    contact_residual = 0.0
    for label, start, stop in labels:
        weighted = float(np.linalg.norm(residual[start:stop]))
        scale = float(np.linalg.norm(right[start:stop])) or 1.0
        if label == "regularisation":
            continue
        if label == "dynamics":
            dynamics_residual = weighted / max(
                float(np.linalg.norm(bias[passive])) * DYNAMICS_WEIGHT, 1e-9
            )
        elif label.startswith("contact_"):
            contact_residual = max(contact_residual, weighted / (CONTACT_WEIGHT or 1.0))
        else:
            per_task[label] = weighted / scale

    note = ""
    if dynamics_residual > 0.05:
        note = (
            f"the underactuated rows are violated by {dynamics_residual:.1%}: "
            "the tasks are asking for motion the contacts cannot produce, so "
            "the torques below are the closest achievable rather than a "
            "solution. Reduce a task weight or add a contact"
        )
    elif saturated:
        note = (
            f"the torque limit bound at {peak:.0f} N.m against "
            f"{torque_limit_nm:.0f}. The solve is physical; the machine is not "
            "strong enough to execute it"
        )

    return ControlSolution(
        torque_nm=[float(value) for value in torque],
        contact_force_n=[[float(v) for v in row] for row in forces],
        task_residual=per_task,
        dynamics_residual=float(dynamics_residual),
        contact_residual=float(contact_residual),
        saturated=bool(saturated),
        peak_torque_nm=peak,
        solver_iterations=int(getattr(outcome, "nit", 0)),
        unreachable=unreachable_tasks,
        internal_force_modes=internal_rank,
        feasible=dynamics_residual <= 0.05,
        note=note,
    )


def _rotation_vector(matrix: np.ndarray) -> np.ndarray:
    """Attitude of a rotation matrix as a rotation vector (its logarithm)."""

    angle = math.acos(max(min((float(np.trace(matrix)) - 1.0) / 2.0, 1.0), -1.0))
    if angle < 1e-9:
        return np.zeros(3)
    if abs(angle - math.pi) < 1e-6:
        # Near a half turn the skew part vanishes; recover the axis from the
        # symmetric part instead, which stays well conditioned there.
        axis = np.sqrt(np.clip(np.diag(matrix) * 0.5 + 0.5, 0.0, None))
        largest = int(np.argmax(axis))
        sign = np.sign(
            [matrix[2, 1] - matrix[1, 2],
             matrix[0, 2] - matrix[2, 0],
             matrix[1, 0] - matrix[0, 1]][largest]
        ) or 1.0
        return axis * angle * sign
    axis = np.array([
        matrix[2, 1] - matrix[1, 2],
        matrix[0, 2] - matrix[2, 0],
        matrix[1, 0] - matrix[0, 1],
    ]) / (2.0 * math.sin(angle))
    return axis * angle


def _rotation_matrix(vector: np.ndarray) -> np.ndarray:
    """Rotation matrix from a rotation vector, by Rodrigues."""

    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3)
    axis = np.asarray(vector, dtype=float) / angle
    skew = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ])
    return (
        np.eye(3)
        + math.sin(angle) * skew
        + (1.0 - math.cos(angle)) * (skew @ skew)
    )


def centroidal_angular_jacobian(model: Any, data: Any, mujoco: Any) -> np.ndarray:
    """Map from joint velocity to angular momentum about the centre of mass.

    The half of the centroidal dynamics this controller never regulated. A
    floating base has six degrees of freedom; the centre-of-mass task pins
    three of them and the other three — the machine's angular momentum — were
    left to whatever the contacts happened to do.

    Standing survives that, because in double support the angular part is
    passively stable: the support polygon spans both feet and any pitching
    moment is resisted by the contact distribution. Single support is exactly
    where it stops being true, which is why a machine that stands to 2 mm falls
    over on its first step.

    Built column by column from each body's own Jacobians, which is exact:

        A_G[:, j] = sum_i ( I_i Jr_i[:, j] + m_i (c_i - c_G) x Jp_i[:, j] )
    """

    nv = int(model.nv)
    centre = np.asarray(data.subtree_com[0], dtype=float)
    angular = np.zeros((3, nv))
    jacp = np.zeros((3, nv))
    jacr = np.zeros((3, nv))
    for body in range(1, int(model.nbody)):
        mass = float(model.body_mass[body])
        if mass <= 0:
            continue
        # The body's own centre of mass and its *inertial* frame. See
        # _world_inertia: rotating the diagonal inertia by the body frame is
        # only right when the two frames coincide.
        position = np.asarray(data.xipos[body], dtype=float)
        mujoco.mj_jac(model, data, jacp, jacr, position, body)
        inertia = _world_inertia(model, data, body)
        offset = position - centre
        angular += inertia @ jacr + mass * np.cross(
            offset, jacp, axisa=0, axisb=0
        ).T
    return angular


def _task_error(
    model: Any, data: Any, mujoco: Any, task: Task, nv: int,
    driven: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Jacobian, task *error*, and current velocity for one task.

    The error is returned rather than the raw value because orientation cannot
    be handled by subtraction. Two attitudes expressed as rotation vectors do
    not subtract: the difference of ``log(R_a)`` and ``log(R_b)`` is not
    ``log(R_a R_b^T)`` except for small angles, and a foot frame at a 120
    degree permutation is nowhere near small. Subtracting them asked a stance
    foot for a rotation it did not need and drove the commanded torque to
    856 N.m on a 15 kg machine.
    """

    if task.kind == "centre_of_mass":
        jacobian = np.zeros((3, nv))
        mujoco.mj_jacSubtreeCom(model, data, jacobian, 0)
        current = np.asarray(data.subtree_com[0], dtype=float)
        velocity = jacobian @ np.asarray(data.qvel, dtype=float)
        return jacobian, np.asarray(task.target, dtype=float) - current, velocity

    if task.kind == "body_position":
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, task.body)
        if body < 0:
            raise ValueError(f"task {task.name!r} names unknown body {task.body!r}")
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))
        mujoco.mj_jac(model, data, jacp, jacr, data.xpos[body], body)
        current = np.asarray(data.xpos[body], dtype=float)
        velocity = jacp @ np.asarray(data.qvel, dtype=float)
        return jacp, np.asarray(task.target, dtype=float) - current, velocity

    if task.kind == "body_orientation":
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, task.body)
        if body < 0:
            raise ValueError(f"task {task.name!r} names unknown body {task.body!r}")
        jacp = np.zeros((3, nv))
        jacr = np.zeros((3, nv))
        mujoco.mj_jac(model, data, jacp, jacr, data.xpos[body], body)
        # Orientation error done properly: the rotation that carries the
        # body's current attitude onto the target, expressed as a rotation
        # vector in the world frame, which is the frame the angular Jacobian
        # is written in.
        current = np.asarray(data.xmat[body], dtype=float).reshape(3, 3)
        wanted = _rotation_matrix(np.asarray(task.target, dtype=float))
        error = _rotation_vector(wanted @ current.T)
        velocity = jacr @ np.asarray(data.qvel, dtype=float)
        return jacr, error, velocity

    if task.kind == "posture":
        # The actuation set must be the one the *solve* is using. Recomputing
        # it here ignored an explicit override and silently disagreed with the
        # rest of the problem — on a planar machine whose base freedoms are
        # declared rather than detected, the posture task claimed nine actuated
        # joints against the solver's six.
        if driven is None:
            passive = set(unactuated_dofs(model, mujoco).tolist())
            driven = [index for index in range(nv) if index not in passive]
        driven = list(np.asarray(driven, dtype=int))
        width = len(driven)
        jacobian = np.zeros((width, nv))
        for row, column in enumerate(driven):
            jacobian[row, column] = 1.0
        offset = int(model.nq) - width
        current = np.asarray(data.qpos[offset : offset + width], dtype=float)
        velocity = np.asarray(data.qvel, dtype=float)[driven]
        return jacobian, np.asarray(task.target, dtype=float) - current, velocity

    if task.kind == "momentum":
        # Centroidal *angular* momentum. This used to return the linear
        # centre-of-mass Jacobian, which is a different quantity in different
        # units — so a task asking the machine to stop spinning was silently
        # asking it to stop translating, and the angular half of the
        # centroidal dynamics went unregulated everywhere.
        jacobian = centroidal_angular_jacobian(model, data, mujoco)
        momentum = jacobian @ np.asarray(data.qvel, dtype=float)
        # Momentum is already a velocity-level quantity, so the *error* on it
        # drives an acceleration directly and there is no separate rate to
        # damp. Returning the momentum as the velocity too made kp and kd act
        # on the same signal, which double-counts and, at the gains that make
        # the task effective, commanded hundreds of thousands of newton-metres.
        return (
            jacobian,
            np.asarray(task.target, dtype=float) - momentum,
            np.zeros(3),
        )

    raise ValueError(f"unknown task kind {task.kind!r}")


def standing_tasks(
    model: Any,
    data: Any,
    mujoco: Any,
    *,
    target_xy: tuple[float, float] | None = None,
    target_height: float | None = None,
    posture_target: np.ndarray | None = None,
    balance_hz: float = 0.8,
    posture_hz: float = 0.6,
) -> list[Task]:
    """The task list that makes a legged machine stand.

    Three tasks and no morphology: hold the centre of mass over the support,
    hold the base upright, and keep the joints near a pose. That this is the
    whole of standing — for a biped, a quadruped or a hexapod — is the argument
    for the general formulation.
    """

    centre = np.asarray(data.subtree_com[0], dtype=float)
    if target_xy is None:
        target_xy = (float(centre[0]), float(centre[1]))
    if target_height is None:
        target_height = float(centre[2])

    base_dof = len(unactuated_dofs(model, mujoco))
    if posture_target is None:
        width = int(model.nv) - base_dof
        offset = int(model.nq) - width
        posture_target = np.asarray(
            data.qpos[offset : offset + width], dtype=float
        ).copy()

    tasks = [
        Task(
            name="balance",
            kind="centre_of_mass",
            weight=TASK_WEIGHT["balance"],
            target=[float(target_xy[0]), float(target_xy[1]), float(target_height)],
            natural_hz=balance_hz,
        ),
        Task(
            name="posture",
            kind="posture",
            weight=TASK_WEIGHT["posture"],
            target=[float(value) for value in posture_target],
            natural_hz=posture_hz,
        ),
    ]
    root = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, 1)
    if base_dof and root:
        tasks.insert(
            1,
            Task(
                name="upright",
                kind="body_orientation",
                body=root,
                weight=TASK_WEIGHT["end_effector"],
                target=[0.0, 0.0, 0.0],
                natural_hz=1.0,
            ),
        )
    return tasks


@gated("controller.verify")
def verify() -> dict[str, Any]:
    """Check the controller on machines that are not the same shape.

    The claim is generality, so the benchmarks are deliberately different
    morphologies with different contact situations. A controller that only
    works on the machine it was written against is the thing this replaces.
    """

    import json as _json
    from pathlib import Path

    import mujoco

    from .assembly import Assembly
    from .world import build_model, generate_world

    checks: list[dict[str, Any]] = []

    def _load(name: str):
        path = Path("designs") / f"{name}.json"
        if not path.exists():
            return None
        raw = _json.loads(path.read_text())
        return Assembly.model_validate(raw.get("assembly", raw))

    # 1 -- a floating-base humanoid held up by its feet.
    humanoid = _load("fh1_humanoid")
    if humanoid is not None:
        model = build_model(humanoid, generate_world("flat", seed=1))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        contacts = []
        for index in range(int(data.ncon)):
            contact = data.contact[index]
            for geom in (int(contact.geom1), int(contact.geom2)):
                name = mujoco.mj_id2name(
                    model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])
                )
                if name and "foot" in name:
                    contacts.append(
                        ContactPoint(
                            body=name,
                            position_m=tuple(float(v) for v in contact.pos),
                        )
                    )
                    break
        tasks = standing_tasks(model, data, mujoco)
        outcome = solve_whole_body(
            model, data, mujoco, tasks=tasks, contacts=contacts
        )
        weight = float(sum(model.body_mass[1:])) * 9.80665
        carried = float(
            sum(row[2] for row in outcome.contact_force_n)
        )
        checks.append(
            {
                "check": "floating-base humanoid, standing",
                "contacts": len(contacts),
                "weight_n": weight,
                "vertical_contact_force_n": carried,
                "force_ratio": carried / weight if weight else 0.0,
                "dynamics_residual": outcome.dynamics_residual,
                "peak_torque_nm": outcome.peak_torque_nm,
                "task_residual": outcome.task_residual,
                "passed": (
                    outcome.feasible
                    and abs(carried / weight - 1.0) < 0.05
                    and outcome.peak_torque_nm < 100.0
                ),
                "isolates": (
                    "that the contacts carry the machine's actual weight. The "
                    "underactuated rows are the physics, so a solve that "
                    "satisfies them while the contact forces do not sum to "
                    "the weight is arithmetically impossible — this is the "
                    "check that the formulation is wired up correctly"
                ),
            }
        )

    # 2 -- the same solver on a fixed-base machine with no contacts at all.
    # This is the generality claim: no base rows, no contact rows, and the
    # problem degrades to ordinary inverse dynamics without a special case.
    arm_xml = """
    <mujoco>
      <worldbody>
        <body name="link1" pos="0 0 0">
          <joint name="j1" type="hinge" axis="0 1 0"/>
          <geom type="capsule" fromto="0 0 0 0 0 0.3" size="0.03" mass="1"/>
          <body name="link2" pos="0 0 0.3">
            <joint name="j2" type="hinge" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.25" size="0.025" mass="0.6"/>
            <body name="tool" pos="0 0 0.25">
              <geom type="sphere" size="0.02" mass="0.2"/>
            </body>
          </body>
        </body>
      </worldbody>
    </mujoco>
    """
    arm = mujoco.MjModel.from_xml_string(arm_xml)
    arm_data = mujoco.MjData(arm)
    mujoco.mj_forward(arm, arm_data)
    tool = mujoco.mj_name2id(arm, mujoco.mjtObj.mjOBJ_BODY, "tool")
    start = np.asarray(arm_data.xpos[tool], dtype=float).copy()
    goal = start + np.array([0.12, 0.0, -0.05])
    reach = [
        Task(
            name="tool",
            kind="body_position",
            body="tool",
            weight=TASK_WEIGHT["end_effector"],
            target=[float(v) for v in goal],
            natural_hz=1.5,
        )
    ]
    for _ in range(600):
        mujoco.mj_forward(arm, arm_data)
        step = solve_whole_body(
            arm, arm_data, mujoco, tasks=reach, contacts=[], torque_limit_nm=50.0
        )
        arm_data.qfrc_applied[:] = np.asarray(step.torque_nm, dtype=float)
        mujoco.mj_step(arm, arm_data)
    final = np.asarray(arm_data.xpos[tool], dtype=float)
    error = float(np.linalg.norm(final - goal))
    checks.append(
        {
            "check": "fixed-base two-link arm reaching, same solver",
            "start_m": [round(float(v), 4) for v in start],
            "goal_m": [round(float(v), 4) for v in goal],
            "final_m": [round(float(v), 4) for v in final],
            "error_mm": error * 1000.0,
            "passed": error < 0.01,
            "isolates": (
                "the generality claim. A fixed base has no underactuated rows "
                "and no contacts, so this exercises the formulation stripped "
                "to ordinary inverse dynamics — and it is the same function, "
                "with a different task list and nothing else changed"
            ),
        }
    )

    # 3 -- the null space is resolved, not left free.
    #
    # A redundant machine has many accelerations that satisfy the same task.
    # Nothing in the problem costs acceleration, so without a ridge the solver
    # may return any of them, and it returns large ones — measured on a
    # standing humanoid whose balance task wanted roughly zero, the solver
    # planned a base acceleration of -8.4 m/s^2 and reported every residual
    # small. This checks that a task leaving redundancy behind gets a bounded
    # answer, which is the one that means what the task says.
    redundant = mujoco.MjData(arm)
    mujoco.mj_forward(arm, redundant)
    tip = np.asarray(redundant.xpos[tool], dtype=float)
    # Only the vertical component is constrained, leaving one degree of
    # redundancy in a two-joint arm.
    partial = [
        Task(
            name="height", kind="body_position", body="tool",
            weight=TASK_WEIGHT["end_effector"],
            target=[float(tip[0]), float(tip[1]), float(tip[2]) - 0.02],
            natural_hz=1.0, axes=[2],
        )
    ]
    step = solve_whole_body(
        arm, redundant, mujoco, tasks=partial, contacts=[], torque_limit_nm=50.0
    )
    magnitude = float(np.linalg.norm(step.torque_nm))
    checks.append(
        {
            "check": "a redundant task returns bounded accelerations",
            "torque_norm_nm": magnitude,
            "task_residual": step.task_residual,
            "ridge": ACCELERATION_RIDGE,
            "passed": magnitude < 50.0 and step.feasible,
            "isolates": (
                "that the null space is resolved. One constrained axis on a "
                "two-joint arm leaves a whole degree of freedom undetermined; "
                "without a ridge the answer is arbitrary and can be enormous "
                "while every residual the solver reports stays small"
            ),
        }
    )

    # 4 -- a machine small enough to check by hand.
    #
    # This is the benchmark that should have existed first. Everything above
    # runs on machines whose correct answer cannot be computed independently,
    # so a controller that was wrong could still pass them. A planar inverted
    # pendulum on a foot has a two-line exact answer, and it caught in one test
    # what a 27-degree-of-freedom humanoid had hidden through four wrong
    # hypotheses: the controller uses full rigid-body dynamics, while the
    # linear-inverted-pendulum formula everything upstream assumes is optimistic
    # by ``I_cop / (M h^2)``.
    planar_xml = """
    <mujoco>
      <option timestep="0.001" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1" friction="1 0.005 0.0001"/>
        <body name="foot" pos="0 0 0.02">
          <joint name="bx" type="slide" axis="1 0 0"/>
          <joint name="bz" type="slide" axis="0 0 1"/>
          <joint name="bp" type="hinge" axis="0 1 0"/>
          <geom name="sole" type="box" size="0.10 0.05 0.02" mass="0.4"/>
          <body name="torso" pos="0 0 0.02">
            <joint name="ankle" type="hinge" axis="0 1 0" range="-1 1"/>
            <geom type="capsule" fromto="0 0 0 0 0 0.8" size="0.03" mass="6"/>
          </body>
        </body>
      </worldbody>
    </mujoco>"""
    planar = mujoco.MjModel.from_xml_string(planar_xml)
    state = mujoco.MjData(planar)
    mujoco.mj_forward(planar, state)
    base = np.array([0, 1, 2])

    def _planar_contacts() -> list[ContactPoint]:
        found = []
        for slot in range(int(state.ncon)):
            touch = state.contact[slot]
            for geom in (int(touch.geom1), int(touch.geom2)):
                name = mujoco.mj_id2name(
                    planar, mujoco.mjtObj.mjOBJ_BODY, int(planar.geom_bodyid[geom])
                )
                if name == "foot":
                    found.append(
                        ContactPoint(
                            body="foot",
                            position_m=tuple(float(v) for v in touch.pos),
                            friction=1.0,
                        )
                    )
                    break
        return found

    centre = np.asarray(state.subtree_com[0], dtype=float)
    height = float(centre[2])
    total = float(sum(planar.body_mass[1:]))
    inertia = 0.0
    for body in range(1, int(planar.nbody)):
        mass_b = float(planar.body_mass[body])
        if mass_b <= 0:
            continue
        rotation = np.asarray(state.xmat[body], dtype=float).reshape(3, 3)
        at = np.asarray(state.xpos[body], dtype=float) + rotation @ np.asarray(
            planar.body_ipos[body], dtype=float
        )
        local = rotation @ np.diag(
            np.asarray(planar.body_inertia[body], dtype=float)
        ) @ rotation.T
        inertia += local[1, 1] + mass_b * (at[0] ** 2 + at[2] ** 2)
    ratio = inertia / (total * height**2)

    demanded = 0.5
    balance = Task(
        name="balance", kind="centre_of_mass", weight=TASK_WEIGHT["balance"],
        target=[float(centre[0]), 0.0, height],
        target_acceleration=[demanded, 0.0, 0.0], kp=0.0, kd=0.0,
    )
    planar_step = solve_whole_body(
        planar, state, mujoco, tasks=[balance], contacts=_planar_contacts(),
        torque_limit_nm=200.0, unactuated_dofs_override=base,
    )
    vertical = sum(f[2] for f in planar_step.contact_force_n)
    point_mass_torque = vertical * (demanded * height / 9.81)
    measured_ratio = abs(planar_step.torque_nm[0]) / max(point_mass_torque, 1e-9)
    checks.append(
        {
            "check": "planar ankle balancer against a hand calculation",
            "commanded_com_acceleration_m_s2": demanded,
            "solver_ankle_torque_nm": planar_step.torque_nm[0],
            "point_mass_torque_nm": point_mass_torque,
            "solver_over_point_mass": measured_ratio,
            "inertia_ratio_I_over_Mh2": ratio,
            "vertical_contact_force_n": vertical,
            "weight_n": total * 9.81,
            "passed": (
                abs(vertical / (total * 9.81) - 1.0) < 0.02
                and 0.85 * ratio < measured_ratio < 1.15 * ratio
            ),
            "isolates": (
                "the controller against arithmetic. The solver should exceed "
                "the point-mass torque by exactly the machine's inertia ratio, "
                "and it does — which says the controller is right and the "
                "linear inverted pendulum is the approximation, not the other "
                "way round"
            ),
        }
    )

    payload = {"checks": checks, "passed": all(item["passed"] for item in checks)}
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "CONTACT_WEIGHT",
    "DYNAMICS_WEIGHT",
    "FRICTION_RAYS",
    "TASK_WEIGHT",
    "ContactPoint",
    "ControlSolution",
    "Task",
    "friction_basis",
    "solve_whole_body",
    "standing_tasks",
    "verify",
]
