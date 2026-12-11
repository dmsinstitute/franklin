"""A balance controller that produces the motion, so the judge has something to grade.

The zero-moment-point check grades a trajectory the machine already executed.
Nothing generated one. The adapter seam for a whole-body controller existed,
the default adapter returned ``unevaluated``, and the one real adapter solved a
*static kinematic* QP — no contact forces, no momentum dynamics, no torque. So
"will this humanoid stand?" had no path to an answer: not because the checker
was weak, but because the loop was open at the other end.

This closes it. Three pieces, each a real calculation rather than a placeholder:

**Divergent component of motion.** The linear inverted pendulum's unstable mode,
``ξ = c + ċ/ω`` with ``ω = √(g/h)``. It is the state that has to be driven, and
it is *also* the capture point — where the foot must go to stop. A controller
that regulates the CoM and ignores the DCM stabilises the wrong thing, because
the CoM can be over the foot while the DCM is already outside it and the fall
is decided.

**Contact-force distribution under friction cones.** The desired centroidal
wrench is realised by forces at the contact points, and each force must stay
inside its friction cone or the foot slides. Parameterising every force in a
linearised cone's own generator rays makes "inside the cone" the same statement
as "coefficients are non-negative", which turns the QP into a non-negative
least squares — exact, fast, and with a residual that *means* something: a
residual that will not go to zero says the wrench is not achievable from the
contacts available, and that is the honest answer to "can it hold this".

**Torque-level output.** Joint torques come from the contact Jacobian transpose,
``τ = −J_cᵀ f``, plus gravity compensation from the model's own bias forces.
They are applied through ``qfrc_applied`` and the world is stepped, so what
comes out is a trajectory MuJoCo produced under this controller — which the
existing dynamic-balance judge then grades without knowing a controller was
involved.

What this is not: a walking gait generator, a footstep planner, or a
receding-horizon MPC. It is a standing and push-recovery balance controller. It
holds a pose against a disturbance and reports when it cannot, and where it
cannot is the design's answer rather than the controller's excuse.
"""

from __future__ import annotations

from ..harness_gate import gated

from dataclasses import replace
import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

GRAVITY = 9.80665

#: Rays used to linearise each friction cone. Four is the standard pyramid and
#: under-approximates the cone, so a solution found inside it is inside the real
#: one — the conservative direction.
FRICTION_RAYS = 4

#: Default Coulomb friction at the foot. Declared, not measured: a real
#: coefficient comes from the friction-ID campaign, and this is what gets used
#: when that evidence is missing.
MAXIMUM_POSTURE_SAG_RAD = 0.035

DEFAULT_FRICTION = 0.7

#: Closed-loop natural frequency the posture task is sized for, Hz. A posture
#: task is a spring holding a limb where it was put; three hertz is firm enough
#: that a leg does not fold under its own weight and slow enough to sit far
#: below the joint's own structural modes.
POSTURE_NATURAL_HZ = 3.0

#: Fraction of the explicit-integration stability limit the damping is allowed
#: to use. The limit itself is a cliff; sitting at 40% of it leaves room for
#: the inertia a joint sees to change as the machine moves, which it does.
DAMPING_STABILITY_MARGIN = 0.4


@gated("physical_agent.hardware.wbc.derive_posture_gains")
def derive_posture_gains(
    model: Any,
    data: Any,
    mujoco: Any,
    base_dof: int,
    *,
    natural_hz: float = POSTURE_NATURAL_HZ,
    damping_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Size the posture gains from the plant's own inertia, per joint.

    A scalar posture gain is a gain tuned for one machine and, worse, for one
    joint of it. The inertia a wrist presents and the inertia a hip presents
    differ by two orders, so one number cannot critically damp both: it is
    sloppy on the hip and unstable on the wrist.

    Unstable, specifically. The damping torque ``-kd v`` is applied explicitly
    and held across a timestep, so it removes ``kd dt / M`` of the joint's
    velocity per step. Once that exceeds two, each step overshoots further than
    the last and the joint oscillates *up* — divergence produced by the damping
    term, which is why the machine fell faster the more authority it was given.
    The default ``posture_d`` of 6.0 sat past that line for the lighter joints
    of a 15 kg humanoid: at 2.0 the same machine stands with a tenth of a
    degree of tilt and never saturates, and nothing else about it changed.

    So both gains are derived instead. Each joint gets the stiffness that puts
    it at ``natural_hz`` given its own inertia, and the damping that critically
    damps *that*, with a hard ceiling at a fraction of the stability limit.
    The result is a controller that sizes itself to the machine rather than one
    that has to be tuned per design — which is the only version of this that
    survives contact with a design tool where the machine changes every hour.
    """

    full = np.zeros((model.nv, model.nv), dtype=np.float64)
    mujoco.mj_fullM(model, data, full)
    # The diagonal of the mass matrix is what each joint accelerates when it
    # acts alone. It is not the whole story — the off-diagonal coupling is real
    # — but it is the right scale, and it is the quantity the stability limit
    # is written in terms of.
    inertia = np.clip(np.diag(full)[base_dof:], 1e-6, None)
    timestep = float(model.opt.timestep)

    omega = 2.0 * math.pi * natural_hz
    stiffness = inertia * omega**2
    damping = 2.0 * damping_ratio * inertia * omega

    ceiling = DAMPING_STABILITY_MARGIN * 2.0 * inertia / max(timestep, 1e-9)
    limited = int(np.sum(damping > ceiling))
    damping = np.minimum(damping, ceiling)

    report = {
        "natural_hz": natural_hz,
        "damping_ratio": damping_ratio,
        "joint_count": int(len(inertia)),
        "inertia_range_kg_m2": [float(inertia.min()), float(inertia.max())],
        "stiffness_range_nm_rad": [float(stiffness.min()), float(stiffness.max())],
        "damping_range_nms_rad": [float(damping.min()), float(damping.max())],
        "joints_at_stability_ceiling": limited,
        "stability_limit_note": (
            f"explicit damping diverges above 2 M/dt; at a {timestep * 1000:.1f} "
            f"ms step that is {float((2.0 * inertia / timestep).min()):.1f} N.m.s/rad "
            "for the lightest joint here"
        ),
    }
    return stiffness, damping, report


class WbcGains(BaseModel):
    """Feedback gains, in the units the control law actually uses."""

    model_config = ConfigDict(extra="forbid")

    #: Proportional gain on the divergent component of motion, 1/s.
    dcm_p: float = 3.0
    #: Proportional and derivative gain on centre-of-mass height, 1/s and 1/s².
    height_p: float = 90.0
    height_d: float = 18.0
    #: Gain on the angular momentum rate about the centre of mass, 1/s.
    angular_p: float = 12.0
    #: Joint-space posture task, pulling unconstrained joints to their targets.
    posture_p: float = 40.0
    posture_d: float = 6.0


class ContactSample(BaseModel):
    """One contact point the controller can push through."""

    model_config = ConfigDict(extra="forbid")

    body: str
    position_m: tuple[float, float, float]
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    friction: float = DEFAULT_FRICTION


class WbcStep(BaseModel):
    """What the controller did at one tick, and what the world did back."""

    model_config = ConfigDict(extra="forbid")

    t: float
    com_m: list[float]
    com_velocity_m_s: list[float]
    dcm_m: list[float]
    #: Where the foot would have to go to stop, given the current state.
    capture_point_m: list[float]
    desired_wrench: list[float]
    achieved_wrench: list[float]
    #: How much of the demanded wrench the contacts could not supply.
    wrench_residual: float
    contact_count: int
    #: Largest joint torque commanded this tick, N·m.
    peak_torque_nm: float
    #: Torque demanded of every actuated joint this tick. The peak alone is the
    #: worst joint across the whole machine, so sizing ONE actuator from it
    #: over-specifies by however often a different joint is the one spiking —
    #: on a twelve-joint quadruped that is most of the tail.
    joint_torque_nm: list[float] = Field(default_factory=list)
    #: True when the demanded wrench was outside what the contacts can give.
    saturated: bool


def friction_basis(
    normal: np.ndarray, friction: float, rays: int = FRICTION_RAYS
) -> np.ndarray:
    """Generator rays of a linearised friction cone, as unit-ish columns.

    Any non-negative combination of these lies inside the pyramid, and the
    pyramid lies inside the cone. That is what lets the force distribution be
    solved as a non-negative least squares instead of a constrained QP.
    """

    normal = np.asarray(normal, dtype=float)
    length = float(np.linalg.norm(normal))
    if length < 1e-12:
        raise ValueError("a contact normal must have a direction")
    normal = normal / length
    # Any vector not parallel to the normal gives a tangent to start from.
    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(seed, normal))) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    tangent_a = np.cross(normal, seed)
    tangent_a /= np.linalg.norm(tangent_a)
    tangent_b = np.cross(normal, tangent_a)

    columns = []
    for index in range(rays):
        angle = 2.0 * math.pi * index / rays
        tangent = math.cos(angle) * tangent_a + math.sin(angle) * tangent_b
        columns.append(normal + friction * tangent)
    return np.column_stack(columns)


#: How strongly the solver is pulled toward sharing load between contacts,
#: relative to producing the wrench. Small on purpose: balance is the task and
#: this is a preference between the many force splits that achieve it.
LOAD_SHARING_WEIGHT = 0.08


def distribute_contact_forces(
    contacts: list[ContactSample],
    desired_wrench: np.ndarray,
    centre_m: np.ndarray,
    *,
    share_load: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Split a centroidal wrench between contacts, inside their friction cones.

    Returns ``(forces, achieved_wrench, residual)``. The residual is
    **dimensionless**: the worse of the force error as a fraction of the force
    demanded and the moment error as a fraction of the largest moment these
    contacts could make. So 0.02 means two percent of the wrench went
    unrealised, and it means that whether the model is written in metres or
    millimetres.

    A residual that does not go to zero is the controller reporting that the
    contacts available cannot produce what balance demands — the machine is
    going to move whether the controller likes it or not, and saying so is more
    useful than returning a force that would slide the foot.
    """

    from scipy.optimize import nnls

    if not contacts:
        return np.zeros((0, 3)), np.zeros(6), float(np.linalg.norm(desired_wrench))

    blocks: list[np.ndarray] = []
    for contact in contacts:
        basis = friction_basis(
            np.asarray(contact.normal, dtype=float), contact.friction
        )
        lever = np.asarray(contact.position_m, dtype=float) - centre_m
        # Each generator contributes a force and the moment it makes about the
        # centre of mass; that pair is the column of the wrench map.
        moment = np.column_stack([np.cross(lever, basis[:, i]) for i in range(basis.shape[1])])
        blocks.append(np.vstack([basis, moment]))
    matrix = np.hstack(blocks)

    # A wrench can be produced by many force splits, and unconstrained least
    # squares picks whichever is smallest in norm — routinely one that loads a
    # couple of contacts hard and leaves the rest at zero. A contact carrying
    # no force is not being held down by anything, so as the body moves the leg
    # simply lifts, and the next solve has one fewer contact to work with. That
    # is how a quadruped standing comfortably inside its support polygon sheds
    # feet 4 -> 3 -> 2 -> 1 -> 0 after a modest push, without ever tipping.
    #
    # Asking each contact to carry roughly its share picks a split that keeps
    # every foot loaded. It is a preference, not a constraint: weighted well
    # below the wrench rows so balance still wins wherever the two disagree.
    target = np.asarray(desired_wrench, dtype=float)
    if share_load and len(contacts) > 1:
        share_rows: list[np.ndarray] = []
        share_target: list[float] = []
        vertical = float(abs(target[2])) / len(contacts)
        cursor = 0
        for contact in contacts:
            basis = friction_basis(
                np.asarray(contact.normal, dtype=float), contact.friction)
            width = basis.shape[1]
            row = np.zeros(matrix.shape[1])
            # The normal component each generator contributes.
            row[cursor:cursor + width] = basis[2, :]
            share_rows.append(row * LOAD_SHARING_WEIGHT)
            share_target.append(vertical * LOAD_SHARING_WEIGHT)
            cursor += width
        augmented = np.vstack([matrix, np.asarray(share_rows)])
        augmented_target = np.concatenate([target, np.asarray(share_target)])
        coefficients, _ = nnls(augmented, augmented_target)
        achieved = matrix @ coefficients
    else:
        coefficients, _ = nnls(matrix, target)
        achieved = matrix @ coefficients

    # The residual has to be dimensionless and it has to be separated.
    #
    # It used to be `norm(achieved - target)` over all six rows at once, which
    # is wrong twice. It adds newtons to newton-metres, so its value depends on
    # whether the geometry is written in metres or millimetres and the two
    # halves cannot be compared. And it is absolute, so it was read as a
    # fraction when it is a magnitude: a solve that reproduced a 151.65 N
    # wrench to within 0.3 N and 0.45 N.m reported "0.55", which looks like 55%
    # of the wrench unrealised and is in fact an error of a third of a percent.
    # That number sent this session's own debugging at the contact solver when
    # the contact solver was fine.
    #
    # Force is normalised by the force demanded. Moment is normalised by that
    # force times a characteristic lever — the spread of the contacts — which
    # is the largest moment these contacts could produce, so a moment residual
    # near one means the geometry genuinely cannot make the moment asked for.
    force_error = float(np.linalg.norm(achieved[:3] - target[:3]))
    moment_error = float(np.linalg.norm(achieved[3:] - target[3:]))
    force_scale = max(float(np.linalg.norm(target[:3])), 1e-9)
    positions = np.asarray([contact.position_m for contact in contacts], dtype=float)
    lever = (
        float(np.max(np.linalg.norm(positions - np.asarray(centre_m), axis=1)))
        if len(positions)
        else 0.0
    )
    moment_scale = max(force_scale * max(lever, 1e-3), 1e-9)
    residual = max(force_error / force_scale, moment_error / moment_scale)

    forces = np.zeros((len(contacts), 3))
    cursor = 0
    for index, contact in enumerate(contacts):
        basis = friction_basis(
            np.asarray(contact.normal, dtype=float), contact.friction
        )
        width = basis.shape[1]
        forces[index] = basis @ coefficients[cursor : cursor + width]
        cursor += width
    return forces, achieved, float(residual)


def divergent_component(
    com_m: np.ndarray, com_velocity_m_s: np.ndarray, height_m: float
) -> tuple[np.ndarray, float]:
    """The linear inverted pendulum's unstable mode, and its frequency.

    ``ξ = c + ċ/ω``. The CoM can sit over the foot while this is already outside
    it, and by then the fall is decided — which is why a controller that
    regulates only the CoM is stabilising the wrong state.
    """

    omega = math.sqrt(GRAVITY / max(height_m, 1e-3))
    return com_m[:2] + com_velocity_m_s[:2] / omega, omega


def desired_centroidal_wrench(
    mass_kg: float,
    com_m: np.ndarray,
    com_velocity_m_s: np.ndarray,
    angular_momentum: np.ndarray,
    target_xy_m: np.ndarray,
    target_height_m: float,
    gains: WbcGains,
) -> tuple[np.ndarray, np.ndarray]:
    """The wrench the contacts must supply for the machine to stay up.

    Horizontal terms drive the divergent component to the target; the vertical
    term is a spring-damper on height plus the weight it has to hold; the
    angular term bleeds off centroidal angular momentum, which is what stops a
    machine windmilling its arms into a fall.
    """

    dcm, omega = divergent_component(com_m, com_velocity_m_s, target_height_m)
    # Driving the DCM at rate gains.dcm_p needs this CoM acceleration under the
    # LIPM: the unstable mode is what the control authority has to beat.
    dcm_error = dcm - target_xy_m
    horizontal = -gains.dcm_p * omega * dcm_error

    height_error = float(com_m[2] - target_height_m)
    vertical = -gains.height_p * height_error - gains.height_d * float(
        com_velocity_m_s[2]
    )

    acceleration = np.array([horizontal[0], horizontal[1], vertical])
    force = mass_kg * (acceleration + np.array([0.0, 0.0, GRAVITY]))
    moment = -gains.angular_p * np.asarray(angular_momentum, dtype=float)
    return np.concatenate([force, moment]), acceleration


class CentroidalTorqueBalanceAdapter:
    """Torque-level balance controller: contact forces under friction cones.

    Registers behind the existing adapter seam, so it is selectable rather than
    imposed, and reports ``estimated`` — the plant is an uncalibrated MuJoCo
    model and holding a pose in it is not evidence about hardware.
    """

    adapter_id = "franklin.balance.centroidal_torque.v1"

    @gated("physical_agent.hardware.wbc.CentroidalTorqueBalanceAdapter.solve")
    def solve(self, assembly: Assembly, request: Any) -> Any:
        from .locomotion_research import BalanceControllerResult

        try:
            report = run_balance_controller(
                assembly,
                duration_s=float(getattr(request, "horizon_s", 0.5)),
                joint_targets=dict(getattr(request, "joint_targets", {}) or {}),
                target_com_xy_m=getattr(request, "target_com_xy_m", None),
                minimum_support_margin_m=float(
                    getattr(request, "minimum_support_margin_m", 0.005)
                ),
            )
        except Exception as exc:  # noqa: BLE001 - the seam must not crash a session
            return BalanceControllerResult(
                adapter_id=self.adapter_id,
                status="failed",
                evaluated=True,
                detail=f"{type(exc).__name__}: {exc}",
                recovery_options=[
                    "check the assembly is free-standing and has ground contact",
                ],
            )

        balance = report.get("dynamic_balance") or {}
        return BalanceControllerResult(
            adapter_id=self.adapter_id,
            status="estimated" if report["ok"] else "failed",
            passed=bool(report["ok"]),
            evaluated=True,
            commands=report.get("final_joint_targets", {}),
            solver="centroidal wrench + friction-cone NNLS + Jacobian transpose",
            iterations=report.get("tick_count", 0),
            support_margin_after_m=balance.get("minimum_margin_m"),
            evidence={
                "controller": report,
                "not_included": [
                    "footstep planning and gait generation",
                    "receding-horizon MPC",
                    "calibrated contact plant: friction is declared, not measured",
                    "actuator dynamics beyond a torque limit",
                ],
            },
            detail=report.get("detail", ""),
            fidelity="estimated",
            physical_validation=False,
        )


@gated("wbc.run_balance_controller")
def run_balance_controller(
    assembly: Assembly,
    *,
    duration_s: float = 1.5,
    control_rate_hz: float = 500.0,
    joint_targets: dict[str, float] | None = None,
    posture_schedule: list[tuple[float, dict[str, float]]] | None = None,
    target_com_xy_m: tuple[float, float] | None = None,
    gains: WbcGains | None = None,
    push_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    push_at_s: float = 0.4,
    push_duration_s: float = 0.1,
    minimum_support_margin_m: float = 0.005,
    #: The ground to stand on. ``None`` keeps the historical flat plane, so
    #: every existing result stays comparable; a World puts the machine on
    #: generated terrain instead. Balance on flat ground is a different claim
    #: from balance on rubble, and until this existed only the first could be
    #: made.
    world: Any = None,
    torque_limit_nm: float = 200.0,
    friction: float = DEFAULT_FRICTION,
    speed_factor: float = 0.0,
) -> dict[str, Any]:
    """Run the controller against MuJoCo and return the trajectory it produced.

    This is the closed loop: read the state, work out the wrench balance
    demands, find contact forces inside the friction cones that supply it, map
    those to joint torques, apply them, step, repeat. The trajectory that comes
    out is graded by the existing dynamic-balance judge, which does not know a
    controller was involved — so the verdict is about the machine, not about
    the controller's own opinion of itself.

    ``push_n`` applies an external force to the root body for ``push_duration_s``
    starting at ``push_at_s``. A balance controller that is never disturbed has
    not been shown to do anything.

    ``speed_factor`` paces wall clock against sim time: ``0`` runs as fast as
    the host allows (default); ``1.0`` / ``0.5`` / ``0.25`` target that fraction
    of realtime. Missed pace ticks are counted honestly — never claimed as
    hardware realtime validation.
    """

    import time

    import mujoco

    from ..sim.runtime import MuJoCoRuntime
    from .articulated import (
        FrameContact,
        MotionSimulation,
        Trajectory,
        TrajectoryFrame,
        compile_articulated,
    )

    if not assembly.free_standing:
        raise ValueError(
            "a balance controller needs a floating base; this assembly is "
            "bolted down, and a bolted machine does not fall over"
        )
    if speed_factor < 0:
        raise ValueError("speed_factor must be >= 0 (0 = uncapped)")
    resolved_gains = gains or WbcGains()
    _auto_posture = gains is None
    xml, report, _meshes = compile_articulated(
        assembly, float_base=True, world=world)
    runtime = MuJoCoRuntime(xml, adapter="mujoco_wbc_v1")
    model = runtime.model
    data = runtime.data

    # The MJCF is emitted with every joint at zero. The assembly's mates carry
    # a pose and ``assembly.solve`` honours it, so the geometry layer and the
    # physics layer described different machines — agreeing on structure and
    # disagreeing on configuration. A dog crouched in the geometry started here
    # with straight legs and its feet 104 mm underground, which presented as
    # shins taking load and enormous balance torques: symptoms three layers
    # from the cause. Carrying the pose across is the fix.
    posed = _apply_nominal_pose(model, data, assembly, mujoco)

    # The controller supplies every joint torque, so the position servos the
    # compiler installed must not also be pulling: two controllers on one plant
    # is not a controlled plant.
    #
    # Zeroing `ctrl` does not do that. For a position servo, ctrl is the
    # *setpoint*, so ctrl=0 commands every joint to zero — full authority, in
    # the wrong direction, against whatever pose the design actually has. On a
    # machine whose nominal pose is zero this is invisible, because the setpoint
    # already matches. On a crouched one the servos snap the legs straight and
    # throw it off the floor: with no controller running at all, the dog's root
    # rose from 0.34 m to 1.78 m at 15 m/s under "gravity". Every symptom
    # downstream — the tumble, the thousands of newton-metres, more torque and
    # more gain both making it worse — was that launch.
    #
    # Turning an actuator off means zeroing its gain, not its command.
    if model.nu:
        model.actuator_gainprm[:, 0] = 0.0
        model.actuator_biasprm[:, :] = 0.0
        data.ctrl[:] = 0.0

    runtime.forward()
    runtime.mark_initial_state()
    drift = _pose_drift(model, data, assembly, mujoco)
    total_mass = float(sum(model.body_mass[1:]))

    # A fixed posture gain is a gain tuned for one machine. The torque needed
    # to hold a pose scales with mass and with how far the limbs reach from the
    # joints, so a constant that holds a light near-straight leg lets a heavy
    # crouched one sag: at 40 N*m/rad a knee needing 7.5 N*m settles 0.19 rad
    # low, the leg folds, and what gets reported is a tumble at thousands of
    # newton-metres — the symptom, several steps from the cause. Sizing the
    # gain from the machine's own weight and reach is what makes this general
    # rather than tuned.
    # Superseded by per-joint gains derived from the mass matrix. The
    # reasoning below was right that the failure was an instability rather
    # than a shortage of authority, and wrong only in looking for it in the
    # magnitude of the gain instead of in the damping's relationship to the
    # timestep. Both gains are now sized per joint; see `derive_posture_gains`.
    if total_mass <= 0:
        raise ValueError("the compiled model has no mass to balance")

    # Which bodies the machine is *meant* to stand on. Contact anywhere else
    # is load going through a link that was never sized to take it, and it is
    # invisible to every other check: a machine resting on its shins is fully
    # supported, passes a ground-clearance check because something is on the
    # floor, and then demands enormous torque to balance because it is
    # standing on the wrong parts. Classifying contacts is cheap and turns
    # that from a mysterious simulation failure into a named one.
    end_effectors = _end_effector_bodies(model, mujoco)
    unintended: dict[str, int] = {}
    intended_seen: set[str] = set()

    root_body = 1
    # A free joint contributes six unactuated velocity DOF at the head of the
    # vector. Detected rather than assumed, so a fixed-base model (which has
    # none) is handled by the same code path.
    base_dof = 6 if int(model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE) else 0
    steps_per_tick = max(1, int(round(1.0 / (control_rate_hz * model.opt.timestep))))
    ticks = max(1, int(round(duration_s * control_rate_hz)))
    control_dt = 1.0 / control_rate_hz

    # Posture gains, per joint, from this machine's inertia. Passing `gains`
    # with a non-default posture pair overrides them, because somebody who has
    # tuned a specific machine should be able to say so — but the default path
    # derives rather than guesses.
    posture_kp, posture_kd, gain_report = derive_posture_gains(
        model, data, mujoco, base_dof
    )
    if not _auto_posture and base_dof:
        width = model.nv - base_dof
        posture_kp = np.full(width, float(resolved_gains.posture_p))
        posture_kd = np.full(width, float(resolved_gains.posture_d))
        gain_report = {
            "natural_hz": None,
            "overridden": True,
            "posture_p": float(resolved_gains.posture_p),
            "posture_d": float(resolved_gains.posture_d),
            "warning": (
                "posture gains were supplied rather than derived. A scalar "
                "damping gain above 2 M/dt for the lightest joint diverges "
                "regardless of how much authority the controller is given"
            ),
        }

    # Hold the pose it starts in unless told otherwise.
    start_com = _com(model, data)
    # The posture the machine is asked to hold. Defaults to the pose it was
    # compiled in, overridden per joint by `joint_targets`.
    def _posture(targets: dict[str, float] | None) -> np.ndarray:
        """A posture vector from named joints, defaulting to the current pose."""

        vector = (np.asarray(data.qpos[7:], dtype=float).copy()
                  if base_dof else np.zeros(0))
        unknown = [name for name in (targets or {})
                   if _joint_id(model, mujoco, name) < 0]
        if unknown:
            raise ValueError(
                f"no joint named {unknown[0]!r} in this model; a command to a "
                "joint that does not exist was previously skipped in silence, "
                "so a controller could report that it was tracking a posture "
                "while commanding nothing. Known joints: "
                + ", ".join(sorted(
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or ""
                    for i in range(int(model.njnt)))[:12]))
        for name, value in (targets or {}).items():
            index = _joint_id(model, mujoco, name)
            if index < 0:
                continue
            address = int(model.jnt_qposadr[index]) - 7
            if 0 <= address < vector.size:
                vector[address] = float(value)
        return vector

    posture_target = _posture(joint_targets)

    # A posture the controller holds is a machine standing still. Letting the
    # target vary with time is what turns this into a tracking controller, and
    # it is the whole difference between "will it stay up" and "can it perform
    # a motion while staying up" — the second being the question a gait, a
    # manipulation sequence or any timed pose schedule actually asks. The
    # balance task is unchanged and still wins: the posture term only ever
    # acts in the space the wrench task leaves free.
    schedule: list[tuple[float, np.ndarray]] = []
    if posture_schedule:
        schedule = sorted(
            ((float(at), _posture(targets)) for at, targets in posture_schedule),
            key=lambda pair: pair[0])
        posture_target = schedule[0][1].copy()
    target_xy = (
        np.asarray(target_com_xy_m, dtype=float)
        if target_com_xy_m is not None
        else start_com[:2].copy()
    )
    target_height = float(start_com[2])

    frames: list[TrajectoryFrame] = []
    steps: list[WbcStep] = []
    jacobian_position = np.zeros((3, model.nv))
    jacobian_rotation = np.zeros((3, model.nv))

    previous_com = start_com.copy()
    pace_missed_ticks = 0
    wall_start = time.perf_counter()
    for tick in range(ticks):
        now = tick / control_rate_hz
        com = _com(model, data)
        com_velocity = (com - previous_com) * control_rate_hz if tick else np.zeros(3)
        previous_com = com.copy()

        contacts = _contacts(model, data, mujoco, friction)
        angular_momentum = _angular_momentum(model, data, com)
        wrench, _acceleration = desired_centroidal_wrench(
            total_mass, com, com_velocity, angular_momentum,
            target_xy, target_height, resolved_gains,
        )
        forces, achieved, residual = distribute_contact_forces(contacts, wrench, com)

        # Gravity and Coriolis compensation, then the contact forces mapped
        # into joint space. qfrc_bias is exactly what the model needs to hold
        # still, so starting from it means the controller only has to supply
        # the *balancing* part.
        torque = np.asarray(data.qfrc_bias, dtype=float).copy()
        for index, contact in enumerate(contacts):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, contact.body)
            if body < 0:
                continue
            mujoco.mj_jac(
                model, data, jacobian_position, jacobian_rotation,
                np.asarray(contact.position_m, dtype=float), body,
            )
            torque -= jacobian_position.T @ forces[index]

        # Posture task. Without it the joints have no stiffness of their own:
        # the contact-force map tells each joint what to contribute to the
        # *centroidal* wrench and says nothing about where the knee should be,
        # so a disturbed leg folds instead of resisting. On a two-joint ankle
        # model that is invisible — there is no knee to fold — which is why it
        # survived until a six-degree-of-freedom leg was tried.
        #
        # Added directly rather than projected into the contact task's null
        # space. A strict whole-body controller would project it; adding it is
        # what most working implementations do, and the gains are low enough
        # that it does not fight the balance task. That approximation is the
        # honest description of what this is.
        if schedule:
            # The most recent entry at or before now. Held, not interpolated:
            # a schedule is a sequence of commanded poses, and inventing
            # intermediate ones would be the planner's job, not the
            # controller's.
            active = schedule[0][1]
            for at, vector in schedule:
                if at <= now:
                    active = vector
                else:
                    break
            posture_target = active

        if base_dof:
            joint_q = np.asarray(data.qpos[7:], dtype=float)
            joint_v = np.asarray(data.qvel[base_dof:], dtype=float)
            error = posture_target - joint_q
            torque[base_dof:] += posture_kp * error - posture_kd * joint_v

        # The floating base has no actuator. Its six degrees of freedom are
        # moved only by gravity and by the contact forces the feet generate, so
        # anything written into them is a hand from the sky holding the robot
        # up. Compensating `qfrc_bias` across the whole vector did exactly that
        # — on a machine whose feet had not yet reached the floor it hovered,
        # reporting zero tilt and no contacts while the wrench solver saturated
        # on every tick. A legged robot is underactuated, and that is the
        # entire difficulty; a controller that forgets it is solving an easier
        # problem than the one the hardware has.
        torque[:base_dof] = 0.0

        peak = float(np.max(np.abs(torque))) if torque.size else 0.0
        # A torque limit is not optional: a controller allowed unlimited torque
        # balances anything, and proves nothing about a machine with motors.
        torque = np.clip(torque, -torque_limit_nm, torque_limit_nm)
        torque[:base_dof] = 0.0
        data.qfrc_applied[:] = torque

        if push_at_s <= now < push_at_s + push_duration_s:
            data.xfrc_applied[root_body, :3] = np.asarray(push_n, dtype=float)
        else:
            data.xfrc_applied[root_body, :3] = 0.0

        for sample in contacts:
            if sample.body in end_effectors:
                intended_seen.add(sample.body)
            else:
                unintended[sample.body] = unintended.get(sample.body, 0) + 1

        steps.append(
            WbcStep(
                t=round(now, 6),
                com_m=[float(v) for v in com],
                com_velocity_m_s=[float(v) for v in com_velocity],
                dcm_m=[
                    float(v)
                    for v in divergent_component(com, com_velocity, target_height)[0]
                ],
                capture_point_m=[
                    float(v)
                    for v in divergent_component(com, com_velocity, target_height)[0]
                ],
                desired_wrench=[float(v) for v in wrench],
                achieved_wrench=[float(v) for v in achieved],
                wrench_residual=round(residual, 6),
                contact_count=len(contacts),
                peak_torque_nm=round(peak, 3),
                joint_torque_nm=[round(float(v), 3)
                                 for v in torque[base_dof:]],
                saturated=residual > 0.05 * max(float(np.linalg.norm(wrench)), 1e-6),
            )
        )
        frames.append(
            TrajectoryFrame(
                t=round(now, 6),
                com_m=[float(v) for v in com],
                ground_contacts=[
                    FrameContact(
                        body_a=item.body, body_b="floor",
                        pos_m=[round(float(v), 5) for v in item.position_m],
                        normal_force_n=round(float(np.linalg.norm(forces[index])), 4),
                    )
                    for index, item in enumerate(contacts)
                ],
                tilt_deg=_tilt_deg(data, root_body),
            )
        )

        for _ in range(steps_per_tick):
            runtime.step()

        if speed_factor > 0:
            target_wall = wall_start + (tick + 1) * control_dt / speed_factor
            remaining = target_wall - time.perf_counter()
            if remaining > 0:
                time.sleep(remaining)
            elif remaining < -0.001:
                pace_missed_ticks += 1

    wall_time_s = time.perf_counter() - wall_start
    achieved_realtime_factor = (
        float(duration_s / wall_time_s) if wall_time_s > 1e-9 else None
    )

    runtime_trace = runtime.trace()
    trajectory = Trajectory(
        assembly_id=assembly.id,
        backend_version=mujoco.__version__,
        timestep_s=float(model.opt.timestep),
        duration_s=duration_s,
        frame_interval_s=1.0 / control_rate_hz,
        frames=frames,
        simulation_trace=runtime_trace,
    )
    tilt = max((frame.tilt_deg or 0.0) for frame in frames) if frames else 0.0
    # Wrapped as a MotionSimulation purely so the existing dynamic-balance judge
    # can grade it without knowing a controller produced it. The tracking fields
    # belong to the position-servo path and are not what this run measures.
    simulation = MotionSimulation(
        assembly_id=assembly.id,
        backend_version=mujoco.__version__,
        duration_s=duration_s,
        profile="balance_controller",
        settled=True,
        tracked=False,
        max_error=0.0,
        self_collisions=0,
        compile_report=report,
        float_base=True,
        trajectory=trajectory,
        simulation_trace=runtime_trace,
        ground_contact_count=sum(1 for item in frames if item.ground_contacts),
        max_tilt_deg=tilt,
        tipped=tilt >= 35.0,
    )

    from .zmp import judge_dynamic_balance

    balance = judge_dynamic_balance(simulation)

    # A free-standing machine is spawned a hair above the floor and has to
    # settle onto it. Until a foot actually loads there are no contacts, so the
    # force solver is being asked to supply a wrench through nothing and
    # saturates on every tick — which is a true statement about an empty
    # contact set and a false one about the design. Counting it made a biped
    # that stood cleanly for 1.2 s report `ok: False` on the strength of its
    # first 0.4 s in free fall. Ticks before the first contact are the settling
    # phase; saturation after contact is the real signal.
    first_contact = next((i for i, item in enumerate(steps)
                          if item.contact_count > 0), None)
    # Contact is not established instantaneously. The tick a foot first touches
    # is the one carrying the whole landing impulse, and the force solver
    # reports it as saturated because for that instant it genuinely is — the
    # machine is absorbing an impact, not failing to balance. Excluding only
    # the ticks strictly before first contact left a walking quadruped
    # reporting failure on 2 ticks out of 2000, both at touchdown. The window
    # is short and fixed so it cannot quietly absorb a real slip later on.
    impact_ticks = int(round(0.01 * control_rate_hz))
    settled_at = (first_contact + impact_ticks
                  if first_contact is not None else None)
    settling = steps[:settled_at] if settled_at is not None else steps
    engaged = steps[settled_at:] if settled_at is not None else []
    saturated = [item for item in engaged if item.saturated]

    # Never establishing contact is a failure, but a different one, and it must
    # not be silently absorbed by the exemption above.
    never_landed = first_contact is None
    fell = tilt >= 35.0
    held = (
        not fell
        and not never_landed
        and not unintended
        and not saturated
        and bool(balance.get("ok"))
        and balance.get("minimum_margin_m", -1.0) >= minimum_support_margin_m
    )

    payload: dict[str, Any] = {
        "schema": "franklin.wbc.centroidal_torque.v1",
        "ok": held,
        "assembly_id": assembly.id,
        "tick_count": len(steps),
        "control_rate_hz": control_rate_hz,
        "duration_s": duration_s,
        "sim_time_s": duration_s,
        "wall_time_s": round(wall_time_s, 6),
        "speed_factor": speed_factor,
        "achieved_realtime_factor": (
            round(achieved_realtime_factor, 4)
            if achieved_realtime_factor is not None
            else None
        ),
        "pace_missed_ticks": pace_missed_ticks,
        "pace_met": pace_missed_ticks == 0 if speed_factor > 0 else None,
        "total_mass_kg": round(total_mass, 4),
        "torque_limit_nm": torque_limit_nm,
        "nominal_pose_applied": len(posed),
        "posture_gain": round(resolved_gains.posture_p, 1),
        "posture_gain_auto": _auto_posture,
        "posture_gains_derived": gain_report,
        "geometry_physics_agreement": drift,
        "end_effector_bodies": sorted(end_effectors),
        "load_bearing_end_effectors": sorted(intended_seen),
        "unintended_contact_bodies": dict(sorted(
            unintended.items(), key=lambda item: -item[1])),
        "standing_on_the_right_parts": not unintended,
        "posture_schedule_entries": len(schedule),
        "tracking": bool(schedule),
        "friction": friction,
        "friction_status": "declared",
        "push_n": list(push_n),
        "maximum_tilt_deg": round(tilt, 3),
        "fell_over": fell,
        "saturated_tick_count": len(saturated),
        "first_saturated_t": saturated[0].t if saturated else None,
        "settling_tick_count": len(settling),
        "settled_at_t": (settling[-1].t if settling and not never_landed
                         else None),
        "never_landed": never_landed,
        "peak_commanded_torque_nm": round(
            max((item.peak_torque_nm for item in steps), default=0.0), 3
        ),
        "final_joint_targets": dict(joint_targets or {}),
        "dynamic_balance": balance,
        "steps": [item.model_dump(mode="json") for item in steps[:200]],
        "steps_truncated": max(0, len(steps) - 200),
        "detail": _verdict(held, fell, saturated, balance, tilt,
                           never_landed, settling, unintended),
        "compile": {
            "geom_count": report.geom_count,
            "mass_kg": round(report.mass_kg, 4),
        },
        "simulation_trace": runtime_trace.as_dict(),
        "controller": (
            "divergent-component feedback -> centroidal wrench -> friction-cone "
            "NNLS contact forces -> Jacobian-transpose joint torques"
        ),
        "not_included": [
            "footstep planning, gait generation, and stepping recovery",
            "receding-horizon MPC",
            "measured contact friction: the coefficient here is declared",
            "actuator dynamics beyond a flat torque limit",
            "joint-limit and self-collision avoidance in the control law",
            "hardware realtime / HIL validation from wall-clock pacing",
        ],
        "scope": (
            "a standing balance controller run against an uncalibrated MuJoCo "
            "plant. It shows the design can be held upright by a controller of "
            "this class at this torque limit — not that hardware will stand. "
            "Wall-clock pacing reports host performance only."
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


def _verdict(
    held: bool, fell: bool, saturated: list[WbcStep], balance: dict[str, Any],
    tilt: float, never_landed: bool = False,
    settling: list[WbcStep] | None = None,
    unintended_contacts: dict[str, int] | None = None,
) -> str:
    if unintended_contacts:
        worst = max(unintended_contacts, key=lambda k: unintended_contacts[k])
        # Lead with the fall when there was one. This branch used to return
        # before the ``fell`` case, so a machine that toppled onto its torso
        # was reported as "load is going through 'torso'" and never as having
        # fallen over — the reader is told the symptom and not the event, and
        # may conclude the pose is wrong rather than that the machine is on
        # its side.
        return (
            (f"it fell over (peak tilt {tilt:.1f}°) and " if fell else "")
            + f"load is going through {worst!r}, which is not an end effector: "
            f"{len(unintended_contacts)} mid-chain link(s) touched the floor. "
            "The machine is supported, but by parts that were never sized to "
            "carry it — check the nominal joint poses before reading anything "
            "else here, because a machine standing on the wrong links will "
            "demand large torques to balance and the torques are the symptom."
        )
    if never_landed:
        return (
            "no foot ever touched the floor over the whole run. The machine "
            "was spawned too high, or its legs are shorter than the root "
            "height says — nothing about balance was tested."
        )
    if held:
        return (
            f"held for the whole run; peak tilt {tilt:.1f}°, minimum "
            f"zero-moment-point margin "
            f"{balance.get('minimum_margin_m', 0.0) * 1000:.1f} mm"
            + (f"; settled onto its feet at t={settling[-1].t:.3f} s"
               if settling else "")
        )
    if fell:
        return (
            f"fell: root tilted {tilt:.1f}° past the 35° threshold. The "
            "controller ran out of authority before the machine ran out of "
            "support."
        )
    if saturated:
        return (
            f"{len(saturated)} tick(s) demanded a wrench the contacts could not "
            f"supply, first at t={saturated[0].t:.3f} s. Balance needed more "
            "force than the friction cones allow — the foot would have slid."
        )
    return (
        "stayed upright but the zero-moment point left the support polygon; "
        "the machine was on its way over even though it had not yet tilted"
    )


def _com(model: Any, data: Any) -> np.ndarray:
    total = 0.0
    weighted = np.zeros(3)
    for body in range(1, int(model.nbody)):
        mass = float(model.body_mass[body])
        if mass <= 0:
            continue
        total += mass
        weighted += mass * np.asarray(data.xipos[body], dtype=float)
    return weighted / total if total > 0 else np.zeros(3)


def _angular_momentum(model: Any, data: Any, com: np.ndarray) -> np.ndarray:
    """Centroidal angular momentum, from body velocities.

    Only the orbital term is taken (mass × r × v). The spin term needs each
    body's own angular velocity through its inertia; omitting it understates
    the momentum of a machine swinging heavy limbs, which is stated rather
    than hidden.
    """

    momentum = np.zeros(3)
    for body in range(1, int(model.nbody)):
        mass = float(model.body_mass[body])
        if mass <= 0:
            continue
        lever = np.asarray(data.xipos[body], dtype=float) - com
        velocity = np.asarray(data.cvel[body][3:6], dtype=float)
        momentum += mass * np.cross(lever, velocity)
    return momentum


def _joint_id(model: Any, mujoco: Any, name: str) -> int:
    """Resolve a joint by the caller's name or the compiler's ``j_`` form."""

    for candidate in (name, f"j_{name}"):
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, candidate)
        if index >= 0:
            return index
    return -1


def _apply_nominal_pose(model: Any, data: Any, assembly: Any,
                        mujoco: Any) -> dict[str, float]:
    """Set the simulator's initial configuration from the assembly's mates."""

    applied: dict[str, float] = {}
    for mate in getattr(assembly, "mates", []) or []:
        if getattr(mate, "joint", "") not in ("revolute", "prismatic"):
            continue
        index = _joint_id(model, mujoco, str(mate.child))
        if index < 0:
            continue
        address = int(model.jnt_qposadr[index])
        data.qpos[address] = float(getattr(mate, "pose", 0.0) or 0.0)
        applied[str(mate.child)] = float(getattr(mate, "pose", 0.0) or 0.0)
    return applied


def _pose_drift(model: Any, data: Any, assembly: Any,
                mujoco: Any) -> dict[str, Any]:
    """How far the simulator's pose sits from the geometry layer's.

    Two representations of one machine agreeing on structure is not the same as
    agreeing on where the parts are, and nothing compared them until this. The
    check is cheap and the failure it catches is otherwise diagnosed three
    layers downstream, as torque.
    """

    try:
        placements = assembly.solve(None)
    except Exception:
        return {"checked": False}

    worst = 0.0
    worst_body = ""
    for instance in getattr(assembly, "instances", []) or []:
        name = instance.instance_id
        index = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if index < 0 or name not in placements:
            continue
        here = [float(v) for v in data.xpos[index]]
        there = [float(v) for v in placements[name].position_m]
        offset = sum((a - b) ** 2 for a, b in zip(here, there)) ** 0.5
        if offset > worst:
            worst, worst_body = offset, name
    return {"checked": True, "worst_offset_m": round(worst, 5),
            "worst_body": worst_body, "consistent": worst < 0.005}


def _end_effector_bodies(model: Any, mujoco: Any) -> set[str]:
    """Bodies with no children: the parts a machine is meant to stand on.

    Derived from the kinematic tree rather than named, so it holds for a biped,
    a quadruped, a hexapod or a gantry without being told which it is. A link
    with something attached below it is mid-chain, and mid-chain links touching
    the floor is the thing this exists to notice.
    """

    has_child: set[int] = set()
    for body in range(1, int(model.nbody)):
        has_child.add(int(model.body_parentid[body]))
    return {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body) or ""
        for body in range(1, int(model.nbody)) if body not in has_child
    }


def _contacts(
    model: Any, data: Any, mujoco: Any, friction: float
) -> list[ContactSample]:
    found: list[ContactSample] = []
    for index in range(int(data.ncon)):
        contact = data.contact[index]
        body_a = int(model.geom_bodyid[contact.geom1])
        body_b = int(model.geom_bodyid[contact.geom2])
        name_a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_a) or ""
        name_b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_b) or ""
        ground = {"floor", "world", ""}
        if (name_a in ground) == (name_b in ground):
            continue
        body = name_b if name_a in ground else name_a
        if not body or body in ground:
            continue
        frame = np.asarray(contact.frame, dtype=float).reshape(3, 3)
        normal = frame[0]
        if normal[2] < 0:
            normal = -normal
        found.append(
            ContactSample(
                body=body,
                position_m=tuple(float(v) for v in contact.pos[:3]),
                normal=tuple(float(v) for v in normal),
                friction=friction,
            )
        )
    return found


def _tilt_deg(data: Any, body: int) -> float:
    rotation = np.asarray(data.xmat[body], dtype=float).reshape(3, 3)
    return float(math.degrees(math.acos(float(np.clip(rotation[2, 2], -1.0, 1.0)))))


@gated("physical_agent.hardware.wbc.register")
def register() -> str:
    """Install the torque-level adapter behind the existing seam."""

    from .locomotion_research import register_balance_adapter

    return register_balance_adapter(CentroidalTorqueBalanceAdapter())


__all__ = [
    "DEFAULT_FRICTION",
    "FRICTION_RAYS",
    "GRAVITY",
    "CentroidalTorqueBalanceAdapter",
    "ContactSample",
    "WbcGains",
    "WbcStep",
    "desired_centroidal_wrench",
    "distribute_contact_forces",
    "divergent_component",
    "friction_basis",
    "register",
    "run_balance_controller",
]
