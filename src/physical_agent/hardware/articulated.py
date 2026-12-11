"""Compile a jointed assembly into an articulated MJCF model, and run it.

``mjcf.compile_assembly`` welds every geom into one rigid body. That is the
right model for "does this chair tip over", and useless for anything that
moves: a gantry compiled that way cannot travel, a hinge cannot swing, and the
simulation can only ever report that the design stood still.

This module builds the body *tree* instead. Each mate becomes a MuJoCo body
nested inside its parent, and a mate that declared a joint becomes a real
``slide`` or ``hinge`` with the travel limits the design gave it. The result
moves, collides with itself, and is driven by position actuators — so the
output is a trajectory that can be played back, not a sentence saying a
simulation happened.

Body-frame convention, which has to match ``Assembly.solve`` exactly or the
simulation starts somewhere the design never was:

* a body's frame is its parent port's frame, so the joint sits at the mate
* the instance's own geometry hangs off that frame by the mate's flip
* joint value 0 reproduces the design's stored ``roll_rad``/``offset_m``
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from collections import defaultdict
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..sim.episode import SimulationEpisode
from ..sim.runtime import MuJoCoRuntime, SimulationTrace
from .assembly import Assembly, Mate, _flip_matrix
from .massprops import compute_mass_properties, part_mass_properties
from .mjcf import CompileReport, _geom_xml, _quaternion
from .solids import Transform

#: Joint kind to MuJoCo joint type.
JOINT_TYPES = {"prismatic": "slide", "revolute": "hinge"}

#: Axis letter to a unit vector in the body frame.
AXIS_VECTORS = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}


class FrameContact(BaseModel):
    """One sampled contact at a trajectory frame (world position)."""

    model_config = ConfigDict(extra="forbid")

    body_a: str
    body_b: str
    pos_m: list[float]
    #: Vertical / normal force magnitude when sampled (N); None if unavailable.
    normal_force_n: float | None = None


class TrajectoryFrame(BaseModel):
    """Where every instance was at one instant."""

    model_config = ConfigDict(extra="forbid")

    t: float
    #: instance id -> [x, y, z, qw, qx, qy, qz], world frame.
    poses: dict[str, list[float]] = Field(default_factory=dict)
    #: Joint values at this instant, in SI.
    joints: dict[str, float] = Field(default_factory=dict)
    #: Self-contacts at this sample (floor/world omitted). Empty when clear.
    contacts: list[FrameContact] = Field(default_factory=list)
    #: Foot / body contacts against the floor plane.
    ground_contacts: list[FrameContact] = Field(default_factory=list)
    #: World CoM from MuJoCo body masses at this sample, when recorded.
    com_m: list[float] | None = None
    #: Root freejoint tilt from world +Z, degrees; None when fixed-base.
    tilt_deg: float | None = None


class Trajectory(BaseModel):
    """A recorded motion: what the engine actually did, frame by frame."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    backend: str = "mujoco"
    backend_version: str
    timestep_s: float
    duration_s: float
    frame_interval_s: float
    instances: list[str] = Field(default_factory=list)
    joint_names: list[str] = Field(default_factory=list)
    frames: list[TrajectoryFrame] = Field(default_factory=list)
    float_base: bool = False
    #: Shared compiled-plant lifecycle and raw-state provenance.
    simulation_trace: SimulationTrace | None = None
    simulation_episode: SimulationEpisode | None = None

    @property
    def frame_count(self) -> int:
        return len(self.frames)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["frame_count"] = self.frame_count
        payload["physical_validation"] = False
        payload["scope_note"] = (
            "Rigid-body dynamics of the compiled collision geometry with the "
            "declared joints. Drive coulomb/viscous scalars are compiled into "
            "joint frictionloss/damping when present so sizing can measure "
            "effort-speed curves; contact friction and actuator gains remain "
            "uncalibrated."
        )
        return payload


class MotionSimulation(BaseModel):
    """Outcome of driving the joints and watching what happened."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    backend: str = "mujoco"
    backend_version: str
    seed: int | None = None
    duration_s: float
    #: How the command was shaped over time: hold (step), or smooth cosine ramp.
    profile: str = "hold"
    commanded: dict[str, float] = Field(default_factory=dict)
    reached: dict[str, float] = Field(default_factory=dict)
    #: Per-joint |reached - commanded|. Named tracking_error rather than error
    #: because a JSON payload with an "error" key reads as a failed request to
    #: every client that has ever been written.
    tracking_error: dict[str, float] = Field(default_factory=dict)
    settled: bool
    tracked: bool
    max_error: float
    self_collisions: int
    compile_report: CompileReport
    trajectory: Trajectory | None = None
    simulation_trace: SimulationTrace | None = None
    float_base: bool = False
    ground_contact_count: int = 0
    max_tilt_deg: float = 0.0
    tipped: bool = False
    min_support_margin_m: float | None = None

    def as_dict(self, *, include_trajectory: bool = True) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        if not include_trajectory:
            payload.pop("trajectory", None)
        payload["physical_validation"] = False
        payload["fidelity"] = "estimated"
        payload["scope_note"] = (
            "Rigid-body MuJoCo of compiled collision geometry and declared "
            "joints. Mass/inertia come from part sampling (estimated density "
            "where catalogue mass is missing); contact friction and actuator "
            "gains are uncalibrated. Settled/tracked/self_collisions are "
            "simulator observations, not validated plant dynamics. Floating-"
            "base tilt and ZMP/CoP margins are estimated when float_base."
        )
        return payload


def _command_at(
    *,
    t: float,
    duration_s: float,
    start: float,
    goal: float,
    profile: str,
) -> float:
    """Joint command at time ``t`` for a hold or smooth motion profile."""

    if profile == "hold" or abs(goal - start) < 1e-12:
        return goal
    # Cosine ease over the first half, then hold so the PD can settle.
    move_s = max(duration_s * 0.5, 1e-6)
    if t >= move_s:
        return goal
    alpha = max(0.0, min(1.0, t / move_s))
    blend = 0.5 - 0.5 * math.cos(math.pi * alpha)
    return start + (goal - start) * blend


def _delta_is_identity(matrix12: list[float], *, tol: float = 1e-5) -> bool:
    """True when a 3x3+translation delta leaves geometry unmoved."""

    eye = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
    return all(abs(a - b) <= tol for a, b in zip(matrix12, eye, strict=True))


@gated("physical_agent.hardware.articulated.resolve_drive_targets")
def resolve_drive_targets(
    assembly: Assembly,
    targets: dict[str, float] | None = None,
    *,
    auto_stroke: bool = False,
    eps: float = 1e-6,
) -> tuple[dict[str, float], bool]:
    """Map requested joint goals to SI values the simulator should command.

    When ``auto_stroke`` is true and every requested goal is already the
    current pose (the Studio slider applies ``/pose`` before Simulate), each
    joint is sent to the farther travel limit so playback is visible rather
    than a no-op. Tracking / requirement callers leave ``auto_stroke`` false.
    """

    requested = {str(k): float(v) for k, v in (targets or {}).items()}
    resolved: dict[str, float] = {}
    stroked = False
    for mate in assembly.tree_mates():
        if mate.joint == "fixed":
            continue
        current = float(mate.pose)
        goal = mate.clamped(requested.get(mate.child, current))
        if auto_stroke and abs(goal - current) <= eps:
            lo, hi = float(mate.limits[0]), float(mate.limits[1])
            if abs(hi - lo) <= eps:
                resolved[mate.child] = current
                continue
            toward_hi = abs(hi - current)
            toward_lo = abs(current - lo)
            goal = hi if toward_hi >= toward_lo else lo
            if abs(goal - current) > eps:
                stroked = True
        resolved[mate.child] = goal
    return resolved, stroked


def _physics_kit_bag(instance: Any) -> bool:
    """Harness-bag instances keep document placement but are not MJCF roots.

    Scaffolded PSU/connectors/drivers and declared mate spacers must not become
    extra freejoint bodies on float-base holds (CoM / compile noise).
    """

    part = getattr(instance, "part", None)
    category = str(getattr(part, "category", "") or "")
    params = getattr(part, "parameters", {}) or {}
    builder = str(params.get("builder") or "")
    electrical = params.get("electrical") if isinstance(params.get("electrical"), dict) else {}
    role = str(electrical.get("role") or params.get("role") or "")
    return (
        category == "electrical"
        or builder
        in {
            "electrical_connector",
            "power_supply",
            "stepper_driver",
            "battery_pack",
            "declared_mate_spacer",
        }
        or role in {"driver", "source", "controller"}
    )


def _tree(assembly: Assembly) -> tuple[list[str], dict[str, list[str]], dict[str, Mate]]:
    by_child = {mate.child: mate for mate in assembly.tree_mates()}
    children: dict[str, list[str]] = defaultdict(list)
    for mate in assembly.tree_mates():
        children[mate.parent].append(mate.child)
    roots = [
        item.instance_id
        for item in assembly.instances
        if item.world_transform is not None and not _physics_kit_bag(item)
    ]
    if not roots:
        # Fall back to every anchored instance if the machine is only harness bag
        # parts (tests); otherwise float-base has nothing to stand on.
        roots = [
            item.instance_id
            for item in assembly.instances
            if item.world_transform is not None
        ]
    if not roots:
        raise ValueError(
            f"assembly {assembly.id!r} has no anchored instance to root the body tree on"
        )
    return roots, children, by_child


def _mate_offset(mate: Mate) -> np.ndarray:
    """The mate's lateral shift and stand-off, as a pure translation.

    This has to sit *outside* the joint, not inside it. ``Assembly.solve`` puts
    a revolute joint at the point where the two ports meet, so the offset is
    fixed in the parent's port frame and the rotation happens about that point.
    Folding the offset into the body frame instead makes MuJoCo rotate it too —
    a hinge about the port origin rather than about the mate — and everything
    below the first offset joint ends up somewhere the design never put it.
    """

    matrix = np.eye(4)
    matrix[0, 3] = mate.slide_m[0]
    matrix[1, 3] = mate.slide_m[1]
    matrix[2, 3] = mate.offset_m
    return matrix


def _rest_local(mate: Mate, child_port_matrix: np.ndarray) -> np.ndarray:
    """The child instance's frame relative to its own body frame, at pose 0.

    Rotation only: the translation is carried by ``_mate_offset`` into the body
    position, so the joint acts at the mate point.
    """

    return _flip_matrix(mate.roll_rad, 0.0, (0.0, 0.0)) @ np.linalg.inv(child_port_matrix)


def _inertial_xml(instance: Any, local: np.ndarray, samples: int) -> str:
    """Explicit mass and inertia, so dynamics do not use MuJoCo's default.

    Geometry compiled for MuJoCo is approximate — a bored tube becomes a solid
    cylinder — so letting the engine infer mass from those geoms would make a
    bearing several times heavier than it is. The union sampler already knows
    the real answer; state it.
    """

    # Sample the part in its own frame and move the result into the body frame
    # analytically, rather than re-sampling the transformed solids. The tensor
    # is about the centre of mass, so the placement is a rotation and nothing
    # else — exact, and it means every consumer of this part's inertia gets the
    # same numbers instead of an independent Monte Carlo draw. Re-sampling cost
    # about 1.7% disagreement between this path and `mechanics`, which is noise
    # loud enough to hide a real modelling difference.
    properties = part_mass_properties(instance.part, samples=samples)
    rotation = np.asarray(local, dtype=float)[:3, :3]
    mass = max(properties.mass_kg, 1e-6)
    inertia = rotation @ np.asarray(properties.inertia_kg_m2, dtype=float) @ rotation.T
    inertia = (inertia + inertia.T) / 2.0
    # State the tensor, not its eigenvalues. `diaginertia` means "these are the
    # moments about the body's own x, y and z", so writing sorted eigenvalues
    # into it silently reassigns each principal moment to whichever axis its
    # magnitude happens to rank at. On a T-slot extrusion the smallest moment
    # belongs to the long axis; sorting ascending put it on x instead, leaving
    # the extrusion about 4x too stiff about its own axis. `fullinertia` needs
    # no such assumption. MuJoCo's order is ixx iyy izz ixy ixz iyz.
    values = [
        float(inertia[0, 0]),
        float(inertia[1, 1]),
        float(inertia[2, 2]),
        float(inertia[0, 1]),
        float(inertia[0, 2]),
        float(inertia[1, 2]),
    ]
    if min(values[:3]) < 1e-9 or np.any(np.linalg.eigvalsh(inertia) <= 0.0):
        # A tensor the engine would reject: fall back to principal moments so
        # the compile still produces a model rather than failing outright.
        eigenvalues = [float(max(value, 1e-9)) for value in np.linalg.eigvalsh(inertia)]
        body = f'diaginertia="{eigenvalues[0]:.12f} {eigenvalues[1]:.12f} {eigenvalues[2]:.12f}"'
    else:
        body = 'fullinertia="' + " ".join(f"{value:.12f}" for value in values) + '"'
    # The tensor rotates; the centre of mass has to be placed as a point.
    com = (np.asarray(local, dtype=float) @ np.array([*properties.centre_of_mass_m, 1.0]))[:3]
    return (
        f'      <inertial pos="{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}" mass="{mass:.6f}" {body}/>'
    )


@gated("articulated.compile_articulated")
def compile_articulated(
    assembly: Assembly,
    *,
    float_base: bool = False,
    with_floor: bool = True,
    world: Any = None,
    drop_height_m: float = 0.0,
    joint_damping: float = 4.0,
    actuator_kp: float = 800.0,
    samples: int = 8_000,
    enforce_closures: bool = True,
    max_closure_residual_m: float = 1e-3,
) -> tuple[str, CompileReport, dict[str, np.ndarray]]:
    """Compile the assembly as a tree of bodies with real joints.

    Closure mates become MuJoCo ``connect`` equality constraints when
    ``enforce_closures`` is true and the kinematic residual is within
    ``max_closure_residual_m``. Shared-actuator / cable couplings from a
    compiled actuation program become fixed tendons when present.

    Also returns, per instance, the transform from its MuJoCo *body* frame to
    its own frame. A mated body's frame is the joint, not the part, so reading
    ``data.xpos`` straight back gives the wrong place for everything below the
    first joint — by the width of a mate, silently.
    """

    # Generated ground is DISPLAY geometry: its physics is the MJCF the world
    # emitter writes, and letting it through here too gave every terrain
    # surface a second body. Those bodies carry no collidable geom, so nothing
    # looked wrong — but the mass fallback priced 197 terrain boxes by volume
    # and the model came out at 5,754 kg for a 32 kg machine, floating on
    # freejoints. A viewer needs the ground drawn; a simulator does not need it
    # twice.
    if any(getattr(item.part, "category", "") == "environment"
           for item in assembly.instances):
        if world is None:
            # The instances only carry the drawing. Regenerate the world they
            # came from so the machine is simulated on the ground it is shown
            # standing on — otherwise adding terrain in the editor produces a
            # picture of a hillside and a result measured on a flat plane, and
            # the picture agrees with the claim.
            from .world import world_from_instances

            world = world_from_instances(assembly)
        assembly = assembly.model_copy(update={
            "instances": [item for item in assembly.instances
                          if getattr(item.part, "category", "") != "environment"]})

    roots, children, by_child = _tree(assembly)
    placements = assembly.solve()
    approximated: dict[str, int] = {}
    exact = 0
    counter = [0]
    actuators: list[str] = []
    joint_names: list[str] = []
    local_frames: dict[str, np.ndarray] = {}
    notes: list[str] = []
    try:
        from .robotics import get_drives

        drive_by_joint = {item.joint: item for item in get_drives(assembly)}
    except Exception:  # pragma: no cover - robotics always importable
        drive_by_joint = {}

    # Rest a free base ON the world rather than at a height computed elsewhere.
    #
    # The design side derives a root z from its own floor-clearance check and
    # writes it into the document; this emitter trusted that number. The two
    # disagreed by 105 mm, so a quadruped began every run with its feet a
    # hand's width THROUGH the ground, took 48 simultaneous contacts and was
    # ejected upward — which arrives downstream as a balance failure or an
    # absurd torque, never as a placement error.
    #
    # The offset is measured from the COMPILED model, not from the design
    # placements: those two disagree (deriving it from placements moved the
    # machine the wrong way by 24 mm), and the compiled model is the one the
    # physics will actually use. Bounding spheres make the lift conservative —
    # a long geom reads lower than it is — so the machine starts a few
    # millimetres clear and drops, which is the harmless direction.
    settle_dz = 0.0

    def _settle_offset(xml_text: str) -> float | None:
        """Height at which the machine first touches whatever is beneath it.

        Found by bisection on the root's own z using MuJoCo's contact
        detection, not by a bounding-box estimate. Two reasons that matters:
        ``geom_rbound`` is a bounding SPHERE, so a 220 mm slender link reads as
        reaching 110 mm lower than it does and the machine gets lifted half a
        metre into the air to free-fall back down; and an estimate against
        z = 0 ignores the terrain actually under the spawn, which on a stepped
        or gapped world put the machine 240 mm inside a platform.

        Bisecting in state space costs one compile and a handful of
        ``mj_forward`` calls, because the root height IS a state variable when
        the base floats.
        """

        import mujoco as _mj

        try:
            probe = _mj.MjModel.from_xml_string(xml_text)
        except Exception:
            return None
        state = _mj.MjData(probe)
        # The machine's root free joint is NOT necessarily qpos[0:7]. World
        # props are emitted before the machine, so in the one world that has
        # loose objects the first free joint belonged to a BALL — and the
        # bisection patiently adjusted the ball's height while the robot stayed
        # buried. Resolve the address rather than assuming the layout.
        root_z_index = None
        for index in range(probe.nbody):
            name = _mj.mj_id2name(probe, _mj.mjtObj.mjOBJ_BODY, index) or ""
            if name in placements and int(probe.body_jntnum[index]) > 0:
                joint = int(probe.body_jntadr[index])
                if int(probe.jnt_type[joint]) == int(_mj.mjtJoint.mjJNT_FREE):
                    root_z_index = int(probe.jnt_qposadr[joint]) + 2
                    break
        if root_z_index is None or probe.nq <= root_z_index:
            return None
        base_z = float(state.qpos[root_z_index])

        # Only contacts involving the MACHINE count. Counting every contact in
        # the scene meant a world containing loose props — a ball resting on
        # debris — never reached zero however high the machine was lifted, so
        # the search gave up and the machine was left wherever the document
        # happened to put it. The one world with props was the one world the
        # placement silently skipped.
        machine_bodies = set()
        for index in range(probe.nbody):
            name = _mj.mj_id2name(probe, _mj.mjtObj.mjOBJ_BODY, index) or ""
            if name in placements:
                machine_bodies.add(index)
        if not machine_bodies:
            return None

        def touching(offset: float) -> bool:
            state.qpos[:] = probe.qpos0
            state.qpos[root_z_index] = base_z + offset
            _mj.mj_forward(probe, state)
            for index in range(int(state.ncon)):
                contact = state.contact[index]
                if (int(probe.geom_bodyid[contact.geom1]) in machine_bodies
                        or int(probe.geom_bodyid[contact.geom2]) in machine_bodies):
                    return True
            return False

        # A ceiling that is definitely clear of everything.
        high = 0.05
        for _ in range(12):
            if not touching(high):
                break
            high *= 2.0
        else:
            return None
        low = high
        for _ in range(14):
            low -= high / 8.0
            if touching(low):
                break
        # Bisect the clear/touching boundary.
        for _ in range(28):
            middle = (low + high) / 2.0
            if touching(middle):
                low = middle
            else:
                high = middle
        # Seat it a fifth of a millimetre INTO the boundary, not clear of it.
        #
        # The probe measures on one compiled model and the offset is baked into
        # another, and the two land a hair apart — enough that "just touching"
        # comes out just clear, and a hold test then records zero ground
        # contacts and reports nothing supporting the machine. 0.2 mm is far
        # below anything that ejects a machine (the bug this whole routine
        # exists for was 105 mm) and guarantees the first frame is in contact.
        #
        # Return the TOUCHING side of the boundary, not the clear side.
        #
        # Resting the machine half a millimetre above the floor removes every
        # contact at t=0: a hold test then sees zero ground contacts and
        # reports that nothing was supporting the machine, which is true and
        # useless. After 28 bisections the two sides differ by nanometres, so
        # "just touching" carries no meaningful penetration — it is the state a
        # machine standing on the floor is actually in.
        return low - 0.0002

    def emit(instance_id: str, indent: int) -> str:
        nonlocal exact
        pad = "  " * indent
        instance = assembly.instance(instance_id)
        mate = by_child.get(instance_id)

        if mate is None:
            body_world = placements[instance_id].matrix.copy()
            body_world[2, 3] += drop_height_m + settle_dz
            if world is not None and float_base:
                # Put the machine where the world says its clear ground is.
                # Applied before the settle probe runs, so the height is
                # measured at the place the machine will actually stand rather
                # than at the origin — which on a stepped or gapped world is a
                # different height entirely.
                body_world[0, 3] += float(world.spawn_m[0])
                body_world[1, 3] += float(world.spawn_m[1])
            local = np.eye(4)
            position = body_world[:3, 3]
            quat = _quaternion(body_world[:3, :3])
            joint_xml = f'{pad}  <freejoint name="{instance_id}_free"/>\n' if float_base else ""
        else:
            parent_port = assembly.instance(mate.parent).part.port(mate.parent_port)
            child_port = instance.part.port(mate.child_port)
            parent_mate = by_child.get(mate.parent)
            parent_local = (
                np.eye(4)
                if parent_mate is None
                else _rest_local(
                    parent_mate,
                    assembly.instance(mate.parent)
                    .part.port(parent_mate.child_port)
                    .transform.matrix,
                )
            )
            # The body frame is the parent's port frame shifted by the mate's
            # own offset — the point where the two ports actually meet, which
            # is where the joint has to live.
            relative = parent_local @ parent_port.transform.matrix @ _mate_offset(mate)
            position = relative[:3, 3]
            quat = _quaternion(relative[:3, :3])
            local = _rest_local(mate, child_port.transform.matrix)

            if mate.joint == "fixed":
                joint_xml = ""
            else:
                axis = AXIS_VECTORS["z" if mate.joint == "revolute" else mate.joint_axis]
                name = f"j_{instance_id}"
                joint_names.append(name)
                damping = joint_damping
                frictionloss = 0.0
                armature = 0.0
                drive = drive_by_joint.get(instance_id)
                if drive is not None:
                    # Authoring scalars become the sim model so sizing can
                    # *measure* them back via inverse dynamics rather than
                    # adding them again after a hold.
                    if drive.viscous_friction > 0.0:
                        damping = float(drive.viscous_friction)
                    if drive.series_damping is not None:
                        damping = float(max(drive.series_damping, 0.0))
                    frictionloss = float(max(drive.coulomb_friction, 0.0))
                    armature = float(max(drive.reflected_inertia, 0.0))
                joint_xml = (
                    f'{pad}  <joint name="{name}" '
                    f'type="{JOINT_TYPES[mate.joint]}" '
                    f'axis="{axis[0]} {axis[1]} {axis[2]}" '
                    f'range="{mate.limits[0]:.6f} {mate.limits[1]:.6f}" '
                    f'damping="{damping}" frictionloss="{frictionloss}" '
                    f'armature="{armature}" '
                    f'limited="true"/>\n'
                )
                # dampratio="1" asks MuJoCo to critically damp the loop against
                # the inertia it actually computed. Without it a 270 mm move
                # rang between 66 and 207 mm before settling, which is a
                # statement about the default gain rather than about the axis.
                gain = actuator_kp
                effort = None
                if drive is not None:
                    if drive.position_gain is not None:
                        gain = float(drive.position_gain)
                    if drive.series_stiffness is not None:
                        gain = min(gain, float(drive.series_stiffness))
                    effort = drive.effort_limit
                force_range = (
                    ""
                    if effort is None
                    else f' forcelimited="true" forcerange="{-effort:.6f} {effort:.6f}"'
                )
                actuators.append(
                    f'    <position name="a_{instance_id}" joint="{name}" '
                    f'kp="{gain}" dampratio="1" '
                    f'ctrlrange="{mate.limits[0]:.6f} {mate.limits[1]:.6f}"'
                    f"{force_range}/>"
                )

        local_frames[instance_id] = local
        geoms: list[str] = []
        for solid in instance.part.solids:
            # A visual-only solid never reaches the simulator. Emitting it with
            # contype=0 would still push its vertex data through the model;
            # skipping it keeps the physics model the size of the structure,
            # which is what it is meant to be about.
            if not getattr(solid, "collides", True):
                continue
            xmls, substitution = _geom_xml(solid, Transform.from_matrix(local), counter[0])
            for xml in xmls:
                xml = xml.replace(
                    'condim="4" friction="0.9 0.02 0.001"/>',
                    'condim="4" friction="0.9 0.02 0.001" contype="1" conaffinity="1"/>',
                )
                geoms.append("  " * (indent + 1) + xml.strip())
            if substitution:
                approximated[substitution] = approximated.get(substitution, 0) + 1
            else:
                exact += 1
            counter[0] += len(xmls)

        inner = [
            _inertial_xml(instance, local, samples).replace("      ", "  " * (indent + 1)),
            *geoms,
        ]
        for child in children.get(instance_id, []):
            inner.append(emit(child, indent + 1))

        return (
            f'{pad}<body name="{instance_id}" '
            f'pos="{position[0]:.6f} {position[1]:.6f} {position[2]:.6f}" '
            f'quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}">\n'
            + joint_xml
            + "\n".join(inner)
            + f"\n{pad}</body>"
        )

    bodies = "\n".join(emit(root, 2) for root in roots)
    world_assets = ""
    if world is not None:
        # A generated world supersedes the plane rather than adding to it: two
        # ground surfaces at z=0 is a machine standing on whichever the solver
        # reached first, and the flat one is always there.
        from .world import world_assets_mjcf, world_mjcf

        floor = world_mjcf(world)
        # A heightfield world's elevation lives in <asset>, outside
        # <worldbody>. Emitting the geom without the asset compiles to nothing
        # at all — MuJoCo names the missing hfield — which is the failure we
        # want, rather than a terrain geom quietly resolving to flat.
        world_assets = world_assets_mjcf(world)
    else:
        floor = (
            '    <geom name="floor" type="plane" size="8 8 0.1" condim="4"\n'
            '          friction="0.9 0.02 0.001" rgba="0.22 0.24 0.27 1"/>\n'
            if with_floor
            else ""
        )

    # A carriage wrapped around its rail is a bearing, and the joint already
    # constrains it. Leaving the contact in makes the two fight: the actuator
    # drags the carriage against 0.9 friction on the surface it rides, and a
    # 300 mm axis crawls 44 mm in two seconds. MuJoCo does not filter
    # parent/child pairs on its own, so say it explicitly.
    pairs = {(mate.parent, mate.child) for mate in assembly.mates} | {
        tuple(pair) for pair in assembly.allowed_contacts
    }
    exclusions = "\n".join(
        f'    <exclude body1="{first}" body2="{second}"/>' for first, second in sorted(pairs)
    )
    contact_block = f"  <contact>\n{exclusions}\n  </contact>\n" if exclusions else ""

    equality_lines: list[str] = []
    closure_residual: float | None = None
    closure_mates = assembly.closure_mates()
    if closure_mates and enforce_closures:
        from .loop_closure import closure_residuals

        violations = closure_residuals(assembly)
        closure_residual = max((item.residual_m for item in violations), default=0.0)
        if closure_residual > max_closure_residual_m:
            raise ValueError(
                f"closure residual {closure_residual:.6g} m exceeds "
                f"{max_closure_residual_m:.6g} m; call solve_closures before "
                "compiling dynamics with enforce_closures=True"
            )
        for mate in closure_mates:
            child_port = assembly.instance(mate.child).part.port(mate.child_port)
            local = local_frames.get(mate.child, np.eye(4))
            anchor = (local @ np.array([*child_port.transform.position_m, 1.0]))[:3]
            equality_lines.append(
                f'    <connect name="closure_{mate.child}_{mate.parent}" '
                f'body1="{mate.child}" body2="{mate.parent}" '
                f'anchor="{anchor[0]:.6f} {anchor[1]:.6f} {anchor[2]:.6f}"/>'
            )
        notes.append(
            f"emitted {len(equality_lines)} connect equalities for closure mates "
            f"(residual {closure_residual:.6g} m)"
        )
    elif closure_mates:
        notes.append("closure mates present but enforce_closures=False; tree-only dynamics")

    tendon_lines, tendon_actuators, tendon_notes, tendon_joints = _tendon_blocks_from_actuation(
        assembly, joint_names
    )
    notes.extend(tendon_notes)
    # Shared-actuator tendons own those DoFs; drop per-joint position
    # actuators so the plant is not over-actuated.
    if tendon_joints:
        actuators = [
            line
            for line in actuators
            if not any(f'joint="{joint}"' in line for joint in tendon_joints)
        ]
    if tendon_actuators:
        actuators.extend(tendon_actuators)

    actuator_block = (
        "  <actuator>\n" + "\n".join(actuators) + "\n  </actuator>\n" if actuators else ""
    )
    equality_block = (
        "  <equality>\n" + "\n".join(equality_lines) + "\n  </equality>\n" if equality_lines else ""
    )
    tendon_block = (
        "  <tendon>\n" + "\n".join(tendon_lines) + "\n  </tendon>\n" if tendon_lines else ""
    )

    _gravity = (" ".join(f"{v:.6g}" for v in world.gravity_m_s2)
                if world is not None else "0 0 -9.81")

    def _model_xml(body_xml: str) -> str:
        """The whole MJCF, from one place.

        This used to be two identical f-strings — one for the first compile and
        one for the re-compile after settling. Adding the asset block to a
        duplicated template is precisely how a heightfield ends up in the
        settle model and missing from the real one, so the duplicate is gone.
        """

        return f"""<mujoco model="{assembly.id}_articulated">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="{_gravity}" integrator="implicitfast"
          cone="elliptic" impratio="10" iterations="100"/>
{world_assets}  <worldbody>
    <light name="key" pos="0 -1 2" dir="0 0.4 -1"/>
{floor}{body_xml}
  </worldbody>
{contact_block}{equality_block}{tendon_block}{actuator_block}</mujoco>
"""

    model = _model_xml(bodies)

    if float_base and settle_dz == 0.0:
        offset = _settle_offset(model)
        if offset is not None and abs(offset) > 1e-6:
            settle_dz = offset
            bodies = "\n".join(emit(root, 2) for root in roots)
            model = _model_xml(bodies)

    all_solids = []
    physics_ids: set[str] = set()

    def _collect(instance_id: str) -> None:
        if instance_id in physics_ids:
            return
        physics_ids.add(instance_id)
        for child in children.get(instance_id, []):
            _collect(child)

    for root in roots:
        _collect(root)
    for instance in assembly.instances:
        if instance.instance_id not in physics_ids:
            continue
        world = placements[instance.instance_id]
        for solid in instance.part.solids:
            if not getattr(solid, "collides", True):
                continue
            all_solids.append(
                solid.model_copy(update={"transform": world.compose(solid.transform)})
            )
    properties = compute_mass_properties(all_solids, samples=samples)
    fidelity = "articulated_tree_estimated"
    if equality_lines or tendon_lines:
        fidelity = "articulated_loop_tendon_estimated"
    report = CompileReport(
        assembly_id=assembly.id,
        geom_count=counter[0],
        exact_geom_count=exact,
        approximated=approximated,
        mass_kg=properties.mass_kg,
        centre_of_mass_m=properties.centre_of_mass_m,
        closure_equality_count=len(equality_lines),
        tendon_count=len(tendon_lines),
        dynamics_fidelity=fidelity,
        closure_residual_m=closure_residual,
        notes=notes,
    )
    return model, report, local_frames


def _tendon_blocks_from_actuation(
    assembly: Assembly,
    joint_names: list[str],
) -> tuple[list[str], list[str], list[str], set[str]]:
    """Emit fixed tendons for shared actuators / multi-joint cable routes.

    Returns tendons, tendon actuators, notes, and the set of MuJoCo joint
    names owned by a tendon (so per-joint actuators can be stripped).
    """

    record = assembly.parameter_records.get("actuation_program")
    if not isinstance(record, dict):
        return [], [], [], set()
    compiled = record.get("compiled") or {}
    shared = list(compiled.get("shared_actuators") or [])
    bindings = list(compiled.get("bindings") or [])
    routes = {item.get("route_id"): item for item in (compiled.get("cable_routes") or [])}
    joint_set = set(joint_names)
    tendons: list[str] = []
    tendon_actuators: list[str] = []
    notes: list[str] = []
    owned: set[str] = set()

    def _binding_joint(item: dict) -> str | None:
        child = item.get("compiled_joint") or item.get("joint")
        if child is None:
            return None
        name = child if str(child).startswith("j_") else f"j_{child}"
        return name if name in joint_set else None

    def _binding_actuator(item: dict) -> str | None:
        return item.get("actuator_id") or item.get("actuator")

    for actuator_id in shared:
        joints = [
            (joint, float(item.get("tendon_coefficient", item.get("direction", 1))))
            for item in bindings
            if _binding_actuator(item) == actuator_id
            for joint in [_binding_joint(item)]
            if joint is not None
        ]
        if len(joints) < 2:
            continue
        name = f"tendon_{actuator_id}"
        joint_xml = "\n".join(
            f'      <joint joint="{joint}" coef="{coefficient:.9g}"/>'
            for joint, coefficient in joints
        )
        tendons.append(f'    <fixed name="{name}">\n{joint_xml}\n    </fixed>')
        tendon_actuators.append(
            f'    <position name="a_{name}" tendon="{name}" kp="200" '
            f'ctrlrange="-3.14 3.14" forcerange="-50 50"/>'
        )
        owned.update(joint for joint, _coefficient in joints)
        notes.append(
            f"shared actuator {actuator_id!r} coupled via fixed tendon "
            f"across {len(joints)} joints (estimated)"
        )

    route_joints: dict[str, list[tuple[str, float]]] = {}
    for item in bindings:
        joint = _binding_joint(item)
        if joint is None:
            continue
        for route_id in item.get("cable_routes") or []:
            coefficient = float(item.get("tendon_coefficient", item.get("direction", 1)))
            route_joints.setdefault(str(route_id), []).append((joint, coefficient))
    for route_id, joints in sorted(route_joints.items()):
        unique = sorted(set(joints))
        if len(unique) < 2:
            continue
        name = f"tendon_route_{route_id}"
        if any(f'name="{name}"' in line for line in tendons):
            continue
        if {joint for joint, _coefficient in unique} <= owned:
            notes.append(
                f"cable route {route_id!r} already covered by shared-actuator "
                "tendon; no extra route tendon"
            )
            continue
        joint_xml = "\n".join(
            f'      <joint joint="{joint}" coef="{coefficient:.9g}"/>'
            for joint, coefficient in unique
        )
        stiffness = 0.0
        route = routes.get(route_id) or {}
        if route.get("axial_stiffness_n_m"):
            stiffness = float(route["axial_stiffness_n_m"])
        tendons.append(
            f'    <fixed name="{name}" stiffness="{stiffness:.6g}">\n{joint_xml}\n    </fixed>'
        )
        owned.update(joint for joint, _coefficient in unique)
        tendon_actuators.append(
            f'    <position name="a_{name}" tendon="{name}" kp="200" '
            f'ctrlrange="-3.14 3.14" forcerange="-50 50"/>'
        )
        notes.append(
            f"cable route {route_id!r} coupled {len(unique)} joints via fixed "
            "tendon (estimated; wrap/capstan not modeled)"
        )

    if shared and not any("shared actuator" in note for note in notes):
        notes.append(
            "shared actuators declared but fewer than two matching joints; no tendon emitted"
        )
    return tendons, tendon_actuators, notes, owned


def _body_matrix(data: Any, body: int) -> np.ndarray:
    matrix = np.eye(4)
    matrix[:3, :3] = np.asarray(data.xmat[body], dtype=float).reshape(3, 3)
    matrix[:3, 3] = np.asarray(data.xpos[body], dtype=float)
    return matrix


def _sample_contacts(
    model: Any,
    data: Any,
    mujoco: Any,
    *,
    max_contacts: int = 8,
) -> list[FrameContact]:
    """World-space contacts between instance bodies (not floor/world)."""

    contacts: list[FrameContact] = []
    for contact_index in range(int(data.ncon)):
        contact = data.contact[contact_index]
        body_a = int(model.geom_bodyid[contact.geom1])
        body_b = int(model.geom_bodyid[contact.geom2])
        name_a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_a) or ""
        name_b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_b) or ""
        if (
            not name_a
            or not name_b
            or name_a == name_b
            or name_a in {"floor", "world"}
            or name_b in {"floor", "world"}
        ):
            continue
        pos = [round(float(v), 5) for v in contact.pos[:3]]
        contacts.append(FrameContact(body_a=name_a, body_b=name_b, pos_m=pos))
        if len(contacts) >= max_contacts:
            break
    return contacts


def _sample_ground_contacts(
    model: Any,
    data: Any,
    mujoco: Any,
    *,
    max_contacts: int = 16,
) -> list[FrameContact]:
    """Contacts between instance bodies and the floor/world plane."""

    contacts: list[FrameContact] = []
    force = np.zeros(6, dtype=float)
    for contact_index in range(int(data.ncon)):
        contact = data.contact[contact_index]
        body_a = int(model.geom_bodyid[contact.geom1])
        body_b = int(model.geom_bodyid[contact.geom2])
        name_a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_a) or ""
        name_b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_b) or ""
        ground = {"floor", "world", ""}
        a_ground = name_a in ground
        b_ground = name_b in ground
        if a_ground == b_ground:
            continue
        body_name = name_b if a_ground else name_a
        if not body_name or body_name in ground:
            continue
        mujoco.mj_contactForce(model, data, contact_index, force)
        normal = abs(float(force[0]))
        pos = [round(float(v), 5) for v in contact.pos[:3]]
        contacts.append(
            FrameContact(
                body_a=body_name,
                body_b="floor",
                pos_m=pos,
                normal_force_n=round(normal, 5),
            )
        )
        if len(contacts) >= max_contacts:
            break
    return contacts


def _world_com_m(model: Any, data: Any) -> list[float]:
    total = 0.0
    weighted = np.zeros(3, dtype=float)
    for body in range(1, int(model.nbody)):
        mass = float(model.body_mass[body])
        if mass <= 0.0:
            continue
        total += mass
        weighted += mass * np.asarray(data.xpos[body], dtype=float)
    if total <= 0.0:
        return [0.0, 0.0, 0.0]
    centre = weighted / total
    return [round(float(v), 6) for v in centre]


def _root_tilt_deg(model: Any, data: Any, mujoco: Any, root_body: str) -> float:
    """Angle between the root body's +Z and world +Z."""

    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, root_body)
    if body < 0:
        return 0.0
    rotation = np.asarray(data.xmat[body], dtype=float).reshape(3, 3)
    up = rotation[:, 2]
    cos_tilt = float(np.clip(up[2], -1.0, 1.0))
    return float(math.degrees(math.acos(cos_tilt)))


def _capture_frame(
    *,
    t: float,
    model: Any,
    data: Any,
    mujoco: Any,
    assembly: Assembly,
    local_frames: dict[str, np.ndarray],
    joints: dict[str, float],
    float_base: bool,
    root_id: str | None,
) -> TrajectoryFrame:
    ground = _sample_ground_contacts(model, data, mujoco) if float_base else []
    tilt = _root_tilt_deg(model, data, mujoco, root_id) if float_base and root_id else None
    return TrajectoryFrame(
        t=round(t, 5),
        poses=_record(model, data, mujoco, assembly, local_frames),
        joints=joints,
        contacts=_sample_contacts(model, data, mujoco),
        ground_contacts=ground,
        com_m=_world_com_m(model, data) if float_base else None,
        tilt_deg=None if tilt is None else round(tilt, 4),
    )


def _record(
    model: Any,
    data: Any,
    mujoco: Any,
    assembly: Assembly,
    local_frames: dict[str, np.ndarray],
) -> dict[str, list[float]]:
    """Instance poses, not body poses."""

    poses: dict[str, list[float]] = {}
    for instance in assembly.instances:
        name = instance.instance_id
        body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body < 0:
            continue
        world = _body_matrix(data, body) @ local_frames.get(name, np.eye(4))
        quat = _quaternion(world[:3, :3])
        poses[name] = [round(float(value), 6) for value in (*world[:3, 3], *quat)]
    return poses


@gated("articulated.simulate_motion")
def simulate_motion(
    assembly: Assembly,
    targets: dict[str, float] | None = None,
    *,
    duration_s: float = 2.5,
    frame_rate: float = 30.0,
    tracking_tolerance: float = 1e-3,
    float_base: bool = False,
    drop_height_m: float | None = None,
    tip_tilt_deg: float = 35.0,
    samples: int = 8_000,
    profile: str = "hold",
    seed: int | None = None,
) -> MotionSimulation:
    """Drive the joints to ``targets`` and record what the engine does.

    ``profile`` shapes the actuator command over time:

    * ``hold`` — step to the goal immediately (default; best for settle /
      tracking checks).
    * ``smooth`` — cosine ramp over ~50% of ``duration_s``, then hold
      (Studio playback).

    When ``float_base`` is true the root gets a freejoint and foot–floor
    contacts are recorded for estimated balance checks.

    Returns the measured end pose of every joint, the tracking error, and a
    frame-by-frame trajectory of every body — which is what a viewer replays.
    Nothing here reports success: the caller compares commanded to reached.
    """

    import mujoco

    if profile not in {"hold", "smooth"}:
        raise ValueError(f"unknown motion profile {profile!r}; expected hold|smooth")

    lift = 0.01 if drop_height_m is None and float_base else float(drop_height_m or 0.0)
    model_xml, report, local_frames = compile_articulated(
        assembly,
        float_base=float_base,
        drop_height_m=lift,
        samples=samples,
    )
    runtime = MuJoCoRuntime(model_xml, adapter="mujoco_articulated_v1")
    model = runtime.model
    data = runtime.data
    runtime.reset(seed=seed)
    roots = [
        item.instance_id
        for item in assembly.instances
        if item.world_transform is not None and not _physics_kit_bag(item)
    ]
    root_id = roots[0] if roots else None

    # Start at the design's own joint values, so the simulation begins where
    # the drawing is rather than at an arbitrary zero.
    starts: dict[str, float] = {}
    commanded: dict[str, float] = {}
    actuators: dict[str, int] = {}
    for mate in assembly.mates:
        if mate.joint == "fixed":
            continue
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{mate.child}")
        if joint < 0:
            continue
        address = int(model.jnt_qposadr[joint])
        data.qpos[address] = mate.pose
        starts[mate.child] = float(mate.pose)
        goal = mate.clamped(mate.pose if targets is None else targets.get(mate.child, mate.pose))
        commanded[mate.child] = goal
        actuator = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"a_{mate.child}")
        if actuator >= 0:
            actuators[mate.child] = actuator
            data.ctrl[actuator] = _command_at(
                t=0.0,
                duration_s=duration_s,
                start=starts[mate.child],
                goal=goal,
                profile=profile,
            )
    runtime.forward()
    runtime.mark_initial_state()

    steps = max(1, int(duration_s / model.opt.timestep))
    interval = max(1, int(round(1.0 / (frame_rate * model.opt.timestep))))
    trajectory = Trajectory(
        assembly_id=assembly.id,
        backend_version=mujoco.__version__,
        timestep_s=float(model.opt.timestep),
        duration_s=duration_s,
        frame_interval_s=float(model.opt.timestep * interval),
        instances=[item.instance_id for item in assembly.instances],
        joint_names=sorted(commanded),
        float_base=float_base,
    )

    def joint_values() -> dict[str, float]:
        values = {}
        for child in commanded:
            joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"j_{child}")
            if joint >= 0:
                values[child] = round(float(data.qpos[int(model.jnt_qposadr[joint])]), 6)
        return values

    collisions = 0
    max_tilt = 0.0
    ground_hits = 0
    for step in range(steps):
        t = step * float(model.opt.timestep)
        for child, actuator in actuators.items():
            data.ctrl[actuator] = _command_at(
                t=t,
                duration_s=duration_s,
                start=starts[child],
                goal=commanded[child],
                profile=profile,
            )
        if step % interval == 0:
            frame = _capture_frame(
                t=t,
                model=model,
                data=data,
                mujoco=mujoco,
                assembly=assembly,
                local_frames=local_frames,
                joints=joint_values(),
                float_base=float_base,
                root_id=root_id,
            )
            trajectory.frames.append(frame)
            if frame.ground_contacts:
                ground_hits += len(frame.ground_contacts)
            if frame.tilt_deg is not None:
                max_tilt = max(max_tilt, float(frame.tilt_deg))
        runtime.step()
        collisions = max(collisions, int(data.ncon))

    final = _capture_frame(
        t=steps * float(model.opt.timestep),
        model=model,
        data=data,
        mujoco=mujoco,
        assembly=assembly,
        local_frames=local_frames,
        joints=joint_values(),
        float_base=float_base,
        root_id=root_id,
    )
    trajectory.frames.append(final)
    if final.ground_contacts:
        ground_hits += len(final.ground_contacts)
    if final.tilt_deg is not None:
        max_tilt = max(max_tilt, float(final.tilt_deg))

    runtime_trace = runtime.trace()
    trajectory = trajectory.model_copy(update={"simulation_trace": runtime_trace})

    reached = joint_values()
    tracking_error = {
        name: round(abs(reached.get(name, 0.0) - commanded[name]), 6) for name in commanded
    }
    max_error = max(tracking_error.values(), default=0.0)
    speed = float(np.linalg.norm(np.asarray(data.qvel, dtype=float)))

    min_margin: float | None = None
    if float_base:
        from .motion_balance import judge_motion_balance

        preview = MotionSimulation(
            assembly_id=assembly.id,
            backend_version=mujoco.__version__,
            seed=seed,
            duration_s=duration_s,
            profile=profile,
            commanded=commanded,
            reached=reached,
            tracking_error=tracking_error,
            settled=speed < 0.05,
            tracked=max_error <= tracking_tolerance,
            max_error=max_error,
            self_collisions=collisions,
            compile_report=report,
            trajectory=trajectory,
            simulation_trace=runtime_trace,
            float_base=True,
            ground_contact_count=ground_hits,
            max_tilt_deg=max_tilt,
            tipped=max_tilt >= tip_tilt_deg,
        )
        balance = judge_motion_balance(preview, tip_tilt_deg=tip_tilt_deg)
        min_margin = balance.get("min_support_margin_m")

    tipped = bool(float_base and max_tilt >= tip_tilt_deg)
    result = MotionSimulation(
        assembly_id=assembly.id,
        backend_version=mujoco.__version__,
        seed=seed,
        duration_s=duration_s,
        profile=profile,
        commanded=commanded,
        reached=reached,
        tracking_error=tracking_error,
        settled=speed < 0.05,
        # Tracked means the joints arrived where they were told, in SI units.
        # It is measured from qpos, so an axis that jammed against a collision
        # reports False no matter what the command was.
        tracked=max_error <= tracking_tolerance,
        max_error=max_error,
        self_collisions=collisions,
        compile_report=report,
        trajectory=trajectory,
        simulation_trace=runtime_trace,
        float_base=float_base,
        ground_contact_count=ground_hits,
        max_tilt_deg=round(max_tilt, 4),
        tipped=tipped,
        min_support_margin_m=min_margin,
    )
    return result.model_copy(
        update={"simulation_episode": SimulationEpisode.from_motion_simulation(result)}
    )


@gated("articulated.simulate_drop")
def simulate_drop(
    assembly: Assembly,
    *,
    duration_s: float = 2.0,
    drop_height_m: float = 0.01,
    frame_rate: float = 30.0,
    tip_tilt_deg: float = 35.0,
    samples: int = 8_000,
) -> MotionSimulation:
    """Drop the articulated assembly under gravity and record the fall.

    Unlike the welded drop test in ``mjcf``, joints are free here, so an
    unbraced hinge sags and a carriage runs to the end of its travel — which is
    the point: a rigid model cannot show you that.
    """

    import mujoco

    model_xml, report, local_frames = compile_articulated(
        assembly,
        float_base=True,
        drop_height_m=drop_height_m,
        actuator_kp=0.0,
        samples=samples,
    )
    runtime = MuJoCoRuntime(model_xml, adapter="mujoco_articulated_drop_v1")
    model = runtime.model
    data = runtime.data
    runtime.forward()
    runtime.mark_initial_state()
    roots = [
        item.instance_id
        for item in assembly.instances
        if item.world_transform is not None and not _physics_kit_bag(item)
    ]
    root_id = roots[0] if roots else None

    steps = max(1, int(duration_s / model.opt.timestep))
    interval = max(1, int(round(1.0 / (frame_rate * model.opt.timestep))))
    trajectory = Trajectory(
        assembly_id=assembly.id,
        backend_version=mujoco.__version__,
        timestep_s=float(model.opt.timestep),
        duration_s=duration_s,
        frame_interval_s=float(model.opt.timestep * interval),
        instances=[item.instance_id for item in assembly.instances],
        float_base=True,
    )
    collisions = 0
    max_tilt = 0.0
    ground_hits = 0
    for step in range(steps):
        if step % interval == 0:
            frame = _capture_frame(
                t=step * float(model.opt.timestep),
                model=model,
                data=data,
                mujoco=mujoco,
                assembly=assembly,
                local_frames=local_frames,
                joints={},
                float_base=True,
                root_id=root_id,
            )
            trajectory.frames.append(frame)
            if frame.ground_contacts:
                ground_hits += len(frame.ground_contacts)
            if frame.tilt_deg is not None:
                max_tilt = max(max_tilt, float(frame.tilt_deg))
        runtime.step()
        collisions = max(collisions, int(data.ncon))
    final = _capture_frame(
        t=steps * float(model.opt.timestep),
        model=model,
        data=data,
        mujoco=mujoco,
        assembly=assembly,
        local_frames=local_frames,
        joints={},
        float_base=True,
        root_id=root_id,
    )
    trajectory.frames.append(final)
    if final.ground_contacts:
        ground_hits += len(final.ground_contacts)
    if final.tilt_deg is not None:
        max_tilt = max(max_tilt, float(final.tilt_deg))

    runtime_trace = runtime.trace()
    trajectory = trajectory.model_copy(update={"simulation_trace": runtime_trace})

    speed = float(np.linalg.norm(np.asarray(data.qvel, dtype=float)))
    result = MotionSimulation(
        assembly_id=assembly.id,
        backend_version=mujoco.__version__,
        duration_s=duration_s,
        settled=speed < 0.05,
        tracked=True,
        max_error=0.0,
        self_collisions=collisions,
        compile_report=report,
        trajectory=trajectory,
        simulation_trace=runtime_trace,
        float_base=True,
        ground_contact_count=ground_hits,
        max_tilt_deg=round(max_tilt, 4),
        tipped=max_tilt >= tip_tilt_deg,
    )
    return result.model_copy(
        update={"simulation_episode": SimulationEpisode.from_motion_simulation(result)}
    )


def _matrix_from_pose(pose: list[float]) -> np.ndarray:
    """MuJoCo ``[x y z qw qx qy qz]`` to a 4x4."""

    x, y, z, w, qx, qy, qz = pose
    norm = math.sqrt(w * w + qx * qx + qy * qy + qz * qz) or 1.0
    w, qx, qy, qz = w / norm, qx / norm, qy / norm, qz / norm
    matrix = np.eye(4)
    matrix[:3, :3] = np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * w), 2 * (qx * qz + qy * w)],
            [2 * (qx * qy + qz * w), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * w)],
            [2 * (qx * qz - qy * w), 2 * (qy * qz + qx * w), 1 - 2 * (qx * qx + qy * qy)],
        ]
    )
    matrix[:3, 3] = (x, y, z)
    return matrix


@gated("physical_agent.hardware.articulated.trajectory_deltas")
def trajectory_deltas(
    assembly: Assembly,
    trajectory: Trajectory,
    *,
    sparse: bool = False,
    identity_tol: float = 1e-5,
) -> list[dict[str, Any]]:
    """Per-frame transforms taking each instance from its drawn pose to its
    simulated one.

    The viewer already holds every instance's geometry baked into world space
    at the design pose. Sending a delta rather than new geometry means playback
    re-uploads twelve numbers per part per frame instead of a mesh, and the
    matrix maths stays here where it is tested rather than in the page.

    When ``sparse`` is true (Studio playback), near-identity deltas are omitted
    so static parts never leave the client CPU/GPU path during scrubbing.
    """

    design = assembly.solve()
    inverses = {name: np.linalg.inv(transform.matrix) for name, transform in design.items()}
    frames: list[dict[str, Any]] = []
    for frame in trajectory.frames:
        deltas: dict[str, list[float]] = {}
        for instance_id, pose in frame.poses.items():
            if instance_id not in inverses:
                continue
            delta = _matrix_from_pose(pose) @ inverses[instance_id]
            values = [
                round(float(value), 7) for value in (*delta[:3, :3].reshape(-1), *delta[:3, 3])
            ]
            if sparse and _delta_is_identity(values, tol=identity_tol):
                continue
            deltas[instance_id] = values
        frames.append(
            {
                "t": frame.t,
                "deltas": deltas,
                "joints": frame.joints,
                "contacts": [contact.model_dump(mode="json") for contact in frame.contacts],
                "ground_contacts": [
                    contact.model_dump(mode="json") for contact in frame.ground_contacts
                ],
                "com_m": frame.com_m,
                "tilt_deg": frame.tilt_deg,
            }
        )
    return frames


def joint_limit_degrees(value: float, kind: str) -> float:
    return value if kind == "prismatic" else math.degrees(value)


@gated("articulated.simulate_free_base_hold")
def simulate_free_base_hold(
    assembly: Assembly,
    targets: dict[str, float] | None = None,
    *,
    duration_s: float = 1.0,
    frame_rate: float = 20.0,
    tip_tilt_deg: float = 35.0,
    samples: int = 3_000,
) -> dict[str, Any]:
    """Hold a joint configuration on a floating base and return balance evidence.

    Thin physics-adapter entry point: always uses ``float_base=True`` and the
    shared ``judge_motion_balance`` oracle. Not a morphology-specific API.
    """

    from .motion_balance import free_base_failure_evidence, judge_motion_balance

    simulation = simulate_motion(
        assembly,
        targets,
        duration_s=duration_s,
        frame_rate=frame_rate,
        float_base=True,
        profile="hold",
        tip_tilt_deg=tip_tilt_deg,
        samples=samples,
    )
    balance = judge_motion_balance(simulation, tip_tilt_deg=tip_tilt_deg)
    evidence = free_base_failure_evidence(balance)
    payload = simulation.as_dict(include_trajectory=False)
    payload["motion_balance"] = balance
    payload["failure_evidence"] = evidence
    payload["ok"] = bool(evidence["passed"])

    # The dynamic answer is computed here, while the trajectory is in hand,
    # rather than on request later. Accelerating the body moves the pressure
    # point away from the centre of mass, so the static margin above can pass a
    # trajectory that the zero-moment point does not — and that discrepancy is
    # evidence about *this run*, which means it belongs to this run's record.
    from .zmp import judge_dynamic_balance

    try:
        payload["dynamic_balance"] = judge_dynamic_balance(simulation)
    except Exception as exc:  # noqa: BLE001 - never fail a run over a verdict
        payload["dynamic_balance"] = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "note": "the static motion_balance verdict above still stands",
        }
    return payload


__all__ = [
    "AXIS_VECTORS",
    "JOINT_TYPES",
    "FrameContact",
    "MotionSimulation",
    "Trajectory",
    "TrajectoryFrame",
    "compile_articulated",
    "joint_limit_degrees",
    "resolve_drive_targets",
    "simulate_drop",
    "simulate_free_base_hold",
    "simulate_motion",
    "trajectory_deltas",
]
