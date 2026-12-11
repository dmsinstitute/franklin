"""Geometric mechanics: properties of the design, not outcomes of a run.

Franklin is a toolbox. A toolbox reports quantities; it does not stage an
experiment and then report the outcome as though it were a property of the
machine.

That distinction is not academic — it was the bug. Actuator sizing used to work
by compiling the design into MuJoCo, commanding a servo to hold a pose, stepping
until it settled, and reading the actuator force. Every one of those steps
introduces something that is not in the design: a servo gain, a damping ratio,
a contact solver, a settling criterion, an integration timestep. Poses where the
machine happened to touch the floor had to be thrown away, because the number
being read there was a contact reaction. The result was a fact about that
experiment, not about the arm.

The gravity torque at a joint is a property of the configuration and the mass
distribution, nothing else. It is the differential of the potential energy on
the configuration manifold:

    tau_j(q)  =  d/dq_j  sum_b  m_b g z_b(q)  =  sum_b  m_b g [J_b(q)]_{z,j}

and that is what this module computes — in closed form, from the same
``Assembly.solve`` forward kinematics as the rest of Franklin, with no engine
involved. Same for the generalised inertia (the metric on the manifold), the
geometric Jacobian, and the joint torques a payload induces (tau = J^T W).

**Where the screw axes come from.** A one-degree-of-freedom joint moves its
whole subtree by a rigid motion, and for a revolute joint that motion is exactly
a rotation about a fixed axis in the parent frame. So the axis need not be
declared or differentiated: evaluate the child frame at two joint values, form
the relative motion, and read the screw off it. The extraction is exact for any
step size — not a finite-difference approximation that gets better as the step
shrinks — because the relative motion *is* a rotation about that axis. It also
means the mechanics agree with ``Assembly.solve`` by construction rather than by
a convention someone has to keep in sync.

Nothing here returns a verdict. ``gravity_torque`` gives newton-metres;
whether that is acceptable is a question for whoever asked.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .massprops import part_mass_properties
from .motion import MotionAxis, motion_axes

#: Standard gravity, matching the MJCF exports so the two agree when compared.
GRAVITY_M_S2 = 9.81

#: Step used to expose a joint's screw axis. Any value inside the joint's travel
#: gives the same axis exactly; this one is simply well away from round-off.
SCREW_STEP_RAD = 0.05
SCREW_STEP_M = 0.005

#: Below this the relative motion is too small to read an axis off reliably.
_DEGENERATE = 1e-12


class Body(BaseModel):
    """One instance's mass distribution, in its own frame."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    mass_kg: float
    #: Centre of mass in the instance frame.
    centre_local_m: tuple[float, float, float]
    #: Full inertia tensor about the centre of mass, in instance axes. Kept as
    #: a tensor rather than principal moments: diagonalising throws away the
    #: orientation of the principal axes, which is what the MJCF export does
    #: and why its mass matrix differs slightly from the one computed here.
    inertia_local: list[list[float]]

    def inertia_world(self, rotation: np.ndarray) -> np.ndarray:
        local = np.asarray(self.inertia_local, dtype=float)
        return rotation @ local @ rotation.T


class Screw(BaseModel):
    """A joint's instantaneous motion, in world coordinates.

    For a revolute joint, ``direction`` is the rotation axis and ``point`` lies
    on it. For a prismatic joint, ``direction`` is the translation direction and
    ``point`` is unused.
    """

    model_config = ConfigDict(extra="forbid")

    joint: str
    kind: str
    direction: tuple[float, float, float]
    point: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Metres or radians of motion per unit of joint value. One for a joint that
    #: drives its mate directly; zero for a joint with no travel.
    rate: float = 1.0

    @property
    def degenerate(self) -> bool:
        return self.rate <= _DEGENERATE


def _rotation_vector(matrix: np.ndarray) -> np.ndarray:
    """Axis-angle of a rotation matrix, as a 3-vector."""

    trace = float(np.clip((np.trace(matrix) - 1.0) / 2.0, -1.0, 1.0))
    angle = math.acos(trace)
    if angle < 1e-12:
        return np.zeros(3)
    if angle > math.pi - 1e-7:  # pragma: no cover - joints do not step by pi
        diagonal = np.clip((np.diag(matrix) + 1.0) / 2.0, 0.0, None)
        axis = np.sqrt(diagonal)
        largest = int(np.argmax(axis))
        sign_row = matrix[largest]
        for index in range(3):
            if index != largest and axis[index] > 1e-9:
                axis[index] = math.copysign(axis[index], sign_row[index])
        return axis / (float(np.linalg.norm(axis)) or 1.0) * angle
    skew = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ]
    )
    return skew / (2.0 * math.sin(angle)) * angle


class Chain(BaseModel):
    """The kinematic tree of an assembly, with its mass distribution.

    Built once and reused: the mass properties come from a Monte Carlo sampler
    that is far more expensive than any of the mechanics below, so a caller
    sweeping a hundred poses should build one ``Chain`` and evaluate it, not
    rebuild per pose.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    assembly_id: str
    axes: list[MotionAxis] = Field(default_factory=list)
    bodies: list[Body] = Field(default_factory=list)
    #: Instance ids each joint moves, itself included.
    subtree: dict[str, list[str]] = Field(default_factory=dict)
    sample_count: int = 0

    # Not serialised: the assembly is the source of forward kinematics.
    _assembly: Assembly | None = None

    @property
    def joint_names(self) -> list[str]:
        return [axis.instance_id for axis in self.axes]

    @property
    def dof(self) -> int:
        return len(self.axes)

    def body(self, instance_id: str) -> Body:
        for item in self.bodies:
            if item.instance_id == instance_id:
                return item
        raise KeyError(f"{instance_id!r} is not a body in this chain")

    # -- forward kinematics -------------------------------------------------- #

    def frames(self, q: dict[str, float] | None = None) -> dict[str, Any]:
        assert self._assembly is not None
        return self._assembly.solve(q)

    def _matrix(self, q: dict[str, float] | None, instance_id: str) -> np.ndarray:
        return np.asarray(self.frames(q)[instance_id].matrix, dtype=float)

    def centres(self, q: dict[str, float] | None = None) -> dict[str, np.ndarray]:
        """World centre of mass of every body, at a configuration."""

        placements = self.frames(q)
        out: dict[str, np.ndarray] = {}
        for item in self.bodies:
            matrix = np.asarray(placements[item.instance_id].matrix, dtype=float)
            local = np.array([*item.centre_local_m, 1.0], dtype=float)
            out[item.instance_id] = (matrix @ local)[:3]
        return out

    # -- screw axes ---------------------------------------------------------- #

    def screws(self, q: dict[str, float] | None = None) -> dict[str, Screw]:
        """Each joint's axis in world coordinates at this configuration.

        Read off the rigid motion the joint produces rather than declared, so it
        cannot disagree with the forward kinematics.
        """

        assert self._assembly is not None
        pose = dict(q or {})
        out: dict[str, Screw] = {}
        for axis in self.axes:
            name = axis.instance_id
            base = float(pose.get(name, axis.pose))
            travel = axis.upper - axis.lower
            nominal = SCREW_STEP_RAD if axis.kind == "revolute" else SCREW_STEP_M
            if travel <= _DEGENERATE:
                out[name] = Screw(
                    joint=name, kind=axis.kind, direction=(0.0, 0.0, 1.0), rate=0.0
                )
                continue
            # Stay inside the stops: Assembly.solve clamps, and a step that gets
            # clamped away produces no relative motion and no readable axis.
            step = min(nominal, travel)
            if base + step > axis.upper:
                step = -step
            here = self._matrix(pose | {name: base}, name)
            there = self._matrix(pose | {name: base + step}, name)
            relative = there @ np.linalg.inv(here)
            out[name] = _screw_from_motion(name, axis.kind, relative, step)
        return out


def _perpendicular_basis(direction: np.ndarray) -> np.ndarray:
    """Two orthonormal rows spanning the plane normal to ``direction``."""

    seed = np.array([1.0, 0.0, 0.0])
    if abs(float(direction @ seed)) > 0.9:
        seed = np.array([0.0, 1.0, 0.0])
    first = np.cross(direction, seed)
    first /= np.linalg.norm(first)
    second = np.cross(direction, first)
    return np.vstack([first, second])


def _screw_from_motion(
    name: str, kind: str, relative: np.ndarray, step: float
) -> Screw:
    """Extract a joint's axis from the rigid motion it produces.

    Exact rather than approximate: a revolute joint's subtree undergoes exactly
    a rotation about a fixed axis, so any step recovers the same axis.
    """

    rotation = relative[:3, :3]
    translation = relative[:3, 3]
    if kind == "prismatic":
        length = float(np.linalg.norm(translation))
        if length <= _DEGENERATE:
            return Screw(joint=name, kind=kind, direction=(0.0, 0.0, 1.0), rate=0.0)
        direction = translation / length
        # A negative probe step means the joint moves the other way.
        rate = length / abs(step)
        if step < 0:
            direction = -direction
        return Screw(
            joint=name,
            kind=kind,
            direction=tuple(float(v) for v in direction),
            rate=float(rate),
        )

    rotvec = _rotation_vector(rotation)
    angle = float(np.linalg.norm(rotvec))
    if angle <= _DEGENERATE:
        return Screw(joint=name, kind=kind, direction=(0.0, 0.0, 1.0), rate=0.0)
    direction = rotvec / angle
    rate = angle / abs(step)
    if step < 0:
        direction = -direction
    # A point on the axis: the rotation fixes it, so (I - R) p = t. That system
    # is singular along the axis itself, and asking lstsq to sort that out
    # returns a different point on the same line depending on the probe step —
    # correct, but not canonical, which makes the axis look step-dependent when
    # it is not. Solve in the plane perpendicular to the axis instead, where the
    # 2x2 system is well conditioned, and take the point nearest the origin.
    basis = _perpendicular_basis(direction)
    reduced = basis @ (np.eye(3) - rotation) @ basis.T
    planar = np.linalg.solve(reduced, basis @ translation)
    point = basis.T @ planar
    return Screw(
        joint=name,
        kind=kind,
        direction=tuple(float(v) for v in direction),
        point=tuple(float(v) for v in point),
        rate=float(rate),
    )


@gated("mechanics.build_chain")
def build_chain(assembly: Assembly, *, samples: int = 20000) -> Chain:
    """Read the tree and the mass distribution out of an assembly, once."""

    axes = motion_axes(assembly)
    parent_of = {mate.child: mate.parent for mate in assembly.tree_mates()}

    descendants: dict[str, list[str]] = {}
    for axis in axes:
        moved = [axis.instance_id]
        changed = True
        while changed:
            changed = False
            for child, parent in parent_of.items():
                if parent in moved and child not in moved:
                    moved.append(child)
                    changed = True
        descendants[axis.instance_id] = moved

    bodies: list[Body] = []
    for instance in assembly.instances:
        properties = part_mass_properties(instance.part, samples=samples)
        bodies.append(
            Body(
                instance_id=instance.instance_id,
                mass_kg=float(properties.mass_kg),
                centre_local_m=tuple(
                    float(v) for v in properties.centre_of_mass_m
                ),
                inertia_local=[
                    [float(v) for v in row] for row in properties.inertia_kg_m2
                ],
            )
        )

    chain = Chain(
        assembly_id=assembly.id,
        axes=axes,
        bodies=bodies,
        subtree=descendants,
        sample_count=samples,
    )
    chain._assembly = assembly
    return chain


# -- the quantities ---------------------------------------------------------- #


def point_jacobian(
    chain: Chain,
    point_world: np.ndarray,
    moved_by: set[str] | None,
    screws: dict[str, Screw],
) -> np.ndarray:
    """Geometric Jacobian, 6 x dof, of a world point rigidly attached to a body.

    Rows are (vx, vy, vz, wx, wy, wz). A joint that does not carry the point
    contributes a zero column — which is the whole content of the tree topology
    and the reason a base yaw does not appear in a shoulder's gravity load.
    """

    matrix = np.zeros((6, chain.dof))
    for index, axis in enumerate(chain.axes):
        name = axis.instance_id
        if moved_by is not None and name not in moved_by:
            continue
        screw = screws[name]
        if screw.degenerate:
            continue
        direction = np.asarray(screw.direction, dtype=float) * screw.rate
        if screw.kind == "prismatic":
            matrix[:3, index] = direction
        else:
            lever = point_world - np.asarray(screw.point, dtype=float)
            matrix[:3, index] = np.cross(direction, lever)
            matrix[3:, index] = direction
    return matrix


def _carriers(chain: Chain) -> dict[str, set[str]]:
    """Which joints move each instance."""

    out: dict[str, set[str]] = {
        item.instance_id: set() for item in chain.bodies
    }
    for joint, moved in chain.subtree.items():
        for instance_id in moved:
            out.setdefault(instance_id, set()).add(joint)
    return out


def jacobian(
    chain: Chain,
    instance_id: str,
    q: dict[str, float] | None = None,
    *,
    offset_local_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Geometric Jacobian of a point on one instance. Analytic, not sampled."""

    screws = chain.screws(q)
    matrix = np.asarray(chain.frames(q)[instance_id].matrix, dtype=float)
    point = (matrix @ np.array([*offset_local_m, 1.0], dtype=float))[:3]
    return point_jacobian(chain, point, _carriers(chain).get(instance_id), screws)


def potential_energy_j(chain: Chain, q: dict[str, float] | None = None) -> float:
    """Gravitational potential of the whole assembly, to an arbitrary datum."""

    centres = chain.centres(q)
    return float(
        sum(
            item.mass_kg * GRAVITY_M_S2 * centres[item.instance_id][2]
            for item in chain.bodies
        )
    )


def gravity_torque(
    chain: Chain,
    q: dict[str, float] | None = None,
    *,
    payload_kg: float = 0.0,
    payload_on: str | None = None,
) -> dict[str, float]:
    """Holding effort at each joint: N.m for revolute, N for prismatic.

    The gradient of potential energy on the configuration manifold. Exact, and
    independent of anything a simulator would have to be told — no gains, no
    timestep, no contact. Poses that would touch the floor are not special: the
    gravity load there is still the gravity load.
    """

    screws = chain.screws(q)
    carriers = _carriers(chain)
    centres = chain.centres(q)
    weight = np.array([0.0, 0.0, -GRAVITY_M_S2])

    effort = dict.fromkeys(chain.joint_names, 0.0)
    for item in chain.bodies:
        matrix = point_jacobian(
            chain, centres[item.instance_id], carriers.get(item.instance_id), screws
        )
        # dV/dq_j for this body, i.e. minus the generalised gravity force.
        contribution = -item.mass_kg * (weight @ matrix[:3, :])
        for index, name in enumerate(chain.joint_names):
            effort[name] += float(contribution[index])

    if payload_kg and payload_on:
        for name, value in payload_torque(
            chain,
            payload_on,
            force_n=(0.0, 0.0, -payload_kg * GRAVITY_M_S2),
            q=q,
        ).items():
            effort[name] += value
    return effort


def payload_torque(
    chain: Chain,
    instance_id: str,
    *,
    force_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    moment_nm: tuple[float, float, float] = (0.0, 0.0, 0.0),
    q: dict[str, float] | None = None,
    offset_local_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> dict[str, float]:
    """Joint effort needed to hold a wrench applied at one instance.

    ``tau = -J^T W``: the sign is the effort the drive supplies to resist it,
    so a downward force on a tool gives a positive holding torque at a joint it
    tends to drop.
    """

    matrix = jacobian(chain, instance_id, q, offset_local_m=offset_local_m)
    wrench = np.array([*force_n, *moment_nm], dtype=float)
    values = -matrix.T @ wrench
    return {
        name: float(values[index])
        for index, name in enumerate(chain.joint_names)
    }


def mass_matrix(chain: Chain, q: dict[str, float] | None = None) -> np.ndarray:
    """Generalised inertia M(q): the metric on the configuration manifold.

    M_jk = sum_b [ m_b Jv_bj . Jv_bk  +  Jw_bj^T I_b^world Jw_bk ]
    """

    screws = chain.screws(q)
    carriers = _carriers(chain)
    centres = chain.centres(q)
    placements = chain.frames(q)

    matrix = np.zeros((chain.dof, chain.dof))
    for item in chain.bodies:
        body_jacobian = point_jacobian(
            chain, centres[item.instance_id], carriers.get(item.instance_id), screws
        )
        linear = body_jacobian[:3, :]
        angular = body_jacobian[3:, :]
        rotation = np.asarray(
            placements[item.instance_id].matrix, dtype=float
        )[:3, :3]
        matrix += item.mass_kg * (linear.T @ linear)
        matrix += angular.T @ item.inertia_world(rotation) @ angular
    return matrix


def manipulability(
    chain: Chain, instance_id: str, q: dict[str, float] | None = None
) -> dict[str, Any]:
    """How well the chain can move its tool here, and how near a singularity.

    ``sqrt(det(J Jt))`` is the volume of the velocity ellipsoid; the smallest
    singular value is the direction it has least authority in. Both are
    geometry, so a design can be asked where it is stiff before anything is
    built.
    """

    matrix = jacobian(chain, instance_id, q)[:3, :]
    values = np.linalg.svd(matrix, compute_uv=False)
    product = matrix @ matrix.T
    return {
        "instance_id": instance_id,
        "singular_values": [float(v) for v in values],
        "yoshikawa": float(math.sqrt(max(float(np.linalg.det(product)), 0.0))),
        "least_authority_m_per_rad": float(values[-1]) if len(values) else 0.0,
        "condition": (
            float(values[0] / values[-1])
            if len(values) and values[-1] > 1e-12
            else math.inf
        ),
    }


@gated("physical_agent.hardware.mechanics.reach_radius")
def reach_radius(
    chain: Chain,
    instance_id: str,
    *,
    q_samples: list[dict[str, float]],
    origin_m: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """How far the tool actually gets from the axis it swings about.

    Not the diagonal of the bounding box of the reachable set. For anything on
    a rotary base that diagonal is about ``2 r sqrt(2)``, so it reports roughly
    three times the reach and passes designs that cannot get near the target.
    """

    assert chain._assembly is not None
    points = np.array(
        [
            np.asarray(
                chain.frames(pose)[instance_id].position_m, dtype=float
            )
            for pose in q_samples
        ]
    ).reshape(-1, 3)

    if origin_m is None:
        # The first joint's axis is what the machine swings about; distance is
        # measured from that line, which is what "reach" means for an arm.
        screws = chain.screws(q_samples[0] if q_samples else None)
        first = chain.axes[0].instance_id if chain.axes else None
        screw = screws.get(first) if first else None
        if screw is not None and screw.kind == "revolute" and not screw.degenerate:
            axis = np.asarray(screw.direction, dtype=float)
            base = np.asarray(screw.point, dtype=float)
            along = (points - base) @ axis
            radial = points - base - np.outer(along, axis)
            distance = np.linalg.norm(radial, axis=1)
            return {
                "instance_id": instance_id,
                "measured_from": f"the {first!r} joint axis",
                "max_radius_m": float(distance.max()),
                "min_radius_m": float(distance.min()),
                "sample_count": int(len(points)),
                "axis_span_m": float(along.max() - along.min()),
            }
        origin_m = tuple(float(v) for v in points.mean(axis=0))

    origin = np.asarray(origin_m, dtype=float)
    distance = np.linalg.norm(points - origin, axis=1)
    return {
        "instance_id": instance_id,
        "measured_from": [float(v) for v in origin],
        "max_radius_m": float(distance.max()),
        "min_radius_m": float(distance.min()),
        "sample_count": int(len(points)),
    }


# -- balance ----------------------------------------------------------------- #
#
# The question a humanoid is defined by, and the one nothing here could answer.
# A bolted-down arm is stable by assumption; a legged machine is stable only in
# configurations where its centre of mass lies over the ground it is standing
# on, and that changes every time a joint moves. The existing stability rule
# works on a static assembly resting on a floor, so it cannot say whether a
# *pose* stands.


def _convex_hull(points: np.ndarray) -> np.ndarray:
    """Monotone chain hull of 2-D points, counter-clockwise."""

    unique = np.unique(np.round(points, 9), axis=0)
    if len(unique) < 3:
        return unique
    order = np.lexsort((unique[:, 1], unique[:, 0]))
    ordered = unique[order]

    def half(source: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for point in source:
            while len(out) >= 2:
                a, b = out[-2], out[-1]
                # Cross product: drop the middle point on a right turn.
                if (b[0]-a[0])*(point[1]-a[1]) - (b[1]-a[1])*(point[0]-a[0]) > 0:
                    break
                out.pop()
            out.append(point)
        return out

    lower = half(ordered)
    upper = half(ordered[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _distance_inside(point: np.ndarray, hull: np.ndarray) -> float:
    """Signed distance from a point to a convex polygon: + inside, - outside."""

    if len(hull) < 3:
        # A point or a line supports nothing; any centre of mass is outside it.
        if len(hull) == 0:
            return -math.inf
        return -float(np.linalg.norm(point - hull[0]))
    best = math.inf
    inside = True
    for index in range(len(hull)):
        a = hull[index]
        b = hull[(index + 1) % len(hull)]
        edge = b - a
        length = float(np.linalg.norm(edge))
        if length < 1e-12:
            continue
        normal = np.array([edge[1], -edge[0]]) / length  # outward for CCW hull
        signed = float(normal @ (point - a))
        if signed > 0:
            inside = False
        best = min(best, abs(signed))
    return best if inside else -_outside_distance(point, hull)


def _outside_distance(point: np.ndarray, hull: np.ndarray) -> float:
    """Shortest distance from an outside point to the polygon boundary."""

    best = math.inf
    for index in range(len(hull)):
        a = hull[index]
        b = hull[(index + 1) % len(hull)]
        edge = b - a
        length2 = float(edge @ edge)
        if length2 < 1e-18:
            best = min(best, float(np.linalg.norm(point - a)))
            continue
        t = max(0.0, min(1.0, float((point - a) @ edge) / length2))
        best = min(best, float(np.linalg.norm(point - (a + t * edge))))
    return best


@gated("physical_agent.hardware.mechanics.balance")
def balance(
    chain: Chain,
    q: dict[str, float] | None = None,
    *,
    ground_tolerance_m: float = 0.004,
    payload_kg: float = 0.0,
    payload_on: str | None = None,
) -> dict[str, Any]:
    """Is the centre of mass over the ground the machine is standing on?

    Support comes from whichever parts are within ``ground_tolerance_m`` of the
    lowest point in the design — the feet, in a pose where the feet are down.
    The margin is the signed distance from the centre of mass to the edge of
    that polygon, so a negative value is the distance by which the machine is
    already falling over, and the named edge is the one it tips about.

    This is a static criterion. It says a pose can be held, not that a motion
    between two such poses keeps its balance, which needs the momentum terms
    this does not compute.
    """

    assert chain._assembly is not None
    placements = chain.frames(q)
    centres = chain.centres(q)

    total = 0.0
    weighted = np.zeros(3)
    for item in chain.bodies:
        total += item.mass_kg
        weighted += item.mass_kg * centres[item.instance_id]
    if payload_kg and payload_on and payload_on in placements:
        total += payload_kg
        weighted += payload_kg * np.asarray(
            placements[payload_on].position_m, dtype=float
        )
    if total <= 0:
        raise ValueError("an assembly with no mass has no balance")
    centre = weighted / total

    # Lowest point in the design, then everything sitting on it.
    lowest = math.inf
    footprints: dict[str, tuple[np.ndarray, float]] = {}
    for instance in chain._assembly.instances:
        mesh = instance.part.mesh().transformed(placements[instance.instance_id])
        if not mesh.vertices:
            continue
        points, _ = mesh.as_arrays()
        floor = float(points[:, 2].min())
        lowest = min(lowest, floor)
        footprints[instance.instance_id] = (points, floor)

    contact_points: list[np.ndarray] = []
    supporting: list[str] = []
    for name, (points, floor) in footprints.items():
        if floor - lowest > ground_tolerance_m:
            continue
        supporting.append(name)
        near = points[points[:, 2] <= lowest + ground_tolerance_m][:, :2]
        if len(near):
            contact_points.append(near)

    if not contact_points:
        return {
            "balanced": False,
            "reason": "nothing is touching the ground",
            "centre_of_mass_m": [float(v) for v in centre],
            "mass_kg": float(total),
            "supporting": [],
            "fidelity": "estimated",
            "note": (
                "static criterion: says the pose can be held, not that a motion "
                "between poses stays balanced"
            ),
        }

    hull = _convex_hull(np.vstack(contact_points))
    margin = _distance_inside(centre[:2], hull)
    height = float(centre[2] - lowest)
    return {
        "balanced": bool(margin > 0.0),
        "centre_of_mass_m": [float(v) for v in centre],
        "mass_kg": float(total),
        "ground_z_m": float(lowest),
        "centre_height_m": height,
        "support_margin_m": float(margin),
        # How far the machine can be tilted before the centre of mass crosses
        # the edge. Zero height means it cannot tip, so the angle is undefined.
        "tipping_angle_deg": (
            float(math.degrees(math.atan2(margin, height)))
            if margin > 0 and height > 1e-9 else 0.0
        ),
        "supporting": sorted(supporting),
        "support_polygon_m": [[float(v) for v in point] for point in hull],
        "fidelity": "estimated",
        "note": (
            "static criterion: says the pose can be held, not that a motion "
            "between poses stays balanced"
        ),
    }


@gated("physical_agent.hardware.mechanics.pose_balance")
def pose_balance(
    assembly: Assembly,
    q: dict[str, float] | None = None,
    *,
    samples: int = 20_000,
    ground_tolerance_m: float = 0.004,
    payload_kg: float = 0.0,
    payload_on: str | None = None,
) -> dict[str, Any]:
    """Static balance of an assembly at joint coordinates ``q``.

    Bolted-down designs (``free_standing=False``) are reported but not judged:
    ``applicable`` is false and ``passed`` stays true. Free-standing designs
    pass only when the CoM projects inside the support polygon at ``q``.
    """

    if q is None:
        q = {
            mate.child: float(mate.pose)
            for mate in assembly.tree_mates()
            if mate.joint != "fixed"
        }
    chain = build_chain(assembly, samples=samples)
    report = balance(
        chain,
        q,
        ground_tolerance_m=ground_tolerance_m,
        payload_kg=payload_kg,
        payload_on=payload_on,
    )
    applicable = bool(assembly.free_standing)
    report.update(
        {
            "assembly_id": assembly.id,
            "applicable": applicable,
            "passed": True if not applicable else bool(report.get("balanced")),
            "joint_pose": {name: float(value) for name, value in q.items()},
        }
    )
    return report


__all__ = [
    "GRAVITY_M_S2",
    "balance",
    "Body",
    "Chain",
    "Screw",
    "build_chain",
    "gravity_torque",
    "jacobian",
    "manipulability",
    "mass_matrix",
    "payload_torque",
    "point_jacobian",
    "pose_balance",
    "potential_energy_j",
    "reach_radius",
]
