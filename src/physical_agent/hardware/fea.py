"""A real finite element solve: 3D frame elements, assembled and solved.

The structural checks Franklin had were closed-form: a cantilever formula, an
Euler buckling load. They carried honest scope notes saying so, and the notes
were the problem — because a legged robot is not a cantilever. Its load path
runs through a *frame*: several members meeting at joints, sharing load,
restraining each other's rotation. A single-beam formula cannot represent that
at all, so the honest note amounted to "this number does not apply to your
design".

This is the actual method. Each structural member becomes a two-node
Euler-Bernoulli frame element with six degrees of freedom per node — three
translations and three rotations. The 12×12 element stiffness matrix is formed
in the member's own axes, rotated into the global frame, and assembled into a
global stiffness matrix. Constraints are applied by partitioning, and ``K u = f``
is solved for the displacements. Member end forces are recovered from the
element matrices, which is where axial force, shear, bending moment and torsion
come from — the quantities a stress check actually needs.

That is a finite element analysis. It is specifically *frame* FEA:

* members are slender and prismatic, so this is right for tubes, extrusions and
  bars and wrong for a thick plate or a cast bracket, where a solid-element
  mesh is the only correct answer;
* it is linear and small-displacement — no buckling interaction, no plasticity,
  no contact, no geometric stiffening;
* joints are rigid or released, but never semi-rigid, and a real bolted joint is
  somewhere in between.

Each of those is stated in every report rather than left for the reader to
discover. What it buys over the closed-form checks is that the load path is
solved rather than assumed, so a member that is carrying more than the designer
expected shows up as carrying more.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

#: Degrees of freedom per node: u, v, w, θx, θy, θz.
DOF_PER_NODE = 6

#: Order of the six restraints in a support declaration.
RESTRAINTS = ("ux", "uy", "uz", "rx", "ry", "rz")


class Node(BaseModel):
    """A point where members meet, or where the structure is held or loaded."""

    model_config = ConfigDict(extra="forbid")

    id: str
    position_m: tuple[float, float, float]


class Section(BaseModel):
    """The cross-section of a member: what resists what.

    ``area`` carries axial load, the two second moments carry bending about each
    local axis, and ``torsion_constant`` carries twist. For a closed tube J is
    the polar second moment; for an open section it is very much smaller, and
    using the polar value there overstates torsional stiffness by orders of
    magnitude — which is why this is a separate field and not derived.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    area_m2: float
    #: Second moment about the local y axis: resists deflection along local z.
    inertia_y_m4: float
    #: Second moment about the local z axis: resists deflection along local y.
    inertia_z_m4: float
    torsion_constant_m4: float
    #: Distance from the neutral axis to the extreme fibre, for bending stress.
    extreme_fibre_y_m: float = 0.0
    extreme_fibre_z_m: float = 0.0

    # Which way round a section sits is decided by the *member's* local frame,
    # not by this section. Local x runs from node A to node B; local z is
    # derived from global Z (or global X for a vertical member) and local y
    # completes the set. For a horizontal member along global X that puts local
    # y along global +Z — so a rectangle's ``height_m`` ends up horizontal
    # unless ``roll_rad`` turns it. Getting this wrong is a factor-of-four error
    # in deflection and it looks entirely plausible, so check a member's
    # ``moment_y_nm`` against ``moment_z_nm`` if a result surprises you.

    @classmethod
    def round_tube(
        cls, section_id: str, outer_diameter_m: float, wall_m: float
    ) -> Section:
        inner = outer_diameter_m - 2.0 * wall_m
        if inner <= 0:
            raise ValueError("wall thickness leaves no bore")
        outer_r, inner_r = outer_diameter_m / 2.0, inner / 2.0
        area = math.pi * (outer_r**2 - inner_r**2)
        second = math.pi / 4.0 * (outer_r**4 - inner_r**4)
        return cls(
            id=section_id,
            area_m2=area,
            inertia_y_m4=second,
            inertia_z_m4=second,
            # A closed circular tube is the one case where J really is polar.
            torsion_constant_m4=2.0 * second,
            extreme_fibre_y_m=outer_r,
            extreme_fibre_z_m=outer_r,
        )

    @classmethod
    def rectangle(cls, section_id: str, width_m: float, height_m: float) -> Section:
        area = width_m * height_m
        long_side, short_side = max(width_m, height_m), min(width_m, height_m)
        ratio = short_side / long_side
        # Roark's approximation for a solid rectangle in torsion. The polar
        # second moment is wrong here by a factor of several.
        beta = 0.333 - 0.21 * ratio * (1.0 - ratio**4 / 12.0)
        return cls(
            id=section_id,
            area_m2=area,
            inertia_y_m4=width_m * height_m**3 / 12.0,
            inertia_z_m4=height_m * width_m**3 / 12.0,
            torsion_constant_m4=beta * long_side * short_side**3,
            extreme_fibre_y_m=height_m / 2.0,
            extreme_fibre_z_m=width_m / 2.0,
        )


class Member(BaseModel):
    """One frame element between two nodes."""

    model_config = ConfigDict(extra="forbid")

    id: str
    node_a: str
    node_b: str
    section: str
    material: str
    #: Rotation of the section about the member axis, radians. A tube does not
    #: care; a rectangle very much does.
    roll_rad: float = 0.0
    #: Moment releases at each end (a pin rather than a rigid joint).
    release_a: bool = False
    release_b: bool = False


class Support(BaseModel):
    """Which degrees of freedom a node is held in."""

    model_config = ConfigDict(extra="forbid")

    node: str
    #: True means restrained. Order is ux, uy, uz, rx, ry, rz.
    fixed: tuple[bool, bool, bool, bool, bool, bool]

    @classmethod
    def encastre(cls, node: str) -> Support:
        return cls(node=node, fixed=(True,) * 6)

    @classmethod
    def pinned(cls, node: str) -> Support:
        return cls(node=node, fixed=(True, True, True, False, False, False))


class NodalLoad(BaseModel):
    """A force and moment applied at a node, in global axes."""

    model_config = ConfigDict(extra="forbid")

    node: str
    force_n: tuple[float, float, float] = (0.0, 0.0, 0.0)
    moment_nm: tuple[float, float, float] = (0.0, 0.0, 0.0)


class MemberResult(BaseModel):
    """What one member ended up carrying."""

    model_config = ConfigDict(extra="forbid")

    member: str
    length_m: float
    axial_n: float
    shear_y_n: float
    shear_z_n: float
    torsion_nm: float
    moment_y_nm: float
    moment_z_nm: float
    axial_stress_pa: float
    bending_stress_pa: float
    von_mises_pa: float
    utilisation: float | None = None
    #: Euler critical load for this member's own length and end conditions.
    euler_critical_n: float | None = None
    buckling_utilisation: float | None = None
    problems: list[str] = Field(default_factory=list)


class FrameResult(BaseModel):
    """The solved structure."""

    model_config = ConfigDict(extra="forbid")

    node_count: int
    member_count: int
    #: Node id -> six displacements, metres and radians.
    displacements: dict[str, list[float]] = Field(default_factory=dict)
    #: Node id -> six reactions, newtons and newton-metres.
    reactions: dict[str, list[float]] = Field(default_factory=dict)
    members: list[MemberResult] = Field(default_factory=list)
    max_displacement_m: float = 0.0
    max_displacement_node: str = ""
    max_utilisation: float | None = None
    max_utilisation_member: str = ""
    passed: bool = True
    problems: list[str] = Field(default_factory=list)


def _element_stiffness(
    length: float,
    modulus: float,
    shear_modulus: float,
    section: Section,
) -> np.ndarray:
    """The 12x12 Euler-Bernoulli frame element stiffness, in local axes."""

    area = section.area_m2
    iy, iz, j = section.inertia_y_m4, section.inertia_z_m4, section.torsion_constant_m4
    k = np.zeros((12, 12))
    ea_l = modulus * area / length
    gj_l = shear_modulus * j / length

    # Axial.
    k[0, 0] = k[6, 6] = ea_l
    k[0, 6] = k[6, 0] = -ea_l
    # Torsion.
    k[3, 3] = k[9, 9] = gj_l
    k[3, 9] = k[9, 3] = -gj_l

    # Bending about local z (displacement in local y).
    a = 12.0 * modulus * iz / length**3
    b = 6.0 * modulus * iz / length**2
    c = 4.0 * modulus * iz / length
    d = 2.0 * modulus * iz / length
    k[1, 1] = k[7, 7] = a
    k[1, 7] = k[7, 1] = -a
    k[1, 5] = k[5, 1] = b
    k[1, 11] = k[11, 1] = b
    k[5, 7] = k[7, 5] = -b
    k[7, 11] = k[11, 7] = -b
    k[5, 5] = k[11, 11] = c
    k[5, 11] = k[11, 5] = d

    # Bending about local y (displacement in local z). The signs on the coupling
    # terms flip: a positive rotation about y moves a point in -z.
    a = 12.0 * modulus * iy / length**3
    b = 6.0 * modulus * iy / length**2
    c = 4.0 * modulus * iy / length
    d = 2.0 * modulus * iy / length
    k[2, 2] = k[8, 8] = a
    k[2, 8] = k[8, 2] = -a
    k[2, 4] = k[4, 2] = -b
    k[2, 10] = k[10, 2] = -b
    k[4, 8] = k[8, 4] = b
    k[8, 10] = k[10, 8] = b
    k[4, 4] = k[10, 10] = c
    k[4, 10] = k[10, 4] = d
    return k


def _transformation(
    start: np.ndarray, end: np.ndarray, roll_rad: float
) -> tuple[np.ndarray, float]:
    """Direction cosines from local to global, and the member's length."""

    delta = end - start
    length = float(np.linalg.norm(delta))
    if length < 1e-12:
        raise ValueError("a member of zero length has no direction")
    x_axis = delta / length

    # A member running along global Z has no projection to build a reference
    # from; use global X instead. Without this the vertical members of every
    # frame produce a singular transformation.
    reference = (
        np.array([1.0, 0.0, 0.0])
        if abs(float(x_axis[2])) > 0.999
        else np.array([0.0, 0.0, 1.0])
    )
    z_axis = np.cross(x_axis, reference)
    z_axis /= np.linalg.norm(z_axis)
    y_axis = np.cross(z_axis, x_axis)

    if abs(roll_rad) > 1e-12:
        cos, sin = math.cos(roll_rad), math.sin(roll_rad)
        y_rotated = cos * y_axis + sin * z_axis
        z_axis = -sin * y_axis + cos * z_axis
        y_axis = y_rotated

    rotation = np.vstack([x_axis, y_axis, z_axis])
    transform = np.zeros((12, 12))
    for block in range(4):
        transform[block * 3 : block * 3 + 3, block * 3 : block * 3 + 3] = rotation
    return transform, length


@gated("fea.solve_frame")
def solve_frame(
    nodes: list[Node] | list[dict[str, Any]],
    members: list[Member] | list[dict[str, Any]],
    sections: list[Section] | list[dict[str, Any]],
    supports: list[Support] | list[dict[str, Any]],
    loads: list[NodalLoad] | list[dict[str, Any]],
    *,
    deflection_limit_ratio: float = 250.0,
    safety_factor: float = 1.5,
) -> dict[str, Any]:
    """Assemble and solve the frame, then recover what each member carries.

    ``deflection_limit_ratio`` is span over deflection — 250 is a common
    serviceability limit for a machine frame. ``safety_factor`` is applied to
    the material's yield when computing utilisation.
    """

    from .catalogue import resolve_material

    node_list = [
        item if isinstance(item, Node) else Node.model_validate(item)
        for item in nodes
    ]
    member_list = [
        item if isinstance(item, Member) else Member.model_validate(item)
        for item in members
    ]
    section_map = {
        (item if isinstance(item, Section) else Section.model_validate(item)).id: (
            item if isinstance(item, Section) else Section.model_validate(item)
        )
        for item in sections
    }
    support_list = [
        item if isinstance(item, Support) else Support.model_validate(item)
        for item in supports
    ]
    load_list = [
        item if isinstance(item, NodalLoad) else NodalLoad.model_validate(item)
        for item in loads
    ]

    if not node_list or not member_list:
        raise ValueError("a frame needs at least one member between two nodes")
    index = {item.id: position for position, item in enumerate(node_list)}
    coordinates = {item.id: np.asarray(item.position_m, dtype=float) for item in node_list}
    size = len(node_list) * DOF_PER_NODE
    stiffness = np.zeros((size, size))

    element_data: list[dict[str, Any]] = []
    for member in member_list:
        for name in (member.node_a, member.node_b):
            if name not in index:
                raise ValueError(f"member {member.id!r} references unknown node {name!r}")
        section = section_map.get(member.section)
        if section is None:
            raise ValueError(
                f"member {member.id!r} references unknown section "
                f"{member.section!r}; known: {sorted(section_map)}"
            )
        entry = resolve_material(member.material)
        if entry is None or entry.youngs_modulus_pa is None:
            raise ValueError(
                f"member {member.id!r} is {member.material!r}, which has no "
                "Young's modulus in the material table. A stiffness cannot be "
                "assembled without one, and inventing a value would make every "
                "number downstream meaningless."
            )
        modulus = entry.youngs_modulus_pa
        poisson = entry.poisson_ratio if entry.poisson_ratio is not None else 0.3
        shear = modulus / (2.0 * (1.0 + poisson))

        transform, length = _transformation(
            coordinates[member.node_a], coordinates[member.node_b], member.roll_rad
        )
        local = _element_stiffness(length, modulus, shear, section)
        # A moment release is a hinge: the element carries no end moment there.
        # Condensing it out properly needs static condensation; zeroing the
        # rotational stiffness is the standard simplification and is stated.
        for released, offset in ((member.release_a, 3), (member.release_b, 9)):
            if released:
                local[offset + 1 : offset + 3, :] = 0.0
                local[:, offset + 1 : offset + 3] = 0.0
        global_k = transform.T @ local @ transform

        dofs = [
            index[member.node_a] * DOF_PER_NODE + n for n in range(DOF_PER_NODE)
        ] + [index[member.node_b] * DOF_PER_NODE + n for n in range(DOF_PER_NODE)]
        stiffness[np.ix_(dofs, dofs)] += global_k
        element_data.append(
            {
                "member": member,
                "section": section,
                "entry": entry,
                "transform": transform,
                "local": local,
                "length": length,
                "dofs": dofs,
            }
        )

    forces = np.zeros(size)
    for load in load_list:
        if load.node not in index:
            raise ValueError(f"load references unknown node {load.node!r}")
        base = index[load.node] * DOF_PER_NODE
        forces[base : base + 3] += np.asarray(load.force_n, dtype=float)
        forces[base + 3 : base + 6] += np.asarray(load.moment_nm, dtype=float)

    restrained: set[int] = set()
    for support in support_list:
        if support.node not in index:
            raise ValueError(f"support references unknown node {support.node!r}")
        base = index[support.node] * DOF_PER_NODE
        for offset, held in enumerate(support.fixed):
            if held:
                restrained.add(base + offset)
    free = np.array(sorted(set(range(size)) - restrained), dtype=int)
    if not restrained:
        raise ValueError(
            "the frame is unrestrained: with no support it accelerates rather "
            "than deflecting, and K is singular"
        )

    displacements = np.zeros(size)
    if len(free):
        reduced = stiffness[np.ix_(free, free)]
        # A near-singular reduced matrix is a mechanism, not a structure, and
        # solving it anyway produces enormous displacements that look like data.
        condition = float(np.linalg.cond(reduced))
        if not math.isfinite(condition) or condition > 1e14:
            raise ValueError(
                "the reduced stiffness matrix is singular: the frame is a "
                "mechanism somewhere, not a structure. Check for a member with "
                "releases at both ends, or a node held in nothing."
            )
        displacements[free] = np.linalg.solve(reduced, forces[free])

    reactions = stiffness @ displacements - forces

    results: list[MemberResult] = []
    for data in element_data:
        member: Member = data["member"]
        section: Section = data["section"]
        entry = data["entry"]
        end_forces = data["local"] @ (data["transform"] @ displacements[data["dofs"]])
        axial = float(end_forces[6])
        shear_y = float(end_forces[7])
        shear_z = float(end_forces[8])
        torsion = float(end_forces[9])
        moment_y = float(max(abs(end_forces[4]), abs(end_forces[10])))
        moment_z = float(max(abs(end_forces[5]), abs(end_forces[11])))

        axial_stress = axial / section.area_m2
        bending = 0.0
        if section.inertia_z_m4 > 0 and section.extreme_fibre_y_m > 0:
            bending += moment_z * section.extreme_fibre_y_m / section.inertia_z_m4
        if section.inertia_y_m4 > 0 and section.extreme_fibre_z_m > 0:
            bending += moment_y * section.extreme_fibre_z_m / section.inertia_y_m4
        normal = abs(axial_stress) + bending
        shear_stress = (
            abs(torsion) * max(section.extreme_fibre_y_m, section.extreme_fibre_z_m)
            / section.torsion_constant_m4
            if section.torsion_constant_m4 > 0
            else 0.0
        )
        von_mises = math.sqrt(normal**2 + 3.0 * shear_stress**2)

        utilisation = None
        problems: list[str] = []
        if entry.yield_strength_pa:
            allowable = entry.yield_strength_pa / safety_factor
            utilisation = von_mises / allowable
            if utilisation > 1.0:
                problems.append(
                    f"{von_mises / 1e6:.1f} MPa against an allowable "
                    f"{allowable / 1e6:.1f} MPa "
                    f"({entry.name} yield / {safety_factor:g})"
                )
        else:
            problems.append(
                f"{entry.name} has no yield strength in the material table, so "
                "the stress cannot be judged — only reported"
            )

        critical = None
        buckling = None
        if axial < 0:
            smallest = min(section.inertia_y_m4, section.inertia_z_m4)
            # Pinned-pinned: the conservative end condition for a frame member
            # whose real restraint is somewhere between pinned and fixed.
            critical = (
                math.pi**2 * entry.youngs_modulus_pa * smallest / data["length"] ** 2
            )
            buckling = abs(axial) * safety_factor / critical
            if buckling > 1.0:
                problems.append(
                    f"compression {abs(axial):.0f} N against an Euler critical "
                    f"{critical:.0f} N at a factor of {safety_factor:g}"
                )

        results.append(
            MemberResult(
                member=member.id,
                length_m=round(data["length"], 6),
                axial_n=round(axial, 3),
                shear_y_n=round(shear_y, 3),
                shear_z_n=round(shear_z, 3),
                torsion_nm=round(torsion, 4),
                moment_y_nm=round(moment_y, 4),
                moment_z_nm=round(moment_z, 4),
                axial_stress_pa=round(axial_stress, 1),
                bending_stress_pa=round(bending, 1),
                von_mises_pa=round(von_mises, 1),
                utilisation=None if utilisation is None else round(utilisation, 4),
                euler_critical_n=None if critical is None else round(critical, 2),
                buckling_utilisation=None if buckling is None else round(buckling, 4),
                problems=problems,
            )
        )

    node_displacements = {
        item.id: [
            float(value)
            for value in displacements[
                index[item.id] * DOF_PER_NODE : index[item.id] * DOF_PER_NODE + 6
            ]
        ]
        for item in node_list
    }
    node_reactions = {
        support.node: [
            float(value)
            for value in reactions[
                index[support.node] * DOF_PER_NODE : index[support.node] * DOF_PER_NODE
                + 6
            ]
        ]
        for support in support_list
    }
    translations = {
        name: float(np.linalg.norm(values[:3]))
        for name, values in node_displacements.items()
    }
    worst_node = max(translations, key=lambda name: translations[name])
    utilised = [item for item in results if item.utilisation is not None]
    worst_member = (
        max(utilised, key=lambda item: item.utilisation or 0.0) if utilised else None
    )

    span = float(
        np.linalg.norm(
            np.max([item.position_m for item in node_list], axis=0)
            - np.min([item.position_m for item in node_list], axis=0)
        )
    )
    deflection_limit = span / deflection_limit_ratio if span > 0 else float("inf")
    problems: list[str] = []
    if translations[worst_node] > deflection_limit:
        problems.append(
            f"node {worst_node} moves {translations[worst_node] * 1000:.2f} mm, "
            f"beyond span/{deflection_limit_ratio:g} = "
            f"{deflection_limit * 1000:.2f} mm"
        )
    problems.extend(
        f"member {item.member}: {problem}"
        for item in results
        for problem in item.problems
    )

    frame = FrameResult(
        node_count=len(node_list),
        member_count=len(member_list),
        displacements=node_displacements,
        reactions=node_reactions,
        members=results,
        max_displacement_m=round(translations[worst_node], 8),
        max_displacement_node=worst_node,
        max_utilisation=(
            None if worst_member is None else worst_member.utilisation
        ),
        max_utilisation_member="" if worst_member is None else worst_member.member,
        passed=not problems,
        problems=problems,
    )

    payload: dict[str, Any] = {
        "schema": "franklin.fea.frame.v1",
        "ok": frame.passed,
        **frame.model_dump(mode="json"),
        "method": (
            "linear 3D Euler-Bernoulli frame elements, 6 DOF per node, direct "
            "stiffness assembly, solved by partitioning"
        ),
        "deflection_limit_ratio": deflection_limit_ratio,
        "deflection_limit_m": deflection_limit,
        "safety_factor": safety_factor,
        "span_m": span,
        "not_included": [
            "solid or shell elements: this is wrong for a thick plate or a "
            "cast bracket, where only a meshed solid is right",
            "geometric non-linearity, so no buckling interaction and no "
            "stress stiffening",
            "plasticity, contact, and joint slip",
            "semi-rigid joints: a real bolted connection is between the rigid "
            "and pinned cases modelled here",
            "distributed and self-weight loads unless applied at nodes",
            "dynamic response, fatigue, and creep",
        ],
        "scope": (
            "solves the load path through a frame rather than assuming it, "
            "which is what the closed-form cantilever and Euler checks could "
            "not do. It remains a linear elastic model of slender members."
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


__all__ = [
    "DOF_PER_NODE",
    "RESTRAINTS",
    "FrameResult",
    "Member",
    "MemberResult",
    "NodalLoad",
    "Node",
    "Section",
    "Support",
    "solve_frame",
]
