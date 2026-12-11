"""The machine, not the part. Substructured assembly statics and modes.

Every structural solver in Franklin answers questions about one part at a time.
``solve_part_fea`` takes a bracket and a load; ``solve_frame_fea`` takes a frame
and a load; the nonlinear solver takes a part and pushes it past yield. None of
them can be asked the question a machine actually raises, which is what the
*assembly* does — because a machine is not a part and it does not fail like one.

Two specific consequences of that gap:

**Modes belong to assemblies.** A bracket solved on its own has a first mode at
some frequency; bolt it to a plate that is bolted to a frame and the assembly's
first mode is somewhere else entirely, usually much lower, and it is usually a
joint rocking rather than anything bending. The resonant-fatigue coupling in
:mod:`multiphysics` wants assembly frequencies, and until now nothing could
produce them.

**Load paths cross joints.** A part solved with a fixed face assumes the thing
it is bolted to is rigid. It is not. The compliance of the joint and of the
neighbour redistributes the load, and a bracket sized against a rigid ground
assumption is sized against a boundary condition that does not exist.

Craig-Bampton, and why
----------------------
Meshing a whole machine as one solid and solving it is possible and useless:
the model is enormous, it has to be rebuilt whenever any part changes, and the
answer arrives too late to influence anything. Component mode synthesis solves
the problem the way engineering does — one part at a time, then assembled.

Each substructure is reduced to its interface degrees of freedom plus a handful
of fixed-interface normal modes. The interface dofs are kept exactly, so the
joint is represented exactly; the interior is compressed into modes, which is
where the size goes. A part with forty thousand dofs and two bolt patterns
reduces to about fifty, the reduction is computed once, and thereafter the part
can be assembled into anything without being solved again.

The transformation is

    u = [ u_b ]  =  [  I    0  ] [ u_b ]
        [ u_i ]     [ Psi  Phi ] [ q   ]

with ``Psi = -Kii^-1 Kib`` the constraint modes — the static shape the interior
takes when one interface dof is moved — and ``Phi`` the fixed-interface normal
modes. Constraint modes alone give a statically exact reduction; the normal
modes are what make it dynamically accurate, and how many to keep is the one
judgement call, which :func:`reduce_substructure` reports rather than hides.

Joints
------
A joint is a stiffness, not a weld. A bolted joint has a real axial and shear
stiffness that :mod:`contact` can compute, a bearing has a radial stiffness
from its catalogue, and a printed snap fit has whatever it has. Modelling any
of them as rigid raises every assembly frequency and moves the load path, and
it is the single assumption most likely to make an assembly model disagree with
the machine on the bench.

What is not here
----------------
No damping in the reduction — damping is applied afterwards, by
:mod:`vibro_acoustics`, because it is a property of the joints and the material
rather than of the reduction. No geometric stiffening, so a preloaded structure
is not stiffened by its preload. No contact: joints are linear springs, so a
joint that gaps open under load is outside this.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

#: Fixed-interface normal modes kept per substructure by default. Enough to
#: place the assembly's first several modes; too few and the reduction is
#: statically right and dynamically stiff, which is the classic failure of a
#: Guyan reduction and is why Craig-Bampton adds them at all.
DEFAULT_KEPT_MODES = 12

#: A reduced model is only valid up to some frequency. The usual rule is that
#: the kept modes must reach well past the band of interest, and this is the
#: multiple used when reporting that ceiling.
VALIDITY_MARGIN = 1.5

#: Stiffness of a "rigid" joint, as a multiple of the stiffer neighbour's
#: interface stiffness. Genuinely infinite stiffness makes the assembled matrix
#: ill-conditioned; this is stiff enough to be rigid and finite enough to
#: factorise.
RIGID_FACTOR = 1.0e4


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class Interface(BaseModel):
    """A set of nodes another substructure connects to."""

    model_config = ConfigDict(extra="forbid")

    name: str
    #: Node indices in the substructure's own mesh.
    nodes: list[int]

    def dofs(self) -> np.ndarray:
        index = np.asarray(self.nodes, dtype=int)
        return (index[:, None] * 3 + np.arange(3)[None, :]).ravel()


class ReducedSubstructure(BaseModel):
    """One part, compressed to its interfaces plus a few modes."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    name: str
    #: Reduced stiffness and mass, ordered [boundary dofs, modal coordinates].
    stiffness: Any
    mass: Any
    boundary_dofs: int
    kept_modes: int
    #: Interface name to its slice of the boundary block.
    interface_slices: dict[str, list[int]] = Field(default_factory=dict)
    #: Node coordinates of the boundary dofs, for building joints by proximity.
    boundary_points: Any = None
    full_dofs: int = 0
    #: Highest fixed-interface frequency retained. The reduction is credible to
    #: some fraction of this and no further.
    highest_kept_hz: float = 0.0
    warnings: list[str] = Field(default_factory=list)

    @property
    def size(self) -> int:
        return self.boundary_dofs + self.kept_modes


class Joint(BaseModel):
    """A finite stiffness between two substructures' interfaces."""

    model_config = ConfigDict(extra="forbid")

    name: str
    first: str
    first_interface: str
    second: str
    second_interface: str
    #: Translational stiffness per connected node pair, N/m. Three components
    #: so a joint can be stiff axially and soft in shear, which bolted joints
    #: and bearings both are.
    stiffness_n_m: tuple[float, float, float] = (1e9, 1e9, 1e9)
    #: Set to have the stiffness derived from the bolt rather than typed in.
    bolt_diameter_m: float = 0.0
    bolt_count: int = 0
    grip_length_m: float = 0.0

    def resolved_stiffness(self) -> tuple[tuple[float, float, float], str]:
        """Stiffness, and where it came from."""

        if self.bolt_diameter_m > 0 and self.bolt_count > 0:
            # Bolt axial stiffness AE/L, and shear taken as the friction-grip
            # stiffness, which is far softer and is what actually governs a
            # bolted joint's response in shear.
            area = math.pi * self.bolt_diameter_m**2 / 4.0
            grip = self.grip_length_m or self.bolt_diameter_m * 2.0
            axial = 200e9 * area / grip * self.bolt_count
            shear = axial * 0.35
            return (shear, shear, axial), (
                f"{self.bolt_count} x M{self.bolt_diameter_m * 1000:.0f} over a "
                f"{grip * 1000:.1f} mm grip"
            )
        return self.stiffness_n_m, "declared"


class AssemblyResult(BaseModel):
    """What the assembled machine does."""

    model_config = ConfigDict(extra="forbid")

    substructures: list[str] = Field(default_factory=list)
    total_reduced_dofs: int = 0
    total_full_dofs: int = 0
    reduction_ratio: float = 0.0
    frequencies_hz: list[float] = Field(default_factory=list)
    #: Fraction of each mode's strain energy that sits in the joints rather
    #: than in the parts. A mode above about a third is a joint mode, and no
    #: amount of stiffening the parts will move it.
    joint_energy_fraction: list[float] = Field(default_factory=list)
    max_displacement_m: float = 0.0
    #: Load carried by each joint under the static case.
    joint_loads_n: dict[str, float] = Field(default_factory=dict)
    valid_to_hz: float = 0.0
    warnings: list[str] = Field(default_factory=list)
    method: str = "craig_bampton_component_mode_synthesis"
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["not_included"] = [
            "damping, which is applied afterwards and is a property of the "
            "joints rather than of the reduction",
            "geometric stiffening, so a preloaded structure is not stiffened "
            "by its preload",
            "contact: joints are linear springs, so a joint that gaps open "
            "under load is outside this",
            "any mode above the validity ceiling, which the kept modes do not "
            "support and which will be wrong rather than absent",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


@gated("physical_agent.hardware.fea_assembly.assemble_part")
def assemble_part(
    nodes: np.ndarray,
    elements: np.ndarray,
    *,
    modulus_pa: float,
    poisson: float,
    density_kg_m3: float,
):
    """Full stiffness and lumped mass for a tetrahedral part."""

    from scipy.sparse import coo_matrix

    from .fea_nonlinear import _batch_b, _batch_gradients
    from .fea_solid import _elasticity

    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)
    gradients, volume = _batch_gradients(nodes, elements)
    b_matrices = _batch_b(gradients)
    elasticity = _elasticity(modulus_pa, poisson)

    count = len(elements)
    dofs = (elements[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(count, 12)
    data = np.einsum(
        "eki,kl,elj,e->eij", b_matrices, elasticity, b_matrices, volume
    ).ravel()
    rows = np.repeat(dofs, 12, axis=1).ravel()
    columns = np.tile(dofs, (1, 12)).ravel()
    total = 3 * len(nodes)
    stiffness = coo_matrix((data, (rows, columns)), shape=(total, total)).tocsr()

    # Lumped mass: each tet gives a quarter of its mass to each corner. Less
    # accurate than a consistent mass matrix and diagonal, which keeps the
    # eigenproblem cheap and is standard for a reduction of this kind. It
    # under-predicts frequencies slightly, which is the safe direction.
    lumped = np.zeros(len(nodes))
    np.add.at(lumped, elements.ravel(), np.repeat(density_kg_m3 * volume / 4.0, 4))
    mass = np.repeat(lumped, 3)
    return stiffness, mass


def reduce_substructure(
    name: str,
    nodes: np.ndarray,
    elements: np.ndarray,
    interfaces: list[Interface],
    *,
    modulus_pa: float,
    poisson: float,
    density_kg_m3: float,
    kept_modes: int = DEFAULT_KEPT_MODES,
) -> ReducedSubstructure:
    """Craig-Bampton reduction of one part to its interfaces plus modes."""

    from scipy.sparse import csr_matrix, diags, hstack, vstack
    from scipy.sparse.linalg import eigsh, splu

    nodes = np.asarray(nodes, dtype=float)
    stiffness, mass_diagonal = assemble_part(
        nodes,
        elements,
        modulus_pa=modulus_pa,
        poisson=poisson,
        density_kg_m3=density_kg_m3,
    )
    total = stiffness.shape[0]

    boundary = np.unique(np.concatenate([item.dofs() for item in interfaces]))
    interior = np.setdiff1d(np.arange(total), boundary)
    if len(interior) < 6:
        raise ValueError(
            f"{name!r} has {len(interior)} interior degrees of freedom after "
            "its interfaces are removed. There is nothing left to reduce — "
            "either the interfaces cover the whole part, or the mesh is too "
            "coarse to have an inside"
        )

    warnings: list[str] = []
    k_bb = stiffness[boundary][:, boundary]
    k_bi = stiffness[boundary][:, interior]
    k_ii = stiffness[interior][:, interior].tocsc()

    # Constraint modes: the static deflection of the interior when each
    # interface dof is moved by one. This is the part that makes the reduction
    # statically exact, and it is the whole of a Guyan reduction.
    factor = splu(k_ii)
    # Psi = -Kii^-1 Kib, shape (interior, boundary). Kib is the transpose of
    # the Kbi block that is cheap to slice.
    psi = -factor.solve(np.asarray(k_bi.todense()).T)

    # Fixed-interface normal modes.
    m_ii = mass_diagonal[interior]
    available = max(min(kept_modes, len(interior) - 2), 1)
    try:
        values, vectors = eigsh(
            k_ii, k=available, M=diags(m_ii).tocsc(), sigma=0.0, which="LM"
        )
    except Exception as error:
        warnings.append(
            f"the fixed-interface eigenproblem failed ({error}); falling back "
            "to a Guyan reduction, which is statically exact and dynamically "
            "too stiff. Every frequency below will be high"
        )
        values = np.zeros(0)
        vectors = np.zeros((len(interior), 0))

    order = np.argsort(values)
    values = values[order]
    vectors = vectors[:, order]
    kept = vectors.shape[1]
    highest = float(math.sqrt(max(values[-1], 0.0)) / (2 * math.pi)) if kept else 0.0

    # Mass-normalise, so the modal block of the reduced mass is the identity
    # and the modal block of the reduced stiffness is diag(omega^2).
    for column in range(kept):
        scale = math.sqrt(
            float(vectors[:, column] @ (m_ii * vectors[:, column])) or 1.0
        )
        vectors[:, column] /= scale

    # T = [[I, 0], [Psi, Phi]] over the ordering [boundary, interior].
    size = len(boundary) + kept
    transform = np.zeros((total, size))
    transform[boundary, : len(boundary)] = np.eye(len(boundary))
    transform[interior, : len(boundary)] = psi
    if kept:
        transform[interior, len(boundary) :] = vectors

    sparse_transform = csr_matrix(transform)
    reduced_k = np.asarray((sparse_transform.T @ stiffness @ sparse_transform).todense())
    mass_matrix = diags(mass_diagonal).tocsr()
    reduced_m = np.asarray(
        (sparse_transform.T @ mass_matrix @ sparse_transform).todense()
    )

    position = {int(dof): index for index, dof in enumerate(boundary)}
    slices = {
        item.name: [position[int(dof)] for dof in item.dofs() if int(dof) in position]
        for item in interfaces
    }

    if kept < kept_modes:
        warnings.append(
            f"only {kept} fixed-interface modes were retained of {kept_modes} "
            "asked for; the reduction is valid over a narrower band than "
            "intended"
        )

    return ReducedSubstructure(
        name=name,
        stiffness=reduced_k,
        mass=reduced_m,
        boundary_dofs=len(boundary),
        kept_modes=kept,
        interface_slices=slices,
        boundary_points=nodes[boundary // 3],
        full_dofs=total,
        highest_kept_hz=highest,
        warnings=warnings,
    )


@gated("fea_assembly.solve_assembly")
def solve_assembly(
    parts: list[ReducedSubstructure],
    joints: list[Joint],
    *,
    grounded: list[tuple[str, str]] | None = None,
    forces: dict[tuple[str, str], tuple[float, float, float]] | None = None,
    modes: int = 8,
) -> AssemblyResult:
    """Assemble the reduced parts through the joints, then solve.

    ``grounded`` names (substructure, interface) pairs held fixed. ``forces``
    applies a load, split over the nodes of the named interface.
    """

    from scipy.linalg import eigh

    if not parts:
        raise ValueError("an assembly needs at least one substructure")

    offsets: dict[str, int] = {}
    cursor = 0
    for part in parts:
        offsets[part.name] = cursor
        cursor += part.size
    total = cursor

    stiffness = np.zeros((total, total))
    mass = np.zeros((total, total))
    for part in parts:
        start = offsets[part.name]
        stop = start + part.size
        stiffness[start:stop, start:stop] += np.asarray(part.stiffness)
        mass[start:stop, start:stop] += np.asarray(part.mass)

    by_name = {part.name: part for part in parts}
    warnings: list[str] = []
    joint_blocks: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

    for joint in joints:
        for side, interface in (
            (joint.first, joint.first_interface),
            (joint.second, joint.second_interface),
        ):
            if side not in by_name:
                raise ValueError(f"joint {joint.name!r} names unknown part {side!r}")
            if interface not in by_name[side].interface_slices:
                raise ValueError(
                    f"joint {joint.name!r} names interface {interface!r} on "
                    f"{side!r}, which has {sorted(by_name[side].interface_slices)}"
                )

        left = by_name[joint.first]
        right = by_name[joint.second]
        left_dofs = np.asarray(left.interface_slices[joint.first_interface]) + offsets[
            joint.first
        ]
        right_dofs = np.asarray(
            right.interface_slices[joint.second_interface]
        ) + offsets[joint.second]

        pairs = min(len(left_dofs), len(right_dofs))
        if pairs == 0:
            continue
        if len(left_dofs) != len(right_dofs):
            warnings.append(
                f"joint {joint.name!r} connects {len(left_dofs)} dofs to "
                f"{len(right_dofs)}; only the first {pairs} are tied. Two "
                "interfaces meant to mate should have matching node counts, "
                "and this one does not"
            )
        left_dofs = left_dofs[:pairs]
        right_dofs = right_dofs[:pairs]

        rate, source = joint.resolved_stiffness()
        # Each connected pair is a spring per direction, so the pair's total is
        # the declared stiffness divided among the pairs. Otherwise a joint
        # gets stiffer purely by being meshed more finely, which is a mesh
        # dependence hiding in what looks like a physical property.
        share = np.tile(np.asarray(rate, dtype=float), pairs // 3 + 1)[:pairs] / max(
            pairs // 3, 1
        )
        for index in range(pairs):
            a = int(left_dofs[index])
            b = int(right_dofs[index])
            k = float(share[index])
            stiffness[a, a] += k
            stiffness[b, b] += k
            stiffness[a, b] -= k
            stiffness[b, a] -= k
        joint_blocks.append((joint.name, left_dofs, right_dofs, share))

    held: list[int] = []
    for name, interface in grounded or []:
        if name not in by_name:
            raise ValueError(f"cannot ground unknown part {name!r}")
        held.extend(
            index + offsets[name] for index in by_name[name].interface_slices[interface]
        )
    free = np.setdiff1d(np.arange(total), np.asarray(held, dtype=int))
    if len(free) == 0:
        raise ValueError("every degree of freedom is grounded")

    load = np.zeros(total)
    for (name, interface), vector in (forces or {}).items():
        if name not in by_name:
            raise ValueError(f"cannot load unknown part {name!r}")
        indices = np.asarray(by_name[name].interface_slices[interface]) + offsets[name]
        nodes_here = max(len(indices) // 3, 1)
        for axis in range(3):
            load[indices[axis::3]] += vector[axis] / nodes_here

    reduced_k = stiffness[np.ix_(free, free)]
    reduced_m = mass[np.ix_(free, free)]

    displacement = np.zeros(total)
    joint_loads: dict[str, float] = {}
    if np.any(load):
        displacement[free] = np.linalg.solve(reduced_k, load[free])
        for name, left_dofs, right_dofs, share in joint_blocks:
            relative = displacement[left_dofs] - displacement[right_dofs]
            joint_loads[name] = float(np.linalg.norm(share * relative))

    frequencies: list[float] = []
    energy: list[float] = []
    if len(free) > modes:
        values, shapes = eigh(reduced_k, reduced_m, subset_by_index=[0, modes - 1])
        for index in range(shapes.shape[1]):
            omega_squared = max(float(values[index]), 0.0)
            frequencies.append(math.sqrt(omega_squared) / (2 * math.pi))
            full = np.zeros(total)
            full[free] = shapes[:, index]
            strain = 0.5 * float(shapes[:, index] @ reduced_k @ shapes[:, index])
            in_joints = 0.0
            for _name, left_dofs, right_dofs, share in joint_blocks:
                relative = full[left_dofs] - full[right_dofs]
                in_joints += 0.5 * float(np.sum(share * relative**2))
            energy.append(in_joints / strain if strain > 0 else 0.0)

    ceiling = min(
        (part.highest_kept_hz for part in parts if part.highest_kept_hz > 0),
        default=0.0,
    )
    result = AssemblyResult(
        substructures=[part.name for part in parts],
        total_reduced_dofs=total,
        total_full_dofs=sum(part.full_dofs for part in parts),
        reduction_ratio=(
            total / sum(part.full_dofs for part in parts)
            if sum(part.full_dofs for part in parts)
            else 0.0
        ),
        frequencies_hz=frequencies,
        joint_energy_fraction=energy,
        max_displacement_m=float(np.abs(displacement).max()) if np.any(load) else 0.0,
        joint_loads_n=joint_loads,
        valid_to_hz=ceiling / VALIDITY_MARGIN if ceiling else 0.0,
        warnings=warnings,
    )
    for part in parts:
        result.warnings.extend(f"{part.name}: {item}" for item in part.warnings)

    if frequencies and result.valid_to_hz and frequencies[-1] > result.valid_to_hz:
        result.warnings.append(
            f"the highest reported mode is {frequencies[-1]:.0f} Hz and the "
            f"reduction only supports about {result.valid_to_hz:.0f} Hz. Modes "
            "above that ceiling are not missing, they are wrong: keep more "
            "fixed-interface modes per part or read fewer"
        )
    for index, share in enumerate(energy):
        if share > 0.35:
            result.warnings.append(
                f"mode {index + 1} at {frequencies[index]:.0f} Hz keeps "
                f"{share:.0%} of its strain energy in the joints. That is a "
                "joint mode: stiffening the parts will not move it, and the "
                "joint stiffness it depends on is the least trustworthy number "
                "in this model"
            )
    return result


@gated("fea_assembly.verify")
def verify() -> dict[str, Any]:
    """Check the reduction against the model it is a reduction of.

    The right benchmark for component mode synthesis is not a textbook beam
    formula — it is the unreduced model of the same mesh. Craig-Bampton claims
    to reproduce the low modes of the full system from a fraction of the
    degrees of freedom, and that claim is checkable exactly: split a bar in
    two, tie the halves rigidly, and the assembled reduced model must agree
    with a monolithic solve of the identical mesh. Any disagreement is the
    reduction's error and nothing else's, with no meshing or material question
    mixed in.

    A second check confirms the reduction is doing real work, by reporting how
    many degrees of freedom it removed. A "reduction" that keeps everything is
    trivially exact and useless.
    """

    from scipy.linalg import eigh
    from scipy.sparse import diags

    from .fea_solid import voxel_mesh
    from .solids import Solid, Transform

    modulus, poisson, density = 68.9e9, 0.33, 2700.0
    voxel = 0.004
    length = 0.120
    bar = [
        Solid(
            shape="box",
            size_m=(0.016, 0.016, length),
            material="aluminium_6061",
            transform=Transform(position_m=(0.0, 0.0, 0.0)),
        )
    ]
    nodes, elements, _ = voxel_mesh(bar, voxel_m=voxel)
    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)

    # -- the monolithic answer -------------------------------------------- #
    stiffness, mass_diagonal = assemble_part(
        nodes, elements, modulus_pa=modulus, poisson=poisson, density_kg_m3=density
    )
    base = np.flatnonzero(np.isclose(nodes[:, 2], nodes[:, 2].min()))
    fixed = (base[:, None] * 3 + np.arange(3)[None, :]).ravel()
    free = np.setdiff1d(np.arange(stiffness.shape[0]), fixed)
    dense_k = np.asarray(stiffness[np.ix_(free, free)].todense())
    dense_m = np.asarray(diags(mass_diagonal).tocsr()[np.ix_(free, free)].todense())
    values, _ = eigh(dense_k, dense_m, subset_by_index=[0, 5])
    monolithic = [math.sqrt(max(v, 0.0)) / (2 * math.pi) for v in values]

    # -- the same bar, in two pieces, reduced and reassembled -------------- #
    midpoint = nodes[:, 2].min() + length / 2.0
    lower_nodes = np.flatnonzero(nodes[:, 2] <= midpoint + 1e-9)
    upper_nodes = np.flatnonzero(nodes[:, 2] >= midpoint - 1e-9)

    def _slice(keep: np.ndarray):
        keep_set = set(keep.tolist())
        mask = np.array([all(int(n) in keep_set for n in tet) for tet in elements])
        renumber = {int(old): index for index, old in enumerate(keep)}
        sub_elements = np.array(
            [[renumber[int(n)] for n in tet] for tet in elements[mask]], dtype=int
        )
        return nodes[keep], sub_elements, renumber

    lower_points, lower_elements, lower_map = _slice(lower_nodes)
    upper_points, upper_elements, upper_map = _slice(upper_nodes)

    seam_global = np.flatnonzero(np.isclose(nodes[:, 2], midpoint))
    base_global = np.flatnonzero(np.isclose(nodes[:, 2], nodes[:, 2].min()))
    lower_seam = sorted(lower_map[int(n)] for n in seam_global)
    lower_base = sorted(lower_map[int(n)] for n in base_global)
    upper_seam = sorted(upper_map[int(n)] for n in seam_global)

    lower = reduce_substructure(
        "lower", lower_points, lower_elements,
        [Interface(name="seam", nodes=lower_seam),
         Interface(name="root", nodes=lower_base)],
        modulus_pa=modulus, poisson=poisson, density_kg_m3=density, kept_modes=20,
    )
    upper = reduce_substructure(
        "upper", upper_points, upper_elements,
        [Interface(name="seam", nodes=upper_seam)],
        modulus_pa=modulus, poisson=poisson, density_kg_m3=density, kept_modes=20,
    )

    # A stiffness high enough to be a weld, taken from the parts rather than
    # picked: the seam has to be far stiffer than the bar it is joining.
    scale = float(np.abs(np.asarray(lower.stiffness)).max()) * RIGID_FACTOR
    weld = Joint(
        name="seam", first="lower", first_interface="seam",
        second="upper", second_interface="seam",
        stiffness_n_m=(scale, scale, scale),
    )
    assembled = solve_assembly(
        [lower, upper], [weld], grounded=[("lower", "root")], modes=6
    )

    comparison = []
    for index, reference in enumerate(monolithic[: len(assembled.frequencies_hz)]):
        got = assembled.frequencies_hz[index]
        comparison.append(
            {
                "mode": index + 1,
                "monolithic_hz": reference,
                "assembled_hz": got,
                "error": abs(got - reference) / reference if reference > 0 else 0.0,
            }
        )

    # Rigid-body modes come out near zero and their relative error is
    # meaningless, so judge only the modes that are actually elastic.
    elastic = [item for item in comparison if item["monolithic_hz"] > 1.0]
    worst = max((item["error"] for item in elastic), default=1.0)

    payload = {
        "checks": [
            {
                "check": "a bar split in two, reduced, reassembled, welded",
                "modes": comparison,
                "worst_error": worst,
                "passed": worst < 0.03,
                "isolates": (
                    "the reduction and nothing else. Both models use the same "
                    "mesh, material and boundary conditions, so any difference "
                    "is Craig-Bampton's error — no meshing or material "
                    "question is mixed in, which is what makes this the right "
                    "benchmark rather than a beam formula"
                ),
            },
            {
                "check": "the reduction removed degrees of freedom",
                "full_dofs": assembled.total_full_dofs,
                "reduced_dofs": assembled.total_reduced_dofs,
                "ratio": assembled.reduction_ratio,
                "passed": assembled.reduction_ratio < 0.5,
                "isolates": (
                    "whether it is a reduction at all. Keeping everything is "
                    "exact and pointless"
                ),
            },
        ],
        "warnings": assembled.warnings,
    }
    payload["passed"] = all(item["passed"] for item in payload["checks"])
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "DEFAULT_KEPT_MODES",
    "RIGID_FACTOR",
    "VALIDITY_MARGIN",
    "AssemblyResult",
    "Interface",
    "Joint",
    "ReducedSubstructure",
    "assemble_part",
    "reduce_substructure",
    "solve_assembly",
    "verify",
]
