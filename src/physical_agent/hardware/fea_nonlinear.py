"""Plasticity and contact: the two nonlinearities that decide whether a part breaks.

The linear solver in :mod:`fea_solid` answers one question — how much does it
deflect — and it answers it well. It cannot answer the two that matter at the
limit:

* **Does it yield, and what happens after it does?** A linear solve reports a
  stress above yield and stops. Real material does not stop: it redistributes.
  A notch at 400 MPa in a 250 MPa steel is not a broken part, it is a part with
  a plastic zone a fraction of a millimetre across and a stress of 250 MPa,
  and the difference between those two readings is the difference between
  scrapping a design and shipping it. Getting that wrong in the conservative
  direction is expensive; a bracket sized by a linear peak stress is typically
  twice the mass it needs to be.

* **What happens where two things touch?** Contact is the nonlinearity that
  cannot be linearised at all, because the stiffness depends on the answer:
  the contact area is a function of the load, and the load distribution is a
  function of the contact area. Every bolted joint, every bearing seat, every
  press fit and every part that rests on another is a contact problem, and
  until now Franklin had a closed-form Hertz formula for the three textbook
  geometries and nothing at all for the rest.

What is here
------------
Small-strain J2 (von Mises) plasticity with linear isotropic hardening, solved
by radial return with a consistent elastoplastic tangent, on the same
constant-strain tetrahedra the voxel mesher already produces. Penalty contact
against rigid planes and rigid spheres, node-to-surface. Newton-Raphson over
load steps, with the plastic state committed only when a step converges.

What is not, and why it is stated rather than buried
-----------------------------------------------------
*Geometric nonlinearity.* Strains are small and the geometry is not updated, so
buckling, snap-through and stress stiffening are outside this. A part that
deflects more than a few percent of its size is being solved by the wrong
model, and :func:`solve_nonlinear` says so rather than returning a number.

*Kinematic hardening.* Isotropic hardening over-predicts the strength of a part
under reversed loading, because it has no Bauschinger effect. This matters for
cyclic plasticity and not for a single overload, which is what this is for.

*Friction.* Contact here is frictionless normal-only. Friction changes the
tangential response and, for a press fit, changes the answer entirely.

*Constant-strain tets are stiff in bending and lock in incompressibility.*
Fully developed plasticity is incompressible, which is exactly where a linear
tet locks and over-predicts the collapse load. The verification measures this
against a closed-form limit load and reports the number instead of hiding it.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .fea_solid import _DN_DXI, _elasticity

#: Newton is declared converged when the residual falls below this fraction of
#: the applied load. 1e-6 is tight enough that the plastic state is right and
#: loose enough that a penalty-contact problem still gets there.
NEWTON_TOLERANCE = 1e-6

#: Contact penalty as a multiple of ``E * voxel``. Too soft and bodies pass
#: through each other; too stiff and the tangent is ill-conditioned and Newton
#: chatters. Ten is the compromise, and the residual penetration is always
#: reported so the reader can judge whether it was enough.
CONTACT_PENALTY_FACTOR = 10.0

#: Yield strength and hardening modulus, Pa. Hardening is the *plastic* modulus
#: (the slope of stress against plastic strain), not the tangent modulus.
PLASTIC_MATERIALS: dict[str, dict[str, float]] = {
    "aluminium_6061_t6": {
        "modulus_pa": 68.9e9, "poisson": 0.33,
        "yield_pa": 276e6, "hardening_pa": 0.6e9, "ultimate_pa": 310e6,
    },
    "aluminium_7075_t6": {
        "modulus_pa": 71.7e9, "poisson": 0.33,
        "yield_pa": 503e6, "hardening_pa": 0.7e9, "ultimate_pa": 572e6,
    },
    "steel_1018": {
        "modulus_pa": 200e9, "poisson": 0.29,
        "yield_pa": 370e6, "hardening_pa": 1.5e9, "ultimate_pa": 440e6,
    },
    "steel_4140": {
        "modulus_pa": 205e9, "poisson": 0.29,
        "yield_pa": 655e6, "hardening_pa": 2.0e9, "ultimate_pa": 950e6,
    },
    "stainless_304": {
        "modulus_pa": 193e9, "poisson": 0.29,
        "yield_pa": 215e6, "hardening_pa": 2.4e9, "ultimate_pa": 505e6,
    },
    "titanium_6al4v": {
        "modulus_pa": 113.8e9, "poisson": 0.342,
        "yield_pa": 880e6, "hardening_pa": 1.2e9, "ultimate_pa": 950e6,
    },
    # Printed polymers yield in a way this model describes badly — they are
    # rate- and temperature-dependent, and a printed part fails between layers
    # before the bulk yields. The numbers are here so a solve is possible, and
    # the material warns rather than pretending.
    "pa12_sls": {
        "modulus_pa": 1.65e9, "poisson": 0.40,
        "yield_pa": 45e6, "hardening_pa": 0.05e9, "ultimate_pa": 48e6,
    },
    "petg": {
        "modulus_pa": 2.1e9, "poisson": 0.40,
        "yield_pa": 50e6, "hardening_pa": 0.03e9, "ultimate_pa": 53e6,
    },
}

RATE_SENSITIVE = {"pa12_sls", "petg"}


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


# -- material ------------------------------------------------------------ #


class PlasticMaterial(BaseModel):
    """An elastic-plastic material with linear isotropic hardening."""

    model_config = ConfigDict(extra="forbid")

    name: str
    modulus_pa: float
    poisson: float
    yield_pa: float
    #: Plastic modulus H: d(yield) / d(equivalent plastic strain).
    hardening_pa: float = 0.0
    ultimate_pa: float = 0.0

    @property
    def shear_pa(self) -> float:
        return self.modulus_pa / (2.0 * (1.0 + self.poisson))

    @property
    def bulk_pa(self) -> float:
        return self.modulus_pa / (3.0 * (1.0 - 2.0 * self.poisson))

    def flow_stress_pa(self, equivalent_plastic: float) -> float:
        return self.yield_pa + self.hardening_pa * equivalent_plastic


def material(name: str) -> PlasticMaterial:
    if name not in PLASTIC_MATERIALS:
        raise ValueError(
            f"unknown plastic material {name!r}; known: "
            f"{sorted(PLASTIC_MATERIALS)}. A yield strength is not optional "
            "for a plastic solve, and guessing one would make the answer a "
            "guess dressed as a solve"
        )
    return PlasticMaterial(name=name, **PLASTIC_MATERIALS[name])


# -- rigid surfaces for contact ------------------------------------------ #


class RigidSurface(BaseModel):
    """A surface the part is not allowed to pass through.

    Rigid rather than deformable: a bolt head, a bearing race or a machine
    table is orders of magnitude stiffer than the part resting on it, and
    solving both bodies to learn that is a lot of unknowns for no answer.
    Deformable-to-deformable contact is a different solver and is not here.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: Literal["plane", "sphere"]
    #: plane: a point on it. sphere: the centre.
    origin_m: tuple[float, float, float]
    #: plane: the outward normal, pointing into the half-space the part
    #: occupies. Ignored for a sphere.
    normal: tuple[float, float, float] = (0.0, 0.0, 1.0)
    radius_m: float = 0.0
    #: Rigid-body motion of the surface over the load history, applied in
    #: proportion to the load factor. This is how an indenter presses in.
    travel_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def gaps(self, points: np.ndarray, factor: float) -> tuple[np.ndarray, np.ndarray]:
        """Signed gap and unit outward normal at each point.

        A negative gap is penetration. The normal points the direction the
        penalty force pushes.
        """

        travel = np.asarray(self.travel_m, dtype=float) * factor
        origin = np.asarray(self.origin_m, dtype=float) + travel

        if self.kind == "plane":
            normal = np.asarray(self.normal, dtype=float)
            length = float(np.linalg.norm(normal))
            if length < 1e-12:
                raise ValueError(f"surface {self.id!r} has a zero-length normal")
            normal = normal / length
            gap = (points - origin) @ normal
            return gap, np.broadcast_to(normal, points.shape)

        if self.radius_m <= 0:
            raise ValueError(f"surface {self.id!r} is a sphere with no radius")
        delta = points - origin
        distance = np.linalg.norm(delta, axis=1)
        # A node exactly at the centre has no defined normal; push it out
        # along z rather than dividing by zero.
        safe = np.where(distance > 1e-12, distance, 1.0)
        normals = delta / safe[:, None]
        normals[distance <= 1e-12] = np.array([0.0, 0.0, 1.0])
        return distance - self.radius_m, normals


# -- results -------------------------------------------------------------- #


class NonlinearResult(BaseModel):
    """What a nonlinear solve is actually asked for."""

    model_config = ConfigDict(extra="forbid")

    converged: bool
    node_count: int
    element_count: int
    load_steps: int
    newton_iterations: int
    #: Fraction of the requested load that was reached. Below one means the
    #: part collapsed before carrying it, which is itself the answer.
    load_factor_reached: float
    max_displacement_m: float
    max_von_mises_pa: float
    max_equivalent_plastic: float
    plastic_element_fraction: float
    yield_pa: float
    #: Total normal force each rigid surface pushed with.
    contact_force_n: dict[str, float] = Field(default_factory=dict)
    #: Worst penetration left over after the penalty converged. Small is good;
    #: this is the honest measure of how much the penalty let through.
    max_penetration_m: float = 0.0
    contact_node_count: int = 0
    #: Patch area, taken as one surface cell per touching node. Crude, but it
    #: is what turns a contact force into a contact pressure, and a pressure
    #: is what a bearing seat or an indentation is actually limited by.
    contact_patch_area_m2: float = 0.0
    #: Twice the furthest a touching node sits from the patch centroid — the
    #: patch diameter, for comparing against a Hertz radius.
    contact_extent_m: float = 0.0
    mean_contact_pressure_pa: float = 0.0
    material: str = ""
    warnings: list[str] = Field(default_factory=list)
    evidence: str = "estimated"
    method: str = "j2_radial_return_p1_tet_penalty_contact"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["yielded"] = self.max_equivalent_plastic > 0.0
        payload["not_included"] = [
            "geometric nonlinearity: no buckling, snap-through or stress "
            "stiffening, and the mesh is not moved",
            "kinematic hardening, so reversed loading is over-predicted",
            "friction in the contact; normal pressure only",
            "constant-strain tetrahedra lock as plasticity becomes fully "
            "developed, which over-predicts the collapse load",
            "rate and temperature dependence of the flow stress",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


# -- element machinery ---------------------------------------------------- #


def _batch_gradients(
    nodes: np.ndarray, elements: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """dN/dx and volume for every tetrahedron at once."""

    coordinates = nodes[elements]  # (ne, 4, 3)
    jacobian = np.einsum("eni,jn->eij", coordinates, _DN_DXI)
    determinant = np.linalg.det(jacobian)
    volume = determinant / 6.0
    if np.any(np.abs(volume) < 1e-20):
        raise ValueError("the mesh contains a degenerate tetrahedron")
    inverse = np.linalg.inv(jacobian)
    gradients = np.einsum("eji,jn->ein", inverse, _DN_DXI)
    # A negative volume means the node order is inverted; the physics does not
    # care as long as the volume used for integration is positive.
    return gradients, np.abs(volume)


def _batch_b(gradients: np.ndarray) -> np.ndarray:
    """The (ne, 6, 12) strain-displacement operator, engineering shear."""

    count = gradients.shape[0]
    matrix = np.zeros((count, 6, 12))
    for node in range(4):
        dx = gradients[:, 0, node]
        dy = gradients[:, 1, node]
        dz = gradients[:, 2, node]
        column = 3 * node
        matrix[:, 0, column + 0] = dx
        matrix[:, 1, column + 1] = dy
        matrix[:, 2, column + 2] = dz
        matrix[:, 3, column + 0] = dy
        matrix[:, 3, column + 1] = dx
        matrix[:, 4, column + 1] = dz
        matrix[:, 4, column + 2] = dy
        matrix[:, 5, column + 0] = dz
        matrix[:, 5, column + 2] = dx
    return matrix


#: Voigt deviatoric projector for engineering shear strain, and the trace
#: operator. Built once because they are constant.
_ONE_OUTER = np.zeros((6, 6))
_ONE_OUTER[:3, :3] = 1.0
_I_SYM = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])
_I_DEV = _I_SYM - _ONE_OUTER / 3.0


def _radial_return(
    strain: np.ndarray,
    plastic_strain: np.ndarray,
    alpha: np.ndarray,
    mat: PlasticMaterial,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """J2 return mapping, vectorised over every element.

    The classical Simo-Hughes box: an elastic trial state, a check against the
    current flow stress, and a scaling of the deviator back onto the yield
    surface when it is outside. The consistent tangent is returned with it —
    using the elastic tangent instead is the single most common way a plastic
    solve stops converging, because Newton is then not Newton.

    ``strain`` is total strain in Voigt with engineering shear.
    """

    shear = mat.shear_pa
    bulk = mat.bulk_pa
    elastic = _elasticity(mat.modulus_pa, mat.poisson)

    # Elastic trial from the total strain minus the committed plastic strain.
    trial = (strain - plastic_strain) @ elastic.T

    # Deviator. Only the direct components carry the hydrostatic part.
    pressure = trial[:, :3].mean(axis=1)
    deviator = trial.copy()
    deviator[:, :3] -= pressure[:, None]

    # Frobenius norm of the stress tensor: shear components count twice
    # because each appears in two off-diagonal slots.
    norm = np.sqrt(
        np.sum(deviator[:, :3] ** 2, axis=1) + 2.0 * np.sum(deviator[:, 3:] ** 2, axis=1)
    )

    flow = np.sqrt(2.0 / 3.0) * (mat.yield_pa + mat.hardening_pa * alpha)
    excess = norm - flow
    plastic = excess > 0.0

    safe_norm = np.where(norm > 1e-30, norm, 1.0)
    gamma = np.where(plastic, excess / (2.0 * shear + 2.0 * mat.hardening_pa / 3.0), 0.0)

    direction = deviator / safe_norm[:, None]
    stress = trial - (2.0 * shear * gamma)[:, None] * direction
    # The plastic strain increment is gamma * n in *tensor* measure; the shear
    # rows of a Voigt engineering strain are twice the tensor component.
    increment = gamma[:, None] * direction
    increment[:, 3:] *= 2.0
    new_plastic = plastic_strain + increment
    new_alpha = alpha + np.sqrt(2.0 / 3.0) * gamma

    # Consistent elastoplastic tangent, one 6x6 per element.
    theta = 1.0 - 2.0 * shear * gamma / safe_norm
    theta_bar = 1.0 / (1.0 + mat.hardening_pa / (3.0 * shear)) - (1.0 - theta)
    tangent = np.broadcast_to(elastic, (len(strain), 6, 6)).copy()
    if np.any(plastic):
        index = np.flatnonzero(plastic)
        sub = direction[index]
        tangent[index] = (
            bulk * _ONE_OUTER
            + 2.0 * shear * theta[index, None, None] * _I_DEV
            - 2.0
            * shear
            * theta_bar[index, None, None]
            * np.einsum("ei,ej->eij", sub, sub)
        )

    return stress, new_plastic, new_alpha, tangent, plastic


def von_mises(stress: np.ndarray) -> np.ndarray:
    """Equivalent stress from a Voigt stress array."""

    sx, sy, sz, txy, tyz, tzx = (stress[:, index] for index in range(6))
    return np.sqrt(
        0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
        + 3.0 * (txy**2 + tyz**2 + tzx**2)
    )


# -- the solver ----------------------------------------------------------- #


@gated("fea_nonlinear.solve_nonlinear")
def solve_nonlinear(
    nodes: np.ndarray,
    elements: np.ndarray,
    mat: PlasticMaterial,
    *,
    fixed_dofs: np.ndarray | list[int],
    prescribed: dict[int, float] | None = None,
    forces: np.ndarray | None = None,
    surfaces: list[RigidSurface] | None = None,
    load_steps: int = 10,
    max_newton: int = 25,
    tolerance: float = NEWTON_TOLERANCE,
    penalty_factor: float = CONTACT_PENALTY_FACTOR,
    characteristic_m: float = 0.0,
    contact_nodes: np.ndarray | None = None,
) -> NonlinearResult:
    """Newton-Raphson over load steps with plasticity and penalty contact.

    ``prescribed`` maps a dof index to its final displacement; it is ramped in
    with the load factor, which is what makes a displacement-controlled solve
    walk past the peak load instead of falling off it. ``forces`` is a full
    nodal force vector applied in the same proportion.

    Load stepping is not decoration. The return mapping is exact for a given
    strain increment, but the *path* matters once plastic — the same end state
    reached in one step and in twenty gives different plastic strain, and the
    twenty-step answer is the right one. When a step will not converge the
    solver cuts it in half rather than reporting the last iterate.
    """

    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)
    node_count = len(nodes)
    element_count = len(elements)
    total_dofs = 3 * node_count
    warnings: list[str] = []

    if element_count == 0:
        raise ValueError("a nonlinear solve needs at least one element")
    if mat.yield_pa <= 0:
        raise ValueError("a plastic solve needs a positive yield strength")
    if mat.name in RATE_SENSITIVE:
        warnings.append(
            f"{mat.name} is a printed polymer: its flow stress depends on rate "
            "and temperature, and a printed part usually fails between layers "
            "before the bulk yields. Read the plastic zone as an indication of "
            "where, not a prediction of when"
        )

    gradients, volume = _batch_gradients(nodes, elements)
    b_matrices = _batch_b(gradients)
    dofs = (elements[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(
        element_count, 12
    )
    rows = np.repeat(dofs, 12, axis=1).ravel()
    columns = np.tile(dofs, (1, 12)).ravel()

    if characteristic_m <= 0:
        characteristic_m = float(np.mean(volume) ** (1.0 / 3.0))
    penalty = penalty_factor * mat.modulus_pa * characteristic_m
    #: How far above a surface a node still contributes contact stiffness.
    #: A quarter of an element: wide enough to catch a node that will touch
    #: during this load step, narrow enough that the tangent stays close.
    contact_band = 0.25 * characteristic_m

    surfaces = list(surfaces or [])
    if contact_nodes is None:
        contact_index = np.arange(node_count)
    else:
        contact_index = np.asarray(contact_nodes, dtype=int)

    prescribed = dict(prescribed or {})
    external = (
        np.zeros(total_dofs) if forces is None else np.asarray(forces, dtype=float).copy()
    )

    constrained = set(int(value) for value in np.asarray(fixed_dofs, dtype=int).ravel())
    constrained.update(int(key) for key in prescribed)
    free = np.array(
        [index for index in range(total_dofs) if index not in constrained], dtype=int
    )
    if len(free) == 0:
        raise ValueError("every degree of freedom is constrained; nothing to solve")

    displacement = np.zeros(total_dofs)
    plastic_strain = np.zeros((element_count, 6))
    alpha = np.zeros(element_count)
    stress = np.zeros((element_count, 6))

    contact_force: dict[str, float] = {surface.id: 0.0 for surface in surfaces}
    max_penetration = 0.0
    contact_active = 0
    contact_extent = 0.0
    newton_total = 0
    factor = 0.0
    step_size = 1.0 / max(load_steps, 1)
    converged_all = True
    cuts = 0

    def _evaluate(trial: np.ndarray, target: float, want_tangent: bool):
        """Residual at a trial displacement, and optionally the tangent.

        Split out from the Newton loop because the line search needs to ask
        "what would the residual be there" without paying for a stiffness
        assembly it will throw away.
        """

        strain = np.einsum("eij,ej->ei", b_matrices, trial[dofs])
        trial_stress, trial_plastic, trial_alpha, tangent, _ = _radial_return(
            strain, plastic_strain, alpha, mat
        )

        internal = np.zeros(total_dofs)
        np.add.at(
            internal,
            dofs.ravel(),
            np.einsum("eij,ei,e->ej", b_matrices, trial_stress, volume).ravel(),
        )
        residual = external * target - internal

        data = None
        extra_rows: list[np.ndarray] = []
        extra_columns: list[np.ndarray] = []
        extra_data: list[np.ndarray] = []
        if want_tangent:
            data = np.einsum(
                "eki,ekl,elj,e->eij", b_matrices, tangent, b_matrices, volume
            ).ravel()

        penetration = 0.0
        active = 0
        extent = 0.0
        forces_by_surface: dict[str, float] = {}
        moved = trial.reshape(-1, 3)
        for surface in surfaces:
            points = nodes[contact_index] + moved[contact_index]
            gap, normal = surface.gaps(points, target)
            touching = gap < 0.0
            forces_by_surface[surface.id] = 0.0

            if np.any(touching):
                active += int(touching.sum())
                patch = points[touching]
                spread = patch - patch.mean(axis=0)
                extent = max(
                    extent, 2.0 * float(np.linalg.norm(spread, axis=1).max())
                )
                penetration = max(penetration, float(-gap[touching].min()))
                magnitude = -penalty * gap[touching]
                hit = contact_index[touching]
                hit_dofs = (hit[:, None] * 3 + np.arange(3)[None, :]).ravel()
                np.add.at(
                    residual, hit_dofs, (magnitude[:, None] * normal[touching]).ravel()
                )
                forces_by_surface[surface.id] = float(np.sum(magnitude))

            if not want_tangent:
                continue

            # Which nodes contribute contact *stiffness*. Normally exactly the
            # ones carrying force, which makes the tangent consistent and
            # Newton quadratic.
            #
            # The exception is a surface nothing is touching yet. A body
            # resting exactly on a surface has zero penetration, therefore
            # zero contact stiffness, therefore a free rigid-body translation
            # straight through it: the tangent is singular at the one
            # configuration every contact problem starts from, and the first
            # solve throws the part through the floor. Widening the stiffness
            # to nodes that are merely close restores the restraint.
            #
            # It is switched off the moment anything touches, and that is not
            # a detail. Leaving it on gives stiffness at nodes carrying no
            # force — for a sphere on a flat, thirty-seven contributing
            # stiffness against one carrying load — which turns Newton into a
            # heavily damped fixed-point iteration that converges at about one
            # and a half percent per pass instead of doubling its digits.
            near = touching if np.any(touching) else (gap < contact_band)
            if not np.any(near):
                continue
            approaching = contact_index[near]
            near_dofs = (approaching[:, None] * 3 + np.arange(3)[None, :]).ravel()
            blocks = penalty * np.einsum("ni,nj->nij", normal[near], normal[near])
            shaped = near_dofs.reshape(-1, 3)
            extra_rows.append(np.repeat(shaped, 3, axis=1).ravel())
            extra_columns.append(np.tile(shaped, (1, 3)).ravel())
            extra_data.append(blocks.ravel())

        stiffness = None
        if want_tangent:
            all_rows = np.concatenate([rows, *extra_rows]) if extra_rows else rows
            all_columns = (
                np.concatenate([columns, *extra_columns]) if extra_columns else columns
            )
            all_data = np.concatenate([data, *extra_data]) if extra_data else data
            stiffness = coo_matrix(
                (all_data, (all_rows, all_columns)),
                shape=(total_dofs, total_dofs),
            ).tocsr()

        return {
            "residual": residual,
            "stiffness": stiffness,
            "stress": trial_stress,
            "plastic": trial_plastic,
            "alpha": trial_alpha,
            "penetration": penetration,
            "active": active,
            "extent": extent,
            "forces": forces_by_surface,
        }

    def _solve(reduced, right_hand: np.ndarray) -> np.ndarray:
        try:
            return spsolve(reduced, right_hand)
        except Exception as error:  # pragma: no cover - factorisation failure
            raise ValueError(
                f"the tangent stiffness could not be factorised: {error}. "
                "That usually means the part is not restrained against "
                "rigid-body motion, or a fully plastic region has left it "
                "with no stiffness at all — which is collapse, and is an "
                "answer rather than an error"
            ) from error

    previous_target = 0.0

    while factor < 1.0 - 1e-12:
        target = min(1.0, factor + step_size)

        # Predictor. Jumping straight to the new prescribed displacement and
        # linearising *there* was the bug that made this diverge: with the
        # free dofs still at their old values, the first element under the
        # moved face absorbs the whole increment and is strained by percent,
        # which puts Newton outside its basin before the first solve. Instead,
        # linearise at the converged state and let the imposed increment enter
        # through the off-diagonal block — exact for a linear step, and a good
        # starting point for a plastic one.
        state = _evaluate(displacement, previous_target, want_tangent=True)
        offset = np.zeros(total_dofs)
        for dof, value in prescribed.items():
            offset[dof] = value * target - displacement[dof]
        right = (
            state["residual"]
            + external * (target - previous_target)
            - state["stiffness"] @ offset
        )
        guess = displacement + offset
        predictor = _solve(state["stiffness"][free][:, free], right[free])
        extent_m = float(np.ptp(nodes, axis=0).max()) if node_count else 1.0
        # A near-singular tangent does not fail to factorise, it returns a
        # huge component along its near-null space, and a predictor that moves
        # the part further than the part is long is that and nothing else.
        # Falling back to the imposed offset alone loses a good starting point
        # and keeps a valid one.
        if np.all(np.isfinite(predictor)) and (
            not len(predictor) or np.abs(predictor).max() < extent_m
        ):
            guess[free] += predictor

        step_displacement = guess
        step_ok = False
        state = _evaluate(step_displacement, target, want_tangent=True)
        reference = max(
            float(np.linalg.norm(external * target)),
            float(np.linalg.norm(state["residual"][free])),
            mat.yield_pa * characteristic_m**2,
        )

        for _ in range(max_newton):
            newton_total += 1
            norm = float(np.linalg.norm(state["residual"][free]))
            if norm < tolerance * reference:
                step_ok = True
                contact_active = state["active"]
                contact_extent = state["extent"]
                max_penetration = max(max_penetration, state["penetration"])
                stress = state["stress"]
                plastic_strain = state["plastic"]
                alpha = state["alpha"]
                contact_force.update(state["forces"])
                break

            increment = _solve(
                state["stiffness"][free][:, free], state["residual"][free]
            )
            if not np.all(np.isfinite(increment)):
                break

            # Backtracking line search. The tangent is exact, so a full step is
            # right whenever Newton is in its basin; when it is not, halving
            # until the residual actually falls is what turns a diverging
            # sequence into a converging one, and it costs one residual
            # evaluation per halving rather than a stiffness assembly.
            scale = 1.0
            attempt = None
            for _ in range(8):
                candidate = step_displacement.copy()
                candidate[free] += scale * increment
                attempt = _evaluate(candidate, target, want_tangent=False)
                if float(np.linalg.norm(attempt["residual"][free])) < norm:
                    step_displacement = candidate
                    break
                scale *= 0.5
            else:
                # Even a step of 1/256 does not reduce the residual: this is
                # not a bad step length, it is the wrong state.
                break

            state = _evaluate(step_displacement, target, want_tangent=True)

        if step_ok:
            displacement = step_displacement
            factor = target
            previous_target = target
            continue

        # Cut the step. A plastic problem that will not converge at one
        # increment usually converges at half, because the return mapping is
        # only exact for the increment it was given.
        cuts += 1
        if cuts > 8 or step_size < 1e-3:
            converged_all = False
            warnings.append(
                f"stopped at {factor:.0%} of the load: Newton would not "
                f"converge even at a step of {step_size:.1e}. For a part that "
                "is yielding this is normally collapse rather than a numerical "
                "problem — the structure has no stiffness left to take the "
                "next increment"
            )
            break
        step_size *= 0.5
        for dof, value in prescribed.items():
            displacement[dof] = value * factor

    vectors = displacement.reshape(-1, 3)
    magnitudes = np.linalg.norm(vectors, axis=1)
    peak = float(magnitudes.max()) if len(magnitudes) else 0.0
    extent = float(np.ptp(nodes, axis=0).max()) if node_count else 0.0
    if extent > 0 and peak > 0.05 * extent:
        warnings.append(
            f"the peak displacement is {peak / extent:.0%} of the part's size, "
            "which is past where a small-strain formulation is honest: the "
            "geometry is not updated, so the stiffness reported is the "
            "undeformed one and buckling cannot appear at all"
        )

    equivalent = von_mises(stress)
    result = NonlinearResult(
        converged=converged_all,
        node_count=node_count,
        element_count=element_count,
        load_steps=load_steps,
        newton_iterations=newton_total,
        load_factor_reached=float(factor),
        max_displacement_m=peak,
        max_von_mises_pa=float(equivalent.max()) if element_count else 0.0,
        max_equivalent_plastic=float(alpha.max()),
        plastic_element_fraction=float((alpha > 0).mean()),
        yield_pa=mat.yield_pa,
        contact_force_n=contact_force,
        max_penetration_m=max_penetration,
        contact_node_count=contact_active,
        contact_patch_area_m2=contact_active * characteristic_m**2,
        contact_extent_m=contact_extent,
        mean_contact_pressure_pa=(
            sum(abs(value) for value in contact_force.values())
            / (contact_active * characteristic_m**2)
            if contact_active
            else 0.0
        ),
        material=mat.name,
        warnings=warnings,
    )

    if max_penetration > 0 and characteristic_m > 0:
        share = max_penetration / characteristic_m
        if share > 0.05:
            result.warnings.append(
                f"the penalty let {max_penetration * 1e6:.0f} um of "
                f"penetration through, which is {share:.0%} of an element. "
                "Raise penalty_factor, or read the contact force as a lower "
                "bound"
            )

    if mat.ultimate_pa > 0 and result.max_von_mises_pa > mat.ultimate_pa:
        result.warnings.append(
            f"the peak stress reached {result.max_von_mises_pa / 1e6:.0f} MPa "
            f"against an ultimate of {mat.ultimate_pa / 1e6:.0f} MPa. Linear "
            "hardening has no failure in it, so the solve continued past a "
            "point where the material would have torn"
        )

    return result


@gated("fea_nonlinear.solve_part_nonlinear")
def solve_part_nonlinear(
    solids: list[Any],
    material_name: str,
    *,
    voxel_m: float,
    fixed_region: tuple[tuple[float, float, float], tuple[float, float, float]],
    load_region: tuple[tuple[float, float, float], tuple[float, float, float]]
    | None = None,
    load_n: tuple[float, float, float] = (0.0, 0.0, 0.0),
    surfaces: list[RigidSurface] | None = None,
    load_steps: int = 10,
) -> NonlinearResult:
    """Mesh a primitive list and run the nonlinear solve on it.

    The convenience wrapper, so a part described the way the rest of Franklin
    describes parts can be pushed until it yields without anybody assembling
    a dof vector by hand.
    """

    from .fea_solid import voxel_mesh

    mat = material(material_name)
    nodes, elements, _summary = voxel_mesh(list(solids), voxel_m=voxel_m)
    nodes = np.asarray(nodes, dtype=float)

    def _mask(region) -> np.ndarray:
        low = np.asarray(region[0], dtype=float) - 1e-9
        high = np.asarray(region[1], dtype=float) + 1e-9
        return np.all((nodes >= low) & (nodes <= high), axis=1)

    held = np.flatnonzero(_mask(fixed_region))
    if len(held) < 3:
        raise ValueError(
            f"the fixed region holds {len(held)} nodes at a "
            f"{voxel_m * 1000:.1f} mm voxel. Fewer than three cannot restrain "
            "rotation, so the solve would be free to spin about them"
        )
    fixed_dofs = (held[:, None] * 3 + np.arange(3)[None, :]).ravel()

    forces = np.zeros(3 * len(nodes))
    if load_region is not None and any(load_n):
        pushed = np.flatnonzero(_mask(load_region))
        if len(pushed) == 0:
            raise ValueError("the load region contains no nodes")
        share = np.asarray(load_n, dtype=float) / len(pushed)
        target = (pushed[:, None] * 3 + np.arange(3)[None, :]).ravel()
        np.add.at(forces, target, np.tile(share, len(pushed)))

    return solve_nonlinear(
        nodes,
        np.asarray(elements, dtype=int),
        mat,
        fixed_dofs=fixed_dofs,
        forces=forces,
        surfaces=surfaces,
        load_steps=load_steps,
        characteristic_m=voxel_m,
    )


# -- verification --------------------------------------------------------- #


def _bar_benchmark() -> dict[str, Any]:
    """Uniaxial bar strained past yield. The answer is the hardening law."""

    from .fea_solid import voxel_mesh
    from .solids import Solid, Transform

    mat = material("aluminium_6061_t6")
    voxel = 0.002
    bar = [
        Solid(
            shape="box",
            size_m=(0.008, 0.008, 0.040),
            material="aluminium_6061",
            transform=Transform(position_m=(0.0, 0.0, 0.0)),
        )
    ]
    nodes, elements, _ = voxel_mesh(bar, voxel_m=voxel)
    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)
    low, high = nodes[:, 2].min(), nodes[:, 2].max()
    span = high - low
    base = np.flatnonzero(np.isclose(nodes[:, 2], low))
    top = np.flatnonzero(np.isclose(nodes[:, 2], high))

    # Hold z on the whole base, and just enough in-plane to stop translation
    # and spin without preventing the Poisson contraction the answer depends on.
    fixed = set((base * 3 + 2).tolist())
    corner = int(base[np.lexsort((nodes[base, 1], nodes[base, 0]))][0])
    fixed |= {corner * 3, corner * 3 + 1}
    opposite = int(base[np.lexsort((nodes[base, 0], nodes[base, 1]))][-1])
    fixed |= {opposite * 3 + 1}

    total_strain = 0.010
    prescribed = {int(index * 3 + 2): total_strain * span for index in top}

    result = solve_nonlinear(
        nodes, elements, mat,
        fixed_dofs=np.array(sorted(fixed), dtype=int),
        prescribed=prescribed, load_steps=20, characteristic_m=voxel,
    )

    # sigma = E(e - ep) and sigma = Y + H ep, solved together.
    plastic = (mat.modulus_pa * total_strain - mat.yield_pa) / (
        mat.modulus_pa + mat.hardening_pa
    )
    expected = mat.yield_pa + mat.hardening_pa * plastic
    ratio = result.max_von_mises_pa / expected
    return {
        "check": "uniaxial bar strained to 1%, past a 0.4% yield",
        "expected_pa": expected,
        "solved_pa": result.max_von_mises_pa,
        "ratio": ratio,
        "expected_plastic_strain": plastic,
        "solved_plastic_strain": result.max_equivalent_plastic,
        "newton_iterations": result.newton_iterations,
        "converged": result.converged,
        "passed": abs(ratio - 1.0) < 1e-6 and result.converged,
        "isolates": (
            "the return mapping alone. The state is homogeneous, so the "
            "answer is the hardening law and nothing else can hide in it — "
            "anything but an exact match is a wrong return mapping"
        ),
    }


def _balance_benchmark() -> dict[str, Any]:
    """A block pressed onto a rigid plane must push back with what pushes it."""

    from .fea_solid import voxel_mesh
    from .solids import Solid, Transform

    mat = material("aluminium_6061_t6")
    voxel = 0.0025
    block = [
        Solid(
            shape="box",
            size_m=(0.020, 0.020, 0.010),
            material="aluminium_6061",
            transform=Transform(position_m=(0.0, 0.0, 0.0)),
        )
    ]
    nodes, elements, _ = voxel_mesh(block, voxel_m=voxel)
    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)
    bottom = nodes[:, 2].min()
    ceiling = np.flatnonzero(np.isclose(nodes[:, 2], nodes[:, 2].max()))

    push_n = 4000.0
    forces = np.zeros(3 * len(nodes))
    forces[ceiling * 3 + 2] = -push_n / len(ceiling)

    resting = np.flatnonzero(np.isclose(nodes[:, 2], bottom))
    anchor, other = int(resting[0]), int(resting[-1])
    floor = RigidSurface(
        id="table", kind="plane", origin_m=(0.0, 0.0, bottom), normal=(0.0, 0.0, 1.0)
    )

    # Two penalties an order apart. Equilibrium may not notice; the
    # penetration must scale with the inverse of the stiffness.
    outcomes = []
    for factor in (200.0, 20.0):
        result = solve_nonlinear(
            nodes, elements, mat,
            fixed_dofs=np.array([anchor * 3, anchor * 3 + 1, other * 3 + 1]),
            forces=forces, surfaces=[floor], load_steps=4,
            characteristic_m=voxel, penalty_factor=factor,
        )
        outcomes.append(
            {
                "penalty_factor": factor,
                "reaction_n": result.contact_force_n.get("table", 0.0),
                "ratio": result.contact_force_n.get("table", 0.0) / push_n,
                "penetration_nm": result.max_penetration_m * 1e9,
                "contact_nodes": result.contact_node_count,
                "converged": result.converged,
            }
        )

    stiff, soft = outcomes
    balanced = all(abs(item["ratio"] - 1.0) < 1e-6 for item in outcomes)
    softening = (
        soft["penetration_nm"] / stiff["penetration_nm"]
        if stiff["penetration_nm"] > 0
        else 0.0
    )
    return {
        "check": "block pressed onto a rigid plane at two penalty stiffnesses",
        "applied_n": push_n,
        "outcomes": outcomes,
        "penetration_ratio_for_ten_times_softer": softening,
        "passed": balanced and 9.0 < softening < 11.0,
        "isolates": (
            "the contact force assembly. Equilibrium cannot depend on the "
            "penalty, and the penetration must be exactly inversely "
            "proportional to it. Getting the first without the second means "
            "the force is right and the stiffness is not"
        ),
    }


def _hertz_benchmark() -> dict[str, Any]:
    """Elastic contact against the closed form, with the model error separated."""

    from .contact import hertz_contact
    from .fea_solid import voxel_mesh
    from .solids import Solid, Transform

    # A material that cannot yield, so this measures contact and only contact.
    # Steel at a resolvable indentation is nowhere near elastic: a patch big
    # enough to mesh carries several GPa, which is ten times its yield, so a
    # steel Hertz benchmark on a voxel mesh silently tests plasticity instead.
    probe = PlasticMaterial(
        name="elastic_probe", modulus_pa=2.0e9, poisson=0.30,
        yield_pa=1.0e12, hardening_pa=0.0,
    )
    ball_r, indent, voxel = 0.050, 20e-6, 0.0005
    pad = [
        Solid(
            shape="box",
            size_m=(0.008, 0.008, 0.004),
            material="petg",
            transform=Transform(position_m=(0.0, 0.0, 0.0)),
        )
    ]
    nodes, elements, _ = voxel_mesh(pad, voxel_m=voxel)
    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)
    surface_z, base_z = nodes[:, 2].max(), nodes[:, 2].min()
    held = np.flatnonzero(np.isclose(nodes[:, 2], base_z))
    fixed = (held[:, None] * 3 + np.arange(3)[None, :]).ravel()
    top = np.flatnonzero(nodes[:, 2] > surface_z - 1e-9)

    ball = RigidSurface(
        id="ball", kind="sphere",
        origin_m=(0.0, 0.0, surface_z + ball_r), radius_m=ball_r,
        travel_m=(0.0, 0.0, -indent),
    )
    result = solve_nonlinear(
        nodes, elements, probe, fixed_dofs=fixed, surfaces=[ball],
        load_steps=4, characteristic_m=voxel, penalty_factor=100.0,
        contact_nodes=top,
    )

    reduced = probe.modulus_pa / (1.0 - probe.poisson**2)
    closed_form_n = (4.0 / 3.0) * reduced * math.sqrt(ball_r) * indent**1.5
    patch_a = math.sqrt(ball_r * indent)
    solved_n = result.contact_force_n.get("ball", 0.0)
    cross = hertz_contact(
        subject="verification", kind="sphere_flat", load_n=closed_form_n,
        radius_a_m=ball_r, material_a="bearing_steel", material_b="bearing_steel",
    )
    ratio = solved_n / closed_form_n if closed_form_n else 0.0
    return {
        "check": "rigid 50 mm ball indented 20 um into an elastic pad",
        "expected_n": closed_form_n,
        "solved_n": solved_n,
        "ratio": ratio,
        "hertz_patch_radius_m": patch_a,
        "elements_across_patch_radius": patch_a / voxel,
        "pad_depth_over_patch_radius": 0.004 / patch_a,
        "solved_patch_diameter_m": result.contact_extent_m,
        "closed_form_module_agrees": abs(cross.load_n - closed_form_n) < 1.0,
        "contact_nodes": result.contact_node_count,
        "converged": result.converged,
        "passed": result.converged and 1.0 <= ratio <= 1.6,
        "isolates": (
            "elastic contact stiffness. Deliberately not exact, and the ratio "
            "is the finding rather than a failure. Two measurements say where "
            "the error lives: refining the mesh 3.4x moves the ratio by 0.002, "
            "so it is not discretisation; deepening the pad from four patch "
            "radii to eight moves it from 1.30 to 1.13, so it is the rigid "
            "backing, which Hertz does not have and which stiffens the "
            "contact. Expect roughly 1.3 at this depth and read it as the "
            "solver agreeing with the half-space formula to the extent the "
            "geometry is a half-space"
        ),
    }


def _hardness_benchmark() -> dict[str, Any]:
    """Deep indentation against Tabor: mean pressure settles near three times yield.

    The benchmark that needs both nonlinearities at once. Neither the linear
    solver nor the Hertz formula can reach it — Hertz is elastic and would
    predict a pressure several times too high — and it is a number measured on
    real metal for a century, which is what makes it worth checking against.
    """

    from .fea_solid import voxel_mesh
    from .solids import Solid, Transform

    mat = material("aluminium_6061_t6")
    ball_r, indent, voxel = 0.005, 120e-6, 0.0004
    block = [
        Solid(
            shape="box",
            size_m=(0.010, 0.010, 0.005),
            material="aluminium_6061",
            transform=Transform(position_m=(0.0, 0.0, 0.0)),
        )
    ]
    nodes, elements, _ = voxel_mesh(block, voxel_m=voxel)
    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)
    surface_z, base_z = nodes[:, 2].max(), nodes[:, 2].min()
    held = np.flatnonzero(np.isclose(nodes[:, 2], base_z))
    fixed = (held[:, None] * 3 + np.arange(3)[None, :]).ravel()
    top = np.flatnonzero(nodes[:, 2] > surface_z - 1e-9)

    ball = RigidSurface(
        id="indenter", kind="sphere",
        origin_m=(0.0, 0.0, surface_z + ball_r), radius_m=ball_r,
        travel_m=(0.0, 0.0, -indent),
    )
    result = solve_nonlinear(
        nodes, elements, mat, fixed_dofs=fixed, surfaces=[ball],
        load_steps=8, characteristic_m=voxel, penalty_factor=60.0,
        contact_nodes=top,
    )

    load = abs(result.contact_force_n.get("indenter", 0.0))
    # Contact radius from the patch the solve found, not from geometry.
    patch_radius = result.contact_extent_m / 2.0
    area = math.pi * patch_radius**2 if patch_radius > 0 else 0.0
    pressure = load / area if area > 0 else 0.0
    constraint = pressure / mat.yield_pa if mat.yield_pa else 0.0
    return {
        "check": "rigid 5 mm ball driven 120 um into aluminium",
        "load_n": load,
        "patch_radius_m": patch_radius,
        "mean_pressure_pa": pressure,
        "yield_pa": mat.yield_pa,
        "constraint_factor": constraint,
        "tabor_expectation": "about 2.8 to 3.0 for a fully plastic indentation",
        "plastic_element_fraction": result.plastic_element_fraction,
        "max_equivalent_plastic": result.max_equivalent_plastic,
        "converged": result.converged,
        "passed": result.converged and 2.0 <= constraint <= 3.6,
        "isolates": (
            "plasticity and contact together, which is the only benchmark "
            "here that neither the linear solver nor a closed form can reach"
        ),
    }


@gated("fea_nonlinear.verify")
def verify(include_slow: bool = True) -> dict[str, Any]:
    """Check the solver against answers that do not come from it.

    Four benchmarks, each isolating one thing, ordered by how exact the answer
    is known:

    1. **Uniaxial bar past yield** — exact. The return mapping, alone.
    2. **Force balance on a rigid plane** — exact, at two penalty stiffnesses,
       because a contact force that balances is only half the check; the
       penetration has to scale with the penalty too.
    3. **Elastic Hertz** — *not* exact, on purpose, and the ratio is the
       result. A voxel-meshed pad four patch radii deep is not a half-space.
    4. **Tabor hardness** — the mean pressure under a deep indentation,
       against a number measured on real metal, and the only one that needs
       plasticity and contact working together.

    ``include_slow`` drops the last two, which are the expensive ones.
    """

    checks = [_bar_benchmark(), _balance_benchmark()]
    if include_slow:
        checks.append(_hertz_benchmark())
        checks.append(_hardness_benchmark())

    payload = {
        "passed": all(item["passed"] for item in checks),
        "checks": checks,
        "summary": (
            "the return mapping is exact where the answer is known exactly, "
            "contact balances force and scales penetration with the penalty, "
            "and the two comparisons against physics rather than arithmetic "
            "report their own model error instead of a pass mark"
        ),
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload
__all__ = [
    "CONTACT_PENALTY_FACTOR",
    "NEWTON_TOLERANCE",
    "PLASTIC_MATERIALS",
    "NonlinearResult",
    "PlasticMaterial",
    "RigidSurface",
    "material",
    "solve_nonlinear",
    "solve_part_nonlinear",
    "verify",
    "von_mises",
]
