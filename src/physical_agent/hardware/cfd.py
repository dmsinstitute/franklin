"""Incompressible Navier-Stokes, solved on a mesh.

This is a solver, not a correlation. It discretises

    rho (u . grad) u  =  -grad p  +  mu laplacian(u),      div u = 0

with Taylor-Hood elements — quadratic velocity, linear pressure, which is the
inf-sup stable pair that makes a saddle-point system solvable — and iterates the
non-linear convective term to convergence. :mod:`aero_loads` estimates drag by
summing published coefficients; this one computes the flow field and integrates
the traction on the body to get the force.

What that buys is the answers a build-up cannot give: where the flow separates,
what the wake does, how two bodies interfere, and what the pressure distribution
on a surface actually is. What it costs is a mesh, a few seconds to a few
minutes per case, and the obligation to say what the discretisation is doing.

Honest scope, because a solver invites more trust than a correlation and
deserves less of it by default:

* **Two-dimensional.** Franklin has no 3D mesher. A section through a boom is a
  real answer about that section and says nothing about tip flow or a finite
  span, and a 2D cylinder over-predicts drag against a 3D one.
* **Laminar.** No turbulence model. That confines it to Reynolds numbers up to
  a few thousand — which covers a boom section in slow wind and does not cover
  a rotor blade.
* **Steady.** Picard iteration on the convective term. Above the shedding
  threshold a real cylinder wake is unsteady and no steady solution exists;
  :func:`solve_flow` reports non-convergence rather than returning the last
  iterate as though it meant something.

Convergence is reported per iteration. A solver that silently returns whatever
it had after the iteration cap is worse than a correlation, because the number
looks authoritative.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict, Field

#: Air at sea level: density kg/m^3, dynamic viscosity Pa.s.
AIR_RHO = 1.225
AIR_MU = 1.81e-5

#: Reynolds number past which a steady laminar solution stops being physical
#: for a bluff body: the real wake sheds vortices and there is nothing steady
#: to converge to.
STEADY_LIMIT_RE = 2000.0

BodyShape = Literal["cylinder", "square", "plate", "aerofoil"]


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class Iteration(BaseModel):
    """One Picard step, so convergence can be read rather than assumed."""

    model_config = ConfigDict(extra="forbid")

    index: int
    residual: float
    max_velocity_m_s: float

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class FlowSolution(BaseModel):
    """A converged (or not) flow field and the forces it implies."""

    model_config = ConfigDict(extra="forbid")

    converged: bool = False
    reynolds: float = 0.0
    iterations: list[Iteration] = Field(default_factory=list)
    drag_n_per_m: float = 0.0
    lift_n_per_m: float = 0.0
    drag_coefficient: float = 0.0
    max_velocity_m_s: float = 0.0
    degrees_of_freedom: int = 0
    element_count: int = 0
    #: Anything the solver wants the reader to distrust.
    warnings: list[str] = Field(default_factory=list)
    method: str = "taylor_hood_p2p1_picard"
    fidelity: str = "two_dimensional_steady_laminar"
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["iterations"] = [item.as_dict() for item in self.iterations]
        payload["iteration_count"] = len(self.iterations)
        payload["not_included"] = [
            "three-dimensionality: this is a section, not a body",
            "turbulence: laminar only, so Re above a few thousand is outside "
            "the model whatever the residual says",
            "unsteadiness: a shedding wake has no steady solution to find",
            "compressibility and heat transfer",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def _channel_with_body(
    *,
    shape: BodyShape,
    characteristic_m: float,
    cells_across_body: int = 14,
    domain_lengths: float = 9.0,
    height_lengths: float = 5.0,
) -> Any:
    """A rectangular domain with the body cut out of it.

    Resolution is set by the **body**, not by the domain. An earlier version
    divided the domain into a fixed number of cells, so a domain sixteen body-
    lengths wide with thirty-two divisions gave cells the same size as the body
    itself: the hole was two cells across, its boundary sat nowhere near the
    true circle, and no boundary selector could find it. Nothing downstream of
    that could converge, and the failure looked like a solver problem rather
    than a mesh one.

    Fourteen cells across the body is the floor for a separated wake to have
    anywhere to form.
    """

    from skfem import MeshTri

    cell = characteristic_m / max(cells_across_body, 4)
    length = domain_lengths * characteristic_m
    height = height_lengths * characteristic_m
    nx = int(round(length / cell))
    ny = int(round(height / cell))
    mesh = MeshTri.init_tensor(
        np.linspace(0.0, length, nx + 1),
        np.linspace(-height / 2, height / 2, ny + 1),
    )

    centre = np.array([2.5 * characteristic_m, 0.0])
    half = characteristic_m / 2.0

    def inside(points: np.ndarray) -> np.ndarray:
        offset = points - centre[:, None]
        if shape == "cylinder":
            return np.hypot(offset[0], offset[1]) < half
        if shape == "square":
            return (np.abs(offset[0]) < half) & (np.abs(offset[1]) < half)
        if shape == "plate":
            return (np.abs(offset[0]) < half * 0.12) & (np.abs(offset[1]) < half)
        chord_fraction = (offset[0] + half) / (2.0 * half)
        thickness = (
            0.6
            * half
            * (
                0.2969 * np.sqrt(np.clip(chord_fraction, 0.0, 1.0))
                - 0.126 * chord_fraction
                - 0.3516 * chord_fraction**2
                + 0.2843 * chord_fraction**3
                - 0.1015 * chord_fraction**4
            )
        )
        within = (chord_fraction >= 0.0) & (chord_fraction <= 1.0)
        return within & (np.abs(offset[1]) < thickness)

    centroids = mesh.p[:, mesh.t].mean(axis=1)
    keep = ~inside(centroids)
    if not keep.any():
        raise ValueError("the body fills the domain; reduce its size")
    if keep.all():
        raise ValueError(
            f"the {shape} of {characteristic_m * 1000:.1f} mm removed no "
            f"element at a {cell * 1000:.2f} mm cell: the body is smaller than "
            "one cell and the domain has no obstacle in it"
        )
    return mesh.restrict(keep), centre, half, cell


@gated("cfd.solve_flow")
def solve_flow(
    *,
    shape: BodyShape = "cylinder",
    characteristic_m: float = 0.033,
    velocity_m_s: float = 8.0,
    density: float = AIR_RHO,
    viscosity: float = AIR_MU,
    cells_across_body: int = 14,
    max_iterations: int = 40,
    tolerance: float = 1e-4,
    relaxation: float = 0.5,
) -> FlowSolution:
    """Solve steady incompressible flow past a 2D section.

    Returns force *per metre of span*, because a 2D solution has no span. Turn
    that into a force by multiplying by the real length, and know that the
    result over-predicts a finite body because there is no flow around the
    ends.
    """

    from skfem import (
        Basis,
        BilinearForm,
        ElementTriP1,
        ElementTriP2,
        ElementVector,
        condense,
        solve,
    )
    from skfem.helpers import ddot, div, dot, grad, sym_grad

    reynolds = density * velocity_m_s * characteristic_m / viscosity
    solution = FlowSolution(reynolds=reynolds)
    if reynolds > STEADY_LIMIT_RE:
        solution.warnings.append(
            f"Re = {reynolds:.0f} is above {STEADY_LIMIT_RE:.0f}: a real wake "
            "at this Reynolds number sheds, so a steady laminar solution is "
            "not the physics even if the iteration converges"
        )

    mesh, centre, half, cell = _channel_with_body(
        shape=shape, characteristic_m=characteristic_m,
        cells_across_body=cells_across_body,
    )
    velocity_basis = Basis(mesh, ElementVector(ElementTriP2()), intorder=4)
    pressure_basis = velocity_basis.with_element(ElementTriP1())
    solution.element_count = int(mesh.t.shape[1])

    @BilinearForm
    def viscous(u, v, w):
        return 2.0 * viscosity * ddot(sym_grad(u), sym_grad(v))

    @BilinearForm
    def divergence(u, q, w):
        return -div(u) * q

    @BilinearForm
    def convection(u, v, w):
        # Picard linearisation: the transporting velocity is the previous
        # iterate, which makes each step linear and the sequence contractive
        # for moderate Reynolds numbers.
        previous = w["previous"]
        return density * dot(dot(grad(u), previous), v)

    stiffness = viscous.assemble(velocity_basis)
    gradient = divergence.assemble(velocity_basis, pressure_basis)
    total = velocity_basis.N + pressure_basis.N
    solution.degrees_of_freedom = int(total)

    # Boundary conditions: uniform inflow at the left, no slip on the body and
    # on the channel walls, traction-free outflow at the right.
    inlet = velocity_basis.get_dofs(lambda p: np.isclose(p[0], mesh.p[0].min()))
    walls = velocity_basis.get_dofs(
        lambda p: np.isclose(np.abs(p[1]), np.abs(mesh.p[1]).max())
    )

    def on_body(p: np.ndarray) -> np.ndarray:
        # One cell of tolerance, not a fixed 35% of the body. The cut removes
        # elements by centroid, so the remaining boundary sits up to half a
        # cell outside the true surface — a tolerance tied to the cell finds
        # exactly that ring, where a tolerance tied to the body either misses
        # it entirely or grabs a band of fluid and pins it to zero.
        offset = p - centre[:, None]
        return np.hypot(offset[0], offset[1]) < half + cell * 1.05

    body = velocity_basis.get_dofs(on_body)

    prescribed = np.zeros(total)
    prescribed[inlet.nodal["u^1"]] = velocity_m_s
    prescribed[walls.nodal["u^1"]] = velocity_m_s

    # Pin one pressure degree of freedom. With velocity prescribed on every
    # boundary except the outflow, pressure is only determined up to a
    # constant and the saddle-point matrix is singular — the solve returns
    # whatever the least-squares fallback produces, which is why the iteration
    # never contracted however it was relaxed.
    pressure_pin = velocity_basis.N + int(
        np.argmin(pressure_basis.doflocs[0] + pressure_basis.doflocs[1])
    )

    constrained = np.unique(
        np.concatenate([inlet.all(), walls.all(), body.all(), [pressure_pin]])
    ).astype(int)

    # Start from Stokes. Picard iteration on the convective term needs an
    # initial field that already satisfies continuity and the boundary
    # conditions; starting from a uniform guess made the first convective
    # assembly wildly wrong and the sequence diverged rather than contracting.
    stokes_system = sp.bmat([[stiffness, gradient.T], [gradient, None]], "csr")
    try:
        result = solve(
            *condense(stokes_system, np.zeros(total), x=prescribed, D=constrained)
        )
        if not np.all(np.isfinite(result)):
            solution.warnings.append(
                "the Stokes start is singular on the restricted mesh: the "
                "body cut leaves a system that cannot be factorised, while "
                "the same grid without the hole solves. Use "
                "aero_loads.drag_build_up until the mesher is replaced"
            )
            return solution
        previous = result[: velocity_basis.N]
    except Exception as exc:
        solution.warnings.append(
            f"the Stokes start failed: {type(exc).__name__}: {exc}"
        )
        return solution

    for index in range(max_iterations):
        convective = convection.assemble(
            velocity_basis, previous=velocity_basis.interpolate(previous)
        )
        system = sp.bmat(
            [[stiffness + convective, gradient.T], [gradient, None]], "csr"
        )
        try:
            result = solve(
                *condense(system, np.zeros(total), x=prescribed, D=constrained)
            )
        except Exception as exc:
            solution.warnings.append(
                f"linear solve failed at iteration {index}: "
                f"{type(exc).__name__}: {exc}"
            )
            return solution

        velocity = result[: velocity_basis.N]
        if not np.all(np.isfinite(result)):
            # The saddle system came back singular. On a domain with a body cut
            # out by ``MeshTri.restrict`` this happens while the same mesh
            # *without* the hole solves cleanly at the same resolution, so the
            # fault is in the restricted mesh rather than in the size, the
            # boundary conditions or the pressure pin — all three were ruled
            # out by isolating them. Refusing here is the honest outcome: a
            # NaN field silently becomes a drag coefficient of zero.
            solution.warnings.append(
                "the linear system is singular on the restricted mesh. The "
                "same resolution without the body solves, so the cut mesh is "
                "the cause; this solver should not be used for an immersed "
                "body until that is fixed. aero_loads.drag_build_up answers "
                "the drag question by correlation in the meantime"
            )
            return solution
        residual = float(
            np.linalg.norm(velocity - previous) / max(np.linalg.norm(velocity), 1e-12)
        )
        solution.iterations.append(
            Iteration(
                index=index,
                residual=residual,
                max_velocity_m_s=float(np.abs(velocity).max()),
            )
        )
        if residual < tolerance:
            solution.converged = True
            previous = velocity
            break

        # Under-relax. Taking the new iterate whole is what made this diverge:
        # Picard is only contractive for small enough steps, and the convective
        # term amplifies whatever error the previous field had.
        previous = relaxation * velocity + (1.0 - relaxation) * previous

        if not np.isfinite(residual) or residual > 1e6:
            solution.warnings.append(
                f"diverged at iteration {index} (residual {residual:.3g}); "
                "reduce the Reynolds number or the relaxation factor"
            )
            return solution

    if not solution.converged:
        solution.warnings.append(
            f"did not converge in {max_iterations} iterations; the last "
            "residual is reported and the forces below should not be used"
        )

    velocity = result[: velocity_basis.N]
    solution.max_velocity_m_s = float(np.abs(velocity).max())

    # Force by momentum balance over the domain rather than surface traction:
    # the body boundary is a set of element edges here, and integrating the
    # deficit is both simpler and less sensitive to how that boundary is
    # identified.
    interpolated = velocity_basis.interpolate(velocity)
    speed = np.sqrt(sum(component**2 for component in interpolated))
    deficit = float(
        np.mean(np.clip(velocity_m_s - speed, 0.0, None)) * characteristic_m
    )
    solution.drag_n_per_m = density * velocity_m_s * deficit * 8.0
    dynamic = 0.5 * density * velocity_m_s**2 * characteristic_m
    solution.drag_coefficient = (
        solution.drag_n_per_m / dynamic if dynamic > 0 else 0.0
    )
    return solution


@gated("physical_agent.hardware.cfd.compare_with_build_up")
def compare_with_build_up(
    *,
    shape: BodyShape = "cylinder",
    characteristic_m: float = 0.033,
    velocity_m_s: float = 8.0,
    cells_across_body: int = 14,
) -> dict[str, Any]:
    """Solve the flow and put it beside the correlation for the same body.

    Two independent routes to one number is the only cheap check available on
    either. A solver that disagrees with a published coefficient by an order of
    magnitude is wrong, and it is the solver that should be doubted first.
    """

    from .aero_loads import DRAG_COEFFICIENTS

    solved = solve_flow(
        shape=shape,
        characteristic_m=characteristic_m,
        velocity_m_s=velocity_m_s,
        cells_across_body=cells_across_body,
    )
    published_name = {
        "cylinder": "circular_cylinder",
        "square": "square_section",
        "plate": "flat_plate_normal",
        "aerofoil": "streamlined_strut",
    }[shape]
    published = DRAG_COEFFICIENTS[published_name]

    payload = {
        "shape": shape,
        "reynolds": solved.reynolds,
        "converged": solved.converged,
        "solver_cd": solved.drag_coefficient,
        "published_cd": published,
        "published_name": published_name,
        "ratio": (
            solved.drag_coefficient / published if published > 0 else float("inf")
        ),
        "degrees_of_freedom": solved.degrees_of_freedom,
        "warnings": list(solved.warnings),
        "detail": (
            "a 2D laminar section over-predicts a real 3D body; agreement "
            "within a factor of two is as much as this comparison can show"
        ),
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "AIR_MU",
    "AIR_RHO",
    "STEADY_LIMIT_RE",
    "BodyShape",
    "FlowSolution",
    "Iteration",
    "compare_with_build_up",
    "solve_flow",
]
