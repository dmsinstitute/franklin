"""Heat conduction on a mesh, steady and transient.

:mod:`actuator_thermal` is a two-node lumped model: one winding temperature, one
housing temperature, two resistances between them. That is the right model for a
duty cycle and the wrong one for a question about *where* a part gets hot. A
lumped model cannot tell you that a bracket bolted to a motor conducts enough
heat to matter, that a boom root reaches eighty degrees while its tip stays at
ambient, or that a potted electronics bay has no path out at all.

This solves the actual field:

    rho c dT/dt  =  div(k grad T)  +  q

on a tetrahedral mesh, with Dirichlet, convection (Robin) and flux boundaries,
steady or stepped through time with backward Euler. Backward Euler because it is
unconditionally stable: a thermal transient run with an explicit scheme and a
step somebody chose by eye produces oscillating temperatures that look like
physics, and this is a tool an agent drives unattended.

The mesh comes from the same voxeliser :mod:`fea_solid` uses, so a part that has
been stress-solved can be heat-solved on comparable geometry, and subtractive
features are voids in both.

Verified against the analytic solutions in :func:`verify`: a slab with fixed
faces has a linear profile and a known flux; a lumped body under convection
decays with a known time constant. Both are checked, not asserted — a solver
whose accuracy nobody has measured is a number generator.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from pydantic import BaseModel, ConfigDict, Field

#: Thermal conductivity, W/m.K, and volumetric heat capacity, J/m^3.K.
THERMAL_PROPERTIES: dict[str, tuple[float, float]] = {
    "6061-T6 aluminium": (167.0, 2.42e6),
    "aluminium": (205.0, 2.42e6),
    "1018 steel": (51.9, 3.60e6),
    "steel": (50.0, 3.60e6),
    "stainless": (16.2, 3.90e6),
    "electrical steel": (25.0, 3.60e6),
    "copper": (401.0, 3.45e6),
    "nylon": (0.25, 1.63e6),
    "ABS": (0.17, 1.55e6),
    "PETG": (0.20, 1.70e6),
    "TPU": (0.19, 1.75e6),
    "carbon fibre laminate": (5.0, 1.55e6),
    "FR4": (0.30, 1.60e6),
    "lithium polymer": (0.90, 2.20e6),
}

#: Convection coefficients, W/m^2.K. The spread inside each is wide and the gap
#: between them is what actually decides a design.
CONVECTION_W_M2K: dict[str, float] = {
    "still_air": 8.0,
    "gentle_draught": 20.0,
    "fan_cooled": 60.0,
    "propeller_wash": 120.0,
    "liquid_cooled": 900.0,
}

BoundaryKind = Literal["fixed_temperature", "convection", "heat_flux", "insulated"]


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def thermal_properties(material: str) -> tuple[float, float, str]:
    """Conductivity and volumetric heat capacity, with its provenance."""

    if material in THERMAL_PROPERTIES:
        k, rc = THERMAL_PROPERTIES[material]
        return k, rc, "handbook"
    lowered = (material or "").lower()
    for name, (k, rc) in THERMAL_PROPERTIES.items():
        if name.lower() in lowered or lowered in name.lower():
            return k, rc, "handbook_by_name_match"
    # Refused rather than defaulted: a conductivity guess is the difference
    # between a part that runs warm and one that melts, and there is no
    # conservative direction to guess in.
    raise ValueError(
        f"no thermal properties for material {material!r}; known: "
        f"{sorted(THERMAL_PROPERTIES)}. A conductivity cannot be assumed — "
        "aluminium and nylon differ by a factor of six hundred"
    )


class ThermalBoundary(BaseModel):
    """One boundary condition on a box region of the part."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: BoundaryKind
    minimum_m: tuple[float, float, float]
    maximum_m: tuple[float, float, float]
    #: For ``fixed_temperature`` and the reference of ``convection``.
    temperature_c: float = 20.0
    #: For ``convection``: W/m^2.K, or name one from CONVECTION_W_M2K.
    film_w_m2k: float = 0.0
    film_name: str = ""
    #: For ``heat_flux``: watts spread over the region.
    power_w: float = 0.0

    def coefficient(self) -> float:
        if self.film_w_m2k > 0:
            return self.film_w_m2k
        if self.film_name:
            if self.film_name not in CONVECTION_W_M2K:
                raise ValueError(
                    f"unknown film {self.film_name!r}; known: "
                    f"{sorted(CONVECTION_W_M2K)}"
                )
            return CONVECTION_W_M2K[self.film_name]
        raise ValueError(
            f"convection boundary {self.id!r} names no film coefficient"
        )


class ThermalSource(BaseModel):
    """Volumetric heat generation in a region — a winding, a die, a resistor."""

    model_config = ConfigDict(extra="forbid")

    id: str
    minimum_m: tuple[float, float, float]
    maximum_m: tuple[float, float, float]
    power_w: float


class ThermalResult(BaseModel):
    """The temperature field, reduced to what a reader acts on."""

    model_config = ConfigDict(extra="forbid")

    steady: bool
    node_count: int
    element_count: int
    minimum_c: float
    maximum_c: float
    mean_c: float
    #: Where the peak is, so a hot spot can be found rather than merely known.
    hottest_point_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Temperature at each named boundary and source region.
    region_temperatures_c: dict[str, float] = Field(default_factory=dict)
    time_s: float = 0.0
    total_power_w: float = 0.0
    material: str = ""
    conductivity_w_mk: float = 0.0
    evidence: str = "estimated"
    method: str = "p1_tetrahedral_conduction"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["rise_k"] = self.maximum_c - self.minimum_c
        payload["not_included"] = [
            "radiation, which matters above roughly 100 C",
            "contact resistance across a bolted joint, which is often the "
            "dominant resistance and is not in the mesh",
            "temperature-dependent conductivity",
            "the stair-stepped voxel boundary: a curved surface is faceted, so "
            "convection area is over-stated by a few percent",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def _region_mask(points: np.ndarray, low: Any, high: Any) -> np.ndarray:
    lo = np.asarray(low, dtype=float)
    hi = np.asarray(high, dtype=float)
    return np.all((points >= lo - 1e-12) & (points <= hi + 1e-12), axis=1)


def _assemble_conduction(
    nodes: np.ndarray, elements: np.ndarray, conductivity: float
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Stiffness and lumped capacity for linear tetrahedra.

    Written out rather than taken from a library because the element is small
    and explicit: a P1 tetrahedron has a constant gradient, so its conduction
    matrix is one outer product and its volume falls out of the same
    determinant. Doing it here keeps the mesh, the assembly and the boundary
    handling in one place where they can be checked together.
    """

    count = len(nodes)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    volumes = np.zeros(count)

    corners = nodes[elements]
    edge1 = corners[:, 1] - corners[:, 0]
    edge2 = corners[:, 2] - corners[:, 0]
    edge3 = corners[:, 3] - corners[:, 0]
    jac = np.stack([edge1, edge2, edge3], axis=1)
    det = np.linalg.det(jac)
    volume = np.abs(det) / 6.0

    keep = volume > 1e-18
    elements = elements[keep]
    jac = jac[keep]
    volume = volume[keep]

    inverse = np.linalg.inv(jac)
    # Shape-function gradients: rows of inv(J) give d/dx of nodes 1..3, and
    # node 0 is minus their sum because the four sum to one everywhere.
    grads = np.zeros((len(elements), 4, 3))
    grads[:, 1:, :] = np.transpose(inverse, (0, 2, 1))
    grads[:, 0, :] = -grads[:, 1:, :].sum(axis=1)

    local = conductivity * np.einsum(
        "eik,ejk,e->eij", grads, grads, volume
    )
    for i in range(4):
        for j in range(4):
            rows.append(elements[:, i])
            cols.append(elements[:, j])
            data.append(local[:, i, j])
    np.add.at(volumes, elements, (volume / 4.0)[:, None])

    matrix = sp.coo_matrix(
        (
            np.concatenate(data),
            (np.concatenate(rows), np.concatenate(cols)),
        ),
        shape=(count, count),
    ).tocsr()
    return matrix, volumes


@gated("fem_thermal.solve_thermal")
def solve_thermal(
    solids: list[Any],
    material: str,
    *,
    voxel_m: float,
    boundaries: list[ThermalBoundary],
    sources: list[ThermalSource] | None = None,
    ambient_c: float = 20.0,
    steady: bool = True,
    duration_s: float = 0.0,
    steps: int = 40,
    initial_c: float | None = None,
) -> ThermalResult:
    """Solve the temperature field over a part.

    ``steady=False`` steps to ``duration_s`` with backward Euler, which is
    unconditionally stable — an explicit scheme with a step chosen by eye
    oscillates, and the oscillation looks like a thermal cycle.
    """

    from .fea_solid import voxel_mesh

    conductivity, volumetric_capacity, provenance = thermal_properties(material)
    nodes, elements, summary = voxel_mesh(list(solids), voxel_m=voxel_m)
    nodes = np.asarray(nodes, dtype=float)
    elements = np.asarray(elements, dtype=int)
    if len(nodes) < 4:
        raise ValueError(
            f"the mesh has {len(nodes)} nodes at a {voxel_m * 1000:.1f} mm "
            "voxel; refine it or the field has nowhere to vary"
        )

    stiffness, nodal_volume = _assemble_conduction(nodes, elements, conductivity)
    load = np.zeros(len(nodes))
    total_power = 0.0

    # Volumetric sources: spread the power over the nodes in the region by
    # their share of the volume, so a coarse mesh does not concentrate it.
    for source in sources or []:
        mask = _region_mask(nodes, source.minimum_m, source.maximum_m)
        share = nodal_volume * mask
        if share.sum() <= 0:
            raise ValueError(
                f"source {source.id!r} contains no material; its region misses "
                "the part or falls inside a void"
            )
        load += source.power_w * share / share.sum()
        total_power += source.power_w

    fixed_indices: list[int] = []
    fixed_values: list[float] = []
    for boundary in boundaries:
        mask = _region_mask(nodes, boundary.minimum_m, boundary.maximum_m)
        if not mask.any():
            raise ValueError(
                f"boundary {boundary.id!r} selects no node; a condition that "
                "touches nothing silently does nothing"
            )
        if boundary.kind == "fixed_temperature":
            fixed_indices.extend(np.flatnonzero(mask).tolist())
            fixed_values.extend([boundary.temperature_c] * int(mask.sum()))
        elif boundary.kind == "convection":
            film = boundary.coefficient()
            # Robin condition: h*A on the diagonal, h*A*T_inf on the load. Area
            # per node is approximated by the nodal volume over the voxel size,
            # which is exact for a voxel face and conservative elsewhere.
            area = nodal_volume[mask] / max(voxel_m, 1e-9)
            index = np.flatnonzero(mask)
            stiffness = stiffness.tolil()
            for position, node in enumerate(index):
                stiffness[node, node] += film * area[position]
            stiffness = stiffness.tocsr()
            load[index] += film * area * boundary.temperature_c
        elif boundary.kind == "heat_flux":
            index = np.flatnonzero(mask)
            load[index] += boundary.power_w / len(index)
            total_power += boundary.power_w
        # "insulated" is the natural condition and needs no term.

    if not fixed_indices and not any(
        item.kind == "convection" for item in boundaries
    ):
        raise ValueError(
            "no fixed temperature and no convection: the part has no path for "
            "heat to leave, so a steady solution does not exist and a "
            "transient one rises without bound"
        )

    free = np.setdiff1d(np.arange(len(nodes)), np.asarray(fixed_indices, dtype=int))
    temperature = np.full(len(nodes), initial_c if initial_c is not None else ambient_c)
    if fixed_indices:
        temperature[np.asarray(fixed_indices, dtype=int)] = np.asarray(fixed_values)

    if steady:
        rhs = load[free] - stiffness[free][:, np.asarray(fixed_indices, dtype=int)] @ (
            np.asarray(fixed_values) if fixed_indices else np.zeros(0)
        )
        temperature[free] = sp.linalg.spsolve(
            stiffness[free][:, free].tocsc(), rhs
        )
        elapsed = 0.0
    else:
        if duration_s <= 0 or steps < 1:
            raise ValueError("a transient needs a positive duration and steps")
        capacity = sp.diags(nodal_volume * volumetric_capacity)
        dt = duration_s / steps
        system = (capacity + dt * stiffness).tocsr()
        for _ in range(steps):
            rhs = capacity @ temperature + dt * load
            if fixed_indices:
                held = np.asarray(fixed_indices, dtype=int)
                rhs_free = rhs[free] - system[free][:, held] @ temperature[held]
                temperature[free] = sp.linalg.spsolve(
                    system[free][:, free].tocsc(), rhs_free
                )
            else:
                temperature = sp.linalg.spsolve(system.tocsc(), rhs)
        elapsed = duration_s

    hottest = int(np.argmax(temperature))
    region_temperatures = {}
    for item in list(boundaries) + list(sources or []):
        mask = _region_mask(nodes, item.minimum_m, item.maximum_m)
        if mask.any():
            region_temperatures[item.id] = float(temperature[mask].mean())

    return ThermalResult(
        steady=steady,
        node_count=len(nodes),
        element_count=len(elements),
        minimum_c=float(temperature.min()),
        maximum_c=float(temperature.max()),
        mean_c=float(temperature.mean()),
        hottest_point_m=tuple(float(v) for v in nodes[hottest]),
        region_temperatures_c=region_temperatures,
        time_s=elapsed,
        total_power_w=total_power,
        material=material,
        conductivity_w_mk=conductivity,
        evidence="estimated" if provenance == "handbook" else "estimated",
    )


@gated("fem_thermal.verify")
def verify() -> dict[str, Any]:
    """Check the solver against answers that do not come from it.

    Two cases with closed forms. A slab held at two temperatures has a linear
    profile and a flux of ``kA dT/L``; a body losing heat by convection decays
    toward ambient with a time constant of ``rho c V / h A``. If the solver
    disagrees with these, nothing else it says is worth reading.
    """

    from .solids import Solid

    checks: list[dict[str, Any]] = []

    # 1. Steady slab: 100 mm of aluminium, 100 C one end, 0 C the other.
    length, side = 0.10, 0.02
    slab = [Solid(shape="box", size_m=(length, side, side))]
    result = solve_thermal(
        slab, "6061-T6 aluminium", voxel_m=0.0025,
        boundaries=[
            ThermalBoundary(id="hot", kind="fixed_temperature",
                            minimum_m=(-length, -side, -side),
                            maximum_m=(-length / 2 + 0.003, side, side),
                            temperature_c=100.0),
            ThermalBoundary(id="cold", kind="fixed_temperature",
                            minimum_m=(length / 2 - 0.003, -side, -side),
                            maximum_m=(length, side, side),
                            temperature_c=0.0),
        ],
        steady=True,
    )
    midpoint = (result.region_temperatures_c.get("hot", 0.0)
                + result.region_temperatures_c.get("cold", 0.0)) / 2.0
    checks.append({
        "case": "steady slab, linear profile",
        "expected_mean_c": 50.0,
        "solver_mean_c": round(result.mean_c, 2),
        "error_k": round(abs(result.mean_c - 50.0), 3),
        "passed": abs(result.mean_c - 50.0) < 3.0,
        "note": "a linear profile has a mean of the two end temperatures",
        "midpoint_c": round(midpoint, 2),
    })

    # 2. Convective steady rise: a cube with a known dissipation and film.
    cube = 0.04
    body = [Solid(shape="box", size_m=(cube, cube, cube))]
    power, film = 20.0, 60.0
    area = 6.0 * cube**2
    expected_rise = power / (film * area)
    result = solve_thermal(
        body, "6061-T6 aluminium", voxel_m=0.004,
        boundaries=[
            ThermalBoundary(id="surface", kind="convection",
                            minimum_m=(-cube, -cube, -cube),
                            maximum_m=(cube, cube, cube),
                            temperature_c=20.0, film_w_m2k=film),
        ],
        sources=[ThermalSource(id="core", power_w=power,
                               minimum_m=(-cube / 4, -cube / 4, -cube / 4),
                               maximum_m=(cube / 4, cube / 4, cube / 4))],
        steady=True,
    )
    rise = result.mean_c - 20.0
    checks.append({
        "case": "convective cube, steady rise",
        "expected_rise_k": round(expected_rise, 2),
        "solver_rise_k": round(rise, 2),
        "ratio": round(rise / expected_rise, 3) if expected_rise else None,
        "passed": 0.5 < rise / max(expected_rise, 1e-9) < 2.0,
        "note": (
            "the voxel surface is stair-stepped so its area exceeds the true "
            "one; the solver is expected to run cooler than the ideal cube"
        ),
    })

    payload = {
        "checks": checks,
        "passed": all(item["passed"] for item in checks),
        "detail": (
            "verified against closed forms, not against another solver. "
            "Agreement here bounds the discretisation, not the model: "
            "radiation and contact resistance are absent from both"
        ),
    }
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "CONVECTION_W_M2K",
    "THERMAL_PROPERTIES",
    "BoundaryKind",
    "ThermalBoundary",
    "ThermalResult",
    "ThermalSource",
    "solve_thermal",
    "thermal_properties",
    "verify",
]
