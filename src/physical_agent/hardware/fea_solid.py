"""Solid finite elements, for the parts a beam formula cannot describe.

Frame FEA solves a structure of slender members and is the right tool for tubes
and extrusions. A humanoid's hip yoke, knee housing and foot are not slender —
they are chunky machined brackets, and they are the parts carrying the load.
For those, only a volumetric mesh answers the question, because the load path
inside a bracket is three-dimensional and there is no axis to reduce it to.

Two pieces.

**A mesher.** The part is voxelised using the same analytic containment test the
mass integral uses — which means it already understands ``cut`` primitives, so a
bracket's bolt holes and lightening pockets are holes in the mesh rather than
solid material. Every occupied voxel is split into six tetrahedra by Kuhn's
decomposition, which is always valid and never produces a sliver.

The honest limitation, stated in every report: the boundary is stair-stepped.
A voxel mesh resolves the bulk stress field well and *does not* resolve a stress
concentration at a fillet or a bore, where the true surface curves and the mesh
has corners. Peak stress at a hole edge from this mesh is a mesh artefact, not a
result. Use it to find where the load goes and how much material is loafing;
use a conforming mesher when the answer is a fatigue life at a notch.

**A solver.** Linear four-node tetrahedra — the constant-strain tet. Each has
twelve degrees of freedom, its stiffness is ``V·BᵀDB`` exactly (the strain is
constant, so there is nothing to integrate numerically), and the global system
is assembled sparse and solved directly. Constant strain means the element is
stiff in bending and needs refinement to converge; the report says which side of
the true answer it is on, because a solver that is quietly stiff reads as a part
that is quietly strong.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

#: Kuhn's decomposition of a cube into six tetrahedra sharing the 0-7 diagonal.
#: Always valid for any cube and never degenerate, which a five-tet split is not
#: when cubes have to alternate orientation to stay conforming.
KUHN_TETS: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 3, 7),
    (0, 1, 7, 5),
    (0, 5, 7, 4),
    (0, 3, 2, 7),
    (0, 2, 6, 7),
    (0, 6, 4, 7),
)

#: Reference-tet shape-function gradients, dN/dxi. Constant, so this is formed
#: once rather than per element.
_DN_DXI = np.array(
    [
        [-1.0, 1.0, 0.0, 0.0],
        [-1.0, 0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0, 1.0],
    ]
)


class Region(BaseModel):
    """An axis-aligned box selecting nodes to hold or to load."""

    model_config = ConfigDict(extra="forbid")

    id: str
    minimum_m: tuple[float, float, float]
    maximum_m: tuple[float, float, float]

    def contains(self, points: np.ndarray) -> np.ndarray:
        low = np.asarray(self.minimum_m, dtype=float)
        high = np.asarray(self.maximum_m, dtype=float)
        return np.all((points >= low - 1e-12) & (points <= high + 1e-12), axis=1)


class SolidLoad(BaseModel):
    """A force spread over the nodes of a region, in global axes."""

    model_config = ConfigDict(extra="forbid")

    region: str
    force_n: tuple[float, float, float]


class SolidMesh(BaseModel):
    """A tetrahedral mesh, and how faithful it is to the part it came from."""

    model_config = ConfigDict(extra="forbid")

    node_count: int
    element_count: int
    voxel_m: float
    #: Volume of the mesh against the volume of the geometry it approximates.
    mesh_volume_m3: float
    geometry_volume_m3: float
    volume_error_fraction: float
    bounds_m: list[list[float]] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["boundary"] = "stair-stepped: voxel faces, not the true surface"
        return payload


def voxel_mesh(
    solids: list[Any],
    *,
    voxel_m: float,
    max_elements: int = 240_000,
    return_grid: bool = False,
) -> (
    tuple[np.ndarray, np.ndarray, SolidMesh]
    | tuple[np.ndarray, np.ndarray, SolidMesh, dict[str, Any]]
):
    """Voxelise a constructive primitive list and split it into tetrahedra.

    Occupancy comes from the same analytic containment used to weigh the part,
    so subtractive primitives are voids here too: a bracket's bolt holes are
    holes in the mesh, not solid material with a hole drawn on it.

    When ``return_grid`` is True, also return the occupancy mask and voxel
    indexing used by stress-driven topology thinning.
    """

    from .massprops import _sample_box, _union_mask

    if voxel_m <= 0:
        raise ValueError("voxel size must be positive")
    low, high = _sample_box(solids)
    span = high - low
    counts = np.maximum(np.ceil(span / voxel_m).astype(int), 1)
    estimated = int(np.prod(counts)) * len(KUHN_TETS)
    if estimated > max_elements:
        raise ValueError(
            f"a {voxel_m * 1000:.2f} mm voxel over this part gives about "
            f"{estimated:,} elements, past the {max_elements:,} limit. Coarsen "
            "the voxel, or mesh one part rather than an assembly — a solve "
            "that does not fit in memory is not a result."
        )

    # Cell centres decide occupancy; corners become nodes.
    centres = [
        low[axis] + (np.arange(counts[axis]) + 0.5) * voxel_m for axis in range(3)
    ]
    grid = np.stack(np.meshgrid(*centres, indexing="ij"), axis=-1).reshape(-1, 3)
    occupied = _union_mask(solids, grid).reshape(counts)
    filled = int(occupied.sum())
    if filled == 0:
        raise ValueError(
            "no voxel centre landed inside the geometry; the voxel is coarser "
            "than the part"
        )

    # Only corners of occupied cells become nodes, so the numbering is dense.
    node_index: dict[tuple[int, int, int], int] = {}
    nodes: list[np.ndarray] = []

    def node_at(i: int, j: int, k: int) -> int:
        key = (i, j, k)
        found = node_index.get(key)
        if found is None:
            found = len(nodes)
            node_index[key] = found
            nodes.append(low + np.array([i, j, k], dtype=float) * voxel_m)
        return found

    elements: list[tuple[int, int, int, int]] = []
    filled_ijk = np.argwhere(occupied)
    for i, j, k in filled_ijk:
        corners = [
            node_at(i + (index & 1), j + ((index >> 1) & 1), k + ((index >> 2) & 1))
            for index in range(8)
        ]
        for tet in KUHN_TETS:
            elements.append(tuple(corners[index] for index in tet))

    node_array = np.asarray(nodes, dtype=float)
    element_array = np.asarray(elements, dtype=int)
    mesh_volume = filled * voxel_m**3

    from .massprops import union_volume_m3

    geometry_volume = union_volume_m3(solids, samples=60_000)
    summary = SolidMesh(
        node_count=len(node_array),
        element_count=len(element_array),
        voxel_m=voxel_m,
        mesh_volume_m3=mesh_volume,
        geometry_volume_m3=geometry_volume,
        volume_error_fraction=(
            (mesh_volume - geometry_volume) / geometry_volume
            if geometry_volume > 0
            else 0.0
        ),
        bounds_m=[[float(v) for v in low], [float(v) for v in high]],
    )
    if not return_grid:
        return node_array, element_array, summary
    return node_array, element_array, summary, {
        "occupied": occupied.astype(bool),
        "origin_m": [float(v) for v in low],
        "voxel_m": float(voxel_m),
        "counts": [int(c) for c in counts],
        "filled_ijk": filled_ijk.astype(int),
    }


def _elasticity(modulus: float, poisson: float) -> np.ndarray:
    """Isotropic 6x6 stress-strain matrix in Voigt notation."""

    lam = modulus * poisson / ((1.0 + poisson) * (1.0 - 2.0 * poisson))
    mu = modulus / (2.0 * (1.0 + poisson))
    matrix = np.zeros((6, 6))
    matrix[:3, :3] = lam
    matrix[0, 0] = matrix[1, 1] = matrix[2, 2] = lam + 2.0 * mu
    matrix[3, 3] = matrix[4, 4] = matrix[5, 5] = mu
    return matrix


def _tet_gradients(coordinates: np.ndarray) -> tuple[np.ndarray, float]:
    """dN/dx (3x4) and the signed volume of one tetrahedron."""

    jacobian = coordinates.T @ _DN_DXI.T
    determinant = float(np.linalg.det(jacobian))
    volume = determinant / 6.0
    if abs(volume) < 1e-18:
        raise ValueError("a degenerate tetrahedron has no volume")
    return np.linalg.inv(jacobian).T @ _DN_DXI, volume


def _strain_displacement(gradients: np.ndarray) -> np.ndarray:
    """The 6x12 B matrix. Constant over a linear tet, hence constant strain."""

    matrix = np.zeros((6, 12))
    for node in range(4):
        dx, dy, dz = gradients[:, node]
        column = 3 * node
        matrix[0, column + 0] = dx
        matrix[1, column + 1] = dy
        matrix[2, column + 2] = dz
        matrix[3, column + 0] = dy
        matrix[3, column + 1] = dx
        matrix[4, column + 1] = dz
        matrix[4, column + 2] = dy
        matrix[5, column + 0] = dz
        matrix[5, column + 2] = dx
    return matrix


@gated("fea_solid.solve_solid")
def solve_solid(
    solids: list[Any],
    material: str,
    *,
    voxel_m: float,
    fixed: list[Region] | list[dict[str, Any]],
    loads: list[SolidLoad] | list[dict[str, Any]],
    regions: list[Region] | list[dict[str, Any]] | None = None,
    safety_factor: float = 1.5,
    max_elements: int = 240_000,
    return_field: bool = False,
) -> dict[str, Any]:
    """Mesh a part and solve it. Returns the stress field's summary statistics.

    ``fixed`` regions have every node held in all three directions. ``loads``
    spread a total force evenly over the nodes of a named region — which is a
    pressure patch, not a point load, because a point load on a linear tet mesh
    produces an infinite stress at that node and nothing else.

    When ``return_field`` is True, the report also carries per-element von Mises
    and the voxel occupancy grid used for topology thinning. That field is
    estimated and stair-stepped — never a conforming stress concentration.
    """

    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    from .catalogue import resolve_material

    entry = resolve_material(material)
    if entry is None or entry.youngs_modulus_pa is None:
        raise ValueError(
            f"{material!r} has no Young's modulus in the material table; a "
            "stiffness cannot be assembled without one"
        )
    poisson = entry.poisson_ratio if entry.poisson_ratio is not None else 0.3
    elasticity = _elasticity(entry.youngs_modulus_pa, poisson)

    mesh_result = voxel_mesh(
        solids,
        voxel_m=voxel_m,
        max_elements=max_elements,
        return_grid=return_field,
    )
    if return_field:
        nodes, elements, summary, occupancy = mesh_result  # type: ignore[misc]
    else:
        nodes, elements, summary = mesh_result  # type: ignore[misc]
        occupancy = None
    size = len(nodes) * 3

    named: dict[str, Region] = {}
    for item in list(regions or []) + list(fixed):
        region = item if isinstance(item, Region) else Region.model_validate(item)
        named[region.id] = region
    fixed_regions = [
        item if isinstance(item, Region) else Region.model_validate(item)
        for item in fixed
    ]

    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    gradients_cache: list[tuple[np.ndarray, float]] = []
    for element in elements:
        coordinates = nodes[list(element)]
        gradients, volume = _tet_gradients(coordinates)
        strain = _strain_displacement(gradients)
        stiffness = abs(volume) * strain.T @ elasticity @ strain
        gradients_cache.append((strain, abs(volume)))
        dofs = np.array(
            [3 * node + axis for node in element for axis in range(3)], dtype=int
        )
        rows.extend(np.repeat(dofs, 12).tolist())
        columns.extend(np.tile(dofs, 12).tolist())
        values.extend(stiffness.reshape(-1).tolist())

    global_k = coo_matrix((values, (rows, columns)), shape=(size, size)).tocsr()

    forces = np.zeros(size)
    applied: list[dict[str, Any]] = []
    for item in loads:
        load = item if isinstance(item, SolidLoad) else SolidLoad.model_validate(item)
        region = named.get(load.region)
        if region is None:
            raise ValueError(
                f"load references unknown region {load.region!r}; known: "
                f"{sorted(named)}"
            )
        mask = region.contains(nodes)
        count = int(mask.sum())
        if count == 0:
            raise ValueError(
                f"region {load.region!r} contains no mesh node. It may be "
                "smaller than one voxel, or outside the part."
            )
        share = np.asarray(load.force_n, dtype=float) / count
        indices = np.flatnonzero(mask)
        for node in indices:
            forces[3 * node : 3 * node + 3] += share
        applied.append(
            {"region": load.region, "node_count": count, "force_n": list(load.force_n)}
        )

    held: set[int] = set()
    for region in fixed_regions:
        indices = np.flatnonzero(region.contains(nodes))
        if indices.size == 0:
            raise ValueError(
                f"fixed region {region.id!r} contains no mesh node, so nothing "
                "is actually held"
            )
        for node in indices:
            held.update({3 * node, 3 * node + 1, 3 * node + 2})
    if not held:
        raise ValueError("an unrestrained solid accelerates rather than deflecting")

    free = np.array(sorted(set(range(size)) - held), dtype=int)
    displacements = np.zeros(size)
    if free.size:
        displacements[free] = spsolve(
            global_k[free][:, free].tocsc(), forces[free]
        )

    von_mises = np.zeros(len(elements))
    principal = np.zeros(len(elements))
    for index, element in enumerate(elements):
        strain_matrix, _volume = gradients_cache[index]
        dofs = np.array(
            [3 * node + axis for node in element for axis in range(3)], dtype=int
        )
        stress = elasticity @ (strain_matrix @ displacements[dofs])
        sx, sy, sz, txy, tyz, tzx = stress
        von_mises[index] = np.sqrt(
            0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
            + 3.0 * (txy**2 + tyz**2 + tzx**2)
        )
        principal[index] = max(sx, sy, sz)

    magnitudes = np.linalg.norm(displacements.reshape(-1, 3), axis=1)
    worst = int(np.argmax(von_mises)) if von_mises.size else 0
    allowable = (
        entry.yield_strength_pa / safety_factor if entry.yield_strength_pa else None
    )
    utilisation = (
        float(von_mises.max() / allowable) if allowable and von_mises.size else None
    )

    problems: list[str] = []
    if utilisation is not None and utilisation > 1.0:
        problems.append(
            f"peak von Mises {von_mises.max() / 1e6:.1f} MPa against an "
            f"allowable {allowable / 1e6:.1f} MPa "
            f"({entry.name} yield / {safety_factor:g})"
        )
    if allowable is None:
        problems.append(
            f"{entry.name} has no yield strength in the material table, so the "
            "stress field is reported and not judged"
        )
    if abs(summary.volume_error_fraction) > 0.05:
        problems.append(
            f"the voxel mesh is {summary.volume_error_fraction * 100:+.1f}% off "
            "the true volume; refine the voxel before believing a peak stress"
        )

    payload: dict[str, Any] = {
        "schema": "franklin.fea.solid.v1",
        "ok": not problems,
        "material": material,
        "resolved_material": entry.name,
        "youngs_modulus_pa": entry.youngs_modulus_pa,
        "poisson_ratio": poisson,
        "mesh": summary.as_dict(),
        "loads": applied,
        "fixed_regions": [item.id for item in fixed_regions],
        "held_dof_count": len(held),
        "max_displacement_m": float(magnitudes.max()) if magnitudes.size else 0.0,
        "max_von_mises_pa": float(von_mises.max()) if von_mises.size else 0.0,
        "mean_von_mises_pa": float(von_mises.mean()) if von_mises.size else 0.0,
        # The 95th percentile is the number to design to on a voxel mesh: the
        # maximum sits on a stair-step corner and is a mesh artefact.
        "p95_von_mises_pa": (
            float(np.percentile(von_mises, 95)) if von_mises.size else 0.0
        ),
        "max_principal_pa": float(principal.max()) if principal.size else 0.0,
        "worst_element": worst,
        "allowable_pa": allowable,
        "utilisation": None if utilisation is None else round(utilisation, 4),
        "safety_factor": safety_factor,
        "problems": problems,
        "element": "linear 4-node tetrahedron (constant strain)",
        "convergence_note": (
            "constant-strain tetrahedra are over-stiff in bending, so a coarse "
            "mesh under-predicts deflection and under-predicts stress. Halve "
            "the voxel and re-run: if the answer moves, the mesh was the answer."
        ),
        "not_included": [
            "a conforming surface: the boundary is stair-stepped, so stress at "
            "a fillet or bore edge is a mesh artefact and not a result",
            "plasticity, contact, and large displacement",
            "residual stress from machining, welding, or printing",
            "anisotropy: a printed or laid-up part is not isotropic",
            "dynamics, modal response, and fatigue",
        ],
        "scope": (
            "a linear elastic stress field in the bulk of a chunky part — the "
            "case frame elements cannot represent. Design to the 95th "
            "percentile, not the maximum."
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }
    if return_field and occupancy is not None:
        filled_ijk = occupancy["filled_ijk"]
        n_tets = len(KUHN_TETS)
        voxel_vm = np.zeros(len(filled_ijk), dtype=float)
        for index, value in enumerate(von_mises):
            voxel_index = index // n_tets
            if value > voxel_vm[voxel_index]:
                voxel_vm[voxel_index] = value
        payload["field"] = {
            "origin_m": occupancy["origin_m"],
            "voxel_m": occupancy["voxel_m"],
            "counts": occupancy["counts"],
            "filled_ijk": [[int(a), int(b), int(c)] for a, b, c in filled_ijk],
            "voxel_von_mises_pa": [float(v) for v in voxel_vm],
            "element_von_mises_pa": [float(v) for v in von_mises],
            "note": (
                "Voxel field is stair-stepped estimated linear-elastic stress; "
                "design to p95, not peak corner artefacts."
            ),
        }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


@gated("fea_solid.solve_part")
def solve_part(
    assembly: Any,
    instance_id: str,
    *,
    voxel_m: float,
    fixed: list[Region] | list[dict[str, Any]],
    loads: list[SolidLoad] | list[dict[str, Any]],
    regions: list[Region] | list[dict[str, Any]] | None = None,
    safety_factor: float = 1.5,
    return_field: bool = False,
) -> dict[str, Any]:
    """Solve one instance of a design in its own local frame."""

    instance = assembly.instance(instance_id)
    result = solve_solid(
        list(instance.part.solids),
        instance.part.material,
        voxel_m=voxel_m,
        fixed=fixed,
        loads=loads,
        regions=regions,
        safety_factor=safety_factor,
        return_field=return_field,
    )
    result["instance_id"] = instance_id
    result["part_id"] = instance.part.id
    return result


__all__ = [
    "KUHN_TETS",
    "Region",
    "SolidLoad",
    "SolidMesh",
    "solve_part",
    "solve_solid",
    "voxel_mesh",
]
