"""Galerkin linear-elastic solve on a rectangular member, via scikit-fem.

Bound because scikit-fem is installed. The same honesty CalculiX uses: only a
prismatic box, meshed as exact hexahedra, so the answer can be checked against
beam theory. Arbitrary solids stay missing (that needs Gmsh/SALOME). Hex2 is
the element; Hex1 locks in bending the way C3D8 does.

Fidelity is ``computed``. This is not certified FEA and
``physical_validation`` stays false.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

Vector3 = tuple[float, float, float]

DEFAULT_DIVISIONS = (8, 2, 2)
MAXIMUM_ELEMENTS = 4_000


class SkFemError(RuntimeError):
    """scikit-fem could not assemble or solve this member."""


def skfem_available() -> bool:
    try:
        import skfem  # noqa: F401
    except ImportError:
        return False
    return True


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def solve_member(
    size_m: Vector3,
    *,
    youngs_modulus_pa: float,
    poisson_ratio: float,
    tip_load_n: Vector3 = (0.0, 0.0, -100.0),
    divisions: tuple[int, int, int] = DEFAULT_DIVISIONS,
) -> dict[str, Any]:
    """Linear-elastic Hex2 cantilever of a box with one corner at the origin.

    Face ``x=0`` is fixed. The opposite face ``x=L`` carries the nodal
    equivalent of ``tip_load_n``. Tip deflection is the mean displacement of
    that face. Missing Poisson's ratio is a refuse, not a silent 0.3.
    """

    if not skfem_available():
        raise SkFemError("scikit-fem is not installed")
    if youngs_modulus_pa <= 0.0:
        raise SkFemError("Young's modulus must be positive")
    if poisson_ratio is None:
        raise SkFemError("Poisson's ratio is missing; not substituting 0.3")
    nu = float(poisson_ratio)
    if not 0.0 < nu < 0.5:
        raise SkFemError(f"Poisson's ratio {nu} is outside (0, 0.5)")

    sx, sy, sz = (float(v) for v in size_m)
    if min(sx, sy, sz) <= 0.0:
        raise SkFemError("member dimensions must be positive")
    nx, ny, nz = (max(1, int(v)) for v in divisions)
    if nx * ny * nz > MAXIMUM_ELEMENTS:
        raise SkFemError(
            f"{nx * ny * nz} elements exceeds the {MAXIMUM_ELEMENTS} cap"
        )

    import numpy as np
    from skfem import (
        Basis,
        ElementHex2,
        ElementVector,
        MeshHex,
        asm,
        condense,
        solve,
    )
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    mesh = MeshHex.init_tensor(
        np.linspace(0.0, sx, nx + 1),
        np.linspace(0.0, sy, ny + 1),
        np.linspace(0.0, sz, nz + 1),
    )
    basis = Basis(mesh, ElementVector(ElementHex2()))
    stiffness = asm(linear_elasticity(*lame_parameters(youngs_modulus_pa, nu)), basis)
    fixed = basis.get_dofs(lambda x: np.isclose(x[0], 0.0)).all()
    force = basis.zeros()
    tip = basis.get_dofs(lambda x: np.isclose(x[0], sx))
    load = [float(v) for v in tip_load_n]
    for component, name in enumerate(("u^1", "u^2", "u^3")):
        dofs = tip.nodal[name]
        if load[component] == 0.0 or len(dofs) == 0:
            continue
        force[dofs] = load[component] / float(len(dofs))
    free = np.setdiff1d(np.arange(stiffness.shape[0]), fixed)
    displacement = solve(*condense(stiffness, force, I=free))
    uz = displacement[tip.nodal["u^3"]]
    ux = displacement[tip.nodal["u^1"]]
    uy = displacement[tip.nodal["u^2"]]
    tip_vector = (float(ux.mean()), float(uy.mean()), float(uz.mean()))
    tip_deflection = float(np.linalg.norm(tip_vector))

    report = {
        "schema": "franklin.skfem_structural.v1",
        "backend": "scikit_fem",
        "element_type": "Hex2",
        "evidence": "computed",
        "fidelity": "computed",
        "physical_validation": False,
        "size_m": [sx, sy, sz],
        "divisions": [nx, ny, nz],
        "n_elements": int(nx * ny * nz),
        "n_dofs": int(stiffness.shape[0]),
        "youngs_modulus_pa": float(youngs_modulus_pa),
        "poisson_ratio": nu,
        "tip_load_n": list(load),
        "tip_displacement_m": list(tip_vector),
        "tip_deflection_m": tip_deflection,
        "citation": {
            "kind": "computed",
            "method": "Galerkin linear elasticity (scikit-fem Hex2)",
            "assumptions": (
                "isotropic linear-elastic rectangular prism; small strain; "
                "one face fixed; opposite-face nodal equivalent load; "
                "not a certified or arbitrary-solid analysis"
            ),
        },
        "note": (
            "Prismatic members only. Arbitrary solids need a conforming "
            "mesher (Gmsh/SALOME), which remains missing."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


__all__ = ["SkFemError", "skfem_available", "solve_member"]
