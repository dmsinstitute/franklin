"""Hex quality and two-mesh independence on prismatic scikit-fem members.

Tensor hexahedra have perfect scaled Jacobians by construction. Aspect ratio
is the only quality number that can move. Arbitrary solids stay missing
(Gmsh/SALOME). A two-mesh delta is not a certified convergence study.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

SCHEMA_ID = "franklin.mesh_study.v1"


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


@gated("physical_agent.hardware.mesh_study.hex_tensor_quality")
def hex_tensor_quality(
    size_m: tuple[float, float, float],
    divisions: tuple[int, int, int],
) -> dict[str, Any]:
    """Quality of a regular hex lattice. Skew/taper are identically zero."""

    sx, sy, sz = (float(v) for v in size_m)
    nx, ny, nz = (max(1, int(v)) for v in divisions)
    if min(sx, sy, sz) <= 0.0:
        raise ValueError("member dimensions must be positive")
    dx, dy, dz = sx / nx, sy / ny, sz / nz
    edges = sorted((dx, dy, dz))
    aspect = edges[-1] / edges[0]
    report = {
        "ok": True,
        "schema": SCHEMA_ID,
        "kind": "hex_tensor_quality",
        "size_m": [sx, sy, sz],
        "divisions": [nx, ny, nz],
        "n_elements": int(nx * ny * nz),
        "edge_m": [dx, dy, dz],
        "aspect_ratio": float(aspect),
        "min_scaled_jacobian": 1.0,
        "skew": 0.0,
        "taper": 0.0,
        "evidence": "computed",
        "fidelity": "computed",
        "physical_validation": False,
        "citation": {
            "kind": "computed",
            "method": "regular tensor hexahedra",
            "assumptions": (
                "prismatic box only; every element is a rectangular brick; "
                "not a tet/hex quality report on a conforming solid mesh"
            ),
        },
        "note": "Arbitrary-solid mesh quality remains missing (no Gmsh/SALOME bind).",
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


@gated("physical_agent.hardware.mesh_study.mesh_independence_study")
def mesh_independence_study(
    size_m: tuple[float, float, float],
    *,
    youngs_modulus_pa: float,
    poisson_ratio: float,
    tip_load_n: tuple[float, float, float] = (0.0, 0.0, -100.0),
    coarse: tuple[int, int, int] = (8, 2, 2),
    fine: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    """Two Hex2 solves; relative tip-deflection change. Not mesh independence proof."""

    from physical_agent.adapters.skfem_structural import (
        SkFemError,
        skfem_available,
        solve_member,
    )

    if not skfem_available():
        raise SkFemError("scikit-fem is not installed")
    if fine is None:
        fine = (coarse[0] * 2, max(1, coarse[1] * 2), max(1, coarse[2] * 2))
    coarse_q = hex_tensor_quality(size_m, coarse)
    fine_q = hex_tensor_quality(size_m, fine)
    coarse_s = solve_member(
        size_m,
        youngs_modulus_pa=youngs_modulus_pa,
        poisson_ratio=poisson_ratio,
        tip_load_n=tip_load_n,
        divisions=coarse,
    )
    fine_s = solve_member(
        size_m,
        youngs_modulus_pa=youngs_modulus_pa,
        poisson_ratio=poisson_ratio,
        tip_load_n=tip_load_n,
        divisions=fine,
    )
    u_c = float(coarse_s["tip_deflection_m"])
    u_f = float(fine_s["tip_deflection_m"])
    denom = max(abs(u_f), 1e-18)
    relative = abs(u_f - u_c) / denom
    report = {
        "ok": True,
        "schema": SCHEMA_ID,
        "kind": "two_mesh_deflection",
        "coarse": {
            "divisions": list(coarse),
            "quality": coarse_q,
            "tip_deflection_m": u_c,
            "sha256": coarse_s.get("artifact_sha256"),
        },
        "fine": {
            "divisions": list(fine),
            "quality": fine_q,
            "tip_deflection_m": u_f,
            "sha256": fine_s.get("artifact_sha256"),
        },
        "relative_change": relative,
        "independence_status": "estimated",
        "evidence": "computed",
        "fidelity": "computed",
        "physical_validation": False,
        "citation": {
            "kind": "computed",
            "method": "two Hex2 Galerkin solves on a rectangular cantilever",
            "assumptions": (
                "same load and BCs; one refinement step; no Richardson "
                "extrapolation; not a certified mesh-independence study"
            ),
        },
        "note": (
            "Relative change between two prismatic meshes. Arbitrary solids "
            "and h-adaptivity stay missing."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


__all__ = ["SCHEMA_ID", "hex_tensor_quality", "mesh_independence_study"]
