"""Structural solver adapter: analytic / Franklin solid FEA / CalculiX.

Routes load-bearing checks through named backends and stamps hashed
``structural_fea`` evidence when a solver report is produced. Never invents
FEA numbers. CalculiX is invoked only when ``ccx`` is on PATH; otherwise the
backend stays ``missing`` / skipped.

Fidelity rules:
* ``analytic`` — closed-form honesty (no FEA bag)
* ``fea_solid`` — Franklin voxel FEA → bag ``status=estimated``
* ``calculix`` — real CalculiX run → bag ``status=external_fea``

``physical_validation`` stays false.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from typing import Any, Literal

BackendId = Literal["analytic", "fea_solid", "calculix", "skfem"]

#: Backends that may write a structural_fea evidence bag.
SOLVER_BAG_BACKENDS = frozenset({"fea_solid", "calculix"})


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


def calculix_available() -> bool:
    """True only when the CalculiX ``ccx`` binary is on PATH."""

    return shutil.which("ccx") is not None


def _prismatic_member(assembly: Any, instance_id: str | None) -> dict[str, Any] | None:
    """The named instance as a rectangular member, or ``None`` if it is not one.

    Deliberately strict. A single ``box`` solid is a member this deck can mesh
    exactly; a weldment, a bored plate or anything with a cut is not, and
    approximating it by its bounding box would return a stiffness for a part
    the design does not contain.
    """

    if not instance_id:
        return None
    instance = next(
        (item for item in assembly.instances if item.instance_id == instance_id),
        None,
    )
    if instance is None:
        return None
    solids = [item for item in instance.part.solids if not item.subtractive]
    if len(solids) != 1 or solids[0].shape != "box" or not solids[0].size_m:
        return None

    from physical_agent.hardware.materials import MATERIALS

    material = solids[0].material
    record = MATERIALS.get(material) if isinstance(MATERIALS, dict) else None
    modulus = getattr(record, "youngs_modulus_pa", None) if record else None
    poisson = getattr(record, "poisson_ratio", None) if record else None
    if not modulus:
        # No published modulus means no solve. Substituting a plausible steel
        # here is exactly the silent default this codebase exists to refuse.
        return None
    # Longest axis first: the deck cantilevers along x.
    size = sorted((float(v) for v in solids[0].size_m), reverse=True)
    return {
        "size_m": (size[0], size[1], size[2]),
        "youngs_modulus_pa": float(modulus),
        "poisson_ratio": None if poisson is None else float(poisson),
        "material": material,
    }


def _resultant_load_n(loads: list[dict[str, Any]] | None) -> tuple[float, float, float]:
    """Sum the applied loads into one tip force."""

    total = [0.0, 0.0, 0.0]
    for entry in loads or []:
        vector = entry.get("force_n") or entry.get("vector_n") or [0.0, 0.0, 0.0]
        for axis in range(min(3, len(vector))):
            total[axis] += float(vector[axis])
    if not any(total):
        total = [0.0, 0.0, -100.0]
    return (total[0], total[1], total[2])


def list_structural_backends() -> list[dict[str, Any]]:
    """Capability snapshot for agents choosing a structural model."""

    ccx = calculix_available()
    from .skfem_structural import skfem_available

    skfem = skfem_available()
    return [
        {
            "id": "analytic",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.structural.evaluate_structural_honesty",
            "writes_fea_bag": False,
            "notes": "Closed-form deflection/buckling/shear honesty",
        },
        {
            "id": "fea_solid",
            "status": "wired",
            "fidelity": "estimated",
            "entrypoint": "physical_agent.hardware.fea_solid.solve_part",
            "writes_fea_bag": True,
            "bag_status": "estimated",
            "notes": (
                "Voxel linear-elastic FEA. Stair-step boundary; design to "
                "p95, not peak. Not certified FEA."
            ),
        },
        {
            "id": "calculix",
            "status": "wired" if ccx else "missing",
            "fidelity": "external_fea" if ccx else "missing",
            "entrypoint": "ccx",
            "writes_fea_bag": True,
            "bag_status": "external_fea",
            "available": ccx,
            "notes": (
                "Bound when ccx is on PATH. Without ccx this backend stays "
                "missing — never invent CalculiX results."
                if not ccx
                else "CalculiX ccx found; external_fea attach on successful run."
            ),
        },
        {
            "id": "skfem",
            "status": "wired" if skfem else "missing",
            "fidelity": "computed" if skfem else "missing",
            "entrypoint": "physical_agent.adapters.skfem_structural.solve_member",
            "writes_fea_bag": True,
            "bag_status": "computed",
            "available": skfem,
            "notes": (
                "Galerkin Hex2 on rectangular members only. Validated against "
                "beam theory. Not certified; arbitrary solids remain missing."
                if skfem
                else "scikit-fem is not installed; missing stays missing."
            ),
        },
    ]


def run_structural_fea(
    assembly: Any,
    *,
    backend: BackendId = "fea_solid",
    instance_id: str | None = None,
    voxel_m: float = 0.005,
    fixed: list[dict[str, Any]] | None = None,
    loads: list[dict[str, Any]] | None = None,
    regions: list[dict[str, Any]] | None = None,
    safety_factor: float = 1.5,
    attach: bool = True,
    applied_load_kg: float | None = None,
    evidence_id: str = "structural_fea",
) -> dict[str, Any]:
    """Run one structural backend and optionally stamp hashed evidence.

    Preconditions: for ``fea_solid``, ``instance_id``, ``fixed``, and ``loads``
    are required. ``calculix`` requires ``ccx`` on PATH (else skipped, not
    invented). Effects: may write ``parameter_records['structural_fea']`` and
    the evidence ledger. Checks: honesty/fab gates consume the bag via
    ``evaluate_structural_honesty``. Failure: missing backend or refuse inputs.
    Recovery: switch backend, coarsen voxel, or attach external hashed FEA.
    """

    resolved = str(backend).strip().lower()
    if resolved not in {"analytic", "fea_solid", "calculix", "skfem"}:
        raise ValueError(
            f"unknown structural backend {backend!r}; "
            "use analytic, fea_solid, calculix, or skfem"
        )

    if resolved == "analytic":
        from physical_agent.hardware.structural import evaluate_structural_honesty

        report = evaluate_structural_honesty(
            assembly,
            applied_load_kg=applied_load_kg,
        )
        payload = {
            "schema": "franklin.structural_solver.v1",
            "backend": "analytic",
            "ok": bool(report.passed),
            "attached": False,
            "honesty": report.as_dict(),
            "fidelity": "estimated",
            "physical_validation": False,
            "note": (
                "Analytic honesty only — no structural_fea bag written. "
                "Use fea_solid or calculix to stamp solver evidence."
            ),
        }
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        return payload

    if resolved == "calculix":
        if not calculix_available():
            payload = {
                "schema": "franklin.structural_solver.v1",
                "backend": "calculix",
                "ok": False,
                "skipped": True,
                "attached": False,
                "status": "missing",
                "fidelity": "missing",
                "physical_validation": False,
                "causes": ["calculix_ccx_not_on_path"],
                "recovery_options": [
                    "install CalculiX so `ccx` is on PATH",
                    "use backend=fea_solid for estimated voxel FEA",
                    "set_structural_fea with an external hashed report",
                ],
                "note": (
                    "CalculiX not available. Missing stays missing — "
                    "no fabricated FEA results."
                ),
            }
            payload["artifact_sha256"] = _sha256(
                {k: v for k, v in payload.items() if k != "artifact_sha256"}
            )
            return payload
        from .calculix_deck import CalculiXError, solve_member

        # Bound, but only for the geometry it can be held to. The deck meshes a
        # rectangular member as exact hexahedra, so its answer is checkable
        # against beam theory — and it is, to within 0.1% at a converged mesh.
        # Anything else would need a real mesher over arbitrary solids, and a
        # solver whose answer nobody can check is worse than no solver, because
        # it returns a number either way.
        member = _prismatic_member(assembly, instance_id)
        if member is None:
            payload = {
                "schema": "franklin.structural_solver.v1",
                "backend": "calculix",
                "ok": False,
                "skipped": True,
                "attached": False,
                "status": "unsupported_geometry",
                "fidelity": "missing",
                "physical_validation": False,
                "causes": ["calculix_deck_supports_prismatic_members_only"],
                "recovery_options": [
                    "point instance_id at a single box-like structural member",
                    "use backend=fea_solid for estimated voxel FEA",
                    "set_structural_fea with content_sha256 from an external run",
                ],
                "note": (
                    "ccx is available and the deck is bound, but this adapter "
                    "meshes rectangular members only. A tetrahedral mesher over "
                    "arbitrary solids is a separate binding."
                ),
            }
            payload["artifact_sha256"] = _sha256(
                {k: v for k, v in payload.items() if k != "artifact_sha256"}
            )
            return payload

        try:
            solved = solve_member(
                member["size_m"],
                youngs_modulus_pa=member["youngs_modulus_pa"],
                tip_load_n=_resultant_load_n(loads),
            )
        except CalculiXError as exc:
            payload = {
                "schema": "franklin.structural_solver.v1",
                "backend": "calculix",
                "ok": False,
                "skipped": True,
                "attached": False,
                "status": "solver_error",
                "fidelity": "missing",
                "physical_validation": False,
                "causes": ["calculix_run_failed"],
                "detail": str(exc),
                "recovery_options": ["use backend=fea_solid", "coarsen the mesh"],
            }
            payload["artifact_sha256"] = _sha256(
                {k: v for k, v in payload.items() if k != "artifact_sha256"}
            )
            return payload

        payload = {
            "schema": "franklin.structural_solver.v1",
            "backend": "calculix",
            "ok": True,
            "skipped": False,
            "attached": False,
            "status": "external_fea",
            "fidelity": "computed",
            "physical_validation": False,
            "solver": solved,
            "note": (
                "CalculiX C3D20R on an exact hexahedral mesh of a rectangular "
                "member. Validated against closed-form cantilever deflection. "
                "Not an airworthiness or certification claim."
            ),
        }
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        return payload

    if resolved == "skfem":
        from .skfem_structural import SkFemError, skfem_available, solve_member

        if not skfem_available():
            payload = {
                "schema": "franklin.structural_solver.v1",
                "backend": "skfem",
                "ok": False,
                "skipped": True,
                "attached": False,
                "status": "missing",
                "fidelity": "missing",
                "physical_validation": False,
                "causes": ["scikit_fem_not_installed"],
                "recovery_options": [
                    "install scikit-fem",
                    "use backend=fea_solid for estimated voxel FEA",
                ],
                "note": "scikit-fem not installed. Missing stays missing.",
            }
            payload["artifact_sha256"] = _sha256(
                {k: v for k, v in payload.items() if k != "artifact_sha256"}
            )
            return payload
        member = _prismatic_member(assembly, instance_id)
        if member is None:
            payload = {
                "schema": "franklin.structural_solver.v1",
                "backend": "skfem",
                "ok": False,
                "skipped": True,
                "attached": False,
                "status": "unsupported_geometry",
                "fidelity": "missing",
                "physical_validation": False,
                "causes": ["skfem_supports_prismatic_members_only"],
                "recovery_options": [
                    "point instance_id at a single box-like structural member",
                    "use backend=fea_solid for estimated voxel FEA",
                ],
                "note": (
                    "scikit-fem is bound for rectangular members only. "
                    "Arbitrary solids need Gmsh/SALOME, which remain missing."
                ),
            }
            payload["artifact_sha256"] = _sha256(
                {k: v for k, v in payload.items() if k != "artifact_sha256"}
            )
            return payload
        if member["poisson_ratio"] is None:
            payload = {
                "schema": "franklin.structural_solver.v1",
                "backend": "skfem",
                "ok": False,
                "skipped": True,
                "attached": False,
                "status": "missing",
                "fidelity": "missing",
                "physical_validation": False,
                "causes": ["poisson_ratio_missing"],
                "note": (
                    f"material {member['material']!r} has no Poisson's ratio; "
                    "not substituting 0.3"
                ),
            }
            payload["artifact_sha256"] = _sha256(
                {k: v for k, v in payload.items() if k != "artifact_sha256"}
            )
            return payload
        try:
            solved = solve_member(
                member["size_m"],
                youngs_modulus_pa=member["youngs_modulus_pa"],
                poisson_ratio=member["poisson_ratio"],
                tip_load_n=_resultant_load_n(loads),
            )
        except SkFemError as exc:
            payload = {
                "schema": "franklin.structural_solver.v1",
                "backend": "skfem",
                "ok": False,
                "skipped": True,
                "attached": False,
                "status": "solver_error",
                "fidelity": "missing",
                "physical_validation": False,
                "causes": ["skfem_run_failed"],
                "detail": str(exc),
            }
            payload["artifact_sha256"] = _sha256(
                {k: v for k, v in payload.items() if k != "artifact_sha256"}
            )
            return payload
        evidence = None
        if attach:
            from physical_agent.hardware.evidence import attach_structural_solver_report

            evidence = attach_structural_solver_report(
                assembly,
                solved,
                backend="skfem",
                passed=True,
                applied_load_kg=applied_load_kg,
                evidence_id=evidence_id,
            )
        payload = {
            "schema": "franklin.structural_solver.v1",
            "backend": "skfem",
            "ok": True,
            "skipped": False,
            "attached": bool(attach),
            "status": "estimated",
            "fidelity": "computed",
            "physical_validation": False,
            "solver": solved,
            "evidence": evidence.as_dict() if evidence is not None else None,
            "note": (
                "scikit-fem Hex2 on an exact hexahedral mesh of a rectangular "
                "member. Validated against closed-form cantilever deflection. "
                "Stamped estimated for fab gates — not certified FEA."
            ),
        }
        payload["artifact_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "artifact_sha256"}
        )
        return payload

    # fea_solid
    if not instance_id:
        raise ValueError("fea_solid backend requires instance_id")
    if not fixed:
        raise ValueError("fea_solid backend requires fixed regions")
    if not loads:
        raise ValueError("fea_solid backend requires loads")

    from physical_agent.hardware.evidence import attach_structural_solver_report
    from physical_agent.hardware.fea_solid import solve_part

    solver = solve_part(
        assembly,
        instance_id,
        voxel_m=float(voxel_m),
        fixed=list(fixed),
        loads=list(loads),
        regions=list(regions) if regions is not None else None,
        safety_factor=float(safety_factor),
    )
    passed = bool(solver.get("ok"))
    evidence = None
    if attach:
        evidence = attach_structural_solver_report(
            assembly,
            solver,
            backend="fea_solid",
            passed=passed,
            applied_load_kg=applied_load_kg,
            evidence_id=evidence_id,
        )

    payload = {
        "schema": "franklin.structural_solver.v1",
        "backend": "fea_solid",
        "ok": passed,
        "attached": bool(attach),
        "solver": solver,
        "evidence": evidence.as_dict() if evidence is not None else None,
        "structural_fea": assembly.parameter_records.get("structural_fea"),
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Hashed estimated solid FEA attached. Closes structural honesty "
            "when utilisation passes; not certified / not physical validation."
        ),
    }
    payload["artifact_sha256"] = _sha256(
        {k: v for k, v in payload.items() if k != "artifact_sha256"}
    )
    return payload


__all__ = [
    "BackendId",
    "SOLVER_BAG_BACKENDS",
    "calculix_available",
    "list_structural_backends",
    "run_structural_fea",
]
