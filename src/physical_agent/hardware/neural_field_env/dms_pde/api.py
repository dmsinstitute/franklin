"""HTTP handlers for /api/neural-field/dms-pde."""

from __future__ import annotations

from typing import Any

from ..types import FieldEnvError
from .environment.generator import later_variants
from .experiments.ladder import run_ladder, run_milestone, run_test
from .pde.domain import domain_help, parse_domain
from .pde.equations import FAMILY_NAMES, missing_families
from .pde.symbolic import compile_symbolic_pde, language_help
from .search.parameter_search import equation_search, parameter_search


def schema() -> dict[str, Any]:
    return {
        "ok": True,
        "name": "dms_pde_neural_field_learning_benchmark",
        "loop": "environment -> input face -> PDE volume -> output face readout -> interventions",
        "families": list(FAMILY_NAMES),
        "symbolic": language_help(),
        "domain": domain_help(),
        "missing": missing_families(),
        "later_environment_variants": later_variants(),
        "tests": [
            "0 dynamical stability",
            "1 persistent memory",
            "2 associative learning",
            "3 causal vs correlational",
            "4 causal retention",
            "5 causal composition",
            "6 novel goal",
        ],
        "readout": "fixed spatial integral on the output face; not trainable",
        "metric": "I_G=1/(1+N_actions) on success else 0; delta_I = I_post - I_naive",
        "physical_validation": False,
    }


_GEO_KEYS = (
    "domain", "kind", "input_face", "output_face", "n", "N", "nx", "ny", "nz",
    "Nx", "Ny", "Nz", "L", "Lx", "Ly", "Lz", "delta_r", "dr", "resolution",
    "dx", "dy", "dz", "allow_large", "L_unit", "delta_unit",
    "lattice", "discretization",
    "thickness", "bc", "sections", "family", "ndim",
)


def _pde(body: dict[str, Any]) -> dict[str, Any] | None:
    spec: dict[str, Any] = {}
    raw = body.get("pde")
    if isinstance(raw, dict):
        spec.update(raw)
    elif raw not in (None, "", {}):
        raise FieldEnvError("pde_spec", "pde must be an object")
    if body.get("system") or body.get("latex") or body.get("du") or body.get("equations"):
        if body.get("system") or body.get("latex"):
            spec.setdefault("system", body.get("system") or body.get("latex"))
        if body.get("du") is not None:
            spec.setdefault("du", body.get("du"))
        spec.setdefault("de", body.get("de") or "0")
        spec.setdefault("dm", body.get("dm") or "0")
        spec.setdefault("dv", body.get("dv") or "0")
        if body.get("equations"):
            spec.setdefault("equations", body.get("equations"))
    if body.get("preset"):
        spec.setdefault("preset", body.get("preset"))
    if body.get("params") and "params" not in spec:
        spec["params"] = body.get("params")
    for key in _GEO_KEYS:
        if key in body and spec.get(key) in (None, ""):
            spec[key] = body[key]
    cleaned = {k: v for k, v in spec.items() if v not in (None, "")}
    return cleaned or None


def handle_dms_get(query: dict[str, list[str]]) -> dict[str, Any]:
    op = (query.get("op") or ["schema"])[0]
    seed = int((query.get("seed") or ["0"])[0])
    if op == "schema":
        return schema()
    if op == "test":
        level = int((query.get("test") or query.get("level") or ["0"])[0])
        return run_test(level, seed=seed)
    if op == "milestone":
        return run_milestone(seed=seed)
    if op == "ladder":
        return run_ladder(seed=seed)
    raise FieldEnvError("unknown_dms_pde_op", f"unknown op {op!r}")


def handle_dms_post(body: dict[str, Any]) -> dict[str, Any]:
    seed = int(body.get("seed") or 0)
    pde = _pde(body)
    if body.get("schema"):
        return schema()
    if body.get("compile") or body.get("validate"):
        if not pde:
            raise FieldEnvError(
                "pde_du_required",
                "provide a PDE system, a preset, or a domain with input/output faces",
            )
        dom = parse_domain(pde)
        has_eq = bool(pde.get("system") or pde.get("du") or pde.get("equations") or pde.get("preset"))
        if has_eq:
            fam = compile_symbolic_pde(pde)
            return {
                "ok": True,
                "family": fam.parameters(),
                "domain": None if fam.domain is None else fam.domain.as_dict(),
                "physical_validation": False,
            }
        if dom is None:
            raise FieldEnvError("pde_du_required", "provide a PDE system, latex, du, or a preset")
        return {
            "ok": True,
            "family": {
                "family": str(pde.get("family") or "reaction_diffusion"),
                "trainable_readout": False,
            },
            "domain": dom.as_dict(),
            "physical_validation": False,
        }
    if body.get("ladder"):
        return run_ladder(seed=seed, pde=pde)
    if body.get("milestone"):
        return run_milestone(seed=seed, pde=pde)
    if body.get("search"):
        return parameter_search(seed=seed)
    if body.get("equation_search"):
        return equation_search()
    if "test" in body or "level" in body:
        return run_test(
            int(body.get("test") if body.get("test") is not None else body.get("level") or 0),
            seed=seed,
            pde=pde,
        )
    if pde:
        return run_test(0, seed=seed, pde=pde)
    return schema()
