"""Coefficient grid plus Model Discovery Engine for equation search."""

from __future__ import annotations

from typing import Any

from ..experiments.ladder import run_milestone


def parameter_search(*, seed: int = 0, eps_grid: tuple[float, ...] = (0.04, 0.12, 0.2)) -> dict[str, Any]:
    rows = []
    for eps in eps_grid:
        rec = run_milestone(seed=seed, eps=eps)
        rows.append({"eps": eps, "delta_I": rec["metrics"]["delta_I"], "success": rec["outcome"]["success"]})
    best = max(rows, key=lambda r: r["delta_I"]) if rows else {}
    return {
        "ok": True,
        "method": "grid_eps",
        "rows": rows,
        "best": best,
        "equation_structure_search": "incomplete",
        "physical_validation": False,
    }


def equation_search(*_a: Any, **_k: Any) -> dict[str, Any]:
    """Structure search via the Model Discovery Engine (v0.1 PDE gate)."""
    from physical_agent.model_discovery.program import run_benchmark

    payload = run_benchmark("fisher_kpp", backend="sparse_library", seed=0)
    payload["equation_structure_search"] = "sparse_library"
    payload["physical_validation"] = False
    return payload
