"""Run MBFM experiments 0–6."""

from __future__ import annotations

from typing import Any

from franklin_neuro.foundation_model.experiment0 import run_experiment0
from franklin_neuro.foundation_model.experiments import (
    run_experiment1,
    run_experiment2,
    run_experiment3,
    run_experiment4,
    run_experiment5,
    run_experiment6,
)
from franklin_neuro.foundation_model.spec import program_schema

RUNNERS = {
    0: run_experiment0,
    1: run_experiment1,
    2: run_experiment2,
    3: run_experiment3,
    4: run_experiment4,
    5: run_experiment5,
    6: run_experiment6,
}


def run_experiment(experiment_id: int | str = 0, **kwargs: Any) -> dict[str, Any]:
    """Run one experiment. ``experiment_id`` is 0–6 or ``all``."""

    if str(experiment_id).lower() in {"all", "*"}:
        return run_program(**kwargs)
    eid = int(experiment_id)
    if eid not in RUNNERS:
        return {
            "ok": False,
            "passed": False,
            "error": f"unknown experiment {experiment_id}; valid ids are 0–6 or all",
            "physical_validation": False,
        }
    payload = RUNNERS[eid](**kwargs)
    payload.setdefault("schema", program_schema())
    return payload


def run_program(*, seed: int = 0, n: int = 8) -> dict[str, Any]:
    """Run the full experiment list."""

    experiments = [run_experiment(i, seed=int(seed), n=int(n)) for i in range(7)]
    passed = all(bool(row.get("passed")) for row in experiments)
    return {
        "ok": True,
        "passed": passed,
        "experiment": "all",
        "experiments": experiments,
        "criteria": [
            {
                "name": row.get("experiment", f"experiment_{i}"),
                "passed": bool(row.get("passed")),
                "detail": f"{sum(c['passed'] for c in row.get('criteria', []))} / {len(row.get('criteria', []))} criteria",
            }
            for i, row in enumerate(experiments)
        ],
        "schema": program_schema(),
        "physical_validation": False,
        "notes": [
            "Full MBFM program on a synthetic cube. Not a trained encoder.",
            "physical_validation is false.",
        ],
    }
