"""Constructed failures for library SINDy / PDE-FIND / Weak SINDy.

The v0.1 gate asks whether the baseline recovers a plant that looks like
its assumptions. This ladder asks where those assumptions break. Several
rungs are *supposed* to fail. That is the result, not a bug.

Baseline literature (implement, then fail deliberately):
  Brunton, Proctor & Kutz 2016 — SINDy
  Rudy et al. 2017 — PDE-FIND
  Messenger & Bortz 2021 — Weak SINDy for PDEs
"""

from __future__ import annotations

from typing import Any

from physical_agent.model_discovery.benchmarks import (
    a1_driven,
    a1_driven_unobserved,
    burgers,
    delay_oscillator,
    hidden_drive_field,
    hidden_oscillator,
    noisy_burgers,
    nonlocal_diffusion,
    smeared_diffusion,
)
from physical_agent.model_discovery.spec import SCHEMA_ID, VERSION, program_schema


# expect True = library should recover the named terms
# expect False = vocabulary / observation gap; term recovery should fail
# expect None = observational (noise); record both backends, do not gate
RUNGS: tuple[dict[str, Any], ...] = (
    {
        "id": "clean_burgers",
        "plant": burgers,
        "backends": ("sparse_library", "weak_sindy"),
        "expect": True,
        "needs": None,
        "lesson": "PDE-FIND / WSINDy recover a local viscous Burgers plant they were built for.",
    },
    {
        "id": "noisy_burgers",
        "plant": noisy_burgers,
        "backends": ("sparse_library", "weak_sindy"),
        "expect": None,
        "needs": "weak form / better derivatives; still not a latent field",
        "lesson": "Pointwise u_xx amplifies ε. On this Euler grid the true terms can remain a subset while junk multiplies; Weak SINDy typically keeps fewer extras.",
    },
    {
        "id": "smeared_diffusion",
        "plant": smeared_diffusion,
        "backends": ("sparse_library",),
        "expect": False,
        "needs": "invert or jointly learn H before fitting F",
        "lesson": "y = H[u]. A local PDE on y is not F[u], even if laplacian(y) fits.",
        "false_success_ok": True,
    },
    {
        "id": "delay_oscillator",
        "plant": delay_oscillator,
        "backends": ("sparse_library",),
        "expect": False,
        "needs": "delay / history terms in the library",
        "lesson": "ẋ = −x(t−τ) is not in the polynomial vocabulary.",
    },
    {
        "id": "nonlocal_diffusion",
        "plant": nonlocal_diffusion,
        "backends": ("sparse_library",),
        "expect": False,
        "needs": "nonlocal kernel K*u, not only ∇²u",
        "lesson": "Sparse PDE-FIND is fast because you specify the vocabulary in advance.",
    },
    {
        "id": "hidden_drive_field",
        "plant": hidden_drive_field,
        "backends": ("sparse_library",),
        "expect": False,
        "needs": "hidden slow variable z inferred with u",
        "lesson": "Unobserved z(t) is not a library term on the observed field.",
    },
    {
        "id": "hidden_oscillator",
        "plant": hidden_oscillator,
        "backends": ("sparse_library",),
        "expect": False,
        "needs": "latent state reconstruction",
        "lesson": "One observed oscillator coordinate cannot recover the missing conjugate.",
    },
    {
        "id": "a1_driven",
        "plant": a1_driven,
        "backends": ("sparse_library",),
        "expect": True,
        "needs": None,
        "lesson": "When I(x,t) is observed, the leaky-diffusion + drive plant is in-vocabulary.",
    },
    {
        "id": "a1_driven_unobserved",
        "plant": a1_driven_unobserved,
        "backends": ("sparse_library",),
        "expect": False,
        "needs": "known or inferred input I(x,t) in the library",
        "lesson": "Cartoon A1 without the stimulus is the same gap as brain data without H and I.",
    },
)


def _terms(model: dict[str, Any] | None) -> dict[str, set[str]]:
    if not model:
        return {}
    return {row["state"]: {t["term"] for t in row["rhs"]} for row in model.get("equations", [])}


def run_failure_ladder(*, backend: str = "sparse_library", seed: int = 0) -> dict[str, Any]:
    """Run constructed failures. `passed` means required recoveries held and expected gaps stayed gaps."""
    from physical_agent.model_discovery.program import run_dataset

    rungs: list[dict[str, Any]] = []
    for spec in RUNGS:
        ds = spec["plant"](seed=int(seed))
        expected = ds.metadata.get("expected") or {}
        backends = spec["backends"]
        by_backend: list[dict[str, Any]] = []
        recovered_any = False
        for be in backends:
            payload = run_dataset(ds, backend=str(be), seed=int(seed))
            recovered = bool(payload.get("term_recovery"))
            recovered_any = recovered_any or recovered
            best = payload.get("best") or {}
            by_backend.append(
                {
                    "backend": be,
                    "recovered": recovered,
                    "n_terms": int(sum(len(v) for v in _terms(best).values())),
                    "terms": {k: sorted(v) for k, v in _terms(best).items()},
                    "future_rmse": ((best.get("metrics") or {}).get("future_rmse")),
                    "status": best.get("status"),
                }
            )
        expect = spec["expect"]
        primary = by_backend[0]["recovered"] if by_backend else False
        if expect is True:
            outcome = "recovered" if recovered_any else "missed_required"
            matches = recovered_any
        elif expect is False:
            # A fit that returns the true-field terms on the wrong observation
            # is a false success, not a solved latent problem.
            if spec.get("false_success_ok") and primary:
                outcome = "false_success"
                matches = True
            else:
                outcome = "expected_failure" if not primary else "unexpected_recovery"
                matches = not primary
        else:
            outcome = "observational"
            matches = True
        rungs.append(
            {
                "id": spec["id"],
                "system": ds.metadata.get("system"),
                "expect": expect,
                "outcome": outcome,
                "matches_expectation": matches,
                "needs": spec["needs"],
                "lesson": spec["lesson"],
                "backends": by_backend,
                "physical_validation": False,
            }
        )
    required_ok = all(r["matches_expectation"] for r in rungs if r["expect"] is True)
    gaps_ok = all(r["matches_expectation"] for r in rungs if r["expect"] is False)
    return {
        "ok": True,
        "passed": bool(required_ok and gaps_ok),
        "ladder_complete": True,
        "research_gap_open": True,
        "invention_implemented": False,
        "benchmark": "failure-ladder",
        "backend": backend,
        "rungs": rungs,
        "n_rungs": len(rungs),
        "n_expected_failures": sum(1 for r in rungs if r["outcome"] in {"expected_failure", "false_success"}),
        "schema_id": SCHEMA_ID,
        "engine_version": VERSION,
        "schema": program_schema(),
        "physical_validation": False,
        "notes": [
            "Baselines: SINDy → PDE-FIND → Weak SINDy (spatial IBP + Hanning in time).",
            "Several rungs are supposed to fail. That defines the latent-field method.",
            "Killer criterion is held-out trajectories, not training reconstruction.",
            "Not human EEG/MEG/fMRI. physical_validation stays false.",
        ],
    }
