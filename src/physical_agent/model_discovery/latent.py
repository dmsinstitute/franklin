"""Latent-field equation discovery — named target, not a solved solver.

    {y_m(t), I(t)}_{m=1}^M  →  û(x,t)  →  F̂

Simultaneously: hidden field, observation operators H_m, governing law,
preferring the simplest F that predicts held-out trajectories (and later
the same law across subjects).

F may include local PDE terms, nonlocal K*u, delays, hidden slow z,
external forcing I, spatially varying coefficients.

This module records the program and the first diagnostic (known-H smear).
It does not jointly infer H, u, and F.
"""

from __future__ import annotations

from typing import Any

from physical_agent.model_discovery.benchmarks import a1_driven, smeared_diffusion
from physical_agent.model_discovery.spec import SCHEMA_ID, VERSION, program_schema

TARGET = "{y_m(t), I(t)} → û(x,t) → F̂"

KILLER_CRITERION = (
    "Does the discovered equation predict unseen trajectories, stimuli, "
    "and initial conditions? Then: does the same law transfer across subjects?"
)

MISSING = (
    "joint inference of H_m and F",
    "hidden field z with unknown observation operator",
    "delay and nonlocal terms inside the search, not only in the grammar docstring",
    "spatially varying coefficients a(x), D(x)",
    "cross-subject transfer of one law",
    "human EEG/MEG/fMRI identification",
)


def run_latent_program(*, backend: str = "sparse_library", seed: int = 0) -> dict[str, Any]:
    """Diagnose the gap. Do not claim a latent-field solver."""
    from physical_agent.model_discovery.ladder import run_failure_ladder
    from physical_agent.model_discovery.program import run_dataset

    smear = smeared_diffusion(seed=int(seed))
    smear_payload = run_dataset(smear, backend=backend, seed=int(seed))
    driven = a1_driven(seed=int(seed), observe_drive=True)
    driven_payload = run_dataset(driven, backend=backend, seed=int(seed))
    ladder = run_failure_ladder(backend=backend, seed=int(seed))
    return {
        "ok": True,
        "passed": bool(driven_payload.get("term_recovery")),
        "benchmark": "latent-gap",
        "backend": backend,
        "target": TARGET,
        "killer_criterion": KILLER_CRITERION,
        "implemented": [
            "SINDy / PDE-FIND library search (sparse_library)",
            "Weak SINDy with spatial IBP and Hanning in time",
            "failure ladder of observation, delay, nonlocal, hidden, missing-I plants",
            "A1-like 1D driven field when I is observed",
        ],
        "missing": list(MISSING),
        "smear": {
            "recovered_local_pde_on_y": bool(smear_payload.get("term_recovery")),
            "lesson": "Fitting F on y=H[u] is not discovering F[u].",
            "equations": (smear_payload.get("best") or {}).get("equations"),
        },
        "a1_driven_observed_I": {
            "recovered": bool(driven_payload.get("term_recovery")),
            "equations": (driven_payload.get("best") or {}).get("equations"),
        },
        "failure_ladder": {
            "passed": ladder.get("passed"),
            "n_rungs": ladder.get("n_rungs"),
            "n_expected_failures": ladder.get("n_expected_failures"),
        },
        "invention_implemented": False,
        "research_gap_open": True,
        "schema_id": SCHEMA_ID,
        "engine_version": VERSION,
        "schema": program_schema(),
        "physical_validation": False,
        "notes": [
            "Latent-field equation discovery is the research direction, not a shipped solver.",
            "Read Brunton 2016, Rudy 2017, Messenger & Bortz 2021, then use this ladder.",
            "Not a subject. Not Heschl's gyrus. physical_validation stays false.",
        ],
    }
