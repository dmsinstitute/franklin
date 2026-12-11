"""Franklin Model Discovery Engine — program spec (v0.2).

Novelty target (unchanged): automated discovery of a multiscale
whole-brain neural-field dynamical system is still open. This engine is
the general scientific capability underneath that claim: search over
model *structure*, not only parameters inside a fixed network.

v0.1 recovered synthetic Euler plants that look like the SINDy /
PDE-FIND assumptions (observe u, known coordinates, local PDE, small
library). v0.2 keeps that gate and adds:

* Weak SINDy with spatial integration by parts (do not form u_xx)
* a failure ladder where those assumptions break
* a named latent-field program that is *not* implemented as a solver

    {y_m(t), I(t)} → û(x,t) → F̂

Adjacent, narrower results: Kashyap et al. 2025 (ROI network ODEs from
fMRI); Omejc et al. 2026 ENEEGMA (single-node EEG grammar search).

``physical_validation`` stays false on synthetic recovery.
"""

from __future__ import annotations

from typing import Any

VERSION = "0.2.0"
SCHEMA_ID = "franklin.model_discovery.v0.2"
MODULE_PATH = "physical_agent.model_discovery"
WORKING_NAME = "Franklin Model Discovery Engine"

SCIENTIFIC_STATUS = (
    "PROPOSED",
    "SYNTHETICALLY_RECOVERED",
    "EMPIRICALLY_FITTED",
    "HELD_OUT_VALIDATED",
    "CROSS_CONDITION_VALIDATED",
    "INTERVENTIONALLY_VALIDATED",
    "MECHANISTICALLY_IDENTIFIED",
)

MODEL_CLASSES_V01 = ("ode", "pde_field")
MODEL_CLASSES_LATER = (
    "sde",
    "dde",
    "dae",
    "graph",
    "hybrid",
    "agent_environment",
    "multiscale",
)

SEARCH_BACKENDS = (
    "sparse_library",
    "symbolic_regression",
    "evolutionary",
    "beam",
    "bayesian",
    "grammar",
    "program_synthesis",
    "weak_sindy",
    "learned_proposal",
)

NOVELTY = (
    "automated discovery of a multiscale whole-brain neural-field "
    "dynamical system"
)

LATENT_FIELD_TARGET = "{y_m(t), I(t)} → û(x,t) → F̂"

BASELINE_PAPERS = (
    "Brunton, Proctor & Kutz 2016, PNAS — SINDy",
    "Rudy et al. 2017 — PDE-FIND",
    "Messenger & Bortz 2021 — Weak SINDy for PDEs",
)


def program_schema() -> dict[str, Any]:
    return {
        "ok": True,
        "schema_id": SCHEMA_ID,
        "working_name": WORKING_NAME,
        "version": VERSION,
        "module": MODULE_PATH,
        "primary_output": "validated executable model of the observed system",
        "primary_loop": "propose → fit → simulate → score → modify",
        "model_classes_v0_1": list(MODEL_CLASSES_V01),
        "model_classes_later": list(MODEL_CLASSES_LATER),
        "search_backends": list(SEARCH_BACKENDS),
        "scientific_status_labels": list(SCIENTIFIC_STATUS),
        "novelty": NOVELTY,
        "not_the_claim": "first to learn brain equations",
        "latent_field_target": LATENT_FIELD_TARGET,
        "invention_implemented": False,
        "baseline_papers": list(BASELINE_PAPERS),
        "killer_criterion": (
            "held-out trajectories, stimuli, and initial conditions; "
            "then the same law across subjects"
        ),
        "physical_validation": False,
        "notes": [
            "v0.1: ingest, ODE/PDE sparse discovery, held-out ranking, hashed artifacts.",
            "v0.2: Weak SINDy IBP, failure ladder, A1-like driven field, named latent-field gap.",
            "BFM is the neuroscience domain application, not a separate engine.",
            "PhysIDE consumes discovered models; it does not have to know all physics in advance.",
            "Library SINDy is the baseline, not the brain solution.",
        ],
    }
