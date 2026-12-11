"""Pure Relational Dynamical Motif Learner — program spec (v0.1).

Hypothesis under test, not a result: recursive whole-greater-than-parts
RCD on relationalized data is sufficient for motif discovery.

``physical_validation`` stays false. The data-consistency functional is
provisional, not derived from the axioms.
"""

from __future__ import annotations

from typing import Any

VERSION = "0.1.0"
SCHEMA_ID = "franklin.relational_motifs.v0.1"
MODULE_PATH = "physical_agent.relational_motifs"


def program_schema() -> dict[str, Any]:
    return {
        "schema_id": SCHEMA_ID,
        "engine_version": VERSION,
        "working_name": "Pure Relational Dynamical Motif Learner",
        "hypothesis": (
            "data → pure relations → high-RCD motifs → motifs of motifs"
        ),
        "primary_criterion": "delta_RCD = RCD(M) - sum RCD(parts) > 0",
        "rcd": "(sum_v |R(v)| - |E|) / |E|",
        "rewrites": ["merge", "diverge"],
        "no_domain_primitives": [
            "object",
            "image",
            "time series",
            "stock",
            "neuron",
            "spatial coordinate",
            "feature",
            "modality",
        ],
        "open_problem": (
            "exact form of G ~ D / Φ(M;D). Current stand-in is a "
            "rewrite-trace permutation-null license."
        ),
        "consistency_functional": "provisional_rewrite_trace_license",
        "search": "greedy licensed agglomeration, not subgraph enumeration",
        "benchmarks": ["latent", "hierarchy", "transfer"],
        "neural_network": False,
        "physical_validation": False,
        "invention_implemented": True,
        "invention_note": (
            "v0.1 encoder + greedy ΔRCD search exists. Axiom-derived Φ "
            "does not. Strongest hypothesis is not established."
        ),
        "not_the_claim": [
            "general intelligence solved",
            "world model trained",
            "objects recovered in the world",
            "brain motifs identified",
        ],
    }
