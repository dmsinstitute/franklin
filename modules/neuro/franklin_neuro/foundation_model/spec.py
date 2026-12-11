"""Multiscale Brain Foundation Model.

The program is the scale hierarchy: molecular ↔ cell ↔ circuit ↔
regional field ↔ whole-brain field, with coarse-graining C, lift A,
and coefficient map G. Experiment 0 is the first experiment (top-level
field on a cube). ``physical_validation`` stays false.
"""

from __future__ import annotations

from typing import Any

WORKING_NAME = "Multiscale Brain Foundation Model"
ABBREV = "MBFM"
LITERATURE_TERM = "Brain Foundation Model"
LITERATURE_ABBREV = "BFM"
SCHEMA_ID = "franklin.neuro.foundation_model.experiment0.v1"
ADAPTER_SCHEMA_ID = "franklin.neuro.foundation_model.v1"
MODULE_PATH = "franklin_neuro.foundation_model"

SCIENTIFIC_STATUS = (
    "HYPOTHESIZED",
    "SYNTHETICALLY_VALIDATED",
    "PREDICTIVELY_SUPPORTED",
    "CROSS_SUBJECT_SUPPORTED",
    "PERTURBATIONALLY_SUPPORTED",
    "BIOLOGICALLY_IDENTIFIED",
)

SUCCESS_LEVELS = {
    1: "Learn a field operator that predicts better than conventional baselines.",
    2: "Learn a shared operator across subjects.",
    3: "Infer latent state from heterogeneous measurements.",
    4: "Compress the operator into stable, interpretable equations.",
    5: "Replicate equation terms and coefficient fields across datasets.",
    6: "Predict responses to interventions.",
    7: "Identify equation variables/terms with biological mechanisms.",
    8: "Explain field coefficients from lower-scale composition via G.",
}

SCALE_LEVELS: tuple[dict[str, str], ...] = (
    {
        "id": "molecular",
        "state": "z_molecular",
        "operator": "F_molecular",
        "role": "genes, proteins, receptors → cell properties",
    },
    {
        "id": "cell",
        "state": "z_cell",
        "operator": "F_cell",
        "role": "single-cell dynamics; patch clamp / transcriptomic priors",
    },
    {
        "id": "circuit",
        "state": "z_circuit",
        "operator": "F_circuit",
        "role": "microcircuit; C coarse-grains cells; Neuropixels / 2P / EM",
    },
    {
        "id": "regional_field",
        "state": "u_region",
        "operator": "F_field",
        "role": "mesoscale field; iEEG / ECoG",
    },
    {
        "id": "whole_brain_field",
        "state": "u_brain",
        "operator": "F_wholebrain",
        "role": "top-level neural-field equations; EEG / MEG / fMRI observe this level",
    },
)

COUPLING = {
    "up": (
        "C: z_cell → effective circuit variables",
        "A: circuit properties → whole-brain field coefficients and sources",
    ),
    "down": (
        "u_brain → local gain / modulation → z_circuit → z_cell",
    ),
    "bidirectional": True,
    "notes": [
        "Coupled dynamical levels, not 10^11 explicit neurons.",
        "Global state modulates cells; cells generate population dynamics.",
    ],
}

EVIDENCE_BY_SCALE: tuple[dict[str, str], ...] = (
    {"scale": "molecular", "evidence": "genes/proteins", "informs": "cell properties"},
    {"scale": "cell", "evidence": "patch clamp", "informs": "single-cell dynamics"},
    {"scale": "cell", "evidence": "spatial transcriptomics / cell foundation models", "informs": "cell-type priors"},
    {"scale": "synapse", "evidence": "EM / connectomics", "informs": "synaptic statistics p(W|x, cell type, region)"},
    {"scale": "circuit", "evidence": "Neuropixels / 2P", "informs": "population dynamics"},
    {"scale": "regional_field", "evidence": "iEEG / ECoG", "informs": "mesoscale dynamics"},
    {"scale": "whole_brain_field", "evidence": "EEG / MEG / fMRI", "informs": "whole-brain field via H_q"},
)

COEFFICIENT_MAP = {
    "name": "G",
    "maps_from": (
        "cell composition",
        "receptors",
        "microcircuit architecture",
        "synaptic statistics p(W|x, cell type, region)",
    ),
    "maps_to": ("a(x)", "D(x)", "b(x)", "effective time constants", "E/I coupling"),
    "notes": [
        "Macroscopic recordings determine effective synaptic quantities, not {W_ij}.",
        "a(x), D(x), b(x) are outputs of G, not free independent fields.",
    ],
}

EXPERIMENTS: tuple[dict[str, str], ...] = (
    {
        "id": "experiment_0",
        "name": "synthetic_field_discovery",
        "scale": "whole_brain_field",
        "question": "Recover a known coupled (u, W) field on a cube.",
    },
    {
        "id": "experiment_1",
        "name": "nonlocal_kernel",
        "scale": "whole_brain_field",
        "question": "Does a delayed kernel K(x,x') close the residual a local PDE leaves?",
    },
    {
        "id": "experiment_2",
        "name": "spatial_coefficient_fields",
        "scale": "whole_brain_field",
        "question": "Shared law + θ(x) vs a different equation per region.",
    },
    {
        "id": "experiment_3",
        "name": "multimodal_observers",
        "scale": "whole_brain_field",
        "question": "Same latent plant through dense, sparse, EEG-like, and fMRI-like H_q.",
    },
    {
        "id": "experiment_4",
        "name": "coefficient_map_G",
        "scale": "circuit_to_field",
        "question": "Do a(x), D(x), b(x) come from G(composition, receptors, architecture, synaptic stats)?",
    },
    {
        "id": "experiment_5",
        "name": "coarse_graining",
        "scale": "cell_to_circuit",
        "question": "Does C[z_cell] recover circuit variables that A maps into the field?",
    },
    {
        "id": "experiment_6",
        "name": "downward_modulation",
        "scale": "field_to_cell",
        "question": "Does u_brain set local gain that changes z_circuit and z_cell?",
    },
)

REFUSED = (
    "complete_brain_model",
    "thought_decoding",
)


def program_schema() -> dict[str, Any]:
    return {
        "ok": True,
        "schema_id": SCHEMA_ID,
        "adapter_schema_id": ADAPTER_SCHEMA_ID,
        "working_name": WORKING_NAME,
        "abbrev": ABBREV,
        "literature_term": LITERATURE_TERM,
        "literature_abbrev": LITERATURE_ABBREV,
        "module": MODULE_PATH,
        "status": "research_implementation",
        "first_experiment": "experiment_0",
        "primary_metric": "future_rmse",
        "scientific_status_labels": list(SCIENTIFIC_STATUS),
        "success_levels": SUCCESS_LEVELS,
        "scale_levels": [dict(row) for row in SCALE_LEVELS],
        "coupling": COUPLING,
        "evidence_by_scale": [dict(row) for row in EVIDENCE_BY_SCALE],
        "coefficient_map": COEFFICIENT_MAP,
        "experiments": [dict(row) for row in EXPERIMENTS],
        "refused": list(REFUSED),
        "physical_validation": False,
        "notes": [
        "Novelty target: automated discovery of a multiscale whole-brain neural-field dynamical system. Not 'first to learn brain equations'.",
        "Adjacent, narrower: Kashyap et al. 2025 (Nat Commun) ROI-level network ODEs from HCP fMRI; Omejc et al. 2026 (PLOS Comput Biol, ENEEGMA) grammar search on single-node EEG, whole-brain/PDE left as future work.",
        "This package recovers a known synthetic field and hierarchy (experiments 0–6). That is not yet the discovery claim.",
        "BFM in the literature is a pretrained model over recordings; this program is mechanistic operators at every scale.",
        "Effective synaptic statistics, not one parameter per biological synapse.",
        "W is a latent learned-state field until identified.",
    ],
    }
