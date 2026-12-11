"""Hashed observation contract. Three modalities, never fused."""

from __future__ import annotations

from typing import Any, Literal

SCHEMA_ID = "franklin.neuro.observation_contract.v1"

Modality = Literal["eeg", "ecog", "fmri"]


def contract_schema() -> dict[str, Any]:
    return {
        "schema_id": SCHEMA_ID,
        "plant": {
            "kind": "whole_brain_neural_field",
            "geometry": ["network", "cortical_sheet", "hybrid"],
            "physical_validation": False,
        },
        "operators": {
            "eeg": "analytic 3-sphere cortical lead field",
            "ecog": "cortical-surface kernel, no skull; observation only",
            "fmri": "canonical HRF on regional masses",
        },
        "refused": [
            "fused_inverse",
            "thought_decoding",
            "eeg_as_region_timeseries",
            "implant_authoring",
            "physical_validation",
        ],
        "missing": [
            "edf",
            "fif",
            "nifti",
            "simnibs",
            "tvb",
            "balloon_windkessel",
            "brain_foundation_model_weights",
            "fno_weights",
            "human_fmri_volumes",
            "human_eeg",
            "subject_mri",
            "dti_connectome",
        ],
    }
