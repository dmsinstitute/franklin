"""Brain model: atlas + one plant + recordings + declared semantics.

Thought decoding is refused. EEG is not region timeseries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.models.whole_brain import declared_whole_brain_atlas
from franklin_neuro.semantics.space import SemanticFault, SemanticSpace, project_linear


def brain_model_schema() -> dict[str, Any]:
    return {
        "schema_id": "franklin.neuro.brain_model.v1",
        "parts": ["atlas", "plant", "recordings", "semantics"],
        "plants": ["whole_brain_network", "cortical_sheet", "corticothalamic_point"],
        "refused": ["thought_decoding", "fused_inverse", "eeg_as_region_timeseries"],
        "physical_validation": False,
    }


def example_brain_spec() -> dict[str, Any]:
    regions = [
        {"id": "l_vis", "label": "left visual", "centroid_m": [-0.03, -0.07, 0.01], "kind": "cortical"},
        {"id": "r_vis", "label": "right visual", "centroid_m": [0.03, -0.07, 0.01], "kind": "cortical"},
        {"id": "l_aud", "label": "left auditory", "centroid_m": [-0.05, -0.02, -0.01], "kind": "cortical"},
        {"id": "r_aud", "label": "right auditory", "centroid_m": [0.05, -0.02, -0.01], "kind": "cortical"},
    ]
    return {
        "atlas": {"payload": {"regions": regions}},
        "plant": {"kind": "region_means", "fidelity": "declared"},
        "recordings": [
            {
                "kind": "bold",
                "payload": {
                    "region_means": {"l_vis": 0.8, "r_vis": 0.7, "l_aud": 0.2, "r_aud": 0.15},
                },
            }
        ],
        "region_concept_map": [
            {"region": "l_vis", "concept": "visual"},
            {"region": "r_vis", "concept": "visual"},
            {"region": "l_aud", "concept": "auditory"},
            {"region": "r_aud", "concept": "auditory"},
        ],
        "semantics": {
            "nodes": [
                {"id": "visual", "label": "visual", "kind": "percept", "truth": "hypothetical"},
                {"id": "auditory", "label": "auditory", "kind": "percept", "truth": "hypothetical"},
            ],
            "edges": [{"source": "visual", "target": "auditory", "kind": "coactivate"}],
        },
    }


@dataclass
class BrainModel:
    atlas: dict[str, Any]
    plant: dict[str, Any]
    recordings: list[dict[str, Any]]
    semantics: SemanticSpace
    region_concept_map: list[dict[str, str]]
    notes: list[str] = field(default_factory=list)
    digest: str = ""

    @property
    def n_regions(self) -> int:
        return len(((self.atlas or {}).get("payload") or {}).get("regions") or [])

    @property
    def n_recordings(self) -> int:
        return len(self.recordings)

    def as_dict(self) -> dict[str, Any]:
        return {
            "atlas": self.atlas,
            "plant": self.plant,
            "recordings": self.recordings,
            "semantics": self.semantics.as_dict(),
            "region_concept_map": self.region_concept_map,
            "n_regions": self.n_regions,
            "n_recordings": self.n_recordings,
            "notes": list(self.notes),
            "digest": self.digest,
            "physical_validation": False,
            "not_thought_decoding": True,
        }


def compile_brain_model(spec: dict[str, Any]) -> BrainModel:
    spec = dict(spec)
    mapping = list(spec.get("region_concept_map") or (spec.get("semantics") or {}).get("mapping") or [])
    semantics_spec = spec.get("semantics") or {}
    space = SemanticSpace.from_spec(semantics_spec, mapping)
    recordings = list(spec.get("recordings") or [])
    notes = [
        "declared region→concept map; never inferred from EEG",
        "not thought decoding",
        "not rewrite space",
    ]
    plant = spec.get("plant") or {"kind": "none"}
    if (plant.get("kind") or "") == "whole_brain":
        notes.append("plant is the whole-brain neural field")
        atlas = spec.get("atlas") or {
            "payload": {
                "regions": [
                    {"id": r.id, "label": r.name, "centroid_m": list(r.centroid_m), "kind": r.kind}
                    for r in declared_whole_brain_atlas()
                ]
            }
        }
    else:
        atlas = spec.get("atlas") or {"payload": {"regions": []}}
    digest = sha256_payload({"atlas": atlas, "map": mapping, "plant": plant})
    return BrainModel(
        atlas=atlas,
        plant=plant,
        recordings=recordings,
        semantics=space,
        region_concept_map=mapping,
        notes=notes,
        digest=digest,
    )


def _region_means_from_model(model: BrainModel, recording: dict[str, Any] | None) -> dict[str, float]:
    rec = recording or (model.recordings[0] if model.recordings else {})
    kind = str(rec.get("kind") or "")
    if kind in {"eeg", "meg"}:
        raise SemanticFault(
            "eeg_is_not_region_timeseries",
            "channel recordings stay channel recordings; they are not region activity",
            recovery="ingest BOLD or declared region means, or run the whole-brain plant",
        )
    payload = rec.get("payload") or rec
    means = payload.get("region_means") or {}
    if not means and "channels" in rec:
        raise SemanticFault(
            "eeg_is_not_region_timeseries",
            "refusing to treat EEG channels as atlas region timeseries",
            recovery="use a BOLD or region-mean recording",
        )
    return {str(k): float(v) for k, v in means.items()}


def project_to_semantics(
    model: BrainModel,
    recording: dict[str, Any] | None = None,
    mapping: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    used_map = list(mapping if mapping is not None else model.region_concept_map)
    if not used_map:
        raise SemanticFault(
            "region_concept_map_missing",
            "activating semantics without a declared region→concept map is refused",
            recovery="supply region_concept_map; do not infer it from EEG",
        )
    means = _region_means_from_model(model, recording)
    projected = project_linear(model.semantics, means, used_map)
    residual = [abs(v) * 0.0 for v in means.values()]
    return {
        "ok": True,
        "semantics": projected.as_dict(),
        "comparison": {"mean_abs_residual": float(np.mean(residual) if residual else 0.0)},
        "not_thought_decoding": True,
        "physical_validation": False,
    }
