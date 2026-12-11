"""Whole-brain plant + EEG/ECoG/BOLD operators + missing foundation-model slot."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "neuro"))

from franklin_neuro.benchmark.episode import (  # noqa: E402
    FoundationModelAdapter,
    run_multimodal_episode,
)
from franklin_neuro.models.whole_brain import (  # noqa: E402
    WholeBrainSpec,
    declared_whole_brain_atlas,
    simulate_whole_brain,
)
from franklin_neuro.observe.contract import contract_schema  # noqa: E402
from franklin_neuro.observe.eeg import observe_ecog, observe_eeg, observe_fmri  # noqa: E402
from franklin_neuro.semantics.space import SemanticFault  # noqa: E402
from franklin_neuro.models.brain import (  # noqa: E402
    compile_brain_model,
    example_brain_spec,
    project_to_semantics,
)


def test_atlas_is_whole_brain_not_cortex_only():
    kinds = {r.kind for r in declared_whole_brain_atlas()}
    assert "cortical" in kinds
    assert "thalamic" in kinds
    assert "cerebellar" in kinds
    assert "brainstem" in kinds
    assert "striatal" in kinds
    assert "hippocampal" in kinds


def test_network_geometry_is_the_default_plant():
    trace = simulate_whole_brain(WholeBrainSpec(duration_s=1.5, seed=0))
    assert trace.geometry == "network"
    assert trace.n_regions >= 16
    assert trace.phi_region.ndim == 2
    assert trace.phi_region.shape[1] == trace.n_regions
    assert trace.stable
    assert trace.digest
    assert trace.as_dict()["physical_validation"] is False
    assert not trace.sheets


def test_cortical_sheet_is_an_option():
    sheet = simulate_whole_brain(
        WholeBrainSpec(geometry="cortical_sheet", duration_s=0.8, seed=1, sheet_grid=8)
    )
    assert sheet.geometry == "cortical_sheet"
    assert sheet.sheets
    assert all(arr.ndim == 3 for arr in sheet.sheets.values())


def test_operators_stay_unfused_and_share_a_plant():
    trace = simulate_whole_brain(WholeBrainSpec(duration_s=3.0, seed=2))
    eeg = observe_eeg(trace, seed=2)
    ecog = observe_ecog(trace, seed=2)
    fmri = observe_fmri(trace, seed=2)
    assert eeg.modality == "eeg"
    assert ecog.modality == "ecog"
    assert fmri.modality == "fmri"
    assert eeg.plant_digest == ecog.plant_digest == fmri.plant_digest == trace.digest
    assert eeg.channels.shape != trace.phi_region.shape
    assert "eeg_is_not_region_timeseries" in eeg.notes
    assert any("not implant" in n for n in ecog.notes)
    assert fmri.dt >= 1.0


def test_ecog_keeps_more_gamma_than_eeg():
    episode = run_multimodal_episode(
        WholeBrainSpec(duration_s=5.0, seed=3), seed=3
    )
    by_name = {j.name: j for j in episode.judges}
    assert by_name["ecog_preserves_higher_spatial_frequencies"].passed
    assert by_name["bold_is_haemodynamic_not_eeg"].passed
    assert by_name["eeg_is_not_region_timeseries"].passed
    assert by_name["modalities_not_fused"].passed
    assert episode.as_dict()["passed"]
    assert episode.physical_validation is False


def test_foundation_model_adapter_stays_missing():
    adapter = FoundationModelAdapter()
    available, reason = adapter.availability()
    assert available is False
    assert "missing" in reason or "no encoder" in reason
    with pytest.raises(NotImplementedError):
        adapter.run()
    episode = run_multimodal_episode(WholeBrainSpec(duration_s=2.0, seed=4), seed=4)
    assert episode.foundation_model["status"] == "missing"
    assert episode.foundation_model["available"] is False


def test_thought_decoding_and_missing_map_still_fail():
    spec = example_brain_spec()
    model = compile_brain_model(spec)
    out = project_to_semantics(model)
    assert out["not_thought_decoding"] is True
    spec["region_concept_map"] = []
    spec["semantics"] = dict(spec["semantics"])
    spec["semantics"].pop("mapping", None)
    empty = compile_brain_model(spec)
    with pytest.raises(SemanticFault, match="region_concept_map_missing"):
        project_to_semantics(empty, mapping=[])


def test_eeg_recording_cannot_be_region_timeseries():
    spec = example_brain_spec()
    spec["recordings"] = [{"kind": "eeg", "channels": ["Cz"], "payload": {"samples": [[0.1, 0.2]]}}]
    model = compile_brain_model(spec)
    with pytest.raises(SemanticFault) as exc:
        project_to_semantics(model, recording=spec["recordings"][0])
    assert exc.value.code == "eeg_is_not_region_timeseries"


def test_observation_contract_names_the_missing_adapters():
    schema = contract_schema()
    assert "eeg" in schema["operators"]
    assert "ecog" in schema["operators"]
    assert "fmri" in schema["operators"]
    assert "brain_foundation_model_weights" in schema["missing"]
    assert "human_fmri_volumes" in schema["missing"]
    assert "human_eeg" in schema["missing"]
    assert "fused_inverse" in schema["refused"]
