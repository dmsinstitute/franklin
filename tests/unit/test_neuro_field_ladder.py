"""Whole-brain field prediction ladder: every stage is a result."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "neuro"))

from franklin_neuro.ladder.fields3d import (  # noqa: E402
    GEOMETRY_LADDER,
    integrate_pde,
    voxel_domain,
)
from franklin_neuro.ladder.forecast import forecast_series  # noqa: E402
from franklin_neuro.ladder.program import (  # noqa: E402
    PAPER_QUESTION,
    program_schema,
    refuse_complete_brain,
    run_stage,
    run_through,
    _ids_through,
)


def test_program_keeps_predictive_rungs_and_adds_the_cognition_bridge():
    schema = program_schema()
    ids = [s["id"] for s in schema["stages"]]
    assert ids[:4] == [1, 2, 3, 4]
    assert ids[ids.index("m1") - 1] == 4
    assert ids[ids.index("m1") + 1] == 5
    assert ids[ids.index("m2") - 1] == 8
    assert ids[ids.index("m2") + 1] == 9
    assert 17 not in ids and 18 not in ids
    assert ids[-1] == 16
    assert schema["paper_stage"] == 3
    assert schema["schema_id"] == "franklin.neuro.brain_field_ladder.v3"
    assert schema["predictive_through"] == 8
    assert schema["cognition_through"] == 16
    assert schema["dividing_line"]["cognition_9_16"]
    assert "semantic structure" in schema["program_arc"]
    assert "complete_brain_model" in schema["refused"]
    assert "thought_encoding" in schema["refused"]
    assert schema["physical_validation"] is False
    assert schema["geometry_ladder"] == list(GEOMETRY_LADDER)


def test_jumping_to_a_complete_brain_is_refused():
    payload = refuse_complete_brain()
    assert payload["refused"] is True
    assert payload["code"] == "complete_brain_model_refused"
    assert run_stage(0)["refused"] is True
    assert run_stage(99)["refused"] is True
    assert run_stage(17)["refused"] is True
    assert run_stage(18)["refused"] is True


def test_synthetic_field_operator_beats_persistence_and_stays_finite():
    result = run_stage(1, seed=0, n=8)
    assert result["ok"]
    assert result["physical_validation"] is False
    assert result["passed"]
    assert result["n_families_beating_persistence"] >= 3
    for row in result["families"]:
        assert row["long_rollout_finite"]
        assert row["generalizes_across_ic"]


def test_future_state_is_the_metric_not_reconstruction():
    result = run_stage(2, seed=1, n=8)
    assert result["not_reconstruction"] is True
    assert result["metric"] == "future_state_rmse"
    names = [row["name"] for row in result["architectures"]]
    assert "local_differential" in names
    assert "fno" in names
    fno = next(row for row in result["architectures"] if row["name"] == "fno")
    assert fno["status"] == "missing"
    assert result["passed"]


def test_fmri_stage_asks_the_paper_question_and_does_not_claim_human_data():
    result = run_stage(3, seed=2, n=8)
    assert result["question"] == PAPER_QUESTION
    assert result["human_fmri"] == "missing"
    assert result["paper_question_on_human_data"] == "missing"
    assert "nifti" in result["missing"] or "human_fmri_volumes" in result["missing"]
    assert result["synthetic_field_beats_parcel"] is True
    assert result["physical_validation"] is False


def test_eeg_and_ecog_are_separate_experiments():
    result = run_stage(4, seed=3, n=8)
    assert result["experiments_separate"] is True
    assert "implant_authoring" in result["refused"]
    assert result["eeg"]["inverse"] == "missing"
    assert result["ecog"]["field_predicts_propagation"]
    assert "not implant" in " ".join(result["notes"]).lower() or any(
        "not implant" in n for n in result["notes"]
    )


def test_hidden_state_beats_markov_on_the_observable():
    result = run_stage(5, seed=4, n=8)
    assert result["hidden_beats_markov"]
    assert result["hidden_rmse"] < result["markov_on_u_rmse"]


def test_geometry_ladder_adds_one_constraint_and_keeps_anatomy_missing():
    result = run_stage(6, seed=5, n=8)
    geos = [row["geometry"] for row in result["ladder"]]
    assert geos[:3] == ["cube", "ellipsoid", "brain_mask"]
    assert "subject_anatomy" in geos
    assert "anisotropic" in geos
    missing = [row for row in result["ladder"] if row.get("missing")]
    assert len(missing) == 2
    assert result["incremental_rmse_drop"]["mask_beats_leaking_cube_operator"]


def test_multimodal_is_two_observation_functions_not_a_concat():
    result = run_stage(7, seed=6, n=8)
    assert result["same_latent_field"] is True
    assert result["concatenated_modalities_are_the_field"] is False
    assert "fused_inverse" in result["refused"]
    assert "thought_decoding" in result["refused"]
    assert result["operators"]["eeg"]["kind"] == "eeg_linear_mix"


def test_inference_recovers_diffusivity_but_refuses_a_brain_theory():
    result = run_stage(8, seed=7, n=8)
    assert result["passed"]
    assert result["relative_error"] < 0.35
    assert "learned_theory_of_whole_brain_dynamics" in result["refused"]


def test_run_through_stage_three_is_a_complete_first_paper_control():
    bundle = run_through(3, seed=0, n=8)
    assert bundle["paper_stage"] == 3
    assert len(bundle["stages"]) == 3
    assert bundle["passed"]
    assert bundle["physical_validation"] is False


def test_run_through_stage_eight_stays_the_predictive_program():
    bundle = run_through(8, seed=0, n=8)
    assert bundle["stage_ids"] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert "m1" not in bundle["stage_ids"]
    assert "m2" not in bundle["stage_ids"]
    assert _ids_through(9) == [1, 2, 3, 4, "m1", 5, 6, 7, 8, "m2", 9]


def test_identifiability_says_a_point_inverse_is_not_a_state():
    result = run_stage("m1", seed=0, n=8)
    assert result["stage"] == "m1"
    assert result["label"] == "M1 identifiability"
    assert result["point_estimate_is_not_enough"]
    assert result["ensemble_forecast_spread"] > 0.0
    assert result["human_inverse"] == "missing"
    assert run_stage("M1", seed=0, n=8)["passed"] == result["passed"]


def test_multi_timescale_rejects_a_single_tau():
    result = run_stage("m2", seed=1, n=8)
    assert result["stage"] == "m2"
    assert result["homogeneous_tau_fails"]
    assert result["rmse"]["z_own_tau"] < result["rmse"]["z_single_tau"]


def test_state_estimation_reports_uncertainty_and_not_human_data():
    result = run_stage(9, seed=2, n=8)
    assert result["uncertainty_std"] > 0.0
    assert result["human_measurements"] == "missing"
    assert "human_eeg" in result["missing"]


def test_generalization_keeps_splits_separate():
    result = run_stage(10, seed=3, n=8)
    assert result["collapsed_into_one_score"] is False
    assert "unseen_time" in result["benchmarks"]
    assert "unseen_subjects" in result["benchmarks"]
    assert result["benchmarks"]["human_cross_subject"]["status"] == "missing"


def test_stimulus_conditioned_needs_exogenous_input():
    result = run_stage(11, seed=4, n=8)
    assert result["held_out_stimulus"] is True
    assert result["rmse"]["autonomous_vs_IB"] > result["rmse"]["oracle_IB"]


def test_plasticity_moves_slow_W():
    result = run_stage(12, seed=5, n=8)
    assert result["plastic_w_moves"]
    assert abs(result["w_plastic"]) > abs(result["w_frozen"])


def test_semantics_is_relational_composition_not_concept_prediction():
    result = run_stage(13, seed=6, n=8)
    assert result["concept_prediction_is_not_the_metric"] is True
    assert result["train_set_classification_is_not_the_metric"] is True
    assert result["thought_decoding"] is False
    assert "thought_decoding" in result["refused"]
    assert result["composition_path_AD"] > result["unseen_f_BC"]
    assert result["embedding_false_friend_BC"] is True
    assert result["W_predicts_unseen_composition"]


def test_learning_prediction_explains_novel_behavior_not_only_a_probe():
    result = run_stage(14, seed=7, n=8)
    assert "experience R" in result["human_criterion"]
    assert result["neural_change_alone_is_not_enough"] is True
    assert result["novel_situation_B_after"] > result["novel_situation_B_without_learning"]
    assert result["never_trained_question_answer"] == "B"
    assert result["delta_W_explains_new_behavior"]


def test_perturbation_is_natural_onset_not_stimulation():
    result = run_stage(15, seed=8, n=8)
    assert result["perturbation"] == "stimulus_onset"
    assert result["stimulation_experiment"] == "missing"
    assert "implant_stimulation" in result["refused"]
    assert result["rmse"]["persistence_delta"] > result["rmse"]["oracle_delta"]


def test_inverse_control_is_a_toy_open_loop_not_an_encoder():
    result = run_stage(16, seed=9, n=8)
    assert result["encoding"] is False
    assert "human_stimulation" in result["refused"]
    assert "thought_encoding" in result["refused"]
    assert result["stimulating_a_semantic_unit_is_not_the_policy"] is True
    assert result["desired_delta_W"]["from"] == "A"
    assert result["achieved_W_with_experience"] > result["achieved_W_by_stimulating_A"]


def test_ellipsoid_is_not_a_subject_brain():
    domain = voxel_domain("ellipsoid", n=8)
    assert domain.mask.any()
    assert not domain.missing
    anatomy = voxel_domain("subject_anatomy", n=8)
    assert anatomy.missing
    with pytest.raises(ValueError, match="missing"):
        integrate_pde(anatomy, "diffusion")


def test_wave_field_operator_is_not_a_copy_of_the_last_frame():
    series = integrate_pde(voxel_domain("ellipsoid", n=8), "wave", seed=0, n_steps=32)
    report = forecast_series(series)
    assert report.field_beats_persistence
    assert report.as_dict()["not_reconstruction"]
    assert np.isfinite(list(report.rmse.values())).all()
