"""Whole-brain field program: predictive rungs 1–8, cognition bridge 9–16.

Each stage produces a useful hashed result. Jumping to a complete brain
model is refused. The first paper is stage 3. Stages 9–16 ask whether
the field contains and updates a world model. Methodological rungs are
named M1 (identifiability, after observation models) and M2 (timescales,
before cognition) rather than numbered 17/18.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.ladder.fields3d import (
    FAMILIES,
    GEOMETRY_LADDER,
    MISSING_GEOMETRIES,
    FamilyKind,
    integrate_pde,
    masked_laplacian,
    voxel_domain,
)
from franklin_neuro.ladder.forecast import (
    MISSING_ARCHITECTURES,
    FieldSeries,
    electrode_propagation_rmse,
    fit_local_operator,
    forecast_series,
    observe_bold_volume,
    observe_eeg_mix,
    observe_sparse_electrodes,
    operator_record,
    persistence_rollout,
    rollout_operator,
)

PAPER_QUESTION = (
    "Can a learned continuous 3D brain-field dynamical model predict "
    "unseen human brain activity better than parcel-based and latent-state models?"
)

SCHEMA_ID = "franklin.neuro.brain_field_ladder.v3"

PROGRAM_ARC = (
    "field dynamics → state estimation → generalization → "
    "input-conditioned dynamics → plasticity → semantic structure → "
    "learning → causal intervention"
)

PREDICTIVE_THROUGH = 8
COGNITION_THROUGH = 16
M1_IDENTIFIABILITY = "m1"
M2_TIMESCALES = "m2"

DIVIDING_LINE = {
    "predictive_1_8": "Does the brain behave like this predictive field?",
    "cognition_9_16": "Does that field contain and update a world model?",
}


@dataclass(frozen=True)
class StageSpec:
    id: int | str
    name: str
    question: str
    produces: str
    modality: str
    phase: str = "predictive"
    order: float = 0.0
    label: str = ""
    missing: tuple[str, ...] = ()
    refused: tuple[str, ...] = ()


STAGES: tuple[StageSpec, ...] = (
    StageSpec(
        1,
        "synthetic_fields",
        "Does a learned field operator F_θ recover unseen future states of known 3D PDEs?",
        "hashed synthetic 3D snapshots + F_θ vs persistence on held-out rollouts",
        "synthetic",
        missing=MISSING_ARCHITECTURES,
    ),
    StageSpec(
        2,
        "field_representation",
        "Does scoring future-state prediction, not reconstruction, separate field architectures?",
        "architecture table: local differential (runnable) vs FNO/conv3d/GNN/Neural ODE (missing)",
        "synthetic",
        missing=MISSING_ARCHITECTURES,
        refused=("reconstruction_as_success",),
    ),
    StageSpec(
        3,
        "fmri_baseline",
        PAPER_QUESTION,
        "field vs parcel vs persistence on synthetic BOLD volumes; human NIfTI stays missing",
        "fmri",
        missing=("human_fmri_volumes", "nifti", "hcp", "latent_neural_ode"),
    ),
    StageSpec(
        4,
        "electrophysiology",
        "Do EEG and ECoG, as separate experiments, test fast field dynamics?",
        "ECoG sparse-wave prediction (runnable); EEG inverse / joint H learning missing",
        "eeg_ecog",
        missing=("source_reconstructed_eeg", "joint_leadfield_learning", "edf", "fif"),
        refused=("implant_authoring", "fused_eeg_ecog"),
    ),
    StageSpec(
        5,
        "hidden_state",
        "Is ∂t u = F(u) enough, or do hidden coupled fields improve forecasts?",
        "Markov-on-u vs coupled (u,v) operator on an oscillatory plant",
        "synthetic",
    ),
    StageSpec(
        6,
        "geometry_ablation",
        "Which anatomical details actually improve prediction when added one at a time?",
        "cube → ellipsoid → brain_mask incremental RMSE; subject anatomy and DTI missing",
        "synthetic",
        missing=MISSING_GEOMETRIES,
    ),
    StageSpec(
        7,
        "multimodal_field",
        "Can EEG and fMRI be observation functions of one latent field rather than a concat?",
        "y_EEG = H_EEG[u], y_fMRI = H_fMRI[u] on one hashed plant; concat is not the field",
        "eeg_fmri",
        missing=("human_paired_eeg_fmri",),
        refused=("concatenating_modalities_is_the_field", "fused_inverse", "thought_decoding"),
    ),
    StageSpec(
        8,
        "scientific_inference",
        "What did a reliable F_θ learn — scales, modes, effective PDE terms?",
        "effective diffusivity recovered on synthetic diffusion; a theory of brain dynamics stays refused",
        "synthetic",
        refused=("learned_theory_of_whole_brain_dynamics",),
    ),
    StageSpec(
        "m1",
        "identifiability",
        "Do many hidden fields explain the same y=Hu, so a point û is not a state?",
        "null-space ensemble spread of forecasts that fit the same observations",
        "methodological",
        phase="methodological",
        order=4.5,
        label="M1 identifiability",
        missing=("bayesian_field_filter", "human_eeg_state_estimation"),
    ),
    StageSpec(
        "m2",
        "multi_timescale",
        "Can EEG milliseconds, BOLD seconds, and plasticity share one homogeneous τ?",
        "per-timescale AR vs a single τ fitted on fast u",
        "methodological",
        phase="methodological",
        order=8.5,
        label="M2 timescales",
        missing=("minutes_to_years_plasticity_recordings",),
    ),
    StageSpec(
        9,
        "state_estimation",
        "Can y_{0:t} recover û(t) with uncertainty, so a human recording can initialise a rollout?",
        "synthetic causal filter + bootstrap spread; human measurements missing",
        "eeg",
        phase="cognition",
        order=9.0,
        missing=("human_eeg", "human_fmri", "particle_filter"),
    ),
    StageSpec(
        10,
        "generalization",
        "Does the field predict unseen time, trials, stimuli, sessions, and subjects as separate splits?",
        "named benchmarks that are not collapsed into one score; human cross-subject missing",
        "synthetic",
        phase="cognition",
        order=10.0,
        missing=("human_cross_subject", "human_cross_session", "held_out_task_stimuli"),
    ),
    StageSpec(
        11,
        "stimulus_conditioned",
        "Does ∂t u = F(u, I) predict a held-out stimulus that an autonomous F(u) cannot?",
        "held-out spatial input I_B vs autonomous and wrong-I plants",
        "synthetic",
        phase="cognition",
        order=11.0,
        missing=("naturalistic_stimulus_set", "word_embeddings_as_I"),
    ),
    StageSpec(
        12,
        "slow_plasticity",
        "Is W a slow world-model state, ∂t W = L(u,W,I), distinct from fast u?",
        "Hebbian W moves under I; a frozen-W twin cannot",
        "synthetic",
        phase="cognition",
        order=12.0,
        missing=("multi_day_learning_recordings",),
    ),
    StageSpec(
        13,
        "semantic_structure",
        "Does typed world-model structure predict unseen relations and compositions — not concept labels?",
        "learn f(A,B), f(A,C), g(B,D); predict f∘g(A,D); reject embedding false-friends such as f(B,C)",
        "semantics",
        phase="cognition",
        order=13.0,
        missing=("human_relational_generalization", "held_out_natural_language_relations"),
        refused=("thought_decoding", "eeg_to_concept_without_declared_map"),
    ),
    StageSpec(
        14,
        "learning_prediction",
        "After W_before —experience R→ W_after, does predicted ΔW explain new behavior, not only a bigger A-probe?",
        "novel situation never in training plus an untrained question readout; neural-only change is not enough",
        "synthetic",
        phase="cognition",
        order=14.0,
        missing=("human_learning_study", "behavioral_generalization_after_learning"),
    ),
    StageSpec(
        15,
        "perturbational_validation",
        "Does a natural perturbation (stimulus onset) produce a predicted Δu that persistence cannot?",
        "stimulus-onset delta vs persistence; TMS/seizure/sleep and implants missing or refused",
        "synthetic",
        phase="cognition",
        order=15.0,
        missing=("tms", "seizure_transitions", "sleep_transitions"),
        refused=("implant_stimulation",),
    ),
    StageSpec(
        16,
        "inverse_control",
        "Can a desired ΔW be mapped to an experience/control trajectory — not stimulation of a semantic unit?",
        "toy-plant trajectory writes the target relation; stimulating a concept is not the policy",
        "synthetic",
        phase="cognition",
        order=16.0,
        missing=("safe_stimulation_policy", "human_encoder", "ethics_review"),
        refused=("implant_authoring", "human_stimulation", "thought_encoding", "medical_device"),
    ),
)


def _stage_order(spec: StageSpec) -> float:
    if spec.order:
        return spec.order
    if isinstance(spec.id, (int, float)):
        return float(spec.id)
    raise TypeError(f"stage {spec.id!r} needs an explicit order")


def parse_stage_id(stage: int | str) -> int | str:
    """Accept 1..16, 'm1'/'M1', or 'm2'. Integers 17/18 are not aliases."""

    if isinstance(stage, bool):
        raise TypeError("bool is not a stage id")
    if isinstance(stage, int):
        return int(stage)
    s = str(stage).strip().lower()
    if s in {"m1", "identifiability"}:
        return M1_IDENTIFIABILITY
    if s in {"m2", "multi_timescale", "timescales", "multi-timescale"}:
        return M2_TIMESCALES
    if s.isdigit() or (s.startswith("-") and s[1:].isdigit()):
        return int(s)
    return s


def _stage_payload(spec: StageSpec) -> dict[str, Any]:
    return {
        "id": spec.id,
        "name": spec.name,
        "label": spec.label or spec.name,
        "question": spec.question,
        "produces": spec.produces,
        "modality": spec.modality,
        "phase": spec.phase,
        "order": _stage_order(spec),
        "missing": list(spec.missing),
        "refused": list(spec.refused),
    }


def program_schema() -> dict[str, Any]:
    ordered = sorted(STAGES, key=_stage_order)
    return {
        "schema_id": SCHEMA_ID,
        "paper_question": PAPER_QUESTION,
        "paper_stage": 3,
        "predictive_through": PREDICTIVE_THROUGH,
        "cognition_through": COGNITION_THROUGH,
        "program_arc": PROGRAM_ARC,
        "dividing_line": dict(DIVIDING_LINE),
        "methodological": {
            M1_IDENTIFIABILITY: "identifiability after observation models",
            M2_TIMESCALES: "multi-timescale before cognition",
        },
        "plant": "continuous 3D neural field; autonomous F(u) through stage 8, then F(u,I) and slow W",
        "geometry_ladder": list(GEOMETRY_LADDER),
        "pde_families": list(FAMILIES),
        "stages": [_stage_payload(s) for s in ordered],
        "refused": [
            "complete_brain_model",
            "jump_to_multimodal_without_single_modality",
            "thought_decoding",
            "implant_authoring",
            "human_stimulation",
            "thought_encoding",
            "physical_validation",
        ],
        "missing": sorted(
            {
                "fno_weights",
                "conv3d_weights",
                "human_fmri_volumes",
                "human_eeg",
                "subject_mri",
                "dti_connectome",
                "source_reconstructed_eeg",
                "balloon_windkessel",
                "tvb",
                "human_cross_subject",
                "human_learning_study",
                "safe_stimulation_policy",
            }
        ),
        "not_the_dms_cube_env": (
            "neural_field_env is an agentic PDE on a cube with named I/O faces; "
            "this ladder is future-state prediction of a whole-brain field"
        ),
        "physical_validation": False,
    }


def refuse_complete_brain() -> dict[str, Any]:
    return {
        "ok": True,
        "refused": True,
        "code": "complete_brain_model_refused",
        "detail": (
            "every stage can produce a useful result; there is no complete "
            "brain model to run. Stages 1–8 identify a field; 9–16 are the "
            "cognition bridge; none of them is a complete brain. Start at stage 1."
        ),
        "paper_question": PAPER_QUESTION,
        "program_arc": PROGRAM_ARC,
        "schema_id": SCHEMA_ID,
        "physical_validation": False,
    }


def _stage_envelope(spec: StageSpec, body: dict[str, Any], notes: list[str]) -> dict[str, Any]:
    payload = {
        "schema_id": SCHEMA_ID,
        "stage": spec.id,
        "name": spec.name,
        "label": spec.label or spec.name,
        "question": spec.question,
        "produces": spec.produces,
        "paper_question": PAPER_QUESTION,
        "program_arc": PROGRAM_ARC,
        "notes": notes,
        "physical_validation": False,
        **body,
    }
    payload["digest"] = sha256_payload(
        {k: payload[k] for k in ("stage", "name", "passed", "rmse") if k in payload}
        | {"detail": body.get("detail", ""), "seed": body.get("seed", 0)}
    )
    payload["ok"] = True
    return payload


def _run_stage1(*, seed: int, n: int) -> dict[str, Any]:
    spec = STAGES[0]
    families: tuple[FamilyKind, ...] = FAMILIES
    domain = voxel_domain("ellipsoid", n=n)
    rows = []
    for family in families:
        series = integrate_pde(domain, family, seed=seed, n_steps=36, dt=0.05)
        ic_b = integrate_pde(domain, family, seed=seed + 17, n_steps=36, dt=0.05)
        a = forecast_series(series)
        b = forecast_series(ic_b)
        rows.append(
            {
                "family": family,
                "rmse": a.rmse,
                "field_beats_persistence": a.field_beats_persistence,
                "generalizes_across_ic": b.field_beats_persistence,
                "long_rollout_finite": a.long_rollout_finite and b.long_rollout_finite,
                "digest": series.digest,
            }
        )
    n_ok = sum(1 for row in rows if row["field_beats_persistence"] and row["long_rollout_finite"])
    passed = n_ok >= 3 and all(row["long_rollout_finite"] for row in rows)
    return _stage_envelope(
        spec,
        {
            "passed": passed,
            "seed": seed,
            "geometry": "ellipsoid",
            "families": rows,
            "n_families_beating_persistence": n_ok,
            "operator": operator_record(),
            "missing": list(spec.missing),
            "rmse": {row["family"]: row["rmse"]["field"] for row in rows},
        },
        [
            "architecture proven on synthetic 3D fields before neuroscience",
            "a synthetic win is not the paper result on human fMRI",
            *domain.notes,
        ],
    )


def _run_stage2(*, seed: int, n: int) -> dict[str, Any]:
    spec = STAGES[1]
    series = integrate_pde(voxel_domain("ellipsoid", n=n), "wave", seed=seed, n_steps=36)
    report = forecast_series(series)
    table = [
        {"name": "persistence", "status": "runnable", "rmse": report.rmse["persistence"]},
        {"name": "voxel_ar1", "status": "runnable", "rmse": report.rmse["voxel_ar1"]},
        {"name": "parcel_ar1", "status": "runnable", "rmse": report.rmse["parcel_ar1"]},
        {
            "name": "local_differential",
            "status": "runnable",
            "form": "F_θ(u, ∇²u)",
            "rmse": report.rmse["field"],
        },
        *report.missing,
    ]
    return _stage_envelope(
        spec,
        {
            "passed": bool(report.field_beats_persistence) and bool(report.as_dict()["not_reconstruction"]),
            "seed": seed,
            "architectures": table,
            "metric": "future_state_rmse",
            "not_reconstruction": True,
            "rmse": report.rmse,
            "refused": list(spec.refused),
            "missing": list(spec.missing),
        },
        report.notes,
    )


def _run_stage3(*, seed: int, n: int) -> dict[str, Any]:
    spec = STAGES[2]
    neural = integrate_pde(
        voxel_domain("ellipsoid", n=n), "wave", seed=seed, n_steps=48, dt=0.05
    )
    bold = observe_bold_volume(neural, tr_stride=3)
    report = forecast_series(bold, train_frac=0.65)
    synthetic_yes = report.field_beats_parcel and report.field_beats_persistence
    return _stage_envelope(
        spec,
        {
            "passed": synthetic_yes,
            "seed": seed,
            "synthetic_field_beats_parcel": report.field_beats_parcel,
            "synthetic_field_beats_persistence": report.field_beats_persistence,
            "human_fmri": "missing",
            "paper_question_on_human_data": "missing",
            "rmse": report.rmse,
            "missing": list(spec.missing),
            "detail": (
                "synthetic BOLD: spatial field "
                + ("improves" if synthetic_yes else "does not improve")
                + " held-out prediction vs parcels; human volumes are not bound"
            ),
        },
        [
            "stage 3 is the first paper on human data; this run is the synthetic control",
            "wave plant: haemodynamic blur keeps spatial structure that parcels destroy",
            "NIfTI / HCP adapter stays missing",
            *bold.notes,
        ],
    )


def _run_stage4(*, seed: int, n: int) -> dict[str, Any]:
    spec = STAGES[3]
    series = integrate_pde(voxel_domain("ellipsoid", n=n), "wave", seed=seed, n_steps=40)
    train_end = 28
    weights = fit_local_operator(series, train_end)
    horizon = series.n_times - 1 - train_end
    field = rollout_operator(
        series.u[train_end], weights, horizon, series.dx, series.mask
    )
    persist = persistence_rollout(series.u[train_end], horizon)
    ecog = observe_sparse_electrodes(series, n_sites=8, seed=seed)
    sites = np.asarray(ecog["sites"])
    held = FieldSeries(
        u=series.u[train_end:],
        dt=series.dt,
        dx=series.dx,
        mask=series.mask,
        geometry=series.geometry,
        family=series.family,
        seed=series.seed,
        notes=[],
        digest=series.digest,
    )
    field_rmse = electrode_propagation_rmse(held, field, sites)
    persist_rmse = electrode_propagation_rmse(held, persist, sites)
    eeg = observe_eeg_mix(series, n_channels=19, seed=seed)
    eeg.pop("y", None)
    eeg.pop("mixing", None)
    ecog_out = {k: v for k, v in ecog.items() if k != "traces"}
    passed = field_rmse < persist_rmse
    return _stage_envelope(
        spec,
        {
            "passed": passed,
            "seed": seed,
            "ecog": {
                **ecog_out,
                "field_site_rmse": field_rmse,
                "persistence_site_rmse": persist_rmse,
                "field_predicts_propagation": passed,
            },
            "eeg": {
                **eeg,
                "inverse": "missing",
                "joint_H": "missing",
            },
            "experiments_separate": True,
            "rmse": {"ecog_field": field_rmse, "ecog_persistence": persist_rmse},
            "missing": list(spec.missing),
            "refused": list(spec.refused),
        },
        [
            "EEG and ECoG are separate experiments on the same plant",
            "ECoG is observation-eval, not implant authoring",
            *ecog["notes"],
            *eeg["notes"],
        ],
    )


def _fit_markov_u(series: FieldSeries, train_end: int) -> np.ndarray:
    """Fit F(u) using only channel 0 — the Markov-on-observables ablation."""

    mono = FieldSeries(
        u=series.u[:, :1],
        dt=series.dt,
        dx=series.dx,
        mask=series.mask,
        geometry=series.geometry,
        family=series.family,
        seed=series.seed,
        notes=series.notes,
        digest=series.digest,
    )
    return fit_local_operator(mono, train_end)


def _run_stage5(*, seed: int, n: int) -> dict[str, Any]:
    spec = STAGES[4]
    series = integrate_pde(
        voxel_domain("ellipsoid", n=n), "oscillator", seed=seed, n_steps=40, dt=0.05
    )
    train_end = 28
    horizon = series.n_times - 1 - train_end
    hidden_w = fit_local_operator(series, train_end)
    markov_w = _fit_markov_u(series, train_end)
    u0 = series.u[train_end]
    hidden = rollout_operator(u0, hidden_w, horizon, series.dx, series.mask)
    markov = rollout_operator(u0[:1], markov_w, horizon, series.dx, series.mask)
    truth = series.u[train_end:, 0]
    def rmse(pred_u0: np.ndarray) -> float:
        n_t = min(pred_u0.shape[0], truth.shape[0])
        err = (pred_u0[:n_t] - truth[:n_t])[:, series.mask]
        return float(np.sqrt(np.mean(err ** 2)))
    hidden_rmse = rmse(hidden[:, 0])
    markov_rmse = rmse(markov[:, 0])
    passed = hidden_rmse < markov_rmse
    return _stage_envelope(
        spec,
        {
            "passed": passed,
            "seed": seed,
            "hidden_rmse": hidden_rmse,
            "markov_on_u_rmse": markov_rmse,
            "hidden_beats_markov": passed,
            "rmse": {"hidden": hidden_rmse, "markov_u": markov_rmse},
            "notes_biology": (
                "hidden channels are uninterpreted (could be excitability / "
                "inhibition / neuromodulation); no biological label is assigned"
            ),
        },
        [
            "observable field is not assumed Markovian",
            "hidden fields are extra channels, not named biology",
        ],
    )


def _run_stage6(*, seed: int, n: int) -> dict[str, Any]:
    spec = STAGES[5]
    family: FamilyKind = "wave"
    rows = []
    for geometry in ("cube", "ellipsoid", "brain_mask"):
        domain = voxel_domain(geometry, n=n)  # type: ignore[arg-type]
        series = integrate_pde(domain, family, seed=seed, n_steps=36)
        report = forecast_series(series)
        rows.append(
            {
                "geometry": geometry,
                "n_interior": int(domain.mask.sum()),
                "rmse_field": report.rmse["field"],
                "rmse_persistence": report.rmse["persistence"],
                "field_beats_persistence": report.field_beats_persistence,
                "missing": False,
            }
        )
    ellipsoid_series = integrate_pde(voxel_domain("ellipsoid", n=n), family, seed=seed, n_steps=36)
    masked_op = forecast_series(ellipsoid_series, leak_geometry=False)
    leaking_op = forecast_series(ellipsoid_series, leak_geometry=True)
    incremental = {
        "cube_to_ellipsoid": rows[0]["rmse_field"] - rows[1]["rmse_field"],
        "ellipsoid_to_brain_mask": rows[1]["rmse_field"] - rows[2]["rmse_field"],
        "mask_beats_leaking_cube_operator": leaking_op.rmse["field"] > masked_op.rmse["field"],
        "leaking_operator_rmse": leaking_op.rmse["field"],
        "masked_operator_rmse": masked_op.rmse["field"],
    }
    for geometry in MISSING_GEOMETRIES:
        domain = voxel_domain(geometry, n=n)
        rows.append(
            {
                "geometry": geometry,
                "missing": True,
                "reason": domain.reason,
            }
        )
    passed = (
        all(row.get("field_beats_persistence", True) for row in rows if not row.get("missing"))
        and incremental["mask_beats_leaking_cube_operator"]
    )
    return _stage_envelope(
        spec,
        {
            "passed": passed,
            "seed": seed,
            "ladder": rows,
            "incremental_rmse_drop": incremental,
            "rmse": {row["geometry"]: row.get("rmse_field") for row in rows if not row.get("missing")},
            "missing": list(spec.missing),
        },
        [
            "add one structural constraint at a time; do not assume every anatomical detail matters",
            "subject anatomy and anisotropic DTI stay missing",
        ],
    )


def _run_stage7(*, seed: int, n: int) -> dict[str, Any]:
    spec = STAGES[6]
    series = integrate_pde(
        voxel_domain("ellipsoid", n=n), "oscillator", seed=seed, n_steps=40
    )
    eeg = observe_eeg_mix(series, seed=seed)
    bold = observe_bold_volume(series, tr_stride=4)
    eeg_out = {k: v for k, v in eeg.items() if k not in {"y", "mixing"}}
    return _stage_envelope(
        spec,
        {
            "passed": bool(series.digest) and eeg["kind"] == "eeg_linear_mix",
            "seed": seed,
            "plant_digest": series.digest,
            "operators": {
                "eeg": eeg_out,
                "fmri": bold.as_dict(),
            },
            "same_latent_field": True,
            "concatenated_modalities_are_the_field": False,
            "refused": list(spec.refused),
            "missing": list(spec.missing),
            "rmse": {},
        },
        [
            "u(x,t) is the common physical state; H_EEG and H_fMRI stay unfused",
            "concatenating channels is not a latent field",
            *eeg["notes"],
            *bold.notes,
        ],
    )


def _run_stage8(*, seed: int, n: int) -> dict[str, Any]:
    spec = STAGES[7]
    domain = voxel_domain("ellipsoid", n=n)
    true_nu = 0.08
    series = integrate_pde(domain, "diffusion", seed=seed, n_steps=36, dt=0.05, nu=true_nu)
    # Recover ν from ∂t u ≈ ν ∇²u on train frames.
    dus = []
    laps = []
    for t in range(series.n_times - 1):
        du = (series.u[t + 1, 0] - series.u[t, 0]) / series.dt
        lap = masked_laplacian(series.u[t, 0], series.dx, series.mask)
        dus.append(du[series.mask])
        laps.append(lap[series.mask])
    y = np.concatenate(dus)
    x = np.concatenate(laps)
    den = float(np.dot(x, x)) + 1e-12
    nu_hat = float(np.dot(x, y) / den)
    rel = abs(nu_hat - true_nu) / true_nu
    passed = rel < 0.35
    return _stage_envelope(
        spec,
        {
            "passed": passed,
            "seed": seed,
            "true_nu": true_nu,
            "recovered_nu": nu_hat,
            "relative_error": rel,
            "rmse": {"nu_relative_error": rel},
            "inference": {
                "propagation_speed": "not claimed",
                "attractors": "not claimed",
                "effective_pde_term": "nu * laplacian on synthetic diffusion",
            },
            "refused": list(spec.refused),
            "detail": (
                "effective diffusivity recovered on a known PDE; this is not a "
                "learned theory of whole-brain dynamics"
            ),
        },
        [
            "inference is licensed only after F_θ predicts; here the plant is known",
            "a theory of whole-brain dynamics stays refused until human prediction works",
        ],
    )


_RUNNERS: dict[int | str, Callable[..., dict[str, Any]]] = {
    1: _run_stage1,
    2: _run_stage2,
    3: _run_stage3,
    4: _run_stage4,
    5: _run_stage5,
    6: _run_stage6,
    7: _run_stage7,
    8: _run_stage8,
}


def _spec_by_id(stage_id: int | str) -> StageSpec:
    key = parse_stage_id(stage_id)
    for spec in STAGES:
        if spec.id == key:
            return spec
    raise KeyError(stage_id)


def _run_cognition(stage_id: int | str, *, seed: int, n: int) -> dict[str, Any]:
    from franklin_neuro.ladder import cognition

    spec = _spec_by_id(stage_id)
    body = cognition.RUNNERS[parse_stage_id(stage_id)](seed=int(seed), n=int(n))
    notes = [str(body.get("detail") or spec.produces)]
    extra = body.get("notes_biology")
    if extra:
        notes.append(str(extra))
    return _stage_envelope(spec, body, notes)


for _sid in (9, 10, 11, 12, 13, 14, 15, 16, M1_IDENTIFIABILITY, M2_TIMESCALES):
    _RUNNERS[_sid] = lambda seed, n, sid=_sid: _run_cognition(sid, seed=seed, n=n)


def run_stage(stage: int | str, *, seed: int = 0, n: int = 10) -> dict[str, Any]:
    try:
        key = parse_stage_id(stage)
    except (TypeError, ValueError):
        return refuse_complete_brain()
    if key == 0 or key not in _RUNNERS:
        return refuse_complete_brain()
    return _RUNNERS[key](seed=int(seed), n=int(n))


def _ids_through(through: int) -> list[int | str]:
    through = min(int(through), COGNITION_THROUGH)
    ids: list[int | str] = list(range(1, through + 1))
    if through >= 9:
        ids.append(M1_IDENTIFIABILITY)
        ids.append(M2_TIMESCALES)
    order = {spec.id: _stage_order(spec) for spec in STAGES}
    return sorted(set(ids), key=lambda i: order[i])


def run_through(through: int = 3, *, seed: int = 0, n: int = 10) -> dict[str, Any]:
    """Run stages 1..through. Later stages are not required for a useful result.

    through≤8 is the predictive field program. through≥9 inserts M1
    identifiability and M2 timescales in scientific order (after
    observation models, before cognition).
    """

    through = int(through)
    if through < 1:
        return refuse_complete_brain()
    ids = _ids_through(through)
    stages = [run_stage(i, seed=seed, n=n) for i in ids]
    return {
        "ok": True,
        "schema_id": SCHEMA_ID,
        "paper_question": PAPER_QUESTION,
        "paper_stage": 3,
        "program_arc": PROGRAM_ARC,
        "dividing_line": dict(DIVIDING_LINE),
        "through": through,
        "stage_ids": ids,
        "stages": stages,
        "passed": all(row.get("passed") for row in stages),
        "digest": sha256_payload([row.get("digest") for row in stages]),
        "notes": [
            "each stage is a result even if later stages are not run",
            "a synthetic stage-1 win does not close the paper question",
            "stages 9–16 are the cognition bridge, not a complete brain",
        ],
        "physical_validation": False,
    }
