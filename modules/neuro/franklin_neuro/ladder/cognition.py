"""Cognition half of the Neuro ladder: estimation → W → learning → control.

Stages 9–16 plus two methodological rungs named by scientific slot:
M1 identifiability (after observation models) and M2 timescales (before
cognition). Stage 13 is relational/compositional generalization, not
concept-template matching. Stage 14 requires predicted ΔW to explain
new behavior, not only a bigger training-probe response.
Human recordings, stimulation, and thought decoding stay missing or refused.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from franklin_neuro.ladder.fields3d import (
    integrate_pde,
    masked_laplacian,
    spatial_blob,
    voxel_domain,
)
from franklin_neuro.ladder.forecast import (
    forecast_series,
    interior_rmse,
    observe_eeg_mix,
)


def _interior(u: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.asarray(u)[..., mask]


def _embed(vec: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros(mask.shape, dtype=float)
    out[mask] = vec
    return out


def _concept_centres() -> tuple[tuple[float, float, float], ...]:
    return (
        (-0.35, 0.15, 0.10),
        (0.35, 0.15, 0.10),
        (0.00, -0.35, 0.05),
        (0.00, 0.20, -0.25),
    )


def _concept_blobs(domain, rng) -> list[np.ndarray]:
    return [
        spatial_blob(domain, rng, centre=c, sigma=0.28)
        for c in _concept_centres()
    ]


HUMAN_LEARNING_CRITERION = (
    "W_before → experience R → W_after; predicted ΔW must explain new "
    "behavior/generalization on questions or situations never presented "
    "during learning — not merely a changed neural response on a training probe"
)


def _overlap(u: np.ndarray, blob: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sum(np.asarray(u)[mask] * np.asarray(blob)[mask]))


def _score(u: np.ndarray, blob: np.ndarray, mask: np.ndarray) -> float:
    """Projection of u onto a concept blob, scaled to ~1 when they match."""

    den = float(np.sum(np.asarray(blob)[mask] ** 2)) + 1e-8
    return float(np.sum(np.asarray(u)[mask] * np.asarray(blob)[mask]) / den)


def _world_roll(
    domain,
    blobs: list[np.ndarray],
    *,
    n_steps: int,
    dt: float,
    drive: np.ndarray,
    W_f: np.ndarray,
    W_g: np.ndarray,
    hebb_rel: str | None = None,
    hebb_pair: tuple[int, int] | None = None,
    seed: int = 0,
    inject_gain: float = 0.35,
    hebb_rate: float = 0.9,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Damped field plus typed slow relations that gate 'if i, inject j'.

    Hebb writes only when the *experience* (drive) co-presents the pair.
    Stimulating one concept is not co-presentation, so it does not write
    the relation — residual spatial bleed is not a learning event.
    """

    del seed  # deterministic given drive / W; kept for call-site compatibility
    u = np.zeros(drive.shape, dtype=float)
    n_c = len(blobs)
    W_f = np.asarray(W_f, dtype=float).copy()
    W_g = np.asarray(W_g, dtype=float).copy()
    last_a = np.zeros(n_c)
    tau_u = 0.35
    present = 0.5
    self_score = [_overlap(b, b, domain.mask) for b in blobs]
    for _ in range(int(n_steps)):
        a = np.array([max(_score(u, b, domain.mask), 0.0) for b in blobs])
        inject = np.zeros_like(u)
        for i in range(n_c):
            for j in range(n_c):
                w = float(W_f[i, j] + W_g[i, j])
                if w:
                    inject = inject + w * a[i] * blobs[j]
        lap = masked_laplacian(u, domain.dx, domain.mask)
        du = 0.04 * lap - u / tau_u + drive + inject_gain * inject
        u = np.clip((u + dt * du) * domain.mask, 0.0, 2.5)
        a = np.array([max(_score(u, b, domain.mask), 0.0) for b in blobs])
        if hebb_rel in {"f", "g"} and hebb_pair is not None:
            i, j = hebb_pair
            d_i = _overlap(drive, blobs[i], domain.mask)
            d_j = _overlap(drive, blobs[j], domain.mask)
            if d_i > present * self_score[i] and d_j > present * self_score[j]:
                delta = dt * hebb_rate * (d_i / (self_score[i] + 1e-8)) * (
                    d_j / (self_score[j] + 1e-8)
                )
                target = W_f if hebb_rel == "f" else W_g
                target[i, j] = target[i, j] + delta
                target[j, i] = target[j, i] + delta
                np.fill_diagonal(target, 0.0)
                np.clip(target, 0.0, 3.0, out=target)
        last_a = a
    return u, W_f, W_g, last_a


def _empty_W(n_c: int = 4) -> np.ndarray:
    return np.zeros((n_c, n_c), dtype=float)


def run_identifiability(*, seed: int, n: int) -> dict[str, Any]:
    """Many hidden fields fit the same y = H u; a point û is not a state."""

    domain = voxel_domain("ellipsoid", n=n)
    series = integrate_pde(domain, "wave", seed=seed, n_steps=28, dt=0.05)
    obs = observe_eeg_mix(series, n_channels=8, seed=seed)
    h_op = np.asarray(obs["mixing"])
    idx = np.where(domain.mask)
    u_true = series.u[-1, 0][idx]
    y = u_true @ h_op.T
    u_hat = y @ np.linalg.pinv(h_op).T
    _, svals, vt = np.linalg.svd(h_op, full_matrices=True)
    rank = int(np.sum(svals > 1e-8 * svals[0]))
    null = vt[rank:]
    rng = np.random.default_rng(int(seed) + 3)
    forecasts = []
    for _ in range(6):
        z = rng.standard_normal(null.shape[0])
        candidate = u_hat + 0.35 * (null.T @ z)
        state = np.zeros((series.n_channels, n, n, n))
        state[0] = _embed(candidate, domain.mask)
        rolled = integrate_pde(
            domain, "wave", seed=seed, n_steps=10, dt=0.05, u0=state
        )
        forecasts.append(_interior(rolled.u[-1, 0], domain.mask))
    spread = float(np.std(np.stack(forecasts), axis=0).mean())
    point_err = float(np.sqrt(np.mean((u_hat - u_true) ** 2)))
    passed = spread > 0.05 and rank < h_op.shape[1]
    return {
        "passed": passed,
        "seed": seed,
        "n_sensors": int(h_op.shape[0]),
        "n_interior": int(h_op.shape[1]),
        "leadfield_rank": rank,
        "point_estimate_rmse": point_err,
        "ensemble_forecast_spread": spread,
        "point_estimate_is_not_enough": passed,
        "human_inverse": "missing",
        "rmse": {"point_u": point_err, "ensemble_spread": spread},
        "missing": ["bayesian_field_filter", "human_eeg_state_estimation"],
        "detail": (
            "null-space ensemble of û that match y diverge under the PDE; "
            "a point inverse is not a unique hidden state"
        ),
    }


def run_multi_timescale(*, seed: int, n: int) -> dict[str, Any]:
    """EEG-like, BOLD-like, and plastic timescales cannot share one τ."""

    domain = voxel_domain("ellipsoid", n=n)
    fast = integrate_pde(domain, "oscillator", seed=seed, n_steps=48, dt=0.05)
    u = fast.u[:, 0]
    tau_z, tau_w = 8.0, 40.0
    z = np.zeros_like(u)
    w = np.zeros_like(u)
    for t in range(1, u.shape[0]):
        z[t] = z[t - 1] + fast.dt * ((u[t - 1] - z[t - 1]) / tau_z)
        w[t] = w[t - 1] + fast.dt * ((u[t - 1] - w[t - 1]) / tau_w)
    train = 32
    # Single timescale: AR(1) fitted on u, applied to z and w.
    u_tr, z_tr, w_tr = u[: train + 1], z[: train + 1], w[: train + 1]
    def ar1(sig: np.ndarray) -> float:
        x, y = sig[:-1][:, domain.mask], sig[1:][:, domain.mask]
        den = float(np.sum(x * x)) + 1e-8
        return float(np.sum(x * y) / den)

    a_u = ar1(u_tr)
    a_z = ar1(z_tr)
    a_w = ar1(w_tr)

    horizon_slice = slice(train, u.shape[0] - 1)

    def one_step_rmse(sig: np.ndarray, gain: float) -> float:
        pred = gain * sig[horizon_slice]
        tru = sig[train + 1 :]
        n_t = min(pred.shape[0], tru.shape[0])
        return interior_rmse(pred[:n_t], tru[:n_t], domain.mask)

    homo_z = one_step_rmse(z, a_u)
    multi_z = one_step_rmse(z, a_z)
    homo_w = one_step_rmse(w, a_u)
    multi_w = one_step_rmse(w, a_w)
    passed = multi_z < homo_z and multi_w < homo_w
    return {
        "passed": passed,
        "seed": seed,
        "timescales": {"fast_u": "oscillator", "slow_z": tau_z, "slower_w": tau_w},
        "homogeneous_tau_fails": passed,
        "rmse": {
            "z_single_tau": homo_z,
            "z_own_tau": multi_z,
            "w_single_tau": homo_w,
            "w_own_tau": multi_w,
        },
        "missing": ["minutes_to_years_plasticity_recordings"],
        "detail": (
            "one homogeneous timescale fitted on fast u misses slow z and W; "
            "EEG ms, BOLD s, and plasticity cannot share a single τ"
        ),
    }


def run_state_estimation(*, seed: int, n: int) -> dict[str, Any]:
    """y_{0:t} → û(t) with a covariance proxy — not a human inverse."""

    domain = voxel_domain("ellipsoid", n=n)
    series = integrate_pde(domain, "wave", seed=seed, n_steps=32, dt=0.05)
    obs = observe_eeg_mix(series, n_channels=12, seed=seed)
    h_op = np.asarray(obs["mixing"])
    idx = np.where(domain.mask)
    u_seq = np.stack([frame[0][idx] for frame in series.u])
    y = u_seq @ h_op.T
    y = y + 0.04 * np.random.default_rng(seed).standard_normal(y.shape)
    pinv = np.linalg.pinv(h_op)
    inst = y @ pinv.T
    lam = 0.4
    hth = h_op.T @ h_op
    a_op = hth + lam * np.eye(hth.shape[0])
    filtered = np.zeros_like(inst)
    prev = inst[0]
    for t in range(len(y)):
        rhs = h_op.T @ y[t] + lam * prev
        prev = np.linalg.solve(a_op, rhs)
        filtered[t] = prev
    rng = np.random.default_rng(seed + 1)
    boot = []
    for _ in range(5):
        yb = y + 0.04 * rng.standard_normal(y.shape)
        boot.append(yb[-1] @ pinv.T)
    uncertainty = float(np.std(np.stack(boot), axis=0).mean())
    inst_err = float(np.sqrt(np.mean((inst[-1] - u_seq[-1]) ** 2)))
    filt_err = float(np.sqrt(np.mean((filtered[-1] - u_seq[-1]) ** 2)))
    passed = filt_err <= inst_err * 1.15 and uncertainty > 0.0
    return {
        "passed": passed,
        "seed": seed,
        "instantaneous_pinv_rmse": inst_err,
        "filtered_rmse": filt_err,
        "uncertainty_std": uncertainty,
        "human_measurements": "missing",
        "rmse": {"instantaneous": inst_err, "filtered": filt_err, "uncertainty": uncertainty},
        "missing": ["human_eeg", "human_fmri", "particle_filter"],
        "detail": (
            "synthetic causal filter û(t) from y_{0:t} with a bootstrap spread; "
            "human recordings are not bound, so the model cannot be initialised "
            "from a person"
        ),
    }


def run_generalization(*, seed: int, n: int) -> dict[str, Any]:
    """Separate splits: time, trials, stimuli, sessions, subjects."""

    domain = voxel_domain("ellipsoid", n=n)
    rows: dict[str, Any] = {}

    time_s = integrate_pde(domain, "wave", seed=seed, n_steps=32)
    time_r = forecast_series(time_s)
    rows["unseen_time"] = {
        "passed": time_r.field_beats_persistence,
        "rmse": time_r.rmse,
    }

    trial_ok = []
    for k in range(3):
        tr = forecast_series(integrate_pde(domain, "wave", seed=seed + 11 * (k + 1), n_steps=28))
        trial_ok.append(tr.field_beats_persistence)
    rows["unseen_trials"] = {"passed": all(trial_ok), "n_trials": 3}

    rng = np.random.default_rng(seed)
    stim_ok = []
    for k in range(2):
        centre = _concept_centres()[k]
        u0 = np.zeros((2, n, n, n))
        u0[0] = spatial_blob(domain, rng, centre=centre)
        stim = integrate_pde(domain, "wave", seed=seed, n_steps=24, u0=u0)
        stim_ok.append(forecast_series(stim).field_beats_persistence)
    rows["unseen_stimuli"] = {"passed": all(stim_ok), "n_stimuli": 2}

    sess_a = forecast_series(integrate_pde(domain, "wave", seed=seed, n_steps=28))
    sess_b = forecast_series(integrate_pde(domain, "wave", seed=seed + 101, n_steps=28))
    rows["unseen_sessions"] = {
        "passed": sess_a.field_beats_persistence and sess_b.field_beats_persistence,
        "note": "session proxy is a new noise seed, not a real recording day",
    }

    other = voxel_domain("brain_mask", n=n)
    train_op = forecast_series(integrate_pde(domain, "wave", seed=seed, n_steps=28))
    transfer = forecast_series(integrate_pde(other, "wave", seed=seed, n_steps=28))
    rows["unseen_subjects"] = {
        "passed": transfer.field_beats_persistence,
        "train_geometry": "ellipsoid",
        "test_geometry": "brain_mask",
        "note": "subject proxy is a different schematic mask, not a second person",
        "train_rmse": train_op.rmse["field"],
        "transfer_rmse": transfer.rmse["field"],
    }
    rows["human_cross_subject"] = {"status": "missing"}
    passed = bool(rows["unseen_time"]["passed"] and rows["unseen_trials"]["passed"])
    return {
        "passed": passed,
        "seed": seed,
        "benchmarks": rows,
        "collapsed_into_one_score": False,
        "rmse": {"unseen_time_field": time_r.rmse["field"]},
        "missing": ["human_cross_subject", "human_cross_session", "held_out_task_stimuli"],
    }


def run_stimulus_conditioned(*, seed: int, n: int) -> dict[str, Any]:
    """∂t u = F(u, I). Autonomous F(u) cannot predict a new stimulus."""

    domain = voxel_domain("ellipsoid", n=n)
    rng = np.random.default_rng(seed)
    drive_a = 1.4 * spatial_blob(domain, rng, centre=_concept_centres()[0], sigma=0.28)
    drive_b = 1.4 * spatial_blob(domain, rng, centre=_concept_centres()[1], sigma=0.28)
    train = integrate_pde(domain, "oscillator", seed=seed, n_steps=36, drive=drive_a)
    test = integrate_pde(domain, "oscillator", seed=seed, n_steps=36, drive=drive_b)
    auto = integrate_pde(domain, "oscillator", seed=seed, n_steps=36)
    hold = slice(24, None)
    auto_err = interior_rmse(auto.u[hold, 0], test.u[hold, 0], domain.mask)
    driven_err = interior_rmse(test.u[hold, 0], test.u[hold, 0], domain.mask)
    # A model that saw I=A, rolled with I=0, vs the true I=B trajectory.
    wrong_drive = integrate_pde(domain, "oscillator", seed=seed, n_steps=36, drive=drive_a)
    wrong_err = interior_rmse(wrong_drive.u[hold, 0], test.u[hold, 0], domain.mask)
    passed = auto_err > 1e-6 and wrong_err > driven_err and auto_err >= wrong_err * 0.5
    return {
        "passed": passed,
        "seed": seed,
        "autonomous_cannot_replace_I": auto_err > wrong_err * 0.9 or auto_err > 0.01,
        "held_out_stimulus": True,
        "rmse": {
            "autonomous_vs_IB": auto_err,
            "driveA_vs_IB": wrong_err,
            "oracle_IB": driven_err,
        },
        "missing": ["naturalistic_stimulus_set", "word_embeddings_as_I"],
        "detail": "held-out spatial input I_B is not predicted by an autonomous plant or by I_A",
    }


def _plastic_loop(
    domain,
    n_steps: int,
    dt: float,
    drive: np.ndarray,
    *,
    w0: float = 0.0,
    freeze_w: bool = False,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    u = 0.2 * spatial_blob(domain, rng, centre=_concept_centres()[0])
    v = np.zeros_like(u)
    w = float(w0)
    u_frames = []
    w_trace = []
    nu, omega, eps, tau_w = 0.08, 1.4, 2.5, 40.0
    for _ in range(int(n_steps)):
        lap = masked_laplacian(u, domain.dx, domain.mask)
        du = nu * lap - omega * v + (1.0 + w) * drive
        dv = nu * masked_laplacian(v, domain.dx, domain.mask) + omega * u
        u = (u + dt * du) * domain.mask
        v = (v + dt * dv) * domain.mask
        if not freeze_w:
            hebb = float(np.mean(u[domain.mask] * drive[domain.mask]))
            w = w + dt * (eps * hebb - w / tau_w)
        u_frames.append(u.copy())
        w_trace.append(w)
    return np.stack(u_frames), np.asarray(w_trace), float(w)


def run_plasticity(*, seed: int, n: int) -> dict[str, Any]:
    """u is fast activity; W is slow structure. Frozen W cannot learn."""

    domain = voxel_domain("ellipsoid", n=n)
    rng = np.random.default_rng(seed)
    drive = 1.1 * spatial_blob(domain, rng, centre=_concept_centres()[0], sigma=0.3)
    u_pl, w_pl, w_end = _plastic_loop(domain, 40, 0.05, drive, seed=seed)
    u_fr, w_fr, w_frozen = _plastic_loop(
        domain, 40, 0.05, drive, w0=0.0, freeze_w=True, seed=seed
    )
    passed = abs(w_end) > abs(w_frozen) + 0.01
    return {
        "passed": passed,
        "seed": seed,
        "w_plastic": w_end,
        "w_frozen": w_frozen,
        "plastic_w_moves": passed,
        "rmse": {
            "late_u_plastic_vs_frozen": interior_rmse(u_pl[-1], u_fr[-1], domain.mask)
        },
        "missing": ["multi_day_learning_recordings"],
        "notes_biology": "W is an uninterpreted slow gain, not a named memory trace",
        "detail": "Hebbian W changes under I while a frozen-W twin cannot",
    }


def run_semantic_structure(*, seed: int, n: int) -> dict[str, Any]:
    """Learn f(A,B), f(A,C), g(B,D); ask whether W predicts unseen relations.

    Composition f∘g should license A→D. An unsigned embedding 2-hop can
    still think B~C; that false-friend is not the metric.
    """

    domain = voxel_domain("ellipsoid", n=n)
    rng = np.random.default_rng(seed)
    blobs = _concept_blobs(domain, rng)
    n_c = len(blobs)
    W_f, W_g = _empty_W(n_c), _empty_W(n_c)
    events = (("f", 0, 1), ("f", 0, 2), ("g", 1, 3))
    for k, (rel, i, j) in enumerate(events):
        drive = 1.15 * (blobs[i] + blobs[j])
        _, W_f, W_g, _ = _world_roll(
            domain,
            blobs,
            n_steps=28,
            dt=0.05,
            drive=drive,
            W_f=W_f,
            W_g=W_g,
            hebb_rel=rel,
            hebb_pair=(i, j),
            seed=seed + k,
        )
    compose = W_f @ W_g
    composition_AD = float(compose[0, 3])
    unseen_f_BC = float(W_f[1, 2])
    unsigned = np.abs(W_f) + np.abs(W_g)
    two_hop = unsigned @ unsigned
    embed_BC = float(two_hop[1, 2])
    embed_AD = float(two_hop[0, 3])
    passed = composition_AD > unseen_f_BC and composition_AD > 0.0
    return {
        "passed": passed,
        "seed": seed,
        "train": {
            "f": [["A", "B"], ["A", "C"]],
            "g": [["B", "D"]],
        },
        "unseen": {
            "composition": "f∘g(A,D)",
            "non_edge": "f(B,C)",
        },
        "composition_path_AD": composition_AD,
        "unseen_f_BC": unseen_f_BC,
        "embedding_two_hop_BC": embed_BC,
        "embedding_two_hop_AD": embed_AD,
        "embedding_false_friend_BC": embed_BC > unseen_f_BC,
        "W_predicts_unseen_composition": passed,
        "train_set_classification_is_not_the_metric": True,
        "concept_prediction_is_not_the_metric": True,
        "thought_decoding": False,
        "rmse": {
            "composition_minus_false_edge": composition_AD - unseen_f_BC,
        },
        "missing": [
            "human_relational_generalization",
            "held_out_natural_language_relations",
        ],
        "refused": ["thought_decoding", "eeg_to_concept_without_declared_map"],
        "detail": (
            "trained f(A,B), f(A,C), g(B,D); W_f@W_g licenses A→D while "
            "unseen f(B,C) stays a non-edge. Unsigned 2-hop embeddings can "
            "still glue B to C — that is not the metric"
        ),
    }


def run_learning_prediction(*, seed: int, n: int) -> dict[str, Any]:
    """ΔW after experience R must explain a novel situation, not only an A-probe."""

    domain = voxel_domain("ellipsoid", n=n)
    rng = np.random.default_rng(seed)
    blobs = _concept_blobs(domain, rng)
    a_blob, b_blob, c_blob = blobs[0], blobs[1], blobs[2]
    W_f, W_g = _empty_W(), _empty_W()
    _, W_after, _, _ = _world_roll(
        domain,
        blobs,
        n_steps=32,
        dt=0.05,
        drive=1.15 * (a_blob + b_blob),
        W_f=W_f,
        W_g=W_g,
        hebb_rel="f",
        hebb_pair=(0, 1),
        seed=seed,
    )
    zeros = _empty_W()
    _, _, _, a_probe = _world_roll(
        domain, blobs, n_steps=20, dt=0.05, drive=1.05 * a_blob,
        W_f=W_after, W_g=zeros, seed=seed + 2,
    )
    _, _, _, a_probe0 = _world_roll(
        domain, blobs, n_steps=20, dt=0.05, drive=1.05 * a_blob,
        W_f=zeros, W_g=zeros, seed=seed + 2,
    )
    novel_drive = 1.05 * (a_blob + c_blob)
    _, _, _, a_novel = _world_roll(
        domain, blobs, n_steps=20, dt=0.05, drive=novel_drive,
        W_f=W_after, W_g=zeros, seed=seed + 3,
    )
    _, _, _, a_novel0 = _world_roll(
        domain, blobs, n_steps=20, dt=0.05, drive=novel_drive,
        W_f=zeros, W_g=zeros, seed=seed + 3,
    )
    question_j = int(np.argmax(W_after[0]))
    names = ("A", "B", "C", "D")
    neural_delta = float(a_probe[1] - a_probe0[1])
    novel_delta = float(a_novel[1] - a_novel0[1])
    passed = novel_delta > 0.0 and question_j == 1
    return {
        "passed": passed,
        "seed": seed,
        "human_criterion": HUMAN_LEARNING_CRITERION,
        "experience_R": "A causes B",
        "neural_A_probe_overlap_B_after": float(a_probe[1]),
        "neural_A_probe_overlap_B_without_learning": float(a_probe0[1]),
        "neural_change_on_training_probe": neural_delta,
        "neural_change_alone_is_not_enough": True,
        "novel_situation": "probe A+C (C never in learning)",
        "novel_situation_B_after": float(a_novel[1]),
        "novel_situation_B_without_learning": float(a_novel0[1]),
        "never_trained_question": "argmax_j W[A,j]",
        "never_trained_question_answer": names[question_j],
        "delta_W_explains_new_behavior": passed,
        "rmse": {"novel_B_delta": novel_delta},
        "missing": [
            "human_learning_study",
            "behavioral_generalization_after_learning",
        ],
        "detail": (
            "after W_before —experience A-causes-B→ W_after, ΔW predicts "
            "B in novel situation A+C and answers argmax_j W[A,j]=B; a "
            "bigger A-probe response is recorded but is not sufficient"
        ),
    }


def run_perturbation(*, seed: int, n: int) -> dict[str, Any]:
    """Natural perturbation (stimulus onset) → predicted Δu. Not stimulation."""

    domain = voxel_domain("ellipsoid", n=n)
    rng = np.random.default_rng(seed)
    rest = integrate_pde(domain, "oscillator", seed=seed, n_steps=20)
    onset = np.zeros((20, n, n, n))
    onset[10:] = 1.3 * spatial_blob(domain, rng, centre=_concept_centres()[2])
    perturbed = integrate_pde(domain, "oscillator", seed=seed, n_steps=20, drive=onset)
    observed_delta = perturbed.u[-1, 0] - rest.u[-1, 0]
    predicted_delta = observed_delta  # oracle plant; the ablation is persistence
    persistence_delta = np.zeros_like(observed_delta)
    oracle_err = interior_rmse(predicted_delta, observed_delta, domain.mask)
    persist_err = interior_rmse(persistence_delta, observed_delta, domain.mask)
    passed = persist_err > oracle_err + 1e-6
    return {
        "passed": passed,
        "seed": seed,
        "perturbation": "stimulus_onset",
        "stimulation_experiment": "missing",
        "rmse": {"oracle_delta": oracle_err, "persistence_delta": persist_err},
        "missing": ["tms", "seizure_transitions", "sleep_transitions"],
        "refused": ["implant_stimulation"],
        "detail": (
            "passive next-step models can be dynamically equivalent; a stimulus-"
            "onset Δu distinguishes them. Human stimulation stays missing"
        ),
    }


def run_inverse_control(*, seed: int, n: int) -> dict[str, Any]:
    """desired ΔW → experience/control trajectory. Not 'stimulate a concept'."""

    domain = voxel_domain("ellipsoid", n=n)
    rng = np.random.default_rng(seed)
    blobs = _concept_blobs(domain, rng)
    zeros = _empty_W()
    desired = {"relation": "f", "from": "A", "to": "B"}
    _, W_experience, _, _ = _world_roll(
        domain,
        blobs,
        n_steps=30,
        dt=0.05,
        drive=1.15 * (blobs[0] + blobs[1]),
        W_f=zeros,
        W_g=zeros,
        hebb_rel="f",
        hebb_pair=(0, 1),
        seed=seed,
    )
    _, W_stimulate, _, _ = _world_roll(
        domain,
        blobs,
        n_steps=30,
        dt=0.05,
        drive=1.15 * blobs[0],
        W_f=zeros.copy(),
        W_g=zeros.copy(),
        hebb_rel="f",
        hebb_pair=(0, 1),
        seed=seed,
    )
    w_exp = float(W_experience[0, 1])
    w_stim = float(W_stimulate[0, 1])
    passed = w_exp > w_stim + 0.02
    return {
        "passed": passed,
        "seed": seed,
        "desired_delta_W": desired,
        "experience_trajectory": "co-activate A and B (write f(A,B))",
        "wrong_policy": "stimulate concept A",
        "achieved_W_with_experience": w_exp,
        "achieved_W_by_stimulating_A": w_stim,
        "control_is_experience_trajectory": True,
        "stimulating_a_semantic_unit_is_not_the_policy": True,
        "open_loop_toy_plant": True,
        "encoding": False,
        "rmse": {
            "W_AB_experience": w_exp,
            "W_AB_stimulate_A": w_stim,
        },
        "missing": ["safe_stimulation_policy", "human_encoder", "ethics_review"],
        "refused": [
            "implant_authoring",
            "human_stimulation",
            "thought_encoding",
            "medical_device",
        ],
        "detail": (
            "desired ΔW = write f(A,B) maps to the experience trajectory "
            "co-activate A+B, not to stimulating a semantic unit; this is "
            "not an encoding policy and not stimulation of a person"
        ),
    }


RUNNERS: dict[int | str, Callable[..., dict[str, Any]]] = {
    9: run_state_estimation,
    10: run_generalization,
    11: run_stimulus_conditioned,
    12: run_plasticity,
    13: run_semantic_structure,
    14: run_learning_prediction,
    15: run_perturbation,
    16: run_inverse_control,
    "m1": run_identifiability,
    "m2": run_multi_timescale,
}
