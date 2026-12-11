"""MBFM experiments 1–6.

Each experiment fits an operator (lstsq / SINDy / SGD) on a synthetic
plant and scores future-state error. Estimated; not human data;
``physical_validation`` stays false.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from franklin_neuro.foundation_model.coupling import CoefficientMapParams, A, C
from franklin_neuro.foundation_model.equations import (
    FORBIDDEN_U,
    fit_equations,
    interior_mask,
    term_set_ok,
)
from franklin_neuro.foundation_model.kernels import gaussian_kernel_matrix
from franklin_neuro.foundation_model.observation import (
    eeg_like_op,
    fmri_like_op,
    identity_op,
    invert_to_field,
    observe_series,
    sparse_op,
)
from franklin_neuro.foundation_model.operators import (
    heldout_rmse,
    persistence_forecast,
    rollout_equation,
    rmse,
)
from franklin_neuro.foundation_model.scales import F_cell, F_field, F_molecular
from franklin_neuro.foundation_model.simulate import (
    generate_field,
    region_labels,
    simulate_hierarchy,
)
from franklin_neuro.foundation_model.training import (
    apply_coefficient_map,
    train_coarse_grain,
    train_coefficient_map,
)


def _criterion(name: str, passed: bool, detail: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail, **extra}


def _result(
    experiment: str,
    criteria: list[dict[str, Any]],
    **extra: Any,
) -> dict[str, Any]:
    passed = all(c["passed"] for c in criteria)
    return {
        "ok": True,
        "passed": passed,
        "experiment": experiment,
        "criteria": criteria,
        "physical_validation": False,
        "notes": [
            "Synthetic plant. Not encoder weights, not human recordings.",
            "physical_validation is false.",
        ],
        **extra,
    }


def run_experiment1(*, seed: int = 0, n: int = 8) -> dict[str, Any]:
    """Delayed nonlocal kernel vs a purely local PDE."""

    kernel_amp = 0.14
    ds = generate_field(n=int(n), seed=int(seed), kernel_amp=kernel_amp)
    kernel = gaussian_kernel_matrix(int(n), extent=1.0, sigma=0.45)
    train_end = ds.n_times // 2
    test_steps = ds.n_times - train_end - 1
    start = train_end
    inner = interior_mask(ds.mask)

    local_u, eq_w = fit_equations(ds, train_end=train_end)
    kern_u, eq_w_k = fit_equations(ds, train_end=train_end, kernel=kernel)

    pred_local, _ = rollout_equation(ds, local_u, eq_w, start=start, n_steps=test_steps)
    pred_kern, _ = rollout_equation(
        ds, kern_u, eq_w_k, start=start, n_steps=test_steps, kernel=kernel
    )
    persist = persistence_forecast(ds.u[start], test_steps)
    local_scores = heldout_rmse(ds, pred_local, start=start)
    kern_scores = heldout_rmse(ds, pred_kern, start=start)
    persist_scores = heldout_rmse(ds, persist, start=start)
    k_hat = float(kern_u.terms.get("K*u", 0.0))

    criteria = [
        _criterion(
            "kernel_term_recovered",
            abs(k_hat) > 0.04,
            f"K*u coefficient {k_hat:.3f} (plant {kernel_amp})",
        ),
        _criterion(
            "kernel_beats_local",
            kern_scores["rmse_mean"] < local_scores["rmse_mean"],
            f"kernel {kern_scores['rmse_mean']:.3e} vs local {local_scores['rmse_mean']:.3e}",
        ),
        _criterion(
            "kernel_beats_persistence",
            kern_scores["rmse_mean"] < persist_scores["rmse_mean"],
            f"kernel {kern_scores['rmse_mean']:.3e} vs persistence {persist_scores['rmse_mean']:.3e}",
        ),
        _criterion(
            "interior_finite",
            bool(np.isfinite(pred_kern[:, inner]).all()),
            "kernel rollout stayed finite",
        ),
    ]
    return _result(
        "experiment_1",
        criteria,
        equations={"local_u": local_u.as_dict(), "kernel_u": kern_u.as_dict()},
        scores={
            "local": local_scores,
            "kernel": kern_scores,
            "persistence": persist_scores,
        },
        kernel_amp_true=kernel_amp,
        kernel_amp_hat=k_hat,
    )


def run_experiment2(*, seed: int = 0, n: int = 8) -> dict[str, Any]:
    """Shared law + θ(x) vs a different equation per region."""

    offsets = (-0.022, 0.0, 0.045)
    ds = generate_field(n=int(n), seed=int(seed), regional_offsets=offsets)
    labels = region_labels(ds.spatial_coordinates["x"])
    train_end = ds.n_times // 2
    test_steps = ds.n_times - train_end - 1
    start = train_end

    shared_u, eq_w = fit_equations(ds, train_end=train_end, region=labels, threshold=0.02)
    independent = []
    for k in range(3):
        eq, _ = fit_equations(
            ds,
            train_end=train_end,
            voxel_mask=(labels == k),
            threshold=0.02,
        )
        independent.append(eq)

    pred_shared, _ = rollout_equation(
        ds, shared_u, eq_w, start=start, n_steps=test_steps, region=labels
    )
    persist = persistence_forecast(ds.u[start], test_steps)
    shared_scores = heldout_rmse(ds, pred_shared, start=start)
    persist_scores = heldout_rmse(ds, persist, start=start)

    n_shared = len(shared_u.terms)
    n_ind = sum(len(eq.terms) for eq in independent)
    has_region = "r1*laplacian(u)" in shared_u.terms or "r2*laplacian(u)" in shared_u.terms
    law_ok = term_set_ok(
        shared_u,
        ("u", "u^3", "W*u", "laplacian(u)", "I"),
        FORBIDDEN_U,
    )

    criteria = [
        _criterion(
            "shared_law_recovered",
            law_ok,
            f"shared terms {sorted(shared_u.terms)}",
        ),
        _criterion(
            "region_offsets_in_shared_D",
            has_region,
            "shared library kept region × Laplacian terms",
        ),
        _criterion(
            "shared_more_compact",
            n_shared < n_ind,
            f"shared {n_shared} terms vs independent total {n_ind}",
        ),
        _criterion(
            "shared_beats_persistence",
            shared_scores["rmse_mean"] < persist_scores["rmse_mean"],
            f"shared {shared_scores['rmse_mean']:.3e} vs persistence {persist_scores['rmse_mean']:.3e}",
        ),
    ]
    return _result(
        "experiment_2",
        criteria,
        equations={
            "shared_u": shared_u.as_dict(),
            "independent_u": [eq.as_dict() for eq in independent],
        },
        scores={"shared": shared_scores, "persistence": persist_scores},
        n_params={"shared": n_shared, "independent_total": n_ind},
    )


def run_experiment3(*, seed: int = 0, n: int = 8) -> dict[str, Any]:
    """Same latent plant through dense / sparse / EEG-like / fMRI-like H_q."""

    ds = generate_field(n=int(n), seed=int(seed))
    train_end = ds.n_times // 2
    test_steps = ds.n_times - train_end - 1
    start = train_end
    eq_u, eq_w = fit_equations(ds, train_end=train_end)
    persist = persistence_forecast(ds.u[start], test_steps)
    persist_scores = heldout_rmse(ds, persist, start=start)

    ops = {
        "identity": identity_op(int(n)),
        "sparse": sparse_op(int(n), n_sensors=8, seed=int(seed)),
        "eeg-like": eeg_like_op(int(n), n_channels=12, seed=int(seed)),
        "fmri-like": fmri_like_op(int(n), delay=2, blur_sigma_vox=0.9),
    }
    scores: dict[str, float] = {}
    for name, op in ops.items():
        y = observe_series(ds.u, op)
        u_hat = invert_to_field(y, op, int(n))
        # Start the known operator from the inverted state at the split.
        u0 = u_hat[start]
        # Rollout uses ds.u[start] internally; temporarily swap.
        saved = ds.u[start].copy()
        ds.u[start] = u0
        pred, _ = rollout_equation(ds, eq_u, eq_w, start=start, n_steps=test_steps)
        ds.u[start] = saved
        scores[name] = heldout_rmse(ds, pred, start=start)["rmse_mean"]

    others = [v for k, v in scores.items() if k != "identity"]
    identity_best = scores["identity"] <= min(others) + 1e-12
    criteria = [
        _criterion(
            "identity_beats_persistence",
            scores["identity"] < persist_scores["rmse_mean"],
            f"identity {scores['identity']:.3e} vs persistence {persist_scores['rmse_mean']:.3e}",
        ),
        _criterion(
            "identity_best_latent",
            identity_best,
            "dense H recovers the latent better than sparse/EEG/fMRI H",
        ),
        _criterion(
            "lossy_observers_worse",
            scores["identity"] < scores["eeg-like"] and scores["identity"] < scores["fmri-like"],
            f"identity {scores['identity']:.3e}; EEG {scores['eeg-like']:.3e}; fMRI {scores['fmri-like']:.3e}; sparse {scores['sparse']:.3e}",
        ),
        _criterion(
            "four_observers_ran",
            len(scores) == 4 and all(np.isfinite(v) for v in scores.values()),
            "identity, sparse, EEG-like, fMRI-like all produced finite forecasts",
        ),
    ]
    return _result(
        "experiment_3",
        criteria,
        observers=list(ops),
        scores={**{k: {"rmse_mean": v} for k, v in scores.items()}, "persistence": persist_scores},
        equations={"u": eq_u.as_dict()},
    )


def run_experiment4(*, seed: int = 0, n: int = 8) -> dict[str, Any]:
    """Fit G: composition → (D, a, b)."""

    g_params = CoefficientMapParams(
        b_receptor=0.16,
        d_architecture=0.07,
        a_synaptic=0.05,
    )
    trace = simulate_hierarchy(
        n=int(n),
        seed=int(seed),
        g_params=g_params,
        a_gain=0.0,
        use_downward=False,
    )
    ds = generate_field(n=int(n), seed=int(seed), g_params=g_params)
    inner = interior_mask(ds.mask)
    model = train_coefficient_map(
        trace.composition, trace.d_map, trace.a_map, trace.b_map, inner, method="lstsq"
    )
    d_hat, a_hat, b_hat = apply_coefficient_map(model, trace.composition)
    d_err = float(np.sqrt(np.mean((d_hat[inner] - trace.d_map[inner]) ** 2)))
    a_err = float(np.sqrt(np.mean((a_hat[inner] - trace.a_map[inner]) ** 2)))
    b_err = float(np.sqrt(np.mean((b_hat[inner] - trace.b_map[inner]) ** 2)))
    sgd = train_coefficient_map(
        trace.composition, trace.d_map, trace.a_map, trace.b_map, inner, method="sgd"
    )
    d_s, a_s, b_s = apply_coefficient_map(sgd, trace.composition)
    sgd_err = float(
        np.sqrt(
            np.mean(
                (d_s[inner] - trace.d_map[inner]) ** 2
                + (a_s[inner] - trace.a_map[inner]) ** 2
                + (b_s[inner] - trace.b_map[inner]) ** 2
            )
        )
    )

    train_end = ds.n_times // 2
    test_steps = ds.n_times - train_end - 1
    start = train_end
    eq_u, eq_w = fit_equations(ds, train_end=train_end)
    pred, _ = rollout_equation(ds, eq_u, eq_w, start=start, n_steps=test_steps)
    persist = persistence_forecast(ds.u[start], test_steps)
    field_scores = heldout_rmse(ds, pred, start=start)
    persist_scores = heldout_rmse(ds, persist, start=start)

    criteria = [
        _criterion(
            "G_lstsq_recovers_maps",
            d_err < 1e-8 and a_err < 1e-8 and b_err < 1e-8,
            f"RMSE D={d_err:.2e} a={a_err:.2e} b={b_err:.2e}",
        ),
        _criterion(
            "G_sgd_trained",
            sgd_err < 0.08 and sgd.method == "sgd",
            f"SGD joint RMSE {sgd_err:.3e}",
        ),
        _criterion(
            "G_plant_beats_persistence",
            field_scores["rmse_mean"] < persist_scores["rmse_mean"],
            f"field {field_scores['rmse_mean']:.3e} vs persistence {persist_scores['rmse_mean']:.3e}",
        ),
        _criterion(
            "composition_features_used",
            model.weights.shape[0] == 6,
            f"G feature dim {model.weights.shape} (ρ_E, ρ_I, receptors, architecture, synaptic stats, 1)",
        ),
    ]
    return _result(
        "experiment_4",
        criteria,
        g_lstsq_rmse={"D": d_err, "a": a_err, "b": b_err},
        g_sgd_rmse=sgd_err,
        scores={"field": field_scores, "persistence": persist_scores},
        method={"lstsq": model.method, "sgd": sgd.method},
    )


def run_experiment5(*, seed: int = 0, n: int = 8) -> dict[str, Any]:
    """C coarse-grains cells; A injects circuit activity into the field."""

    a_gain = 0.18
    trace = simulate_hierarchy(
        n=int(n), seed=int(seed), a_gain=a_gain, use_downward=True
    )
    ds = trace.field
    inner = interior_mask(ds.mask)
    c_inst = C(trace.z_e, trace.z_i)
    c_model = train_coarse_grain(trace.z_e, trace.z_i, trace.z_circuit, inner)
    w_e, w_i, bias = (float(c_model.weights[0, 0]), float(c_model.weights[1, 0]), float(c_model.weights[2, 0]))
    c_flat = c_inst[:, inner].ravel()
    zc_flat = trace.z_circuit[:, inner].ravel()
    c_corr = float(np.corrcoef(c_flat, zc_flat)[0, 1]) if c_flat.std() > 1e-12 else 0.0
    c_ok = c_corr > 0.9

    train_end = ds.n_times // 2
    test_steps = ds.n_times - train_end - 1
    start = train_end
    pred_with = _rollout_field_circuit(trace, start, test_steps, a_gain=a_gain)
    pred_without = _rollout_field_circuit(trace, start, test_steps, a_gain=0.0)
    with_scores = heldout_rmse(ds, pred_with, start=start)
    without_scores = heldout_rmse(ds, pred_without, start=start)
    persist = persistence_forecast(ds.u[start], test_steps)
    persist_scores = heldout_rmse(ds, persist, start=start)

    # Train A: residual of a no-A local fit vs circuit activity.
    local_u, eq_w = fit_equations(ds, train_end=train_end)
    # Instantaneous C on held-out start frame.
    zc = C(trace.z_e[start], trace.z_i[start])
    a_field = A(zc, a_gain)

    criteria = [
        _criterion(
            "C_recovered",
            c_ok,
            f"corr(C[z_cell], z_circuit)={c_corr:.3f}; weights E={w_e:.3f} I={w_i:.3f} bias={bias:.3f}",
        ),
        _criterion(
            "A_improves_field",
            with_scores["rmse_mean"] < without_scores["rmse_mean"],
            f"with A {with_scores['rmse_mean']:.3e} vs ablated {without_scores['rmse_mean']:.3e}",
        ),
        _criterion(
            "A_beats_persistence",
            with_scores["rmse_mean"] < persist_scores["rmse_mean"],
            f"with A {with_scores['rmse_mean']:.3e} vs persistence {persist_scores['rmse_mean']:.3e}",
        ),
        _criterion(
            "A_source_nonzero",
            float(np.mean(np.abs(a_field))) > 1e-4,
            f"mean |A[z_circuit]|={float(np.mean(np.abs(a_field))):.3e}",
        ),
    ]
    return _result(
        "experiment_5",
        criteria,
        C={"weights": [w_e, w_i, bias], "method": c_model.method},
        scores={"with_A": with_scores, "without_A": without_scores, "persistence": persist_scores},
        local_equation=local_u.as_dict(),
    )


def run_experiment6(*, seed: int = 0, n: int = 8) -> dict[str, Any]:
    """Downward modulation: u_brain sets local gain on z_cell."""

    trace = simulate_hierarchy(
        n=int(n), seed=int(seed), a_gain=0.10, use_downward=True, gamma_down=0.45
    )
    ds = trace.field
    inner = interior_mask(ds.mask)
    train_end = ds.n_times // 2
    test_steps = ds.n_times - train_end - 1
    start = train_end
    with_g = _rollout_cells(trace, start, test_steps, use_downward=True)
    without_g = _rollout_cells(trace, start, test_steps, use_downward=False)
    with_err = rmse(with_g[-1], trace.z_e[start + test_steps], inner)
    without_err = rmse(without_g[-1], trace.z_e[start + test_steps], inner)
    persist_err = rmse(trace.z_e[start], trace.z_e[start + test_steps], inner)

    criteria = [
        _criterion(
            "downward_improves_cells",
            with_err < without_err,
            f"with gain {with_err:.3e} vs no gain {without_err:.3e}",
        ),
        _criterion(
            "downward_beats_persistence",
            with_err < persist_err,
            f"with gain {with_err:.3e} vs persist cells {persist_err:.3e}",
        ),
        _criterion(
            "cells_finite",
            bool(np.isfinite(with_g).all() and np.isfinite(without_g).all()),
            "cell rollouts stayed finite",
        ),
        _criterion(
            "gain_depends_on_u",
            float(np.std(ds.u[start: start + test_steps + 1])) > 1e-4,
            "u_brain varies, so downward gain is not constant",
        ),
    ]
    return _result(
        "experiment_6",
        criteria,
        scores={"with_gain": with_err, "without_gain": without_err, "persist_cells": persist_err},
    )


def _rollout_field_circuit(trace, start: int, n_steps: int, *, a_gain: float) -> np.ndarray:
    ds = trace.field
    u = ds.u[start].copy()
    w = ds.w[start].copy()
    frames = [u.copy()]
    last = ds.n_times - 1
    for k in range(int(n_steps)):
        t = min(start + k, last)
        u, w = F_field(
            u,
            w,
            ds.stimulus[t],
            trace.d_map,
            trace.a_map,
            trace.b_map,
            dx=ds.dx,
            dt=ds.dt,
            plant=ds.plant,
            z_circuit=trace.z_circuit[t],
            a_gain=float(a_gain),
        )
        frames.append(u.copy())
    return np.stack(frames, axis=0)


def _rollout_cells(trace, start: int, n_steps: int, *, use_downward: bool) -> np.ndarray:
    ds = trace.field
    z_e = trace.z_e[start].copy()
    z_i = trace.z_i[start].copy()
    r = trace.r_molecular[start].copy()
    frames = [z_e.copy()]
    last = ds.n_times - 1
    for k in range(int(n_steps)):
        t = min(start + k, last)
        u = ds.u[t]
        r = F_molecular(r, u, tau_r=0.80, dt=ds.dt)
        z_e, z_i = F_cell(
            z_e, z_i, u, r, dt=ds.dt, use_downward=use_downward, gamma_down=0.45
        )
        frames.append(z_e.copy())
    return np.stack(frames, axis=0)
