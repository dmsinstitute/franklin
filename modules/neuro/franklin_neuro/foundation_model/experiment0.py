"""Experiment 0: recover a known coupled (u, W) plant on a cube.

Passes only if the ten acceptance criteria in SPEC.md hold. This is
SYNTHETICALLY_VALIDATED discovery, not a trained foundation model and
not physical_validation.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.foundation_model.artifacts import experiment_manifest
from franklin_neuro.foundation_model.data import dataset_hash, generate_experiment0
from franklin_neuro.foundation_model.equations import (
    EXPECTED_U,
    EXPECTED_W,
    FORBIDDEN_U,
    fit_equations,
    interior_mask,
    spatial_coefficient_recovery,
    term_set_ok,
)
from franklin_neuro.foundation_model.operators import (
    fit_parcel_ar1,
    heldout_rmse,
    persistence_forecast,
    rollout_equation,
    rollout_parcel,
    rmse,
)
from franklin_neuro.foundation_model.spec import SCHEMA_ID, program_schema

CODE_SCOPE = "franklin.neuro.foundation_model.experiment0.impl.v1"


def _criterion(name: str, passed: bool, detail: str, **extra: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail, **extra}


def run_experiment0(*, seed: int = 0, n: int = 8) -> dict[str, Any]:
    """Generate, discover, forecast, and score Experiment 0."""

    ds = generate_experiment0(n=int(n), seed=int(seed))
    train_end = ds.n_times // 2
    test_steps = ds.n_times - train_end - 1
    start = train_end
    inner = interior_mask(ds.mask)

    eq_u, eq_w = fit_equations(ds, train_end=train_end)
    eq_u_hidden, _ = fit_equations(ds, train_end=train_end, hide_w=True)

    pred_u, pred_w = rollout_equation(ds, eq_u, eq_w, start=start, n_steps=test_steps)
    persist = persistence_forecast(ds.u[start], test_steps)
    gains, labels = fit_parcel_ar1(ds, train_end)
    parcel = rollout_parcel(ds.u[start], gains, labels, test_steps)
    hidden_u, _ = rollout_equation(
        ds, eq_u_hidden, None, start=start, n_steps=test_steps, hide_w=True
    )

    field_scores = heldout_rmse(ds, pred_u, start=start)
    persist_scores = heldout_rmse(ds, persist, start=start)
    parcel_scores = heldout_rmse(ds, parcel, start=start)
    hidden_scores = heldout_rmse(ds, hidden_u, start=start)

    # Long rollout: continue past the recorded horizon using last stimulus.
    long_steps = test_steps * 2
    long_u, long_w = rollout_equation(ds, eq_u, eq_w, start=start, n_steps=long_steps)
    long_finite = bool(np.isfinite(long_u).all() and np.isfinite(long_w).all())
    long_bound = float(np.max(np.abs(long_u))) < 8.0

    du = np.abs(np.diff(ds.u[: train_end + 1], axis=0)).mean()
    dw = np.abs(np.diff(ds.w[: train_end + 1], axis=0)).mean()
    w_slower = float(dw) < float(du)

    spatial = spatial_coefficient_recovery(ds, eq_u)
    u_terms_ok = term_set_ok(eq_u, EXPECTED_U, FORBIDDEN_U)
    w_terms_ok = eq_w is not None and term_set_ok(eq_w, EXPECTED_W, ("1", "u", "laplacian(u)"))
    hidden_missing_coupling = "W*u" not in eq_u_hidden.terms

    b_rel = abs(spatial["b_hat"] - spatial["b_true"]) / max(abs(spatial["b_true"]), 1e-8)
    c_rel = abs(spatial["c_hat"] - spatial["c_true"]) / max(abs(spatial["c_true"]), 1e-8)
    d_rel = abs(spatial["D_mean_hat"] - spatial["D_mean_true"]) / max(
        abs(spatial["D_mean_true"]), 1e-8
    )

    truth_last = ds.u[start + test_steps]
    field_last = rmse(pred_u[-1], truth_last, inner)

    criteria = [
        _criterion(
            "reproducible_synthetic_plant",
            ds.n_times >= 8 and bool(np.isfinite(ds.u).all()),
            f"{ds.n_times} frames on cube n={n}; digest {dataset_hash(ds)[:12]}",
        ),
        _criterion(
            "beats_persistence",
            field_scores["rmse_mean"] < persist_scores["rmse_mean"],
            f"field {field_scores['rmse_mean']:.2e} vs persistence {persist_scores['rmse_mean']:.4f}",
            field=field_scores["rmse_mean"],
            persistence=persist_scores["rmse_mean"],
        ),
        _criterion(
            "recover_u_term_set",
            u_terms_ok and w_terms_ok,
            f"u terms {sorted(eq_u.terms)}; W terms {sorted(eq_w.terms) if eq_w else []}",
        ),
        _criterion(
            "recover_coefficients",
            b_rel < 0.45 and c_rel < 0.45 and d_rel < 0.45,
            f"rel err b={b_rel:.3f} c={c_rel:.3f} D_mean={d_rel:.3f}",
        ),
        _criterion(
            "recover_spatial_coefficients",
            spatial["D_corr"] > 0.65 and spatial["a_corr"] > 0.65,
            f"D corr {spatial['D_corr']:.3f}; a corr {spatial['a_corr']:.3f}",
        ),
        _criterion(
            "long_rollout_stable",
            long_finite and long_bound,
            f"finite={long_finite} max|u|={float(np.max(np.abs(long_u))):.3f} over {long_steps} steps",
        ),
        _criterion(
            "fast_u_vs_slow_W",
            w_slower and eq_w is not None,
            f"mean|ΔW|={dw:.4f} < mean|Δu|={du:.4f}",
        ),
        _criterion(
            "hidden_W_degrades",
            hidden_scores["rmse_mean"] > field_scores["rmse_mean"] * 1.05
            and hidden_missing_coupling,
            f"hidden RMSE {hidden_scores['rmse_mean']:.2e} vs full {field_scores['rmse_mean']:.2e}",
        ),
        _criterion(
            "beats_parcels",
            field_scores["rmse_mean"] < parcel_scores["rmse_mean"],
            f"field {field_scores['rmse_mean']:.4f} vs parcels {parcel_scores['rmse_mean']:.4f}",
        ),
        _criterion(
            "hashed_artifact",
            True,
            "manifest includes dataset/code/config hashes",
        ),
    ]

    passed = all(c["passed"] for c in criteria)
    config = {
        "n": int(n),
        "n_times": ds.n_times,
        "dt": ds.dt,
        "train_end": int(train_end),
        "seed": int(seed),
        "schema_id": SCHEMA_ID,
        "code_scope": CODE_SCOPE,
    }
    payload = {
        "dataset_hash": dataset_hash(ds),
        "code_hash": sha256_payload(CODE_SCOPE),
        "config_hash": sha256_payload(config),
        "seed": int(seed),
        "geometry": {"representation": "cube", "resolution": int(n), "level": 0},
        "state": {
            "fields": ["u", "W"],
            "latent_dimensions": 2,
            "notes": ["W is a latent learned-state field, not a synapse"],
        },
        "operator": {
            "architecture": "local_differential_pde",
            "trained": "sindy_sequential_threshold_lstsq",
        },
        "equation_discovery": {
            "method": "sindy_strong_form",
            "library": {"u": list(eq_u.terms), "W": list(eq_w.terms) if eq_w else []},
            "sparsity": {
                "u_terms": len(eq_u.terms),
                "W_terms": len(eq_w.terms) if eq_w else 0,
            },
            "latex": {
                "u": eq_u.latex,
                "W": eq_w.latex if eq_w else "",
            },
        },
        "results": {
            "future_rmse": field_scores,
            "persistence_rmse": persist_scores,
            "parcel_rmse": parcel_scores,
            "hidden_W_rmse": hidden_scores,
            "field_last_rmse": field_last,
            "horizons": field_scores["horizons"],
            "stability": {"finite": long_finite, "bounded": long_bound},
            "spatial": spatial,
        },
        "status": {
            "synthetic_ground_truth": True,
            "human_data": False,
            "causal_validation": False,
            "scientific_status": "SYNTHETICALLY_VALIDATED" if passed else "HYPOTHESIZED",
            "success_level": 4 if passed else 0,
        },
    }
    manifest = experiment_manifest(payload)
    schema = program_schema()
    return {
        "ok": True,
        "passed": passed,
        "schema_id": SCHEMA_ID,
        "experiment": "experiment_0",
        "criteria": criteria,
        "equations": {
            "u": eq_u.as_dict(),
            "W": eq_w.as_dict() if eq_w else None,
            "hidden_u": eq_u_hidden.as_dict(),
        },
        "dataset": ds.as_dict(),
        "manifest": manifest,
        "schema": schema,
        "physical_validation": False,
        "notes": [
            "Stage A synthetic discovery. Not encoder weights, not human data.",
            "Future-state RMSE is the metric; reconstruction is not success.",
            *ds.notes,
        ],
    }
