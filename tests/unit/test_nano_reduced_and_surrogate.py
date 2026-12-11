"""Reduced model and surrogate, checked against systems whose answer is known.

Fitting code is easy to write and easy to get subtly wrong, and a fit that
returns *something* looks identical to a fit that works. So each test here
drives data from a system whose behaviour is known in advance and asks whether
the fitted model reproduces it — including the case where it should fail.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "nano"))

from franklin_nano.computational_matter import metrics as cm  # noqa: E402
from franklin_nano.simulation.reduced.fit import fit_reduced_model  # noqa: E402
from franklin_nano.simulation.surrogate.model import (  # noqa: E402
    MIN_TRAINING_POINTS,
    Surrogate,
    SurrogateStore,
)


def _leaky_integrator(n=600, leak=0.85, seed=0):
    """A known leaky reservoir: three channels with different time constants."""

    rng = np.random.default_rng(seed)
    drive = rng.uniform(-1.0, 1.0, n)
    leaks = np.array([leak, leak * 0.6, leak * 0.3])
    gains = np.array([1.0, 0.7, 0.4])
    state = np.zeros(3)
    out = np.empty((n, 3))
    for t in range(n):
        state = leaks * state + gains * drive[t]
        out[t] = state
    return drive, out


def test_reduced_model_reproduces_a_known_linear_system():
    drive, channels = _leaky_integrator()
    model = fit_reduced_model(channels, drive, n_modes=3, quadratic=False)
    # A linear system is exactly representable, so both errors should be tiny —
    # and free-run is the one that matters, because one-step error is small
    # even for a model that has learned nothing but persistence.
    assert model.one_step_error < 1e-3
    assert model.free_run_error < 1e-2
    assert model.explained_variance > 0.99


def test_free_run_error_exposes_a_model_that_only_learned_persistence():
    """White noise has no dynamics; free-run must not claim to predict it."""

    rng = np.random.default_rng(1)
    channels = rng.normal(size=(600, 3))
    drive = rng.uniform(-1, 1, 600)
    model = fit_reduced_model(channels, drive, n_modes=3, quadratic=False)
    assert model.free_run_error > 0.5


def test_reduced_model_refuses_a_record_too_short_to_fit():
    drive, channels = _leaky_integrator(n=50)
    with pytest.raises(ValueError, match="at least 32 samples"):
        fit_reduced_model(channels[:60], drive[:60], n_modes=3)


def test_memory_capacity_is_high_for_a_leaky_integrator():
    drive, channels = _leaky_integrator()
    total, curve = cm.memory_capacity(drive, channels, max_delay=20)
    assert total > 1.0
    # Memory must decay with delay, not persist flat: a flat curve means the
    # readout is recovering something other than the input's recent history.
    assert curve[0] > curve[-1]


def test_memory_capacity_is_zero_for_a_state_independent_of_the_drive():
    rng = np.random.default_rng(2)
    drive = rng.uniform(-1, 1, 600)
    channels = rng.normal(size=(600, 4))
    total, _ = cm.memory_capacity(drive, channels, max_delay=20)
    assert total < 0.25


def test_nonlinearity_is_zero_for_noise_and_positive_for_a_squaring_medium():
    """The regression this metric was rewritten for.

    An earlier definition scored 'variance a linear model failed to explain',
    which returned 1.0 for pure noise — the highest possible score for a medium
    doing nothing at all.
    """

    rng = np.random.default_rng(3)
    drive = rng.uniform(-1, 1, 600)

    noise = rng.normal(size=(600, 3))
    assert cm.nonlinearity_index(drive, noise) < 0.15

    squared = np.column_stack([drive**2, np.roll(drive, 1) ** 2, drive**2 * 0.5])
    assert cm.nonlinearity_index(drive, squared) > 0.5


def test_effective_dimensionality_counts_independent_directions():
    rng = np.random.default_rng(4)
    base = rng.normal(size=(600, 1))
    duplicated = np.hstack([base, base * 2.0, base * -1.0])
    assert cm.effective_dimensionality(duplicated) < 1.2

    independent = rng.normal(size=(600, 4))
    assert cm.effective_dimensionality(independent) > 3.0


def test_surrogate_refuses_to_fit_below_its_minimum():
    store = SurrogateStore()
    for index in range(MIN_TRAINING_POINTS - 1):
        store.observe({"a": float(index)}, {"y": float(index)})
    ready, why = store.ready_for("y")
    assert not ready and "untrained" in why
    with pytest.raises(ValueError, match="below the"):
        Surrogate(["a"], "y").fit(store.data)


def test_surrogate_predicts_a_smooth_function_and_reports_spread():
    store = SurrogateStore()
    rng = np.random.default_rng(5)
    for _ in range(40):
        a = float(rng.uniform(0, 1))
        b = float(rng.uniform(0, 1))
        store.observe({"a": a, "b": b}, {"y": a * a + 0.5 * b})
    model = store.train("y")
    mean, sigma = model.predict({"a": 0.5, "b": 0.5})
    assert abs(mean - (0.25 + 0.25)) < 0.15
    assert sigma >= 0.0
