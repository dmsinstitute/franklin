"""Coupling estimators, scored against systems whose coupling is known.

The null case is the important one. An estimator that reports influence between
two independent noise series is worse than no estimator, because it will
confirm whatever coupling its user was hoping to find.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "nano"))

from franklin_nano.neural_field.coupling import (  # noqa: E402
    coupling_report,
    granger_causality,
    phase_locking_value,
    transfer_entropy,
)
from franklin_nano.neural_field.interface import (  # noqa: E402
    SimulatedPopulation,
    TissueInterface,
    bidirectional_session,
)

N = 1500


def _independent(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=N), rng.normal(size=N)


def _driven(strength=0.8, seed=0):
    """b is driven by a's past; a is autonomous."""

    rng = np.random.default_rng(seed)
    a = np.zeros(N)
    b = np.zeros(N)
    for t in range(1, N):
        a[t] = 0.6 * a[t - 1] + rng.normal(0, 1)
        b[t] = 0.3 * b[t - 1] + strength * a[t - 1] + rng.normal(0, 1)
    return a, b


def test_no_coupling_is_reported_between_independent_series():
    a, b = _independent()
    assert granger_causality(a, b) < 0.02
    assert granger_causality(b, a) < 0.02
    report = coupling_report(a, b)
    assert report.direction() == "no detectable coupling"


def test_granger_finds_the_driving_direction():
    a, b = _driven()
    forward = granger_causality(a, b)
    reverse = granger_causality(b, a)
    assert forward > 0.2
    assert forward > 5 * max(reverse, 1e-6)


def test_transfer_entropy_finds_the_driving_direction():
    a, b = _driven()
    assert transfer_entropy(a, b) > transfer_entropy(b, a)


def test_report_names_the_direction_for_a_known_driver():
    a, b = _driven()
    assert coupling_report(a, b).direction() == "forward"
    assert coupling_report(b, a).direction() == "reverse"


def test_coupling_strength_orders_correctly():
    weak = granger_causality(*_driven(strength=0.15, seed=1))
    strong = granger_causality(*_driven(strength=1.2, seed=1))
    assert strong > weak


def test_phase_locking_is_high_for_a_shifted_sine_and_low_for_noise():
    t = np.linspace(0, 40 * np.pi, N)
    assert phase_locking_value(np.sin(t), np.sin(t + 0.7)) > 0.9
    a, b = _independent(seed=3)
    assert phase_locking_value(a, b) < 0.5


def test_simulated_population_with_zero_gain_shows_no_coupling():
    """Ground truth: the population is told to ignore its stimulus."""

    population = SimulatedPopulation(coupling_gain=0.0, seed=1)
    rng = np.random.default_rng(2)

    def substrate(neural):
        # Substrate driven by its own noise only.
        return np.array([rng.normal()])

    trace = bidirectional_session(substrate, population, samples=900)
    report = coupling_report(
        trace["substrate"][:, 0], trace["population"][:, 0]
    )
    assert report.granger_forward < 0.05


def test_simulated_population_with_gain_shows_forward_coupling():
    population = SimulatedPopulation(coupling_gain=8.0, seed=1)
    rng = np.random.default_rng(2)
    state = {"x": 0.0}

    def substrate(neural):
        state["x"] = 0.7 * state["x"] + rng.normal(0, 0.1)
        return np.array([state["x"]])

    trace = bidirectional_session(substrate, population, samples=900)
    report = coupling_report(
        trace["substrate"][:, 0], trace["population"][:, 0]
    )
    assert report.granger_forward > report.granger_reverse


def test_tissue_interface_is_unavailable_and_says_why():
    interface = TissueInterface()
    ok, why = interface.available()
    assert not ok
    assert "regulated" in why and "IRB" in why
    with pytest.raises(NotImplementedError):
        interface.step(np.zeros(1))


def test_a_session_refuses_an_unavailable_interface():
    with pytest.raises(RuntimeError, match="unavailable"):
        bidirectional_session(lambda x: np.zeros(1), TissueInterface(), samples=10)
