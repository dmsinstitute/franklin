"""System identification: the refusals, and the model-class verdict.

The verdict is the part of the reality loop that is easy to write and easy to
make useless. If it never fires, the loop refits forever; if it fires on the
first bad cycle, it abandons a model that only needed another experiment. These
tests drive it with histories whose right answer is known.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "nano"))

from franklin_nano.core.provenance import (  # noqa: E402
    Provenance,
    inferred,
    measured,
    simulated,
)
from franklin_nano.system_identification.identify import (  # noqa: E402
    IdentificationState,
    compare,
    fit_parameters,
    residual_whiteness,
)


def test_comparing_against_a_simulated_observation_is_refused():
    """The failure that makes a reality loop unfalsifiable."""

    prediction = simulated(1.0, "S", source="sim", sigma=0.1)
    fake = simulated(1.05, "S", source="sim", sigma=0.1)
    with pytest.raises(ValueError, match="reality-correction compares"):
        compare(prediction, fake, "conductance")


def test_comparing_against_a_measurement_is_allowed():
    prediction = simulated(1.0, "S", source="sim", sigma=0.1)
    observation = measured(1.05, "S", source="daq", sigma=0.05)
    result = compare(prediction, observation, "conductance")
    assert result.agrees
    assert result.z_score < 1.0


def test_a_prediction_without_uncertainty_cannot_agree_with_anything():
    prediction = simulated(1.0, "S", source="sim")  # no sigma
    observation = measured(1.0, "S", source="daq", sigma=0.01)
    result = compare(prediction, observation, "conductance")
    assert not result.agrees


def test_unknown_uncertainty_reads_as_infinite_not_zero():
    """A guess must not outrank evidence in a tolerance test."""

    assert simulated(1.0, "S", source="x").relative_sigma() == float("inf")
    assert measured(1.0, "S", source="x", sigma=0.1).relative_sigma() == pytest.approx(0.1)


def test_whiteness_is_high_for_noise_and_low_for_structured_residual():
    rng = np.random.default_rng(0)
    assert residual_whiteness(rng.normal(size=400)) > 0.5
    ramp = np.linspace(-1, 1, 400) + 0.01 * rng.normal(size=400)
    assert residual_whiteness(ramp) < 0.2


def test_a_settling_fit_is_called_sufficient():
    state = IdentificationState()
    for step, error in enumerate([1.0, 0.5, 0.25, 0.12]):
        state.record({"a": 1.0 + 0.001 * step}, error, whiteness=0.9)
    verdict = state.verdict()
    assert verdict["conclusion"] == "parameters_sufficient"


def test_structured_residuals_plus_a_stalled_error_condemn_the_model_class():
    state = IdentificationState()
    for step in range(4):
        # Error stops improving, residual stays structured.
        state.record({"a": 1.0 + 0.001 * step}, 0.40, whiteness=0.1)
    verdict = state.verdict()
    assert verdict["conclusion"] == "model_class_inadequate"
    assert verdict["signals"]["residuals_structured"]
    assert verdict["signals"]["error_stalled"]


def test_one_signal_alone_only_earns_a_watch():
    """A single structural signal happens for benign reasons."""

    state = IdentificationState()
    for step, error in enumerate([1.0, 0.5, 0.25, 0.12]):
        state.record({"a": 1.0}, error, whiteness=0.1)  # structured only
    assert state.verdict()["conclusion"] == "watch"


def test_drifting_parameters_are_detected():
    state = IdentificationState()
    for value in (1.0, 2.0, 4.0):
        state.record({"a": value}, 0.5, whiteness=0.9)
    assert state.drifting()


def test_fit_parameters_recovers_a_known_coefficient():
    truth = 2.5

    def simulate(parameters):
        return parameters["gain"] * np.linspace(0, 1, 80)

    observed = truth * np.linspace(0, 1, 80)
    fitted, loss, residual = fit_parameters(
        simulate,
        observed,
        initial={"gain": 1.0},
        bounds={"gain": (0.0, 5.0)},
        iterations=60,
    )
    assert abs(fitted["gain"] - truth) < 0.2
    assert loss < 1e-2
