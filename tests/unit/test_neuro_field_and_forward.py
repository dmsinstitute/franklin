"""Franklin Neuro: spatial field, forward projection, EEG feature comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "neuro"))

from franklin_neuro.analysis.spectrum import power_spectrum  # noqa: E402
from franklin_neuro.forward.lead_field import (  # noqa: E402
    SimnibsLeadFieldAdapter,
    project_to_scalp,
)
from franklin_neuro.models.corticothalamic import (  # noqa: E402
    CorticothalamicModel,
    calibrate_drive,
)
from franklin_neuro.models.field import CorticalField, simulate_field  # noqa: E402
from franklin_neuro.validation.eeg_features import (  # noqa: E402
    adult_resting_references,
    compare_to_reference,
)


@pytest.fixture(scope="module")
def trace():
    calibrated, _ = calibrate_drive(CorticothalamicModel(), target_phi_e=10.0)
    return simulate_field(
        CorticalField(model=calibrated, grid=16),
        duration_s=16.0, burn_in_s=2.0, sample_every=2, seed=2,
    )


def test_the_field_declares_its_own_stability_limit():
    """Exceeding it grows a checkerboard that resembles fast neural activity,
    which is the most dangerous kind of numerical failure."""

    cortex = CorticalField(grid=16)
    assert cortex.stable_dt() > 0
    unstable = simulate_field(cortex, duration_s=0.2, burn_in_s=0.05,
                              dt=cortex.stable_dt() * 4)
    assert any("stability limit" in note for note in unstable.notes)


def test_the_field_is_stable_and_spatially_varying(trace):
    assert trace.stable
    assert trace.phi.ndim == 3
    # Not uniform: a field that is identical everywhere is a point model.
    assert trace.phi.std(axis=(1, 2)).mean() > 0.0


def test_coherence_length_is_finite_and_of_order_the_axon_range(trace):
    length = trace.coherence_length_m()
    assert 0.0 < length < trace.dx * trace.phi.shape[1]


def test_the_field_keeps_the_alpha_peak_of_the_point_model(trace):
    """Space changes linewidth, not the loop frequency."""

    spectrum = power_spectrum(trace.point_signal(0, 0), trace.dt, segment_s=4.0)
    peak = spectrum.alpha_peak()
    assert peak is not None
    assert 8.0 <= peak.frequency_hz <= 13.0


# -- forward --------------------------------------------------------------- #


def test_projection_reduces_to_the_requested_electrode_count(trace):
    projection = project_to_scalp(trace, n_electrodes=9)
    assert projection.channels.shape == (len(trace.times_s), 9)
    assert projection.positions_m.shape == (9, 2)


def test_wider_spatial_averaging_cancels_incoherent_activity(trace):
    """The coherence-filter claim, checked rather than asserted.

    Gamma is broadband and spatially incoherent, so it must fall monotonically
    as the averaging patch grows.
    """

    shares = []
    for spread in (0.01, 0.05, 0.20):
        projection = project_to_scalp(trace, n_electrodes=4, point_spread_m=spread)
        spectrum = power_spectrum(projection.channels[:, 0], projection.dt,
                                  segment_s=4.0)
        shares.append(spectrum.relative_band_power()["gamma"])
    assert shares[0] > shares[1] > shares[2]


def test_the_real_forward_model_is_declared_and_refuses(trace):
    adapter = SimnibsLeadFieldAdapter()
    available, why = adapter.availability()
    assert not available
    assert "localisation" in why or "not implemented" in why
    assert "source_localisation" in adapter.provides()
    with pytest.raises(NotImplementedError):
        adapter.run()


def test_projection_says_its_amplitudes_are_arbitrary(trace):
    projection = project_to_scalp(trace, n_electrodes=4)
    assert any("arbitrary" in note for note in projection.notes)
    assert any("gaussian_spread" in note for note in projection.notes)


# -- EEG features ---------------------------------------------------------- #


def test_reference_ranges_are_human_measurements():
    for reference in adult_resting_references():
        assert reference.parameter.species == "human"
        assert reference.parameter.is_human()
        assert reference.low < reference.high


def test_the_simulated_scalp_spectrum_lands_inside_human_ranges(trace):
    projection = project_to_scalp(trace, n_electrodes=9)
    spectrum = power_spectrum(projection.channels[:, 4], projection.dt,
                              segment_s=4.0)
    comparison = compare_to_reference(spectrum, audit=projection.audit)
    assert comparison.score() >= 0.6, comparison.verdict()
    assert comparison.as_dict()["independent_of_spectra"]


def test_a_missing_alpha_peak_scores_as_a_failure_not_a_skip():
    """Silently skipping an unmeasurable feature would inflate the score."""

    rng = np.random.default_rng(0)
    white = rng.standard_normal(40000)
    spectrum = power_spectrum(white, 1e-3, segment_s=4.0, min_prominence_db=8.0)
    comparison = compare_to_reference(spectrum)
    names = [c.feature for c in comparison.failed()]
    assert "alpha_peak_frequency" in names
    assert any("scored as a failure" in note for note in comparison.notes)
