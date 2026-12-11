"""Franklin Neuro v0.1: module boundary, the loop model, spectra, and the
structural test with its null.

The neuro module's whole risk is confirmation: a model with a dozen gains will
reproduce almost any spectrum, and a peak finder on a dense spectrum will
confirm almost any hypothesis. Several tests here check the *tests*.
"""

from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "neuro"))

from franklin_neuro.analysis.spectrum import BANDS, power_spectrum  # noqa: E402
from franklin_neuro.core.provenance import (  # noqa: E402
    Evidence,
    EvidenceAudit,
    Parameter,
    fitted_to_spectra,
    measured,
)
from franklin_neuro.models.corticothalamic import (  # noqa: E402
    CorticothalamicModel,
    calibrate_drive,
    simulate,
    steady_state,
)

CORE = ROOT / "src" / "physical_agent"


# -- boundary -------------------------------------------------------------- #


def test_core_never_imports_neuro():
    offenders = []
    for path in CORE.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for name in names:
                if name.split(".")[0] == "franklin_neuro":
                    offenders.append(f"{path.relative_to(ROOT)} imports {name}")
    assert not offenders, "Core must run without Neuro:\n  " + "\n  ".join(offenders)


def test_neuro_is_independent_of_its_sibling_modules():
    offenders = []
    for path in (ROOT / "modules" / "neuro").rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for sibling in ("franklin_nano", "franklin_bio"):
            if sibling in source:
                offenders.append(f"{path.relative_to(ROOT)} references {sibling}")
    assert not offenders, f"Neuro depends on a sibling: {offenders}"


# -- evidence -------------------------------------------------------------- #


def test_a_measurement_must_name_a_species():
    with pytest.raises(ValueError, match="names no species"):
        Parameter("alpha", 75.0, "1/s", Evidence.MEASURED_IN_MAMMAL)
    assert measured("alpha", 75.0, "1/s", species="cat",
                    evidence=Evidence.MEASURED_IN_MAMMAL).species == "cat"


def test_spectrum_fitted_parameters_break_spectral_independence():
    """The distinction the module is built around."""

    clean = EvidenceAudit("spectrum", [
        measured("a", 1.0, "1/s", species="cat", evidence=Evidence.MEASURED_IN_MAMMAL),
    ])
    assert clean.independent_of_spectra()

    tainted = EvidenceAudit("spectrum", [fitted_to_spectra("gain", 1.0, "V.s")])
    assert not tainted.independent_of_spectra()
    assert "cannot be evidence" in tainted.qualify()


def test_fitting_to_a_firing_rate_does_not_break_spectral_independence():
    """Calibrating the drive to a measured firing rate is not circular for a
    claim about spectra — which is why it uses a different tier."""

    calibrated, record = calibrate_drive(CorticothalamicModel(), target_phi_e=10.0)
    assert record.evidence is Evidence.FITTED_TO_OTHER
    audit = EvidenceAudit("spectrum", calibrated.parameters() + [record])
    assert audit.independent_of_spectra()


# -- operating point ------------------------------------------------------- #


def test_the_default_gains_saturate_and_the_solver_says_so():
    """Recorded because it was the first failure: every population pinned at
    q_max, giving a flat trace and an empty spectrum."""

    state = steady_state(CorticothalamicModel())
    assert state["saturation"] > 0.9
    assert not state["usable"]


def test_calibration_finds_a_usable_operating_point():
    calibrated, _ = calibrate_drive(CorticothalamicModel(), target_phi_e=10.0)
    state = steady_state(calibrated)
    assert state["usable"]
    assert state["saturation"] < 0.3
    assert 3.0 < state["phi_e"] < 20.0


def test_a_calibrated_run_is_stable_and_not_flat():
    calibrated, _ = calibrate_drive(CorticothalamicModel(), target_phi_e=10.0)
    trace = simulate(calibrated, duration_s=8.0, seed=1)
    assert trace.stable
    assert trace.phi_e.std() > 0.0


# -- spectrum -------------------------------------------------------------- #


def test_spectrum_recovers_a_planted_sine_over_noise():
    rng = np.random.default_rng(0)
    dt = 1e-3
    t = np.arange(0, 40.0, dt)
    signal = np.sin(2 * np.pi * 10.0 * t) + 0.5 * rng.standard_normal(len(t))
    spectrum = power_spectrum(signal, dt, segment_s=4.0)
    peak = spectrum.dominant_peak()
    assert peak is not None
    assert abs(peak.frequency_hz - 10.0) < 0.5
    assert peak.band == "alpha"


def test_pink_noise_gets_a_positive_aperiodic_exponent_and_no_strong_peak():
    """A 1/f background must not be reported as a rhythm."""

    rng = np.random.default_rng(1)
    dt = 1e-3
    white = rng.standard_normal(2 ** 16)
    spectrum_white = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(len(white), dt)
    freqs[0] = freqs[1]
    pink = np.fft.irfft(spectrum_white / np.sqrt(freqs))
    spectrum = power_spectrum(pink, dt, segment_s=4.0, min_prominence_db=6.0)
    assert spectrum.aperiodic_exponent > 0.5
    assert spectrum.dominant_peak() is None


def test_a_constant_signal_yields_no_spectrum_rather_than_a_spurious_one():
    spectrum = power_spectrum(np.ones(4096), 1e-3)
    assert spectrum.peaks == []
    assert any("constant" in note for note in spectrum.notes)


def test_the_corticothalamic_model_produces_an_alpha_peak_on_a_1_over_f_background():
    calibrated, _ = calibrate_drive(CorticothalamicModel(), target_phi_e=10.0)
    trace = simulate(calibrated, duration_s=30.0, seed=1)
    spectrum = power_spectrum(trace.phi_e, trace.dt)
    assert 0.5 < spectrum.aperiodic_exponent < 2.0     # 1/f-like
    peak = spectrum.dominant_peak()
    assert peak is not None and peak.band == "alpha"


# -- the structural test, and the test of the test ------------------------- #


def test_tracking_slope_is_undefined_for_a_constant_target():
    """A constant target has no slope, and reporting one would invite a reader
    to believe a number that means nothing."""

    from franklin_neuro.validation.structural import TrackingResult

    result = TrackingResult("null", [10.0] * 4, [10.1, 9.9, 10.2, 9.8],
                            0.02, 3.0, 7.0)
    assert np.isnan(result.slope())
    assert result.as_dict()["slope"] is None


def test_a_dense_spectrum_makes_the_structural_test_report_inconclusive():
    """The failure this whole apparatus exists to catch.

    With peaks everywhere, the nearest peak to any target is close by
    construction, and a naive reading looks like clean confirmation.
    """

    from franklin_neuro.validation.structural import StructuralTest, TrackingResult

    hypothesis = TrackingResult("f = 1/t0", [16.7, 11.9, 10.0, 8.3],
                                [16.6, 11.9, 10.1, 8.3], 0.01, 28.9, 1.0)
    null = TrackingResult("null", [10.0] * 4, [10.0] * 4, 0.05, 28.9, 1.0)
    supported, verdict = StructuralTest(hypothesis, null).supported()
    assert not supported
    assert "cannot discriminate" in verdict


def test_a_hypothesis_that_barely_beats_its_null_is_not_supported():
    from franklin_neuro.validation.structural import StructuralTest, TrackingResult

    hypothesis = TrackingResult("f = 1/t0", [16.7, 11.9, 10.0, 8.3],
                                [15.0, 12.5, 10.5, 8.0], 0.08, 3.0, 7.0)
    null = TrackingResult("null", [10.0] * 4, [10.0] * 4, 0.10, 3.0, 7.0)
    supported, verdict = StructuralTest(hypothesis, null).supported()
    assert not supported
    assert "below the" in verdict


@pytest.mark.slow
def test_alpha_tracks_the_loop_delay_better_than_a_fixed_target():
    """The headline structural result, run end to end."""

    from franklin_neuro.validation.structural import alpha_tracks_loop_delay

    test = alpha_tracks_loop_delay(
        CorticothalamicModel(), delays_s=(0.070, 0.100, 0.120, 0.140, 0.160),
        duration_s=30.0,
    )
    supported, verdict = test.supported()
    assert test.hypothesis.peaks_per_spectrum < 8.0
    assert test.hypothesis.mean_relative_error < test.null.mean_relative_error
    assert supported, verdict
