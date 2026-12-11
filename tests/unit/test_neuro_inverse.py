"""Franklin Neuro v1.0: analytic lead field, inverse baselines, recovery judge."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "neuro"))

from franklin_neuro.forward.analytic_lead_field import (  # noqa: E402
    build_analytic_lead_field,
    project_sources,
)
from franklin_neuro.forward.lead_field import SimnibsLeadFieldAdapter  # noqa: E402
from franklin_neuro.inverse.classical import localize_loreta, localize_mne  # noqa: E402
from franklin_neuro.inverse.field_informed import localize_field_informed  # noqa: E402
from franklin_neuro.inverse.metrics import compare_localization  # noqa: E402
from franklin_neuro.models.corticothalamic import (  # noqa: E402
    CorticothalamicModel,
    calibrate_drive,
)
from franklin_neuro.models.field import (  # noqa: E402
    CorticalField,
    simulate_field,
    source_currents_from_field,
)
from franklin_neuro.validation.localization import (  # noqa: E402
    pinned_recovery_fixtures,
    run_recovery_suite,
)


@pytest.fixture(scope="module")
def lead_field():
    return build_analytic_lead_field(n_sources=48, seed=0, n_terms=20)


def test_analytic_lead_field_is_estimated_not_physical(lead_field):
    assert lead_field.geometry_class == "analytic_3sphere"
    assert lead_field.G.shape == (lead_field.n_sensors, lead_field.n_sources)
    assert lead_field.physical_validation is False
    assert lead_field.fidelity == "estimated"
    assert lead_field.content_sha256


def test_project_sources_shapes(lead_field):
    x = np.zeros((5, lead_field.n_sources))
    x[:, 3] = 10.0
    y = project_sources(lead_field, x, noise_std_uv=0.01, seed=1)
    assert y.shape == (5, lead_field.n_sensors)


def test_simnibs_still_refuses():
    adapter = SimnibsLeadFieldAdapter()
    available, why = adapter.availability()
    assert not available
    with pytest.raises(NotImplementedError):
        adapter.run()


def test_mne_and_loreta_return_localization_results(lead_field):
    x = np.zeros(lead_field.n_sources)
    x[7] = 50.0
    y = project_sources(lead_field, x, noise_std_uv=0.05, seed=2)
    mne = localize_mne(lead_field, y)
    loreta = localize_loreta(lead_field, y)
    assert mne.method == "mne"
    assert loreta.method == "loreta"
    assert mne.audit.independent_of_localization_target()
    assert loreta.audit.independent_of_localization_target()
    assert mne.physical_validation is False


def test_field_currents_map_onto_lead_field_grid(lead_field):
    calibrated, _ = calibrate_drive(CorticothalamicModel(), target_phi_e=10.0)
    trace = simulate_field(
        CorticalField(model=calibrated, grid=12),
        duration_s=2.0,
        burn_in_s=0.5,
        sample_every=20,
        seed=4,
    )
    currents = source_currents_from_field(trace, lead_field, scale_nam_per_rate=0.5)
    assert currents.shape == (len(trace.times_s), lead_field.n_sources)
    y = project_sources(lead_field, currents, noise_std_uv=0.0)
    assert y.shape[1] == lead_field.n_sensors


def test_field_informed_audit_is_independent_of_target(lead_field):
    x = np.zeros((8, lead_field.n_sources))
    x[:, 5] = np.linspace(0, 40, 8)
    y = project_sources(lead_field, x, noise_std_uv=0.02, seed=3)
    result = localize_field_informed(lead_field, y, n_atoms=1)
    assert result.method == "field_informed"
    assert result.audit.independent_of_localization_target()


def test_compare_localization_types_metrics(lead_field):
    true = np.zeros((6, lead_field.n_sources))
    true[:, 4] = 30.0
    y = project_sources(lead_field, true, noise_std_uv=0.02, seed=8)
    loreta = localize_loreta(lead_field, y)
    field = localize_field_informed(
        lead_field, y, n_atoms=1, lambda_spatial=loreta.lambda_
    )
    comparison = compare_localization(
        loreta, field, true, lead_field.source_positions_m
    )
    assert "localization_error_m" in comparison.loreta.as_dict()
    assert comparison.independent_of_localization_target


def test_pinned_recovery_suite_field_informed_beats_loreta():
    """v1.0 acceptance: mean error and dispersion strictly better than LORETA."""

    suite = run_recovery_suite(pinned_recovery_fixtures())
    assert suite.field_beats_loreta
    assert suite.mean_field_error_m < suite.mean_loreta_error_m
    assert suite.mean_field_dispersion_m < suite.mean_loreta_dispersion_m
    assert suite.audit.as_dict()["independent_of_localization_target"]
    body = suite.as_dict()
    assert body["physical_validation"] is False
    assert body["n_fixtures"] == 4
