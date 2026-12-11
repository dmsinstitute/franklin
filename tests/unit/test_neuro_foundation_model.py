"""Franklin Neuro MBFM — experiments 0–6 on a synthetic cube."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "neuro"))

from franklin_neuro.benchmark.episode import FoundationModelAdapter  # noqa: E402
from franklin_neuro.foundation_model import (  # noqa: E402
    SCHEMA_ID,
    program_schema,
    run_experiment,
    run_experiment0,
)
from franklin_neuro.foundation_model.spec import REFUSED  # noqa: E402
from franklin_neuro import __version__  # noqa: E402


def test_experiment0_meets_acceptance_criteria():
    payload = run_experiment0(seed=0, n=8)
    assert payload["ok"] is True
    assert payload["passed"] is True
    assert payload["physical_validation"] is False
    assert payload["schema_id"] == SCHEMA_ID
    by_name = {c["name"]: c for c in payload["criteria"]}
    required = {
        "reproducible_synthetic_plant",
        "beats_persistence",
        "recover_u_term_set",
        "recover_coefficients",
        "recover_spatial_coefficients",
        "long_rollout_stable",
        "fast_u_vs_slow_W",
        "hidden_W_degrades",
        "beats_parcels",
        "hashed_artifact",
    }
    assert required <= set(by_name)
    assert all(by_name[name]["passed"] for name in required)
    assert payload["manifest"]["digest"]
    assert payload["manifest"]["status"]["synthetic_ground_truth"] is True
    assert payload["manifest"]["status"]["human_data"] is False
    assert payload["manifest"]["status"]["scientific_status"] == "SYNTHETICALLY_VALIDATED"


def test_recovered_equations_are_synthetic_not_biological():
    payload = run_experiment0(seed=1, n=8)
    u_eq = payload["equations"]["u"]
    w_eq = payload["equations"]["W"]
    terms_u = {row["term"] for row in u_eq["equation"]}
    terms_w = {row["term"] for row in w_eq["equation"]}
    assert {"u", "u^3", "W*u", "laplacian(u)", "I"} <= terms_u
    assert {"u^2", "W", "laplacian(W)"} <= terms_w
    assert u_eq["scientific_status"] == "SYNTHETICALLY_VALIDATED"
    assert w_eq["scientific_status"] == "SYNTHETICALLY_VALIDATED"
    assert "not a synapse" in " ".join(payload["dataset"]["plant"]["notes"]).lower()


def test_schema_is_the_multiscale_program():
    schema = program_schema()
    assert schema["physical_validation"] is False
    assert schema["working_name"] == "Multiscale Brain Foundation Model"
    assert schema["abbrev"] == "MBFM"
    assert schema["literature_abbrev"] == "BFM"
    assert "missing" not in schema
    assert schema["coefficient_map"]["name"] == "G"
    assert schema["coupling"]["bidirectional"] is True
    ids = [row["id"] for row in schema["scale_levels"]]
    assert ids == ["molecular", "cell", "circuit", "regional_field", "whole_brain_field"]
    exp_ids = [row["id"] for row in schema["experiments"]]
    assert exp_ids == [
        "experiment_0",
        "experiment_1",
        "experiment_2",
        "experiment_3",
        "experiment_4",
        "experiment_5",
        "experiment_6",
    ]
    assert schema["first_experiment"] == "experiment_0"
    assert "thought_decoding" in REFUSED
    assert "complete_brain_model" in schema["refused"]
    assert "F_cell" not in schema
    operators = {row["operator"] for row in schema["scale_levels"]}
    assert {"F_cell", "F_circuit", "F_field", "F_wholebrain", "F_molecular"} <= operators


def test_foundation_model_adapter_is_still_missing_weights():
    adapter = FoundationModelAdapter()
    available, reason = adapter.availability()
    assert available is False
    assert "weight" in reason.lower() or "encoder" in reason.lower()
    with pytest.raises(NotImplementedError):
        adapter.run()


def test_coefficient_map_G_matches_experiment0_when_extra_weights_are_zero():
    from franklin_neuro.foundation_model.coupling import (
        CoefficientMapParams,
        G,
        composition_fields,
    )
    from franklin_neuro.foundation_model.data import PlantParams, coefficient_maps

    n = 8
    ax = np.linspace(-1.0, 1.0, n)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    d, a, b = G(composition_fields({"x": x, "y": y, "z": z}), CoefficientMapParams())
    d0, a0, b0 = coefficient_maps(n, PlantParams())
    assert np.allclose(d, d0)
    assert np.allclose(a, a0)
    assert np.allclose(b, b0)


def test_neuro_version_is_19():
    parts = __version__.split(".")
    assert int(parts[0]) > 1 or (int(parts[0]) == 1 and int(parts[1]) >= 9)


@pytest.mark.parametrize("experiment_id", [1, 2, 3, 4, 5, 6])
def test_experiments_1_through_6_pass(experiment_id):
    payload = run_experiment(experiment_id, seed=0, n=8)
    assert payload["ok"] is True
    assert payload["passed"] is True, {
        c["name"]: (c["passed"], c["detail"]) for c in payload.get("criteria", [])
    }
    assert payload["physical_validation"] is False
    assert payload["experiment"] == f"experiment_{experiment_id}"
