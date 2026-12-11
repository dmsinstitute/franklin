"""Franklin Model Discovery Engine — v0.1 gate."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("numpy")

from physical_agent.model_discovery.dataset import load_csv
from physical_agent.model_discovery.domains import brain
from physical_agent.model_discovery.graph import ModelGraph, ModelNode
from physical_agent.model_discovery.program import run_benchmark, run_suite
from physical_agent.model_discovery.spec import SCHEMA_ID, program_schema


def test_v01_suite_recovers_ode_and_pde_terms():
    payload = run_suite(seed=0)
    assert payload["ok"] is True
    assert payload["passed"] is True
    assert payload["physical_validation"] is False
    names = {row["name"] for row in payload["benchmarks"]}
    assert names == {
        "oscillator",
        "van_der_pol",
        "lotka_volterra",
        "diffusion",
        "burgers",
        "fisher_kpp",
    }
    assert all(row["passed"] for row in payload["benchmarks"])


def test_oscillator_equations_are_explicit():
    payload = run_benchmark("oscillator", seed=0)
    assert payload["passed"] is True
    eqs = {row["state"]: {t["term"] for t in row["rhs"]} for row in payload["best"]["equations"]}
    assert eqs["x"] == {"y"}
    assert eqs["y"] == {"x"}
    assert payload["artifact"]["digest"]
    assert payload["best"]["status"] == "SYNTHETICALLY_RECOVERED"


def test_ingest_csv_roundtrip(tmp_path: Path):
    import numpy as np

    t = np.arange(20, dtype=float) * 0.05
    x = np.cos(t)
    y = -np.sin(t)
    path = tmp_path / "series.csv"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("t,x,y\n")
        for ti, xi, yi in zip(t, x, y):
            handle.write(f"{ti},{xi},{yi}\n")
    ds = load_csv(path)
    assert ds.kind == "ode"
    assert ds.state_names() == ["x", "y"]
    assert ds.n_times == 20


def test_schema_is_structure_search_not_first_brain_equations():
    schema = program_schema()
    assert schema["schema_id"] == SCHEMA_ID
    assert "structure" in schema["primary_loop"] or "fit" in schema["primary_loop"]
    assert "first to learn brain equations" in schema["not_the_claim"]
    assert schema["physical_validation"] is False
    assert "sparse_library" in schema["search_backends"]
    assert "weak_sindy" in schema["search_backends"]
    assert schema["invention_implemented"] is False
    assert "û(x,t)" in schema["latent_field_target"]
    assert "Brunton" in schema["baseline_papers"][0]


def test_brain_domain_does_not_assume_neural_fields():
    payload = brain(seed=0)
    assert payload["passed"] is True
    assert "pde_fields" in payload["model_families"]
    assert payload["priors"]["treated_as_facts"] is False


def test_model_graph_couples_nodes():
    g = ModelGraph()
    g.add(ModelNode("motor", "ode", {"eq": "I"}))
    g.add(ModelNode("load", "ode", {"eq": "theta"}))
    g.couple("motor", "load", "torque")
    payload = g.as_dict()
    assert "motor" in payload["nodes"]
    assert payload["couplings"][0]["variable"] == "torque"


def test_evolutionary_backend_returns_a_model():
    payload = run_benchmark("oscillator", backend="evolutionary", seed=0)
    assert payload["ok"] is True
    assert payload["best"]["equations"]
    assert payload["physical_validation"] is False


def test_weak_sindy_recovers_oscillator():
    payload = run_benchmark("oscillator", backend="weak_sindy", seed=0)
    assert payload["ok"] is True
    eqs = {row["state"]: {t["term"] for t in row["rhs"]} for row in payload["best"]["equations"]}
    assert "y" in eqs["x"]
    assert "x" in eqs["y"]
    assert payload["physide"]["consumer"] == "physide"


def test_suggested_experiment_when_candidates_disagree():
    payload = run_benchmark("oscillator", seed=0)
    suggestion = payload.get("suggested_next_experiment")
    assert suggestion is None or suggestion.get("ok") is True


def test_continuous_worker_writes_artifacts(tmp_path: Path):
    from physical_agent.model_discovery.program import run_continuous

    payload = run_continuous(
        jobs=[{"benchmark": "oscillator", "backend": "sparse_library"}],
        artifact_dir=str(tmp_path),
        seed=0,
    )
    assert payload["ok"] is True
    assert payload["n_jobs"] == 1
    written = Path(payload["jobs"][0]["path"])
    assert written.is_file()
    assert payload["jobs"][0]["passed"] is True


def test_discover_page_markup():
    src = Path(__file__).resolve().parents[2] / "src/physical_agent/hardware/science_pages.py"
    text = src.read_text(encoding="utf-8")
    assert "def discover_page" in text
    assert "/api/discover" in text
    assert "Model Discovery Engine" in text
    assert "failure-ladder" in text
    assert "latent-gap" in text


def test_weak_pde_uses_integration_by_parts():
    import inspect

    from physical_agent.model_discovery.library import weak_pde_design

    src = inspect.getsource(weak_pde_design)
    assert "theta, y, used = pde_design" not in src
    assert "phi_xx" in src
    assert "laplacian_1d" not in src


def test_weak_sindy_recovers_diffusion():
    payload = run_benchmark("diffusion", backend="weak_sindy", seed=0)
    assert payload["ok"] is True
    eqs = {row["state"]: {t["term"] for t in row["rhs"]} for row in payload["best"]["equations"]}
    assert "laplacian(u)" in eqs["u"]
    assert payload["physical_validation"] is False


def test_a1_driven_recovers_when_I_is_observed():
    payload = run_benchmark("a1_driven", seed=0)
    assert payload["passed"] is True
    eqs = {row["state"]: {t["term"] for t in row["rhs"]} for row in payload["best"]["equations"]}
    assert "I" in eqs["u"]
    assert "laplacian(u)" in eqs["u"]
    assert payload["physical_validation"] is False


def test_a1_driven_unobserved_does_not_recover_I():
    payload = run_benchmark("a1_driven_unobserved", seed=0)
    assert payload["term_recovery"] is False
    eqs = {row["state"]: {t["term"] for t in row["rhs"]} for row in (payload.get("best") or {}).get("equations", [])}
    assert "I" not in eqs.get("u", set())
    assert payload["physical_validation"] is False


def test_failure_ladder_is_honest_about_gaps():
    payload = run_benchmark("failure-ladder", seed=0)
    assert payload["ok"] is True
    assert payload["passed"] is True
    assert payload["research_gap_open"] is True
    assert payload["invention_implemented"] is False
    assert payload["physical_validation"] is False
    ids = {row["id"] for row in payload["rungs"]}
    assert "a1_driven" in ids
    assert "delay_oscillator" in ids
    assert "smeared_diffusion" in ids
    delay = next(row for row in payload["rungs"] if row["id"] == "delay_oscillator")
    assert delay["outcome"] in {"expected_failure", "false_success"}
    assert delay["matches_expectation"] is True
    a1 = next(row for row in payload["rungs"] if row["id"] == "a1_driven")
    assert a1["outcome"] == "recovered"


def test_latent_program_is_named_not_solved():
    payload = run_benchmark("latent-gap", seed=0)
    assert payload["ok"] is True
    assert payload["invention_implemented"] is False
    assert payload["research_gap_open"] is True
    assert "joint inference" in payload["missing"][0] or "H_m" in payload["missing"][0]
    assert payload["physical_validation"] is False
    assert payload["a1_driven_observed_I"]["recovered"] is True
