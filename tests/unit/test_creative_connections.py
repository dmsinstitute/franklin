"""Contract tests for Franklin's evidence-aware creative connection engine."""

from __future__ import annotations

import json

import pytest

from physical_agent.creative_connections import (
    CreativeGraphStore,
    CreativeProblem,
    CreativeRequirement,
    archive_candidate,
    compare_creative_candidates,
    creative_schema,
    creative_search,
    critique_hypothesis,
    design_falsification_test,
    evaluate_creative_benchmarks,
    explain_connection_path,
    formalize_hypothesis,
    run_hypothesis_test,
    seed_default_concepts,
)


def _problem() -> CreativeProblem:
    return CreativeProblem(
        id="tactile_sensor_wiring",
        goal="Increase robotic fingertip tactile resolution",
        requirements=[
            CreativeRequirement(id="resolution", statement="resolution <= 1 mm"),
            CreativeRequirement(id="latency", statement="latency <= 10 ms"),
            CreativeRequirement(id="surface", statement="flexible surface"),
        ],
        constraints=["low cost", "limited wiring", "manufacturable"],
        known_failures=["dense individual sensor wiring"],
        target_domains=["robotics", "sensing"],
    )


def test_seed_edges_are_provisional_and_promotion_is_gated(tmp_path) -> None:
    store = CreativeGraphStore(tmp_path)
    seeded = seed_default_concepts(store)

    assert seeded["concepts"] == 16
    assert seeded["edges"] == 9
    assert store.graph.edges
    assert {edge.status for edge in store.graph.edges} == {"hypothesized"}
    node_types = {node.id: node.type for node in store.graph.nodes}
    assert node_types["biological:retinal_receptive_fields"] == "BiologicalSystem"
    assert node_types["mathematics:compressed_sensing"] == "MathematicalMethod"
    assert node_types["material:acoustic_metamaterial"] == "Material"
    assert node_types["physical_effect:piezoelectric_effect"] == "PhysicalEffect"

    edge_id = store.graph.edges[0].id
    with pytest.raises(ValueError, match="passed deterministic validation"):
        store.promote_edge(edge_id, evidence=["paper:example"], validation={})

    promoted = store.promote_edge(
        edge_id,
        evidence=["paper:example"],
        validation={"passed": True, "artifact_sha256": "a" * 64},
    )
    assert promoted.status == "verified"
    assert promoted.evidence == ["paper:example"]

    store.save()
    restored = CreativeGraphStore(tmp_path)
    assert restored.edge(edge_id).status == "verified"
    payload = json.loads(restored.graph_path.read_text(encoding="utf-8"))
    assert payload["artifact_sha256"]


def test_archive_hash_rejects_tampering(tmp_path) -> None:
    result = creative_search(_problem(), {"candidate_count": 1}, workspace=tmp_path)
    archive_candidate(result["candidates"][0], workspace=tmp_path)
    payload = json.loads(
        (tmp_path / "runs" / "creative_connections" / "archive.json").read_text(
            encoding="utf-8"
        )
    )
    payload["cells"]["tampered"] = {"candidate_id": "tampered"}
    (tmp_path / "runs" / "creative_connections" / "archive.json").write_text(
        json.dumps(payload), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="archive artifact hash mismatch"):
        CreativeGraphStore(tmp_path)


def test_search_returns_explicit_transfer_and_distance_scored_candidates(tmp_path) -> None:
    result = creative_search(
        _problem(),
        {
            "distance_level": "high",
            "candidate_count": 8,
            "required_testability": 0.6,
        },
        workspace=tmp_path,
    )

    assert result["schema"] == "franklin.creative_search.v1"
    assert result["candidate_count"] == 8
    for candidate in result["candidates"]:
        assert candidate["proposed_transfer"]
        assert candidate["design_hypothesis"]
        assert candidate["minimum_test"]
        assert candidate["score"]["domain_distance"] >= 0.48
        assert 0.0 <= candidate["score"]["graph_community_distance"] <= 1.0
        assert 0.0 <= candidate["score"]["ontology_distance"] <= 1.0
        assert 0.0 <= candidate["score"]["embedding_distance"] <= 1.0
        assert 0.0 <= candidate["score"]["historical_distance"] <= 1.0
    assert {edge["status"] for edge in result["graph"]["edges"]} == {"hypothesized"}


def test_fel_critique_test_and_archive_are_separate_honest_stages(tmp_path) -> None:
    result = creative_search(_problem(), {"candidate_count": 3}, workspace=tmp_path)
    candidate = result["candidates"][0]

    fel = formalize_hypothesis(candidate, _problem(), workspace=tmp_path)
    assert fel["ok"] is True
    assert fel["fel_releasable"] is False
    assert fel["assurance"] == "unresolved"
    assert fel["physical_validation"] is False
    assert fel["graph_persistence"]["persisted"] is True

    critique = critique_hypothesis(candidate, workspace=tmp_path)
    assert critique["accepted_for_test"] is True
    assert any(item["code"] == "weak_evidence" for item in critique["issues"])

    test_plan = design_falsification_test(candidate)
    assert test_plan["test"]["status"] == "planned"
    assert test_plan["physical_validation"] is False

    not_run = run_hypothesis_test(candidate, workspace=tmp_path)
    assert not_run["executed"] is False
    assert not_run["test"]["status"] == "not_run"

    archived = archive_candidate(candidate, workspace=tmp_path)
    assert archived["ok"] is True
    assert archived["archive_size"] == 1

    compared = compare_creative_candidates(result["candidates"])
    assert compared["ordered"]
    assert compared["pareto"]
    assert compared["physical_validation"] is False


def test_connection_explanation_is_traceable_to_graph(tmp_path) -> None:
    result = creative_search(_problem(), {"candidate_count": 1}, workspace=tmp_path)
    explanation = explain_connection_path(result["candidates"][0], workspace=tmp_path)

    assert explanation["ok"] is True
    assert explanation["nodes"]
    assert explanation["transfer"]
    assert explanation["physical_validation"] is False


def test_schema_exposes_the_typed_contract() -> None:
    schema = creative_schema()

    assert "problem" in schema
    assert "hypothesis" in schema
    assert "graph_edge" in schema
    assert "falsification_test" in schema
    assert "novelty" in schema["archive_dimensions"]


def test_benchmark_suite_is_reproducible_and_reports_unconfigured_baselines(tmp_path) -> None:
    report = evaluate_creative_benchmarks(workspace=tmp_path, candidate_count=20)

    assert report["schema"] == "franklin.creative_benchmark_report.v1"
    assert len(report["benchmarks"]) == 6
    assert report["aggregate"]["expected_concept_hit_rate"] == 1.0
    assert report["aggregate"]["reproducibility_rate"] == 1.0
    assert report["aggregate"]["fabricated_claim_rate"] == 0.0
    assert report["baselines"]["ordinary_llm_prompt"]["status"] == "not_run"
    assert report["physical_validation"] is False
