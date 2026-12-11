"""Tests for the corpus, retrieval, role, and baseline extension layers."""

from __future__ import annotations

from physical_agent.creative_baselines import run_baseline_suite
from physical_agent.creative_connections import CreativeProblem, creative_search
from physical_agent.creative_corpus import corpus_summary, curated_corpus
from physical_agent.creative_retrieval import retrieve_for_problem
from physical_agent.creative_roles import DeterministicRoleAdapter, run_role_pipeline


class _FakeEmbedding:
    name = "fake_learned"
    dimension = 2

    def embed(self, texts):
        return [[float(len(text)), float(index)] for index, text in enumerate(texts)]

    def status(self):
        return {"provider": self.name, "configured": True, "learned": True, "status": "configured"}


class _FakeRoleAdapter(DeterministicRoleAdapter):
    name = "fake_model"

    def status(self):
        return {"provider": self.name, "configured": True, "status": "configured"}


def test_curated_corpus_is_large_and_provenance_first() -> None:
    summary = corpus_summary()
    assert summary["entries"] >= 900
    assert summary["by_kind"]["franklin_documentation"] >= 150
    assert summary["by_kind"]["curated_registry"] >= 80
    assert summary["by_kind"]["franklin_catalogue"] >= 600
    assert all(item.evidence_class == "declared" for item in curated_corpus())


def test_retrieval_exposes_learned_provider_and_graph_community_signals() -> None:
    result = retrieve_for_problem(
        "reduce tactile wiring",
        [
            {"id": "sensing", "label": "event camera", "domain": "sensing"},
            {"id": "biology", "label": "retina", "domain": "biology"},
        ],
        [{"source": "sensing", "target": "biology", "status": "hypothesized"}],
        target_domains=["robotics", "sensing"],
        backend="hybrid",
        provider=_FakeEmbedding(),
    )
    assert result.provider_status["learned"] is True
    assert set(result.signals) == {"sensing", "biology"}
    assert result.graph_communities


def test_roles_are_structured_and_model_adapter_seam_is_explicit() -> None:
    result = run_role_pipeline(
        {"id": "p", "goal": "reduce wiring"},
        {"id": "h", "proposed_transfer": "local preprocessing", "minimum_test": "simulate"},
        adapter=_FakeRoleAdapter(),
    )
    assert result["model_backed"] is True
    assert len(result["roles"]) == 6
    assert all(item["status"] == "model" for item in result["roles"])
    assert all(item["physical_validation"] is False for item in result["roles"])


def test_baselines_report_external_gap_without_fabricating_results(tmp_path) -> None:
    problem = CreativeProblem(id="baseline", goal="reduce wiring", target_domains=["robotics"])
    report = run_baseline_suite(problem, workspace=tmp_path, candidate_count=3)
    by_name = {item["name"]: item for item in report["baselines"]}
    assert set(by_name) == {
        "ordinary_llm_prompt",
        "high_temperature_sampling",
        "standard_rag",
        "embedding_similarity_search",
        "graph_search_without_fel",
    }
    assert by_name["ordinary_llm_prompt"]["status"] == "not_run"
    assert by_name["standard_rag"]["status"] == "internal_only"
    assert by_name["embedding_similarity_search"]["status"] == "fallback"
    assert by_name["graph_search_without_fel"]["reproducible"] is True
    assert report["physical_validation"] is False


def test_creative_search_returns_corpus_and_retrieval_provenance(tmp_path) -> None:
    problem = CreativeProblem(
        id="search_extension",
        goal="reduce tactile wiring",
        target_domains=["robotics", "sensing"],
    )
    result = creative_search(problem, {"candidate_count": 3}, workspace=tmp_path)
    assert result["candidate_count"] == 3
    assert result["retrieval"]["provider_status"]["status"] == "fallback"
    assert len(result["graph"]["nodes"]) >= 250
    assert all(item["score"]["embedding_distance"] >= 0.0 for item in result["candidates"])
