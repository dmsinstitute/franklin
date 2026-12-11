"""Baseline runners for evaluating creative search without invented results."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .creative_connections import CreativeGraphStore, CreativeProblem, creative_search
from .creative_retrieval import embedding_provider_from_environment, retrieve_for_problem
from .creative_roles import RoleAdapter, role_adapter_from_environment

BaselineStatus = Literal["configured", "fallback", "internal_only", "not_run", "error"]


class BaselineResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    status: BaselineStatus
    provider: str
    candidate_count: int = 0
    expected_concept_hit: bool | None = None
    reproducible: bool | None = None
    output: dict[str, Any] = Field(default_factory=dict)
    reason: str = ""
    physical_validation: bool = False


class OpenAICompatibleRAGProvider:
    """Optional external `/search` adapter for a RAG baseline."""

    name = "openai_compatible_rag"

    def __init__(self, endpoint: str, *, api_key: str = "", timeout_s: float = 20.0) -> None:
        if not endpoint.strip():
            raise ValueError("RAG endpoint must be non-empty")
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.timeout_s = timeout_s

    def search(self, query: str, limit: int) -> list[dict[str, Any]]:
        request = urllib.request.Request(
            f"{self.endpoint}/search",
            data=json.dumps({"query": query, "limit": limit}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
        passages = payload.get("passages") or payload.get("results") or []
        if not isinstance(passages, list):
            raise ValueError("external RAG response passages must be a list")
        return [dict(item) for item in passages if isinstance(item, Mapping)]

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "configured": True,
            "endpoint": self.endpoint,
            "status": "configured",
        }


def rag_provider_from_environment() -> OpenAICompatibleRAGProvider | None:
    endpoint = os.environ.get("FRANKLIN_RAG_URL", "").strip()
    return (
        OpenAICompatibleRAGProvider(
            endpoint,
            api_key=os.environ.get("FRANKLIN_RAG_API_KEY", ""),
        )
        if endpoint
        else None
    )


def _not_run(name: str, reason: str) -> BaselineResult:
    return BaselineResult(
        name=name,
        status="not_run",
        provider="unconfigured",
        reason=reason,
    )


def _model_baseline(
    name: str,
    problem: CreativeProblem,
    expected_concepts: set[str],
    candidate_count: int,
    adapter: RoleAdapter,
    *,
    temperature_mode: str,
) -> BaselineResult:
    adapter_status = adapter.status()
    if not adapter_status.get("configured"):
        return _not_run(name, "external model adapter is not configured")
    prompt = json.dumps(
        {
            "task": "Generate cross-domain design candidates for this engineering problem.",
            "temperature_mode": temperature_mode,
            "problem": problem.model_dump(mode="json"),
            "candidate_count": candidate_count,
            "required_output": {
                "candidates": [
                    {"remote_concept": "string", "design_hypothesis": "string"}
                ]
            },
            "boundary": "Do not claim evidence, novelty, or physical validation.",
        },
        sort_keys=True,
    )
    try:
        payload = adapter.complete("Explorer", prompt)  # type: ignore[arg-type]
        candidates = payload.get("candidates") or []
        if not isinstance(candidates, list):
            raise ValueError("baseline model returned candidates that were not a list")
        concepts = {
            str(item.get("remote_concept", "")).lower()
            for item in candidates
            if isinstance(item, Mapping)
        }
        hit = any(
            expected.lower() in concept or concept in expected.lower()
            for expected in expected_concepts
            for concept in concepts
        )
        return BaselineResult(
            name=name,
            status="configured",
            provider=str(adapter_status.get("provider", adapter.name)),
            candidate_count=len(candidates),
            expected_concept_hit=hit,
            reproducible=None,
            output={"candidates": candidates, "prompt": prompt},
        )
    except (OSError, ValueError, TypeError, KeyError, TimeoutError, json.JSONDecodeError) as exc:
        return BaselineResult(
            name=name,
            status="error",
            provider=str(adapter_status.get("provider", adapter.name)),
            reason=str(exc),
        )


def run_baseline_suite(
    problem: CreativeProblem | Mapping[str, Any],
    *,
    expected_concepts: Sequence[str] = (),
    workspace: str | Path = ".",
    candidate_count: int = 20,
    adapter: RoleAdapter | None = None,
) -> dict[str, Any]:
    """Run all available baselines, clearly separating external and internal ones."""

    resolved = (
        problem if isinstance(problem, CreativeProblem) else CreativeProblem.model_validate(problem)
    )
    expected = set(expected_concepts)
    model_adapter = adapter or role_adapter_from_environment()
    model_results = [
        _model_baseline(
            "ordinary_llm_prompt",
            resolved,
            expected,
            candidate_count,
            model_adapter,
            temperature_mode="default",
        ),
        _model_baseline(
            "high_temperature_sampling",
            resolved,
            expected,
            candidate_count,
            model_adapter,
            temperature_mode="high",
        ),
    ]
    external_rag = rag_provider_from_environment()
    if external_rag is not None:
        try:
            passages = external_rag.search(resolved.goal, min(candidate_count, 10))
            rag_result = BaselineResult(
                name="standard_rag",
                status="configured",
                provider=external_rag.name,
                candidate_count=len(passages),
                output={"passages": passages},
                reason="external RAG adapter configured",
            )
        except (OSError, ValueError, TypeError, KeyError, TimeoutError) as exc:
            rag_result = BaselineResult(
                name="standard_rag",
                status="error",
                provider=external_rag.name,
                reason=str(exc),
            )
    else:
        from .hardware.retrieval import search

        rag = search(resolved.goal, limit=min(candidate_count, 10))
        rag_result = BaselineResult(
            name="standard_rag",
            status="internal_only",
            provider="franklin_local_retrieval",
            candidate_count=len(rag.passages),
            output={"passages": [item.model_dump(mode="json") for item in rag.passages]},
            reason="uses Franklin's local documentation corpus; not an external RAG baseline",
        )
    store = CreativeGraphStore(workspace)
    from .creative_corpus import curated_corpus

    corpus = curated_corpus()
    nodes = [
        {
            "id": entry.id,
            "label": entry.title,
            "description": entry.text,
            "domain": entry.domain,
        }
        for entry in corpus
    ]
    retrieved = retrieve_for_problem(
        resolved.goal,
        nodes,
        [edge.model_dump(mode="json") for edge in store.graph.edges],
        target_domains=resolved.target_domains,
        backend="embedding",
        provider=embedding_provider_from_environment(),
    )
    ranked = sorted(
        retrieved.signals.items(),
        key=lambda item: (
            item[1].embedding_distance,
            item[1].ontology_distance,
            item[0],
        ),
    )[:candidate_count]
    embedding_result = BaselineResult(
        name="embedding_similarity_search",
        status=("configured" if retrieved.provider_status.get("learned") else "fallback"),
        provider=str(retrieved.provider_status.get("provider", "unknown")),
        candidate_count=len(ranked),
        output={
            "ranked_ids": [item[0] for item in ranked],
            "provider_status": retrieved.provider_status,
            "fallback_reason": retrieved.fallback_reason,
        },
        reason=(
            "real embedding provider configured"
            if retrieved.provider_status.get("learned")
            else "deterministic fallback is not a learned embedding"
        ),
    )
    graph_first = creative_search(
        resolved,
        {
            "candidate_count": candidate_count,
            "distance_level": "high",
            "required_testability": 0.0,
            "minimum_evidence": 0.0,
            "include_curated_corpus": False,
            "retrieval_backend": "graph",
        },
        workspace=workspace,
    )
    graph_second = creative_search(
        resolved,
        {
            "candidate_count": candidate_count,
            "distance_level": "high",
            "required_testability": 0.0,
            "minimum_evidence": 0.0,
            "include_curated_corpus": False,
            "retrieval_backend": "graph",
        },
        workspace=workspace,
    )
    graph_candidates = graph_first.get("candidates", [])
    graph_result = BaselineResult(
        name="graph_search_without_fel",
        status="internal_only",
        provider="franklin_typed_graph",
        candidate_count=len(graph_candidates),
        expected_concept_hit=(
            any(item.get("remote_concept") in expected for item in graph_candidates)
            if expected
            else None
        ),
        reproducible=[item.get("id") for item in graph_candidates]
        == [item.get("id") for item in graph_second.get("candidates", [])],
        output={"candidates": graph_candidates},
        reason="internal ablation; FEL formalization is intentionally disabled",
    )
    results = [*model_results, rag_result, embedding_result, graph_result]
    return {
        "schema": "franklin.creative_baselines.v1",
        "baselines": [item.model_dump(mode="json") for item in results],
        "external_configured": any(item.status == "configured" for item in results),
        "physical_validation": False,
        "note": "Baseline scores are comparative diagnostics, not engineering evidence.",
    }


def baseline_schema() -> dict[str, Any]:
    return {
        "result": BaselineResult.model_json_schema(),
        "names": [
            "ordinary_llm_prompt",
            "high_temperature_sampling",
            "standard_rag",
            "embedding_similarity_search",
            "graph_search_without_fel",
        ],
        "external_environment": {
            "FRANKLIN_LLM_URL": "OpenAI-compatible chat endpoint",
            "FRANKLIN_EMBEDDING_URL": "OpenAI-compatible embeddings endpoint",
            "FRANKLIN_RAG_URL": "POST /search retrieval endpoint",
        },
    }


__all__ = [
    "BaselineResult",
    "OpenAICompatibleRAGProvider",
    "baseline_schema",
    "rag_provider_from_environment",
    "run_baseline_suite",
]
