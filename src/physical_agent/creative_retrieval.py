"""Embedding and graph-community retrieval adapters for creative search.

The external adapter speaks the OpenAI-compatible embeddings HTTP contract but
uses only the Python standard library. It is opt-in through environment
variables. Clean checkouts use a deterministic signed-hash vector so tests and
replays remain offline while the result declares that it is not a learned
embedding.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.request
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]{2,}", text.lower())


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class EmbeddingProvider(Protocol):
    """Minimal provider boundary; implementations may be local or remote."""

    name: str
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    def status(self) -> dict[str, Any]: ...


class HashingEmbeddingProvider:
    """Deterministic lexical vector, explicitly not a learned embedding."""

    name = "deterministic_hash"

    def __init__(self, dimension: int = 128) -> None:
        self.dimension = dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimension
            for token in _tokens(text):
                digest = hashlib.sha256(token.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "big") % self.dimension
                sign = 1.0 if digest[4] & 1 else -1.0
                vector[index] += sign
            norm = math.sqrt(sum(value * value for value in vector))
            vectors.append([value / norm for value in vector] if norm else vector)
        return vectors

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "configured": False,
            "learned": False,
            "dimension": self.dimension,
            "status": "fallback",
        }


class OpenAICompatibleEmbeddingProvider:
    """Call an OpenAI-compatible `/embeddings` endpoint when configured."""

    name = "openai_compatible"

    def __init__(
        self,
        endpoint: str,
        *,
        api_key: str = "",
        model: str = "text-embedding-3-small",
        timeout_s: float = 20.0,
    ) -> None:
        if not endpoint.strip():
            raise ValueError("embedding endpoint must be non-empty")
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.dimension = 0

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        request = urllib.request.Request(
            f"{self.endpoint}/embeddings",
            data=json.dumps({"model": self.model, "input": list(texts)}).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}),
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            payload = json.loads(response.read().decode("utf-8"))
        rows = sorted(payload.get("data") or [], key=lambda row: int(row.get("index", 0)))
        vectors = [[float(value) for value in row["embedding"]] for row in rows]
        if len(vectors) != len(texts):
            raise ValueError("embedding provider returned the wrong number of vectors")
        if vectors:
            self.dimension = len(vectors[0])
        return vectors

    def status(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "configured": True,
            "learned": True,
            "endpoint": self.endpoint,
            "model": self.model,
            "dimension": self.dimension,
            "status": "configured",
        }


def embedding_provider_from_environment() -> EmbeddingProvider:
    endpoint = os.environ.get("FRANKLIN_EMBEDDING_URL", "").strip()
    if not endpoint:
        return HashingEmbeddingProvider()
    return OpenAICompatibleEmbeddingProvider(
        endpoint,
        api_key=os.environ.get("FRANKLIN_EMBEDDING_API_KEY", ""),
        model=os.environ.get("FRANKLIN_EMBEDDING_MODEL", "text-embedding-3-small"),
    )


class RetrievalSignal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    graph_community_distance: float = 0.75
    ontology_distance: float = 0.75
    embedding_distance: float = 0.75
    historical_distance: float = 0.9
    provider: str = "deterministic_hash"
    retrieval_backend: str = "hybrid"


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    signals: dict[str, RetrievalSignal] = Field(default_factory=dict)
    provider_status: dict[str, Any] = Field(default_factory=dict)
    graph_communities: dict[str, str] = Field(default_factory=dict)
    fallback_reason: str = ""


def _field(row: Mapping[str, Any], key: str, default: Any = "") -> Any:
    value = row.get(key, default)
    return value if value is not None else default


def _domain_tokens(row: Mapping[str, Any]) -> set[str]:
    return {
        item.strip().lower()
        for item in str(_field(row, "domain", "")).split(",")
        if item.strip()
    }


def _community_labels(
    nodes: Sequence[Mapping[str, Any]], edges: Sequence[Mapping[str, Any]]
) -> dict[str, str]:
    """Label connected graph regions with deterministic domain communities."""

    node_ids = {str(_field(node, "id")) for node in nodes}
    adjacency: dict[str, set[str]] = {node_id: set() for node_id in node_ids}
    for edge in edges:
        if _field(edge, "status", "hypothesized") == "rejected":
            continue
        source, target = str(_field(edge, "source")), str(_field(edge, "target"))
        if source in node_ids and target in node_ids:
            adjacency[source].add(target)
            adjacency[target].add(source)
    labels: dict[str, str] = {}
    for node_id in sorted(node_ids):
        if node_id in labels:
            continue
        component: list[str] = []
        queue = deque([node_id])
        labels[node_id] = ""
        while queue:
            current = queue.popleft()
            component.append(current)
            for other in sorted(adjacency[current]):
                if other not in labels:
                    labels[other] = ""
                    queue.append(other)
        domains = sorted(
            domain
            for member in component
            for domain in _domain_tokens(
                next(node for node in nodes if _field(node, "id") == member)
            )
        )
        label = domains[0] if domains else "untyped"
        for member in component:
            labels[member] = label
    return labels


def _shortest_graph_distance(
    node_id: str,
    target_ids: set[str],
    edges: Sequence[Mapping[str, Any]],
) -> float:
    if not target_ids:
        return 1.0
    adjacency: dict[str, set[str]] = {}
    for edge in edges:
        if _field(edge, "status", "hypothesized") == "rejected":
            continue
        source, target = str(_field(edge, "source")), str(_field(edge, "target"))
        adjacency.setdefault(source, set()).add(target)
        adjacency.setdefault(target, set()).add(source)
    queue: deque[tuple[str, int]] = deque([(node_id, 0)])
    seen = {node_id}
    while queue:
        current, distance = queue.popleft()
        if current in target_ids:
            return _clamp(distance / 3.0)
        for other in sorted(adjacency.get(current, set())):
            if other not in seen:
                seen.add(other)
                queue.append((other, distance + 1))
    return 1.0


def _cosine_distance(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left or not right:
        return 1.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 1.0
    return _clamp(1.0 - dot / (left_norm * right_norm))


def retrieve_for_problem(
    problem_text: str,
    nodes: Iterable[Mapping[str, Any]],
    edges: Iterable[Mapping[str, Any]],
    *,
    target_domains: Sequence[str] = (),
    archived_node_ids: set[str] | None = None,
    backend: str = "hybrid",
    provider: EmbeddingProvider | None = None,
) -> RetrievalResult:
    """Return multi-signal retrieval scores and provider provenance."""

    if backend not in {"graph", "embedding", "hybrid"}:
        raise ValueError("retrieval backend must be graph, embedding, or hybrid")
    node_rows = list(nodes)
    edge_rows = list(edges)
    archived_node_ids = archived_node_ids or set()
    provider = provider or embedding_provider_from_environment()
    labels = _community_labels(node_rows, edge_rows)
    target = {item.lower() for item in target_domains}
    target_ids = {
        str(_field(node, "id"))
        for node in node_rows
        if _domain_tokens(node) & target
    }
    fallback_reason = ""
    vectors: list[list[float]] = []
    try:
        if backend in {"embedding", "hybrid"}:
            texts = [
                problem_text,
                *[
                    " ".join(
                        str(_field(node, key, ""))
                        for key in ("label", "description", "domain")
                    )
                    for node in node_rows
                ],
            ]
            vectors = provider.embed(texts)
    except (OSError, ValueError, TypeError, KeyError, TimeoutError) as exc:
        fallback_reason = f"embedding provider unavailable: {exc}"
        provider = HashingEmbeddingProvider()
        vectors = provider.embed(
            [
                problem_text,
                *[
                    " ".join(
                        str(_field(node, key, ""))
                        for key in ("label", "description", "domain")
                    )
                    for node in node_rows
                ],
            ]
        )
    query_vector = vectors[0] if vectors else []
    signals: dict[str, RetrievalSignal] = {}
    for index, node in enumerate(node_rows):
        node_id = str(_field(node, "id"))
        domains = _domain_tokens(node)
        ontology = _clamp(1.0 - len(domains & target) / max(1, len(domains | target)))
        graph_distance = _shortest_graph_distance(node_id, target_ids, edge_rows)
        embedding_distance = (
            _cosine_distance(query_vector, vectors[index + 1])
            if vectors and len(vectors) > index + 1
            else 0.75
        )
        if backend == "graph":
            embedding_distance = 0.75
        if backend == "embedding":
            graph_distance = 0.75
        signals[node_id] = RetrievalSignal(
            graph_community_distance=graph_distance,
            ontology_distance=ontology,
            embedding_distance=embedding_distance,
            historical_distance=0.15 if node_id in archived_node_ids else 0.9,
            provider=provider.name,
            retrieval_backend=backend,
        )
    return RetrievalResult(
        signals=signals,
        provider_status=provider.status(),
        graph_communities=labels,
        fallback_reason=fallback_reason,
    )


def retrieval_schema() -> dict[str, Any]:
    return {
        "signal": RetrievalSignal.model_json_schema(),
        "result": RetrievalResult.model_json_schema(),
        "providers": {
            "deterministic_hash": "offline lexical fallback; not a learned embedding",
            "openai_compatible": "configured with FRANKLIN_EMBEDDING_URL",
        },
        "backends": ["graph", "embedding", "hybrid"],
    }


__all__ = [
    "EmbeddingProvider",
    "HashingEmbeddingProvider",
    "OpenAICompatibleEmbeddingProvider",
    "RetrievalResult",
    "RetrievalSignal",
    "embedding_provider_from_environment",
    "retrieve_for_problem",
    "retrieval_schema",
]
