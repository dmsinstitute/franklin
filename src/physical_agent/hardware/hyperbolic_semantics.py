"""Hyperbolic semantic space and univocal definition tree.

Trees embed with low distortion in hyperbolic space; univocal definitions
(one primary sense per context) form a tree. Franklin uses a Poincaré-ball
model so hierarchical world-model concepts stay compact: nearby siblings share
parents, and creative long-range jumps are high hyperbolic distance.

This module proposes geometry for retrieval and path scoring. It is not the
Cauchy completion of a rewrite metric and not the smooth-manifold limit of
that completion (those stay missing in ``rewrite_space``). It does not
verify engineering claims and cannot set ``physical_validation``.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode(
            "utf-8"
        )
    ).hexdigest()


def _tokenize(text: str) -> list[str]:
    return [t for t in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if t]


class UnivocalNode(BaseModel):
    """One univocal definition: a single primary sense in a given context."""

    model_config = ConfigDict(extra="forbid")

    id: str
    lemma: str
    definition: str
    parent_id: str | None = None
    context: str = "engineering"
    aliases: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate(self) -> UnivocalNode:
        if not self.id.strip() or not self.lemma.strip() or not self.definition.strip():
            raise ValueError("univocal node needs id, lemma, and definition")
        if self.parent_id == self.id:
            raise ValueError("univocal node cannot be its own parent")
        return self


class UnivocalDefinitionTree(BaseModel):
    """A rooted tree of univocal definitions (one primary sense per lemma+context)."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.univocal_tree.v1"
    tree_id: str
    root_id: str = "root"
    nodes: list[UnivocalNode] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _validate(self) -> UnivocalDefinitionTree:
        if self.physical_validation:
            raise ValueError("univocal trees cannot claim physical_validation=True")
        if not self.tree_id.strip():
            raise ValueError("tree_id must be non-empty")
        ids = [n.id for n in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("univocal node ids must be unique")
        # Univocality: at most one primary definition per (lemma, context).
        keys = [(n.lemma.lower(), n.context.lower()) for n in self.nodes]
        if len(set(keys)) != len(keys):
            raise ValueError("univocality violated: duplicate lemma+context")
        by_id = {n.id: n for n in self.nodes}
        for node in self.nodes:
            if node.parent_id is None:
                continue
            if node.parent_id not in by_id and node.parent_id != self.root_id:
                raise ValueError(f"unknown parent_id {node.parent_id!r}")
        return self

    def children_of(self, node_id: str) -> list[UnivocalNode]:
        return [n for n in self.nodes if n.parent_id == node_id]

    def path_to_root(self, node_id: str) -> list[str]:
        by_id = {n.id: n for n in self.nodes}
        path: list[str] = []
        seen: set[str] = set()
        current: str | None = node_id
        while current and current not in seen:
            seen.add(current)
            path.append(current)
            if current == self.root_id:
                break
            node = by_id.get(current)
            if node is None:
                break
            current = node.parent_id or self.root_id
        return path

    def lowest_common_ancestor(self, a: str, b: str) -> str | None:
        pa = set(self.path_to_root(a))
        for node_id in self.path_to_root(b):
            if node_id in pa:
                return node_id
        return None

    def ensure_root(self) -> None:
        if any(n.id == self.root_id for n in self.nodes):
            return
        self.nodes.insert(
            0,
            UnivocalNode(
                id=self.root_id,
                lemma="entity",
                definition="Anything that can be referred to in the world model.",
                parent_id=None,
                context="engineering",
            ),
        )

    @gated("physical_agent.hardware.hyperbolic_semantics.UnivocalDefinitionTree.add_or_replace")
    def add_or_replace(self, node: UnivocalNode) -> None:
        self.nodes = [n for n in self.nodes if n.id != node.id]
        # Enforce univocality on lemma+context.
        self.nodes = [
            n
            for n in self.nodes
            if not (n.lemma.lower() == node.lemma.lower() and n.context.lower() == node.context.lower())
        ]
        self.nodes.append(node)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["content_sha256"] = _sha256(payload)
        return payload


class HyperbolicPoint(BaseModel):
    """A point in the open Poincaré ball (Euclidean coords, ||x|| < 1)."""

    model_config = ConfigDict(extra="forbid")

    coords: list[float]
    curvature: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _validate(self) -> HyperbolicPoint:
        if not self.coords:
            raise ValueError("coords must be non-empty")
        norm = math.sqrt(sum(c * c for c in self.coords))
        if norm >= 1.0 - 1e-9:
            # Project inward rather than inventing a point outside the ball.
            scale = (1.0 - 1e-6) / max(norm, 1e-12)
            self.coords = [c * scale for c in self.coords]
        return self

    @property
    def dim(self) -> int:
        return len(self.coords)

    def as_array(self) -> np.ndarray:
        return np.asarray(self.coords, dtype=float)


def poincare_distance(a: HyperbolicPoint | np.ndarray, b: HyperbolicPoint | np.ndarray, *, curvature: float = 1.0) -> float:
    """Geodesic distance in the Poincaré ball."""
    x = np.asarray(a.coords if isinstance(a, HyperbolicPoint) else a, dtype=float)
    y = np.asarray(b.coords if isinstance(b, HyperbolicPoint) else b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("pointdimension mismatch")
    c = float(curvature)
    # Numerical guard: keep points inside the ball.
    def _clip(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        if n >= 1.0 - 1e-9:
            v = v * ((1.0 - 1e-6) / max(n, 1e-12))
        return v

    x, y = _clip(x), _clip(y)
    diff = x - y
    num = float(np.dot(diff, diff))
    den = max((1.0 - float(np.dot(x, x))) * (1.0 - float(np.dot(y, y))), 1e-12)
    arg = 1.0 + 2.0 * num / den
    return float(math.acosh(max(arg, 1.0 + 1e-12)) / math.sqrt(c))


class HyperbolicSemanticSpace(BaseModel):
    """Poincaré-ball embedding of univocal concepts and world-model patterns."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.hyperbolic_semantic_space.v1"
    space_id: str
    dim: int = Field(default=8, ge=2, le=64)
    curvature: float = Field(default=1.0, gt=0.0)
    embeddings: dict[str, list[float]] = Field(default_factory=dict)
    tree: UnivocalDefinitionTree | None = None
    physical_validation: bool = False

    @model_validator(mode="after")
    def _validate(self) -> HyperbolicSemanticSpace:
        if self.physical_validation:
            raise ValueError("semantic space cannot claim physical_validation=True")
        if not self.space_id.strip():
            raise ValueError("space_id must be non-empty")
        for key, coords in self.embeddings.items():
            if len(coords) != self.dim:
                raise ValueError(f"embedding {key!r} has wrong dimension")
        return self

    def point(self, concept_id: str) -> HyperbolicPoint | None:
        coords = self.embeddings.get(concept_id)
        if coords is None:
            return None
        return HyperbolicPoint(coords=list(coords), curvature=self.curvature)

    def distance(self, a_id: str, b_id: str) -> float | None:
        a, b = self.point(a_id), self.point(b_id)
        if a is None or b is None:
            return None
        return poincare_distance(a, b, curvature=self.curvature)

    def embed_text(self, concept_id: str, text: str, *, depth: float = 0.0) -> HyperbolicPoint:
        """Deterministic bag-of-tokens embedding projected into the Poincaré ball.

        ``depth`` in [0, 1] pushes the point toward the boundary (deeper in the
        hierarchy → farther from the origin), matching tree geometry.
        """
        tokens = _tokenize(text)
        vec = np.zeros(self.dim, dtype=float)
        for token in tokens or ["empty"]:
            h = int(_sha256(token)[:8], 16)
            for i in range(self.dim):
                bit = (h >> (i % 32)) & 1
                vec[i] += 1.0 if bit else -1.0
                h = int(_sha256(f"{token}:{i}")[:8], 16)
        norm = float(np.linalg.norm(vec)) or 1.0
        direction = vec / norm
        # Map depth to radius in (0, 1).
        radius = 0.15 + 0.75 * max(0.0, min(1.0, depth))
        coords = (direction * radius).tolist()
        point = HyperbolicPoint(coords=coords, curvature=self.curvature)
        self.embeddings[concept_id] = list(point.coords)
        return point

    @gated("physical_agent.hardware.hyperbolic_semantics.HyperbolicSemanticSpace.embed_tree")
    def embed_tree(self, tree: UnivocalDefinitionTree | None = None) -> None:
        """Embed the univocal tree: children stay near parents; depth sets radius."""
        typed = tree or self.tree
        if typed is None:
            raise ValueError("no univocal tree to embed")
        typed.ensure_root()
        self.tree = typed
        depths: dict[str, int] = {typed.root_id: 0}
        frontier = [typed.root_id]
        children: dict[str, list[str]] = {}
        for node in typed.nodes:
            parent = node.parent_id or typed.root_id
            if node.id == typed.root_id:
                continue
            children.setdefault(parent, []).append(node.id)
        while frontier:
            current = frontier.pop(0)
            for child in children.get(current, []):
                if child not in depths:
                    depths[child] = depths[current] + 1
                    frontier.append(child)
        max_depth = max(depths.values()) or 1

        # Root near the origin.
        self.embeddings[typed.root_id] = [0.05] + [0.0] * (self.dim - 1)
        # Place children by rotating a small offset from the parent direction.
        placed = {typed.root_id}
        queue = [typed.root_id]
        sibling_index: dict[str, int] = {}
        while queue:
            parent = queue.pop(0)
            kids = children.get(parent, [])
            parent_vec = np.asarray(self.embeddings[parent], dtype=float)
            parent_norm = float(np.linalg.norm(parent_vec))
            base_dir = parent_vec / parent_norm if parent_norm > 1e-9 else np.zeros(self.dim)
            if parent_norm <= 1e-9:
                base_dir[0] = 1.0
            for local_i, child in enumerate(kids):
                node = next(n for n in typed.nodes if n.id == child)
                depth = depths.get(child, 0) / max_depth
                radius = 0.15 + 0.75 * depth
                # Deterministic angular perturbation from lemma hash + sibling index.
                h = int(_sha256(f"{child}:{local_i}")[:8], 16)
                noise = np.zeros(self.dim, dtype=float)
                for i in range(self.dim):
                    noise[i] = 1.0 if ((h >> i) & 1) else -1.0
                noise = noise / (float(np.linalg.norm(noise)) or 1.0)
                direction = base_dir + 0.35 * noise
                direction = direction / (float(np.linalg.norm(direction)) or 1.0)
                coords = (direction * radius).tolist()
                point = HyperbolicPoint(coords=coords, curvature=self.curvature)
                self.embeddings[child] = list(point.coords)
                placed.add(child)
                queue.append(child)
                sibling_index[child] = local_i
                del node  # lemma text reserved for future richer embeddings
        # Any node missed (orphans) get text embedding.
        for node in typed.nodes:
            if node.id not in self.embeddings:
                depth = depths.get(node.id, 0) / max_depth
                text = f"{node.lemma} {node.definition} {' '.join(node.aliases)}"
                self.embed_text(node.id, text, depth=depth)

    def nearest(self, concept_id: str, *, k: int = 5, exclude: set[str] | None = None) -> list[dict[str, Any]]:
        origin = self.point(concept_id)
        if origin is None:
            return []
        skip = exclude or set()
        scored: list[dict[str, Any]] = []
        for other_id in self.embeddings:
            if other_id == concept_id or other_id in skip:
                continue
            dist = self.distance(concept_id, other_id)
            if dist is None:
                continue
            scored.append({"id": other_id, "distance": round(float(dist), 6)})
        scored.sort(key=lambda row: row["distance"])
        return scored[:k]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["content_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "content_sha256"}
        )
        return payload


def tree_from_world_patterns(
    patterns: list[dict[str, Any]] | list[Any],
    *,
    tree_id: str = "world_univocal",
) -> UnivocalDefinitionTree:
    """Build a shallow univocal tree from world-model pattern propositions."""
    tree = UnivocalDefinitionTree(tree_id=tree_id)
    tree.ensure_root()
    # Kind buckets under root keep the tree shallow and univocal.
    kind_parents: dict[str, str] = {}
    for pattern in patterns:
        if hasattr(pattern, "model_dump"):
            row = pattern.model_dump(mode="json")
        else:
            row = dict(pattern)
        kind = str(row.get("kind") or "pattern")
        if kind not in kind_parents:
            kid = f"kind_{kind}"
            tree.add_or_replace(
                UnivocalNode(
                    id=kid,
                    lemma=kind,
                    definition=f"Patterns of kind {kind}.",
                    parent_id=tree.root_id,
                    context="engineering",
                )
            )
            kind_parents[kind] = kid
        pid = str(row.get("id") or _sha256(row)[:10])
        prop = str(row.get("proposition") or pid)
        lemma = _tokenize(prop)[:3]
        lemma_s = "_".join(lemma) if lemma else pid
        tree.add_or_replace(
            UnivocalNode(
                id=pid,
                lemma=lemma_s[:64],
                definition=prop,
                parent_id=kind_parents[kind],
                context="engineering",
                payload={"kind": kind, "source": row.get("source")},
            )
        )
    return tree


def semantic_schema() -> dict[str, Any]:
    return {
        "univocal_node": UnivocalNode.model_json_schema(),
        "univocal_tree": UnivocalDefinitionTree.model_json_schema(),
        "hyperbolic_space": HyperbolicSemanticSpace.model_json_schema(),
        "physical_validation": False,
    }


__all__ = [
    "HyperbolicPoint",
    "HyperbolicSemanticSpace",
    "UnivocalDefinitionTree",
    "UnivocalNode",
    "poincare_distance",
    "semantic_schema",
    "tree_from_world_patterns",
]
