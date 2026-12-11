"""Finite-graph rewrite space: information (RCD) and an agent's future cone.

Formalization implemented here is the first rung only:

    finite directed graphs
      --(declared missing)--> Cauchy completion of a rewrite metric
      --(declared missing)--> smooth manifolds as that complete limit

``RCD`` in this module is **rewrite-compression density**: world-model extent
gained per graph rewrite. A short rewrite that widely extends the model
(``E=mc^2``) scores high; many rewrites that barely extend it (small talk)
score low. This is not Lott–Sturm–Villani Ricci-curvature-dimension geometry,
not Shannon channel capacity, and not the semantic space of the brain.

The future state space is the set of graphs reachable by *allowed* rewrites
within a horizon measured in rewrite depth, not seconds. Merge without contact
is refused and sits outside the cone. The shape is Levin-like (a cognitive
light cone: what the agent can represent and steer toward) and is not a
biological or morphogenetic certificate.

Path inference (``path_inference.py``) proposes one trajectory. Hyperbolic
Poincaré embeddings (``hyperbolic_semantics.py``) are a retrieval metric.
Neither is this cone, and neither is the manifold limit.

``physical_validation`` stays false.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from collections import deque
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .world_model import WorldModel, WorldPattern


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


MISSING: tuple[str, ...] = (
    "cauchy_completion",
    "manifold_limit",
    "ricci_cd_geometry",
    "rewrite_metric_geodesic",
    "biological_cognitive_light_cone",
    "morphogenetic_timescale",
    "semantic_space_of_the_brain",
    "physical_validation",
)

#: Isolated nodes still move extent slightly; fan-out dominates.
_NODE_WEIGHT = 0.05
_EDGE_WEIGHT = 0.02

RewriteKind = Literal["merge", "split", "add_from_input", "add_edge"]


class FiniteGraph(BaseModel):
    """One finite directed graph. The only implemented object of this space."""

    model_config = ConfigDict(extra="forbid")

    nodes: tuple[str, ...] = ()
    edges: tuple[tuple[str, str], ...] = ()
    labels: dict[str, str] = Field(default_factory=dict)
    pending_inputs: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _normalize(self) -> FiniteGraph:
        nodes = tuple(sorted({n.strip() for n in self.nodes if n.strip()}))
        node_set = set(nodes)
        edges: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for src, dst in self.edges:
            a, b = str(src).strip(), str(dst).strip()
            if not a or not b:
                continue
            if a not in node_set or b not in node_set:
                raise ValueError(f"edge ({a!r}, {b!r}) has an endpoint missing from nodes")
            pair = (a, b)
            if pair not in seen:
                seen.add(pair)
                edges.append(pair)
        edges_t = tuple(sorted(edges))
        labels = {str(k): str(v) for k, v in self.labels.items() if str(k) in node_set}
        pending = tuple(sorted({p.strip() for p in self.pending_inputs if p.strip()}))
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "edges", edges_t)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "pending_inputs", pending)
        return self

    @property
    def digest(self) -> str:
        return _sha256(self.canonical())

    def canonical(self) -> dict[str, Any]:
        return {
            "nodes": list(self.nodes),
            "edges": [list(e) for e in self.edges],
            "labels": dict(sorted(self.labels.items())),
            "pending_inputs": list(self.pending_inputs),
        }

    def as_dict(self) -> dict[str, Any]:
        payload = self.canonical()
        payload["digest"] = self.digest
        payload["n_nodes"] = len(self.nodes)
        payload["n_edges"] = len(self.edges)
        return payload

    def node_set(self) -> set[str]:
        return set(self.nodes)

    def outgoing(self) -> dict[str, tuple[str, ...]]:
        buckets: dict[str, list[str]] = {n: [] for n in self.nodes}
        for src, dst in self.edges:
            buckets[src].append(dst)
        return {k: tuple(sorted(set(v))) for k, v in buckets.items()}

    def undirected_neighbors(self) -> dict[str, frozenset[str]]:
        buckets: dict[str, set[str]] = {n: set() for n in self.nodes}
        for src, dst in self.edges:
            if src == dst:
                continue
            buckets[src].add(dst)
            buckets[dst].add(src)
        return {k: frozenset(v) for k, v in buckets.items()}

    def in_contact(self, a: str, b: str) -> bool:
        """Local contact: an undirected edge. Sharing a neighbour is not contact."""
        if a == b or a not in self.node_set() or b not in self.node_set():
            return False
        return b in self.undirected_neighbors().get(a, frozenset())

    def descendants(self, start: str) -> frozenset[str]:
        """Directed reach, excluding ``start``. Cycles are visited once."""
        if start not in self.node_set():
            return frozenset()
        out = self.outgoing()
        seen: set[str] = set()
        queue = deque(out.get(start, ()))
        while queue:
            node = queue.popleft()
            if node == start or node in seen:
                continue
            seen.add(node)
            queue.extend(out.get(node, ()))
        return frozenset(seen)


class Rewrite(BaseModel):
    """One discrete graph rewrite. Illegal merges are still representable."""

    model_config = ConfigDict(extra="forbid")

    kind: RewriteKind
    a: str = ""
    b: str = ""
    node: str = ""
    name: str = ""
    source: str = ""
    target: str = ""

    def key(self) -> str:
        if self.kind == "merge":
            left, right = sorted((self.a, self.b))
            return f"merge:{left}+{right}"
        if self.kind == "split":
            return f"split:{self.node}"
        if self.kind == "add_from_input":
            return f"add_from_input:{self.name}"
        return f"add_edge:{self.source}->{self.target}"

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "a": self.a,
            "b": self.b,
            "node": self.node,
            "name": self.name,
            "source": self.source,
            "target": self.target,
            "key": self.key(),
        }


class RewriteResult(BaseModel):
    """Allow or refuse one rewrite. Merge without contact is refused."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    action: str
    reason: str
    contact: bool = False
    graph: FiniteGraph
    physical_validation: bool = False

    @model_validator(mode="after")
    def _no_physical(self) -> RewriteResult:
        if self.physical_validation:
            raise ValueError("rewrite results cannot claim physical_validation=True")
        return self

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "action": self.action,
            "reason": self.reason,
            "contact": self.contact,
            "graph": self.graph.as_dict(),
            "missing": list(MISSING),
            "physical_validation": False,
        }


class InformationReport(BaseModel):
    """Rewrite-compression density of one before→after transition."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.rewrite_space.information.v1"
    example: str = ""
    rewrite_count: int = Field(ge=0)
    extent_before: float
    extent_after: float
    delta_extent: float
    rcd: float
    naive_pattern_count_delta: int
    naive_pattern_count_density: float
    before_digest: str
    after_digest: str
    note: str = ""
    missing: tuple[str, ...] = MISSING
    fidelity: str = "finite_graph_cartoon"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _no_physical(self) -> InformationReport:
        if self.physical_validation:
            raise ValueError("information reports cannot claim physical_validation=True")
        return self

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class CognitiveLightCone(BaseModel):
    """Reachable graphs under allowed rewrites, plus blocked illegal merges.

    Horizon is rewrite depth, not time. This is not a biological light cone.
    """

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.rewrite_space.cone.v1"
    start_digest: str
    horizon: int = Field(ge=0)
    max_states: int = Field(ge=1)
    truncated: bool = False
    reachable: list[dict[str, Any]] = Field(default_factory=list)
    blocked: list[dict[str, Any]] = Field(default_factory=list)
    missing: tuple[str, ...] = MISSING
    fidelity: str = "finite_graph_cartoon"
    physical_validation: bool = False
    note: str = (
        "Levin-shaped cognitive light cone on a finite graph: states the agent "
        "can reach by allowed rewrites. Not morphogenetic, not Ricci, not a manifold."
    )

    @model_validator(mode="after")
    def _no_physical(self) -> CognitiveLightCone:
        if self.physical_validation:
            raise ValueError("future cones cannot claim physical_validation=True")
        return self

    @property
    def digest(self) -> str:
        return _sha256(
            {
                "start": self.start_digest,
                "horizon": self.horizon,
                "reachable": [row.get("digest") for row in self.reachable],
                "blocked": [row.get("key") for row in self.blocked],
                "truncated": self.truncated,
            }
        )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["digest"] = self.digest
        payload["physical_validation"] = False
        return payload


def world_model_extent(graph: FiniteGraph) -> float:
    """How widely the graph extends a world model.

    Fan-out (log of directed descendants) dominates. Node and edge counts are
    weak so a pile of isolated observations cannot outrank one high-reach law.
    """

    reach = 0.0
    for node in graph.nodes:
        reach += math.log1p(len(graph.descendants(node)))
    return (
        reach
        + _NODE_WEIGHT * len(graph.nodes)
        + _EDGE_WEIGHT * len(graph.edges)
    )


def _edges_from_pattern(pattern: WorldPattern) -> list[tuple[str, str]]:
    payload = pattern.payload or {}
    edges: list[tuple[str, str]] = []
    if pattern.kind == "relation":
        src = str(payload.get("source") or payload.get("from") or "").strip()
        dst = str(payload.get("target") or payload.get("to") or "").strip()
        if src and dst:
            edges.append((src, dst))
        return edges
    if pattern.kind == "causal_model":
        causes = payload.get("causes")
        effects = payload.get("effects")
        if not isinstance(causes, list):
            raw = payload.get("cause")
            causes = [raw] if raw else []
        if not isinstance(effects, list):
            raw = payload.get("effect")
            effects = [raw] if raw else []
        cause_ids = [str(c).strip() for c in causes if str(c).strip()]
        effect_ids = [str(e).strip() for e in effects if str(e).strip()]
        for cause in cause_ids:
            edges.append((cause, pattern.id))
        for effect in effect_ids:
            edges.append((pattern.id, effect))
    return edges


def world_model_to_graph(model: WorldModel) -> FiniteGraph:
    """Project a WorldModel onto a finite graph. Native meshes stay where they live."""

    patterns = list(model.patterns) + list(model.goals)
    nodes = [item.id for item in patterns]
    labels = {item.id: item.kind for item in patterns}
    edges: list[tuple[str, str]] = []
    node_set = set(nodes)
    for item in patterns:
        for src, dst in _edges_from_pattern(item):
            if src not in node_set:
                nodes.append(src)
                node_set.add(src)
                labels.setdefault(src, "entity")
            if dst not in node_set:
                nodes.append(dst)
                node_set.add(dst)
                labels.setdefault(dst, "entity")
            edges.append((src, dst))
    return FiniteGraph(nodes=tuple(nodes), edges=tuple(edges), labels=labels)


def graph_from_mapping(payload: dict[str, Any]) -> FiniteGraph:
    edges_raw = payload.get("edges") or []
    edges = []
    for item in edges_raw:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            edges.append((str(item[0]), str(item[1])))
        elif isinstance(item, dict):
            edges.append((str(item.get("source") or item.get("from")), str(item.get("target") or item.get("to"))))
    return FiniteGraph(
        nodes=tuple(str(n) for n in (payload.get("nodes") or ())),
        edges=tuple(edges),
        labels={str(k): str(v) for k, v in (payload.get("labels") or {}).items()},
        pending_inputs=tuple(str(p) for p in (payload.get("pending_inputs") or ())),
    )


def _absorb_id(a: str, b: str) -> str:
    return min(a, b)


def apply_rewrite(graph: FiniteGraph, rewrite: Rewrite | dict[str, Any]) -> RewriteResult:
    """Apply one rewrite, or refuse it with a typed reason."""

    typed = rewrite if isinstance(rewrite, Rewrite) else Rewrite.model_validate(rewrite)
    nodes = graph.node_set()
    if typed.kind == "merge":
        a, b = typed.a.strip(), typed.b.strip()
        if a not in nodes or b not in nodes:
            return RewriteResult(
                ok=False,
                action=typed.key(),
                reason="missing_node",
                contact=False,
                graph=graph,
            )
        contact = graph.in_contact(a, b)
        if not contact:
            return RewriteResult(
                ok=False,
                action=typed.key(),
                reason="no_contact",
                contact=False,
                graph=graph,
            )
        survivor = _absorb_id(a, b)
        absorbed = b if survivor == a else a
        new_nodes = tuple(n for n in graph.nodes if n != absorbed)
        new_edges: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for src, dst in graph.edges:
            ns = survivor if src == absorbed else src
            nd = survivor if dst == absorbed else dst
            if ns == nd:
                continue
            pair = (ns, nd)
            if pair not in seen:
                seen.add(pair)
                new_edges.append(pair)
        labels = {k: v for k, v in graph.labels.items() if k != absorbed}
        labels[survivor] = graph.labels.get(survivor) or graph.labels.get(absorbed, "merged")
        return RewriteResult(
            ok=True,
            action=typed.key(),
            reason="merged",
            contact=True,
            graph=FiniteGraph(
                nodes=new_nodes,
                edges=tuple(new_edges),
                labels=labels,
                pending_inputs=graph.pending_inputs,
            ),
        )
    if typed.kind == "split":
        node = typed.node.strip()
        if node not in nodes:
            return RewriteResult(
                ok=False,
                action=typed.key(),
                reason="missing_node",
                contact=False,
                graph=graph,
            )
        neighbors = sorted(graph.undirected_neighbors().get(node, frozenset()))
        if len(neighbors) < 2:
            return RewriteResult(
                ok=False,
                action=typed.key(),
                reason="split_needs_two_neighbors",
                contact=False,
                graph=graph,
            )
        mid = (len(neighbors) + 1) // 2
        part0, part1 = set(neighbors[:mid]), set(neighbors[mid:])
        d0, d1 = f"{node}__0", f"{node}__1"
        if d0 in nodes or d1 in nodes:
            return RewriteResult(
                ok=False,
                action=typed.key(),
                reason="daughter_id_collision",
                contact=False,
                graph=graph,
            )
        new_nodes = tuple(n for n in graph.nodes if n != node) + (d0, d1)
        new_edges: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def _retarget(endpoint: str, other: str) -> str:
            if endpoint != node:
                return endpoint
            return d0 if other in part0 else d1

        for src, dst in graph.edges:
            if src == node and dst == node:
                continue
            ns = _retarget(src, dst)
            nd = _retarget(dst, src)
            if ns == nd:
                continue
            pair = (ns, nd)
            if pair not in seen:
                seen.add(pair)
                new_edges.append(pair)
        labels = {k: v for k, v in graph.labels.items() if k != node}
        labels[d0] = graph.labels.get(node, "split")
        labels[d1] = graph.labels.get(node, "split")
        return RewriteResult(
            ok=True,
            action=typed.key(),
            reason="split_cover",
            contact=True,
            graph=FiniteGraph(
                nodes=new_nodes,
                edges=tuple(new_edges),
                labels=labels,
                pending_inputs=graph.pending_inputs,
            ),
        )
    if typed.kind == "add_from_input":
        name = typed.name.strip()
        if not name:
            return RewriteResult(
                ok=False,
                action=typed.key(),
                reason="empty_name",
                contact=False,
                graph=graph,
            )
        if name not in graph.pending_inputs:
            return RewriteResult(
                ok=False,
                action=typed.key(),
                reason="not_pending_input",
                contact=False,
                graph=graph,
            )
        if name in nodes:
            return RewriteResult(
                ok=False,
                action=typed.key(),
                reason="already_present",
                contact=False,
                graph=graph,
            )
        labels = dict(graph.labels)
        labels[name] = "observation"
        pending = tuple(p for p in graph.pending_inputs if p != name)
        return RewriteResult(
            ok=True,
            action=typed.key(),
            reason="added_from_input",
            contact=False,
            graph=FiniteGraph(
                nodes=graph.nodes + (name,),
                edges=graph.edges,
                labels=labels,
                pending_inputs=pending,
            ),
        )
    if typed.kind == "add_edge":
        src, dst = typed.source.strip(), typed.target.strip()
        if src not in nodes or dst not in nodes:
            return RewriteResult(
                ok=False,
                action=typed.key(),
                reason="missing_node",
                contact=False,
                graph=graph,
            )
        if (src, dst) in set(graph.edges):
            return RewriteResult(
                ok=False,
                action=typed.key(),
                reason="edge_exists",
                contact=graph.in_contact(src, dst),
                graph=graph,
            )
        return RewriteResult(
            ok=True,
            action=typed.key(),
            reason="edge_added",
            contact=src != dst,
            graph=FiniteGraph(
                nodes=graph.nodes,
                edges=graph.edges + ((src, dst),),
                labels=graph.labels,
                pending_inputs=graph.pending_inputs,
            ),
        )
    return RewriteResult(
        ok=False,
        action=typed.key(),
        reason="unknown_rewrite",
        contact=False,
        graph=graph,
    )


@gated("physical_agent.hardware.rewrite_space.measure_rewrite_information")
def measure_rewrite_information(
    before: FiniteGraph | dict[str, Any] | WorldModel,
    after: FiniteGraph | dict[str, Any] | WorldModel,
    *,
    rewrite_count: int,
    example: str = "",
    note: str = "",
) -> InformationReport:
    """Extent gained per rewrite. Shannon ``expected_information_gain`` is not this."""

    if rewrite_count < 1:
        raise ValueError("rewrite_count must be >= 1")
    left = _coerce_graph(before)
    right = _coerce_graph(after)
    extent_before = world_model_extent(left)
    extent_after = world_model_extent(right)
    delta = extent_after - extent_before
    naive = len(right.nodes) - len(left.nodes)
    return InformationReport(
        example=example,
        rewrite_count=rewrite_count,
        extent_before=round(extent_before, 6),
        extent_after=round(extent_after, 6),
        delta_extent=round(delta, 6),
        rcd=round(delta / rewrite_count, 6),
        naive_pattern_count_delta=naive,
        naive_pattern_count_density=round(naive / rewrite_count, 6),
        before_digest=left.digest,
        after_digest=right.digest,
        note=note
        or (
            "RCD is rewrite-compression density (extent per rewrite), not Ricci-CD "
            "and not Shannon bits."
        ),
    )


def _coerce_graph(value: FiniteGraph | dict[str, Any] | WorldModel) -> FiniteGraph:
    if isinstance(value, FiniteGraph):
        return value
    if isinstance(value, WorldModel):
        return world_model_to_graph(value)
    if isinstance(value, dict) and value.get("patterns") is not None and value.get("model_id"):
        return world_model_to_graph(WorldModel.model_validate(value))
    if isinstance(value, dict):
        return graph_from_mapping(value)
    raise TypeError(f"cannot coerce {type(value)!r} to FiniteGraph")


def _entity(eid: str, proposition: str) -> WorldPattern:
    return WorldPattern(
        id=eid,
        kind="entity",
        proposition=proposition,
        source="rewrite_space.example",
        timestamp_utc="2026-08-12T00:00:00+00:00",
    )


def example_world_models(name: str) -> tuple[WorldModel, WorldModel, int, str]:
    """Named before/after world models. ``emc2`` vs ``small_talk``."""

    entities = (
        ("mass", "rest mass"),
        ("energy", "energy"),
        ("c", "speed of light"),
        ("inertia", "inertia"),
        ("rest_energy", "rest energy"),
        ("photon", "photon"),
        ("spacetime", "spacetime"),
        ("momentum", "momentum"),
        ("gravity", "gravity"),
        ("clock", "clock"),
    )
    before = WorldModel(model_id=f"{name}_before")
    for eid, prop in entities:
        before.patterns.append(_entity(eid, prop))

    if name == "emc2":
        after = WorldModel(model_id="emc2_after", patterns=list(before.patterns))
        after.patterns.append(
            WorldPattern(
                id="mass_energy_equivalence",
                kind="causal_model",
                proposition="rest energy equals mass times c squared",
                payload={
                    "causes": ["mass", "c"],
                    "effects": [
                        "energy",
                        "rest_energy",
                        "inertia",
                        "photon",
                        "spacetime",
                        "momentum",
                        "gravity",
                        "clock",
                    ],
                },
                source="rewrite_space.example",
                timestamp_utc="2026-08-12T00:00:00+00:00",
            )
        )
        return before, after, 1, (
            "One causal rewrite that fans out across the existing entities."
        )
    if name == "small_talk":
        after = WorldModel(model_id="small_talk_after", patterns=list(before.patterns))
        for i in range(12):
            after.patterns.append(
                WorldPattern(
                    id=f"weather_{i}",
                    kind="observation",
                    proposition=f"the weather remark {i} was uttered",
                    source="rewrite_space.example",
                    timestamp_utc="2026-08-12T00:00:00+00:00",
                )
            )
        return before, after, 12, (
            "Twelve isolated observations. Many rewrites, almost no fan-out."
        )
    raise ValueError(f"unknown information example {name!r}; use emc2 or small_talk")


def example_graph(name: str) -> FiniteGraph:
    if name == "agent_toy":
        return FiniteGraph(
            nodes=("self", "near", "far"),
            edges=(("self", "near"), ("near", "self")),
            labels={"self": "agent", "near": "entity", "far": "entity"},
            pending_inputs=("food",),
        )
    raise ValueError(f"unknown graph example {name!r}; use agent_toy")


@gated("physical_agent.hardware.rewrite_space.compare_information_examples")
def compare_information_examples() -> dict[str, Any]:
    """``E=mc^2`` outranks small talk on RCD; the reverse on naive pattern count."""

    reports: dict[str, InformationReport] = {}
    for name in ("emc2", "small_talk"):
        before, after, count, note = example_world_models(name)
        reports[name] = measure_rewrite_information(
            before, after, rewrite_count=count, example=name, note=note
        )
    emc2 = reports["emc2"]
    talk = reports["small_talk"]
    return {
        "emc2": emc2.as_dict(),
        "small_talk": talk.as_dict(),
        "rcd_emc2_greater": emc2.rcd > talk.rcd,
        "naive_pattern_count_favors_small_talk": (
            talk.naive_pattern_count_delta > emc2.naive_pattern_count_delta
        ),
        "missing": list(MISSING),
        "fidelity": "finite_graph_cartoon",
        "physical_validation": False,
        "note": (
            "Known failure of counting utterances: small talk adds more patterns. "
            "RCD uses descendant fan-out per rewrite instead."
        ),
    }


def _cone_rewrites(graph: FiniteGraph, *, max_branch: int) -> list[Rewrite]:
    """Allowed generators for the future cone. ``add_edge`` is not auto-enumerated.

    Far known nodes stay known; they do not become contact by an implicit edge.
    New observations enter only through ``pending_inputs``.
    """

    candidates: list[Rewrite] = []
    neighbors = graph.undirected_neighbors()
    nodes = list(graph.nodes)
    for i, a in enumerate(nodes):
        for b in nodes[i + 1 :]:
            if b in neighbors.get(a, frozenset()):
                candidates.append(Rewrite(kind="merge", a=a, b=b))
        if len(neighbors.get(a, frozenset())) >= 2:
            candidates.append(Rewrite(kind="split", node=a))
    for name in graph.pending_inputs:
        candidates.append(Rewrite(kind="add_from_input", name=name))
    candidates.sort(key=lambda item: item.key())
    return candidates[: max(1, max_branch)]


def _blocked_illegal_merges(graph: FiniteGraph, *, cap: int = 16) -> list[dict[str, Any]]:
    blocked: list[dict[str, Any]] = []
    nodes = list(graph.nodes)
    neighbors = graph.undirected_neighbors()
    for i, a in enumerate(nodes):
        for b in nodes[i + 1 :]:
            if b in neighbors.get(a, frozenset()):
                continue
            rewrite = Rewrite(kind="merge", a=a, b=b)
            blocked.append(
                {
                    "key": rewrite.key(),
                    "kind": "merge",
                    "a": a,
                    "b": b,
                    "reason": "no_contact",
                    "contact": False,
                }
            )
            if len(blocked) >= cap:
                return blocked
    return blocked


@gated("physical_agent.hardware.rewrite_space.future_state_space")
def future_state_space(
    graph: FiniteGraph | dict[str, Any] | WorldModel,
    *,
    horizon: int = 2,
    max_states: int = 64,
    max_branch: int = 8,
) -> CognitiveLightCone:
    """BFS of allowed rewrites. Horizon is rewrite depth, not seconds."""

    if horizon < 0:
        raise ValueError("horizon must be >= 0")
    start = _coerce_graph(graph)
    start_row = {
        "depth": 0,
        "digest": start.digest,
        "rewrites": [],
        "extent": round(world_model_extent(start), 6),
        "n_nodes": len(start.nodes),
        "n_edges": len(start.edges),
        "pending_inputs": list(start.pending_inputs),
    }
    reachable: list[dict[str, Any]] = [start_row]
    seen: set[str] = {start.digest}
    queue: deque[tuple[FiniteGraph, int, list[str]]] = deque([(start, 0, [])])
    blocked_map: dict[str, dict[str, Any]] = {}
    for row in _blocked_illegal_merges(start):
        blocked_map[row["key"]] = row
    truncated = False

    while queue:
        current, depth, path = queue.popleft()
        if depth >= horizon:
            continue
        for rewrite in _cone_rewrites(current, max_branch=max_branch):
            result = apply_rewrite(current, rewrite)
            if not result.ok:
                blocked_map.setdefault(
                    result.action,
                    {
                        "key": result.action,
                        "kind": rewrite.kind,
                        "reason": result.reason,
                        "contact": result.contact,
                    },
                )
                continue
            nxt = result.graph
            if nxt.digest in seen:
                continue
            if len(reachable) >= max_states:
                truncated = True
                break
            seen.add(nxt.digest)
            new_path = path + [result.action]
            reachable.append(
                {
                    "depth": depth + 1,
                    "digest": nxt.digest,
                    "rewrites": new_path,
                    "extent": round(world_model_extent(nxt), 6),
                    "n_nodes": len(nxt.nodes),
                    "n_edges": len(nxt.edges),
                    "pending_inputs": list(nxt.pending_inputs),
                }
            )
            queue.append((nxt, depth + 1, new_path))
            for row in _blocked_illegal_merges(nxt):
                blocked_map.setdefault(row["key"], row)
        if truncated:
            break

    return CognitiveLightCone(
        start_digest=start.digest,
        horizon=horizon,
        max_states=max_states,
        truncated=truncated,
        reachable=reachable,
        blocked=sorted(blocked_map.values(), key=lambda row: str(row.get("key"))),
    )


def rewrite_space_schema() -> dict[str, Any]:
    return {
        "schema_id": "franklin.rewrite_space.v1",
        "ladder": [
            "finite_directed_graphs",
            "cauchy_completion_of_rewrite_metric (missing)",
            "smooth_manifolds_as_complete_limit (missing)",
        ],
        "rcd": {
            "means": "rewrite_compression_density",
            "not": [
                "ricci_curvature_dimension",
                "shannon_channel_capacity",
                "utterance_or_pattern_count",
            ],
            "formula": "delta world_model_extent / rewrite_count",
            "extent": "sum log(1+|descendants|) + 0.05 n_nodes + 0.02 n_edges",
        },
        "future_state_space": {
            "object": "reachable graphs under allowed rewrites",
            "horizon_unit": "rewrite_depth",
            "analogy": "Levin cognitive light cone",
            "not": ["biological_light_cone", "path_inference_trajectory"],
            "illegal_merge": "no_contact stays outside the cone",
        },
        "graph": FiniteGraph.model_json_schema(),
        "rewrite": Rewrite.model_json_schema(),
        "information": InformationReport.model_json_schema(),
        "cone": CognitiveLightCone.model_json_schema(),
        "examples": ["emc2", "small_talk", "agent_toy"],
        "missing": list(MISSING),
        "fidelity": "finite_graph_cartoon",
        "physical_validation": False,
    }


__all__ = [
    "MISSING",
    "CognitiveLightCone",
    "FiniteGraph",
    "InformationReport",
    "Rewrite",
    "RewriteResult",
    "apply_rewrite",
    "compare_information_examples",
    "example_graph",
    "example_world_models",
    "future_state_space",
    "graph_from_mapping",
    "measure_rewrite_information",
    "rewrite_space_schema",
    "world_model_extent",
    "world_model_to_graph",
]
