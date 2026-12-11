"""One graph for the whole project: the intermediate representation.

Franklin grew three representations of the same machine. ``hardware`` knows
geometry, mates and mass but not why any of it is there. ``project`` knows
requirements, analyses and evidence but reaches into ``hardware`` for the shapes
they are about. ``fel`` knows the formal statement of both and bridges to
neither without translating. Each is coherent; together they are three
vocabularies for one object, and the seams are where this codebase's real bugs
have been — not in the physics, but in a caller holding the wrong model of
which layer meant what.

This is the common substrate. It is deliberately small, because an IR earns its
keep by what every layer can say in it, not by what any one layer needs:

**A node is a thing that can be true or false about the world.** A part, a
requirement, a material, a joint, an analysis, a measurement, a claim. Nodes
carry typed values, and every value carries its own uncertainty and how it came
to be known.

**An edge is a claim about two things.** ``contains``, ``constrains``,
``supports``, ``derived_from``, ``measures``. Edges carry provenance too,
because "this analysis addresses that requirement" is itself an assertion
somebody made and might have got wrong.

**Abstraction level is a first-class field, not a convention.** The same machine
exists as a system architecture, an assembly, a part and a feature, and a query
that cannot say which level it means will silently mix them.

Two things this makes possible that three separate representations cannot:

*Traceability in one hop.* "What evidence supports this requirement, through
which analyses, resting on which parameters, and how confident is the weakest
link?" is a walk over one graph rather than a join across three schemas.

*Refinement targeting.* Knowing where to spend fidelity requires uncertainty and
influence on the same object. Split across layers, the uncertainty lives in one
and the influence in another, and the product — the only thing that matters —
is unavailable. Here it is a query.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Iterator, Literal

from ..fel.model import ASSURANCE_RANK, CONSERVATIVE, Assurance

#: Where a node sits in the decomposition. Kept ordered coarse-to-fine so a
#: query can ask for "this level or coarser" without a lookup table.
LEVELS: tuple[str, ...] = (
    "intent",        # what somebody wants to be true of the world
    "system",        # architecture, subsystems, functions
    "assembly",      # a mated collection with a spatial arrangement
    "part",          # one manufactured or purchased article
    "feature",       # a face, hole, port, trace — part of a part
    "material",      # the stuff a part is made of
    "continuum",     # a mesh, field or discretisation over geometry
)

LEVEL_RANK: dict[str, int] = {name: index for index, name in enumerate(LEVELS)}

#: Edge kinds with defined meaning. Anything else is allowed but is opaque to
#: the queries below, which is the intended pressure: a new relation should
#: either be one of these or earn its own traversal.
EDGE_KINDS: frozenset[str] = frozenset({
    "contains",       # parent -> child in the decomposition
    "connects",       # a joint, mate, net or interface between two things
    "constrains",     # a requirement -> the thing it bounds
    "addresses",      # an analysis -> the requirement it speaks to
    "supports",       # evidence -> the requirement it backs
    "consumes",       # an analysis -> an input it read
    "derived_from",   # anything -> what it was computed from
    "measures",       # a test result -> the thing measured
    "realises",       # a part -> the function it performs
    "made_of",        # a part -> its material
    "refines",        # a finer-level node -> its coarser counterpart
})


@dataclass(frozen=True)
class Provenance:
    """How something came to be known. Never optional, often ``unresolved``.

    A value without provenance is indistinguishable from a value somebody made
    up, and the whole assurance ladder rests on being able to tell those apart.
    """

    source: str = "unstated"
    assurance: Assurance = "unresolved"
    citation: str = ""
    recorded_at: str = ""
    note: str = ""

    @property
    def conservative(self) -> bool:
        return self.assurance in CONSERVATIVE

    @property
    def rank(self) -> int:
        return ASSURANCE_RANK.get(self.assurance, 0)


@dataclass(frozen=True)
class Value:
    """A quantity, its unit, and how well it is known.

    Uncertainty is carried here rather than alongside, because every time this
    codebase has separated a number from its uncertainty the two have drifted:
    a datasheet typical gets averaged with a measured worst case and the result
    is reported as though somebody had measured it.
    """

    magnitude: float
    unit: str = ""
    dimension: str = ""
    #: Symmetric tolerance, when that is the honest description.
    plus_minus: float | None = None
    #: An interval, when the bound is one-sided or asymmetric.
    lower: float | None = None
    upper: float | None = None
    provenance: Provenance = field(default_factory=Provenance)

    @property
    def relative_uncertainty(self) -> float:
        """Fractional width of what is known, on [0, 1].

        A value with no stated uncertainty is not certain — it is unquantified,
        and the ladder rung it sits on is the only information available about
        it. Treating "no error bar" as "no error" is the single most common way
        a model reports false confidence, so an unquantified value inherits a
        width from its assurance instead of zero.
        """

        scale = max(abs(self.magnitude), 1e-12)
        if self.plus_minus is not None:
            return min(abs(self.plus_minus) / scale, 1.0)
        if self.lower is not None and self.upper is not None:
            return min(abs(self.upper - self.lower) / (2.0 * scale), 1.0)
        # Rungs, coarsest to finest. These are screening widths, not measured
        # ones, and they are deliberately pessimistic: the point is to rank what
        # to go and measure, and a value nobody has bounded should sort high.
        return {
            "unresolved": 1.0, "assumed": 0.30, "calibrated": 0.10,
            "simulated": 0.15, "tested": 0.05, "bounded": 0.02,
            "certified": 0.01, "proved": 0.0,
        }.get(self.provenance.assurance, 1.0)

    @property
    def quantified(self) -> bool:
        """Whether the uncertainty was stated rather than inferred from a rung."""

        return (self.plus_minus is not None
                or (self.lower is not None and self.upper is not None))

    def render(self) -> str:
        body = f"{self.magnitude:g}"
        if self.plus_minus is not None:
            body += f" ± {self.plus_minus:g}"
        elif self.lower is not None or self.upper is not None:
            body += f" [{self.lower if self.lower is not None else '-inf'}, " \
                    f"{self.upper if self.upper is not None else 'inf'}]"
        return f"{body} {self.unit}".strip()


@dataclass
class Node:
    """One thing in the project, at one level of abstraction."""

    id: str
    kind: str
    name: str = ""
    level: str = "part"
    #: Which existing layer this was projected from, so a view can find its way
    #: home while the layers still own their own storage.
    origin: str = ""
    origin_id: str = ""
    values: dict[str, Value] = field(default_factory=dict)
    attributes: dict[str, Any] = field(default_factory=dict)
    provenance: Provenance = field(default_factory=Provenance)
    version: int = 1

    @property
    def worst_assurance(self) -> Assurance:
        """The weakest rung anything about this node stands on.

        A node is only as trustworthy as its shakiest value, which is why this
        is a minimum and not an average. Averaging assurance is how a design
        with one unmeasured critical parameter reports as mostly-verified.
        """

        rungs = [self.provenance.assurance] + [
            value.provenance.assurance for value in self.values.values()]
        return min(rungs, key=lambda rung: ASSURANCE_RANK.get(rung, 0))

    @property
    def uncertainty(self) -> float:
        """The widest relative uncertainty among this node's values."""

        if not self.values:
            return Value(1.0, provenance=self.provenance).relative_uncertainty
        return max(value.relative_uncertainty for value in self.values.values())


@dataclass
class Edge:
    """A claim relating two nodes, which is itself assertable and fallible."""

    id: str
    kind: str
    source: str
    target: str
    attributes: dict[str, Any] = field(default_factory=dict)
    provenance: Provenance = field(default_factory=Provenance)


class Graph:
    """The project as one addressable structure.

    Deliberately not a general graph database. It holds nodes and edges, indexes
    them the two ways every query here needs, and refuses the mistakes that
    silently corrupt a traversal — a duplicate id, or an edge to a node that is
    not there.
    """

    def __init__(self, name: str = "") -> None:
        self.name = name
        self._nodes: dict[str, Node] = {}
        self._edges: dict[str, Edge] = {}
        self._out: dict[str, list[str]] = {}
        self._in: dict[str, list[str]] = {}

    # -- construction --------------------------------------------------- #

    def add(self, node: Node, *, replace_existing: bool = False) -> Node:
        if node.id in self._nodes and not replace_existing:
            existing = self._nodes[node.id]
            raise ValueError(
                f"node id {node.id!r} is already held (as {existing.kind!r} "
                f"from {existing.origin or 'unknown'}). Two things with one id "
                "is how a traversal silently walks into the wrong subtree; "
                "namespace the projection instead.")
        self._nodes[node.id] = node
        self._out.setdefault(node.id, [])
        self._in.setdefault(node.id, [])
        return node

    def link(self, kind: str, source: str, target: str, *,
             edge_id: str | None = None,
             provenance: Provenance | None = None,
             **attributes: Any) -> Edge:
        for end, role in ((source, "source"), (target, "target")):
            if end not in self._nodes:
                raise KeyError(
                    f"cannot link {kind!r}: {role} {end!r} is not in the graph. "
                    "An edge to a node that does not exist is a traversal that "
                    "silently returns nothing rather than failing.")
        identifier = edge_id or f"{kind}:{source}->{target}"
        edge = Edge(id=identifier, kind=kind, source=source, target=target,
                    attributes=dict(attributes),
                    provenance=provenance or Provenance())
        self._edges[identifier] = edge
        self._out[source].append(identifier)
        self._in[target].append(identifier)
        return edge

    def merge(self, other: "Graph") -> "Graph":
        """Fold another projection in. Ids must already be disjoint."""

        for node in other.nodes():
            self.add(node)
        for edge in other.edges():
            self._edges[edge.id] = edge
            self._out[edge.source].append(edge.id)
            self._in[edge.target].append(edge.id)
        return self

    # -- access ---------------------------------------------------------- #

    def __contains__(self, node_id: object) -> bool:
        return node_id in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    def node(self, node_id: str) -> Node:
        try:
            return self._nodes[node_id]
        except KeyError:
            raise KeyError(f"no node {node_id!r} in graph {self.name!r}") from None

    def nodes(self, *, kind: str | None = None, level: str | None = None,
              origin: str | None = None) -> list[Node]:
        return [node for node in self._nodes.values()
                if (kind is None or node.kind == kind)
                and (level is None or node.level == level)
                and (origin is None or node.origin == origin)]

    def edges(self, *, kind: str | None = None) -> list[Edge]:
        return [edge for edge in self._edges.values()
                if kind is None or edge.kind == kind]

    def out_edges(self, node_id: str, *, kind: str | None = None) -> list[Edge]:
        return [self._edges[i] for i in self._out.get(node_id, ())
                if kind is None or self._edges[i].kind == kind]

    def in_edges(self, node_id: str, *, kind: str | None = None) -> list[Edge]:
        return [self._edges[i] for i in self._in.get(node_id, ())
                if kind is None or self._edges[i].kind == kind]

    def neighbours(self, node_id: str, *, kind: str | None = None,
                   direction: Literal["out", "in", "both"] = "out"
                   ) -> list[Node]:
        found: list[Node] = []
        if direction in ("out", "both"):
            found += [self.node(e.target) for e in self.out_edges(node_id, kind=kind)]
        if direction in ("in", "both"):
            found += [self.node(e.source) for e in self.in_edges(node_id, kind=kind)]
        return found

    def walk(self, start: str, *, kinds: Iterable[str] | None = None,
             direction: Literal["out", "in"] = "out",
             max_depth: int = 12) -> Iterator[tuple[Node, int]]:
        """Breadth-first traversal, cycle-safe and depth-bounded.

        Both guards matter: a design graph legitimately contains cycles (a
        requirement constrains a part whose analysis addresses that
        requirement), so an unguarded walk does not terminate.
        """

        wanted = frozenset(kinds) if kinds is not None else None
        seen = {start}
        frontier = [(start, 0)]
        while frontier:
            current, depth = frontier.pop(0)
            if depth:
                yield self.node(current), depth
            if depth >= max_depth:
                continue
            edges = (self.out_edges(current) if direction == "out"
                     else self.in_edges(current))
            for edge in edges:
                if wanted is not None and edge.kind not in wanted:
                    continue
                nxt = edge.target if direction == "out" else edge.source
                if nxt not in seen:
                    seen.add(nxt)
                    frontier.append((nxt, depth + 1))

    # -- integrity -------------------------------------------------------- #

    def check(self) -> list[dict[str, Any]]:
        """Findings about the graph itself, before anyone reasons over it."""

        findings: list[dict[str, Any]] = []
        for edge in self._edges.values():
            if edge.kind not in EDGE_KINDS:
                findings.append({
                    "code": "unknown_edge_kind", "edge": edge.id,
                    "detail": (f"{edge.kind!r} is not one of the defined "
                               "relations, so no query traverses it")})
        for node in self._nodes.values():
            if node.level not in LEVEL_RANK:
                findings.append({
                    "code": "unknown_level", "node": node.id,
                    "detail": f"{node.level!r} is not one of {list(LEVELS)}"})
        # A node nothing reaches and that reaches nothing is either a projection
        # bug or a genuinely orphaned entity; both are worth naming.
        for node in self._nodes.values():
            if not self._out[node.id] and not self._in[node.id]:
                findings.append({
                    "code": "orphan", "node": node.id,
                    "detail": (f"{node.kind} {node.name or node.id!r} is "
                               "connected to nothing")})
        return findings

    def digest(self) -> str:
        """A content hash, so a graph can be pinned the way a design can."""

        payload = {
            "nodes": sorted(
                (n.id, n.kind, n.level, n.origin,
                 sorted((k, v.magnitude, v.unit, v.provenance.assurance)
                        for k, v in n.values.items()))
                for n in self._nodes.values()),
            "edges": sorted((e.kind, e.source, e.target)
                            for e in self._edges.values()),
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()

    def summary(self) -> dict[str, Any]:
        by_kind: dict[str, int] = {}
        by_level: dict[str, int] = {}
        by_origin: dict[str, int] = {}
        for node in self._nodes.values():
            by_kind[node.kind] = by_kind.get(node.kind, 0) + 1
            by_level[node.level] = by_level.get(node.level, 0) + 1
            by_origin[node.origin or "?"] = by_origin.get(node.origin or "?", 0) + 1
        edge_kinds: dict[str, int] = {}
        for edge in self._edges.values():
            edge_kinds[edge.kind] = edge_kinds.get(edge.kind, 0) + 1
        return {
            "name": self.name, "nodes": len(self._nodes),
            "edges": len(self._edges), "by_kind": by_kind,
            "by_level": by_level, "by_origin": by_origin,
            "by_edge_kind": edge_kinds, "digest": self.digest(),
        }
