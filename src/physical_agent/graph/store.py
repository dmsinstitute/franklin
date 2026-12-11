"""Persistence and change propagation for the graph.

Two things live here that were previously per-layer, and that is the point of
phase two: not that the graph can also do them, but that there is now one
implementation instead of one per representation.

**Staleness.** ``project/verification.py`` earns its keep by recording the
version of every input an analysis read, so that changing a part invalidates
whatever depended on it by arithmetic rather than by anyone remembering. That
mechanism was correct and confined to one layer — an analysis could not be
invalidated by a change to a geometry it read through ``hardware``, because the
version arithmetic could not see across the seam. Here the ``consumes`` edge
carries the version it read at, so the same arithmetic works over any input in
any layer.

**Persistence.** The graph serialises to plain JSON with a content digest, so a
design's full state — geometry, requirements, evidence, provenance and the
relations between them — is one file that can be committed, diffed and pinned.
Previously each layer persisted separately and the relations between them were
reconstructed by whoever loaded them.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from .model import Edge, Graph, Node, Provenance, Value

SCHEMA = "franklin.graph.store.v1"


# --------------------------------------------------------------------- #
# serialisation
# --------------------------------------------------------------------- #


def to_dict(graph: Graph) -> dict[str, Any]:
    """The whole graph as plain data, digest included."""

    return {
        "schema": SCHEMA,
        "name": graph.name,
        "digest": graph.digest(),
        "nodes": [
            {
                "id": node.id, "kind": node.kind, "name": node.name,
                "level": node.level, "origin": node.origin,
                "origin_id": node.origin_id, "version": node.version,
                "attributes": node.attributes,
                "provenance": asdict(node.provenance),
                "values": {name: asdict(value)
                           for name, value in node.values.items()},
            }
            for node in sorted(graph.nodes(), key=lambda n: n.id)
        ],
        "edges": [
            {
                "id": edge.id, "kind": edge.kind, "source": edge.source,
                "target": edge.target, "attributes": edge.attributes,
                "provenance": asdict(edge.provenance),
            }
            for edge in sorted(graph.edges(), key=lambda e: e.id)
        ],
    }


def from_dict(payload: dict[str, Any]) -> Graph:
    """Rebuild a graph, refusing a payload whose digest does not match.

    A silently-corrupted design is worse than one that fails to load: the
    corruption reappears as a physical claim nobody re-derived.
    """

    if payload.get("schema") != SCHEMA:
        raise ValueError(
            f"expected {SCHEMA!r}, found {payload.get('schema')!r}; refusing to "
            "guess at a payload written by something else")

    graph = Graph(name=payload.get("name", ""))
    for row in payload.get("nodes", []):
        graph.add(Node(
            id=row["id"], kind=row["kind"], name=row.get("name", ""),
            level=row.get("level", "part"), origin=row.get("origin", ""),
            origin_id=row.get("origin_id", ""),
            version=int(row.get("version", 1)),
            attributes=dict(row.get("attributes", {})),
            provenance=Provenance(**row.get("provenance", {})),
            values={name: Value(
                magnitude=value["magnitude"], unit=value.get("unit", ""),
                dimension=value.get("dimension", ""),
                plus_minus=value.get("plus_minus"),
                lower=value.get("lower"), upper=value.get("upper"),
                provenance=Provenance(**value.get("provenance", {})))
                for name, value in row.get("values", {}).items()}))

    for row in payload.get("edges", []):
        graph.link(row["kind"], row["source"], row["target"],
                   edge_id=row["id"],
                   provenance=Provenance(**row.get("provenance", {})),
                   **row.get("attributes", {}))

    recorded = payload.get("digest")
    if recorded and recorded != graph.digest():
        raise ValueError(
            "the graph does not hash to its recorded digest: the file has been "
            f"edited or truncated since it was written (recorded {recorded[:12]}, "
            f"rebuilt {graph.digest()[:12]})")
    return graph


def save(graph: Graph, path: str | Path) -> dict[str, Any]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = to_dict(graph)
    target.write_text(json.dumps(payload, indent=2, sort_keys=False,
                                 default=str))
    return {"schema": SCHEMA, "ok": True, "path": str(target),
            "nodes": len(payload["nodes"]), "edges": len(payload["edges"]),
            "digest": payload["digest"]}


def load(path: str | Path) -> Graph:
    return from_dict(json.loads(Path(path).read_text()))


# --------------------------------------------------------------------- #
# change and propagation
# --------------------------------------------------------------------- #


def record_consumption(graph: Graph, consumer: str, inputs: Iterable[str],
                       **attributes: Any) -> list[Edge]:
    """Note what an analysis read, and the version it read it at.

    The version is the whole mechanism. Without it a ``consumes`` edge says a
    dependency exists; with it, the edge says *what was true when the answer was
    computed*, and staleness becomes a comparison rather than a judgement.
    """

    edges: list[Edge] = []
    for input_id in inputs:
        if input_id not in graph:
            continue
        edges.append(graph.link(
            "consumes", consumer, input_id,
            edge_id=f"consumes:{consumer}->{input_id}",
            input_version=graph.node(input_id).version, **attributes))
    return edges


def set_value(graph: Graph, node_id: str, name: str, value: Value) -> Node:
    """Change a value and bump the node's version.

    Bumping on write rather than on read is what makes staleness cheap: nothing
    has to walk the graph to discover that something changed, because the change
    left a mark.
    """

    node = graph.node(node_id)
    node.values[name] = value
    node.version += 1
    return node


def stale(graph: Graph) -> list[dict[str, Any]]:
    """Every node computed from an input that has since moved on.

    Reported rather than acted on. Re-running is a decision — a change may well
    have fixed what it invalidated, and deleting the old answer before anyone
    has seen the comparison throws away the most informative thing available.
    """

    findings: list[dict[str, Any]] = []
    for node in graph.nodes():
        for gone in node.attributes.get("missing_inputs", []) or []:
            findings.append({
                "node": node.id, "kind": node.kind, "name": node.name,
                "origin": node.origin, "input": gone["input"],
                "input_name": "", "input_origin": "",
                "read_at_version": int(gone.get("was", 1)),
                "now_at_version": None,
                "detail": (f"{node.kind} {node.name!r} read "
                           f"{gone['input']!r}, which has since been removed "
                           "from the project"),
            })
    for edge in graph.edges(kind="consumes"):
        recorded = edge.attributes.get("input_version")
        if recorded is None:
            continue
        current = graph.node(edge.target).version
        if current > int(recorded):
            consumer = graph.node(edge.source)
            source = graph.node(edge.target)
            findings.append({
                "node": consumer.id, "kind": consumer.kind,
                "name": consumer.name, "origin": consumer.origin,
                "input": source.id, "input_name": source.name,
                "input_origin": source.origin,
                "read_at_version": int(recorded), "now_at_version": current,
                "detail": (f"{consumer.kind} {consumer.name!r} read "
                           f"{source.name!r} at v{recorded}; it is now "
                           f"v{current}"),
            })
    return findings


def propagate(graph: Graph, changed: str, *, max_depth: int = 8
              ) -> dict[str, Any]:
    """Everything downstream of a change, and which requirements it reaches.

    Answers "what does this break?" before the change is committed, which is the
    question a designer actually has and which no single layer could answer:
    the part is in ``hardware``, the analyses in ``project``, the contract in
    ``fel``.
    """

    node = graph.node(changed)
    affected: list[dict[str, Any]] = []
    requirements: list[str] = []

    # `refines` is an identity claim, not a dependency: it says two layers are
    # talking about the same object. Dependencies have a direction and must be
    # walked against it; identity has none, so a change to either end is a
    # change to both. Walking it one way was why a declared binding produced an
    # edge that no propagation ever crossed.
    identity = {changed}
    frontier = [changed]
    while frontier:
        current = frontier.pop()
        for edge in (graph.out_edges(current, kind="refines")
                     + graph.in_edges(current, kind="refines")):
            for end in (edge.source, edge.target):
                if end not in identity:
                    identity.add(end)
                    frontier.append(end)

    seen: set[str] = set(identity)
    walked: list[tuple[Any, int]] = []
    for start in identity:
        for item, depth in graph.walk(
                start, direction="in", max_depth=max_depth,
                kinds=("consumes", "derived_from", "measures", "contains")):
            if item.id not in seen:
                seen.add(item.id)
                walked.append((item, depth))
    for other in identity:
        if other != changed:
            walked.append((graph.node(other), 0))

    for downstream, depth in walked:
        affected.append({"id": downstream.id, "kind": downstream.kind,
                         "name": downstream.name, "origin": downstream.origin,
                         "depth": depth})
        for reached, _ in graph.walk(downstream.id, direction="out",
                                     max_depth=3,
                                     kinds=("addresses", "supports")):
            if reached.kind == "requirement" and reached.id not in requirements:
                requirements.append(reached.id)

    return {
        "schema": "franklin.graph.propagate.v1",
        "ok": True,
        "changed": changed,
        "changed_name": node.name,
        "identified_with": sorted(identity - {changed}),
        "affected": affected,
        "affected_count": len(affected),
        "layers_touched": sorted({item["origin"] for item in affected
                                  if item["origin"]}),
        "requirements_reached": [
            {"id": r, "name": graph.node(r).name} for r in requirements],
        "detail": (
            f"changing {node.kind} {node.name!r} touches {len(affected)} "
            f"node(s) across {len(set(i['origin'] for i in affected if i['origin']))} "
            f"layer(s) and bears on {len(requirements)} requirement(s)"
            if affected else
            f"{node.kind} {node.name!r} has nothing downstream of it"),
    }
