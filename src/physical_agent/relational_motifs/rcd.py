"""Relational causal density and whole-greater-than-parts ΔRCD."""

from __future__ import annotations

from physical_agent.relational_motifs.graph import PureGraph


def reachability_total(graph: PureGraph, nodes: set[int]) -> int:
    keep = {n for n in nodes if n in graph.nodes()}
    total = 0
    for v in keep:
        total += len(graph.reachable(v, keep)) - 1
    return total


def rcd(graph: PureGraph, nodes: set[int] | None = None) -> float:
    keep = graph.nodes() if nodes is None else set(nodes)
    edges = graph.induced_edges(keep)
    if edges <= 0:
        return 0.0
    indirect = reachability_total(graph, keep) - edges
    return float(indirect) / float(edges)


def delta_rcd(graph: PureGraph, parts: list[set[int]]) -> float:
    if not parts:
        return 0.0
    whole: set[int] = set()
    for part in parts:
        whole |= set(part)
    return rcd(graph, whole) - sum(rcd(graph, set(part)) for part in parts)
