"""Primitive merge / diverge rewrites."""

from __future__ import annotations

from physical_agent.relational_motifs.graph import PureGraph


def merge(graph: PureGraph, u: int, v: int) -> int:
    """Identify v with u. Remaining handle is u."""
    if u == v or u not in graph.nodes() or v not in graph.nodes():
        return u
    for w in list(graph.neighbors(v)):
        graph.remove_edge(v, w)
        if w != u:
            graph.add_edge(u, w)
    graph.remove_edge(u, v)
    graph.remove_node(v)
    return u


def diverge(graph: PureGraph, u: int) -> int:
    """Split a new related node off u (one new primitive relation)."""
    w = graph.add_node()
    graph.add_edge(u, w)
    return w
