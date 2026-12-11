"""Greedy licensed agglomeration + recursive coarse-graining.

Temporal lattice chains are level-0 units (indexing). Motif search runs
on the observation graph so ΔRCD is not dominated by chain length.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from physical_agent.relational_motifs.consistency import license_score
from physical_agent.relational_motifs.encode import encode_array, quantize
from physical_agent.relational_motifs.graph import PureGraph
from physical_agent.relational_motifs.rcd import delta_rcd, rcd


def _rep(cluster: set[int], nodes: list[int]) -> int:
    return nodes[min(cluster)]


def agglomerate_streams(
    q: np.ndarray,
    *,
    rng: np.random.Generator,
    margin: float = 0.12,
) -> tuple[list[set[int]], PureGraph]:
    n_obs = int(q.shape[0])
    graph = PureGraph()
    nodes = [graph.add_node() for _ in range(n_obs)]
    clusters: list[set[int]] = [{i} for i in range(n_obs)]

    def cluster_trace(cluster: set[int]) -> np.ndarray:
        idx = sorted(cluster)
        return np.mean(q[idx], axis=0)

    def pair_ok(ca: set[int], cb: set[int]) -> bool:
        return license_score(cluster_trace(ca), cluster_trace(cb), rng) > margin

    while True:
        best: tuple[float, float, int, int] | None = None
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                if not pair_ok(clusters[a], clusters[b]):
                    continue
                ua, ub = _rep(clusters[a], nodes), _rep(clusters[b], nodes)
                added = graph.add_edge(ua, ub)
                parts = [{nodes[i] for i in clusters[a]}, {nodes[i] for i in clusters[b]}]
                delta = delta_rcd(graph, parts)
                if added:
                    graph.remove_edge(ua, ub)
                score = license_score(cluster_trace(clusters[a]), cluster_trace(clusters[b]), rng)
                if delta > 0.0 and (best is None or (delta, score) > (best[0], best[1])):
                    best = (float(delta), float(score), a, b)
        if best is None:
            break
        _, _, a, b = best
        graph.add_edge(_rep(clusters[a], nodes), _rep(clusters[b], nodes))
        merged = set(clusters[a]) | set(clusters[b])
        clusters = [c for k, c in enumerate(clusters) if k not in {a, b}]
        clusters.append(merged)
    return clusters, graph


def learn(
    values: np.ndarray,
    *,
    seed: int = 0,
    n_bins: int = 7,
    max_levels: int = 4,
    margin: float = 0.12,
    connect_leading_axis: bool = False,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    current = np.asarray(values, dtype=float)
    if current.ndim == 1:
        current = current[None, :]
    encoded = encode_array(current, n_bins=n_bins, connect_leading_axis=connect_leading_axis)
    members: list[list[int]] = [[i] for i in range(int(current.shape[0]))]
    levels = []
    for level in range(int(max_levels)):
        q = quantize(current, n_bins=n_bins)
        clusters, graph = agglomerate_streams(q, rng=rng, margin=margin)
        motif_sets = [sorted({m for i in c for m in members[i]}) for c in clusters]
        levels.append(
            {
                "level": int(level),
                "n_units": int(current.shape[0]),
                "n_clusters": len(clusters),
                "clusters": motif_sets,
                "n_edges": graph.n_edges,
                "rcd": rcd(graph),
                "certificate": list(graph.certificate()),
            }
        )
        if len(clusters) >= int(current.shape[0]):
            break
        members = [[m for i in c for m in members[i]] for c in clusters]
        current = np.stack([current[sorted(c)].mean(axis=0) for c in clusters], axis=0)
        # Temporal pool so shared slow structure can appear at the next scale.
        win = 8
        if current.shape[1] >= win * 4:
            n = (current.shape[1] // win) * win
            current = current[:, :n].reshape(current.shape[0], -1, win).mean(axis=-1)
    motifs = [c for c in levels[-1]["clusters"] if len(c) > 1]
    return {
        "ok": True,
        "levels": levels,
        "motifs": motifs,
        "partition": levels[-1]["clusters"] if levels else [],
        "n_levels": len(levels),
        "certificate": list(levels[-1]["certificate"]) if levels else [],
        "encoded_n_nodes": encoded["graph"].n_nodes,
        "encoded_n_edges": encoded["graph"].n_edges,
        "connect_leading_axis": bool(connect_leading_axis),
        "physical_validation": False,
    }
