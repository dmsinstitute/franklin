"""Quantize numerical arrays into a pure lattice + value-path graph."""

from __future__ import annotations

from typing import Any

import numpy as np

from physical_agent.relational_motifs.graph import PureGraph


def quantize(values: np.ndarray, n_bins: int = 7) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    n_bins = max(2, int(n_bins))
    lo = np.nanmin(x)
    hi = np.nanmax(x)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        return np.zeros(x.shape, dtype=int)
    z = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    q = np.floor(z * (n_bins - 1e-12)).astype(int)
    return np.clip(q, 0, n_bins - 1)


def _grow_value_path(graph: PureGraph, site: int, q: int, owned: set[int]) -> None:
    """Quantity of relations = path length. Path, not a star."""
    prev = site
    for _ in range(max(0, int(q))):
        nxt = graph.add_node()
        graph.add_edge(prev, nxt)
        owned.add(nxt)
        prev = nxt


def encode_array(
    values: np.ndarray,
    *,
    n_bins: int = 7,
    connect_leading_axis: bool = False,
) -> dict[str, Any]:
    """Relationalize a 2-D array (observations × order).

    Last-axis adjacency is the lattice. The leading axis is not connected
    unless ``connect_leading_axis`` (spatial embedding). Channel listing
    order is not space.
    """
    q = quantize(values, n_bins=n_bins)
    n_obs, n_t = int(q.shape[0]), int(q.shape[1])
    graph = PureGraph()
    sites = np.empty((n_obs, n_t), dtype=int)
    obs_nodes: list[set[int]] = [set() for _ in range(n_obs)]
    for i in range(n_obs):
        for t in range(n_t):
            site = graph.add_node()
            sites[i, t] = site
            obs_nodes[i].add(site)
            _grow_value_path(graph, site, int(q[i, t]), obs_nodes[i])
        for t in range(n_t - 1):
            graph.add_edge(int(sites[i, t]), int(sites[i, t + 1]))
    if connect_leading_axis:
        for i in range(n_obs - 1):
            for t in range(n_t):
                graph.add_edge(int(sites[i, t]), int(sites[i + 1, t]))
    return {
        "graph": graph,
        "sites": sites,
        "q": q,
        "obs_nodes": obs_nodes,
        "n_obs": n_obs,
        "n_times": n_t,
        "n_bins": int(n_bins),
        "connect_leading_axis": bool(connect_leading_axis),
    }
