"""Pure graph: implementation ids are not semantic identity."""

from __future__ import annotations

from collections import deque
from typing import Iterable


class PureGraph:
    """Undirected simple graph. Node integers are handles, not names."""

    def __init__(self) -> None:
        self._adj: dict[int, set[int]] = {}
        self._next = 0

    def add_node(self) -> int:
        idx = self._next
        self._next += 1
        self._adj[idx] = set()
        return idx

    def add_edge(self, u: int, v: int) -> bool:
        if u == v or u not in self._adj or v not in self._adj:
            return False
        if v in self._adj[u]:
            return False
        self._adj[u].add(v)
        self._adj[v].add(u)
        return True

    def remove_edge(self, u: int, v: int) -> None:
        if u in self._adj:
            self._adj[u].discard(v)
        if v in self._adj:
            self._adj[v].discard(u)

    def remove_node(self, u: int) -> None:
        if u not in self._adj:
            return
        for w in list(self._adj[u]):
            self._adj[w].discard(u)
        del self._adj[u]

    @property
    def n_nodes(self) -> int:
        return len(self._adj)

    @property
    def n_edges(self) -> int:
        return sum(len(nbrs) for nbrs in self._adj.values()) // 2

    def nodes(self) -> set[int]:
        return set(self._adj)

    def neighbors(self, u: int) -> set[int]:
        return set(self._adj.get(u, ()))

    def reachable(self, v: int, allowed: set[int] | None = None) -> set[int]:
        if v not in self._adj:
            return set()
        allow = self._adj.keys() if allowed is None else allowed
        if v not in allow:
            return set()
        seen = {v}
        queue: deque[int] = deque([v])
        while queue:
            u = queue.popleft()
            for w in self._adj[u]:
                if w in allow and w not in seen:
                    seen.add(w)
                    queue.append(w)
        return seen

    def induced_edges(self, nodes: Iterable[int]) -> int:
        keep = {n for n in nodes if n in self._adj}
        count = 0
        for u in keep:
            for w in self._adj[u]:
                if w in keep and u < w:
                    count += 1
        return count

    def certificate(self, nodes: Iterable[int] | None = None) -> tuple[int, ...]:
        """1-WL color multiset. Isomorphic subgraphs match."""
        keep = self.nodes() if nodes is None else {n for n in nodes if n in self._adj}
        color = {u: sum(1 for w in self._adj[u] if w in keep) for u in keep}
        for _ in range(max(1, len(keep))):
            palette: dict[tuple[int, tuple[int, ...]], int] = {}
            nxt = {}
            for u in keep:
                key = (color[u], tuple(sorted(color[w] for w in self._adj[u] if w in keep)))
                if key not in palette:
                    palette[key] = len(palette)
                nxt[u] = palette[key]
            if nxt == color:
                break
            color = nxt
        return tuple(sorted(color.values()))
