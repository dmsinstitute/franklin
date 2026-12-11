"""Delayed binary DAG worlds. The field never sees the edge list."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...types import sha256_payload


@dataclass
class CausalWorld:
    """Unit-delay SCM: child[t+1] = AND(parents[t]), unless clamped this tick.

    Exogenous nodes (no parents) stay 0 unless intervened. Interventions
    set a value for ``hold`` ticks. Cycles / stochastic / continuous /
    hidden / partial-obs variants are declared missing.
    """

    names: list[str]
    parents: dict[str, list[str]]
    seed: int
    hold: int = 3
    state: dict[str, int] = field(default_factory=dict)
    clamped: dict[str, tuple[int, int]] = field(default_factory=dict)
    t: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        for name in self.names:
            self.state.setdefault(name, 0)
            self.parents.setdefault(name, [])

    def topo(self) -> list[str]:
        pending = list(self.names)
        seen: set[str] = set()
        out: list[str] = []
        while pending:
            progressed = False
            rest: list[str] = []
            for node in pending:
                if all(p in seen for p in self.parents.get(node, [])):
                    out.append(node)
                    seen.add(node)
                    progressed = True
                else:
                    rest.append(node)
            if not progressed:
                # Cycle: keep remaining in listed order and stop claiming DAG.
                out.extend(rest)
                break
            pending = rest
        return out

    def intervene(self, name: str, value: int = 1) -> None:
        if name not in self.state:
            raise KeyError(name)
        self.clamped[name] = (int(bool(value)), int(self.hold))
        self.state[name] = int(bool(value))

    def tick(self) -> dict[str, int]:
        nxt = dict(self.state)
        still: dict[str, tuple[int, int]] = {}
        for name, (val, left) in self.clamped.items():
            nxt[name] = val
            if left > 1:
                still[name] = (val, left - 1)
        self.clamped = still
        for node in self.topo():
            if node in self.clamped:
                continue
            pars = self.parents.get(node, [])
            if not pars:
                nxt[node] = 0
            else:
                nxt[node] = int(all(self.state[p] for p in pars))
        self.state = nxt
        self.t += 1
        self.history.append({"t": self.t, "state": dict(self.state)})
        return dict(self.state)

    def reset(self) -> None:
        self.state = {n: 0 for n in self.names}
        self.clamped = {}
        self.t = 0
        self.history = []

    def as_dict(self) -> dict[str, Any]:
        edges = []
        for child, pars in self.parents.items():
            for p in pars:
                edges.append({"from": p, "to": child})
        return {
            "names": list(self.names),
            "edges": edges,
            "state": dict(self.state),
            "t": self.t,
            "seed": self.seed,
            "digest": sha256_payload({"names": self.names, "parents": self.parents, "seed": self.seed}),
            "physical_validation": False,
        }
