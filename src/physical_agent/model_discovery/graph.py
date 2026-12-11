"""Common model graph: compose discovered / analytic / surrogate nodes."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ModelNode:
    model_id: str
    kind: str
    payload: dict[str, Any]
    validity: dict[str, Any] = field(default_factory=dict)
    origin: str = "discovered"


@dataclass
class Coupling:
    source: str
    target: str
    variable: str
    notes: str = ""


class ModelGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, ModelNode] = {}
        self.couplings: list[Coupling] = []

    def add(self, node: ModelNode) -> None:
        self.nodes[node.model_id] = node

    def couple(self, source: str, target: str, variable: str, notes: str = "") -> None:
        if source not in self.nodes or target not in self.nodes:
            raise KeyError("both endpoints must be in the graph")
        self.couplings.append(Coupling(source, target, variable, notes))

    def as_dict(self) -> dict[str, Any]:
        return {
            "nodes": {
                k: {
                    "model_id": n.model_id,
                    "kind": n.kind,
                    "origin": n.origin,
                    "validity": n.validity,
                    "payload": n.payload,
                }
                for k, n in self.nodes.items()
            },
            "couplings": [
                {"source": c.source, "target": c.target, "variable": c.variable, "notes": c.notes}
                for c in self.couplings
            ],
        }
