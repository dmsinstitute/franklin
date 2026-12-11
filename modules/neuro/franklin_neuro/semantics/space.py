"""Declared semantic space. Hypothetical activations are not facts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class SemanticFault(Exception):
    def __init__(self, code: str, detail: str, recovery: str = "") -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.recovery = recovery

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "code": self.code,
            "detail": self.detail,
            "recovery": self.recovery,
            "physical_validation": False,
            "not_thought_decoding": True,
        }


@dataclass
class SemanticSpace:
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)
    mapping: list[dict[str, str]] = field(default_factory=list)
    activation: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @classmethod
    def from_spec(cls, spec: dict[str, Any], mapping: list[dict[str, str]]) -> SemanticSpace:
        return cls(
            nodes=list(spec.get("nodes") or []),
            edges=list(spec.get("edges") or []),
            mapping=list(mapping),
            activation={n["id"]: 0.0 for n in spec.get("nodes") or [] if "id" in n},
            notes=["declared world-model graph; activation is hypothetical, not fact"],
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "nodes": self.nodes,
            "edges": self.edges,
            "mapping": self.mapping,
            "activation": self.activation,
            "notes": self.notes,
            "truth": "hypothetical",
        }


def project_linear(
    space: SemanticSpace,
    region_means: dict[str, float],
    mapping: list[dict[str, str]],
) -> SemanticSpace:
    acc: dict[str, list[float]] = {n["id"]: [] for n in space.nodes if "id" in n}
    for row in mapping:
        region = row.get("region")
        concept = row.get("concept")
        if concept in acc and region in region_means:
            acc[concept].append(float(region_means[region]))
    activation = {
        cid: float(sum(vals) / len(vals)) if vals else 0.0 for cid, vals in acc.items()
    }
    return SemanticSpace(
        nodes=space.nodes,
        edges=space.edges,
        mapping=list(mapping),
        activation=activation,
        notes=space.notes + ["linear readout through a declared map — not decoded thought"],
    )
