"""Explicit, serializable candidate models and datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class DiscoveryDataset:
    """Input contract: observations y(t), optional controls u(t), context c."""

    timestamps: np.ndarray
    observations: dict[str, np.ndarray]
    controls: dict[str, np.ndarray] = field(default_factory=dict)
    spatial_coordinates: np.ndarray | None = None
    dx: float | None = None
    dt: float = 0.01
    kind: str = "ode"
    known_variables: tuple[str, ...] = ()
    unknown_variables: tuple[str, ...] = ()
    units: dict[str, str] = field(default_factory=dict)
    geometry: str = "none"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_times(self) -> int:
        return int(self.timestamps.shape[0])

    def state_names(self) -> list[str]:
        return list(self.observations)


@dataclass
class Equation:
    state: str
    terms: dict[str, float]
    latex: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "rhs": [
                {"term": name, "coefficient": float(coef)}
                for name, coef in self.terms.items()
            ],
            "latex": self.latex,
        }


@dataclass
class CandidateModel:
    states: list[str]
    equations: list[Equation]
    kind: str
    backend: str
    metrics: dict[str, float] = field(default_factory=dict)
    score: float = float("inf")
    status: str = "PROPOSED"
    assumptions: list[str] = field(default_factory=list)
    validity: dict[str, Any] = field(default_factory=dict)
    extras: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "states": list(self.states),
            "equations": [eq.as_dict() for eq in self.equations],
            "kind": self.kind,
            "backend": self.backend,
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "score": float(self.score),
            "status": self.status,
            "assumptions": list(self.assumptions),
            "validity": dict(self.validity),
            "physical_validation": False,
        }


def equation_latex(state: str, terms: dict[str, float]) -> str:
    if not terms:
        return f"\\mathrm{{d}}{state}/\\mathrm{{d}}t = 0"
    parts = []
    for name, coef in terms.items():
        pretty = (
            name.replace("laplacian(", "\\nabla^{2}")
            .replace(")", "")
            .replace("u_x", "\\partial_x u")
            .replace("u_xxxx", "\\partial_x^{4}u")
            .replace("^2", "^{2}")
            .replace("^3", "^{3}")
            .replace("*", " ")
        )
        parts.append(f"{coef:+.4g}\\,{pretty}")
    body = " ".join(parts).replace("+-", "- ")
    if body.startswith("+"):
        body = body[1:]
    return f"\\mathrm{{d}}{state}/\\mathrm{{d}}t = {body}"
