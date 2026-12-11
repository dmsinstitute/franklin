"""Fixed deterministic readout. Not trainable.

a_i(t) = 1[ ∫_{Ω_i} u(x,t) dx > τ ]. At most one intervention per tick;
WAIT if none exceed threshold. Allowed names are the exogenous / non-goal
variables unless the caller overrides.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .sensory_mapping import SensoryMap


@dataclass
class ActionMap:
    names: list[str]
    allowed: list[str]
    threshold: float = 2.2
    last: str = "WAIT"
    note: str = (
        "fixed spatial integral on the output face; no learned readout weights"
    )
    scores: dict[str, float] = field(default_factory=dict)

    def read(self, u: np.ndarray, sensory: SensoryMap) -> str:
        scores: dict[str, float] = {}
        kernels = sensory.psi or sensory.phi
        for name in self.allowed:
            bump = kernels.get(name)
            if bump is None:
                continue
            scores[name] = float(np.sum(np.asarray(u) * bump))
        self.scores = scores
        if not scores:
            self.last = "WAIT"
            return self.last
        best = max(scores, key=scores.get)
        if scores[best] > self.threshold:
            self.last = f"INTERVENE {best}"
        else:
            self.last = "WAIT"
        return self.last

    def as_dict(self) -> dict[str, Any]:
        return {
            "allowed": list(self.allowed),
            "threshold": self.threshold,
            "last": self.last,
            "scores": dict(self.scores),
            "trainable": False,
            "note": self.note,
            "samples": "output face (psi) when the domain is ported, else colocated bumps",
        }
