"""Fixed spatial encoding. With named faces, I lives on the input section."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...types import sha256_payload
from ..environment.causal_graph import CausalWorld
from ..pde.domain import SpatialDomain


def _gaussian(n: int, center: float, sigma: float) -> np.ndarray:
    x = np.arange(n, dtype=np.float64)
    d = np.minimum(np.abs(x - center), n - np.abs(x - center))
    return np.exp(-0.5 * (d / sigma) ** 2)


@dataclass
class SensoryMap:
    """Each environmental variable owns a bump.

    Legacy 1-D maps colocate injection and readout. A ported domain injects
    on the input face (``phi``) and reads the output face (``psi``).
    """

    n: int
    names: list[str]
    sigma: float = 2.2
    amp: float = 1.0
    goal_gain: float = 0.85
    phi: dict[str, np.ndarray] = field(default_factory=dict)
    psi: dict[str, np.ndarray] = field(default_factory=dict)
    shape: tuple[int, ...] | None = None
    domain: SpatialDomain | None = None

    def __post_init__(self) -> None:
        if not self.phi:
            span = self.n / max(1, len(self.names))
            for i, name in enumerate(self.names):
                center = (i + 0.5) * span
                self.phi[name] = self.amp * _gaussian(self.n, center, self.sigma)
            self.psi = dict(self.phi)
            self.shape = (self.n,)
        elif self.shape is None and self.phi:
            self.shape = tuple(int(x) for x in next(iter(self.phi.values())).shape)
        if not self.psi:
            self.psi = dict(self.phi)

    @classmethod
    def from_domain(
        cls,
        domain: SpatialDomain,
        names: list[str],
        *,
        amp: float = 1.0,
        goal_gain: float = 0.85,
        sigma: float | None = None,
    ) -> SensoryMap:
        phi = domain.channel_fields(names, role="input", amp=amp, sigma=sigma)
        psi = domain.channel_fields(names, role="output", amp=amp, sigma=sigma)
        return cls(
            n=int(np.prod(domain.shape)),
            names=list(names),
            amp=amp,
            goal_gain=goal_gain,
            phi=phi,
            psi=psi,
            shape=domain.shape,
            domain=domain,
        )

    def encode(self, world: CausalWorld, *, goal: str | None = None) -> np.ndarray:
        shape = self.shape or (self.n,)
        I = np.zeros(shape, dtype=np.float64)
        for name, val in world.state.items():
            if val and name in self.phi:
                I += self.phi[name]
        if goal and goal in self.phi:
            I += self.goal_gain * self.phi[goal]
        return I

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "shape": list(self.shape or (self.n,)),
            "names": list(self.names),
            "sigma": self.sigma,
            "amp": self.amp,
            "goal_gain": self.goal_gain,
            "ported": bool(self.domain is not None and self.domain.separated),
            "domain": None if self.domain is None else self.domain.as_dict(),
            "digest": sha256_payload(
                {
                    "n": self.n,
                    "names": self.names,
                    "sigma": self.sigma,
                    "amp": self.amp,
                    "shape": list(self.shape or (self.n,)),
                    "ported": bool(self.domain is not None),
                }
            ),
            "note": (
                "mapping is constant for the experiment; no symbolic graph is supplied to the PDE"
            ),
        }
