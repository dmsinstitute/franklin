"""Fast field u, eligibility e, and slow memory kernel m."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ...types import sha256_payload


@dataclass
class FieldState:
    """PDE state. ``m`` is the slow coupling kernel on Ω×Ω for 1-D ``u``.

    2-D runs use a same-shape local memory field instead of a 4-D kernel.
    """

    u: np.ndarray
    e: np.ndarray
    m: np.ndarray
    v: np.ndarray | None = None
    family: str = "fast_slow_hebbian"
    t: float = 0.0
    steps: int = 0
    plastic: bool = True
    notes: list[str] = field(default_factory=list)
    extra: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def ndim(self) -> int:
        return int(self.u.ndim)

    def copy(self) -> FieldState:
        return FieldState(
            u=np.array(self.u, copy=True),
            e=np.array(self.e, copy=True),
            m=np.array(self.m, copy=True),
            v=None if self.v is None else np.array(self.v, copy=True),
            family=self.family,
            t=self.t,
            steps=self.steps,
            plastic=self.plastic,
            notes=list(self.notes),
            extra={k: np.array(arr, copy=True) for k, arr in self.extra.items()},
        )

    def digest(self) -> str:
        return sha256_payload(
            {
                "family": self.family,
                "t": round(self.t, 6),
                "steps": self.steps,
                "plastic": self.plastic,
                "u": [round(float(x), 6) for x in np.asarray(self.u).ravel()[:128]],
                "m_fro": round(float(np.linalg.norm(self.m)), 6),
            }
        )

    def as_dict(self) -> dict[str, Any]:
        u = np.asarray(self.u)
        preview = u
        if u.ndim == 2:
            # 16×16 preview for the UI heatmap
            step0 = max(1, u.shape[0] // 16)
            step1 = max(1, u.shape[1] // 16)
            preview = u[::step0, ::step1]
        elif u.ndim == 3:
            mid = u[u.shape[0] // 2]
            step0 = max(1, mid.shape[0] // 16)
            step1 = max(1, mid.shape[1] // 16)
            preview = mid[::step0, ::step1]
        return {
            "family": self.family,
            "ndim": self.ndim,
            "shape": list(u.shape),
            "t": self.t,
            "steps": self.steps,
            "plastic": self.plastic,
            "u": [float(x) for x in np.asarray(preview).ravel()[:256]],
            "u_mean": float(u.mean()),
            "u_std": float(u.std()),
            "u_max": float(np.max(np.abs(u))),
            "m_fro": float(np.linalg.norm(self.m)),
            "finite": bool(np.isfinite(u).all() and np.isfinite(self.m).all()),
            "digest": self.digest(),
            "extra_fields": sorted(self.extra),
            "physical_validation": False,
        }


def zeros_1d(n: int, *, family: str = "fast_slow_hebbian") -> FieldState:
    u = np.zeros(n, dtype=np.float64)
    return FieldState(
        u=u,
        e=np.zeros(n, dtype=np.float64),
        m=np.zeros((n, n), dtype=np.float64),
        v=np.zeros(n, dtype=np.float64),
        family=family,
    )


def zeros_2d(ny: int, nx: int, *, family: str = "reaction_diffusion") -> FieldState:
    u = np.zeros((ny, nx), dtype=np.float64)
    return FieldState(
        u=u,
        e=np.zeros_like(u),
        m=np.zeros_like(u),
        v=np.zeros_like(u),
        family=family,
    )


def zeros_3d(nz: int, ny: int, nx: int, *, family: str = "reaction_diffusion") -> FieldState:
    """Cube grid. ``m`` is local (same shape), not a 6-D kernel."""

    u = np.zeros((nz, ny, nx), dtype=np.float64)
    return FieldState(
        u=u,
        e=np.zeros_like(u),
        m=np.zeros_like(u),
        v=np.zeros_like(u),
        family=family,
    )
