"""Interchangeable PDE families.

The learning benchmark uses ``fast_slow_hebbian``: a fast field u, an
eligibility trace e, and a slow nonlocal kernel m(x,y). Action selection
is not a trainable readout — it is a documented spatial threshold on u.

Navier–Stokes and unstructured 3-D stay missing. Equation-structure search
is incomplete.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ...types import FieldEnvError
from .boundaries import Boundary, laplacian_of
from .fields import FieldState
from .symbolic import SymbolicFamily

FAMILY_NAMES = (
    "reaction_diffusion",
    "excitable_amari",
    "fast_slow_hebbian",
    "nonlinear_wave",
)

_MISSING = {
    "navier_stokes": "missing — fluid-like PDEs are not the initial implementation",
    "3d_unstructured": "missing — the cube is a Cartesian grid with named faces, not CAD",
    "equation_structure_search": "incomplete — parameter grid exists; structure search does not",
}


def missing_families() -> dict[str, str]:
    return dict(_MISSING)


@dataclass
class ReactionDiffusion:
    """∂t u = Du ∇²u + u - u³ - v + I;  ∂t v = Dv ∇²v + ε(u - a - b v)."""

    Du: float = 1.0
    Dv: float = 0.5
    eps: float = 0.08
    a: float = 0.1
    b: float = 0.5
    dx: float = 1.0
    bc: Boundary = "periodic"

    def name(self) -> str:
        return "reaction_diffusion"

    def parameters(self) -> dict[str, Any]:
        return {
            "Du": self.Du, "Dv": self.Dv, "eps": self.eps,
            "a": self.a, "b": self.b, "dx": self.dx, "bc": self.bc,
        }


@dataclass
class ExcitableAmari:
    """τ ∂t u = -u + W0*u + I. W0 is a fixed local Mexican-hat stencil."""

    tau: float = 1.0
    ae: float = 1.0
    ai: float = 0.8
    dx: float = 1.0
    bc: Boundary = "periodic"

    def name(self) -> str:
        return "excitable_amari"

    def parameters(self) -> dict[str, Any]:
        return {"tau": self.tau, "ae": self.ae, "ai": self.ai, "dx": self.dx, "bc": self.bc}


@dataclass
class FastSlowHebbian:
    """Fast u, eligibility e, slow kernel m.

    τ ∂t u = -u + D ∇²u + tanh(α m u + β mᵀ u + I)
    τe ∂t e = -e + u  (+ optional action boost from the interface)
    ∂t m = ε (u ⊗ e) - λ m   when plastic

    Forward term α m u predicts effects from causes. Backward term β mᵀ u
    lets a goal bump activate associated causes. That is still a PDE, not
    a trained policy network.
    """

    tau: float = 1.0
    tau_e: float = 5.0
    D: float = 0.12
    eps: float = 0.12
    lam: float = 0.004
    alpha: float = 0.9
    beta: float = 1.4
    w_clip: float = 2.5
    dx: float = 1.0
    bc: Boundary = "periodic"

    def name(self) -> str:
        return "fast_slow_hebbian"

    def parameters(self) -> dict[str, Any]:
        return {
            "tau": self.tau, "tau_e": self.tau_e, "D": self.D,
            "eps": self.eps, "lam": self.lam, "alpha": self.alpha,
            "beta": self.beta, "w_clip": self.w_clip, "dx": self.dx, "bc": self.bc,
        }


@dataclass
class NonlinearWave:
    """∂tt u = c² ∇²u - γ ∂t u + F(u) + I, first-order form (u, v=∂t u)."""

    c: float = 1.0
    gamma: float = 0.15
    dx: float = 1.0
    bc: Boundary = "periodic"

    def name(self) -> str:
        return "nonlinear_wave"

    def parameters(self) -> dict[str, Any]:
        return {"c": self.c, "gamma": self.gamma, "dx": self.dx, "bc": self.bc}


def make_family(name: str, **patch: Any):
    key = str(name or "fast_slow_hebbian").strip().lower()
    if key in {"navier_stokes", "fluid", "ns"}:
        raise FieldEnvError(
            "navier_stokes_missing",
            _MISSING["navier_stokes"],
            recovery=["use reaction_diffusion or fast_slow_hebbian"],
        )
    if key == "reaction_diffusion":
        return ReactionDiffusion(**{k: v for k, v in patch.items() if k in ReactionDiffusion.__dataclass_fields__})
    if key in {"excitable_amari", "amari", "excitable"}:
        return ExcitableAmari(**{k: v for k, v in patch.items() if k in ExcitableAmari.__dataclass_fields__})
    if key in {"nonlinear_wave", "wave"}:
        return NonlinearWave(**{k: v for k, v in patch.items() if k in NonlinearWave.__dataclass_fields__})
    if key in {"fast_slow_hebbian", "fast_slow", "hebbian"}:
        return FastSlowHebbian(**{k: v for k, v in patch.items() if k in FastSlowHebbian.__dataclass_fields__})
    raise FieldEnvError(
        "unknown_pde_family",
        f"unknown PDE family {name!r}",
        recovery=[f"one of {list(FAMILY_NAMES)}", "or pass a pde system / LaTeX"],
    )


def rhs(
    state: FieldState,
    I: np.ndarray,
    family,
    *,
    action_boost: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Return (du, de, dm, dv)."""

    I = np.asarray(I, dtype=np.float64)
    if I.shape != state.u.shape:
        raise FieldEnvError(
            "drive_shape",
            f"I shape {I.shape} != u shape {state.u.shape}",
        )
    if isinstance(family, ReactionDiffusion):
        return _rd_rhs(state, I, family)
    if isinstance(family, ExcitableAmari):
        return _amari_rhs(state, I, family, action_boost=action_boost)
    if isinstance(family, NonlinearWave):
        return _wave_rhs(state, I, family)
    if isinstance(family, FastSlowHebbian):
        return _hebbian_rhs(state, I, family, action_boost=action_boost)
    if isinstance(family, SymbolicFamily):
        return family.rhs(state, I, action_boost=action_boost)
    raise FieldEnvError("unknown_pde_family", f"no rhs for {type(family).__name__}")


def _rd_rhs(state: FieldState, I: np.ndarray, fam: ReactionDiffusion):
    u = state.u
    v = state.v if state.v is not None else np.zeros_like(u)
    lu = laplacian_of(u, fam)
    lv = laplacian_of(v, fam)
    du = fam.Du * lu + u - u ** 3 - v + I
    dv = fam.Dv * lv + fam.eps * (u - fam.a - fam.b * v)
    return du, np.zeros_like(u), np.zeros_like(state.m), dv


def _amari_rhs(state: FieldState, I: np.ndarray, fam: ExcitableAmari, *, action_boost):
    u = state.u
    if u.ndim != 1:
        # local stencil on 2-D: excitatory minus inhibitory laplacian mix
        lu = laplacian_of(u, fam)
        rec = fam.ae * np.tanh(u) - fam.ai * lu
    else:
        rec = fam.ae * (np.roll(np.tanh(u), 1) + np.roll(np.tanh(u), -1))
        rec -= fam.ai * (np.roll(np.tanh(u), 2) + np.roll(np.tanh(u), -2))
    du = (-u + rec + I) / fam.tau
    de = (-state.e + u)
    if action_boost is not None:
        de = de + action_boost
    return du, de, np.zeros_like(state.m), None


def _wave_rhs(state: FieldState, I: np.ndarray, fam: NonlinearWave):
    u = state.u
    vel = state.v if state.v is not None else np.zeros_like(u)
    lu = laplacian_of(u, fam)
    dvel = (fam.c ** 2) * lu - fam.gamma * vel - 0.15 * u ** 3 + I
    return vel, np.zeros_like(u), np.zeros_like(state.m), dvel


def _hebbian_rhs(state: FieldState, I: np.ndarray, fam: FastSlowHebbian, *, action_boost):
    u = state.u
    e = state.e
    lu = laplacian_of(u, fam)
    if u.ndim == 1 and state.m.ndim == 2 and state.m.shape == (u.size, u.size):
        fwd = state.m @ u
        back = state.m.T @ u
        drive = fam.alpha * fwd + fam.beta * back + I
        du = (-u + fam.D * lu + np.tanh(drive)) / fam.tau
        de = (-e + u) / fam.tau_e
        if action_boost is not None:
            de = de + action_boost
        if state.plastic:
            dm = fam.eps * np.outer(u, e) - fam.lam * state.m
        else:
            dm = np.zeros_like(state.m)
        return du, de, dm, None
    # 2-D / cube: local slow memory, not a dense kernel
    drive = I + fam.alpha * state.m * u
    du = (-u + fam.D * lu + np.tanh(drive)) / fam.tau
    de = (-e + u) / fam.tau_e
    if action_boost is not None:
        de = de + action_boost
    if state.plastic:
        dm = fam.eps * u * e - fam.lam * state.m
    else:
        dm = np.zeros_like(state.m)
    return du, de, dm, None
