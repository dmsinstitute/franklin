"""Deterministic Euler integrator. Seeds live on the caller, not here."""

from __future__ import annotations

from typing import Any

import numpy as np

from .equations import FastSlowHebbian, make_family, rhs
from .fields import FieldState, zeros_1d, zeros_2d, zeros_3d
from .domain import SpatialDomain, parse_domain
from .symbolic import SymbolicFamily, compile_symbolic_pde

_J_PER_FLOP = 2.0e-11


def estimated_step_joules(state: FieldState) -> float:
    n = int(state.u.size)
    flops = 12.0 * n
    if state.m.ndim == 2 and state.m.shape[0] == n:
        flops += 4.0 * n * n
    return float(flops * _J_PER_FLOP)


def step_euler(
    state: FieldState,
    I: np.ndarray,
    family,
    *,
    dt: float = 0.25,
    action_boost: np.ndarray | None = None,
) -> FieldState:
    du, de, dm, dv = rhs(state, I, family, action_boost=action_boost)
    nxt = state.copy()
    nxt.u = np.clip(state.u + dt * du, -4.0, 4.0)
    nxt.e = np.clip(state.e + dt * de, -4.0, 4.0)
    nxt.m = state.m + dt * dm
    clip = getattr(family, "w_clip", None)
    if clip is not None and (isinstance(family, FastSlowHebbian) or isinstance(family, SymbolicFamily)):
        nxt.m = np.clip(nxt.m, -float(clip), float(clip))
    if dv is not None:
        base_v = state.v if state.v is not None else np.zeros_like(state.u)
        nxt.v = np.clip(base_v + dt * dv, -8.0, 8.0)
    if isinstance(family, SymbolicFamily) and family.d_extra:
        extra = dict(state.extra)
        for key, d_arr in family.d_extra.items():
            prev = extra.get(key, np.zeros_like(state.u))
            extra[key] = np.clip(prev + dt * d_arr, -8.0, 8.0)
        nxt.extra = extra
    nxt.t = state.t + dt
    nxt.steps = state.steps + 1
    nxt.family = state.family
    nxt.plastic = state.plastic
    nxt.notes = list(state.notes)
    return nxt


def integrate(
    state: FieldState,
    I: np.ndarray,
    family,
    *,
    n_steps: int,
    dt: float = 0.25,
    action_boost: np.ndarray | None = None,
) -> FieldState:
    cur = state
    for _ in range(max(0, int(n_steps))):
        cur = step_euler(cur, I, family, dt=dt, action_boost=action_boost)
        action_boost = None
    return cur


def _attach_extra(state: FieldState, family) -> FieldState:
    if isinstance(family, SymbolicFamily):
        state.extra = {name: np.zeros_like(state.u) for name in family.extra_names}
    return state


def _has_equations(pde: dict[str, Any] | None) -> bool:
    if not pde:
        return False
    return bool(
        pde.get("system")
        or pde.get("source")
        or pde.get("latex")
        or pde.get("du")
        or pde.get("equations")
        or pde.get("preset")
    )


def init_state(
    *,
    ndim: int = 1,
    n: int = 32,
    ny: int = 24,
    nx: int = 24,
    family: str | Any = "fast_slow_hebbian",
    pde: dict[str, Any] | None = None,
    domain: SpatialDomain | None = None,
    seed: int = 0,
    noise: float = 0.02,
) -> tuple[FieldState, Any]:
    from ...types import FieldEnvError

    dom = domain if domain is not None else parse_domain(pde)
    if pde is not None and _has_equations(pde):
        fam = compile_symbolic_pde(pde)
    elif not isinstance(family, str):
        fam = family
    else:
        key = (pde or {}).get("family") if pde else None
        fam = make_family(str(key or family))
    if dom is not None:
        if hasattr(fam, "domain"):
            fam.domain = dom
        if hasattr(fam, "dx"):
            fam.dx = float(dom.dx)
        fam.spacing = dom.spacing
        if hasattr(fam, "bc"):
            fam.bc = dom.bc  # type: ignore[attr-defined]
    rng = np.random.default_rng(int(seed))
    if dom is not None:
        if dom.ndim == 3:
            nz, ny_, nx_ = (int(x) for x in dom.shape)
            st = zeros_3d(nz, ny_, nx_, family=fam.name())
        elif dom.ndim == 2:
            ny_, nx_ = (int(x) for x in dom.shape)
            st = zeros_2d(ny_, nx_, family=fam.name())
        else:
            st = zeros_1d(int(dom.shape[0]), family=fam.name())
        st.u = noise * rng.standard_normal(st.u.shape)
        if st.v is not None:
            st.v = noise * rng.standard_normal(st.u.shape)
        return _attach_extra(st, fam), fam
    ndim = int(pde.get("ndim") or ndim) if pde else int(ndim)
    n = int((pde or {}).get("n") or n)
    if ndim >= 3:
        raise FieldEnvError(
            "pde_3d_missing",
            "a 3-D volume needs named faces (domain=cube, input_face, output_face)",
            recovery=["domain=cube", "input_face=xmin", "output_face=xmax"],
        )
    if ndim == 2:
        st = zeros_2d(int(ny), int(nx), family=fam.name())
        st.u = noise * rng.standard_normal(st.u.shape)
        st.v = noise * rng.standard_normal(st.u.shape)
        return _attach_extra(st, fam), fam
    st = zeros_1d(int(n), family=fam.name())
    st.u = noise * rng.standard_normal(st.u.shape)
    return _attach_extra(st, fam), fam
