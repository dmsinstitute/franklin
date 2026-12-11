"""Periodic, Dirichlet, and Neumann Laplacians on 1-D, 2-D, and a Cartesian cube."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from ...types import FieldEnvError

Boundary = Literal["periodic", "dirichlet", "neumann"]


def laplacian(
    u: np.ndarray,
    *,
    dx: float | None = None,
    spacing: tuple[float, ...] | None = None,
    bc: Boundary,
) -> np.ndarray:
    """Second-difference Laplacian. Shape (n,), (ny, nx), or (nz, ny, nx).

    ``spacing`` matches the array axes. A single ``dx`` is isotropic.
    """

    if u.ndim not in {1, 2, 3}:
        raise FieldEnvError(
            "pde_nd_missing",
            f"{u.ndim}-D neural-field domains are not implemented",
            recovery=["use a cube (3-D Cartesian)", "square", "interval"],
        )
    if spacing is None:
        if dx is None:
            raise FieldEnvError("pde_lattice_spacing", "laplacian needs dx or spacing")
        steps = (float(dx),) * u.ndim
    else:
        steps = tuple(float(s) for s in spacing)
        if len(steps) != u.ndim:
            raise FieldEnvError(
                "pde_lattice_spacing",
                f"spacing has {len(steps)} axes, field has {u.ndim}",
            )
    out = _second_diff(u, axis=0, dx=steps[0], bc=bc)
    for axis in range(1, u.ndim):
        out = out + _second_diff(u, axis=axis, dx=steps[axis], bc=bc)
    return out


def laplacian_of(u: np.ndarray, fam: Any) -> np.ndarray:
    """∇² using the family's lattice spacing when present."""

    bc: Boundary = getattr(fam, "bc", "dirichlet")
    spacing = getattr(fam, "spacing", None)
    if spacing is not None and len(tuple(spacing)) == u.ndim:
        return laplacian(u, spacing=tuple(float(s) for s in spacing), bc=bc)
    domain = getattr(fam, "domain", None)
    lattice = getattr(domain, "lattice", None) if domain is not None else None
    if lattice is not None and len(lattice.axis_spacing) == u.ndim:
        return laplacian(u, spacing=lattice.axis_spacing, bc=bc)
    return laplacian(u, dx=float(getattr(fam, "dx", 1.0)), bc=bc)


def _pad_dirichlet(u: np.ndarray, axis: int) -> np.ndarray:
    n = u.shape[axis]
    sl_lo = [slice(None)] * u.ndim
    sl_hi = [slice(None)] * u.ndim
    sl_lo[axis] = slice(0, 1)
    sl_hi[axis] = slice(n - 1, n)
    left = np.zeros_like(u[tuple(sl_lo)])
    right = np.zeros_like(u[tuple(sl_hi)])
    return np.concatenate([left, u, right], axis=axis)


def _pad_neumann(u: np.ndarray, axis: int) -> np.ndarray:
    n = u.shape[axis]
    sl_lo = [slice(None)] * u.ndim
    sl_hi = [slice(None)] * u.ndim
    sl_lo[axis] = slice(0, 1)
    sl_hi[axis] = slice(n - 1, n)
    return np.concatenate([u[tuple(sl_lo)], u, u[tuple(sl_hi)]], axis=axis)


def _second_diff(u: np.ndarray, *, axis: int, dx: float, bc: Boundary) -> np.ndarray:
    inv = 1.0 / (dx * dx)
    if bc == "periodic":
        return (np.roll(u, 1, axis=axis) - 2.0 * u + np.roll(u, -1, axis=axis)) * inv
    pad = _pad_dirichlet(u, axis) if bc == "dirichlet" else _pad_neumann(u, axis)
    sl_a = [slice(None)] * pad.ndim
    sl_b = [slice(None)] * pad.ndim
    sl_c = [slice(None)] * pad.ndim
    sl_a[axis] = slice(0, -2)
    sl_b[axis] = slice(1, -1)
    sl_c[axis] = slice(2, None)
    return (pad[tuple(sl_a)] - 2.0 * pad[tuple(sl_b)] + pad[tuple(sl_c)]) * inv
