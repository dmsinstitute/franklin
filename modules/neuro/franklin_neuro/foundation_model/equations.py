"""Sparse polynomial discovery for Experiment 0.

Strong-form sequential-threshold least squares on an explicit library.
Spatial coefficients are low-order polynomials of the shared law, not
a different equation per voxel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from franklin_neuro.ladder.fields3d import cube_laplacian

from franklin_neuro.foundation_model.data import BrainDataset, coefficient_maps

U_LIBRARY: tuple[str, ...] = (
    "1",
    "u",
    "y*u",
    "u^2",
    "u^3",
    "W",
    "W*u",
    "laplacian(u)",
    "x*laplacian(u)",
    "laplacian(W)",
    "I",
)

W_LIBRARY: tuple[str, ...] = (
    "u",
    "u^2",
    "W",
    "W*u",
    "laplacian(u)",
    "laplacian(W)",
)

EXPECTED_U = ("u", "y*u", "u^3", "W*u", "laplacian(u)", "x*laplacian(u)", "I")
EXPECTED_W = ("u^2", "W", "laplacian(W)")
FORBIDDEN_U = ("1", "u^2", "W", "laplacian(W)")


def interior_mask(mask: np.ndarray) -> np.ndarray:
    inner = np.zeros_like(mask, dtype=bool)
    inner[1:-1, 1:-1, 1:-1] = True
    return mask & inner


def sequential_threshold_lstsq(
    theta: np.ndarray,
    y: np.ndarray,
    *,
    threshold: float = 0.035,
    iters: int = 12,
) -> np.ndarray:
    """SINDy-style sequential thresholded least squares. One target column."""

    xi, *_ = np.linalg.lstsq(theta, y, rcond=None)
    xi = np.asarray(xi, dtype=float).reshape(-1)
    for _ in range(int(iters)):
        small = np.abs(xi) < float(threshold)
        if bool(small.all()):
            small[int(np.argmax(np.abs(xi)))] = False
        big = ~small
        xi = np.zeros_like(xi)
        if not bool(big.any()):
            break
        xi[big] = np.linalg.lstsq(theta[:, big], y, rcond=None)[0]
    return xi


def _column(
    name: str,
    u: np.ndarray,
    w: np.ndarray,
    stim: np.ndarray,
    lap_u: np.ndarray,
    lap_w: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    idx: tuple[np.ndarray, ...],
    ku: np.ndarray | None = None,
    region: np.ndarray | None = None,
) -> np.ndarray:
    table = {
        "1": np.ones(u[idx].shape, dtype=float),
        "u": u[idx],
        "y*u": y[idx] * u[idx],
        "u^2": u[idx] ** 2,
        "u^3": u[idx] ** 3,
        "W": w[idx],
        "W*u": w[idx] * u[idx],
        "laplacian(u)": lap_u[idx],
        "x*laplacian(u)": x[idx] * lap_u[idx],
        "laplacian(W)": lap_w[idx],
        "I": stim[idx],
    }
    if ku is not None:
        table["K*u"] = ku[idx]
    if region is not None:
        table["r1*laplacian(u)"] = (region[idx] == 1) * lap_u[idx]
        table["r2*laplacian(u)"] = (region[idx] == 2) * lap_u[idx]
    return table[name]


def design_matrix(
    ds: BrainDataset,
    names: tuple[str, ...],
    *,
    train_end: int,
    hide_w: bool = False,
    kernel: np.ndarray | None = None,
    region: np.ndarray | None = None,
    voxel_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows are interior voxels × train times. Targets are Euler ∂t from the series."""

    inner = interior_mask(ds.mask)
    if voxel_mask is not None:
        inner = inner & np.asarray(voxel_mask, dtype=bool)
    idx = np.where(inner)
    x = ds.spatial_coordinates["x"]
    y = ds.spatial_coordinates["y"]
    last = min(int(train_end), ds.n_times - 1)
    rows_u: list[np.ndarray] = []
    rows_w: list[np.ndarray] = []
    du_list: list[np.ndarray] = []
    dw_list: list[np.ndarray] = []
    used_names = tuple(n for n in names if not (hide_w and n in {"W", "W*u", "laplacian(W)"}))
    for t in range(last):
        u = ds.u[t]
        w = np.zeros_like(u) if hide_w else ds.w[t]
        stim = ds.stimulus[t]
        lap_u = cube_laplacian(u, ds.dx)
        lap_w = cube_laplacian(w, ds.dx)
        ku = None
        if kernel is not None:
            delayed = ds.u[t - 1] if t else u
            from franklin_neuro.foundation_model.kernels import apply_delayed_kernel

            ku = apply_delayed_kernel(delayed, kernel, 1.0)
        cols = [
            _column(name, u, w, stim, lap_u, lap_w, x, y, idx, ku=ku, region=region)
            for name in used_names
        ]
        theta = np.stack(cols, axis=1)
        rows_u.append(theta)
        du_list.append((ds.u[t + 1][idx] - u[idx]) / ds.dt)
        if not hide_w:
            cols_w = [
                _column(name, u, w, stim, lap_u, lap_w, x, y, idx)
                for name in W_LIBRARY
            ]
            rows_w.append(np.stack(cols_w, axis=1))
            dw_list.append((ds.w[t + 1][idx] - w[idx]) / ds.dt)
    theta_u = np.concatenate(rows_u, axis=0)
    y_u = np.concatenate(du_list, axis=0)
    if hide_w:
        return theta_u, y_u, np.zeros((0, 1)), np.zeros(0)
    theta_w = np.concatenate(rows_w, axis=0)
    y_w = np.concatenate(dw_list, axis=0)
    return theta_u, y_u, theta_w, y_w


@dataclass
class DiscoveredEquation:
    field: str
    terms: dict[str, float]
    latex: str
    status: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "equation": [
                {"term": name, "coefficient": float(coef)}
                for name, coef in self.terms.items()
            ],
            "latex": self.latex,
            "scientific_status": self.status,
            "physical_validation": False,
        }


def _latex(field: str, terms: dict[str, float]) -> str:
    if not terms:
        return f"\\partial_t {field} = 0"
    parts = []
    for name, coef in terms.items():
        pretty = (
            name.replace("r2*laplacian(u)", "r_{2}\\nabla^{2}u")
            .replace("r1*laplacian(u)", "r_{1}\\nabla^{2}u")
            .replace("K*u", "(K*u)")
            .replace("x*laplacian(u)", "x\\nabla^{2}u")
            .replace("laplacian(u)", "\\nabla^{2}u")
            .replace("laplacian(W)", "\\nabla^{2}W")
            .replace("W*u", "W u")
            .replace("y*u", "y u")
            .replace("u^2", "u^{2}")
            .replace("u^3", "u^{3}")
        )
        parts.append(f"{coef:+.3f}\\,{pretty}")
    body = " ".join(parts).replace("+-", "- ")
    if body.startswith("+"):
        body = body[1:]
    return f"\\partial_t {field} = {body}"


def fit_equations(
    ds: BrainDataset,
    *,
    train_end: int,
    hide_w: bool = False,
    threshold: float = 0.03,
    w_threshold: float = 0.02,
    kernel: np.ndarray | None = None,
    region: np.ndarray | None = None,
    voxel_mask: np.ndarray | None = None,
    library: tuple[str, ...] | None = None,
) -> tuple[DiscoveredEquation, DiscoveredEquation | None]:
    names = library if library is not None else U_LIBRARY
    if kernel is not None and "K*u" not in names:
        names = names + ("K*u",)
    if region is not None and "r1*laplacian(u)" not in names:
        names = names + ("r1*laplacian(u)", "r2*laplacian(u)")
    theta_u, y_u, theta_w, y_w = design_matrix(
        ds,
        names,
        train_end=train_end,
        hide_w=hide_w,
        kernel=kernel,
        region=region,
        voxel_mask=voxel_mask,
    )
    used_u = tuple(
        n for n in names if not (hide_w and n in {"W", "W*u", "laplacian(W)"})
    )
    xi_u = sequential_threshold_lstsq(theta_u, y_u, threshold=threshold)
    terms_u = {name: float(coef) for name, coef in zip(used_u, xi_u) if abs(coef) >= threshold}
    eq_u = DiscoveredEquation(
        "u",
        terms_u,
        _latex("u", terms_u),
        "SYNTHETICALLY_VALIDATED",
    )
    if hide_w:
        return eq_u, None
    xi_w = sequential_threshold_lstsq(theta_w, y_w, threshold=w_threshold)
    terms_w = {
        name: float(coef)
        for name, coef in zip(W_LIBRARY, xi_w)
        if abs(coef) >= w_threshold
    }
    eq_w = DiscoveredEquation(
        "W",
        terms_w,
        _latex("W", terms_w),
        "SYNTHETICALLY_VALIDATED",
    )
    return eq_u, eq_w


def spatial_coefficient_recovery(
    ds: BrainDataset, eq_u: DiscoveredEquation
) -> dict[str, Any]:
    d_true, a_map, _b = coefficient_maps(ds.u.shape[-1], ds.plant)
    inner = interior_mask(ds.mask)
    x = ds.spatial_coordinates["x"]
    y = ds.spatial_coordinates["y"]
    d_hat = np.zeros_like(d_true)
    a_hat = np.zeros_like(a_map)
    d_hat += eq_u.terms.get("laplacian(u)", 0.0)
    d_hat += eq_u.terms.get("x*laplacian(u)", 0.0) * x
    a_hat += eq_u.terms.get("u", 0.0)
    a_hat += eq_u.terms.get("y*u", 0.0) * y
    d_t = d_true[inner]
    d_h = d_hat[inner]
    a_t = a_map[inner]
    a_h = a_hat[inner]
    def corr(p: np.ndarray, q: np.ndarray) -> float:
        if p.std() < 1e-12 or q.std() < 1e-12:
            return 0.0
        return float(np.corrcoef(p, q)[0, 1])

    return {
        "D_mean_true": float(d_t.mean()),
        "D_mean_hat": float(d_h.mean()),
        "D_corr": corr(d_t, d_h),
        "a_corr": corr(a_t, a_h),
        "b_hat": float(eq_u.terms.get("u^3", 0.0)),
        "b_true": float(-ds.plant.b),
        "c_hat": float(eq_u.terms.get("W*u", 0.0)),
        "c_true": float(ds.plant.c),
        "status": "SYNTHETICALLY_VALIDATED",
    }


def term_set_ok(eq: DiscoveredEquation, expected: tuple[str, ...], forbidden: tuple[str, ...]) -> bool:
    names = set(eq.terms)
    if not set(expected).issubset(names):
        return False
    return names.isdisjoint(forbidden)
