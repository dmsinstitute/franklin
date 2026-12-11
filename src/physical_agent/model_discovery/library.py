"""Design matrices: map a dataset + term grammar onto Θ and ∂t targets."""

from __future__ import annotations

import numpy as np

from physical_agent.model_discovery.types import DiscoveryDataset


def laplacian_1d(u: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(u, -1, axis=-1) + np.roll(u, 1, axis=-1) - 2.0 * u) / (float(dx) ** 2)


def deriv_x(u: np.ndarray, dx: float) -> np.ndarray:
    return (np.roll(u, -1, axis=-1) - np.roll(u, 1, axis=-1)) / (2.0 * float(dx))


def gaussian_kernel_1d(nx: int, sigma: float, dx: float = 1.0) -> np.ndarray:
    """Periodic Gaussian, normalized. Estimated smear / nonlocal kernel, not tissue."""
    k = (np.arange(int(nx)) - int(nx) // 2).astype(float)
    ker = np.exp(-0.5 * (k * float(dx) / max(float(sigma), 1e-9)) ** 2)
    total = float(ker.sum())
    return ker / total if total else ker


def periodic_convolve(u: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Circular convolution along the last axis."""
    ker = np.asarray(kernel, dtype=float).reshape(-1)
    arr = np.asarray(u, dtype=float)
    spec = np.fft.fft(np.fft.ifftshift(ker), n=arr.shape[-1])
    return np.fft.ifft(np.fft.fft(arr, axis=-1) * spec).real


def _hann(n: int) -> np.ndarray:
    return np.hann(int(n)) if hasattr(np, "hann") else np.hanning(int(n))


def _control_frames(ds: DiscoveryDataset, name: str, t_idx: np.ndarray, nx: int) -> np.ndarray:
    c = np.asarray(ds.controls[name], dtype=float)
    if c.ndim == 1:
        return np.broadcast_to(c[t_idx, None], (int(t_idx.size), int(nx))).copy()
    return np.asarray(c[t_idx], dtype=float)


def _power(vec: np.ndarray, exp: int) -> np.ndarray:
    out = np.ones_like(vec)
    for _ in range(int(exp)):
        out = out * vec
    return out


def _monomial(obs: dict[str, np.ndarray], term: str) -> np.ndarray:
    if term == "1":
        ref = next(iter(obs.values()))
        return np.ones_like(ref, dtype=float)
    if term.startswith("sin(") and term.endswith(")"):
        return np.sin(_monomial(obs, term[4:-1]))
    if term.startswith("cos(") and term.endswith(")"):
        return np.cos(_monomial(obs, term[4:-1]))
    if term.startswith("laplacian(") and term.endswith(")"):
        raise KeyError(term)
    if term.endswith("_x") or "*laplacian" in term:
        raise KeyError(term)
    parts = term.split("*")
    ref = next(iter(obs.values()))
    out = np.ones_like(ref, dtype=float)
    for part in parts:
        if "^" in part:
            name, exp_s = part.split("^", 1)
            out = out * _power(obs[name], int(exp_s))
        else:
            out = out * obs[part]
    return out


def ode_design(
    ds: DiscoveryDataset,
    term_names: list[str],
    *,
    train: slice,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    """Rows = times in train (except last). One target column per state."""
    names = list(ds.state_names())
    t_idx = np.arange(ds.n_times)[train]
    if t_idx.size < 3:
        raise ValueError("train split too short")
    t_idx = t_idx[:-1]
    obs_t = {k: np.asarray(v, dtype=float)[t_idx] for k, v in ds.observations.items()}
    for cname, carr in ds.controls.items():
        c = np.asarray(carr, dtype=float)
        obs_t[cname] = c[t_idx] if c.ndim == 1 else np.asarray(c[t_idx], dtype=float)
    cols = []
    used = []
    for name in term_names:
        try:
            cols.append(_monomial(obs_t, name).reshape(-1))
            used.append(name)
        except KeyError:
            continue
    theta = np.stack(cols, axis=1) if cols else np.zeros((len(t_idx), 0))
    targets = {}
    for k, v in ds.observations.items():
        v = np.asarray(v, dtype=float)
        targets[k] = (v[t_idx + 1] - v[t_idx]) / ds.dt
    return theta, targets, used


def pde_design(
    ds: DiscoveryDataset,
    term_names: list[str],
    *,
    train: slice,
    field: str = "u",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    u = np.asarray(ds.observations[field], dtype=float)
    dx = float(ds.dx or 1.0)
    t_idx = np.arange(ds.n_times)[train]
    t_idx = t_idx[:-1]
    frames = u[t_idx]
    lap = laplacian_1d(frames, dx)
    ux = deriv_x(frames, dx)
    table: dict[str, np.ndarray] = {
        "1": np.ones_like(frames),
        field: frames,
        f"{field}^2": frames**2,
        f"{field}^3": frames**3,
        f"laplacian({field})": lap,
        f"{field}_x": ux,
        f"{field}*{field}_x": frames * ux,
        f"{field}*laplacian({field})": frames * lap,
    }
    nx = int(frames.shape[1])
    for cname in ds.controls:
        table[cname] = _control_frames(ds, cname, t_idx, nx)
    cols = []
    used = []
    for name in term_names:
        if name not in table:
            continue
        cols.append(table[name].reshape(-1))
        used.append(name)
    theta = np.stack(cols, axis=1)
    du = ((u[t_idx + 1] - u[t_idx]) / ds.dt).reshape(-1)
    return theta, du, used


def weak_ode_design(
    ds: DiscoveryDataset,
    term_names: list[str],
    *,
    train: slice,
    n_windows: int = 12,
) -> tuple[np.ndarray, dict[str, np.ndarray], list[str]]:
    """Weak-SINDy: integrate against Hanning test functions that vanish at edges.

    Avoids differentiating noisy states: ∫ φ ẋ dt = −∫ φ̇ x dt.
    """
    theta, _strong_targets, used = ode_design(ds, term_names, train=train)
    t_idx = np.arange(ds.n_times)[train]
    t_idx = t_idx[:-1]
    n = int(t_idx.size)
    n_windows = max(4, min(int(n_windows), n // 4))
    width = max(8, n // n_windows)
    rows_theta: list[np.ndarray] = []
    targets: dict[str, list[float]] = {k: [] for k in ds.state_names()}
    dt = float(ds.dt)
    for start in np.linspace(0, n - width, n_windows, dtype=int):
        sl = slice(int(start), int(start) + width)
        phi = _hann(width)
        dphi = np.gradient(phi, dt)
        rows_theta.append(np.sum(theta[sl] * phi[:, None], axis=0) * dt)
        for k, series in ds.observations.items():
            x = np.asarray(series, dtype=float)[t_idx][sl]
            targets[k].append(float(-np.sum(x * dphi) * dt))
    theta_w = np.stack(rows_theta, axis=0)
    y = {k: np.asarray(v, dtype=float) for k, v in targets.items()}
    return theta_w, y, used


def weak_pde_design(
    ds: DiscoveryDataset,
    term_names: list[str],
    *,
    train: slice,
    field: str = "u",
    n_modes: int = 6,
    n_windows: int = 8,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Weak SINDy for 1D PDEs (Messenger & Bortz): never form u_x or u_xx.

    Spatial: move derivatives onto smooth test functions φ_k = sin(κx)
    by integration by parts on a periodic grid (length n_x Δx).
    Temporal: integrate against Hanning windows ψ that vanish at the
    window edges, so ⟨u_t, φψ⟩ = −⟨u, φ ψ̇⟩. Time derivatives of the
    data are not computed.

    Product term u ∇²u is not a pure IBP monomial and is dropped.
    Rollout of a fitted model is still strong-form Euler.
    """
    u = np.asarray(ds.observations[field], dtype=float)
    dx = float(ds.dx or 1.0)
    dt = float(ds.dt)
    t_idx = np.arange(ds.n_times)[train]
    if t_idx.size < 12:
        raise ValueError("need more time samples for weak PDE")
    frames = u[t_idx]
    nx = int(frames.shape[1])
    n = int(frames.shape[0])
    length = dx * nx
    x = np.arange(nx, dtype=float) * dx
    n_modes = min(int(n_modes), max(2, nx // 4))
    n_windows = max(4, min(int(n_windows), max(4, n // 4)))
    width = max(8, n // n_windows)
    skip = {f"{field}*laplacian({field})"}
    used = [name for name in term_names if name not in skip]
    for cname in ds.controls:
        if cname not in used:
            used.append(cname)
    ctrl = {name: _control_frames(ds, name, t_idx, nx) for name in ds.controls}
    rows_theta: list[list[float]] = []
    rows_y: list[float] = []
    starts = np.linspace(0, n - width, n_windows, dtype=int)
    for k in range(1, n_modes + 1):
        kappa = 2.0 * np.pi * k / length
        phi = np.sin(kappa * x)
        phi_x = kappa * np.cos(kappa * x)
        phi_xx = -(kappa**2) * phi
        for start in starts:
            sl = slice(int(start), int(start) + width)
            psi = _hann(width)
            dpsi = np.gradient(psi, dt)
            u_w = frames[sl]
            proj_u = (u_w * phi[None, :]).sum(axis=1) * dx
            rows_y.append(float(-np.sum(proj_u * dpsi) * dt))
            cols: list[float] = []
            for name in used:
                if name == "1":
                    spatial = float(np.sum(phi) * dx)
                    cols.append(spatial * float(np.sum(psi) * dt))
                elif name == field:
                    spatial_t = (u_w * phi[None, :]).sum(axis=1) * dx
                    cols.append(float(np.sum(spatial_t * psi) * dt))
                elif name == f"{field}^2":
                    spatial_t = ((u_w**2) * phi[None, :]).sum(axis=1) * dx
                    cols.append(float(np.sum(spatial_t * psi) * dt))
                elif name == f"{field}^3":
                    spatial_t = ((u_w**3) * phi[None, :]).sum(axis=1) * dx
                    cols.append(float(np.sum(spatial_t * psi) * dt))
                elif name == f"laplacian({field})":
                    spatial_t = (u_w * phi_xx[None, :]).sum(axis=1) * dx
                    cols.append(float(np.sum(spatial_t * psi) * dt))
                elif name == f"{field}_x":
                    spatial_t = (-u_w * phi_x[None, :]).sum(axis=1) * dx
                    cols.append(float(np.sum(spatial_t * psi) * dt))
                elif name == f"{field}*{field}_x":
                    spatial_t = (-0.5 * (u_w**2) * phi_x[None, :]).sum(axis=1) * dx
                    cols.append(float(np.sum(spatial_t * psi) * dt))
                elif name in ctrl:
                    c_w = ctrl[name][sl]
                    spatial_t = (c_w * phi[None, :]).sum(axis=1) * dx
                    cols.append(float(np.sum(spatial_t * psi) * dt))
                else:
                    cols.append(0.0)
            rows_theta.append(cols)
    return np.asarray(rows_theta, dtype=float), np.asarray(rows_y, dtype=float), used


def evaluate_terms(
    values: dict[str, np.ndarray],
    terms: dict[str, float],
    *,
    dx: float | None = None,
    field: str | None = None,
) -> np.ndarray:
    """Evaluate a sparse RHS on current state snapshots."""
    if dx is not None:
        field = field or next(iter(values))
        frames = np.asarray(values[field], dtype=float)
        lap = laplacian_1d(frames, float(dx))
        ux = deriv_x(frames, float(dx))
        table = {
            "1": np.ones_like(frames),
            field: frames,
            f"{field}^2": frames**2,
            f"{field}^3": frames**3,
            f"laplacian({field})": lap,
            f"{field}_x": ux,
            f"{field}*{field}_x": frames * ux,
            f"{field}*laplacian({field})": frames * lap,
        }
        for name, raw in values.items():
            if name in table:
                continue
            arr = np.asarray(raw, dtype=float)
            if arr.shape != frames.shape:
                arr = np.broadcast_to(arr, frames.shape)
            table[name] = arr
        acc = np.zeros_like(frames)
        for name, coef in terms.items():
            if name not in table:
                raise KeyError(name)
            acc = acc + float(coef) * table[name]
        return acc
    acc = None
    for name, coef in terms.items():
        col = _monomial(values, name)
        piece = float(coef) * col
        acc = piece if acc is None else acc + piece
    if acc is None:
        ref = next(iter(values.values()))
        return np.zeros_like(ref)
    return acc
