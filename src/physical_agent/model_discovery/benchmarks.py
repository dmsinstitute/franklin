"""Synthetic benchmark plants (Euler, so sparse regression can recover terms)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from physical_agent.model_discovery.dataset import from_grid, from_timeseries
from physical_agent.model_discovery.library import laplacian_1d
from physical_agent.model_discovery.types import DiscoveryDataset


def _euler(rhs: Callable[[np.ndarray], np.ndarray], x0: np.ndarray, n: int, dt: float) -> np.ndarray:
    x = np.asarray(x0, dtype=float).copy()
    hist = [x.copy()]
    for _ in range(int(n) - 1):
        x = x + float(dt) * rhs(x)
        hist.append(x.copy())
    return np.stack(hist, axis=0)


def oscillator(*, n_times: int = 80, dt: float = 0.04, seed: int = 0) -> DiscoveryDataset:
    rng = np.random.default_rng(int(seed))
    x0 = np.array([1.0, 0.2]) + 0.01 * rng.standard_normal(2)

    def rhs(x: np.ndarray) -> np.ndarray:
        return np.array([x[1], -x[0]])

    traj = _euler(rhs, x0, n_times, dt)
    t = np.arange(n_times) * dt
    return from_timeseries(
        t,
        {"x": traj[:, 0], "y": traj[:, 1]},
        metadata={
            "synthetic_ground_truth": True,
            "expected": {"x": ("y",), "y": ("x",)},
            "system": "harmonic_oscillator",
        },
    )


def van_der_pol(*, n_times: int = 100, dt: float = 0.03, mu: float = 1.0, seed: int = 0) -> DiscoveryDataset:
    rng = np.random.default_rng(int(seed) + 1)
    x0 = np.array([1.0, 0.0]) + 0.02 * rng.standard_normal(2)

    def rhs(x: np.ndarray) -> np.ndarray:
        return np.array([x[1], float(mu) * (1.0 - x[0] ** 2) * x[1] - x[0]])

    traj = _euler(rhs, x0, n_times, dt)
    t = np.arange(n_times) * dt
    return from_timeseries(
        t,
        {"x": traj[:, 0], "y": traj[:, 1]},
        metadata={
            "synthetic_ground_truth": True,
            "expected": {"x": ("y",), "y": ("x", "y", "x^2*y")},
            "system": "van_der_pol",
        },
    )


def lotka_volterra(*, n_times: int = 90, dt: float = 0.04, seed: int = 0) -> DiscoveryDataset:
    rng = np.random.default_rng(int(seed) + 2)
    x0 = np.array([1.2, 0.8]) + 0.02 * rng.standard_normal(2)

    def rhs(x: np.ndarray) -> np.ndarray:
        return np.array([1.1 * x[0] - 0.8 * x[0] * x[1], -0.9 * x[1] + 0.6 * x[0] * x[1]])

    traj = _euler(rhs, np.clip(x0, 0.05, None), n_times, dt)
    t = np.arange(n_times) * dt
    return from_timeseries(
        t,
        {"x": traj[:, 0], "y": traj[:, 1]},
        metadata={
            "synthetic_ground_truth": True,
            "expected": {"x": ("x", "x*y"), "y": ("y", "x*y")},
            "system": "lotka_volterra",
        },
    )


def lorenz(*, n_times: int = 120, dt: float = 0.01, seed: int = 0) -> DiscoveryDataset:
    rng = np.random.default_rng(int(seed) + 3)
    x0 = np.array([1.0, 1.0, 1.0]) + 0.05 * rng.standard_normal(3)

    def rhs(x: np.ndarray) -> np.ndarray:
        return np.array([10.0 * (x[1] - x[0]), x[0] * (28.0 - x[2]) - x[1], x[0] * x[1] - 8.0 / 3.0 * x[2]])

    traj = _euler(rhs, x0, n_times, dt)
    t = np.arange(n_times) * dt
    return from_timeseries(
        t,
        {"x": traj[:, 0], "y": traj[:, 1], "z": traj[:, 2]},
        metadata={
            "synthetic_ground_truth": True,
            "expected": {"x": ("x", "y"), "y": ("x", "y", "x*z"), "z": ("z", "x*y")},
            "system": "lorenz",
        },
    )


def coupled_oscillators(*, n_times: int = 80, dt: float = 0.04, seed: int = 0) -> DiscoveryDataset:
    rng = np.random.default_rng(int(seed) + 4)
    x0 = np.array([1.0, 0.0, 0.2, 0.1]) + 0.01 * rng.standard_normal(4)

    def rhs(x: np.ndarray) -> np.ndarray:
        k = 0.15
        return np.array([x[1], -x[0] + k * (x[2] - x[0]), x[3], -x[2] + k * (x[0] - x[2])])

    traj = _euler(rhs, x0, n_times, dt)
    t = np.arange(n_times) * dt
    return from_timeseries(
        t,
        {"x1": traj[:, 0], "v1": traj[:, 1], "x2": traj[:, 2], "v2": traj[:, 3]},
        metadata={"synthetic_ground_truth": True, "system": "coupled_oscillators"},
    )


def _pde_euler(rhs, u0: np.ndarray, n: int, dt: float) -> np.ndarray:
    u = np.asarray(u0, dtype=float).copy()
    hist = [u.copy()]
    for _ in range(int(n) - 1):
        u = u + float(dt) * rhs(u)
        hist.append(u.copy())
    return np.stack(hist, axis=0)


def diffusion(*, n_times: int = 40, nx: int = 24, dt: float = 0.004, d: float = 0.18, seed: int = 0) -> DiscoveryDataset:
    rng = np.random.default_rng(int(seed) + 5)
    dx = 1.0
    x = np.linspace(0.0, dx * (nx - 1), nx)
    u0 = np.exp(-((x - x.mean()) ** 2) / 8.0) + 0.01 * rng.standard_normal(nx)

    def rhs(u: np.ndarray) -> np.ndarray:
        return float(d) * laplacian_1d(u, dx)

    field = _pde_euler(rhs, u0, n_times, dt)
    t = np.arange(n_times) * dt
    ds = from_grid(t, field, dx=dx, metadata={"synthetic_ground_truth": True, "expected": {"u": ("laplacian(u)",)}, "system": "diffusion"})
    return ds


def burgers(*, n_times: int = 40, nx: int = 24, dt: float = 0.004, nu: float = 0.12, seed: int = 0) -> DiscoveryDataset:
    rng = np.random.default_rng(int(seed) + 6)
    dx = 1.0
    x = np.linspace(0.0, dx * (nx - 1), nx)
    u0 = np.sin(2 * np.pi * x / x[-1].clip(1)) + 0.02 * rng.standard_normal(nx)

    def rhs(u: np.ndarray) -> np.ndarray:
        from physical_agent.model_discovery.library import deriv_x

        return -u * deriv_x(u, dx) + float(nu) * laplacian_1d(u, dx)

    field = _pde_euler(rhs, u0, n_times, dt)
    t = np.arange(n_times) * dt
    return from_grid(
        t,
        field,
        dx=dx,
        metadata={
            "synthetic_ground_truth": True,
            "expected": {"u": ("u*u_x", "laplacian(u)")},
            "system": "burgers",
        },
    )


def fisher_kpp(*, n_times: int = 40, nx: int = 24, dt: float = 0.004, seed: int = 0) -> DiscoveryDataset:
    rng = np.random.default_rng(int(seed) + 7)
    dx = 1.0
    x = np.linspace(0.0, dx * (nx - 1), nx)
    u0 = 0.4 * np.exp(-((x - x.mean()) ** 2) / 10.0) + 0.01 * rng.standard_normal(nx)
    u0 = np.clip(u0, 0.0, 1.0)

    def rhs(u: np.ndarray) -> np.ndarray:
        return 0.28 * laplacian_1d(u, dx) + 0.45 * u - 0.55 * u**2

    field = _pde_euler(rhs, u0, n_times, dt)
    t = np.arange(n_times) * dt
    return from_grid(
        t,
        field,
        dx=dx,
        metadata={
            "synthetic_ground_truth": True,
            "expected": {"u": ("u", "u^2", "laplacian(u)")},
            "system": "fisher_kpp",
        },
    )


def noisy_oscillator(*, noise: float = 0.02, seed: int = 0) -> DiscoveryDataset:
    ds = oscillator(seed=int(seed))
    rng = np.random.default_rng(int(seed) + 11)
    obs = {k: v + float(noise) * rng.standard_normal(v.shape) for k, v in ds.observations.items()}
    ds.observations = obs
    ds.metadata["noise"] = float(noise)
    return ds


def hidden_oscillator(*, seed: int = 0) -> DiscoveryDataset:
    """Observe only x; y is unknown. v0.1 reports the gap honestly."""
    ds = oscillator(seed=int(seed))
    ds.observations = {"x": ds.observations["x"]}
    ds.unknown_variables = ("y",)
    ds.metadata["hidden"] = True
    return ds


def noisy_burgers(*, noise: float = 0.10, seed: int = 0) -> DiscoveryDataset:
    """Burgers field plus i.i.d. sensor noise. Derivatives amplify ε."""
    ds = burgers(seed=int(seed))
    rng = np.random.default_rng(int(seed) + 21)
    u = np.asarray(ds.observations["u"], dtype=float)
    ds.observations = {"u": u + float(noise) * rng.standard_normal(u.shape)}
    ds.metadata = dict(ds.metadata)
    ds.metadata["noise"] = float(noise)
    ds.metadata["system"] = "noisy_burgers"
    return ds


def smeared_diffusion(*, sigma: float = 2.5, seed: int = 0) -> DiscoveryDataset:
    """Observe y = G_σ * u, not u. A local PDE on y is not F[u]."""
    from physical_agent.model_discovery.library import gaussian_kernel_1d, periodic_convolve

    ds = diffusion(seed=int(seed))
    u = np.asarray(ds.observations["u"], dtype=float)
    ker = gaussian_kernel_1d(u.shape[1], float(sigma), float(ds.dx or 1.0))
    y = periodic_convolve(u, ker)
    ds.observations = {"u": y}
    ds.metadata = dict(ds.metadata)
    ds.metadata["observation_operator"] = "gaussian_smear"
    ds.metadata["smear_sigma"] = float(sigma)
    ds.metadata["system"] = "smeared_diffusion"
    ds.metadata["false_success_if_recovered"] = True
    ds.unknown_variables = ("u_true",)
    return ds


def delay_oscillator(*, delay_steps: int = 12, n_times: int = 200, dt: float = 0.05, seed: int = 0) -> DiscoveryDataset:
    """ẋ = −x(t−τ). Polynomial library has no delay term."""
    rng = np.random.default_rng(int(seed) + 13)
    t = np.arange(int(n_times)) * float(dt)
    x = np.zeros(int(n_times), dtype=float)
    x[0] = 1.0 + 0.01 * rng.standard_normal()
    tau = int(delay_steps)
    for i in range(int(n_times) - 1):
        xd = x[i - tau] if i >= tau else x[0]
        x[i + 1] = x[i] + float(dt) * (-xd)
    return from_timeseries(
        t,
        {"x": x},
        metadata={
            "synthetic_ground_truth": True,
            "expected": {"x": ("x(t-τ)",)},
            "system": "delay_oscillator",
            "delay_steps": int(delay_steps),
        },
    )


def nonlocal_diffusion(*, n_times: int = 40, nx: int = 24, dt: float = 0.004, seed: int = 0) -> DiscoveryDataset:
    """∂t u = D (K * u) with a wide kernel. Library has laplacian, not K*u."""
    from physical_agent.model_discovery.library import gaussian_kernel_1d, periodic_convolve

    rng = np.random.default_rng(int(seed) + 15)
    dx = 1.0
    x = np.linspace(0.0, dx * (nx - 1), nx)
    u0 = np.exp(-((x - x.mean()) ** 2) / 8.0) + 0.01 * rng.standard_normal(nx)
    ker = gaussian_kernel_1d(nx, sigma=4.0, dx=dx)
    ker = ker - ker.mean()
    ker = ker / (np.abs(ker).sum() + 1e-12)

    def rhs(u: np.ndarray) -> np.ndarray:
        return 0.35 * periodic_convolve(u, ker)

    field = _pde_euler(rhs, u0, n_times, dt)
    t = np.arange(n_times) * dt
    return from_grid(
        t,
        field,
        dx=dx,
        metadata={
            "synthetic_ground_truth": True,
            "expected": {"u": ("K*u",)},
            "system": "nonlocal_diffusion",
        },
    )


def hidden_drive_field(*, n_times: int = 50, nx: int = 24, dt: float = 0.004, seed: int = 0) -> DiscoveryDataset:
    """∂t u = D ∇²u − u/τ + z(t), z slow and unobserved."""
    rng = np.random.default_rng(int(seed) + 17)
    dx = 1.0
    x = np.linspace(0.0, dx * (nx - 1), nx)
    u = np.exp(-((x - x.mean()) ** 2) / 8.0) + 0.01 * rng.standard_normal(nx)
    z = 0.45
    hist = [u.copy()]
    for _ in range(int(n_times) - 1):
        u = u + float(dt) * (0.18 * laplacian_1d(u, dx) - u / 8.0 + 0.5 * z)
        z = z + float(dt) * (-0.06 * z)
        hist.append(u.copy())
    field = np.stack(hist, axis=0)
    t = np.arange(n_times) * dt
    ds = from_grid(
        t,
        field,
        dx=dx,
        metadata={
            "synthetic_ground_truth": True,
            "expected": {"u": ("laplacian(u)", "u", "z")},
            "system": "hidden_drive_field",
        },
    )
    ds.unknown_variables = ("z",)
    return ds


def a1_driven(
    *,
    n_times: int = 80,
    nx: int = 32,
    dt: float = 0.02,
    seed: int = 0,
    observe_drive: bool = True,
) -> DiscoveryDataset:
    """1D leaky-diffusion field driven by a localized pulse train I(x,t).

    Cartoon of an A1-like plant, not Heschl's gyrus and not a subject.
    ∂t u = −u/τ + D ∇²u + I(x,t).
    """
    rng = np.random.default_rng(int(seed) + 19)
    dx = 1.0
    x = np.linspace(0.0, dx * (nx - 1), nx)
    t = np.arange(int(n_times)) * float(dt)
    x0 = float(x.mean())
    drive = np.zeros((int(n_times), int(nx)), dtype=float)
    for i, ti in enumerate(t):
        env = max(float(np.sin(2.0 * np.pi * ti / 6.0)), 0.0)
        drive[i] = 0.55 * env * np.exp(-((x - x0) ** 2) / (2.0 * 2.2**2))
    u = 0.04 * rng.standard_normal(nx)
    hist = [u.copy()]
    tau, dcoef = 8.0, 0.22
    for i in range(int(n_times) - 1):
        u = u + float(dt) * (-u / tau + dcoef * laplacian_1d(u, dx) + drive[i])
        hist.append(u.copy())
    field = np.stack(hist, axis=0)
    meta = {
        "synthetic_ground_truth": True,
        "expected": {"u": ("u", "laplacian(u)", "I")} if observe_drive else {"u": ("u", "laplacian(u)", "I")},
        "system": "a1_driven" if observe_drive else "a1_driven_unobserved",
        "observe_drive": bool(observe_drive),
        "not_a_subject": True,
        "not_heschls_gyrus": True,
    }
    return from_grid(
        t,
        field,
        dx=dx,
        controls={"I": drive} if observe_drive else None,
        metadata=meta,
    )


def a1_driven_unobserved(*, seed: int = 0) -> DiscoveryDataset:
    """Same A1-like plant; I is not in the dataset. Library cannot see the cause."""
    return a1_driven(seed=int(seed), observe_drive=False)


BENCHMARKS: dict[str, Callable[..., DiscoveryDataset]] = {
    "oscillator": oscillator,
    "van_der_pol": van_der_pol,
    "lotka_volterra": lotka_volterra,
    "lorenz": lorenz,
    "coupled_oscillators": coupled_oscillators,
    "diffusion": diffusion,
    "burgers": burgers,
    "fisher_kpp": fisher_kpp,
    "noisy_oscillator": noisy_oscillator,
    "hidden_oscillator": hidden_oscillator,
    "noisy_burgers": noisy_burgers,
    "smeared_diffusion": smeared_diffusion,
    "delay_oscillator": delay_oscillator,
    "nonlocal_diffusion": nonlocal_diffusion,
    "hidden_drive_field": hidden_drive_field,
    "a1_driven": a1_driven,
    "a1_driven_unobserved": a1_driven_unobserved,
    "reaction_diffusion": fisher_kpp,
}

V01_GATE = ("oscillator", "van_der_pol", "lotka_volterra", "diffusion", "burgers", "fisher_kpp")
