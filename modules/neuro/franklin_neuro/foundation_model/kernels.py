"""Delayed nonlocal kernel K(x, x′) on the cube."""

from __future__ import annotations

import numpy as np

def gaussian_kernel_matrix(
    n: int,
    extent: float = 1.0,
    sigma: float = 0.45,
) -> np.ndarray:
    """Row-normalized Gaussian K of shape (N, N), N = n³."""
    ax = np.linspace(-float(extent), float(extent), int(n))
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    pos = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1)
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(axis=2)
    k = np.exp(-d2 / (2.0 * float(sigma) ** 2))
    k /= k.sum(axis=1, keepdims=True) + 1e-12
    return k


def apply_delayed_kernel(
    u_delayed: np.ndarray,
    kernel: np.ndarray,
    amplitude: float,
) -> np.ndarray:
    """(K ∗ u)(x, t − τ) with τ encoded by passing a delayed field."""
    n = u_delayed.shape[0]
    return float(amplitude) * (kernel @ np.asarray(u_delayed, dtype=float).ravel()).reshape(n, n, n)
