"""Observation operators H_q of one latent field.

Identity, sparse sensors, EEG-like linear mixing, fMRI-like blur + delay.
These are synthetic H, not a claim that we inverted human EEG/fMRI.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObservationOp:
    name: str
    kind: str
    matrix: np.ndarray | None
    delay: int = 0
    blur_sigma_vox: float = 0.0
    sensor_index: np.ndarray | None = None


def _gaussian_kernel1d(sigma: float) -> np.ndarray:
    radius = max(int(np.ceil(3.0 * float(sigma))), 1)
    x = np.arange(-radius, radius + 1, dtype=float)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    return k / k.sum()


def _gaussian_blur3(u: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return np.asarray(u, dtype=float)
    k = _gaussian_kernel1d(sigma)
    out = np.asarray(u, dtype=float)
    for axis in range(3):
        out = np.apply_along_axis(lambda m: np.convolve(m, k, mode="same"), axis, out)
    return out


def identity_op(n: int) -> ObservationOp:
    return ObservationOp(name="identity", kind="identity", matrix=None)


def sparse_op(n: int, n_sensors: int = 8, seed: int = 0) -> ObservationOp:
    rng = np.random.default_rng(int(seed) + 11)
    n_vox = int(n) ** 3
    idx = rng.choice(n_vox, size=min(int(n_sensors), n_vox), replace=False)
    return ObservationOp(name="sparse", kind="sparse", matrix=None, sensor_index=idx)


def eeg_like_op(n: int, n_channels: int = 12, seed: int = 0) -> ObservationOp:
    rng = np.random.default_rng(int(seed) + 17)
    n_vox = int(n) ** 3
    mix = rng.normal(0.0, 1.0, size=(int(n_channels), n_vox))
    mix /= np.linalg.norm(mix, axis=1, keepdims=True) + 1e-12
    return ObservationOp(name="eeg-like", kind="linear", matrix=mix)


def fmri_like_op(n: int, delay: int = 2, blur_sigma_vox: float = 0.9) -> ObservationOp:
    return ObservationOp(
        name="fmri-like",
        kind="blur_delay",
        matrix=None,
        delay=int(delay),
        blur_sigma_vox=float(blur_sigma_vox),
    )


def observe(u: np.ndarray, op: ObservationOp) -> np.ndarray:
    """Apply H_q to a single volume (n,n,n)."""
    vol = np.asarray(u, dtype=float)
    if op.kind == "identity":
        return vol.copy()
    if op.kind == "sparse":
        return vol.ravel()[op.sensor_index]
    if op.kind == "linear":
        return op.matrix @ vol.ravel()
    if op.kind == "blur_delay":
        return _gaussian_blur3(vol, op.blur_sigma_vox)
    raise ValueError(f"unknown observation {op.kind}")


def observe_series(u: np.ndarray, op: ObservationOp) -> np.ndarray:
    """u: (T, n, n, n) → observations. fMRI delay is applied in time."""
    t = u.shape[0]
    if op.kind == "blur_delay":
        delayed = np.zeros_like(u)
        d = max(int(op.delay), 0)
        for i in range(t):
            src = u[max(i - d, 0)]
            delayed[i] = _gaussian_blur3(src, op.blur_sigma_vox)
        return delayed
    if op.kind == "identity":
        return np.asarray(u, dtype=float).copy()
    if op.kind == "sparse":
        return np.stack([observe(u[i], op) for i in range(t)], axis=0)
    if op.kind == "linear":
        return np.stack([observe(u[i], op) for i in range(t)], axis=0)
    raise ValueError(f"unknown observation {op.kind}")


def invert_to_field(y: np.ndarray, op: ObservationOp, n: int) -> np.ndarray:
    """Least-squares / copy back to a cube. Sparse and EEG use pinv."""
    if op.kind == "identity" or op.kind == "blur_delay":
        return np.asarray(y, dtype=float)
    n_vox = int(n) ** 3
    if op.kind == "sparse":
        t = y.shape[0]
        out = np.zeros((t, n_vox))
        out[:, op.sensor_index] = y
        return out.reshape(t, n, n, n)
    if op.kind == "linear":
        pinv = np.linalg.pinv(op.matrix)
        t = y.shape[0]
        return (y @ pinv.T).reshape(t, n, n, n)
    raise ValueError(op.kind)
