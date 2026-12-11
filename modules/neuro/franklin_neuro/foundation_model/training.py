"""Trainable maps: lstsq and SGD.

The Multiscale Brain Foundation Model is these fitted operators, not
a later FNO. Fits are on synthetic trajectories from the known plant.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class LinearMap:
    """y ≈ X @ W. Fit by least squares or SGD."""

    weights: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    method: str = ""

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=float) @ self.weights

    def fit_lstsq(self, x: np.ndarray, y: np.ndarray) -> "LinearMap":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        self.weights, *_ = np.linalg.lstsq(x, y, rcond=None)
        self.method = "lstsq"
        return self

    def fit_sgd(
        self,
        x: np.ndarray,
        y: np.ndarray,
        *,
        epochs: int = 1500,
        lr: float = 0.05,
        seed: int = 0,
    ) -> "LinearMap":
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        mean = x.mean(axis=0)
        scale = np.std(x, axis=0)
        varying = scale >= 1e-8
        xn = np.array(x, dtype=float, copy=True)
        xn[:, varying] = (x[:, varying] - mean[varying]) / scale[varying]
        rng = np.random.default_rng(int(seed))
        w = rng.normal(0.0, 0.01, size=(x.shape[1], y.shape[1]))
        v = np.zeros_like(w)
        n = max(len(x), 1)
        ridge = 1e-3
        for _ in range(int(epochs)):
            pred = xn @ w
            err = np.clip(pred - y, -10.0, 10.0)
            grad = xn.T @ err / n + ridge * w
            v = 0.85 * v + float(lr) * np.clip(grad, -1.0, 1.0)
            w -= v
        weights = np.array(w, dtype=float, copy=True)
        weights[varying] = w[varying] / scale[varying, None]
        weights[~varying] -= (mean[varying] / scale[varying]) @ w[varying]
        self.weights = weights
        self.method = "sgd"
        return self


COMPOSITION_FEATURES: tuple[str, ...] = (
    "rho_e",
    "rho_i",
    "receptors",
    "architecture",
    "synaptic_stats",
)


def _composition_matrix(
    composition: dict[str, np.ndarray],
    sel: np.ndarray,
) -> np.ndarray:
    sel = np.asarray(sel, dtype=bool)
    cols = [np.asarray(composition[name], dtype=float)[sel] for name in COMPOSITION_FEATURES]
    cols.append(np.ones(int(sel.sum()), dtype=float))
    return np.stack(cols, axis=1)


def train_coefficient_map(
    composition: dict[str, np.ndarray],
    d_map: np.ndarray,
    a_map: np.ndarray,
    b_map: np.ndarray,
    mask: np.ndarray,
    *,
    method: str = "lstsq",
) -> LinearMap:
    """Fit G: [ρ_E, ρ_I, receptors, architecture, 1] → (D, a, b)."""
    sel = np.asarray(mask, dtype=bool)
    feats = _composition_matrix(composition, sel)
    targets = np.stack(
        [d_map[sel], a_map[sel], b_map[sel]],
        axis=1,
    )
    model = LinearMap()
    if method == "sgd":
        return model.fit_sgd(feats, targets, epochs=1500, lr=0.05)
    return model.fit_lstsq(feats, targets)


def apply_coefficient_map(
    model: LinearMap,
    composition: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = composition["rho_e"].shape
    feats = _composition_matrix(composition, np.ones(shape, dtype=bool))
    pred = model.predict(feats)
    return (
        pred[:, 0].reshape(shape),
        pred[:, 1].reshape(shape),
        pred[:, 2].reshape(shape),
    )


def train_coarse_grain(
    z_e: np.ndarray,
    z_i: np.ndarray,
    z_circuit: np.ndarray,
    mask: np.ndarray,
    *,
    method: str = "lstsq",
) -> LinearMap:
    """Fit C: [z_E, z_I, 1] → z_circuit."""
    sel = np.asarray(mask, dtype=bool)
    # flatten time × voxels
    ze = np.asarray(z_e, dtype=float)[:, sel].ravel()
    zi = np.asarray(z_i, dtype=float)[:, sel].ravel()
    zc = np.asarray(z_circuit, dtype=float)[:, sel].ravel()
    x = np.stack([ze, zi, np.ones_like(ze)], axis=1)
    y = zc[:, None]
    model = LinearMap()
    if method == "sgd":
        return model.fit_sgd(x, y, epochs=400, lr=0.05)
    return model.fit_lstsq(x, y)
