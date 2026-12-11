"""Hierarchical operators: G, C, A, and downward gain.

These are the maps in the Multiscale Brain Foundation Model, not
placeholders. Composition is anatomical / population statistics.
C coarse-grains cell-class activity. A injects circuit activity
into the field. Downward gain modulates cells from u_brain.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CoefficientMapParams:
    """G: composition → (D, a, b). Matches Experiment 0 when extra weights are 0."""

    d0: float = 0.055
    d1: float = 0.035
    a0: float = 0.11
    a1: float = 0.07
    b0: float = 0.42
    b_receptor: float = 0.0
    d_architecture: float = 0.0
    a_synaptic: float = 0.0


def composition_fields(coords: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Anatomical / receptor / architecture fields on the cube.

    ρ_E = x and ρ_I = y so G recovers the Experiment 0 maps exactly
    when receptor and architecture weights are zero.
    """
    x = np.asarray(coords["x"], dtype=float)
    y = np.asarray(coords["y"], dtype=float)
    z = np.asarray(coords["z"], dtype=float)
    rho_e = x.copy()
    rho_i = y.copy()
    return {
        "rho_e": rho_e,
        "rho_i": rho_i,
        "receptors": 0.5 + 0.2 * z,
        "architecture": 0.3 + 0.05 * (x + y),
        "synaptic_stats": 0.2 + 0.1 * rho_e,
    }


def G(
    composition: dict[str, np.ndarray],
    params: CoefficientMapParams | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """a(x), D(x), b(x) = G(composition, receptors, architecture)."""
    p = params or CoefficientMapParams()
    rho_e = np.asarray(composition["rho_e"], dtype=float)
    rho_i = np.asarray(composition["rho_i"], dtype=float)
    rec = np.asarray(composition["receptors"], dtype=float)
    arch = np.asarray(composition["architecture"], dtype=float)
    syn = np.asarray(composition["synaptic_stats"], dtype=float)
    d_map = p.d0 + p.d1 * rho_e + p.d_architecture * arch
    a_map = p.a0 + p.a1 * rho_i + p.a_synaptic * syn
    b_map = p.b0 + p.b_receptor * rec
    return d_map, a_map, b_map


def C(z_e: np.ndarray, z_i: np.ndarray) -> np.ndarray:
    """Coarse-grain cell-class activity to a circuit field."""
    return 0.5 * (np.asarray(z_e, dtype=float) + np.asarray(z_i, dtype=float))


def A(z_circuit: np.ndarray, gain: float = 0.12) -> np.ndarray:
    """Circuit → extra source on the mesoscopic field."""
    return float(gain) * np.asarray(z_circuit, dtype=float)


def downward_gain(u: np.ndarray, gamma: float = 0.35) -> np.ndarray:
    """u_brain → multiplicative gain on cell drive."""
    return 1.0 + float(gamma) * np.asarray(u, dtype=float)
