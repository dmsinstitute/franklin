"""Scale-level right-hand sides: molecular, cell, circuit, field.

These are the F_· operators. They are estimated Euler maps on a cube,
not biophysical simulators. ``physical_validation`` stays false.
"""

from __future__ import annotations

import numpy as np

from franklin_neuro.ladder.fields3d import cube_laplacian

from franklin_neuro.foundation_model.coupling import A, C, downward_gain
from franklin_neuro.foundation_model.data import PlantParams
from franklin_neuro.foundation_model.kernels import apply_delayed_kernel


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=float), -20.0, 20.0)))


def F_molecular(r: np.ndarray, u: np.ndarray, *, tau_r: float, dt: float) -> np.ndarray:
    """Receptor occupancy tracks a saturating readout of the field."""
    dr = (-np.asarray(r, dtype=float) + sigmoid(u)) / float(tau_r)
    return np.clip(r + float(dt) * dr, 0.0, 1.0)


def F_cell(
    z_e: np.ndarray,
    z_i: np.ndarray,
    u: np.ndarray,
    r_molecular: np.ndarray,
    *,
    dt: float,
    tau_e: float = 0.18,
    tau_i: float = 0.22,
    w_ee: float = 1.15,
    w_ei: float = 0.95,
    w_ie: float = 0.85,
    w_ii: float = 0.55,
    cell_u: float = 0.85,
    kappa_mol: float = 0.40,
    gamma_down: float = 0.35,
    use_downward: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Two cell-class fields (E/I), not 10^11 neurons."""
    mol = 1.0 + float(kappa_mol) * np.asarray(r_molecular, dtype=float)
    gain = mol * (downward_gain(u, gamma_down) if use_downward else 1.0)
    drive_e = (
        float(w_ee) * z_e
        - float(w_ei) * z_i
        + float(cell_u) * gain * np.asarray(u, dtype=float)
    )
    drive_i = float(w_ie) * z_e - float(w_ii) * z_i
    z_e = z_e + float(dt) * (-z_e + sigmoid(drive_e)) / float(tau_e)
    z_i = z_i + float(dt) * (-z_i + sigmoid(drive_i)) / float(tau_i)
    return np.clip(z_e, 0.0, 2.0), np.clip(z_i, 0.0, 2.0)


def F_circuit(
    z_circuit: np.ndarray,
    z_e: np.ndarray,
    z_i: np.ndarray,
    *,
    dt: float,
    tau_c: float = 0.16,
) -> np.ndarray:
    """Circuit field relaxes toward C[z_cell]."""
    target = C(z_e, z_i)
    dz = (-np.asarray(z_circuit, dtype=float) + target) / float(tau_c)
    return z_circuit + float(dt) * dz


def F_field(
    u: np.ndarray,
    w: np.ndarray,
    stim: np.ndarray,
    d_map: np.ndarray,
    a_map: np.ndarray,
    b_map: np.ndarray,
    *,
    dx: float,
    dt: float,
    plant: PlantParams,
    z_circuit: np.ndarray | None = None,
    a_gain: float = 0.0,
    u_delayed: np.ndarray | None = None,
    kernel: np.ndarray | None = None,
    kernel_amp: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Mesoscopic / whole-brain field step, with optional A and K∗u."""
    lap_u = cube_laplacian(u, dx)
    lap_w = cube_laplacian(w, dx)
    extra = A(z_circuit, a_gain) if z_circuit is not None and a_gain else 0.0
    ku = 0.0
    if kernel is not None and float(kernel_amp) != 0.0 and u_delayed is not None:
        ku = apply_delayed_kernel(u_delayed, kernel, kernel_amp)
    du = (
        d_map * lap_u
        + a_map * u
        - b_map * u**3
        + plant.c * w * u
        + stim
        + extra
        + ku
    )
    dw = plant.alpha * u**2 - plant.lam * w + plant.d_w * lap_w
    u_next = np.clip(u + float(dt) * du, -3.0, 3.0)
    w_next = np.clip(w + float(dt) * dw, 0.0, 3.0)
    return u_next, w_next
