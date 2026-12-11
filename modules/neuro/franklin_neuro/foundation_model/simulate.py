"""Integrate the MBFM hierarchy on the Experiment 0 cube.

Field-only plants (kernel, regional D, G) share the same Euler loop as
Experiment 0. The full hierarchy adds molecular, cell, and circuit
states with C, A, and downward gain.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from franklin_neuro.ladder.fields3d import voxel_domain

from franklin_neuro.foundation_model.coupling import (
    CoefficientMapParams,
    G,
    composition_fields,
)
from franklin_neuro.foundation_model.data import BrainDataset, PlantParams, coefficient_maps
from franklin_neuro.foundation_model.kernels import gaussian_kernel_matrix
from franklin_neuro.foundation_model.scales import F_cell, F_circuit, F_field, F_molecular
from franklin_neuro.foundation_model.spec import SCHEMA_ID


def _coords(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ax = np.linspace(-1.0, 1.0, int(n))
    return np.meshgrid(ax, ax, ax, indexing="ij")


def region_labels(x: np.ndarray) -> np.ndarray:
    """Three bands of x: left / middle / right."""
    labels = np.zeros(x.shape, dtype=int)
    labels[(x >= -1.0 / 3.0) & (x <= 1.0 / 3.0)] = 1
    labels[x > 1.0 / 3.0] = 2
    return labels


def apply_regional_offsets(d_map: np.ndarray, x: np.ndarray, offsets: tuple[float, float, float]) -> np.ndarray:
    labels = region_labels(x)
    off = np.array(offsets, dtype=float)
    return np.asarray(d_map, dtype=float) + off[labels]


@dataclass
class MultiscaleTrace:
    """Field dataset plus lower-scale trajectories and G maps."""

    field: BrainDataset
    z_e: np.ndarray
    z_i: np.ndarray
    z_circuit: np.ndarray
    r_molecular: np.ndarray
    composition: dict[str, np.ndarray]
    d_map: np.ndarray
    a_map: np.ndarray
    b_map: np.ndarray
    kernel: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)


def generate_field(
    *,
    n: int = 8,
    n_times: int = 22,
    dt: float = 0.04,
    seed: int = 0,
    params: PlantParams | None = None,
    kernel_amp: float = 0.0,
    kernel_sigma: float = 0.45,
    regional_offsets: tuple[float, float, float] | None = None,
    g_params: CoefficientMapParams | None = None,
) -> BrainDataset:
    """Experiment 0 field plant with optional kernel, regional D, or G."""

    params = params or PlantParams()
    n = int(n)
    if n < 6:
        raise ValueError("n must be >= 6")
    domain = voxel_domain("cube", n=n)
    rng = np.random.default_rng(int(seed))
    x, y, z = _coords(n)
    coords = {"x": x, "y": y, "z": z}
    composition = composition_fields(coords)
    if g_params is not None:
        d_map, a_map, b_map = G(composition, g_params)
    else:
        d_map, a_map, b_map = coefficient_maps(n, params)
    if regional_offsets is not None:
        d_map = apply_regional_offsets(d_map, x, regional_offsets)
    kernel = None
    if float(kernel_amp) != 0.0:
        kernel = gaussian_kernel_matrix(n, extent=1.0, sigma=float(kernel_sigma))
    blob = np.exp(-(x**2 + y**2 + (z - 0.15) ** 2) / (2.0 * 0.28**2))
    blob_w = np.exp(-((x - 0.2) ** 2 + y**2 + z**2) / (2.0 * 0.38**2))
    u = np.clip(0.65 * blob + 0.04 * rng.standard_normal(blob.shape), -1.8, 1.8)
    w = np.clip(0.04 * blob_w, 0.0, 1.5)
    u_hist = [u.copy()]
    w_hist = [w.copy()]
    i_hist = []
    times = np.arange(int(n_times), dtype=float) * float(dt)
    u_prev = u.copy()
    for k in range(int(n_times) - 1):
        t = float(times[k])
        stim = params.i_amp * blob * np.exp(-t / params.i_tau)
        i_hist.append(stim)
        u, w = F_field(
            u,
            w,
            stim,
            d_map,
            a_map,
            b_map,
            dx=domain.dx,
            dt=float(dt),
            plant=params,
            u_delayed=u_prev,
            kernel=kernel,
            kernel_amp=float(kernel_amp),
        )
        u_prev = u_hist[-1]
        u_hist.append(u.copy())
        w_hist.append(w.copy())
    i_hist.append(params.i_amp * blob * np.exp(-float(times[-1]) / params.i_tau))
    notes = [
        "geometry 0 cube on [-1,1]^3; not MRI millimetres",
        "Euler integration; estimated, not physical_validation",
        SCHEMA_ID,
    ]
    if float(kernel_amp) != 0.0:
        notes.append(f"delayed Gaussian kernel amp={kernel_amp} sigma={kernel_sigma}")
    if regional_offsets is not None:
        notes.append(f"regional D offsets {regional_offsets}")
    if g_params is not None:
        notes.append("D,a,b from G(composition, receptors, architecture, synaptic stats)")
    return BrainDataset(
        subject_id="synthetic-field",
        session_id=f"field-seed{int(seed)}",
        modality="synthetic",
        timestamps=times,
        u=np.stack(u_hist, axis=0),
        w=np.stack(w_hist, axis=0),
        stimulus=np.stack(i_hist, axis=0),
        spatial_coordinates=coords,
        mask=domain.mask,
        dx=float(domain.dx),
        dt=float(dt),
        plant=params,
        seed=int(seed),
        geometry="cube",
        notes=notes,
    )


def simulate_hierarchy(
    *,
    n: int = 8,
    n_times: int = 22,
    dt: float = 0.04,
    seed: int = 0,
    params: PlantParams | None = None,
    g_params: CoefficientMapParams | None = None,
    a_gain: float = 0.12,
    use_downward: bool = True,
    kernel_amp: float = 0.0,
    gamma_down: float = 0.35,
) -> MultiscaleTrace:
    """Coupled molecular / cell / circuit / field trajectory."""

    params = params or PlantParams()
    n = int(n)
    domain = voxel_domain("cube", n=n)
    rng = np.random.default_rng(int(seed) + 3)
    x, y, z = _coords(n)
    coords = {"x": x, "y": y, "z": z}
    composition = composition_fields(coords)
    g_params = g_params or CoefficientMapParams()
    d_map, a_map, b_map = G(composition, g_params)
    kernel = None
    if float(kernel_amp) != 0.0:
        kernel = gaussian_kernel_matrix(n, extent=1.0, sigma=0.45)
    blob = np.exp(-(x**2 + y**2 + (z - 0.15) ** 2) / (2.0 * 0.28**2))
    blob_w = np.exp(-((x - 0.2) ** 2 + y**2 + z**2) / (2.0 * 0.38**2))
    u = np.clip(0.55 * blob + 0.03 * rng.standard_normal(blob.shape), -1.8, 1.8)
    w = np.clip(0.04 * blob_w, 0.0, 1.5)
    z_e = np.clip(0.35 * blob + 0.02 * rng.random(blob.shape), 0.0, 1.5)
    z_i = np.clip(0.22 * blob + 0.02 * rng.random(blob.shape), 0.0, 1.5)
    z_c = 0.5 * (z_e + z_i)
    r = sigmoid_field(u)
    u_hist, w_hist, i_hist = [u.copy()], [w.copy()], []
    ze_hist, zi_hist, zc_hist, r_hist = [z_e.copy()], [z_i.copy()], [z_c.copy()], [r.copy()]
    times = np.arange(int(n_times), dtype=float) * float(dt)
    u_prev = u.copy()
    for k in range(int(n_times) - 1):
        t = float(times[k])
        stim = params.i_amp * blob * np.exp(-t / params.i_tau)
        i_hist.append(stim)
        r = F_molecular(r, u, tau_r=0.80, dt=float(dt))
        z_e, z_i = F_cell(
            z_e,
            z_i,
            u,
            r,
            dt=float(dt),
            use_downward=use_downward,
            gamma_down=float(gamma_down),
        )
        z_c = F_circuit(z_c, z_e, z_i, dt=float(dt))
        u, w = F_field(
            u,
            w,
            stim,
            d_map,
            a_map,
            b_map,
            dx=domain.dx,
            dt=float(dt),
            plant=params,
            z_circuit=z_c,
            a_gain=float(a_gain),
            u_delayed=u_prev,
            kernel=kernel,
            kernel_amp=float(kernel_amp),
        )
        u_prev = u_hist[-1]
        u_hist.append(u.copy())
        w_hist.append(w.copy())
        ze_hist.append(z_e.copy())
        zi_hist.append(z_i.copy())
        zc_hist.append(z_c.copy())
        r_hist.append(r.copy())
    i_hist.append(params.i_amp * blob * np.exp(-float(times[-1]) / params.i_tau))
    ds = BrainDataset(
        subject_id="synthetic-hierarchy",
        session_id=f"mbfm-seed{int(seed)}",
        modality="synthetic",
        timestamps=times,
        u=np.stack(u_hist, axis=0),
        w=np.stack(w_hist, axis=0),
        stimulus=np.stack(i_hist, axis=0),
        spatial_coordinates=coords,
        mask=domain.mask,
        dx=float(domain.dx),
        dt=float(dt),
        plant=params,
        seed=int(seed),
        geometry="cube",
        notes=[
            "coupled molecular/cell/circuit/field; estimated Euler",
            SCHEMA_ID,
        ],
    )
    return MultiscaleTrace(
        field=ds,
        z_e=np.stack(ze_hist, axis=0),
        z_i=np.stack(zi_hist, axis=0),
        z_circuit=np.stack(zc_hist, axis=0),
        r_molecular=np.stack(r_hist, axis=0),
        composition=composition,
        d_map=d_map,
        a_map=a_map,
        b_map=b_map,
        kernel=kernel,
        notes=list(ds.notes),
    )


def sigmoid_field(u: np.ndarray) -> np.ndarray:
    from franklin_neuro.foundation_model.scales import sigmoid

    return sigmoid(u)
