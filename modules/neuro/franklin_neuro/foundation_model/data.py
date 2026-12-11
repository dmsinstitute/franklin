"""Canonical dataset record + Experiment 0 synthetic plant.

Geometry 0 is a cube. The plant is two coupled fields with spatially
varying coefficients. Observation is identity (dense field).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.ladder.fields3d import cube_laplacian, voxel_domain

from franklin_neuro.foundation_model.spec import SCHEMA_ID


def _coords(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ax = np.linspace(-1.0, 1.0, int(n))
    return np.meshgrid(ax, ax, ax, indexing="ij")


@dataclass(frozen=True)
class PlantParams:
    """Ground-truth Experiment 0 coefficients."""

    d0: float = 0.055
    d1: float = 0.035  # D(x) = d0 + d1 * x
    a0: float = 0.11
    a1: float = 0.07  # a(x) = a0 + a1 * y
    b: float = 0.42
    c: float = 0.22
    alpha: float = 0.55
    lam: float = 0.12
    d_w: float = 0.05
    i_amp: float = 0.45
    i_tau: float = 0.55

    def as_dict(self) -> dict[str, Any]:
        return {
            "D": "d0 + d1 * x",
            "a": "a0 + a1 * y",
            "d0": self.d0,
            "d1": self.d1,
            "a0": self.a0,
            "a1": self.a1,
            "b": self.b,
            "c": self.c,
            "alpha": self.alpha,
            "lambda": self.lam,
            "D_W": self.d_w,
            "I_amp": self.i_amp,
            "I_tau": self.i_tau,
            "notes": [
                "∂t u = D(x) ∇²u + a(x) u − b u³ + c W u + I(x,t)",
                "∂t W = α u² − λ W + D_W ∇²W",
                "W is a latent learned-state field, not a synapse",
            ],
        }


@dataclass
class BrainDataset:
    """Canonical internal representation (synthetic subset)."""

    subject_id: str
    session_id: str
    modality: str
    timestamps: np.ndarray
    u: np.ndarray
    w: np.ndarray
    stimulus: np.ndarray
    spatial_coordinates: dict[str, np.ndarray]
    mask: np.ndarray
    dx: float
    dt: float
    plant: PlantParams
    seed: int
    geometry: str
    notes: list[str] = field(default_factory=list)

    @property
    def n_times(self) -> int:
        return int(self.u.shape[0])

    def as_dict(self) -> dict[str, Any]:
        return {
            "subject_id": self.subject_id,
            "session_id": self.session_id,
            "modality": self.modality,
            "n_times": self.n_times,
            "shape": list(self.u.shape[1:]),
            "dt": float(self.dt),
            "dx": float(self.dx),
            "geometry": self.geometry,
            "seed": int(self.seed),
            "plant": self.plant.as_dict(),
            "notes": list(self.notes),
            "physical_validation": False,
        }


def coefficient_maps(
    n: int, params: PlantParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, _z = _coords(n)
    d_map = params.d0 + params.d1 * x
    a_map = params.a0 + params.a1 * y
    b_map = np.full_like(x, params.b)
    return d_map, a_map, b_map


def generate_experiment0(
    *,
    n: int = 8,
    n_times: int = 22,
    dt: float = 0.04,
    seed: int = 0,
    params: PlantParams | None = None,
) -> BrainDataset:
    """Integrate the Experiment 0 plant on a cube. Estimated Euler, not physics."""

    params = params or PlantParams()
    n = int(n)
    if n < 6:
        raise ValueError("n must be >= 6")
    domain = voxel_domain("cube", n=n)
    rng = np.random.default_rng(int(seed))
    x, y, z = _coords(n)
    d_map, a_map, _b_map = coefficient_maps(n, params)
    blob = np.exp(-(x**2 + y**2 + (z - 0.15) ** 2) / (2.0 * 0.28**2))
    blob_w = np.exp(-((x - 0.2) ** 2 + y**2 + z**2) / (2.0 * 0.38**2))
    u = np.clip(0.65 * blob + 0.04 * rng.standard_normal(blob.shape), -1.8, 1.8)
    w = np.clip(0.04 * blob_w, 0.0, 1.5)
    u_hist = [u.copy()]
    w_hist = [w.copy()]
    i_hist = []
    times = np.arange(int(n_times), dtype=float) * float(dt)
    for k in range(int(n_times) - 1):
        t = float(times[k])
        stim = params.i_amp * blob * np.exp(-t / params.i_tau)
        i_hist.append(stim)
        lap_u = cube_laplacian(u, domain.dx)
        lap_w = cube_laplacian(w, domain.dx)
        du = d_map * lap_u + a_map * u - params.b * u**3 + params.c * w * u + stim
        dw = params.alpha * u**2 - params.lam * w + params.d_w * lap_w
        u = np.clip(u + float(dt) * du, -3.0, 3.0)
        w = np.clip(w + float(dt) * dw, 0.0, 3.0)
        u_hist.append(u.copy())
        w_hist.append(w.copy())
    i_hist.append(params.i_amp * blob * np.exp(-float(times[-1]) / params.i_tau))
    notes = [
        "geometry 0 cube on [-1,1]^3; not MRI millimetres",
        "identity observation; EEG/fMRI operators are not this plant",
        "Euler integration; estimated, not physical_validation",
        SCHEMA_ID,
    ]
    return BrainDataset(
        subject_id="synthetic-0",
        session_id=f"exp0-seed{int(seed)}",
        modality="synthetic",
        timestamps=times,
        u=np.stack(u_hist, axis=0),
        w=np.stack(w_hist, axis=0),
        stimulus=np.stack(i_hist, axis=0),
        spatial_coordinates={"x": x, "y": y, "z": z},
        mask=domain.mask,
        dx=float(domain.dx),
        dt=float(dt),
        plant=params,
        seed=int(seed),
        geometry="cube",
        notes=notes,
    )


def dataset_hash(ds: BrainDataset) -> str:
    return sha256_payload(
        {
            "schema_id": SCHEMA_ID,
            "plant": ds.plant.as_dict(),
            "seed": ds.seed,
            "n": int(ds.u.shape[-1]),
            "n_times": ds.n_times,
            "dt": ds.dt,
            "u_energy": float(np.mean(ds.u**2)),
            "w_energy": float(np.mean(ds.w**2)),
        }
    )
