"""Known 3D PDE plants on cube / ellipsoid / schematic brain-mask domains.

Subject anatomy and anisotropic (DTI) connectivity stay missing. Dynamics
are estimated Euler integrations, not physical validation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.core.provenance import estimated

GeometryKind = Literal["cube", "ellipsoid", "brain_mask", "subject_anatomy", "anisotropic"]
FamilyKind = Literal["diffusion", "wave", "reaction_diffusion", "oscillator"]

GEOMETRY_LADDER: tuple[GeometryKind, ...] = (
    "cube",
    "ellipsoid",
    "brain_mask",
    "subject_anatomy",
    "anisotropic",
)
RUNNABLE_GEOMETRIES: tuple[GeometryKind, ...] = ("cube", "ellipsoid", "brain_mask")
MISSING_GEOMETRIES: tuple[GeometryKind, ...] = ("subject_anatomy", "anisotropic")
FAMILIES: tuple[FamilyKind, ...] = (
    "diffusion",
    "wave",
    "reaction_diffusion",
    "oscillator",
)


@dataclass
class VoxelDomain:
    geometry: GeometryKind
    mask: np.ndarray
    dx: float
    n: int
    notes: list[str] = field(default_factory=list)
    missing: bool = False
    reason: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "geometry": self.geometry,
            "n": int(self.n),
            "dx": float(self.dx),
            "n_interior": int(self.mask.sum()) if self.mask.size else 0,
            "missing": bool(self.missing),
            "reason": self.reason,
            "notes": list(self.notes),
            "physical_validation": False,
        }


@dataclass
class FieldSeries:
    u: np.ndarray
    dt: float
    dx: float
    mask: np.ndarray
    geometry: GeometryKind
    family: FamilyKind
    seed: int
    notes: list[str]
    digest: str
    nu: float = 0.08
    omega: float = 1.4
    wave_c: float = 1.0

    @property
    def n_times(self) -> int:
        return int(self.u.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.u.shape[1])

    def as_dict(self) -> dict[str, Any]:
        return {
            "family": self.family,
            "geometry": self.geometry,
            "n_times": self.n_times,
            "n_channels": self.n_channels,
            "dt": float(self.dt),
            "dx": float(self.dx),
            "seed": int(self.seed),
            "digest": self.digest,
            "notes": list(self.notes),
            "physical_validation": False,
        }


def _coords(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ax = np.linspace(-1.0, 1.0, int(n))
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    return x, y, z


def voxel_domain(geometry: GeometryKind, n: int = 10) -> VoxelDomain:
    """Build a discrete 3D chart. Anatomy is schematic, not an MRI."""

    n = int(n)
    if n < 6:
        raise ValueError("n must be >= 6")
    dx = 2.0 / float(n - 1)
    notes = [
        "voxel chart on [-1,1]^3; units are chart coordinates, not MRI millimetres",
        "geometry ladder: cube → ellipsoid → brain_mask → subject_anatomy → anisotropic",
    ]
    if geometry == "subject_anatomy":
        return VoxelDomain(
            geometry,
            np.zeros((n, n, n), dtype=bool),
            dx,
            n,
            notes + ["subject MRI / SimNIBS anatomy stays missing"],
            missing=True,
            reason="subject_anatomy adapter missing; individual MRI is not in-repo",
        )
    if geometry == "anisotropic":
        return VoxelDomain(
            geometry,
            np.zeros((n, n, n), dtype=bool),
            dx,
            n,
            notes + ["DTI / structural connectivity tensor stays missing"],
            missing=True,
            reason="anisotropic conduction adapter missing; no DTI volume bound",
        )
    x, y, z = _coords(n)
    if geometry == "cube":
        mask = np.ones((n, n, n), dtype=bool)
        notes.append("cube: every voxel is tissue; no anatomical constraint")
    elif geometry == "ellipsoid":
        mask = (x / 0.86) ** 2 + (y / 0.72) ** 2 + (z / 0.62) ** 2 <= 1.0
        notes.append("ellipsoid: one closed tissue body, not a folded cortex")
    elif geometry == "brain_mask":
        left = ((x + 0.28) / 0.46) ** 2 + (y / 0.58) ** 2 + (z / 0.48) ** 2 <= 1.0
        right = ((x - 0.28) / 0.46) ** 2 + (y / 0.58) ** 2 + (z / 0.48) ** 2 <= 1.0
        cb = (x / 0.28) ** 2 + ((y + 0.62) / 0.22) ** 2 + ((z + 0.28) / 0.22) ** 2 <= 1.0
        mask = left | right | cb
        notes.append("schematic two-lobe + cerebellum mask; not a subject brain")
    else:
        raise ValueError(f"unknown geometry {geometry!r}")
    if int(mask.sum()) < 8:
        raise ValueError(f"geometry {geometry} left too few interior voxels at n={n}")
    return VoxelDomain(geometry, mask, dx, n, notes)


def _shift(field: np.ndarray, axis: int, steps: int) -> np.ndarray:
    out = np.zeros_like(field)
    sl_src = [slice(None)] * field.ndim
    sl_dst = [slice(None)] * field.ndim
    if steps > 0:
        sl_src[axis] = slice(0, -steps)
        sl_dst[axis] = slice(steps, None)
    elif steps < 0:
        sl_src[axis] = slice(-steps, None)
        sl_dst[axis] = slice(0, steps)
    else:
        return field.copy()
    out[tuple(sl_dst)] = field[tuple(sl_src)]
    return out


def masked_laplacian(u: np.ndarray, dx: float, mask: np.ndarray) -> np.ndarray:
    """No-flux Laplacian: a neighbour outside the mask does not contribute.

    That is the geometric constraint. A cube stencil that treats exterior
    zeros as tissue is a different operator, which stage 6 measures.
    """

    inv = 1.0 / max(float(dx) ** 2, 1e-12)
    inside = mask.astype(u.dtype)
    lap = np.zeros_like(u)
    for axis in range(3):
        plus = _shift(u, axis, 1)
        minus = _shift(u, axis, -1)
        plus_m = _shift(inside, axis, 1)
        minus_m = _shift(inside, axis, -1)
        lap = lap + plus_m * (plus - u) * inv + minus_m * (minus - u) * inv
    return lap * inside


def cube_laplacian(u: np.ndarray, dx: float) -> np.ndarray:
    """7-point Laplacian on the whole cube, ignoring the tissue mask."""

    inv = 1.0 / max(float(dx) ** 2, 1e-12)
    lap = np.zeros_like(u)
    for axis in range(3):
        lap = lap + (_shift(u, axis, 1) + _shift(u, axis, -1) - 2.0 * u) * inv
    return lap


def spatial_blob(domain: VoxelDomain, rng: np.random.Generator, *, centre=None, sigma: float = 0.32) -> np.ndarray:
    x, y, z = _coords(domain.n)
    if centre is None:
        interior = np.argwhere(domain.mask)
        pick = interior[int(rng.integers(0, len(interior)))]
        ax = np.linspace(-1.0, 1.0, domain.n)
        centre = (float(ax[pick[0]]), float(ax[pick[1]]), float(ax[pick[2]]))
    blob = np.exp(
        -((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2)
        / max(2.0 * sigma ** 2, 1e-6)
    )
    return blob * domain.mask


def _n_channels(family: FamilyKind) -> int:
    return 2 if family in {"wave", "oscillator"} else 1


def initial_state(
    domain: VoxelDomain,
    family: FamilyKind,
    rng: np.random.Generator,
) -> np.ndarray:
    c = _n_channels(family)
    u0 = np.zeros((c, domain.n, domain.n, domain.n))
    blob = spatial_blob(domain, rng)
    noise = 0.04 * rng.standard_normal(blob.shape) * domain.mask
    if family == "diffusion":
        u0[0] = blob + noise
    elif family == "reaction_diffusion":
        u0[0] = np.clip(0.15 + 0.85 * blob + noise, 0.0, 1.0)
    elif family == "wave":
        u0[0] = blob + noise
        u0[1] = 0.0
    else:
        u0[0] = blob + noise
        u0[1] = 0.35 * spatial_blob(domain, rng, sigma=0.4) * domain.mask
    return u0


def rhs(
    u: np.ndarray,
    family: FamilyKind,
    domain: VoxelDomain,
    *,
    nu: float,
    omega: float,
    wave_c: float,
    lap_fn,
    drive: np.ndarray | None = None,
) -> np.ndarray:
    mask = domain.mask
    out = np.zeros_like(u)
    if family == "diffusion":
        out[0] = nu * lap_fn(u[0], domain.dx)
    elif family == "reaction_diffusion":
        # Fisher–KPP: bounded on [0,1] at this Euler step size.
        out[0] = nu * lap_fn(u[0], domain.dx) + u[0] * (1.0 - u[0])
    elif family == "wave":
        out[0] = u[1]
        out[1] = (wave_c ** 2) * lap_fn(u[0], domain.dx) - 0.12 * u[1]
    else:
        out[0] = nu * lap_fn(u[0], domain.dx) - omega * u[1]
        out[1] = nu * lap_fn(u[1], domain.dx) + omega * u[0]
    if drive is not None:
        out[0] = out[0] + drive
    out[:, ~mask] = 0.0
    return out


def integrate_pde(
    domain: VoxelDomain,
    family: FamilyKind,
    *,
    n_steps: int = 40,
    dt: float = 0.05,
    seed: int = 0,
    nu: float = 0.08,
    omega: float = 1.4,
    wave_c: float = 1.0,
    leak_geometry: bool = False,
    u0: np.ndarray | None = None,
    drive: np.ndarray | None = None,
) -> FieldSeries:
    """Euler snapshot series. ``leak_geometry`` uses a cube Laplacian (stage 6).

    ``drive`` is an exogenous field I(x) or I(x,t) added to channel 0
    (stage 11). Autonomous runs leave it None.
    """

    if domain.missing:
        raise ValueError(domain.reason)
    rng = np.random.default_rng(int(seed))
    state = initial_state(domain, family, rng) if u0 is None else np.asarray(u0, dtype=float)
    lap_fn = cube_laplacian if leak_geometry else (
        lambda field, dx: masked_laplacian(field, dx, domain.mask)
    )
    frames = [state.copy()]
    stable = True
    drive_arr = None if drive is None else np.asarray(drive, dtype=float)
    for step in range(int(n_steps) - 1):
        inj = None
        if drive_arr is not None:
            inj = drive_arr[step] if drive_arr.ndim == 4 else drive_arr
        deriv = rhs(
            state, family, domain, nu=nu, omega=omega, wave_c=wave_c, lap_fn=lap_fn, drive=inj
        )
        state = state + float(dt) * deriv
        if family == "reaction_diffusion":
            state = np.clip(state, 0.0, 1.2)
        state[:, ~domain.mask] = 0.0
        if not np.isfinite(state).all() or float(np.max(np.abs(state))) > 40.0:
            stable = False
            state = np.clip(state, -40.0, 40.0)
        frames.append(state.copy())
    u = np.stack(frames, axis=0)
    notes = list(domain.notes) + [
        f"family={family}",
        "Euler integration of a declared PDE; estimated, not a measured brain",
        "future-state prediction is the benchmark, not reconstruction of u(t)",
    ]
    if leak_geometry:
        notes.append("laplacian ignores the tissue mask (cube operator)")
    if drive_arr is not None:
        notes.append("exogenous drive I(x,t) on channel 0; not an autonomous plant")
    if not stable:
        notes.append("integrator hit the declared bound")
    digest = sha256_payload(
        {
            "family": family,
            "geometry": domain.geometry,
            "seed": int(seed),
            "n": domain.n,
            "u": np.round(u[:, 0, domain.n // 2], 5).tolist(),
        }
    )
    return FieldSeries(
        u=u,
        dt=float(dt),
        dx=float(domain.dx),
        mask=domain.mask,
        geometry=domain.geometry,
        family=family,
        seed=int(seed),
        notes=notes,
        digest=digest,
        nu=float(nu),
        omega=float(omega),
        wave_c=float(wave_c),
    )


def domain_parameters() -> list:
    return [
        estimated("chart_half_extent", 1.0, "1", provenance="normalized voxel chart, not MRI"),
        estimated("diffusion_nu", 0.08, "1", provenance="declared synthetic diffusivity"),
    ]
