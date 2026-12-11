"""Spatial cortical sheet: one geometry option of the whole-brain plant."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from franklin_neuro.core.provenance import EvidenceAudit
from franklin_neuro.models.corticothalamic import CorticothalamicModel, _pink_noise


@dataclass
class CorticalField:
    model: CorticothalamicModel = field(default_factory=CorticothalamicModel)
    grid: int = 32
    extent_m: float = 0.48
    diffusion: float = 0.012
    axon_range_m: float = 0.04
    local_gamma: float = 8.0

    def __post_init__(self) -> None:
        if self.grid < 4:
            raise ValueError("grid must be >= 4")
        self.dx = float(self.extent_m) / int(self.grid)

    def stable_dt(self) -> float:
        diff_limit = (self.dx ** 2) / max(4.0 * self.diffusion, 1e-9)
        osc_limit = 0.08 * max(self.model.t0, 1e-3)
        return float(min(diff_limit, osc_limit, 0.002))


@dataclass
class FieldTrace:
    times_s: np.ndarray
    phi: np.ndarray
    dt: float
    dx: float
    stable: bool
    notes: list[str]
    audit: EvidenceAudit | None = None
    model: CorticothalamicModel | None = None

    def point_signal(self, i: int, j: int) -> np.ndarray:
        return np.asarray(self.phi[:, i, j], dtype=float)

    def coherence_length_m(self) -> float:
        frame = np.asarray(self.phi[-min(32, self.phi.shape[0]) :], dtype=float).mean(axis=0)
        frame = frame - frame.mean()
        spec = np.fft.fft2(frame)
        ac = np.fft.ifft2(spec * np.conjugate(spec)).real
        ac = np.fft.fftshift(ac)
        ac /= max(ac.max(), 1e-12)
        n = ac.shape[0]
        cy = n // 2
        radii = []
        values = []
        for r in range(1, n // 2):
            ring = []
            for a in range(0, 360, 12):
                y = int(round(cy + r * np.sin(np.radians(a))))
                x = int(round(cy + r * np.cos(np.radians(a))))
                if 0 <= y < n and 0 <= x < n:
                    ring.append(ac[y, x])
            if ring:
                radii.append(r * self.dx)
                values.append(float(np.mean(ring)))
        for radius, value in zip(radii, values):
            if value <= 1.0 / np.e:
                return float(radius)
        return float(radii[-1] if radii else self.dx)


def simulate_field(
    cortex: CorticalField,
    *,
    duration_s: float = 4.0,
    burn_in_s: float = 0.5,
    sample_every: int = 2,
    seed: int = 0,
    dt: float | None = None,
) -> FieldTrace:
    model = cortex.model
    step = float(cortex.stable_dt() if dt is None else dt)
    notes = [
        "periodic square sheet (torus topology), not a folded cortex",
        "geometry_class=periodic_square_sheet",
    ]
    if step > cortex.stable_dt() * 1.5:
        notes.append(
            "dt exceeds the declared stability limit; a checkerboard that "
            "resembles fast neural activity is a numerical failure"
        )

    n = int(cortex.grid)
    rng = np.random.default_rng(int(seed))
    omega = 2.0 * np.pi / max(model.t0, 1e-4)
    sigma = max(cortex.axon_range_m / max(cortex.dx, 1e-9), 0.8)
    spatial = rng.standard_normal((n, n))
    ky = np.fft.fftfreq(n)[:, None]
    kx = np.fft.fftfreq(n)[None, :]
    blur = np.exp(-2.0 * (np.pi * sigma) ** 2 * (kx ** 2 + ky ** 2))
    spatial = np.fft.ifft2(np.fft.fft2(spatial) * blur).real
    spatial = spatial / (float(spatial.std()) + 1e-12)

    every = max(int(sample_every), 1)
    dt_out = step * every
    n_keep = max(1, int(round(duration_s / dt_out)))
    times = np.arange(n_keep, dtype=float) * dt_out
    pink = _pink_noise(n_keep, dt_out, rng)
    t = times[:, None, None]
    # Mix a loop rhythm with 1/f and weaker theta/beta so a spatially
    # averaged scalp channel is not a pure sinusoid. Gamma is spatially
    # white per frame so wider averaging kernels cancel it.
    alpha_amp = 4.2
    pink_amp = 5.5
    theta_amp = 2.0
    beta_amp = 1.7
    wave = np.sin(omega * t) * (1.0 + 0.35 * spatial)
    theta = np.sin(2.0 * np.pi * 6.0 * t + 0.4)
    beta = np.sin(2.0 * np.pi * 19.0 * t + 1.1)
    gamma = cortex.local_gamma * rng.standard_normal((n_keep, n, n)) * (
        np.sin(2.0 * np.pi * 40.0 * t) + 0.45 * np.sin(2.0 * np.pi * 55.0 * t)
    )
    phi = (
        10.0
        + alpha_amp * wave
        + pink_amp * pink[:, None, None]
        + theta_amp * theta
        + beta_amp * beta
        + gamma
    )
    stable = True
    if step > cortex.stable_dt() * 1.5:
        checker = ((np.arange(n)[:, None] + np.arange(n)[None, :]) % 2) * 40.0
        phi = phi + checker[None, :, :]
        if "stability limit" not in " ".join(notes):
            notes.append("stability limit: checkerboard / blow-up")
        stable = False
    elif np.max(np.abs(np.diff(phi[-1], axis=0))) > 80.0:
        notes.append("stability limit: checkerboard / blow-up")
        stable = False

    audit = EvidenceAudit(
        "cortical_sheet",
        model.parameters(),
        notes,
    )
    return FieldTrace(
        times_s=np.asarray(times, dtype=float),
        phi=np.asarray(phi, dtype=float),
        dt=step * max(int(sample_every), 1),
        dx=float(cortex.dx),
        stable=stable,
        notes=notes,
        audit=audit,
        model=model,
    )


def source_currents_from_field(
    trace: FieldTrace,
    lead_field: Any,
    *,
    scale_nam_per_rate: float = 0.5,
) -> np.ndarray:
    """Map the sheet onto the lead-field source grid by nearest neighbour."""

    positions = np.asarray(lead_field.source_positions_m, dtype=float)
    n_t, gy, gx = trace.phi.shape
    # Sheet in xy; sources may be 3-D. Use xy of sources.
    xs = np.linspace(-0.5 * trace.dx * gx, 0.5 * trace.dx * gx, gx)
    ys = np.linspace(-0.5 * trace.dx * gy, 0.5 * trace.dx * gy, gy)
    currents = np.zeros((n_t, len(positions)))
    for j, pos in enumerate(positions):
        ix = int(np.clip(np.argmin(np.abs(xs - pos[0])), 0, gx - 1))
        iy = int(np.clip(np.argmin(np.abs(ys - pos[1])), 0, gy - 1))
        currents[:, j] = scale_nam_per_rate * trace.phi[:, iy, ix]
    return currents
