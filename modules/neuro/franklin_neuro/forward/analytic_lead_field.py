"""Analytic three-sphere EEG lead field. Estimated, not an MRI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from franklin_neuro.core.hashutil import sha256_payload
from franklin_neuro.core.provenance import estimated


@dataclass
class LeadField:
    G: np.ndarray
    source_positions_m: np.ndarray
    sensor_positions_m: np.ndarray
    sensor_names: list[str]
    geometry_class: str = "analytic_3sphere"
    fidelity: str = "estimated"
    physical_validation: bool = False
    notes: list[str] | None = None

    @property
    def n_sensors(self) -> int:
        return int(self.G.shape[0])

    @property
    def n_sources(self) -> int:
        return int(self.G.shape[1])

    @property
    def content_sha256(self) -> str:
        return sha256_payload(
            {
                "G": np.asarray(self.G, dtype=float).round(8).tolist(),
                "sources": np.asarray(self.source_positions_m, dtype=float).round(6).tolist(),
                "sensors": np.asarray(self.sensor_positions_m, dtype=float).round(6).tolist(),
                "geometry": self.geometry_class,
            }
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "geometry_class": self.geometry_class,
            "n_sensors": self.n_sensors,
            "n_sources": self.n_sources,
            "fidelity": self.fidelity,
            "physical_validation": False,
            "content_sha256": self.content_sha256,
            "notes": list(self.notes or []),
        }


def _fibonacci_sphere(n: int, radius: float, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Golden-section sphere, jittered slightly so tests are seeded.
    i = np.arange(n, dtype=float)
    phi = np.arccos(1.0 - 2.0 * (i + 0.5) / n)
    theta = np.pi * (1.0 + 5 ** 0.5) * i
    x = radius * np.cos(theta) * np.sin(phi)
    y = radius * np.sin(theta) * np.sin(phi)
    z = radius * np.cos(phi)
    pts = np.stack([x, y, z], axis=1)
    pts += 0.002 * rng.standard_normal(pts.shape)
    pts *= radius / np.clip(np.linalg.norm(pts, axis=1, keepdims=True), 1e-9, None)
    return pts


def _ten_twenty(radius: float) -> tuple[np.ndarray, list[str]]:
    names = [
        "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
        "T7", "C3", "Cz", "C4", "T8",
        "P7", "P3", "Pz", "P4", "P8",
        "O1", "O2", "A1", "A2",
    ]
    # Rough spherical 10-20 in radians (declination, azimuth).
    layout = {
        "Fp1": (70, 95), "Fp2": (70, -95),
        "F7": (50, 125), "F3": (45, 60), "Fz": (45, 0), "F4": (45, -60), "F8": (50, -125),
        "T7": (0, 180), "C3": (0, 90), "Cz": (90, 0), "C4": (0, -90), "T8": (0, -180),
        "P7": (-50, 125), "P3": (-45, 60), "Pz": (-45, 0), "P4": (-45, -60), "P8": (-50, -125),
        "O1": (-70, 95), "O2": (-70, -95),
        "A1": (-10, 180), "A2": (-10, -180),
    }
    pts = []
    for name in names:
        elev, az = layout[name]
        e = np.radians(elev)
        a = np.radians(az)
        # Treat Cz as north pole-ish: elev 90 → z=r
        x = radius * np.cos(e) * np.sin(a)
        y = radius * np.cos(e) * np.cos(a)
        z = radius * np.sin(e)
        pts.append((x, y, z))
    arr = np.asarray(pts, dtype=float)
    arr *= radius / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9, None)
    return arr, names


def _legendre_lead(sensor: np.ndarray, source: np.ndarray, n_terms: int, radii: dict[str, float]) -> float:
    """Truncated radial-dipole 3-sphere series (Rush–Driscoll style, estimated)."""

    r_scalp = radii["scalp"]
    r_brain = radii["brain"]
    r_s = np.linalg.norm(source)
    r_e = np.linalg.norm(sensor)
    if r_s < 1e-9 or r_e < 1e-9:
        return 0.0
    cosg = float(np.clip(np.dot(sensor, source) / (r_e * r_s), -1.0, 1.0))
    # Recurrence for P_n
    p_nm1 = 1.0
    p_n = cosg
    acc = 0.0
    skull_ratio = 0.0125
    for n in range(1, int(n_terms) + 1):
        if n == 1:
            p = p_n
        else:
            p = ((2 * n - 1) * cosg * p_n - (n - 1) * p_nm1) / n
            p_nm1, p_n = p_n, p
        # Crude 3-shell attenuation ~ n-dependent skull filter.
        atten = ((r_s / r_brain) ** n) * ((r_brain / r_scalp) ** (n + 1))
        atten /= 1.0 + (n * (n + 1) * (1.0 - skull_ratio))
        acc += ((2 * n + 1) / n) * atten * p
    return float(acc / (2.0 * np.pi * r_scalp ** 2))


def build_analytic_lead_field(
    n_sources: int = 48,
    seed: int = 0,
    n_terms: int = 20,
    n_sensors: int | None = None,
) -> LeadField:
    radii = {"scalp": 0.090, "skull": 0.085, "brain": 0.080}
    sensors, names = _ten_twenty(radii["scalp"])
    if n_sensors is not None:
        sensors = sensors[: int(n_sensors)]
        names = names[: int(n_sensors)]
    sources = _fibonacci_sphere(int(n_sources), radii["brain"] * 0.92, seed=seed)
    G = np.zeros((len(sensors), len(sources)))
    for i, el in enumerate(sensors):
        for j, src in enumerate(sources):
            G[i, j] = _legendre_lead(el, src, n_terms, radii)
    # Column-normalise so inverse methods are comparable.
    G /= np.clip(np.linalg.norm(G, axis=0, keepdims=True), 1e-12, None)
    return LeadField(
        G=G,
        source_positions_m=sources,
        sensor_positions_m=sensors,
        sensor_names=names,
        notes=[
            "analytic concentric 3-sphere; not individual MRI",
            "fidelity=estimated",
            "physical_validation=false",
        ],
    )


def project_sources(
    lead_field: LeadField,
    x: np.ndarray,
    noise_std_uv: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    sources = np.asarray(x, dtype=float)
    if sources.ndim == 1:
        sources = sources[None, :]
    if sources.shape[1] != lead_field.n_sources and sources.shape[0] == lead_field.n_sources:
        sources = sources.T
    y = sources @ lead_field.G.T
    if noise_std_uv:
        rng = np.random.default_rng(int(seed))
        y = y + noise_std_uv * rng.standard_normal(y.shape)
    if np.asarray(x).ndim == 1:
        return y[0]
    return y


def declared_head_geometry() -> dict[str, Any]:
    field = build_analytic_lead_field(n_sources=24, seed=0, n_terms=8)
    return {
        "radii_m": {"scalp": 0.090, "skull": 0.085, "brain": 0.080},
        "electrodes": [
            {"name": n, "position_m": p.tolist()}
            for n, p in zip(field.sensor_names, field.sensor_positions_m)
        ],
        "sources": field.source_positions_m.tolist(),
        "geometry_class": "analytic_3sphere",
        "fidelity": "estimated",
        "physical_validation": False,
    }
