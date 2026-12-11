"""Inspectable geometry of the semantic manifold M.

Abstractions: manifold, metric, distance, tangent vectors, trajectories,
vector fields, attractors, basins, separatrices, stable/unstable manifolds,
eigenmodes, reachable sets, heteroclinic connections.

The MVP chart is a low-dimensional Euclidean space plus a 1-D periodic
field grid. Poincaré-disk layout of FEL is a *view*, not a claim that M
is hyperbolic. Cauchy / Ricci-CD stay missing (see rewrite_space).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .types import FieldEnvError, sha256_payload


class ManifoldChart(BaseModel):
    """Finite chart of M used by the environment."""

    model_config = ConfigDict(extra="forbid")

    dim: int = Field(default=8, ge=2, le=32)
    grid_n: int = Field(default=64, ge=8, le=256)
    metric: str = "euclidean"
    seed: int = 0
    physical_validation: bool = False

    @model_validator(mode="after")
    def _honest(self) -> ManifoldChart:
        if self.physical_validation:
            raise FieldEnvError(
                "physical_validation_refused",
                "a semantic-manifold chart cannot claim physical_validation",
            )
        if self.metric not in {"euclidean", "declared_poincare_view"}:
            raise FieldEnvError("unknown_metric", f"unsupported metric {self.metric}")
        return self


def concept_coordinates(concept_ids: list[str], *, dim: int, seed: int) -> dict[str, np.ndarray]:
    """Deterministic embedding: hashed directions, mild repulsion.

    Nearby names that share a prefix sit closer. Not learned from a brain.
    """

    rng = np.random.default_rng(seed)
    coords: dict[str, np.ndarray] = {}
    for ident in concept_ids:
        h = abs(hash(f"{seed}:{ident}")) % (2 ** 31)
        local = np.random.default_rng(h).standard_normal(dim)
        local = local / (np.linalg.norm(local) + 1e-9)
        jitter = 0.08 * rng.standard_normal(dim)
        coords[ident] = local + jitter
    # One relaxation step so siblings of a shared prefix cluster.
    prefixes: dict[str, list[str]] = {}
    for ident in concept_ids:
        prefixes.setdefault(ident.split("_")[0], []).append(ident)
    for group in prefixes.values():
        if len(group) < 2:
            continue
        mean = np.mean([coords[i] for i in group], axis=0)
        for ident in group:
            coords[ident] = 0.65 * coords[ident] + 0.35 * mean
    return coords


def site_for_vector(z: np.ndarray, *, n: int) -> int:
    """Map a manifold vector to a grid site on the circle."""

    angle = float(np.arctan2(z[1] if z.size > 1 else 0.0, z[0]))
    t = (angle + np.pi) / (2.0 * np.pi)
    return int(np.clip(round(t * n) % n, 0, n - 1))


def bump(n: int, site: int, *, width: float = 2.4, amp: float = 1.0) -> np.ndarray:
    idx = np.arange(n)
    d = np.minimum(np.abs(idx - site), n - np.abs(idx - site))
    return amp * np.exp(-(d ** 2) / (2.0 * width ** 2))


def distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def tangent(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)
    n = np.linalg.norm(d)
    if n < 1e-12:
        return np.zeros_like(d)
    return d / n


def barrier_along_path(
    field_u: np.ndarray,
    site_a: int,
    site_b: int,
) -> dict[str, Any]:
    """Discrete barrier: min activation along the shorter arc A→B."""

    n = int(field_u.size)
    d = (site_b - site_a) % n
    if d > n // 2:
        d = d - n
    steps = abs(d)
    if steps == 0:
        return {"min_u": float(field_u[site_a]), "max_u": float(field_u[site_a]),
                "barrier": 0.0, "sites": [site_a]}
    sign = 1 if d > 0 else -1
    sites = [(site_a + sign * k) % n for k in range(steps + 1)]
    vals = [float(field_u[s]) for s in sites]
    return {
        "min_u": min(vals),
        "max_u": max(vals),
        "barrier": float(max(vals) - min(vals)),
        "sites": sites,
        "note": "grid-arc proxy; not a Riemannian geodesic",
    }


def attractors_from_flow(
    backend: Any,
    *,
    starts: int = 12,
    steps: int = 80,
    dt: float = 0.08,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Cluster endpoints of unforced trajectories. Estimated, not measured."""

    rng = np.random.default_rng(seed)
    ends: list[np.ndarray] = []
    for i in range(starts):
        u = backend.reset(seed + 17 * i)
        drive = np.zeros_like(u) if u.ndim == 1 else np.zeros(u.size)
        # Drive length may differ from state (oscillator).
        if drive.size != u.size:
            drive = np.zeros(u.size)
        for _ in range(steps):
            d = drive
            if d.size != u.size:
                d = np.zeros(u.size)
                d[: min(d.size, 1)] = 0.0
            try:
                result = backend.step(u, dt=dt, drive=np.zeros(getattr(backend, "n", u.size)))
            except Exception:
                # Oscillator / VF have different drive widths; zero-pad.
                drv = np.zeros(getattr(backend, "n", min(64, u.size)))
                result = backend.step(u, dt=dt, drive=drv)
            u = result.u
        ends.append(np.asarray(u, dtype=np.float64).ravel())
    clusters: list[list[np.ndarray]] = []
    for e in ends:
        placed = False
        for cluster in clusters:
            if distance(e, cluster[0]) < 0.35:
                cluster.append(e)
                placed = True
                break
        if not placed:
            clusters.append([e])
    out = []
    for i, cluster in enumerate(clusters):
        mean = np.mean(cluster, axis=0)
        out.append({
            "id": f"attr_{i}",
            "site": int(np.argmax(np.abs(mean))) if mean.size else 0,
            "radius": float(np.mean([distance(p, mean) for p in cluster])),
            "count": len(cluster),
            "evidence": "estimated",
        })
    _ = rng  # seed consumed for reproducibility of reset path
    return out


def eigenmodes(backend: Any, u: np.ndarray, *, k: int = 6) -> dict[str, Any]:
    """Leading eigenpairs of the linearized field. Computed, not measured."""

    j = np.asarray(backend.jacobian(u), dtype=np.float64)
    vals, vecs = np.linalg.eig(j)
    order = np.argsort(np.real(vals))[::-1]
    take = order[: min(k, vals.size)]
    modes = []
    for idx in take:
        modes.append({
            "lambda_real": float(np.real(vals[idx])),
            "lambda_imag": float(np.imag(vals[idx])),
            "unstable": bool(np.real(vals[idx]) > 0),
            "abs_max_site": int(np.argmax(np.abs(vecs[:, idx]))),
        })
    return {
        "modes": modes,
        "evidence": "computed",
        "physical_validation": False,
        "digest": sha256_payload({"evals": np.real(vals[take]).round(6).tolist()}),
    }


def reachable_sites(u: np.ndarray, *, threshold: float = 0.35) -> list[int]:
    return [int(i) for i, v in enumerate(np.asarray(u).ravel()) if float(v) >= threshold]


def working_memory_bumps(u: np.ndarray, *, threshold: float = 0.45) -> list[dict[str, Any]]:
    """Active WM is a region of field state, not a separate list."""

    x = np.asarray(u, dtype=np.float64).ravel()
    n = x.size
    bumps = []
    for i in range(n):
        left, right = x[(i - 1) % n], x[(i + 1) % n]
        if x[i] >= threshold and x[i] >= left and x[i] >= right:
            bumps.append({"site": i, "u": float(x[i])})
    return bumps


def geometry_snapshot(
    *,
    chart: ManifoldChart,
    u: np.ndarray,
    backend: Any,
    concept_sites: dict[str, int],
    coords: dict[str, np.ndarray],
    query_a: str | None = None,
    query_b: str | None = None,
    query_property: str | None = None,
) -> dict[str, Any]:
    u = np.asarray(u, dtype=np.float64).ravel()
    payload: dict[str, Any] = {
        "chart": chart.model_dump(mode="json"),
        "metric": chart.metric,
        "distance_model": "euclidean_on_chart",
        "attractors": [
            {
                "id": f"bump_{row['site']}",
                "site": row["site"],
                "u": row["u"],
                "evidence": "estimated",
                "note": "local maxima of u; flow clustering is available via attractors_from_flow",
            }
            for row in working_memory_bumps(u)
        ],
        "eigenmodes": eigenmodes(backend, u) if getattr(backend, "name", "") == "amari" else {"skipped": True},
        "reachable": reachable_sites(u),
        "working_memory": working_memory_bumps(u),
        "vector_field": _sample_vector_field(backend, u),
        "physical_validation": False,
        "missing": [
            "cauchy_completion",
            "ricci_cd",
            "true_stable_manifold_continuation",
            "physical_reservoir_geometry",
        ],
    }
    if query_a and query_a in coords and query_b and query_b in coords:
        payload["nearby"] = {
            "a": query_a,
            "b": query_b,
            "distance": distance(coords[query_a], coords[query_b]),
            "direction": tangent(coords[query_a], coords[query_b]).tolist(),
        }
        if query_a in concept_sites and query_b in concept_sites:
            payload["barrier"] = barrier_along_path(
                u, concept_sites[query_a], concept_sites[query_b]
            )
    if query_property and query_property in coords and query_a and query_a in coords:
        payload["property_direction"] = {
            "from": query_a,
            "property": query_property,
            "direction": tangent(coords[query_a], coords[query_property]).tolist(),
            "distance": distance(coords[query_a], coords[query_property]),
        }
    return payload


def _sample_vector_field(backend: Any, u: np.ndarray, *, count: int = 24) -> list[dict[str, float]]:
    """Arrows from a *copy* of u. Skip backends whose step mutates hidden state."""

    if getattr(backend, "name", "") != "amari":
        return []
    u = np.asarray(u, dtype=np.float64).ravel()
    drive_n = int(getattr(backend, "n", u.size))
    arrows = []
    step = max(1, u.size // count)
    for i in range(0, u.size, step):
        probe = np.array(u, copy=True)
        nxt = backend.step(probe, dt=0.05, drive=np.zeros(drive_n)).u
        nxt = np.asarray(nxt).ravel()
        if nxt.size != probe.size:
            continue
        arrows.append({"i": float(i), "u": float(probe[i]), "du": float(nxt[i] - probe[i])})
        if len(arrows) >= count:
            break
    return arrows


__all__ = [
    "ManifoldChart",
    "attractors_from_flow",
    "barrier_along_path",
    "bump",
    "concept_coordinates",
    "distance",
    "eigenmodes",
    "geometry_snapshot",
    "reachable_sites",
    "site_for_vector",
    "tangent",
    "working_memory_bumps",
]
