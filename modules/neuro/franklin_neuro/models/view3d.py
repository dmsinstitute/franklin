"""Display meshes. Sphere wrap is a cartoon, not anatomy."""

from __future__ import annotations

from typing import Any

import numpy as np


def _grid_xy(grid: int, extent_m: float) -> tuple[np.ndarray, np.ndarray]:
    ax = np.linspace(-0.5 * extent_m, 0.5 * extent_m, grid)
    return np.meshgrid(ax, ax, indexing="xy")


def _normals_from_positions(pos: np.ndarray) -> np.ndarray:
    nrm = pos.copy()
    nrm[..., 2] = 1.0
    lens = np.clip(np.linalg.norm(nrm.reshape(-1, 3), axis=1), 1e-9, None)
    nrm = nrm.reshape(-1, 3) / lens[:, None]
    return nrm.reshape(pos.shape)


def _indices(grid: int) -> tuple[list[int], list[int]]:
    tris: list[int] = []
    lines: list[int] = []
    for y in range(grid - 1):
        for x in range(grid - 1):
            a = y * grid + x
            b = a + 1
            c = a + grid
            d = c + 1
            tris.extend([a, c, b, b, c, d])
            lines.extend([a, b, a, c])
    return tris, lines


def field_display_geometry(
    grid: int,
    dx: float,
    mode: str,
    extent_m: float | None = None,
) -> dict[str, Any]:
    extent = float(extent_m if extent_m is not None else dx * grid)
    xx, yy = _grid_xy(grid, extent)
    zz = np.zeros_like(xx)
    sheet = np.stack([xx, yy, zz], axis=-1)
    # Torus: periodic sheet as a ring
    r0, r1 = 0.55, 0.18
    u = (xx / max(extent, 1e-9) + 0.5) * 2 * np.pi
    v = (yy / max(extent, 1e-9) + 0.5) * 2 * np.pi
    torus = np.stack(
        [
            (r0 + r1 * np.cos(v)) * np.cos(u),
            (r0 + r1 * np.cos(v)) * np.sin(u),
            r1 * np.sin(v),
        ],
        axis=-1,
    )
    # Sphere cartoon (not a folded cortex)
    phi = (yy / max(extent, 1e-9) + 0.5) * np.pi
    th = (xx / max(extent, 1e-9) + 0.5) * 2 * np.pi
    sphere = np.stack(
        [np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)],
        axis=-1,
    )
    tris, lines = _indices(grid)

    def pack(pos: np.ndarray) -> dict[str, list]:
        return {
            "positions": pos.reshape(-1, 3).tolist(),
            "normals": _normals_from_positions(pos).reshape(-1, 3).tolist(),
        }

    return {
        "mode": mode,
        "grid": grid,
        "geometry_class": "periodic_square_sheet",
        "notes": ["sphere wrap is a display cartoon, not a folded cortex"],
        "embeddings": {
            "sheet": pack(sheet),
            "torus": pack(torus),
            "sphere": pack(sphere),
        },
        "indices": {"sheet": tris, "torus": tris, "sphere": tris},
        "line_indices": {"sheet": lines, "torus": lines, "sphere": lines},
        "physical_validation": False,
    }


def field_display_bundle(grid: int = 32, extent_m: float = 0.06) -> dict[str, Any]:
    dx = extent_m / max(grid, 1)
    return {
        "sheet": field_display_geometry(grid, dx, "sheet", extent_m),
        "torus": field_display_geometry(grid, dx, "torus", extent_m),
        "sphere": field_display_geometry(grid, dx, "sphere", extent_m),
        "physical_validation": False,
    }


def _uv_sphere(n: int, radius: float) -> tuple[np.ndarray, np.ndarray, list[int]]:
    u = np.linspace(0, 2 * np.pi, n, endpoint=True)
    v = np.linspace(0, np.pi, n, endpoint=True)
    uu, vv = np.meshgrid(u, v)
    pos = np.stack(
        [radius * np.sin(vv) * np.cos(uu), radius * np.sin(vv) * np.sin(uu), radius * np.cos(vv)],
        axis=-1,
    )
    nrm = pos / max(radius, 1e-9)
    tris: list[int] = []
    for y in range(n - 1):
        for x in range(n - 1):
            a = y * n + x
            b = a + 1
            c = a + n
            d = c + 1
            tris.extend([a, c, b, b, c, d])
    return pos.reshape(-1, 3), nrm.reshape(-1, 3), tris


def head_display_geometry() -> dict[str, Any]:
    scalp_p, scalp_n, scalp_i = _uv_sphere(18, 0.090)
    skull_p, skull_n, skull_i = _uv_sphere(16, 0.085)
    brain_p, brain_n, brain_i = _uv_sphere(14, 0.080)
    from franklin_neuro.forward.analytic_lead_field import declared_head_geometry

    geom = declared_head_geometry()
    def shell(pos, nrm, idx, color, opacity):
        return {
            "positions": pos.tolist(),
            "normals": nrm.tolist(),
            "indices": idx,
            "color": color,
            "opacity": opacity,
        }

    electrodes = [
        {"name": el["name"], "position": el["position_m"], "position_m": el["position_m"]}
        for el in geom["electrodes"]
    ]
    return {
        "shells": {
            "brain": shell(brain_p, brain_n, brain_i, [0.16, 0.62, 0.56], 0.55),
            "skull": shell(skull_p, skull_n, skull_i, [0.45, 0.48, 0.52], 0.22),
            "scalp": shell(scalp_p, scalp_n, scalp_i, [0.70, 0.72, 0.76], 0.18),
        },
        "electrodes": electrodes,
        "sources": geom["sources"],
        "geometry_class": "analytic_3sphere",
        "physical_validation": False,
    }
