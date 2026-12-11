"""Offline isometric part / library preview thumbnails.

Analytic collision meshes are rasterised with a soft z-buffer into small PNGs
bundled under ``static/thumbs/``. Every written file is hashed into
``manifest.json`` — the same artifact discipline as STEP/STL exports.

PartSpec rows (1000+) share silhouettes with catalogue builders and are not
individually rendered; the Studio palette falls back to text when no thumb
exists.
"""

from __future__ import annotations

from ..harness_gate import gated

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from physical_agent.core.primitives import file_hash

from .solids import Mesh, Solid, Transform

THUMBS_DIR = Path(__file__).resolve().parent / "static" / "thumbs"
BUILDERS_DIR = THUMBS_DIR / "builders"
LIBRARY_DIR = THUMBS_DIR / "library"
PACKAGED_LIBRARY_DIR = Path(__file__).resolve().parent / "static" / "library"
MANIFEST_PATH = THUMBS_DIR / "manifest.json"

#: First-class mechanism compounds shown on the Library surface.
LIBRARY_COMPOUNDS: list[dict[str, str]] = [
    {
        "id": "library_linear_axis",
        "name": "Linear axis",
        "description": "Screw-driven carriage on a profiled rail — travel, drive, BOM.",
        "document_file": "library_linear_axis.json",
    },
    {
        "id": "library_driven_pivot",
        "name": "Driven pivot",
        "description": "Revolute stack with NEMA17 direct-drive coupling.",
        "document_file": "library_driven_pivot.json",
    },
    {
        "id": "library_arm",
        "name": "Library arm",
        "description": "Column, revolute joints, and a reach envelope you can check.",
        "document_file": "library_arm.json",
    },
    {
        "id": "library_wrist",
        "name": "Wrist segment",
        "description": "2-DOF pitch/yaw wrist — a limb compound that nests onto an arm.",
        "document_file": "library_wrist.json",
    },
]

_BG = (10, 16, 22, 255)
_ISO = np.array(
    [
        [math.sqrt(2) / 2, -math.sqrt(2) / 2, 0.0],
        [math.sqrt(6) / 6, math.sqrt(6) / 6, -math.sqrt(6) / 3],
        [math.sqrt(3) / 3, math.sqrt(3) / 3, math.sqrt(3) / 3],
    ],
    dtype=float,
)
_LIGHT = np.array([0.35, -0.55, 0.75], dtype=float)
_LIGHT = _LIGHT / np.linalg.norm(_LIGHT)


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    return cleaned or "unnamed"


def _parse_color(color_hex: str) -> tuple[float, float, float]:
    text = (color_hex or "#9AA5AF").lstrip("#")
    if len(text) != 6:
        text = "9AA5AF"
    return (
        int(text[0:2], 16) / 255.0,
        int(text[2:4], 16) / 255.0,
        int(text[4:6], 16) / 255.0,
    )


def _collect_colored_meshes(
    solids: Iterable[Solid],
    *,
    world: Transform | None = None,
) -> list[tuple[Mesh, tuple[float, float, float]]]:
    pieces: list[tuple[Mesh, tuple[float, float, float]]] = []
    for solid in solids:
        mesh = solid.mesh()
        if world is not None:
            mesh = mesh.transformed(world)
        if not mesh.triangles:
            continue
        pieces.append((mesh, _parse_color(solid.color_hex)))
    return pieces


def rasterize_meshes(
    pieces: list[tuple[Mesh, tuple[float, float, float]]],
    *,
    size: int = 128,
    padding: float = 0.12,
) -> Image.Image:
    """Orthographic isometric render of coloured triangle soups."""

    if not pieces:
        image = Image.new("RGBA", (size, size), _BG)
        return image

    all_points = []
    triangles: list[tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float]]] = []
    for mesh, colour in pieces:
        points, faces = mesh.as_arrays()
        if points.size == 0 or faces.size == 0:
            continue
        projected = points @ _ISO.T
        all_points.append(projected)
        for face in faces:
            triangles.append(
                (projected[face[0]], projected[face[1]], projected[face[2]], colour)
            )
    if not all_points:
        return Image.new("RGBA", (size, size), _BG)

    cloud = np.concatenate(all_points, axis=0)
    lo = cloud.min(axis=0)
    hi = cloud.max(axis=0)
    extent = np.maximum(hi - lo, 1e-9)
    span = float(max(extent[0], extent[1]))
    margin = span * padding
    centre = 0.5 * (lo[:2] + hi[:2])
    half = 0.5 * span + margin

    zbuf = np.full((size, size), -np.inf, dtype=np.float64)
    colour_buf = np.zeros((size, size, 3), dtype=np.float64)
    cover = np.zeros((size, size), dtype=bool)

    def to_px(x: float, y: float) -> tuple[float, float]:
        """Projected coordinates to pixels, world up staying up.

        There is no vertical flip here, and there must not be. ``_ISO``'s
        second row carries a negative Z term, so world +Z already projects to
        negative screen y — which, with pixel row 0 at the top of the image, is
        exactly the right way up. Flipping again inverted it: an assembly
        rendered with its feet above its body, which nobody notices on a
        roughly symmetric part thumbnail and is glaring the moment a whole
        machine is drawn. Verified on FQD-1: the torso centroid sits at
        z = 0.280 and a tibia at z = 0.077, and the torso must come out higher.
        """

        px = ((x - centre[0]) / half * 0.5 + 0.5) * (size - 1)
        py = ((y - centre[1]) / half * 0.5 + 0.5) * (size - 1)
        return px, py

    for a, b, c, colour in triangles:
        normal = np.cross(b - a, c - a)
        nlen = float(np.linalg.norm(normal))
        if nlen < 1e-15:
            continue
        n_hat = normal / nlen
        if n_hat[2] <= 0.0:
            continue
        shade = 0.28 + 0.72 * max(0.0, float(np.dot(n_hat, _LIGHT)))
        rgb = (colour[0] * shade, colour[1] * shade, colour[2] * shade)

        zs = (float(a[2]), float(b[2]), float(c[2]))
        p0 = to_px(float(a[0]), float(a[1]))
        p1 = to_px(float(b[0]), float(b[1]))
        p2 = to_px(float(c[0]), float(c[1]))
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-12:
            continue

        i_min_x = int(max(0, math.floor(min(p0[0], p1[0], p2[0]))))
        i_max_x = int(min(size - 1, math.ceil(max(p0[0], p1[0], p2[0]))))
        i_min_y = int(max(0, math.floor(min(p0[1], p1[1], p2[1]))))
        i_max_y = int(min(size - 1, math.ceil(max(p0[1], p1[1], p2[1]))))
        for iy in range(i_min_y, i_max_y + 1):
            for ix in range(i_min_x, i_max_x + 1):
                w0 = (
                    (p1[1] - p2[1]) * (ix - p2[0]) + (p2[0] - p1[0]) * (iy - p2[1])
                ) / denom
                w1 = (
                    (p2[1] - p0[1]) * (ix - p2[0]) + (p0[0] - p2[0]) * (iy - p2[1])
                ) / denom
                w2 = 1.0 - w0 - w1
                if w0 < -1e-5 or w1 < -1e-5 or w2 < -1e-5:
                    continue
                depth = w0 * zs[0] + w1 * zs[1] + w2 * zs[2]
                if depth >= zbuf[iy, ix]:
                    zbuf[iy, ix] = depth
                    colour_buf[iy, ix] = rgb
                    cover[iy, ix] = True

    rgba = np.zeros((size, size, 4), dtype=np.uint8)
    rgba[:, :] = _BG
    rgba[cover, 0] = np.clip(colour_buf[cover, 0] * 255.0, 0, 255).astype(np.uint8)
    rgba[cover, 1] = np.clip(colour_buf[cover, 1] * 255.0, 0, 255).astype(np.uint8)
    rgba[cover, 2] = np.clip(colour_buf[cover, 2] * 255.0, 0, 255).astype(np.uint8)
    rgba[cover, 3] = 255
    return Image.fromarray(rgba, mode="RGBA")


def render_part_thumbnail(part: Any, *, size: int = 128) -> Image.Image:
    """Render a catalogue / printed part from its solids."""

    return rasterize_meshes(_collect_colored_meshes(part.solids), size=size)


def render_assembly_thumbnail(assembly: Any, *, size: int = 192) -> Image.Image:
    """Render every instance of an assembly in world pose."""

    placements = assembly.solve()
    pieces: list[tuple[Mesh, tuple[float, float, float]]] = []
    for item in assembly.instances:
        world = placements.get(item.instance_id)
        if world is None:
            continue
        pieces.extend(_collect_colored_meshes(item.part.solids, world=world))
    return rasterize_meshes(pieces, size=size)


@gated("thumbnails.write_png")
def write_png(image: Image.Image, path: Path) -> dict[str, Any]:
    """Write a PNG and return hashed artifact metadata."""

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)
    return {
        "file": path.name,
        "bytes": path.stat().st_size,
        "sha256": file_hash(path),
        "width": image.width,
        "height": image.height,
    }


def thumb_url_for_builder(builder: str) -> str | None:
    """Public Studio URL when a bundled thumb exists."""

    path = BUILDERS_DIR / f"{_safe_name(builder)}.png"
    if path.is_file():
        return f"/static/thumbs/builders/{path.name}"
    return None


def thumb_url_for_library(compound_id: str) -> str | None:
    path = LIBRARY_DIR / f"{_safe_name(compound_id)}.png"
    if path.is_file():
        return f"/static/thumbs/library/{path.name}"
    return None


def thumbs_ready() -> bool:
    """True when PNG thumbs + packaged library docs are on disk."""

    if not MANIFEST_PATH.is_file() or not BUILDERS_DIR.is_dir():
        return False
    if not any(BUILDERS_DIR.glob("*.png")):
        return False
    for item in LIBRARY_COMPOUNDS:
        if not (LIBRARY_DIR / f"{_safe_name(item['id'])}.png").is_file():
            return False
        if not (PACKAGED_LIBRARY_DIR / item["document_file"]).is_file():
            return False
    return True


def ensure_thumbs(
    *,
    designs_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any] | None:
    """Generate and save PNG previews when missing (or when ``force``).

    Writes ``static/thumbs/builders/*.png``, ``static/thumbs/library/*.png``,
    and ``static/thumbs/manifest.json`` (each file hashed). Returns the
    manifest when generation ran, otherwise ``None``.
    """

    if not force and thumbs_ready():
        return None
    return generate_all(designs_dir=designs_dir)


def load_manifest() -> dict[str, Any]:
    if not MANIFEST_PATH.is_file():
        return {"builders": {}, "library": {}, "note": "missing"}
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def library_catalogue() -> list[dict[str, Any]]:
    """Meta payload for the Studio Library tab."""

    entries: list[dict[str, Any]] = []
    for item in LIBRARY_COMPOUNDS:
        packaged = PACKAGED_LIBRARY_DIR / item["document_file"]
        entries.append(
            {
                "id": item["id"],
                "name": item["name"],
                "description": item["description"],
                "document_file": item["document_file"],
                "available": packaged.is_file(),
                "thumb_url": thumb_url_for_library(item["id"]),
            }
        )
    return entries


@gated("thumbnails.generate_all")
def generate_all(
    *,
    designs_dir: Path | None = None,
    size_builder: int = 128,
    size_library: int = 192,
) -> dict[str, Any]:
    """Build every catalogue/printed thumb plus library compound cards."""

    from .catalogue import CATALOGUE, SAMPLE_ARGUMENTS
    from .document import load_document
    from .printed import PRINTED_PARTS

    BUILDERS_DIR.mkdir(parents=True, exist_ok=True)
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    PACKAGED_LIBRARY_DIR.mkdir(parents=True, exist_ok=True)

    builders: dict[str, Any] = {}
    errors: list[str] = []

    for name in sorted(CATALOGUE):
        try:
            part = CATALOGUE[name](**SAMPLE_ARGUMENTS.get(name, {}))
            image = render_part_thumbnail(part, size=size_builder)
            target = BUILDERS_DIR / f"{_safe_name(name)}.png"
            meta = write_png(image, target)
            meta["builder"] = name
            meta["kind"] = "catalogue"
            meta["url"] = f"/static/thumbs/builders/{target.name}"
            builders[name] = meta
        except Exception as exc:  # noqa: BLE001 — generation must continue
            errors.append(f"{name}: {exc}")

    for name in sorted(PRINTED_PARTS):
        try:
            part = PRINTED_PARTS[name]().part
            image = render_part_thumbnail(part, size=size_builder)
            target = BUILDERS_DIR / f"{_safe_name(name)}.png"
            meta = write_png(image, target)
            meta["builder"] = name
            meta["kind"] = "printed"
            meta["url"] = f"/static/thumbs/builders/{target.name}"
            builders[name] = meta
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc}")

    repo_designs = designs_dir or (
        Path(__file__).resolve().parents[3] / "designs"
    )
    library: dict[str, Any] = {}
    for item in LIBRARY_COMPOUNDS:
        source = repo_designs / item["document_file"]
        if not source.is_file():
            errors.append(f"{item['id']}: missing {source}")
            continue
        packaged = PACKAGED_LIBRARY_DIR / item["document_file"]
        packaged.write_bytes(source.read_bytes())
        document = load_document(packaged)
        image = render_assembly_thumbnail(document.assembly, size=size_library)
        target = LIBRARY_DIR / f"{_safe_name(item['id'])}.png"
        meta = write_png(image, target)
        meta["id"] = item["id"]
        meta["kind"] = "library"
        meta["document_sha256"] = file_hash(packaged)
        meta["url"] = f"/static/thumbs/library/{target.name}"
        library[item["id"]] = meta

    manifest = {
        "schema": "franklin_thumbs_v1",
        "builders": builders,
        "library": library,
        "errors": errors,
        "builder_count": len(builders),
        "library_count": len(library),
    }
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    manifest["manifest_sha256"] = file_hash(MANIFEST_PATH)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


__all__ = [
    "BUILDERS_DIR",
    "LIBRARY_COMPOUNDS",
    "LIBRARY_DIR",
    "MANIFEST_PATH",
    "PACKAGED_LIBRARY_DIR",
    "THUMBS_DIR",
    "ensure_thumbs",
    "generate_all",
    "library_catalogue",
    "load_manifest",
    "rasterize_meshes",
    "render_assembly_thumbnail",
    "render_part_thumbnail",
    "thumb_url_for_builder",
    "thumb_url_for_library",
    "thumbs_ready",
    "write_png",
]
