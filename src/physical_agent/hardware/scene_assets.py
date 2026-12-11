"""Compact binary transport for static Design Studio display geometry.

The editor's source geometry remains Python/CAD data. This format is only a
runtime delivery representation: per-chunk positions are quantized to unsigned
16-bit coordinates inside their local bounds, normals use signed 16-bit values,
and indices use the smallest safe width. It preserves the rendered appearance
while avoiding JSON number/object overhead and triangle vertex duplication.
"""

from __future__ import annotations

import io
import struct
from typing import Any

MAGIC = b"FSC1"
HEADER = struct.Struct("<IIBBH6f3B")


def _rgb(value: str) -> tuple[int, int, int]:
    text = str(value or "#808080").lstrip("#")
    if len(text) != 6:
        text = "808080"
    try:
        return tuple(int(text[index:index + 2], 16) for index in (0, 2, 4))
    except ValueError:
        return (128, 128, 128)


def _bounds(vertices: list[list[float] | tuple[float, ...]]) -> tuple[list[float], list[float]]:
    low = [min(float(vertex[index]) for vertex in vertices) for index in range(3)]
    high = [max(float(vertex[index]) for vertex in vertices) for index in range(3)]
    return low, high


def encode_scene_solids(solids: list[dict[str, Any]]) -> bytes:
    """Encode painted scene chunks into the ``FSC1`` runtime format."""

    output = io.BytesIO()
    chunks = [item for item in solids if item.get("vertices") and item.get("triangles")]
    output.write(MAGIC)
    output.write(struct.pack("<I", len(chunks)))
    for solid in chunks:
        vertices = [list(map(float, vertex)) for vertex in solid["vertices"]]
        triangles = [tuple(map(int, triangle)) for triangle in solid["triangles"]]
        normals = solid.get("normals") or []
        has_normals = len(normals) == len(vertices)
        low, high = _bounds(vertices)
        index_width = 2 if len(vertices) <= 65535 else 4
        material = str(solid.get("material") or "unknown").encode("utf-8")
        if len(material) > 65535:
            material = material[:65535]
        output.write(
            HEADER.pack(
                len(vertices),
                len(triangles) * 3,
                index_width,
                1 if has_normals else 0,
                len(material),
                *low,
                *high,
                *_rgb(str(solid.get("color_hex") or "#808080")),
            )
        )
        output.write(material)
        spans = [high[index] - low[index] for index in range(3)]
        for vertex in vertices:
            for index in range(3):
                normalized = 0.0 if spans[index] <= 1e-15 else (
                    (vertex[index] - low[index]) / spans[index]
                )
                output.write(struct.pack("<H", max(0, min(65535, round(normalized * 65535)))))
        if has_normals:
            for normal in normals:
                for value in normal:
                    output.write(struct.pack("<h", max(-32767, min(32767, round(float(value) * 32767)))))
        for triangle in triangles:
            for index in triangle:
                output.write(struct.pack("<H" if index_width == 2 else "<I", index))
    return output.getvalue()


__all__ = ["MAGIC", "encode_scene_solids"]
