"""CAD handoff file-type registration (extensions + MIME).

STEP / STL / DXF share one map so Studio downloads, artifact stores, and
export surfaces stay consistent. Import is STEP/STL plus DXF profiles
(padded into a thin custom part; not a solid B-rep).

Registered MIME for ``.dxf`` is ``image/vnd.dxf`` (IANA). ``application/dxf``
is accepted as an alias when matching Content-Type headers.
"""

from __future__ import annotations

import mimetypes
from pathlib import Path

# Primary MIME per extension (served on download / artifact put).
CAD_MIME_TYPES: dict[str, str] = {
    ".step": "model/step",
    ".stp": "model/step",
    ".stl": "model/stl",
    ".dxf": "image/vnd.dxf",
}

# Aliases that may appear on uploads or external tools.
CAD_MIME_ALIASES: dict[str, str] = {
    "application/dxf": "image/vnd.dxf",
    "application/x-dxf": "image/vnd.dxf",
    "image/x-dxf": "image/vnd.dxf",
    "application/step": "model/step",
    "application/x-step": "model/step",
    "application/sla": "model/stl",
    "model/x.stl-binary": "model/stl",
    "model/x.stl-ascii": "model/stl",
}

IMPORTABLE_CAD_EXTENSIONS: tuple[str, ...] = (".step", ".stp", ".stl", ".dxf")
EXPORTABLE_CAD_EXTENSIONS: tuple[str, ...] = (".step", ".stp", ".stl", ".dxf")

# Formats Franklin can author as downloadable handoffs today.
EXPORT_FORMATS: frozenset[str] = frozenset({"step", "stl", "dxf"})


def _register_mimetypes() -> None:
    for suffix, mime in CAD_MIME_TYPES.items():
        mimetypes.add_type(mime, suffix, strict=False)


_register_mimetypes()


def normalize_cad_mime(media_type: str | None) -> str | None:
    """Map a Content-Type / MIME string to the canonical CAD MIME, if known."""

    if not media_type:
        return None
    base = media_type.split(";", 1)[0].strip().lower()
    if base in CAD_MIME_TYPES.values():
        return base
    return CAD_MIME_ALIASES.get(base)


def mime_for_path(path: str | Path) -> str:
    """Return the registered MIME for a CAD path, else octet-stream."""

    suffix = Path(path).suffix.lower()
    return CAD_MIME_TYPES.get(suffix, "application/octet-stream")


def cad_format_for_path(path: str | Path) -> str | None:
    """Return ``step`` / ``stl`` / ``dxf`` for a known CAD suffix, else None."""

    suffix = Path(path).suffix.lower()
    if suffix in {".step", ".stp"}:
        return "step"
    if suffix == ".stl":
        return "stl"
    if suffix == ".dxf":
        return "dxf"
    return None


def is_importable_cad(path: str | Path) -> bool:
    return Path(path).suffix.lower() in IMPORTABLE_CAD_EXTENSIONS


def is_exportable_cad(path: str | Path) -> bool:
    return Path(path).suffix.lower() in EXPORTABLE_CAD_EXTENSIONS


__all__ = [
    "CAD_MIME_ALIASES",
    "CAD_MIME_TYPES",
    "EXPORT_FORMATS",
    "EXPORTABLE_CAD_EXTENSIONS",
    "IMPORTABLE_CAD_EXTENSIONS",
    "cad_format_for_path",
    "is_exportable_cad",
    "is_importable_cad",
    "mime_for_path",
    "normalize_cad_mime",
]
