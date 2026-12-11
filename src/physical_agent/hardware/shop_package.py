"""Local shop-package zip for Studio / campaigns.

Writes under the session or campaign workspace and zips JSON/Markdown
handoff files. Mesh payloads are omitted from the hosted download.

Large tessellation dumps (assembly.json with display meshes, STL, STEP)
are omitted from the zip when they exceed ``MAX_FILE_BYTES`` so a download
stays within the download limits. The omitted names are
listed in ``SKIPPED.txt``.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import zipfile
from pathlib import Path
from typing import Any

#: Keep hosted downloads within the supported file and archive limits.
MAX_ZIP_BYTES = 8 * 1024 * 1024
MAX_FILE_BYTES = 512 * 1024
_SKIP_SUFFIXES = {".stl", ".step", ".stp", ".png", ".jpg"}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _should_omit(path: Path, data: bytes) -> str | None:
    if path.suffix.lower() in _SKIP_SUFFIXES:
        return f"omitted {path.name}: mesh/binary suffix (export STEP/STL separately)"
    if len(data) > MAX_FILE_BYTES:
        return (
            f"omitted {path.name}: {len(data)} bytes > {MAX_FILE_BYTES} "
            "(hosted download size limit)"
        )
    return None


@gated("physical_agent.hardware.shop_package.zip_shop_directory")
def zip_shop_directory(
    source_dir: Path | str,
    zip_path: Path | str,
) -> dict[str, Any]:
    """Zip an existing shop directory with size caps. Local disk only."""

    source = Path(source_dir)
    target = Path(zip_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.is_dir():
        return {
            "ok": False,
            "error": f"shop directory does not exist: {source}",
            "physical_validation": False,
            "recovery_options": ["export_assembly_build_package first"],
        }

    included: list[str] = []
    skipped: list[str] = []
    total = 0
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(source).as_posix()
            data = path.read_bytes()
            reason = _should_omit(path, data)
            if reason:
                skipped.append(reason)
                continue
            if total + len(data) > MAX_ZIP_BYTES:
                skipped.append(
                    f"omitted {rel}: zip would exceed {MAX_ZIP_BYTES} bytes"
                )
                continue
            zf.writestr(rel, data)
            included.append(rel)
            total += len(data)
        if skipped:
            zf.writestr("SKIPPED.txt", "\n".join(skipped) + "\n")
            included.append("SKIPPED.txt")

    payload = target.read_bytes()
    return {
        "ok": True,
        "path": str(target.resolve()),
        "bytes": len(payload),
        "sha256": _sha256_bytes(payload),
        "included": included,
        "skipped": skipped,
        "physical_validation": False,
        "storage": "local_disk",
        "note": (
            "Large meshes are omitted "
            "from the download."
        ),
    }


@gated("physical_agent.hardware.shop_package.write_and_zip_shop_package")
def write_and_zip_shop_package(
    assembly: Any,
    output_dir: Path | str,
    *,
    design_sha256: str = "",
    requirements: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Write the hashed shop package and a capped zip beside it.

    ``include_balance`` is always false here: a download must not start a
    MuJoCo run on the small hosted VM.
    """

    from .assembly_build import write_assembly_build_package

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    zip_path = output.parent / f"{output.name}.zip"
    meta_path = output.parent / f"{output.name}.meta.json"
    if (
        design_sha256
        and zip_path.is_file()
        and meta_path.is_file()
    ):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
        if meta.get("design_sha256") == design_sha256 and meta.get("ok"):
            return {
                **meta,
                "ok": True,
                "cached": True,
                "path": str(zip_path.resolve()),
                "physical_validation": False,
            }

    written = write_assembly_build_package(
        assembly,
        output,
        balance=None,
        requirements=requirements,
    )
    zipped = zip_shop_directory(output, zip_path)
    meta = {
        "ok": bool(zipped.get("ok")),
        "schema": "franklin.shop_package_zip.v1",
        "design_sha256": design_sha256,
        "package": {
            "output_dir": written.get("output_dir"),
            "build_ready": (written.get("manifest") or {}).get("build_ready"),
            "fab_ready": (written.get("manifest") or {}).get("fab_ready"),
            "artifact_sha256": (written.get("manifest") or {}).get("artifact_sha256"),
        },
        "zip": {k: v for k, v in zipped.items() if k != "ok"},
        "path": zipped.get("path"),
        "bytes": zipped.get("bytes"),
        "sha256": zipped.get("sha256"),
        "cached": False,
        "physical_validation": False,
        "storage": "local_disk",
    }
    meta_path.write_text(
        json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return meta


@gated("physical_agent.hardware.shop_package.zip_existing_kit_dir")
def zip_existing_kit_dir(
    kit_dir: Path | str,
    zip_path: Path | str,
) -> dict[str, Any]:
    """Zip a prompt→fab_ready kit directory already on disk. No recompute."""

    return zip_shop_directory(kit_dir, zip_path)


__all__ = [
    "MAX_FILE_BYTES",
    "MAX_ZIP_BYTES",
    "write_and_zip_shop_package",
    "zip_existing_kit_dir",
    "zip_shop_directory",
]
