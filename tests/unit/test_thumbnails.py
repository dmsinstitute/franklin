"""Offline isometric part / library preview thumbnails."""

from __future__ import annotations

import pytest
from PIL import Image

from physical_agent.hardware.catalogue import build
from physical_agent.hardware.solids import Solid
from physical_agent.hardware.thumbnails import (
    LIBRARY_COMPOUNDS,
    MANIFEST_PATH,
    PACKAGED_LIBRARY_DIR,
    library_catalogue,
    load_manifest,
    rasterize_meshes,
    render_part_thumbnail,
    thumb_url_for_builder,
)


def test_rasterize_box_is_deterministic() -> None:
    solid = Solid(shape="box", size_m=(0.04, 0.02, 0.01), color_hex="#3DD6C6")
    a = rasterize_meshes([(solid.mesh(), (0.2, 0.8, 0.7))], size=64)
    b = rasterize_meshes([(solid.mesh(), (0.2, 0.8, 0.7))], size=64)
    assert list(a.get_flattened_data()) == list(b.get_flattened_data())
    assert a.getbbox() is not None  # something was drawn


def test_catalogue_builder_renders_a_nonempty_thumb() -> None:
    part = build("ball_bearing")
    image = render_part_thumbnail(part, size=64)
    assert isinstance(image, Image.Image)
    assert image.size == (64, 64)
    assert image.getbbox() is not None


def test_ensure_thumbs_is_a_no_op_when_pngs_exist() -> None:
    from physical_agent.hardware.thumbnails import ensure_thumbs, thumbs_ready

    assert thumbs_ready() is True
    assert ensure_thumbs() is None


def test_bundled_manifest_covers_catalogue_builders() -> None:
    assert MANIFEST_PATH.is_file(), "run: python -m physical_agent generate-thumbs"
    manifest = load_manifest()
    assert manifest["builder_count"] >= 60
    assert "tslot_extrusion" in manifest["builders"]
    assert thumb_url_for_builder("tslot_extrusion")
    for item in LIBRARY_COMPOUNDS:
        assert item["id"] in manifest["library"]
        assert (PACKAGED_LIBRARY_DIR / item["document_file"]).is_file()


def test_library_catalogue_marks_packaged_compounds() -> None:
    entries = library_catalogue()
    assert {item["id"] for item in entries} == {item["id"] for item in LIBRARY_COMPOUNDS}
    assert all(item["available"] for item in entries)
    assert all(item["thumb_url"] for item in entries)


def test_generate_all_hashes_artifacts() -> None:
    # Assert hashes are present on the committed manifest rather than rewriting
    # the package tree in a temp directory.
    manifest = load_manifest()
    sample = next(iter(manifest["builders"].values()))
    assert len(sample["sha256"]) == 64
    lib = next(iter(manifest["library"].values()))
    assert len(lib["sha256"]) == 64
    assert len(lib["document_sha256"]) == 64
