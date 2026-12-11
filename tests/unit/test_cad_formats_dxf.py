"""CAD file-type registration and DXF export handoff surfaces."""

from __future__ import annotations

from pathlib import Path

import pytest

from physical_agent.hardware.cad_formats import (
    CAD_MIME_TYPES,
    EXPORT_FORMATS,
    EXPORTABLE_CAD_EXTENSIONS,
    IMPORTABLE_CAD_EXTENSIONS,
    cad_format_for_path,
    is_exportable_cad,
    is_importable_cad,
    mime_for_path,
    normalize_cad_mime,
)
from physical_agent.hardware.editor import EditSession, EditorError
from physical_agent.hardware.samples import build_sample


def test_cad_format_registry_includes_dxf() -> None:
    assert ".dxf" in CAD_MIME_TYPES
    assert CAD_MIME_TYPES[".dxf"] == "image/vnd.dxf"
    assert CAD_MIME_TYPES[".step"] == "model/step"
    assert CAD_MIME_TYPES[".stl"] == "model/stl"
    assert "dxf" in EXPORT_FORMATS
    assert ".dxf" in EXPORTABLE_CAD_EXTENSIONS
    assert ".dxf" not in IMPORTABLE_CAD_EXTENSIONS
    assert mime_for_path("profiles.dxf") == "image/vnd.dxf"
    assert mime_for_path(Path("a/b/c.DXF")) == "image/vnd.dxf"
    assert cad_format_for_path("out.dxf") == "dxf"
    assert is_exportable_cad("out.dxf")
    assert not is_importable_cad("out.dxf")
    assert normalize_cad_mime("application/dxf") == "image/vnd.dxf"
    assert normalize_cad_mime("image/vnd.dxf") == "image/vnd.dxf"
    assert normalize_cad_mime("text/plain") is None


def test_editor_rejects_dxf_import(tmp_path: Path) -> None:
    target = tmp_path / "blank.dxf"
    target.write_text("0\nSECTION\n2\nENTITIES\n0\nENDSEC\n0\nEOF\n", encoding="ascii")
    session = EditSession()
    with pytest.raises(EditorError, match="cannot import.*\\.dxf"):
        session.import_geometry(str(target))


def test_export_assembly_dxf_declares_estimated_fidelity(tmp_path: Path) -> None:
    from physical_agent.hardware.cad_export import export_assembly_dxf

    assembly = build_sample("desk")
    target = tmp_path / "profiles.dxf"
    result = export_assembly_dxf(assembly, target)
    assert result["ok"] is True
    assert result["format"] == "dxf"
    assert result["mime_type"] == "image/vnd.dxf"
    assert result["fidelity"] == "estimated"
    assert result["physical_validation"] is False
    assert target.is_file()
    text = target.read_text(encoding="ascii")
    assert "ENTITIES" in text and "EOF" in text


def test_export_assembly_dxf_empty_assembly_fails(tmp_path: Path) -> None:
    from physical_agent.hardware.cad_export import export_assembly_dxf

    with pytest.raises(ValueError, match="empty assembly"):
        export_assembly_dxf(EditSession().assembly, tmp_path / "x.dxf")


def test_design_session_export_dxf(tmp_path: Path) -> None:
    from physical_agent.hardware.design_session import DesignSession

    session = DesignSession(
        "design-dxf-test",
        tmp_path,
        editor=EditSession.from_sample("desk"),
        sample="desk",
    )
    out = session.export_dxf()
    assert out["ok"] is True
    assert out["session_id"] == "design-dxf-test"
    assert out["fidelity"] == "estimated"
    assert out["physical_validation"] is False
    assert Path(out["path"]).is_file()
    assert Path(out["path"]).suffix == ".dxf"
    assert any(call.tool == "export_design_dxf" for call in session.calls)


def test_design_session_export_dxf_empty_fails(tmp_path: Path) -> None:
    from physical_agent.hardware.design_session import DesignSession

    session = DesignSession("design-dxf-empty", tmp_path)
    with pytest.raises(EditorError, match="empty"):
        session.export_dxf()
