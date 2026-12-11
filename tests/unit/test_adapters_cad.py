from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from physical_agent.adapters.cad import (
    AnalyticCadAdapter,
    CadBackendUnavailable,
    CadPartRequest,
    CadQueryAdapter,
    boxes_to_ascii_stl,
    standard_part_request,
)
from physical_agent.adapters.types import Vector3


@pytest.mark.parametrize(
    ("part_kind", "expected_facets"),
    [
        ("frame", 12),
        ("rail", 12),
        ("carriage", 12),
        ("bracket", 24),
    ],
)
def test_analytic_cad_generates_canonical_valid_ascii_stl(
    part_kind: str,
    expected_facets: int,
) -> None:
    adapter = AnalyticCadAdapter()
    request = standard_part_request(part_kind, seed=42018)  # type: ignore[arg-type]
    first = adapter.generate(request)
    second = adapter.generate(request)

    assert first.stl_ascii == second.stl_ascii
    assert first.mesh_sha256 == second.mesh_sha256
    assert first.stl_ascii.startswith(f"solid printer_axis_{part_kind}\n")
    assert first.stl_ascii.endswith(f"endsolid printer_axis_{part_kind}\n")
    assert first.stl_ascii.count("facet normal") == expected_facets
    assert first.stl_ascii.count("outer loop") == expected_facets
    assert first.stl_ascii.count("vertex ") == expected_facets * 3
    assert first.manifest["units"] == {
        "internal_length": "m",
        "mesh_length": "m",
    }
    assert first.manifest["seed"] == 42018


def test_cad_artifact_writes_only_bounded_manifest_and_mesh(tmp_path: Path) -> None:
    artifact = AnalyticCadAdapter().generate(
        CadPartRequest(
            part_id="fixture-frame",
            part_kind="frame",
            dimensions_m=Vector3(0.2, 0.02, 0.02),
        )
    )
    mesh_path, manifest_path = artifact.write_to(tmp_path / "cad")
    assert mesh_path.read_text(encoding="ascii") == artifact.stl_ascii
    assert manifest_path.read_text(encoding="utf-8") == artifact.manifest_json()
    with pytest.raises(ValueError, match="part_id"):
        CadPartRequest(
            part_id="../escape",
            part_kind="frame",
            dimensions_m=Vector3(1, 1, 1),
        )


def test_ascii_stl_refuses_empty_geometry() -> None:
    with pytest.raises(ValueError, match="at least one primitive"):
        boxes_to_ascii_stl("empty", ())


def test_cadquery_import_is_lazy_and_failure_is_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    def unavailable(name: str) -> object:
        calls.append(name)
        raise ImportError(name)

    monkeypatch.setattr(importlib, "import_module", unavailable)
    adapter = CadQueryAdapter("cadquery_missing_for_test")
    assert calls == []
    with pytest.raises(CadBackendUnavailable, match="optional"):
        adapter.generate(standard_part_request("frame"))
    assert calls == ["cadquery_missing_for_test"]

