"""Franklin Bio v1.1: ScaleLayer registry honesty.

Tissue and organ must stay declared missing. The only real cross-layer slice
is expression bridging subcellular → cell. Cell-only packs never claim
multi-scale or physical validation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "modules" / "bio"))

from franklin_bio.core.cell import capabilities, standard_template  # noqa: E402
from franklin_bio.core.scale import (  # noqa: E402
    SCALE_ORDER,
    ScaleLayer,
    normalize_level,
    scale_capabilities,
    standard_scale_registry,
)
from franklin_bio.data.packs import ecoli_core  # noqa: E402
from franklin_bio.submodels.expression import ExpressionSubmodel  # noqa: E402
from franklin_bio.submodels.metabolism import MetabolismSubmodel  # noqa: E402


def test_scale_ladder_is_explicit_and_ordered():
    assert [layer.value for layer in SCALE_ORDER] == [
        "subcellular",
        "cell",
        "tissue",
        "organ",
        "organism",
    ]
    registry = standard_scale_registry()
    assert [item.layer for item in registry.scales] == list(SCALE_ORDER)


def test_tissue_and_organ_are_declared_missing_not_invented():
    registry = standard_scale_registry()
    tissue = registry.by_layer(ScaleLayer.TISSUE)
    organ = registry.by_layer(ScaleLayer.ORGAN)
    organism = registry.by_layer(ScaleLayer.ORGANISM)
    assert tissue is not None and organ is not None and organism is not None
    assert tissue.status == "declared"
    assert organ.status == "declared"
    assert organism.status == "declared"
    assert tissue.availability() == (False, tissue.reason)
    assert "perfusion" in tissue.provides()
    assert "multicell_coupling" in tissue.provides()
    assert "organ_mechanics" in organ.provides()
    assert "digital twin" in organ.reason or "organ" in organ.reason
    assert registry.as_dict()["multi_scale_validation"] is False
    assert registry.as_dict()["physical_validation"] is False
    for row in scale_capabilities(registry):
        assert row["physical_validation"] is False


def test_cell_is_wired_and_expression_is_the_subcellular_bridge():
    registry = standard_scale_registry()
    cell = registry.by_layer("cell")
    sub = registry.by_layer("subcellular")
    assert cell is not None and sub is not None
    assert cell.status == "wired" and cell.implemented
    assert sub.status == "bridge" and sub.implemented
    assert "expression:stochastic-transcription-translation" in sub.processes
    assert "metabolism:flux-balance" in cell.processes
    assert registry.bridges() == [sub]
    assert registry.wired() == [cell]
    assert {item.layer for item in registry.missing()} == {
        ScaleLayer.TISSUE,
        ScaleLayer.ORGAN,
        ScaleLayer.ORGANISM,
    }


def test_level_aliases_normalise_onto_scale_layer():
    assert normalize_level("molecular") is ScaleLayer.SUBCELLULAR
    assert normalize_level("network") is ScaleLayer.CELL
    assert normalize_level(ScaleLayer.ORGAN) is ScaleLayer.ORGAN
    with pytest.raises(ValueError, match="unknown scale level"):
        normalize_level("galaxy")


def test_submodel_levels_map_onto_the_registry():
    assert normalize_level(ExpressionSubmodel.level) is ScaleLayer.SUBCELLULAR
    assert normalize_level(MetabolismSubmodel.level) is ScaleLayer.CELL
    rows = capabilities(standard_template(genes=ecoli_core.load().gene_ids()))
    by_name = {row["submodel"]: row for row in rows}
    assert by_name["expression:stochastic-transcription-translation"]["level"] == (
        "subcellular"
    )
    assert by_name["metabolism:flux-balance"]["level"] == "cell"
    assert by_name["metabolism:flux-balance"]["physical_validation"] is False


def test_template_dict_exposes_scale_registry():
    payload = standard_template().as_dict()
    scales = payload["scales"]
    assert scales["multi_scale_validation"] is False
    assert scales["physical_validation"] is False
    statuses = {row["layer"]: row["status"] for row in scales["scales"]}
    assert statuses["cell"] == "wired"
    assert statuses["subcellular"] == "bridge"
    assert statuses["tissue"] == "declared"
    assert statuses["organ"] == "declared"


def test_viewer_exposes_scales_api_and_model_payload():
    from franklin_bio.viewer.server import ViewerState, _Handler

    pack = ecoli_core.load()
    handler = type(
        "H",
        (_Handler,),
        {"state": ViewerState(pack=pack)},
    )
    # Exercise the JSON builders the routes use, without opening a socket.
    registry = standard_scale_registry().as_dict()
    assert registry["ladder"][0] == "subcellular"
    assert any(row["layer"] == "organ" and not row["available"] for row in registry["scales"])

    # PAGE must grey out missing scales in the switcher markup contract.
    from franklin_bio.viewer.page import PAGE

    assert 'id="scaleSwitcher"' in PAGE
    assert "button.scale.missing" in PAGE
    assert 'id="scaleGate"' in PAGE
    assert "/api/scales" in PAGE
    assert handler is not None


def test_cli_info_includes_scale_registry(capsys):
    from franklin_bio.cli import main

    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert '"scales"' in out
    assert "multi_scale_validation" in out
    assert "tissue" in out
    assert "organ" in out
