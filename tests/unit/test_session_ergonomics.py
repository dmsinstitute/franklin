"""A featured part *is* a link; a declared fit *is* the joint; a summary has a handle.

Three separate complaints with the same root: the toolbox knew something and
would not let the author use it.

* A feature tree and a link in the joint graph were two subsystems, so a part
  with real geometry could not be a link and a link could not have features.
* A declared fit was evidence that two parts are meant to touch, and the
  interference check ignored it — so the only way to pass was to hold mated
  parts apart, which is the one design nobody can build.
* A specification had to be passed inline and a result came back whole, so the
  cheapest useful action cost most of a context window.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from physical_agent.hardware.analysis import check_interference
from physical_agent.hardware.articulated_structure import (
    compile_articulated_structure,
)
from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart, Port
from physical_agent.hardware.design_session import DesignSessionRegistry
from physical_agent.hardware.digest import fetch_detail
from physical_agent.hardware.fits import analyse_fits
from physical_agent.hardware.solids import Solid, Transform
from physical_agent.hardware.specs import SpecificationError, load_specification


# -- a featured part is a link ---------------------------------------------- #


def _link_with_feature_tree() -> dict:
    return {
        "id": "featured", "name": "Featured", "root_link": "bracket",
        "free_standing": False,
        "root_transform": {
            "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
        },
        "links": [
            {
                "id": "bracket",
                "name": "Bracket",
                "material": "6061-T6 aluminium",
                "part_design": {
                    "sketches": [
                        {
                            "id": "profile",
                            "outer": {
                                "start": [-0.05, -0.03],
                                "segments": [
                                    {"kind": "line", "to": [0.05, -0.03]},
                                    {"kind": "line", "to": [0.05, 0.03]},
                                    {"kind": "line", "to": [-0.05, 0.03]},
                                    {"kind": "line", "to": [-0.05, -0.03]},
                                ],
                            },
                        }
                    ],
                    "features": [
                        {
                            "id": "pad", "kind": "pad", "sketch": "profile",
                            "depth_m": 0.008,
                        },
                        {
                            "id": "bores", "kind": "hole",
                            "holes": [
                                {"diameter_m": 0.0045, "x_m": 0.035, "y_m": 0.02,
                                 "designation": "M4"},
                                {"diameter_m": 0.0045, "x_m": -0.035, "y_m": -0.02,
                                 "designation": "M4"},
                            ],
                        },
                    ],
                },
                "sites": [
                    {
                        "id": "top", "position_m": [0, 0, 0.008],
                        "x_axis": [1, 0, 0], "z_axis": [0, 0, 1],
                    }
                ],
            }
        ],
        "joints": [],
    }


def test_a_link_can_be_a_feature_tree() -> None:
    """The two subsystems are one object seen from two directions."""

    pytest.importorskip("cadquery")
    assembly, report = compile_articulated_structure(_link_with_feature_tree())
    assert report["status"] == "pass"
    part = assembly.instance("bracket").part
    assert part.parameters["geometry_source"] == "part_design_feature_tree"
    assert part.parameters["kernel_status"] == "built"
    # It keeps its own site *and* gains the feature tree's hole ports.
    port_ids = {item.id for item in part.ports}
    assert "top" in port_ids
    assert len([item for item in part.ports if item.kind == "clearance_hole"]) == 2


def test_a_link_needs_exactly_one_geometry_source() -> None:
    from pydantic import ValidationError

    spec = _link_with_feature_tree()
    spec["links"][0]["solids"] = [
        {
            "shape": "box", "size_m": [0.1, 0.06, 0.008],
            "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
        }
    ]
    with pytest.raises(ValidationError, match="exactly one geometry source"):
        compile_articulated_structure(spec)

    bare = _link_with_feature_tree()
    bare["links"][0].pop("part_design")
    with pytest.raises(ValidationError, match="exactly one geometry source"):
        compile_articulated_structure(bare)


def test_an_authored_inertia_must_be_physically_possible() -> None:
    """Symmetry and the triangle inequality catch a transposed export."""

    from pydantic import ValidationError

    from physical_agent.hardware.articulated_structure import StructureLinkSpec

    base = {
        "id": "l", "name": "L", "material": "6061-T6 aluminium", "mass_kg": 1.0,
        "mass_status": "measured", "inertia_status": "measured",
        "solids": [
            {
                "shape": "box", "size_m": [0.1, 0.1, 0.1],
                "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
            }
        ],
    }
    ok = StructureLinkSpec.model_validate(
        {**base, "inertia_kg_m2": [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]]}
    )
    assert ok.inertia_kg_m2 is not None

    with pytest.raises(ValidationError, match="not symmetric"):
        StructureLinkSpec.model_validate(
            {**base, "inertia_kg_m2": [[1.0, 0.5, 0], [0, 1.0, 0], [0, 0, 1.0]]}
        )
    with pytest.raises(ValidationError, match="triangle inequality"):
        StructureLinkSpec.model_validate(
            {**base, "inertia_kg_m2": [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 9.0]]}
        )
    with pytest.raises(ValidationError, match="without a mass_kg"):
        StructureLinkSpec.model_validate(
            {
                **base, "mass_kg": None, "mass_status": "missing",
                "inertia_kg_m2": [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]],
            }
        )


# -- a declared fit is the joint -------------------------------------------- #


def _pressed(fit: str | None) -> Assembly:
    def block(pid: str, z: float) -> CatalogPart:
        parameters: dict = {"diameter_m": 0.030}
        if fit and pid == "upper":
            parameters["fit"] = fit
        return CatalogPart(
            id=pid, name=pid, category="structure", standard=pid,
            material="6061-T6 aluminium",
            solids=[
                Solid(
                    shape="box", size_m=(0.05, 0.05, 0.04),
                    material="6061-T6 aluminium",
                )
            ],
            ports=[
                Port(
                    id="face", kind="face",
                    transform=Transform(position_m=(0, 0, z)),
                    parameters=parameters,
                )
            ],
        )

    assembly = Assembly(id="t", name="t")
    assembly.add("lower", block("lower", 0.005), world_transform=Transform())
    assembly.add("upper", block("upper", -0.005))
    assembly.mate("upper", "face", "lower", "face", joint="fixed")
    return assembly


def test_an_undeclared_overlap_still_fails() -> None:
    """The check is not simply switched off for mated parts."""

    assert check_interference(_pressed(None)).passed is False


def test_a_declared_press_fit_passes_and_says_why() -> None:
    report = check_interference(_pressed("H7/p6"))
    assert report.passed is True
    detail = report.findings[0].detail
    assert "declared H7/p6 interference fit" in detail
    assert "the engagement is the joint" in detail


def test_a_declared_clearance_fit_passes_too() -> None:
    report = check_interference(_pressed("H7/g6"))
    assert report.passed is True
    assert "clearance fit" in report.findings[0].detail


def test_a_declared_fit_is_distinguished_from_an_assumed_one() -> None:
    declared = analyse_fits(_pressed("H7/p6")).fits
    assert declared and declared[0].declared is True
    assert declared[0].child_port == "face"
    # Nothing declared: the mate is not evaluated at all on a face pair.
    assert analyse_fits(_pressed(None)).fits == []


def test_a_declared_fit_that_cannot_be_evaluated_is_not_called_undimensioned() -> None:
    """Known failure: telling an author who specified a fit that they did not."""

    report = analyse_fits(_pressed("H7/s6"))
    assert report.fits == []
    assert report.undimensioned == []
    assert report.unevaluated
    assert "unsupported shaft class 's'" in report.unevaluated[0]["reason"]
    assert report.unevaluated[0]["designation"] == "H7/s6"


# -- specifications from files, and summaries with handles ------------------- #


def _tiny_structure() -> dict:
    return {
        "id": "demo", "name": "Demo", "root_link": "base", "free_standing": False,
        "root_transform": {
            "position_m": [0, 0, 0], "rotation_euler_xyz_rad": [0, 0, 0],
        },
        "links": [
            {
                "id": "base", "name": "Base", "material": "6061-T6 aluminium",
                "solids": [
                    {
                        "shape": "box", "size_m": [0.1, 0.1, 0.01],
                        "position_m": [0, 0, 0],
                        "rotation_euler_xyz_rad": [0, 0, 0],
                    }
                ],
                "sites": [
                    {
                        "id": "top", "position_m": [0, 0, 0.005],
                        "x_axis": [1, 0, 0], "z_axis": [0, 0, 1],
                    }
                ],
            }
        ],
        "joints": [],
    }


def test_a_specification_can_come_from_a_file() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        path = root / "structure.json"
        path.write_text(json.dumps(_tiny_structure()))
        session = DesignSessionRegistry(root).create()
        report = session.compile_articulated_structure(specification_path=str(path))
        assert report["status"] == "pass"
        assert report["link_count"] == 1


def test_inline_and_path_together_are_refused() -> None:
    with pytest.raises(SpecificationError, match="not both"):
        load_specification({"a": 1}, "somewhere.json")
    with pytest.raises(SpecificationError, match="no specification given"):
        load_specification()


def test_a_malformed_spec_file_names_the_line() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        path = Path(workspace) / "broken.json"
        path.write_text("{ not json")
        with pytest.raises(SpecificationError, match="is not valid JSON"):
            load_specification(specification_path=str(path))


def test_authored_evidence_survives_a_recompile() -> None:
    """The reason for the save-and-reopen dance, removed."""

    with tempfile.TemporaryDirectory() as workspace:
        root = Path(workspace)
        session = DesignSessionRegistry(root).create()
        session.compile_articulated_structure(_tiny_structure())
        session.assembly.parameter_records["homing"] = {
            "base": {"method": "hard stop"}
        }
        bigger = _tiny_structure()
        bigger["links"][0]["solids"][0]["size_m"] = [0.2, 0.1, 0.01]
        report = session.compile_articulated_structure(bigger)
        assert report["authored_evidence"]["restored"] == ["homing"]
        assert session.assembly.parameter_records["homing"]["base"]["method"] == (
            "hard stop"
        )


def test_analyse_returns_a_summary_with_a_handle_to_the_rest() -> None:
    with tempfile.TemporaryDirectory() as workspace:
        session = DesignSessionRegistry(Path(workspace)).create_from_sample(
            "gantry-frame"
        )
        summary = session.analyse()
        full = session.analyse(detail=True)

        summary_bytes = len(json.dumps(summary, default=str))
        full_bytes = len(json.dumps(full, default=str))
        assert summary_bytes < full_bytes
        assert summary["summarised"] is True
        assert summary["ok"] == full["ok"]

        fetched = fetch_detail(
            summary["detail_handle"], "analysis.interference.findings"
        )
        assert fetched["ok"] is True
        assert len(fetched["value"]) == summary["analysis"]["interference"]["count"]


def test_a_summary_never_hides_a_failure() -> None:
    """Passing detail is elided; anything that failed is kept in full."""

    from physical_agent.hardware.digest import summarise_findings

    findings = [{"passed": True, "id": index} for index in range(50)]
    findings.append({"passed": False, "id": "bad"})
    summary = summarise_findings(findings)
    assert summary["count"] == 51
    assert summary["failed_count"] == 1
    assert summary["failed"] == [{"passed": False, "id": "bad"}]


def test_a_bad_detail_path_says_what_is_there_instead() -> None:
    """An empty result would read like "nothing was wrong"."""

    with tempfile.TemporaryDirectory() as workspace:
        session = DesignSessionRegistry(Path(workspace)).create_from_sample(
            "robot-arm"
        )
        handle = session.analyse()["detail_handle"]
        missing = fetch_detail(handle, "analysis.nonexistent")
        assert missing["ok"] is False
        assert "no 'nonexistent'" in missing["error"]
        assert "interference" in missing["available_here"]

    unknown = fetch_detail("detail-0000000000000000")
    assert unknown["ok"] is False
    assert "no detail stored" in unknown["error"]
