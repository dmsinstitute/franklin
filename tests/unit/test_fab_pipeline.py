"""Part 2: hashed export / fab-process records and geometry_process_gap."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart, Port
from physical_agent.hardware.design_session import DesignSession
from physical_agent.hardware.editor import EditSession
from physical_agent.hardware.fabrication import write_fabrication_package
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Solid, Transform


def _display_only_plate() -> CatalogPart:
    return CatalogPart(
        id="display_plate",
        name="Display-only plate",
        category="printed",
        standard="FFF plate with display holes",
        material="ABS",
        solids=[Solid(shape="box", size_m=(0.05, 0.05, 0.006))],
        ports=[
            Port(id="h1", kind="clearance_hole", designation="M3"),
        ],
        parameters={
            "builder": "printed",
            "procurement": "fabricate",
            "boolean_holes": False,
            "collision_note": "holes are ports/display only",
        },
    )


def _thin_wall_print() -> CatalogPart:
    return CatalogPart(
        id="thin_wall_print",
        name="Too-thin wall print",
        category="printed",
        standard="FFF",
        material="PLA",
        solids=[Solid(shape="box", size_m=(0.02, 0.02, 0.001))],
        ports=[],
        parameters={
            "builder": "printed",
            "procurement": "fabricate",
            "declared_minimum_wall_m": 0.0002,
            "declared_maximum_overhang_deg": 10.0,
            "declared_maximum_bridge_m": 0.005,
        },
    )


def test_known_failure_geometry_process_gap_display_holes() -> None:
    assembly = Assembly(id="gap_demo", name="gap demo")
    assembly.add(
        "plate",
        _display_only_plate(),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.parameter_records["exports"] = {
        "plate": {"stl_sha256": "c" * 64},
    }
    contract = FabReadyContract(gates=["exports_present"])
    report = evaluate_fabrication_readiness(assembly, contract=contract)
    assert report.fab_ready is False
    assert "geometry_process_gap:plate" in report.causes
    gap_gate = next(item for item in report.gates if item.id == "exports_present")
    assert gap_gate.evidence["geometry_process_gaps"]


def test_known_failure_printability_blocks_process_complete() -> None:
    assembly = Assembly(id="print_fail", name="print fail")
    assembly.add(
        "thin",
        _thin_wall_print(),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.parameter_records["fab_process"] = {
        "status": "declared",
        "steps": [{"op": "fff_print", "instances": ["thin"]}],
    }
    contract = FabReadyContract(gates=["process_complete"])
    report = evaluate_fabrication_readiness(assembly, contract=contract)
    assert report.fab_ready is False
    assert any(cause.startswith("printability_failed:thin:") for cause in report.causes)


def test_fabrication_package_seeds_exports_and_process(tmp_path: Path) -> None:
    assembly = build_sample("desk")
    assert "fab_process" not in assembly.parameter_records
    result = write_fabrication_package(assembly, tmp_path / "desk", samples=6000)
    assert result["fab_records"]["recorded_instances"]
    fab_process = assembly.parameter_records.get("fab_process")
    assert isinstance(fab_process, dict)
    assert fab_process["steps"]
    assert fab_process["source"] == "fabrication_package"
    exports = assembly.parameter_records.get("exports")
    assert isinstance(exports, dict)
    assert exports
    ops = {step.get("op") for step in fab_process["steps"]}
    assert "cut_stock" in ops
    assert "fff_print" in ops
    assert "drill_holes" in ops

    # Kit may pass; process+exports alone do not make the desk fab_ready
    # (interfaces / continuous / geometry gaps still apply).
    report = evaluate_fabrication_readiness(assembly)
    assert report.fab_ready is False
    process_gate = next(item for item in report.gates if item.id == "process_complete")
    assert process_gate.passed is True or any(
        cause.startswith("printability_failed:") for cause in process_gate.causes
    )


def test_session_stl_parts_export_records_hashes(tmp_path: Path) -> None:
    assembly = Assembly(id="stl_demo", name="stl demo")
    assembly.add(
        "bracket",
        CatalogPart(
            id="printed_ok",
            name="Printed ok",
            category="printed",
            standard="FFF",
            material="ABS",
            solids=[Solid(shape="box", size_m=(0.03, 0.03, 0.008))],
            ports=[],
            parameters={"builder": "printed", "procurement": "fabricate"},
        ),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    session = DesignSession(
        session_id="fab-stl",
        workspace=tmp_path,
        editor=EditSession(assembly),
    )
    out = session.export_stl(mode="parts")
    assert out.get("ok") is True
    assert "bracket" in out.get("recorded_export_instances", [])
    exports = session.editor.assembly.parameter_records["exports"]
    assert exports["bracket"]["stl_sha256"]
    assert exports["bracket"]["source"] == "stl_parts_export"

    contract = FabReadyContract(gates=["exports_present"])
    report = evaluate_fabrication_readiness(session.editor.assembly, contract=contract)
    assert report.fab_ready is True


def test_chair_still_not_fab_ready_without_full_gates() -> None:
    assembly = build_sample("chair")
    report = evaluate_fabrication_readiness(assembly)
    assert report.fab_ready is False
    assert "fab_process_missing" in report.causes
