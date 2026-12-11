"""Detailed-CAD release gate tests."""

from __future__ import annotations

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart, Port
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.gdt import (
    Datum,
    FeatureControlFrame,
    ToleranceScheme,
    set_schemes,
)
from physical_agent.hardware.release_detail import (
    check_release_detail,
    set_release_detail_records,
)


def _fabricated_assembly() -> Assembly:
    assembly = Assembly(id="release-detail", name="Release detail fixture")
    assembly.add(
        "link",
        CatalogPart(
            id="custom_link",
            name="Custom link",
            category="custom",
            standard="released custom component",
            material="aluminium",
            ports=[Port(id="mount", kind="face")],
            parameters={
                "procurement": "fabricate",
                "geometry_status": "release_brep",
            },
        ),
    )
    assembly.add(
        "fixture",
        CatalogPart(
            id="fixture",
            name="Fixture",
            category="structure",
            standard="test fixture",
            material="steel",
            ports=[Port(id="mount", kind="face")],
        ),
    )
    assembly.mate("link", "mount", "fixture", "mount", joint="fixed")
    assembly.parameter_records["exports"] = {
        "link": {"step_sha256": "current-step-sha"}
    }
    set_schemes(
        assembly,
        [
            ToleranceScheme(
                part_id="custom_link",
                datums=[Datum(label="A", feature="primary_face")],
                frames=[
                    FeatureControlFrame(
                        feature="primary_face",
                        characteristic="flatness",
                        tolerance_m=0.0001,
                    )
                ],
            )
        ],
    )
    return assembly


def test_release_detail_names_missing_evidence_without_promoting_exports() -> None:
    assembly = _fabricated_assembly()

    report = check_release_detail(assembly)
    assert report["passed"] is False
    assert report["causes"] == ["release_detail_missing"]

    fab = evaluate_fabrication_readiness(
        assembly,
        contract=FabReadyContract(gates=["release_detail_closed"]),
    )
    assert fab.fab_ready is False
    assert fab.causes == ["release_detail_missing"]


def test_release_detail_requires_current_hash_drawing_tolerance_and_interfaces() -> None:
    assembly = _fabricated_assembly()
    set_release_detail_records(
        assembly,
        [
            {
                "instance_id": "link",
                "revision": "A",
                "status": "released",
                "model_sha256": "current-step-sha",
                "drawing_sha256": "released-drawing-sha",
                "drawing_kind": "manufacturing_detail",
                "interface_refs": ["link.mount"],
                "part_class": "non_load_bearing",
            }
        ],
    )

    report = check_release_detail(assembly)
    assert report["passed"] is True
    assert report["entries"][0]["passed"] is True

    fab = evaluate_fabrication_readiness(
        assembly,
        contract=FabReadyContract(gates=["release_detail_closed"]),
    )
    assert fab.fab_ready is True
    assert fab.gates[0].evidence["artifact_sha256"] == report["artifact_sha256"]
