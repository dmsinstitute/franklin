"""Electrical network depth: voltage drop and branch overload."""

from __future__ import annotations

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart, Port
from physical_agent.hardware.electrical import analyse_electrical, connect
from physical_agent.hardware.solids import Solid, Transform


def _part(part_id: str, role: str, *, current_a: float = 0.0, capacity_a: float = 0.0, voltage_v: float = 12.0) -> CatalogPart:
    return CatalogPart(
        id=part_id,
        name=part_id,
        category="hardware",
        standard="test fixture",
        material="ABS",
        solids=[Solid(shape="box", size_m=(0.02, 0.02, 0.02))],
        ports=[
            Port(id="pwr", kind="power_in" if role != "source" else "power_out"),
        ],
        parameters={
            "electrical": {
                "role": role,
                "current_a": current_a,
                "capacity_a": capacity_a,
                "voltage_v": voltage_v,
            }
        },
    )


def _two_node_assembly(*, separation_m: float = 0.2) -> Assembly:
    assembly = Assembly(id="net_demo", name="net demo")
    assembly.add(
        "supply",
        _part("psu", "source", capacity_a=10.0, voltage_v=12.0),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.add(
        "load",
        _part("motor", "load", current_a=2.0, voltage_v=12.0),
        world_transform=Transform(position_m=(separation_m, 0.0, 0.0)),
    )
    return assembly


def test_short_adequate_net_passes_voltage_drop() -> None:
    assembly = _two_node_assembly(separation_m=0.05)
    connect(
        assembly,
        "power",
        ["supply.pwr", "load.pwr"],
        kind="power",
        nominal_voltage_v=12.0,
        awg=18,
    )
    report = analyse_electrical(assembly)
    assert report.passed
    drops = [item for item in report.findings if item.code == "voltage_drop"]
    assert drops and drops[0].passed
    assert report.harness[0].voltage_drop_v is not None
    assert report.harness[0].voltage_drop_v < 0.05


def test_known_failure_long_thin_harness_voltage_drop() -> None:
    assembly = _two_node_assembly(separation_m=8.0)
    connect(
        assembly,
        "power",
        ["supply.pwr", "load.pwr"],
        kind="power",
        nominal_voltage_v=12.0,
        awg=24,
        max_voltage_drop_v=0.05,
    )
    report = analyse_electrical(assembly)
    assert not report.passed
    assert any(
        item.code == "voltage_drop" and not item.passed for item in report.findings
    )


def test_known_failure_branch_overload() -> None:
    assembly = _two_node_assembly(separation_m=0.1)
    # Mutate load to draw more than AWG 24 chassis ampacity.
    assembly.instance("load").part.parameters["electrical"]["current_a"] = 10.0
    connect(
        assembly,
        "power",
        ["supply.pwr", "load.pwr"],
        kind="power",
        nominal_voltage_v=12.0,
        awg=24,
    )
    report = analyse_electrical(assembly)
    assert not report.passed
    assert any(
        item.code == "branch_overload" and not item.passed for item in report.findings
    )


def test_missing_awg_does_not_invent_drop() -> None:
    assembly = _two_node_assembly(separation_m=1.0)
    connect(
        assembly,
        "power",
        ["supply.pwr", "load.pwr"],
        kind="power",
        nominal_voltage_v=12.0,
    )
    report = analyse_electrical(assembly)
    assert report.harness[0].voltage_drop_v is None
    assert any(item.code == "wire_gauge_missing" for item in report.findings)
    assert "voltage drop and wire gauge" not in report.as_dict()["not_included"]


def test_dotted_instance_ids_count_as_wired() -> None:
    """Hierarchical kits use ids like carriage.link_1_linear_motor.

    Parsing endpoints on the first '.' falsely left those loads unconnected
    while harness nets were already correct — blocking prompt→fab_ready.
    """

    from physical_agent.hardware.electrical import endpoint_instance_id, parse_endpoint

    assert parse_endpoint("carriage.link_1_linear_motor.leads") == (
        "carriage.link_1_linear_motor",
        "leads",
    )
    assert endpoint_instance_id("a.b.c.port") == "a.b.c"

    assembly = Assembly(id="dotted_net", name="dotted net")
    assembly.add(
        "carriage.link_1_linear_motor",
        _part("motor", "load", current_a=1.5, voltage_v=24.0),
        world_transform=Transform(position_m=(0.1, 0.0, 0.0)),
    )
    assembly.add(
        "harness_psu",
        _part("psu", "source", capacity_a=5.0, voltage_v=24.0),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    connect(
        assembly,
        "power_chassis_carriage.link_1_linear_motor",
        ["harness_psu.pwr", "carriage.link_1_linear_motor.pwr"],
        kind="power",
        nominal_voltage_v=24.0,
        awg=24,
    )
    report = analyse_electrical(assembly)
    assert report.unconnected == []
    reaches = [
        item
        for item in report.findings
        if item.instance_id == "carriage.link_1_linear_motor"
        and item.code == "reaches_supply"
    ]
    assert reaches and reaches[0].passed is True
    assert report.passed is True
