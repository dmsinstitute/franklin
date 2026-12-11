"""Part 4: harness package — connectors, pin maps, loom cut list."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart, Port, electrical_connector
from physical_agent.hardware.electrical import connect
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.harness import (
    build_harness_package,
    set_pin_map,
    write_harness_package,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Solid, Transform


def _part(
    part_id: str,
    role: str,
    *,
    current_a: float = 0.0,
    capacity_a: float = 0.0,
    voltage_v: float = 12.0,
) -> CatalogPart:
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


def _powered_assembly(*, separation_m: float = 0.2) -> Assembly:
    assembly = Assembly(id="harness_demo", name="harness demo")
    assembly.add(
        "supply",
        _part("psu", "source", capacity_a=10.0),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.add(
        "load",
        _part("motor", "load", current_a=2.0),
        world_transform=Transform(position_m=(separation_m, 0.0, 0.0)),
    )
    return assembly


def test_vacuous_harness_on_chair() -> None:
    assembly = build_sample("chair")
    package = build_harness_package(assembly)
    assert package.passed is True
    assert package.artifact_sha256
    # Vacuous is not clean. The underlying check passes because there is
    # nothing of its kind on this machine, and `fab_ready` only rests on
    # that once the contract says so on the record. Written before vacuity
    # blocking existed, these assertions had been red ever since.
    contract = FabReadyContract(
        gates=["harness_closed"],
        accepted_vacuous_gates=["harness_closed"],
    )
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is True


def test_harness_package_cut_list_and_looms(tmp_path: Path) -> None:
    assembly = _powered_assembly(separation_m=0.15)
    connect(
        assembly,
        "power",
        ["supply.pwr", "load.pwr"],
        kind="power",
        nominal_voltage_v=12.0,
        awg=18,
    )
    package = build_harness_package(assembly)
    assert package.cut_list
    assert package.looms
    assert package.looms[0].id == "loom_power"
    assert package.cut_list[0].label.startswith("W")
    assert package.cut_list[0].awg == 18
    written = write_harness_package(assembly, tmp_path / "harness")
    assert (tmp_path / "harness" / "harness.json").is_file()
    assert written["package"]["artifact_sha256"]


def test_known_failure_branch_overload_in_harness_gate() -> None:
    assembly = _powered_assembly(separation_m=0.1)
    assembly.instance("load").part.parameters["electrical"]["current_a"] = 10.0
    connect(
        assembly,
        "power",
        ["supply.pwr", "load.pwr"],
        kind="power",
        nominal_voltage_v=12.0,
        awg=24,
    )
    package = build_harness_package(assembly)
    assert package.passed is False
    assert any(cause.startswith("branch_overload:") for cause in package.causes)
    contract = FabReadyContract(gates=["harness_closed"])
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False


def test_known_failure_undeclared_awg_when_contract_requires() -> None:
    assembly = _powered_assembly()
    connect(
        assembly,
        "power",
        ["supply.pwr", "load.pwr"],
        kind="power",
        nominal_voltage_v=12.0,
    )
    soft = build_harness_package(assembly, require_power_awg=False)
    assert soft.passed is True
    hard = build_harness_package(assembly, require_power_awg=True)
    assert hard.passed is False
    assert any(cause.startswith("wire_gauge_missing:") for cause in hard.causes)
    contract = FabReadyContract(gates=["harness_closed"], require_power_awg=True)
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False


def test_known_failure_connector_gender_mismatch() -> None:
    assembly = Assembly(id="gender_demo", name="gender")
    assembly.add(
        "a",
        electrical_connector(series="xt60", gender="plug", pin_count=2),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.add(
        "b",
        electrical_connector(series="xt60", gender="plug", pin_count=2),
        world_transform=Transform(position_m=(0.05, 0.0, 0.0)),
    )
    package = build_harness_package(assembly)
    assert package.passed is False
    assert any(
        cause.startswith("connector_gender_mismatch:") for cause in package.causes
    )


def test_opposite_gender_connectors_ok() -> None:
    assembly = Assembly(id="mate_demo", name="mate")
    assembly.add(
        "plug",
        electrical_connector(series="xt60", gender="plug", pin_count=2),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.add(
        "receptacle",
        electrical_connector(series="xt60", gender="receptacle", pin_count=2),
        world_transform=Transform(position_m=(0.05, 0.0, 0.0)),
    )
    package = build_harness_package(assembly)
    assert not any(
        item.code == "connector_gender_mismatch" and not item.passed
        for item in package.findings
    )


def test_pin_map_required_by_contract() -> None:
    assembly = Assembly(id="pin_demo", name="pin")
    assembly.add(
        "plug",
        electrical_connector(series="jst_xh", gender="plug", pin_count=2),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    soft = build_harness_package(assembly, require_pin_maps=False)
    assert soft.passed is True
    hard = build_harness_package(assembly, require_pin_maps=True)
    assert hard.passed is False
    assert any(cause.startswith("pin_map_missing:") for cause in hard.causes)

    set_pin_map(
        assembly,
        "plug",
        [{"pin": "1", "signal": "VCC"}, {"pin": "2", "signal": "GND"}],
    )
    fixed = build_harness_package(assembly, require_pin_maps=True)
    assert fixed.passed is True
    assert fixed.pin_maps[0].status == "declared"


def test_production_module_forbids_morphology_branding() -> None:
    text = Path("src/physical_agent/hardware/harness.py").read_text(encoding="utf-8").lower()
    assert "humanoid" not in text
    assert "biped" not in text


def test_known_failure_actuators_require_connectors_and_awg() -> None:
    assembly = _powered_assembly()
    connect(
        assembly,
        "power",
        ["supply.pwr", "load.pwr"],
        kind="power",
        nominal_voltage_v=12.0,
        # no awg
    )
    contract = FabReadyContract(gates=["harness_closed"])
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False
    assert "connectors_missing_for_loads" in fab.causes or any(
        cause.startswith("wire_gauge_missing:") for cause in fab.causes
    )


def test_known_failure_missing_pin_maps_when_connectors_present() -> None:
    assembly = _powered_assembly()
    connect(
        assembly,
        "power",
        ["supply.pwr", "load.pwr"],
        kind="power",
        nominal_voltage_v=12.0,
        awg=18,
    )
    assembly.add(
        "plug",
        electrical_connector(series="xt60", gender="plug", pin_count=2),
        world_transform=Transform(position_m=(0.02, 0.0, 0.0)),
    )
    assembly.add(
        "receptacle",
        electrical_connector(series="xt60", gender="receptacle", pin_count=2),
        world_transform=Transform(position_m=(0.04, 0.0, 0.0)),
    )
    contract = FabReadyContract(gates=["harness_closed"])
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False
    assert any(cause.startswith("pin_map_missing:") for cause in fab.causes)
