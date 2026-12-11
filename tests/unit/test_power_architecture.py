"""Part 6: machine power architecture & continuous duty."""

from __future__ import annotations

from pathlib import Path

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart, Port
from physical_agent.hardware.electrical import connect
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.power_architecture import (
    evaluate_power_architecture,
    set_converters,
    set_duty_schedule,
)
from physical_agent.hardware.solids import Solid, Transform


def _part(
    part_id: str,
    role: str,
    *,
    current_a: float = 0.0,
    capacity_a: float = 0.0,
    continuous_capacity_a: float | None = None,
    voltage_v: float = 24.0,
    inrush_a: float | None = None,
) -> CatalogPart:
    electrical: dict = {
        "role": role,
        "current_a": current_a,
        "capacity_a": capacity_a,
        "voltage_v": voltage_v,
    }
    if continuous_capacity_a is not None:
        electrical["continuous_capacity_a"] = continuous_capacity_a
    if inrush_a is not None:
        electrical["inrush_a"] = inrush_a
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
        parameters={"electrical": electrical},
    )


def _rail_assembly(
    *,
    capacity_a: float = 10.0,
    continuous_capacity_a: float | None = 8.0,
    load_a: float = 4.0,
    voltage_v: float = 24.0,
) -> Assembly:
    assembly = Assembly(id="power_demo", name="power demo")
    assembly.add(
        "supply",
        _part(
            "psu",
            "source",
            capacity_a=capacity_a,
            continuous_capacity_a=continuous_capacity_a,
            voltage_v=voltage_v,
        ),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.add(
        "load",
        _part("motor", "load", current_a=load_a, voltage_v=voltage_v),
        world_transform=Transform(position_m=(0.1, 0.0, 0.0)),
    )
    connect(
        assembly,
        "power",
        ["supply.pwr", "load.pwr"],
        kind="power",
        nominal_voltage_v=voltage_v,
        awg=18,
    )
    return assembly


def test_vacuous_without_electrical_roles() -> None:
    assembly = Assembly(id="empty", name="empty")
    report = evaluate_power_architecture(assembly)
    assert report.applicable is False
    assert report.passed is True
    # Vacuous is not clean. The underlying check passes because there is
    # nothing of its kind on this machine, and `fab_ready` only rests on
    # that once the contract says so on the record. Written before vacuity
    # blocking existed, these assertions had been red ever since.
    contract = FabReadyContract(
        gates=["power_closed"],
        accepted_vacuous_gates=["power_closed"],
    )
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is True


def test_peak_ok_with_adequate_psu() -> None:
    assembly = _rail_assembly(capacity_a=10.0, load_a=4.0)
    report = evaluate_power_architecture(assembly)
    assert report.passed is True
    assert report.rails[0].peak_demand_a == 4.0
    assert report.rails[0].supply_capacity_a == 10.0
    assert report.artifact_sha256


def test_known_failure_psu_undersized() -> None:
    assembly = _rail_assembly(capacity_a=3.0, load_a=5.0, continuous_capacity_a=3.0)
    report = evaluate_power_architecture(assembly)
    assert report.passed is False
    assert any(cause.startswith("psu_undersized:") for cause in report.causes)
    contract = FabReadyContract(gates=["power_closed"])
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False


def test_known_failure_peak_ok_continuous_overload() -> None:
    """Peak fits the PSU; RMS duty exceeds continuous capacity."""

    assembly = _rail_assembly(
        capacity_a=10.0, continuous_capacity_a=3.0, load_a=5.0
    )
    set_duty_schedule(
        assembly,
        [
            {"id": "run", "duration_s": 8.0, "current_fraction": 1.0},
            {"id": "idle", "duration_s": 2.0, "current_fraction": 0.1},
        ],
    )
    report = evaluate_power_architecture(assembly, require_continuous_duty=True)
    assert report.passed is False
    peak = next(item for item in report.findings if item.code == "peak_budget")
    assert peak.passed is True
    assert any(cause.startswith("continuous_overload:") for cause in report.causes)
    contract = FabReadyContract(
        gates=["power_closed"], require_continuous_duty=True
    )
    fab = evaluate_fabrication_readiness(assembly, contract=contract)
    assert fab.fab_ready is False


def test_known_failure_mixed_voltage_without_converter() -> None:
    assembly = Assembly(id="mixed", name="mixed")
    assembly.add(
        "supply",
        _part("psu24", "source", capacity_a=10.0, voltage_v=24.0),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.add(
        "logic",
        _part("mcu", "load", current_a=0.2, voltage_v=5.0),
        world_transform=Transform(position_m=(0.1, 0.0, 0.0)),
    )
    connect(
        assembly,
        "bad_net",
        ["supply.pwr", "logic.pwr"],
        kind="power",
        nominal_voltage_v=24.0,
        awg=22,
    )
    report = evaluate_power_architecture(assembly)
    assert report.passed is False
    assert any(
        cause.startswith("mixed_voltage_without_converter:") for cause in report.causes
    )


def test_split_rails_with_converter_pass() -> None:
    assembly = Assembly(id="dual", name="dual")
    assembly.add(
        "psu24",
        _part("psu24", "source", capacity_a=10.0, continuous_capacity_a=8.0, voltage_v=24.0),
        world_transform=Transform(position_m=(0.0, 0.0, 0.0)),
    )
    assembly.add(
        "motor",
        _part("motor", "load", current_a=2.0, voltage_v=24.0),
        world_transform=Transform(position_m=(0.1, 0.0, 0.0)),
    )
    assembly.add(
        "reg5",
        _part(
            "reg5",
            "source",
            capacity_a=2.0,
            continuous_capacity_a=2.0,
            voltage_v=5.0,
        ),
        world_transform=Transform(position_m=(0.0, 0.1, 0.0)),
    )
    assembly.add(
        "mcu",
        _part("mcu", "load", current_a=0.2, voltage_v=5.0),
        world_transform=Transform(position_m=(0.1, 0.1, 0.0)),
    )
    connect(
        assembly,
        "act",
        ["psu24.pwr", "motor.pwr"],
        kind="power",
        nominal_voltage_v=24.0,
        awg=18,
    )
    connect(
        assembly,
        "logic",
        ["reg5.pwr", "mcu.pwr"],
        kind="power",
        nominal_voltage_v=5.0,
        awg=22,
    )
    set_converters(
        assembly,
        [{"id": "iso", "input_voltage_v": 24.0, "output_voltage_v": 5.0}],
    )
    report = evaluate_power_architecture(assembly)
    assert report.passed is True


def test_duty_missing_soft_unless_contracted() -> None:
    assembly = _rail_assembly()
    soft = evaluate_power_architecture(assembly, require_continuous_duty=False)
    assert soft.passed is True
    assert any(item.code == "duty_schedule_missing" for item in soft.findings)
    hard = evaluate_power_architecture(assembly, require_continuous_duty=True)
    assert hard.passed is False
    assert any(cause.startswith("duty_schedule_missing:") for cause in hard.causes)


def test_inrush_missing_soft_unless_contracted() -> None:
    assembly = _rail_assembly()
    soft = evaluate_power_architecture(assembly, require_inrush=False)
    assert soft.passed is True
    hard = evaluate_power_architecture(assembly, require_inrush=True)
    assert hard.passed is False
    assert any(cause.startswith("inrush_missing:") for cause in hard.causes)


def test_production_module_forbids_morphology_branding() -> None:
    text = Path(
        "src/physical_agent/hardware/power_architecture.py"
    ).read_text(encoding="utf-8").lower()
    assert "humanoid" not in text
    assert "biped" not in text
