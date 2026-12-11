"""Known-fail mutations for the fab-scale stress fixture."""

from __future__ import annotations

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import CatalogPart, Port
from physical_agent.hardware.solids import Solid, Transform


def apply_open_electrical_residual(assembly: Assembly) -> None:
    """Leave an electrical role unconnected (open residual on the harness)."""

    assembly.add(
        "orphan_driver",
        CatalogPart(
            id="orphan_driver",
            name="orphan driver",
            category="hardware",
            standard="fab-scale known-fail",
            material="ABS",
            solids=[Solid(shape="box", size_m=(0.03, 0.02, 0.015))],
            ports=[Port(id="pwr", kind="power_in")],
            parameters={
                "electrical": {
                    "role": "driver",
                    "voltage_v": 48.0,
                    "current_a": 2.0,
                }
            },
        ),
        world_transform=Transform(position_m=(-0.2, 0.35, 0.05)),
    )
    meta = assembly.parameter_records.get("fab_scale_fixture")
    if isinstance(meta, dict):
        meta["known_fail"] = "open_electrical_residual"


def apply_undersized_continuous(assembly: Assembly) -> None:
    """Shrink continuous PSU capacity while leaving peak capacity adequate."""

    for instance in assembly.instances:
        params = instance.part.parameters or {}
        electrical = params.get("electrical")
        if isinstance(electrical, dict) and electrical.get("role") == "source":
            electrical["capacity_a"] = 20.0
            electrical["continuous_capacity_a"] = 1.0
        if "continuous_torque_status" in params:
            params["continuous_torque_nm"] = None
            params["continuous_torque_status"] = "missing"

    stacks = assembly.parameter_records.get("drive_stacks")
    if isinstance(stacks, list):
        for stack in stacks:
            if isinstance(stack, dict):
                stack["continuous_torque_nm"] = None
                stack["continuous_torque_status"] = "missing"

    assembly.parameter_records["duty_schedule"] = {
        "phases": [
            {"id": "run", "duration_s": 9.0, "current_fraction": 1.0},
            {"id": "idle", "duration_s": 1.0, "current_fraction": 0.2},
        ],
        "source": "fab_scale_known_fail",
        "status": "declared",
        "note": "intentional continuous overload fixture",
    }
    meta = assembly.parameter_records.get("fab_scale_fixture")
    if isinstance(meta, dict):
        meta["known_fail"] = "undersized_continuous"


def apply_missing_export(assembly: Assembly) -> None:
    """Add a fabricate-class instance with no export hash."""

    assembly.add(
        "unexported_bracket",
        CatalogPart(
            id="fixture_custom_bracket",
            name="fixture custom bracket",
            category="printed",
            standard="fabricate",
            material="PETG",
            solids=[Solid(shape="box", size_m=(0.05, 0.04, 0.01))],
            ports=[],
            parameters={
                "procurement": "fabricate",
                "source": "fabricate",
                "boolean_holes": True,
            },
        ),
        world_transform=Transform(position_m=(0.3, 0.0, 0.05)),
    )
    exports = assembly.parameter_records.get("exports")
    if isinstance(exports, dict):
        exports.pop("unexported_bracket", None)
    meta = assembly.parameter_records.get("fab_scale_fixture")
    if isinstance(meta, dict):
        meta["known_fail"] = "missing_export"
