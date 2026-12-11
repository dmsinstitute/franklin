"""Agent-writable system electronics: roles, bus addresses, I/O maps, package.

Franklin already verifies nets, harness, power, and cross-domain completeness.
This module is the *authoring* half an LLM needs to implement those contracts
without inventing pinouts, UL ampacity, PCB fab, or silicon evidence.

In scope:
* stamp electrical roles / currents on placed instances;
* assign unique bus addresses;
* declare controller I/O maps (logical signal ↔ connector pin / net / endpoint);
* bind declared signals to ``franklin_ctrl`` safety/host ports (protocol
  correspondence only);
* export a hashed electronics package (nets, pin maps, I/O, power, shopping).

Out of scope: schematic capture, Gerber, auto-routed PCB, EMC, UL as legal.
``physical_validation`` stays false. Missing stays missing.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly
from .electrical import Role, analyse_electrical, electrical_spec, get_nets

IoDirection = Literal["in", "out", "bidir"]
IoStatus = Literal["declared", "partial", "missing"]

#: Ports on ``franklin_ctrl_top`` that a plant-side I/O map may bind to.
#: Required safety straps must be bound when ``require_safety`` is true.
CONTROL_HDL_PORTS: dict[str, dict[str, Any]] = {
    "estop_in": {"direction": "in", "required_safety": True},
    "authorized": {"direction": "in", "required_safety": True},
    "clear_estop_req": {"direction": "in", "required_safety": False},
    "torque_limit_hit": {"direction": "in", "required_safety": False},
    "collision_stop": {"direction": "in", "required_safety": False},
    "start": {"direction": "in", "required_safety": False},
    "freeze_actuators": {"direction": "out", "required_safety": False},
    "estop": {"direction": "out", "required_safety": False},
    "busy": {"direction": "out", "required_safety": False},
    "done": {"direction": "out", "required_safety": False},
    "passed": {"direction": "out", "required_safety": False},
}


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _instance_or_raise(assembly: Assembly, instance_id: str) -> Any:
    try:
        return assembly.instance(instance_id)
    except Exception as exc:  # pragma: no cover - Assembly raises KeyError/ValueError
        raise ValueError(f"no instance {instance_id!r}") from exc


@gated("electronics_authoring.set_electrical_role")
def set_electrical_role(
    assembly: Assembly,
    instance_id: str,
    *,
    role: Role,
    current_a: float | None = None,
    capacity_a: float | None = None,
    continuous_capacity_a: float | None = None,
    voltage_v: float | None = None,
    voltage_min_v: float | None = None,
    voltage_max_v: float | None = None,
    needs_driver: bool | None = None,
    plant_current_a: float | None = None,
    rail: str = "",
    note: str = "",
) -> dict[str, Any]:
    """Stamp or replace ``parameters.electrical`` on a placed instance.

    Does not invent currents: omitted fields keep prior values or stay absent.
    ``capacity_a`` is supply peak capacity; ``continuous_capacity_a`` is the
    continuous RMS budget when declared; ``current_a`` is electronics draw;
    ``plant_current_a`` is optional phase/load demand for plant budgeting.
    """

    instance = _instance_or_raise(assembly, instance_id)
    prior = electrical_spec(instance.part)
    bag: dict[str, Any] = dict(prior)
    bag["role"] = role
    if current_a is not None:
        if current_a < 0:
            raise ValueError("current_a must be >= 0")
        bag["current_a"] = float(current_a)
    if capacity_a is not None:
        if capacity_a < 0:
            raise ValueError("capacity_a must be >= 0")
        bag["capacity_a"] = float(capacity_a)
        bag.pop("supply_current_a", None)
    if continuous_capacity_a is not None:
        if continuous_capacity_a < 0:
            raise ValueError("continuous_capacity_a must be >= 0")
        bag["continuous_capacity_a"] = float(continuous_capacity_a)
    if voltage_v is not None:
        bag["voltage_v"] = float(voltage_v)
    if voltage_min_v is not None:
        bag["voltage_min_v"] = float(voltage_min_v)
    if voltage_max_v is not None:
        bag["voltage_max_v"] = float(voltage_max_v)
    if needs_driver is not None:
        bag["needs_driver"] = bool(needs_driver)
    if plant_current_a is not None:
        if plant_current_a < 0:
            raise ValueError("plant_current_a must be >= 0")
        bag["plant_current_a"] = float(plant_current_a)
    if rail.strip():
        bag["rail"] = rail.strip()
    if note.strip():
        bag["note"] = note.strip()
    bag["status"] = "declared"
    instance.part.parameters["electrical"] = bag
    instance.part.parameters["role"] = role
    return {
        "instance_id": instance_id,
        "electrical": dict(bag),
        "status": "declared",
        "physical_validation": False,
    }


@gated("electronics_authoring.set_bus_address")
def set_bus_address(
    assembly: Assembly,
    instance_id: str,
    address: int | str,
    *,
    bus: str | None = None,
) -> dict[str, Any]:
    """Declare a unique address on the device's bus.

    Refuses blank addresses. Collision detection is left to
    ``check_completeness`` so the remedy stays in one place.
    """

    instance = _instance_or_raise(assembly, instance_id)
    if isinstance(address, str) and not address.strip():
        raise ValueError("bus_address must not be blank")
    if isinstance(address, int) and address < 0:
        raise ValueError("bus_address must be >= 0")
    instance.part.parameters["bus_address"] = (
        address.strip() if isinstance(address, str) else address
    )
    if bus is not None and bus.strip():
        instance.part.parameters["bus"] = bus.strip()
    resolved_bus = str(instance.part.parameters.get("bus") or "bus")
    return {
        "instance_id": instance_id,
        "bus": resolved_bus,
        "bus_address": instance.part.parameters["bus_address"],
        "key": f"{resolved_bus}:{instance.part.parameters['bus_address']}",
        "status": "declared",
        "physical_validation": False,
    }


class IoAssignment(BaseModel):
    """One logical signal routed to a connector pin, net, and/or endpoint."""

    model_config = ConfigDict(extra="forbid")

    signal: str
    direction: IoDirection = "out"
    connector_instance: str = ""
    pin: int | None = None
    endpoint: str = ""
    net_id: str = ""
    hdl_port: str = ""
    note: str = ""

    @model_validator(mode="after")
    def _needs_a_target(self) -> IoAssignment:
        if not self.signal.strip():
            raise ValueError("io assignment signal must be named")
        if not (
            self.connector_instance
            or self.endpoint
            or self.net_id
            or self.hdl_port
        ):
            raise ValueError(
                "io assignment needs at least one of connector_instance, "
                "endpoint, net_id, or hdl_port — do not invent a silent target"
            )
        if self.hdl_port and self.hdl_port not in CONTROL_HDL_PORTS:
            raise ValueError(
                f"unknown hdl_port {self.hdl_port!r}; expected "
                f"{sorted(CONTROL_HDL_PORTS)}"
            )
        return self

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class IoMap(BaseModel):
    """Controller-centric I/O map. Declared only — not a schematic."""

    model_config = ConfigDict(extra="forbid")

    controller_instance: str
    assignments: list[IoAssignment] = Field(default_factory=list)
    status: IoStatus = "declared"
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def get_io_maps(assembly: Assembly) -> list[IoMap]:
    raw = assembly.parameter_records.get("io_maps")
    if not isinstance(raw, list):
        return []
    return [IoMap.model_validate(item) for item in raw if isinstance(item, dict)]


@gated("electronics_authoring.set_io_maps")
def set_io_maps(assembly: Assembly, maps: list[IoMap]) -> None:
    assembly.parameter_records["io_maps"] = [item.as_dict() for item in maps]


@gated("electronics_authoring.set_io_map")
def set_io_map(
    assembly: Assembly,
    controller_instance: str,
    assignments: list[dict[str, Any] | IoAssignment],
    *,
    note: str = "",
    status: IoStatus = "declared",
) -> IoMap:
    """Upsert the I/O map for one controller instance."""

    _instance_or_raise(assembly, controller_instance)
    resolved = [
        item if isinstance(item, IoAssignment) else IoAssignment.model_validate(item)
        for item in assignments
    ]
    if not resolved and status == "declared":
        status = "missing"
    iomap = IoMap(
        controller_instance=controller_instance,
        assignments=resolved,
        status=status if resolved else "missing",
        note=note.strip(),
    )
    others = [
        item
        for item in get_io_maps(assembly)
        if item.controller_instance != controller_instance
    ]
    set_io_maps(assembly, [*others, iomap])
    return iomap


@gated("electronics_authoring.check_io_maps")
def check_io_maps(
    assembly: Assembly,
    *,
    require_controller_maps: bool = False,
) -> dict[str, Any]:
    """Whether declared I/O maps reference real connectors/nets/endpoints."""

    from .harness import get_pin_maps

    maps = get_io_maps(assembly)
    nets = {net.id for net in get_nets(assembly)}
    endpoints = {
        f"{inst.instance_id}.{port.id}"
        for inst in assembly.instances
        for port in inst.part.ports
    }
    connectors = {
        inst.instance_id
        for inst in assembly.instances
        if str(inst.part.parameters.get("builder") or "")
        in {"electrical_connector", "connector"}
        or "connector" in str(inst.part.category or "").lower()
        or inst.part.parameters.get("connector")
    }
    pin_maps = {
        item.connector_instance: {pin.pin for pin in item.pins}
        for item in get_pin_maps(assembly)
    }
    controllers = [
        inst.instance_id
        for inst in assembly.instances
        if electrical_spec(inst.part).get("role") == "controller"
        or str(inst.part.parameters.get("role") or "") == "controller"
    ]

    findings: list[dict[str, Any]] = []
    for controller in controllers:
        mapped = next(
            (item for item in maps if item.controller_instance == controller),
            None,
        )
        if mapped is None or not mapped.assignments:
            findings.append(
                {
                    "code": "io_map_missing",
                    "passed": not require_controller_maps,
                    "instance_id": controller,
                    "detail": (
                        "no I/O map declared for controller"
                        + (
                            " (required)"
                            if require_controller_maps
                            else " (optional until required)"
                        )
                    ),
                    "remedy": (
                        "call set_io_map with signal↔pin/net/endpoint "
                        "assignments for this controller"
                    ),
                }
            )
            continue
        for assignment in mapped.assignments:
            if assignment.connector_instance and assignment.connector_instance not in connectors:
                findings.append(
                    {
                        "code": "io_connector_unknown",
                        "passed": False,
                        "instance_id": controller,
                        "detail": (
                            f"signal {assignment.signal!r} targets unknown "
                            f"connector {assignment.connector_instance!r}"
                        ),
                        "remedy": "place electrical_connector or fix the instance id",
                    }
                )
            if (
                assignment.connector_instance
                and assignment.pin is not None
                and assignment.connector_instance in pin_maps
                and assignment.pin not in pin_maps[assignment.connector_instance]
            ):
                findings.append(
                    {
                        "code": "io_pin_unmapped",
                        "passed": False,
                        "instance_id": controller,
                        "detail": (
                            f"signal {assignment.signal!r} pin {assignment.pin} "
                            f"is not in the pin map for "
                            f"{assignment.connector_instance}"
                        ),
                        "remedy": "set_pin_map that pin or change the I/O assignment",
                    }
                )
            if assignment.net_id and assignment.net_id not in nets:
                findings.append(
                    {
                        "code": "io_net_unknown",
                        "passed": False,
                        "instance_id": controller,
                        "detail": (
                            f"signal {assignment.signal!r} references unknown "
                            f"net {assignment.net_id!r}"
                        ),
                        "remedy": "connect_net first or fix net_id",
                    }
                )
            if assignment.endpoint and assignment.endpoint not in endpoints:
                findings.append(
                    {
                        "code": "io_endpoint_unknown",
                        "passed": False,
                        "instance_id": controller,
                        "detail": (
                            f"signal {assignment.signal!r} references unknown "
                            f"endpoint {assignment.endpoint!r}"
                        ),
                        "remedy": "use an existing instance.port terminal",
                    }
                )

    for iomap in maps:
        if iomap.controller_instance not in {inst.instance_id for inst in assembly.instances}:
            findings.append(
                {
                    "code": "io_controller_unknown",
                    "passed": False,
                    "instance_id": iomap.controller_instance,
                    "detail": "I/O map references a missing controller instance",
                    "remedy": "remove the map or place the controller",
                }
            )

    passed = all(item["passed"] for item in findings) if findings else True
    payload = {
        "schema": "franklin.io_maps.v1",
        "assembly_id": assembly.id,
        "ok": passed,
        "controller_count": len(controllers),
        "map_count": len(maps),
        "assignment_count": sum(len(item.assignments) for item in maps),
        "require_controller_maps": require_controller_maps,
        "maps": [item.as_dict() for item in maps],
        "findings": findings,
        "fidelity": "declared",
        "physical_validation": False,
        "not_included": [
            "MCU GPIO bank / peripheral register maps",
            "schematic capture and PCB layout",
            "signal integrity timing",
        ],
    }
    payload["artifact_sha256"] = _sha256(
        {k: v for k, v in payload.items() if k != "artifact_sha256"}
    )
    return payload


def get_control_hdl_bindings(assembly: Assembly) -> list[dict[str, Any]]:
    raw = assembly.parameter_records.get("control_hdl_bindings")
    if not isinstance(raw, list):
        return []
    return [dict(item) for item in raw if isinstance(item, dict)]


@gated("physical_agent.hardware.electronics_authoring.bind_control_hdl")
def bind_control_hdl(
    assembly: Assembly,
    bindings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Declare protocol correspondence from logical signals to HDL ports.

    Does not modify RTL, e-stop, torque-limit, or authorization code paths.
    Never claims silicon or board verification.
    """

    cleaned: list[dict[str, Any]] = []
    for item in bindings:
        port = str(item.get("hdl_port") or "").strip()
        signal = str(item.get("signal") or "").strip()
        if not port or not signal:
            raise ValueError("each binding needs hdl_port and signal")
        if port not in CONTROL_HDL_PORTS:
            raise ValueError(
                f"unknown hdl_port {port!r}; expected {sorted(CONTROL_HDL_PORTS)}"
            )
        cleaned.append(
            {
                "hdl_port": port,
                "signal": signal,
                "controller_instance": str(item.get("controller_instance") or ""),
                "note": str(item.get("note") or ""),
                "status": "declared",
            }
        )
    assembly.parameter_records["control_hdl_bindings"] = cleaned
    report = check_control_hdl_binding(assembly, require_safety=False)
    return {
        "ok": True,
        "bindings": cleaned,
        "check": report,
        "fidelity": "declared",
        "physical_validation": False,
    }


@gated("electronics_authoring.check_control_hdl_binding")
def check_control_hdl_binding(
    assembly: Assembly,
    *,
    require_safety: bool = False,
) -> dict[str, Any]:
    """Whether required ``franklin_ctrl`` safety ports have declared bindings."""

    bindings = get_control_hdl_bindings(assembly)
    # Also accept hdl_port fields on I/O assignments.
    from_io: list[dict[str, Any]] = []
    for iomap in get_io_maps(assembly):
        for assignment in iomap.assignments:
            if assignment.hdl_port:
                from_io.append(
                    {
                        "hdl_port": assignment.hdl_port,
                        "signal": assignment.signal,
                        "controller_instance": iomap.controller_instance,
                        "source": "io_map",
                    }
                )
    bound_ports = {item["hdl_port"] for item in bindings} | {
        item["hdl_port"] for item in from_io
    }
    findings: list[dict[str, Any]] = []
    for port, meta in sorted(CONTROL_HDL_PORTS.items()):
        if not meta["required_safety"]:
            continue
        present = port in bound_ports
        findings.append(
            {
                "code": "hdl_safety_binding",
                "hdl_port": port,
                "passed": present or not require_safety,
                "detail": (
                    f"{port} bound"
                    if present
                    else (
                        f"{port} unbound"
                        + (" (required)" if require_safety else " (optional)")
                    )
                ),
                "remedy": (
                    "bind_control_hdl or set_io_map with hdl_port="
                    f"{port}"
                ),
            }
        )
    unknown = [
        item["hdl_port"]
        for item in bindings
        if item.get("hdl_port") not in CONTROL_HDL_PORTS
    ]
    for port in unknown:
        findings.append(
            {
                "code": "hdl_port_unknown",
                "hdl_port": port,
                "passed": False,
                "detail": f"binding references unknown port {port!r}",
                "remedy": f"use one of {sorted(CONTROL_HDL_PORTS)}",
            }
        )
    passed = all(item["passed"] for item in findings) if findings else True
    payload = {
        "schema": "franklin.control_hdl_binding.v1",
        "assembly_id": assembly.id,
        "ok": passed,
        "require_safety": require_safety,
        "bindings": bindings,
        "io_derived": from_io,
        "bound_ports": sorted(bound_ports),
        "available_ports": {
            key: {"direction": value["direction"], "required_safety": value["required_safety"]}
            for key, value in CONTROL_HDL_PORTS.items()
        },
        "findings": findings,
        "scope": (
            "protocol correspondence to franklin_ctrl_top ports only; "
            "not silicon, PCB, or plant dynamics validation"
        ),
        "fidelity": "declared",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = _sha256(
        {k: v for k, v in payload.items() if k != "artifact_sha256"}
    )
    return payload


@gated("electronics_authoring.evaluate_electronics")
def evaluate_electronics(
    assembly: Assembly,
    *,
    require_completeness: bool = True,
    require_controller_maps: bool = False,
    require_hdl_safety: bool = False,
    require_power_awg: bool = False,
    require_pin_maps: bool = False,
    include_harness: bool = True,
    include_power: bool = False,
) -> dict[str, Any]:
    """Aggregate electronics authoring/verification rollup for the agent loop.

    Power architecture is off by default: it is a separate fab gate
    (``check_power_architecture``) that needs rail voltages / converters.
    Set ``include_power=True`` once supplies and converters are declared.
    """

    from .completeness import check_completeness
    from .harness import build_harness_package
    from .power_architecture import evaluate_power_architecture

    electrical = analyse_electrical(assembly).as_dict()
    completeness = (
        check_completeness(assembly)
        if require_completeness
        else {"ok": True, "skipped": True}
    )
    io_report = check_io_maps(
        assembly, require_controller_maps=require_controller_maps
    )
    hdl_report = check_control_hdl_binding(
        assembly, require_safety=require_hdl_safety
    )
    if include_harness:
        harness = build_harness_package(
            assembly,
            require_power_awg=require_power_awg,
            require_pin_maps=require_pin_maps,
        ).as_dict()
    else:
        harness = {"passed": True, "skipped": True, "cut_list": [], "causes": []}
    if include_power:
        power = evaluate_power_architecture(assembly).as_dict()
    else:
        power = {"passed": True, "skipped": True, "causes": []}

    gates = {
        "electrical": bool(electrical.get("passed", True)),
        "completeness": bool(completeness.get("ok", True)),
        "io_maps": bool(io_report.get("ok", True)),
        "control_hdl": bool(hdl_report.get("ok", True)),
        "harness": bool(harness.get("passed", True)),
        "power": bool(power.get("passed", True)),
    }
    ok = all(gates.values())
    remedies: list[str] = []
    if not gates["electrical"]:
        remedies.append("fix check_electrical findings (supply / driver / budget / AWG)")
    if not gates["completeness"]:
        remedies.append(
            "resolve check_completeness (encoder, driver, conductor, "
            "set_bus_address, set_homing)"
        )
    if not gates["io_maps"]:
        remedies.append("set_io_map / set_pin_map until check_io_maps passes")
    if not gates["control_hdl"]:
        remedies.append("bind_control_hdl for required safety ports")
    if include_harness and not gates["harness"]:
        remedies.append("scaffold_harness or connect_net / set_pin_map for harness")
    if include_power and not gates["power"]:
        remedies.append("set_duty_schedule / set_converters / enlarge supply")

    payload = {
        "schema": "franklin.electronics_evaluation.v1",
        "assembly_id": assembly.id,
        "ok": ok,
        "gates": gates,
        "include_harness": include_harness,
        "include_power": include_power,
        "remedies": remedies,
        "electrical": {
            "passed": electrical.get("passed"),
            "demand_a": electrical.get("demand_a"),
            "plant_demand_a": electrical.get("plant_demand_a"),
            "supply_capacity_a": electrical.get("supply_capacity_a"),
            "net_count": len(electrical.get("nets") or []),
            "finding_fails": [
                item
                for item in (electrical.get("findings") or [])
                if not item.get("passed", True)
            ],
        },
        "completeness": {
            "ok": completeness.get("ok"),
            "complete_joint_count": completeness.get("complete_joint_count"),
            "movable_joint_count": completeness.get("movable_joint_count"),
            "summary": completeness.get("summary"),
        },
        "io_maps": {
            "ok": io_report.get("ok"),
            "map_count": io_report.get("map_count"),
            "findings": [
                item for item in io_report.get("findings", []) if not item.get("passed")
            ],
        },
        "control_hdl": {
            "ok": hdl_report.get("ok"),
            "bound_ports": hdl_report.get("bound_ports"),
            "findings": [
                item for item in hdl_report.get("findings", []) if not item.get("passed")
            ],
        },
        "harness": {
            "passed": harness.get("passed"),
            "skipped": bool(harness.get("skipped")),
            "cut_count": len(harness.get("cut_list") or []),
            "causes": harness.get("causes") or [],
        },
        "power": {
            "passed": power.get("passed"),
            "skipped": bool(power.get("skipped")),
            "causes": power.get("causes") or [],
        },
        "fidelity": "estimated",
        "physical_validation": False,
        "not_included": [
            "PCB schematic / Gerber / fab package",
            "EMC, UL legal ampacity, SI",
            "silicon-validated HDL",
        ],
    }
    payload["artifact_sha256"] = _sha256(
        {k: v for k, v in payload.items() if k != "artifact_sha256"}
    )
    assembly.parameter_records["electronics_evaluation"] = payload
    return payload


@gated("electronics_authoring.build_electronics_package")
def build_electronics_package(
    assembly: Assembly,
    *,
    require_completeness: bool = True,
    require_controller_maps: bool = False,
    require_hdl_safety: bool = False,
    require_power_awg: bool = False,
    require_pin_maps: bool = False,
    include_harness: bool = True,
    include_power: bool = False,
) -> dict[str, Any]:
    """Hashed implementable electronics package (not a PCB fab kit)."""

    from .harness import get_pin_maps
    from .sourcing import shopping_list

    evaluation = evaluate_electronics(
        assembly,
        require_completeness=require_completeness,
        require_controller_maps=require_controller_maps,
        require_hdl_safety=require_hdl_safety,
        require_power_awg=require_power_awg,
        require_pin_maps=require_pin_maps,
        include_harness=include_harness,
        include_power=include_power,
    )
    electrical = analyse_electrical(assembly).as_dict()
    shop = shopping_list(assembly)
    electrical_lines: list[dict[str, Any]] = []
    for bucket in ("order", "fabricate", "unresolved"):
        for line in shop.get(bucket) or []:
            if isinstance(line, dict) and _shopping_line_is_electrical(line):
                electrical_lines.append({"bucket": bucket, **line})

    instances = []
    for inst in assembly.instances:
        spec = electrical_spec(inst.part)
        if not spec and not inst.part.parameters.get("bus_address"):
            continue
        instances.append(
            {
                "instance_id": inst.instance_id,
                "part_id": inst.part.id,
                "name": inst.part.name,
                "builder": inst.part.parameters.get("builder"),
                "electrical": spec,
                "bus": inst.part.parameters.get("bus"),
                "bus_address": inst.part.parameters.get("bus_address"),
                "continuous_current_a": inst.part.parameters.get(
                    "continuous_current_a"
                ),
                "designation": inst.part.parameters.get("designation")
                or inst.part.standard,
            }
        )

    package = {
        "schema": "franklin.electronics_package.v1",
        "assembly_id": assembly.id,
        "ok": bool(evaluation.get("ok")),
        "evaluation": evaluation,
        "nets": electrical.get("nets") or [],
        "harness_runs": electrical.get("harness") or [],
        "pin_maps": [item.as_dict() for item in get_pin_maps(assembly)],
        "io_maps": [item.as_dict() for item in get_io_maps(assembly)],
        "control_hdl_bindings": get_control_hdl_bindings(assembly),
        "instances": instances,
        "shopping_electrical": electrical_lines,
        "fidelity": "estimated",
        "physical_validation": False,
        "not_included": [
            "Gerber / pick-and-place / PCB fab",
            "manufacturer pinout claims without catalogue evidence",
            "UL/IEC ampacity as a legal rating",
        ],
        "scope": (
            "system electronics authoring package for shop bring-up: "
            "parts, nets, harness pins, I/O maps, power/completeness gates, "
            "optional franklin_ctrl protocol bindings"
        ),
    }
    package["artifact_sha256"] = _sha256(
        {k: v for k, v in package.items() if k != "artifact_sha256"}
    )
    assembly.parameter_records["electronics_package"] = {
        "artifact_sha256": package["artifact_sha256"],
        "ok": package["ok"],
        "schema": package["schema"],
    }
    return package


def _shopping_line_is_electrical(line: Any) -> bool:
    if hasattr(line, "role"):
        role = str(getattr(line, "role", "") or "").lower()
        return role in {"electronics", "electrical", "actuator"}
    if isinstance(line, dict):
        blob = " ".join(
            str(line.get(key) or "")
            for key in ("role", "category", "part_id", "name", "order_as")
        ).lower()
        return any(
            token in blob
            for token in (
                "electr",
                "driver",
                "encoder",
                "controller",
                "wire",
                "connector",
                "battery",
                "cell",
                "psu",
                "supply",
            )
        )
    return False


def electronics_package_markdown(package: dict[str, Any]) -> str:
    lines = [
        f"# Electronics package — {package.get('assembly_id', '')}",
        "",
        f"Verdict: {'PASS' if package.get('ok') else 'FAIL'} "
        f"(estimated; not PCB fab / not silicon-validated).",
        "",
        f"Artifact: `{package.get('artifact_sha256', '')}`",
        "",
        "## Gates",
        "",
    ]
    gates = (package.get("evaluation") or {}).get("gates") or {}
    for name, passed in sorted(gates.items()):
        lines.append(f"- {'PASS' if passed else 'FAIL'} — {name}")
    remedies = (package.get("evaluation") or {}).get("remedies") or []
    if remedies:
        lines += ["", "## Remedies", ""]
        lines += [f"- {item}" for item in remedies]
    lines += ["", "## Instances with electrical declarations", ""]
    for inst in package.get("instances") or []:
        role = (inst.get("electrical") or {}).get("role", "?")
        lines.append(
            f"- `{inst.get('instance_id')}` ({role}) "
            f"{inst.get('name') or inst.get('part_id')}"
            + (
                f" bus={inst.get('bus')}:{inst.get('bus_address')}"
                if inst.get("bus_address") is not None
                else ""
            )
        )
    lines += [
        "",
        "## Not included",
        "",
    ]
    for item in package.get("not_included") or []:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


@gated("electronics_authoring.write_electronics_package")
def write_electronics_package(
    assembly: Assembly,
    output_dir: str | Path,
    *,
    require_completeness: bool = True,
    require_controller_maps: bool = False,
    require_hdl_safety: bool = False,
    require_power_awg: bool = False,
    require_pin_maps: bool = False,
    include_harness: bool = True,
    include_power: bool = False,
) -> dict[str, Any]:
    """Write electronics.md / electronics.json under ``output_dir``."""

    package = build_electronics_package(
        assembly,
        require_completeness=require_completeness,
        require_controller_maps=require_controller_maps,
        require_hdl_safety=require_hdl_safety,
        require_power_awg=require_power_awg,
        require_pin_maps=require_pin_maps,
        include_harness=include_harness,
        include_power=include_power,
    )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    markdown_path = root / "electronics.md"
    manifest_path = root / "electronics.json"
    markdown_path.write_text(electronics_package_markdown(package), encoding="utf-8")
    manifest_path.write_text(
        json.dumps(package, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return {
        "output_dir": str(root.resolve()),
        "written_files": ["electronics.md", "electronics.json"],
        "package": package,
        "ok": bool(package.get("ok")),
        "artifact_sha256": package.get("artifact_sha256"),
        "physical_validation": False,
    }


__all__ = [
    "CONTROL_HDL_PORTS",
    "IoAssignment",
    "IoMap",
    "bind_control_hdl",
    "build_electronics_package",
    "check_control_hdl_binding",
    "check_io_maps",
    "electronics_package_markdown",
    "evaluate_electronics",
    "get_control_hdl_bindings",
    "get_io_maps",
    "set_bus_address",
    "set_electrical_role",
    "set_io_map",
    "set_io_maps",
    "write_electronics_package",
]
