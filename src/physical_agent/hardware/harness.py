"""Harness depth beyond AWG: connectors, pin maps, loom cut lists.

Part 4 of the fab-ready program. Builds on ``electrical.analyse_electrical``
(branch current / drop) with:

* connector envelopes (gender + series + mating-cycle evidence)
* pin-map records (signal ↔ pin; ``missing`` allowed until contracted)
* loom grouping and a hashed labeled cut list

Still ``not_included``: full EMC/SI, UL ampacity as legal claim, skin effect.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .electrical import (
    SERVICE_LOOP_M,
    analyse_electrical,
    connect,
    electrical_spec,
    endpoint_instance_id,
    get_nets,
    select_awg_for_current,
)

Gender = Literal["plug", "receptacle"]
PinStatus = Literal["declared", "partial", "missing"]


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class PinAssignment(BaseModel):
    """One pin on a connector."""

    model_config = ConfigDict(extra="forbid")

    pin: str
    signal: str | None = None
    net: str | None = None
    status: Literal["declared", "missing"] = "missing"


class PinMap(BaseModel):
    """Signal names ↔ pins for one connector instance."""

    model_config = ConfigDict(extra="forbid")

    connector_instance: str
    series: str = ""
    pins: list[PinAssignment] = Field(default_factory=list)
    status: PinStatus = "missing"
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class LoomGroup(BaseModel):
    """A labeled bundle of harness runs that travel together."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    nets: list[str] = Field(default_factory=list)
    run_count: int = 0
    total_cut_length_m: float = 0
    service_loop_m: float = SERVICE_LOOP_M
    kinds: list[str] = Field(default_factory=list)


class CutListLine(BaseModel):
    """One labeled wire to cut."""

    model_config = ConfigDict(extra="forbid")

    label: str
    net: str
    kind: str
    from_endpoint: str
    to_endpoint: str
    cut_length_m: float
    awg: int | None = None
    loom: str = ""
    branch_current_a: float | None = None
    voltage_drop_v: float | None = None


class HarnessFinding(BaseModel):
    """One harness / connector / pin-map rule outcome."""

    model_config = ConfigDict(extra="forbid")

    code: str
    passed: bool
    subject: str = ""
    detail: str = ""
    recovery_options: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class HarnessPackage(BaseModel):
    """Hashed power+signal harness package for a subsystem."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.harness_package.v1"
    assembly_id: str = ""
    passed: bool = False
    cut_list: list[CutListLine] = Field(default_factory=list)
    looms: list[LoomGroup] = Field(default_factory=list)
    connectors: list[dict[str, Any]] = Field(default_factory=list)
    pin_maps: list[PinMap] = Field(default_factory=list)
    findings: list[HarnessFinding] = Field(default_factory=list)
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    electrical: dict[str, Any] = Field(default_factory=dict)
    fidelity: str = "estimated"
    physical_validation: bool = False
    artifact_sha256: str = ""
    not_included: list[str] = Field(
        default_factory=lambda: [
            "EMC, shielding, and grounding topology",
            "signal integrity and timing",
            "temperature-derated UL ampacity tables (chassis estimate only)",
            "skin effect and AC impedance",
        ]
    )
    note: str = (
        "Harness package is cuttable/mateable wiring evidence. It is not EMC "
        "certification or physical validation."
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload

    def to_markdown(self) -> str:
        lines = [
            f"# Harness — {self.assembly_id}",
            "",
            f"{'PASS' if self.passed else 'FAIL'} · {len(self.cut_list)} cut(s) · "
            f"{len(self.looms)} loom(s) · {len(self.connectors)} connector(s)",
            "",
        ]
        if self.findings:
            lines += ["## Findings", ""]
            for item in self.findings:
                mark = "PASS" if item.passed else "FAIL"
                lines.append(
                    f"- **{mark}** `{item.code}` {item.subject}: {item.detail}"
                )
            lines.append("")
        if self.cut_list:
            lines += [
                "## Cut list",
                "",
                "| Label | Net | From | To | Cut (mm) | AWG | Loom |",
                "| --- | --- | --- | --- | ---: | ---: | --- |",
            ]
            for item in self.cut_list:
                awg = "-" if item.awg is None else str(item.awg)
                lines.append(
                    f"| {item.label} | {item.net} | {item.from_endpoint} | "
                    f"{item.to_endpoint} | {item.cut_length_m * 1000:.0f} | {awg} | "
                    f"{item.loom or '-'} |"
                )
            lines.append("")
        if self.pin_maps:
            lines += ["## Pin maps", ""]
            for pmap in self.pin_maps:
                lines.append(f"### {pmap.connector_instance} ({pmap.status})")
                for pin in pmap.pins:
                    signal = pin.signal if pin.signal is not None else "missing"
                    lines.append(f"- pin {pin.pin}: {signal}")
                lines.append("")
        lines += [
            f"EMC/SI and UL legal ampacity are not included. "
            f"artifact_sha256={self.artifact_sha256 or '(pending)'}",
            "",
        ]
        return "\n".join(lines)


def connector_spec(part: Any) -> dict[str, Any] | None:
    """Return connector parameters when the part is a connector envelope."""

    params = getattr(part, "parameters", None) or {}
    if not isinstance(params, dict):
        return None
    raw = params.get("connector")
    if isinstance(raw, dict) and raw.get("series"):
        return dict(raw)
    if params.get("builder") == "electrical_connector":
        return {
            "series": str(params.get("series") or "generic"),
            "gender": str(params.get("gender") or "plug"),
            "pin_count": int(params.get("pin_count") or 0),
            "mating_cycles": params.get("mating_cycles"),
            "mating_cycles_status": str(
                params.get("mating_cycles_status") or "missing"
            ),
        }
    return None


def list_connectors(assembly: Assembly) -> list[dict[str, Any]]:
    found = []
    for instance in assembly.instances:
        spec = connector_spec(instance.part)
        if not spec:
            continue
        found.append(
            {
                "instance_id": instance.instance_id,
                "part_id": instance.part.id,
                "series": spec.get("series"),
                "gender": spec.get("gender"),
                "pin_count": spec.get("pin_count"),
                "mating_cycles": spec.get("mating_cycles"),
                "mating_cycles_status": spec.get("mating_cycles_status", "missing"),
            }
        )
    return found


def get_pin_maps(assembly: Assembly) -> list[PinMap]:
    raw = assembly.parameter_records.get("pin_maps")
    if not isinstance(raw, list):
        return []
    return [PinMap.model_validate(item) for item in raw if isinstance(item, dict)]


@gated("harness.set_pin_maps")
def set_pin_maps(assembly: Assembly, maps: list[PinMap]) -> None:
    assembly.parameter_records["pin_maps"] = [item.as_dict() for item in maps]


@gated("harness.set_pin_map")
def set_pin_map(
    assembly: Assembly,
    connector_instance: str,
    pins: list[dict[str, Any]] | list[PinAssignment],
    *,
    series: str = "",
    note: str = "",
) -> PinMap:
    """Declare or replace a pin map for one connector instance."""

    assignments: list[PinAssignment] = []
    for item in pins:
        if isinstance(item, PinAssignment):
            assignments.append(item)
            continue
        signal = item.get("signal")
        assignments.append(
            PinAssignment(
                pin=str(item.get("pin")),
                signal=None if signal in (None, "", "missing") else str(signal),
                net=item.get("net"),
                status="declared" if signal not in (None, "", "missing") else "missing",
            )
        )
    declared = sum(1 for item in assignments if item.status == "declared")
    if not assignments:
        status: PinStatus = "missing"
    elif declared == len(assignments):
        status = "declared"
    elif declared == 0:
        status = "missing"
    else:
        status = "partial"
    if not series:
        for connector in list_connectors(assembly):
            if connector["instance_id"] != connector_instance:
                continue
            series = str(connector.get("series") or "")
            break
    pmap = PinMap(
        connector_instance=connector_instance,
        series=series,
        pins=assignments,
        status=status,
        note=note,
    )
    existing = [
        item
        for item in get_pin_maps(assembly)
        if item.connector_instance != connector_instance
    ]
    set_pin_maps(assembly, [*existing, pmap])
    return pmap


def _gender_findings(assembly: Assembly) -> list[HarnessFinding]:
    """Fail when same-series connectors share gender without a mate pair."""

    connectors = list_connectors(assembly)
    by_series: dict[str, list[dict[str, Any]]] = {}
    for item in connectors:
        by_series.setdefault(str(item["series"]), []).append(item)
    findings: list[HarnessFinding] = []
    for series, group in sorted(by_series.items()):
        if len(group) < 2:
            continue
        # A series is only unmateable when *every* connector on it shares one
        # gender: several plug+receptacle pairs of the same series are fine.
        genders = {item.get("gender") for item in group}
        if len(genders) > 1:
            continue
        only = next(iter(genders))
        subject = "+".join(item["instance_id"] for item in group)
        findings.append(
            HarnessFinding(
                code="connector_gender_mismatch",
                passed=False,
                subject=subject,
                detail=(
                    f"series {series!r}: {len(group)} connectors all {only} "
                    "— cannot mate"
                ),
                recovery_options=[
                    f"replace one connector with the opposite gender for series "
                    f"{series!r}"
                ],
            )
        )
    return findings


def _pin_map_findings(
    assembly: Assembly, *, require_pin_maps: bool
) -> list[HarnessFinding]:
    connectors = list_connectors(assembly)
    maps = {item.connector_instance: item for item in get_pin_maps(assembly)}
    findings: list[HarnessFinding] = []
    for connector in connectors:
        instance_id = connector["instance_id"]
        pmap = maps.get(instance_id)
        if pmap is None or pmap.status == "missing":
            findings.append(
                HarnessFinding(
                    code="pin_map_missing",
                    passed=not require_pin_maps,
                    subject=instance_id,
                    detail="pin map missing"
                    + (
                        " (required by fab_ready_contract.require_pin_maps)"
                        if require_pin_maps
                        else " (reported only)"
                    ),
                    recovery_options=[
                        "call set_pin_map with signal names for each pin, or "
                        "disable require_pin_maps on the contract"
                    ]
                    if require_pin_maps
                    else [],
                )
            )
            continue
        if pmap.status == "partial":
            findings.append(
                HarnessFinding(
                    code="pin_map_partial",
                    passed=not require_pin_maps,
                    subject=instance_id,
                    detail=f"pin map partial ({pmap.status})",
                    recovery_options=[
                        "declare a signal on every pin"
                    ]
                    if require_pin_maps
                    else [],
                )
            )
            continue
        findings.append(
            HarnessFinding(
                code="pin_map_declared",
                passed=True,
                subject=instance_id,
                detail=f"{len(pmap.pins)} pin(s) declared",
            )
        )
    return findings


def _awg_findings(
    electrical: dict[str, Any], *, require_power_awg: bool
) -> list[HarnessFinding]:
    findings: list[HarnessFinding] = []
    for item in electrical.get("findings") or []:
        code = item.get("code")
        if code == "wire_gauge_missing":
            findings.append(
                HarnessFinding(
                    code="wire_gauge_missing",
                    passed=not require_power_awg,
                    subject=str(item.get("instance_id") or ""),
                    detail=str(item.get("detail") or ""),
                    recovery_options=[
                        "declare awg on each power net via connect(..., awg=), "
                        "or set require_power_awg=false"
                    ]
                    if require_power_awg
                    else [],
                )
            )
            continue
        if code not in frozenset({"voltage_drop", "branch_overload"}):
            continue
        if item.get("passed", True):
            continue
        findings.append(
            HarnessFinding(
                code=str(code),
                passed=False,
                subject=str(item.get("instance_id") or ""),
                detail=str(item.get("detail") or ""),
                recovery_options=[
                    "increase AWG, shorten the run, or reduce branch current"
                ],
            )
        )
    return findings


def _group_looms(cut_list: list[CutListLine]) -> list[LoomGroup]:
    """Group runs by kind (power/signal); one loom per kind when present."""

    buckets: dict[str, list[CutListLine]] = {}
    for item in cut_list:
        buckets.setdefault(item.kind, []).append(item)
    looms: list[LoomGroup] = []
    for kind, runs in sorted(buckets.items()):
        loom_id = f"loom_{kind}"
        for run in runs:
            run.loom = loom_id
        looms.append(
            LoomGroup(
                id=loom_id,
                label=f"{kind} loom",
                nets=sorted({item.net for item in runs}),
                run_count=len(runs),
                total_cut_length_m=round(sum(item.cut_length_m for item in runs), 4),
                service_loop_m=SERVICE_LOOP_M,
                kinds=[kind],
            )
        )
    return looms


@gated("harness.build_harness_package")
def build_harness_package(
    assembly: Assembly,
    *,
    require_power_awg: bool = False,
    require_pin_maps: bool = False,
) -> HarnessPackage:
    """Build a hashed harness package (cut list, looms, connectors, pin maps)."""

    roles = {
        instance.instance_id: electrical_spec(instance.part)
        for instance in assembly.instances
        if electrical_spec(instance.part)
    }
    connectors = list_connectors(assembly)
    electrical_report = analyse_electrical(assembly)
    electrical_payload = electrical_report.as_dict()

    cut_list: list[CutListLine] = []
    for index, run in enumerate(electrical_report.harness, start=1):
        cut_list.append(
            CutListLine(
                label=f"W{index:03d}",
                net=run.net,
                kind=run.kind,
                from_endpoint=run.from_endpoint,
                to_endpoint=run.to_endpoint,
                cut_length_m=run.cut_length_m,
                awg=run.awg,
                branch_current_a=run.branch_current_a,
                voltage_drop_v=run.voltage_drop_v,
            )
        )
    looms = _group_looms(cut_list)

    findings: list[HarnessFinding] = []
    findings.extend(_gender_findings(assembly))
    findings.extend(_pin_map_findings(assembly, require_pin_maps=require_pin_maps))
    findings.extend(
        _awg_findings(electrical_payload, require_power_awg=require_power_awg)
    )

    from .joint_packaging import list_drive_stacks

    stacks = list_drive_stacks(assembly)
    if not roles and not connectors and not get_nets(assembly) and not stacks:
        package = HarnessPackage(
            assembly_id=getattr(assembly, "id", "") or "",
            passed=True,
            findings=[
                HarnessFinding(
                    code="harness_vacuous",
                    passed=True,
                    detail=(
                        "no electrical roles, nets, connectors, or drive stacks "
                        "declared"
                    ),
                )
            ],
            electrical={"vacuous": True},
        )
    else:
        failing = [item for item in findings if not item.passed]
        package = HarnessPackage(
            assembly_id=getattr(assembly, "id", "") or "",
            passed=not failing,
            cut_list=cut_list,
            looms=looms,
            connectors=connectors,
            pin_maps=get_pin_maps(assembly),
            findings=findings,
            causes=[
                f"{item.code}:{item.subject or 'harness'}" for item in failing
            ],
            recovery_options=list(
                dict.fromkeys(
                    opt for item in failing for opt in item.recovery_options
                )
            ),
            electrical={
                "passed": electrical_report.passed,
                "demand_a": electrical_report.demand_a,
                "supply_capacity_a": electrical_report.supply_capacity_a,
                "harness_length_m": round(electrical_report.harness_length_m, 4),
                "unconnected": list(electrical_report.unconnected),
            },
        )

    hashed = package.as_dict()
    package.artifact_sha256 = hashed["artifact_sha256"]
    assembly.parameter_records["harness_package"] = {
        "artifact_sha256": package.artifact_sha256,
        "passed": package.passed,
        "cut_count": len(package.cut_list),
        "causes": package.causes,
    }
    return package


@gated("harness.write_harness_package")
def write_harness_package(
    assembly: Assembly,
    output_dir: str | Path,
    *,
    require_power_awg: bool = False,
    require_pin_maps: bool = False,
) -> dict[str, Any]:
    """Write harness.md / harness.json under ``output_dir``."""

    package = build_harness_package(
        assembly,
        require_power_awg=require_power_awg,
        require_pin_maps=require_pin_maps,
    )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    markdown_path = root / "harness.md"
    manifest_path = root / "harness.json"
    payload = package.as_dict()
    markdown_path.write_text(package.to_markdown(), encoding="utf-8")
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "output_dir": str(root.resolve()),
        "written_files": ["harness.md", "harness.json"],
        "package": payload,
    }



def _limb_loom_key(instance_id: str) -> str:
    """Group harness runs by limb_* prefix when present, else chassis."""

    parts = instance_id.split("_")
    if len(parts) >= 2 and parts[0] == "limb" and parts[1].isdigit():
        return f"limb_{parts[1]}"
    if instance_id.startswith("trunk") or instance_id == "base_pad":
        return "trunk"
    return "chassis"


@gated("physical_agent.hardware.harness.scaffold_harness")
def scaffold_harness(
    editor: Any,
    *,
    place_supply: bool = True,
    supply_voltage_v: float = 6.0,
    supply_watts: float = 120.0,
    series: str = "jst_xh",
    pin_count: int = 2,
    declare_pin_signals: bool = True,
) -> dict[str, Any]:
    """Place connectors, seed pin maps, and wire power nets from load roles.

    Builds a cuttable harness scaffold from declared electrical roles and drive
    stacks. AWG comes from ``select_awg_for_current`` (chassis estimate, not UL).
    Pin signals are declared only when ``declare_pin_signals`` is true; mating
    cycles stay ``missing`` unless the catalogue part already carries them.
    Does not invent continuous current beyond each part's declared role.
    """

    from .catalogue import electrical_connector

    assembly = editor.assembly
    placed: list[dict[str, Any]] = []
    nets_made: list[str] = []
    pin_maps: list[str] = []
    skipped: list[dict[str, Any]] = []

    # Supply
    sources = [
        item.instance_id
        for item in assembly.instances
        if electrical_spec(item.part).get("role") == "source"
    ]
    supply_id = sources[0] if sources else None
    if supply_id is None and place_supply:
        supply_id = editor.add(
            "power_supply",
            {"voltage_v": supply_voltage_v, "watts": supply_watts},
            instance_id="harness_psu",
            position_m=(0.0, 0.35, 0.05),
        )
        placed.append({"kind": "supply", "instance_id": supply_id})
    elif supply_id is None:
        return {
            "schema": "franklin.scaffold_harness.v1",
            "ok": False,
            "detail": "no electrical source and place_supply=False",
            "recovery_options": [
                "call scaffold_harness with place_supply=True or add a power_supply"
            ],
            "physical_validation": False,
        }

    # Loads: electrical role load/driver, preferring drive-stack actuators.
    from .joint_packaging import list_drive_stacks

    loads: list[tuple[str, str, float]] = []
    stack_actuators = {
        str(stack.get("actuator"))
        for stack in list_drive_stacks(assembly)
        if stack.get("actuator")
    }
    for instance in assembly.instances:
        spec = electrical_spec(instance.part)
        role = spec.get("role")
        if role not in {"load", "driver", "controller"}:
            continue
        # Prefer a power/signal terminal that exists.
        ports = {port.id: port.kind for port in instance.part.ports}
        terminal = None
        for candidate in ("leads", "lead", "pwr", "power", "dc_in", "pin_1"):
            if candidate in ports:
                terminal = candidate
                break
        if terminal is None:
            for port_id, kind in ports.items():
                if kind in {"power_in", "signal_in"}:
                    terminal = port_id
                    break
        if terminal is None:
            skipped.append(
                {
                    "instance_id": instance.instance_id,
                    "reason": "no_electrical_terminal",
                }
            )
            continue
        current = float(spec.get("current_a") or 0.0)
        if role == "driver":
            # Driver DC bus carries the switched/plant current, not the driver's
            # logic draw — size AWG for what the copper must actually move.
            switched = spec.get("switched_a")
            if switched is None:
                switched = (instance.part.parameters or {}).get("continuous_current_a")
            if switched is not None:
                current = max(current, float(switched))
            for other in assembly.instances:
                other_spec = electrical_spec(other.part)
                if (
                    other_spec.get("role") == "load"
                    and other_spec.get("needs_driver")
                ):
                    current = max(current, float(other_spec.get("current_a") or 0.0))
        loads.append((instance.instance_id, terminal, current))

    if not loads and stack_actuators:
        skipped.append(
            {
                "reason": "drive_stacks_without_electrical_terminals",
                "actuators": sorted(stack_actuators),
            }
        )

    # Resolve supply terminal
    supply_ports = {
        port.id: port.kind
        for port in assembly.instance(supply_id).part.ports
    }
    supply_terminal = None
    for candidate in ("dc_out", "pwr", "power_out", "pin_1"):
        if candidate in supply_ports:
            supply_terminal = candidate
            break
    if supply_terminal is None:
        for port_id, kind in supply_ports.items():
            if kind == "power_out":
                supply_terminal = port_id
                break
    if supply_terminal is None:
        return {
            "schema": "franklin.scaffold_harness.v1",
            "ok": False,
            "detail": f"supply {supply_id!r} has no power_out terminal",
            "physical_validation": False,
        }

    supply_spec = electrical_spec(assembly.instance(supply_id).part)
    voltage = float(
        supply_spec.get("voltage_v") or supply_voltage_v or 0.0
    )

    for index, (load_id, load_terminal, current_a) in enumerate(loads):
        loom = _limb_loom_key(load_id)
        plug_id = f"{load_id}_plug"
        recept_id = f"{load_id}_receptacle"
        # Place near load / near supply.
        try:
            load_pose = assembly.solve()[load_id]
            lx, ly, lz = (float(v) for v in load_pose.position_m)
        except Exception:
            lx, ly, lz = 0.1 * index, 0.0, 0.1
        if plug_id not in {item.instance_id for item in assembly.instances}:
            editor.add(
                "electrical_connector",
                {"series": series, "gender": "plug", "pin_count": pin_count},
                instance_id=plug_id,
                position_m=(lx + 0.02, ly, lz),
            )
            placed.append({"kind": "connector", "instance_id": plug_id, "gender": "plug"})
        if recept_id not in {item.instance_id for item in assembly.instances}:
            editor.add(
                "electrical_connector",
                {
                    "series": series,
                    "gender": "receptacle",
                    "pin_count": pin_count,
                },
                instance_id=recept_id,
                position_m=(0.02, 0.32 + 0.02 * index, 0.05),
            )
            placed.append(
                {
                    "kind": "connector",
                    "instance_id": recept_id,
                    "gender": "receptacle",
                }
            )

        if declare_pin_signals:
            pins = [
                {"pin": "1", "signal": "V+", "net": f"power_{load_id}"},
                {"pin": "2", "signal": "GND", "net": f"power_{load_id}"},
            ]
            for extra in range(3, pin_count + 1):
                pins.append({"pin": str(extra), "signal": f"SIG{extra - 2}"})
            for connector in (plug_id, recept_id):
                set_pin_map(assembly, connector, pins, series=series)
                pin_maps.append(connector)

        gauge = select_awg_for_current(max(current_a, 0.1))
        awg = gauge.get("awg")
        net_id = f"power_{loom}_{load_id}"
        endpoints = [
            f"{supply_id}.{supply_terminal}",
            f"{recept_id}.pin_1",
            f"{plug_id}.pin_1",
            f"{load_id}.{load_terminal}",
        ]
        # Deduplicate if supply already on a shared bus — still one net per load
        # so branch current stays attributable.
        try:
            connect(
                assembly,
                net_id,
                endpoints,
                kind="power",
                nominal_voltage_v=voltage,
                awg=awg if isinstance(awg, int) else None,
            )
            nets_made.append(net_id)
        except Exception as exc:
            skipped.append(
                {
                    "instance_id": load_id,
                    "reason": f"connect_failed:{exc}",
                }
            )

    package = build_harness_package(assembly, require_power_awg=True, require_pin_maps=True)
    # Annotate looms with limb keys when cut list exists.
    limb_looms: dict[str, list[str]] = {}
    for line in package.cut_list:
        key = _limb_loom_key(endpoint_instance_id(line.to_endpoint))
        limb_looms.setdefault(key, []).append(line.label)

    report = {
        "schema": "franklin.scaffold_harness.v1",
        "ok": bool(package.passed and nets_made),
        "supply": supply_id,
        "placed": placed,
        "nets": nets_made,
        "pin_maps": pin_maps,
        "skipped": skipped,
        "load_count": len(loads),
        "limb_looms": {k: len(v) for k, v in sorted(limb_looms.items())},
        "harness_passed": package.passed,
        "harness_causes": list(package.causes),
        "awg_status": "estimated",
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Scaffold places catalogue connectors and chassis-table AWG. "
            "Mating cycles and UL ampacity remain missing/estimated."
        ),
    }
    assembly.parameter_records["scaffold_harness"] = report
    return report



__all__ = [
    "CutListLine",
    "Gender",
    "HarnessFinding",
    "HarnessPackage",
    "LoomGroup",
    "PinAssignment",
    "PinMap",
    "build_harness_package",
    "connector_spec",
    "get_pin_maps",
    "list_connectors",
    "set_pin_map",
    "set_pin_maps",
    "write_harness_package",
]
