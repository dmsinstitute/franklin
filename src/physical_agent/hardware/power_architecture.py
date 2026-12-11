"""Machine-scale power architecture & continuous duty (Part 6).

Whole-plant electrical / thermal budget beyond single-net AWG checks:

* rails (logic vs actuator) from declared voltages
* peak vs continuous RMS demand from a duty schedule
* inrush evidence (``missing`` unless declared)
* PSU/battery capacity from catalogue evidence only
* mixed-voltage nets without declared converters

Does not invent continuous ratings, UL tables, or battery chemistry. Blocks
``fab_ready`` via ``power_closed`` when evidence says overload.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .electrical import electrical_spec, endpoint_instance_id, get_nets
from .robotics import get_drives

RailKind = Literal["logic", "actuator", "mixed", "unspecified"]
EvidenceStatus = Literal["declared", "estimated", "missing"]

LOGIC_VOLTAGE_MAX_V = 5.5


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class DutyPhase(BaseModel):
    """One interval in a machine duty schedule."""

    model_config = ConfigDict(extra="forbid")

    id: str = ""
    duration_s: float = 1.0
    #: Fraction of peak rail current drawn during this phase (0..1+).
    current_fraction: float = 1.0


class DutySchedule(BaseModel):
    """Declared duty used for continuous RMS sizing."""

    model_config = ConfigDict(extra="forbid")

    phases: list[DutyPhase] = Field(default_factory=list)
    source: str = "declared"
    status: EvidenceStatus = "declared"
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ConverterRecord(BaseModel):
    """Declared DC/DC or level converter between rails."""

    model_config = ConfigDict(extra="forbid")

    id: str
    input_voltage_v: float
    output_voltage_v: float
    efficiency: float = 0.9
    capacity_a: float | None = None
    source_instance: str | None = None
    status: EvidenceStatus = "declared"


class PowerRail(BaseModel):
    """One voltage domain in the machine."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: RailKind = "unspecified"
    nominal_voltage_v: float
    sources: list[str] = Field(default_factory=list)
    loads: list[str] = Field(default_factory=list)
    peak_demand_a: float = 0.0
    supply_capacity_a: float = 0.0
    #: Continuous rail capacity when declared on the source; else None/missing.
    continuous_capacity_a: float | None = None
    continuous_capacity_status: EvidenceStatus = "missing"
    continuous_rms_a: float | None = None
    continuous_rms_status: EvidenceStatus = "missing"
    inrush_a: float | None = None
    inrush_status: EvidenceStatus = "missing"
    peak_headroom: float | None = None
    continuous_headroom: float | None = None


class PowerFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    passed: bool
    subject: str = ""
    detail: str = ""
    recovery_options: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class PowerArchitectureReport(BaseModel):
    """Hashed machine-level power / continuous-duty verdict."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.power_architecture.v1"
    assembly_id: str = ""
    passed: bool = False
    applicable: bool = True
    rails: list[PowerRail] = Field(default_factory=list)
    converters: list[ConverterRecord] = Field(default_factory=list)
    duty_schedule: DutySchedule | None = None
    drive_continuous: list[dict[str, Any]] = Field(default_factory=list)
    findings: list[PowerFinding] = Field(default_factory=list)
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    fidelity: str = "estimated"
    physical_validation: bool = False
    artifact_sha256: str = ""
    not_included: list[str] = Field(
        default_factory=lambda: [
            "battery chemistry / regen models",
            "UL ampacity as a legal claim",
            "EMC / conducted emissions",
            "nonlinear I²t winding thermal models",
        ]
    )
    note: str = (
        "Machine power architecture is an estimated budget from catalogue "
        "evidence and a declared duty schedule. It is not physical validation."
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload


@gated("power_architecture.set_duty_schedule")
def set_duty_schedule(
    assembly: Assembly,
    phases: list[dict[str, Any]] | list[DutyPhase],
    *,
    source: str = "declared",
    status: EvidenceStatus = "declared",
    note: str = "",
) -> DutySchedule:
    """Record the duty schedule used for continuous RMS sizing."""

    parsed = [
        item if isinstance(item, DutyPhase) else DutyPhase.model_validate(item)
        for item in phases
    ]
    if not parsed:
        raise ValueError("duty schedule needs at least one phase")
    for phase in parsed:
        if phase.duration_s <= 0 or not math.isfinite(phase.duration_s):
            raise ValueError(f"phase {phase.id!r} duration_s must be positive")
        if phase.current_fraction < 0 or not math.isfinite(phase.current_fraction):
            raise ValueError(f"phase {phase.id!r} current_fraction must be >= 0")
    schedule = DutySchedule(
        phases=parsed, source=source, status=status, note=note
    )
    assembly.parameter_records["duty_schedule"] = schedule.as_dict()
    return schedule


def get_duty_schedule(assembly: Assembly) -> DutySchedule | None:
    raw = assembly.parameter_records.get("duty_schedule")
    if isinstance(raw, dict):
        return DutySchedule.model_validate(raw)
    # Derive a coarse schedule from a prior contact-schedule snapshot when present.
    contact = assembly.parameter_records.get("contact_schedule")
    if isinstance(contact, dict) and contact.get("phases"):
        phases: list[DutyPhase] = []
        for index, phase in enumerate(contact["phases"]):
            if not isinstance(phase, dict):
                continue
            duration = float(phase.get("duration_s") or 0.5)
            # Hold-like phases draw less; motion phases assume peak until
            # measured currents exist.
            fraction = 0.35 if str(phase.get("profile") or "") == "hold" else 1.0
            if phase.get("passed") is False:
                fraction = 1.0
            phases.append(
                DutyPhase(
                    id=str(phase.get("id") or f"phase_{index}"),
                    duration_s=duration,
                    current_fraction=fraction,
                )
            )
        if phases:
            return DutySchedule(
                phases=phases,
                source="contact_schedule",
                status="estimated",
                note="derived from contact_schedule phase durations; currents estimated",
            )
    return None


@gated("power_architecture.set_converters")
def set_converters(
    assembly: Assembly, converters: list[dict[str, Any]] | list[ConverterRecord]
) -> list[ConverterRecord]:
    parsed = [
        item
        if isinstance(item, ConverterRecord)
        else ConverterRecord.model_validate(item)
        for item in converters
    ]
    assembly.parameter_records["converters"] = [
        item.model_dump(mode="json") for item in parsed
    ]
    return parsed


def get_converters(assembly: Assembly) -> list[ConverterRecord]:
    raw = assembly.parameter_records.get("converters")
    found: list[ConverterRecord] = []
    if isinstance(raw, list):
        found.extend(
            ConverterRecord.model_validate(item)
            for item in raw
            if isinstance(item, dict)
        )
    # Catalogue parts stamped as converters.
    for instance in assembly.instances:
        spec = electrical_spec(instance.part)
        if spec.get("role") != "converter":
            continue
        found.append(
            ConverterRecord(
                id=f"part:{instance.instance_id}",
                input_voltage_v=float(spec.get("input_voltage_v") or 0.0),
                output_voltage_v=float(
                    spec.get("output_voltage_v") or spec.get("voltage_v") or 0.0
                ),
                efficiency=float(spec.get("efficiency") or 0.9),
                capacity_a=(
                    float(spec["capacity_a"])
                    if spec.get("capacity_a") is not None
                    else None
                ),
                source_instance=instance.instance_id,
                status="declared",
            )
        )
    # Dedupe by id.
    by_id = {item.id: item for item in found}
    return list(by_id.values())


def _rail_kind(voltage_v: float, explicit: str | None) -> RailKind:
    if explicit in {"logic", "actuator", "mixed", "unspecified"}:
        return explicit  # type: ignore[return-value]
    if voltage_v <= 0:
        return "unspecified"
    if voltage_v <= LOGIC_VOLTAGE_MAX_V:
        return "logic"
    return "actuator"


def _rms_fraction(schedule: DutySchedule) -> float:
    total_t = sum(phase.duration_s for phase in schedule.phases)
    if total_t <= 0:
        return 1.0
    acc = sum(
        (phase.current_fraction**2) * phase.duration_s for phase in schedule.phases
    )
    return math.sqrt(acc / total_t)


def _roles(assembly: Assembly) -> dict[str, dict[str, Any]]:
    return {
        instance.instance_id: electrical_spec(instance.part)
        for instance in assembly.instances
        if electrical_spec(instance.part)
    }


@gated("power_architecture.evaluate_power_architecture")
def evaluate_power_architecture(
    assembly: Assembly,
    *,
    require_continuous_duty: bool = False,
    require_inrush: bool = False,
) -> PowerArchitectureReport:
    """Build the machine power report; fail on evidenced overload."""

    roles = _roles(assembly)
    if not roles:
        report = PowerArchitectureReport(
            assembly_id=getattr(assembly, "id", "") or "",
            passed=True,
            applicable=False,
            findings=[
                PowerFinding(
                    code="power_vacuous",
                    passed=True,
                    detail="no electrical roles declared; power architecture vacuous",
                )
            ],
        )
        hashed = report.as_dict()
        report.artifact_sha256 = hashed["artifact_sha256"]
        return report

    # Bucket by rounded voltage.
    buckets: dict[float, dict[str, Any]] = {}
    for instance_id, spec in sorted(roles.items()):
        voltage = float(spec.get("voltage_v") or 0.0)
        key = round(voltage, 3)
        bucket = buckets.setdefault(
            key,
            {
                "voltage_v": voltage,
                "kind": _rail_kind(voltage, spec.get("rail")),
                "sources": [],
                "loads": [],
                "peak_demand_a": 0.0,
                "supply_capacity_a": 0.0,
                "continuous_capacity_a": None,
                "continuous_capacity_status": "missing",
                "inrush_a": 0.0,
                "inrush_declared": False,
            },
        )
        # If any member explicitly sets rail, prefer actuator over logic when mixed.
        explicit = spec.get("rail")
        if explicit in {"logic", "actuator"}:
            if bucket["kind"] not in {explicit, "unspecified"} and bucket["kind"] != explicit:
                bucket["kind"] = "mixed"
            else:
                bucket["kind"] = explicit
        role = spec.get("role", "passive")
        if role == "source":
            bucket["sources"].append(instance_id)
            bucket["supply_capacity_a"] += float(spec.get("capacity_a") or 0.0)
            cont = spec.get("continuous_capacity_a")
            if cont is not None:
                prev = bucket["continuous_capacity_a"]
                bucket["continuous_capacity_a"] = float(cont) + (
                    float(prev) if prev is not None else 0.0
                )
                bucket["continuous_capacity_status"] = "declared"
        elif role in {"load", "driver", "controller"}:
            bucket["loads"].append(instance_id)
            bucket["peak_demand_a"] += float(spec.get("current_a") or 0.0)
            if spec.get("inrush_a") is not None:
                bucket["inrush_a"] += float(spec["inrush_a"])
                bucket["inrush_declared"] = True

    power_nets = [
        {endpoint_instance_id(endpoint) for endpoint in net.endpoints}
        for net in get_nets(assembly) if net.kind == "power"
    ]
    converters = get_converters(assembly)
    findings: list[PowerFinding] = []
    for converter in converters:
        source = converter.source_instance
        output = round(converter.output_voltage_v, 3)
        bucket = buckets.get(output)
        if not source or bucket is None or not converter.capacity_a:
            continue
        connected_loads = {
            load for net in power_nets if source in net
            for load in bucket["loads"] if load in net and load != source
        }
        if not connected_loads:
            continue
        demand = sum(float(roles[load].get("current_a") or 0.0) for load in connected_loads)
        bucket["sources"].append(converter.id)
        bucket["supply_capacity_a"] += converter.capacity_a
        if demand > converter.capacity_a + 1e-12:
            findings.append(PowerFinding(
                code="converter_overload",
                passed=False,
                subject=converter.id,
                detail=f"Connected loads draw {demand:.2f} A against {converter.capacity_a:.2f} A capacity",
            ))

    schedule = get_duty_schedule(assembly)
    rms_fraction = _rms_fraction(schedule) if schedule is not None else None

    rails: list[PowerRail] = []
    for voltage, bucket in sorted(buckets.items(), key=lambda item: item[0]):
        rail_id = f"rail_{voltage:g}v" if voltage > 0 else "rail_unspecified"
        peak = float(bucket["peak_demand_a"])
        capacity = float(bucket["supply_capacity_a"])
        cont_cap = bucket["continuous_capacity_a"]
        cont_cap_status: EvidenceStatus = bucket["continuous_capacity_status"]
        if cont_cap is None and capacity > 0:
            # Catalogue PSU often publishes one rating; treat as peak-class only.
            cont_cap_status = "missing"

        if rms_fraction is not None:
            continuous_rms = peak * rms_fraction
            continuous_status: EvidenceStatus = schedule.status  # type: ignore[union-attr]
        else:
            continuous_rms = None
            continuous_status = "missing"

        inrush = float(bucket["inrush_a"]) if bucket["inrush_declared"] else None
        inrush_status: EvidenceStatus = (
            "declared" if bucket["inrush_declared"] else "missing"
        )

        peak_headroom = (
            None if capacity <= 0 else (1.0 - peak / capacity) if capacity else None
        )
        cont_limit = float(cont_cap) if cont_cap is not None else None
        continuous_headroom = None
        if continuous_rms is not None and cont_limit is not None and cont_limit > 0:
            continuous_headroom = 1.0 - continuous_rms / cont_limit

        rail = PowerRail(
            id=rail_id,
            kind=bucket["kind"],
            nominal_voltage_v=float(bucket["voltage_v"]),
            sources=list(bucket["sources"]),
            loads=list(bucket["loads"]),
            peak_demand_a=round(peak, 4),
            supply_capacity_a=round(capacity, 4),
            continuous_capacity_a=(
                round(float(cont_cap), 4) if cont_cap is not None else None
            ),
            continuous_capacity_status=cont_cap_status,
            continuous_rms_a=(
                round(continuous_rms, 4) if continuous_rms is not None else None
            ),
            continuous_rms_status=continuous_status,
            inrush_a=round(inrush, 4) if inrush is not None else None,
            inrush_status=inrush_status,
            peak_headroom=(
                round(peak_headroom, 4) if peak_headroom is not None else None
            ),
            continuous_headroom=(
                round(continuous_headroom, 4)
                if continuous_headroom is not None
                else None
            ),
        )
        rails.append(rail)

        if bucket["loads"] and capacity <= 0:
            findings.append(
                PowerFinding(
                    code="psu_missing",
                    passed=False,
                    subject=rail_id,
                    detail=f"{rail_id}: loads present but no source capacity",
                    recovery_options=[
                        "add a catalogue power_supply/battery_pack on this voltage"
                    ],
                )
            )
        elif peak > capacity + 1e-12:
            findings.append(
                PowerFinding(
                    code="psu_undersized",
                    passed=False,
                    subject=rail_id,
                    detail=(
                        f"{rail_id}: peak demand {peak:.2f} A exceeds supply "
                        f"{capacity:.2f} A"
                    ),
                    recovery_options=[
                        "select a larger PSU/battery from catalogue evidence"
                    ],
                )
            )
        else:
            findings.append(
                PowerFinding(
                    code="peak_budget",
                    passed=True,
                    subject=rail_id,
                    detail=f"{rail_id}: peak {peak:.2f} A of {capacity:.2f} A",
                )
            )

        if continuous_rms is not None:
            if cont_limit is None:
                findings.append(
                    PowerFinding(
                        code="continuous_capacity_missing",
                        passed=not require_continuous_duty,
                        subject=rail_id,
                        detail=(
                            f"{rail_id}: RMS demand {continuous_rms:.2f} A but "
                            "source continuous_capacity_a is missing"
                        ),
                        recovery_options=(
                            [
                                "declare continuous_capacity_a on the PSU/battery "
                                "electrical spec, or set require_continuous_duty=false"
                            ]
                            if require_continuous_duty
                            else []
                        ),
                    )
                )
            elif continuous_rms > cont_limit + 1e-12:
                findings.append(
                    PowerFinding(
                        code="continuous_overload",
                        passed=False,
                        subject=rail_id,
                        detail=(
                            f"{rail_id}: continuous RMS {continuous_rms:.2f} A "
                            f"exceeds continuous capacity {cont_limit:.2f} A "
                            f"(peak {peak:.2f} A still within {capacity:.2f} A)"
                        ),
                        recovery_options=[
                            "reduce duty current_fraction, lengthen idle phases, "
                            "or select a supply with continuous capacity evidence"
                        ],
                    )
                )
            else:
                findings.append(
                    PowerFinding(
                        code="continuous_budget",
                        passed=True,
                        subject=rail_id,
                        detail=(
                            f"{rail_id}: RMS {continuous_rms:.2f} A of "
                            f"{cont_limit:.2f} A continuous"
                        ),
                    )
                )
        else:
            findings.append(
                PowerFinding(
                    code="duty_schedule_missing",
                    passed=not require_continuous_duty,
                    subject=rail_id,
                    detail=(
                        "no duty_schedule; continuous RMS unevaluated"
                        + (
                            " (required)"
                            if require_continuous_duty
                            else " (reported only)"
                        )
                    ),
                    recovery_options=(
                        [
                            "call set_duty_schedule with phase durations and "
                            "current_fraction values"
                        ]
                        if require_continuous_duty
                        else []
                    ),
                )
            )

        if inrush_status == "missing":
            findings.append(
                PowerFinding(
                    code="inrush_missing",
                    passed=not require_inrush,
                    subject=rail_id,
                    detail="inrush_a not declared on loads; peak inrush unevaluated",
                    recovery_options=(
                        ["declare electrical.inrush_a on loads"]
                        if require_inrush
                        else []
                    ),
                )
            )
        elif inrush is not None and capacity > 0 and (peak + inrush) > capacity * 1.5:
            # Soft advisory unless clearly egregious; still a finding.
            findings.append(
                PowerFinding(
                    code="inrush_high",
                    passed=True,
                    subject=rail_id,
                    detail=(
                        f"inrush {inrush:.2f} A declared; ensure soft-start "
                        f"(peak+inrush={peak + inrush:.2f} A vs {capacity:.2f} A)"
                    ),
                )
            )

    # Mixed-voltage power nets without converters.
    converter_pairs = {
        frozenset(
            {round(item.input_voltage_v, 3), round(item.output_voltage_v, 3)}
        )
        for item in converters
        if item.input_voltage_v > 0 and item.output_voltage_v > 0
    }
    voltages_present = {round(rail.nominal_voltage_v, 3) for rail in rails if rail.nominal_voltage_v > 0}
    if len(voltages_present) > 1:
        # Every distinct voltage pair needs a bridging converter, or nets must
        # not cross domains (checked via net endpoint voltages).
        for net in get_nets(assembly):
            if net.kind != "power":
                continue
            net_voltages: set[float] = set()
            for endpoint in net.endpoints:
                instance_id = endpoint_instance_id(endpoint)
                spec = roles.get(instance_id) or {}
                if spec.get("voltage_v"):
                    net_voltages.add(round(float(spec["voltage_v"]), 3))
            if len(net_voltages) > 1:
                bridged = frozenset(net_voltages) in converter_pairs or any(
                    frozenset(net_voltages).issubset(pair) for pair in converter_pairs
                )
                # Also accept converter that maps between the two voltages.
                if len(net_voltages) == 2:
                    bridged = bridged or (frozenset(net_voltages) in converter_pairs)
                if not bridged:
                    findings.append(
                        PowerFinding(
                            code="mixed_voltage_without_converter",
                            passed=False,
                            subject=net.id,
                            detail=(
                                f"net {net.id!r} mixes voltages {sorted(net_voltages)} "
                                "without a declared converter"
                            ),
                            recovery_options=[
                                "add parameter_records converters (or a converter "
                                "part) between those rails, or split the net"
                            ],
                        )
                    )
        # Machine has multiple rails: require at least one converter if any
        # load voltage differs from a source voltage without a same-rail source.
        for rail in rails:
            if rail.loads and not rail.sources and rail.nominal_voltage_v > 0:
                # Fed only via converter?
                fed = any(
                    abs(conv.output_voltage_v - rail.nominal_voltage_v) < 1e-6
                    for conv in converters
                )
                if not fed:
                    findings.append(
                        PowerFinding(
                            code="rail_unpowered",
                            passed=False,
                            subject=rail.id,
                            detail=(
                                f"{rail.id} has loads but no source or converter "
                                "output at this voltage"
                            ),
                            recovery_options=[
                                "add a PSU/battery on this rail or a converter "
                                "feeding it"
                            ],
                        )
                    )

    # Drive continuous vs peak thermal honesty (machine scale pointer).
    drive_rows: list[dict[str, Any]] = []
    for drive in get_drives(assembly):
        peak_ok = drive.rated_torque_nm is not None and drive.rated_torque_nm > 0
        cont_missing = (
            drive.continuous_torque_status == "missing"
            or drive.continuous_torque_nm is None
        )
        drive_rows.append(
            {
                "joint": drive.joint,
                "peak_torque_nm": getattr(drive, "peak_torque_nm", None)
                or drive.rated_torque_nm,
                "rated_torque_nm": drive.rated_torque_nm,
                "continuous_torque_nm": drive.continuous_torque_nm,
                "continuous_torque_status": drive.continuous_torque_status,
            }
        )
        if peak_ok and cont_missing and require_continuous_duty:
            findings.append(
                PowerFinding(
                    code="drive_continuous_missing",
                    passed=False,
                    subject=drive.joint,
                    detail=(
                        f"drive {drive.joint!r}: peak/rated present but "
                        "continuous_torque_status=missing under duty contract"
                    ),
                    recovery_options=[
                        "supply manufacturer continuous_torque_nm or relax "
                        "require_continuous_duty"
                    ],
                )
            )

    failing = [item for item in findings if not item.passed]
    report = PowerArchitectureReport(
        assembly_id=getattr(assembly, "id", "") or "",
        passed=not failing,
        applicable=True,
        rails=rails,
        converters=converters,
        duty_schedule=schedule,
        drive_continuous=drive_rows,
        findings=findings,
        causes=[f"{item.code}:{item.subject or 'power'}" for item in failing],
        recovery_options=list(
            dict.fromkeys(opt for item in failing for opt in item.recovery_options)
        ),
    )
    hashed = report.as_dict()
    report.artifact_sha256 = hashed["artifact_sha256"]
    assembly.parameter_records["power_architecture"] = {
        "artifact_sha256": report.artifact_sha256,
        "passed": report.passed,
        "causes": report.causes,
        "rail_count": len(rails),
    }
    return report


__all__ = [
    "ConverterRecord",
    "DutyPhase",
    "DutySchedule",
    "PowerArchitectureReport",
    "PowerFinding",
    "PowerRail",
    "evaluate_power_architecture",
    "get_converters",
    "get_duty_schedule",
    "set_converters",
    "set_duty_schedule",
]
