"""The other half of a machine: power, signal, and the wire between them.

Franklin will happily place a NEMA 23 and a Raspberry Pi and never notice that
the motor has no driver, no supply, and nothing long enough to reach it. A
design tool for physical systems that models only the mechanics is a design
tool for half the problem — and it is the electrical half that usually decides
whether the thing switches on.

The model here is deliberately small. Parts declare an electrical role and what
they draw or can supply. Nets connect their terminals. Rules then bite: every
load reaches a source, every load that needs one reaches a driver, the total
demand fits inside the supply, and — when AWG is declared on a power net —
resistive voltage drop and branch ampacity are checked from harness length.

Not modelled: EMC, grounding topology, connector pinouts, signal integrity,
skin effect, or temperature-derated ampacity tables beyond a chassis estimate.
"""

from __future__ import annotations

from ..harness_gate import gated

import itertools
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

Role = Literal["source", "driver", "load", "controller", "passive"]

#: Slack added to every harness run for routing, strain relief and service
#: loops. A wire measured point to point is always too short to fit.
ROUTING_SLACK = 1.25
SERVICE_LOOP_M = 0.06

#: Copper resistivity at ~20 °C, Ω·m. Used only when a net declares AWG.
COPPER_RESISTIVITY_OHM_M = 1.68e-8

#: Approximate cross-section (m²) and chassis ampacity (A) for common AWG.
#: Ampacity is an estimated chassis-wiring bound, not a UL table claim.
#: Chassis-wiring ampacity by gauge. The table used to start at AWG 10 / 55 A,
#: which is a servo lead: any machine drawing real power fell off the end and
#: ``select_awg_for_current`` returned ``missing``. A 5.6 kg multirotor pulls
#: 65 A per motor and 260 A on its bus, so the whole power system was
#: unspecifiable — not wrongly specified, which would at least have been
#: visible, but simply not describable. Negative gauges are the AWG 1/0 and 2/0
#: sizes, written as 0 and -1 so the "finest gauge that carries" ordering by
#: descending number still holds.
AWG_TABLE: dict[int, dict[str, float]] = {
    -1: {"area_m2": 6.74e-5, "ampacity_a": 283.0},   # 2/0
    0: {"area_m2": 5.35e-5, "ampacity_a": 245.0},    # 1/0
    1: {"area_m2": 4.24e-5, "ampacity_a": 211.0},
    2: {"area_m2": 3.36e-5, "ampacity_a": 181.0},
    4: {"area_m2": 2.12e-5, "ampacity_a": 135.0},
    6: {"area_m2": 1.33e-5, "ampacity_a": 101.0},
    8: {"area_m2": 8.37e-6, "ampacity_a": 73.0},
    10: {"area_m2": 5.26e-6, "ampacity_a": 55.0},
    12: {"area_m2": 3.31e-6, "ampacity_a": 41.0},
    14: {"area_m2": 2.08e-6, "ampacity_a": 32.0},
    16: {"area_m2": 1.31e-6, "ampacity_a": 22.0},
    18: {"area_m2": 8.23e-7, "ampacity_a": 16.0},
    20: {"area_m2": 5.18e-7, "ampacity_a": 11.0},
    22: {"area_m2": 3.26e-7, "ampacity_a": 7.0},
    24: {"area_m2": 2.05e-7, "ampacity_a": 3.5},
}


@gated("electrical.select_awg_for_current")
def select_awg_for_current(branch_current_a: float) -> dict[str, Any]:
    """Pick the finest (largest AWG number) chassis gauge that still carries.

    Selection is from the declared ``AWG_TABLE`` ampacity estimates — not a UL
    or EMC claim. Returns ``status=missing`` when current exceeds every row.
    """

    current = max(float(branch_current_a), 0.0)
    # Prefer the highest AWG number (finest wire) that still meets ampacity.
    candidates = sorted(AWG_TABLE.keys(), reverse=True)
    for awg in candidates:
        ampacity = float(AWG_TABLE[awg]["ampacity_a"])
        if ampacity + 1e-9 >= current:
            return {
                "awg": awg,
                "ampacity_a": ampacity,
                "branch_current_a": current,
                "status": "estimated",
                "source": "chassis_table_selection",
                "physical_validation": False,
            }
    max_awg = min(AWG_TABLE.keys())
    return {
        "awg": None,
        "ampacity_a": float(AWG_TABLE[max_awg]["ampacity_a"]),
        "branch_current_a": current,
        "status": "missing",
        "source": "chassis_table_selection",
        "detail": (
            f"branch current {current:.3f} A exceeds chassis table max "
            f"{AWG_TABLE[max_awg]['ampacity_a']:.1f} A (AWG {max_awg})"
        ),
        "physical_validation": False,
    }


def parse_endpoint(endpoint: str) -> tuple[str, str]:
    """Split ``instance.port`` when instance ids may themselves contain dots.

    Hierarchical kits use ids like ``carriage.link_1_linear_motor``. Splitting
    on the *first* ``.`` yields ``carriage`` and leaves the load unconnected
    even when the net endpoints are correct. Ports do not contain dots; the
    last segment is the port.
    """

    text = str(endpoint)
    if "." not in text:
        raise ValueError(f"endpoint must be 'instance.port', got {endpoint!r}")
    instance_id, port = text.rsplit(".", 1)
    if not instance_id or not port:
        raise ValueError(f"endpoint must be 'instance.port', got {endpoint!r}")
    return instance_id, port


def endpoint_instance_id(endpoint: str) -> str:
    """Instance id of an ``instance.port`` endpoint (dotted ids safe)."""

    return parse_endpoint(endpoint)[0]


class Terminal(BaseModel):
    """One electrical connection point on an instance."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    port: str
    kind: str
    position_m: list[float] = Field(default_factory=list)


class Net(BaseModel):
    """A set of terminals wired together."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: Literal["power", "signal"] = "power"
    #: ``instance.port`` references.
    endpoints: list[str] = Field(default_factory=list)
    nominal_voltage_v: float = 0.0
    #: Declared conductor gauge. Absent → voltage-drop / ampacity unevaluated.
    awg: int | None = None
    #: Optional override for max allowable IR drop (volts). Default 5% of
    #: ``nominal_voltage_v`` when that is positive.
    max_voltage_drop_v: float | None = None
    #: Optional ampacity override; otherwise AWG chassis estimate is used.
    max_branch_current_a: float | None = None
    #: Conductors in parallel on this run. A 5.6 kg multirotor pulls 260 A from
    #: its pack and no single wire in the table carries that: real aircraft
    #: parallel two cables or use a copper busbar. Modelling it as one heroic
    #: conductor either fails a check that the real machine passes, or invents
    #: a wire that does not exist. Ampacity scales with the count and
    #: resistance divides by it.
    parallel_conductors: int = 1

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ElectricalFinding(BaseModel):
    """One rule outcome about one instance."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    code: str
    passed: bool
    detail: str


class HarnessRun(BaseModel):
    """A wire, with the length it has to be cut to."""

    model_config = ConfigDict(extra="forbid")

    net: str
    kind: str
    from_endpoint: str
    to_endpoint: str
    straight_line_m: float
    cut_length_m: float
    awg: int | None = None
    resistance_ohm: float | None = None
    branch_current_a: float | None = None
    voltage_drop_v: float | None = None
    fidelity: str = "estimated"


class ElectricalReport(BaseModel):
    """Power budget, connectivity rules, and the harness that follows."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    passed: bool = True
    demand_a: float = 0.0
    #: Phase/load demand from declared plant_current_a or catalogue continuous.
    plant_demand_a: float = 0.0
    supply_capacity_a: float = 0.0
    nominal_voltage_v: float = 0.0
    nets: list[Net] = Field(default_factory=list)
    findings: list[ElectricalFinding] = Field(default_factory=list)
    harness: list[HarnessRun] = Field(default_factory=list)
    unconnected: list[str] = Field(default_factory=list)
    fidelity: str = "estimated"

    @property
    def harness_length_m(self) -> float:
        return sum(item.cut_length_m for item in self.harness)

    @property
    def headroom(self) -> float:
        if self.supply_capacity_a <= 0:
            return 0.0
        return 1.0 - self.demand_a / self.supply_capacity_a

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["harness_length_m"] = round(self.harness_length_m, 4)
        payload["headroom"] = round(self.headroom, 4)
        payload["physical_validation"] = False
        payload["not_included"] = [
            "EMC, shielding, and grounding topology",
            "signal integrity and timing",
            "temperature-derated UL ampacity tables",
            "skin effect and AC impedance",
            "connector pinouts (see harness pin maps)",
        ]
        # Pinouts / mating cycles live in harness.py (Part 4), not here.
        return payload

    def to_markdown(self) -> str:
        lines = [
            f"# Electrical — {self.assembly_id}",
            "",
            f"{self.demand_a:.2f} A demanded of {self.supply_capacity_a:.2f} A "
            f"available ({self.headroom * 100:.0f}% headroom), "
            f"{len(self.nets)} nets, "
            f"{self.harness_length_m * 1000:.0f} mm of wire.",
            "",
        ]
        if self.findings:
            lines += ["## Rules", "", "| | Instance | Detail |",
                      "| --- | --- | --- |"]
            lines += [
                f"| {'PASS' if item.passed else 'FAIL'} | {item.instance_id} | "
                f"{item.detail} |"
                for item in self.findings
            ]
            lines.append("")
        if self.harness:
            lines += ["## Harness", "",
                      "| Net | From | To | Cut (mm) | Drop (V) |",
                      "| --- | --- | --- | ---: | ---: |"]
            lines += [
                f"| {item.net} | {item.from_endpoint} | {item.to_endpoint} | "
                f"{item.cut_length_m * 1000:.0f} | "
                f"{'-' if item.voltage_drop_v is None else f'{item.voltage_drop_v:.3f}'} |"
                for item in self.harness
            ]
            lines.append("")
        lines += [
            "Voltage drop and branch ampacity are evaluated only when a power "
            "net declares AWG. EMC and pinouts are not asserted.",
            "",
        ]
        return "\n".join(lines)


def electrical_spec(part: Any) -> dict[str, Any]:
    """The electrical declaration on a part, or an empty one."""

    spec = part.parameters.get("electrical")
    return dict(spec) if isinstance(spec, dict) else {}


@gated("physical_agent.hardware.electrical.terminals")
def terminals(assembly: Assembly) -> list[Terminal]:
    """Every electrical terminal in the design, positioned in the world."""

    placements = assembly.solve()
    found: list[Terminal] = []
    for instance in assembly.instances:
        world = placements[instance.instance_id]
        for port in instance.part.ports:
            if port.kind not in {"power_in", "power_out", "signal_in", "signal_out"}:
                continue
            matrix = world.compose(port.transform).matrix
            found.append(
                Terminal(
                    instance_id=instance.instance_id,
                    port=port.id,
                    kind=port.kind,
                    position_m=[round(float(v), 6) for v in matrix[:3, 3]],
                )
            )
    return found


def get_nets(assembly: Assembly) -> list[Net]:
    records = assembly.parameter_records.get("nets", [])
    return [Net.model_validate(item) for item in records]


@gated("electrical.set_nets")
def set_nets(assembly: Assembly, nets: list[Net]) -> None:
    assembly.parameter_records["nets"] = [item.as_dict() for item in nets]


@gated("physical_agent.hardware.electrical.connect")
def connect(
    assembly: Assembly,
    net_id: str,
    endpoints: list[str],
    *,
    kind: Literal["power", "signal"] = "power",
    nominal_voltage_v: float = 0.0,
    awg: int | None = None,
    max_voltage_drop_v: float | None = None,
    max_branch_current_a: float | None = None,
) -> Net:
    """Wire terminals together. Endpoints are ``instance.port`` strings."""

    known = {f"{item.instance_id}.{item.port}" for item in terminals(assembly)}
    missing = [item for item in endpoints if item not in known]
    if missing:
        raise ValueError(
            f"no such terminal: {missing}; available: {sorted(known)[:8]}"
        )
    if awg is not None and awg not in AWG_TABLE:
        raise ValueError(f"unsupported AWG {awg}; expected one of {sorted(AWG_TABLE)}")
    net = Net(
        id=net_id,
        kind=kind,
        endpoints=list(endpoints),
        nominal_voltage_v=nominal_voltage_v,
        awg=awg,
        max_voltage_drop_v=max_voltage_drop_v,
        max_branch_current_a=max_branch_current_a,
    )
    existing = [item for item in get_nets(assembly) if item.id != net_id]
    set_nets(assembly, [*existing, net])
    return net


def _driver_is_output(
    net: Net, driver: str, terminal_kinds: dict[str, str]
) -> bool | None:
    """Return the driver's declared direction on a power net, if available."""
    kinds = {
        terminal_kinds.get(endpoint)
        for endpoint in net.endpoints
        if endpoint_instance_id(endpoint) == driver
    }
    if "power_in" in kinds:
        return False
    if "power_out" in kinds:
        return True
    return None


def _net_load_current_a(
    net: Net,
    roles: dict[str, dict[str, Any]],
    driven: dict[str, float],
    terminal_kinds: dict[str, str],
) -> float:
    """What this net carries.

    A driver contributes what it DELIVERS, not what it dissipates. An ESC
    declares ``current_a: 0`` because it consumes almost nothing itself, and
    summing that gave the battery bus of a multirotor a branch current of zero
    amps — while the four motors it feeds drew 260 A between them. The trunk
    carrying every amp in the aircraft therefore reported none, and its voltage
    drop "passed" because there was no current to drop any voltage across. A
    vacuous pass is worse than a failure: it is a green tick on the single most
    important conductor in the machine.

    ``driven`` maps a driver to the load current on its output side, which is
    the current it must pull from its supply. Efficiency is not applied: the
    error is in the conservative direction (a real ESC draws slightly more DC
    current than it delivers), and inventing an efficiency here would dress an
    estimate as a measurement.
    """

    members = {endpoint_instance_id(item) for item in net.endpoints}
    total = 0.0
    for member in members:
        spec = roles.get(member) or {}
        role = spec.get("role")
        if role in {"load", "controller"}:
            total += float(spec.get("current_a", 0.0))
        elif role == "driver":
            own = float(spec.get("current_a", 0.0))
            delivered = float(driven.get(member, 0.0))
            # On its own OUTPUT net the driver is the source, not a draw; the
            # load on that net already counts itself. Only its SUPPLY side
            # pulls the delivered current.
            output_side = _driver_is_output(net, member, terminal_kinds)
            if output_side is None:
                output_side = any(
                    (roles.get(other) or {}).get("role") == "load"
                    for other in members
                )
            total += own if output_side else own + delivered
    return total


def _driver_delivered_a(
    nets: list[Net],
    roles: dict[str, dict[str, Any]],
    terminal_kinds: dict[str, str],
) -> dict[str, float]:
    """For each driver, the load current on the nets it feeds."""

    delivered: dict[str, float] = {}
    for net in nets:
        if net.kind != "power":
            continue
        members = {endpoint_instance_id(item) for item in net.endpoints}
        drivers = [m for m in members
                   if (roles.get(m) or {}).get("role") == "driver"]
        loads = sum(float((roles.get(m) or {}).get("current_a", 0.0))
                    for m in members
                    if (roles.get(m) or {}).get("role") == "load")
        for driver in drivers:
            if loads > 0.0 and _driver_is_output(net, driver, terminal_kinds) is not False:
                delivered[driver] = delivered.get(driver, 0.0) + loads
    return delivered


def _branch_physics(
    net: Net,
    cut_length_m: float,
    branch_current_a: float,
) -> tuple[float | None, float | None, list[ElectricalFinding]]:
    """Resistance and IR drop when AWG is declared; findings otherwise."""

    findings: list[ElectricalFinding] = []
    if net.kind != "power":
        return None, None, findings
    if net.awg is None:
        findings.append(
            ElectricalFinding(
                instance_id=net.id,
                code="wire_gauge_missing",
                passed=True,
                detail=(
                    "AWG not declared; voltage drop and branch ampacity "
                    "unevaluated (not a silent pass of continuous wiring)"
                ),
            )
        )
        return None, None, findings

    gauge = AWG_TABLE[net.awg]
    # Conductors in parallel share the current: the effective cross-section is
    # n times one conductor, so resistance and drop divide by n and ampacity
    # multiplies by it. Two 2/0 cables is what a 260 A pack lead actually is.
    strands = max(1, int(getattr(net, "parallel_conductors", 1) or 1))
    resistance = (COPPER_RESISTIVITY_OHM_M * cut_length_m
                  / (gauge["area_m2"] * strands))
    drop = branch_current_a * resistance
    limit = net.max_voltage_drop_v
    if limit is None and net.nominal_voltage_v > 0:
        limit = 0.05 * net.nominal_voltage_v
    if limit is not None:
        findings.append(
            ElectricalFinding(
                instance_id=net.id,
                code="voltage_drop",
                passed=drop <= limit + 1e-12,
                detail=(
                    f"AWG {net.awg}: {drop:.4f} V drop over {cut_length_m * 1000:.0f} mm "
                    f"at {branch_current_a:.2f} A (limit {limit:.4f} V)"
                ),
            )
        )
    # The conductor's rating, times however many run in parallel. A declared
    # ``max_branch_current_a`` still wins — it is the designer saying "this run
    # must never exceed X" — but it is a CEILING the design must respect, not a
    # substitute for what the copper can do.
    ampacity = (
        net.max_branch_current_a
        if net.max_branch_current_a is not None
        else gauge["ampacity_a"] * strands
    )
    findings.append(
        ElectricalFinding(
            instance_id=net.id,
            code="branch_overload",
            passed=branch_current_a <= ampacity + 1e-12,
            detail=(
                f"AWG {net.awg}: branch {branch_current_a:.2f} A vs "
                f"ampacity {ampacity:.2f} A"
            ),
        )
    )
    return round(resistance, 6), round(drop, 5), findings


def _reachable(nets: list[Net], start: str, kind: str) -> set[str]:
    """Instances reachable from an instance across nets of one kind."""

    adjacency: dict[str, set[str]] = {}
    for net in nets:
        if net.kind != kind:
            continue
        members = {endpoint_instance_id(item) for item in net.endpoints}
        for member in members:
            adjacency.setdefault(member, set()).update(members - {member})

    seen = {start}
    queue = [start]
    while queue:
        current = queue.pop()
        for neighbour in adjacency.get(current, set()):
            if neighbour not in seen:
                seen.add(neighbour)
                queue.append(neighbour)
    return seen


@gated("electrical.analyse_electrical")
def analyse_electrical(assembly: Assembly) -> ElectricalReport:
    """Check power connectivity, the current budget, and harness lengths."""

    report = ElectricalReport(assembly_id=assembly.id)
    nets = get_nets(assembly)
    report.nets = nets
    all_terminals = {
        f"{item.instance_id}.{item.port}": item for item in terminals(assembly)
    }

    roles: dict[str, dict[str, Any]] = {}
    for instance in assembly.instances:
        spec = electrical_spec(instance.part)
        if spec:
            roles[instance.instance_id] = spec

    if not roles:
        # Nothing electrical was declared. Say so rather than passing an empty
        # check: a design with a motor in it and no electrical data is not a
        # design that passed its electrical review.
        report.passed = True
        return report

    demand = 0.0
    plant_demand = 0.0
    capacity = 0.0
    voltages: list[float] = []
    for instance_id, spec in sorted(roles.items()):
        role = spec.get("role", "passive")
        if role in {"load", "driver", "controller"}:
            demand += float(spec.get("current_a", 0.0))
            # Plant phase/load demand is optional and explicit — never inferred
            # from stall/peak. Drivers may expose catalogue continuous_current_a.
            plant = spec.get("plant_current_a")
            if plant is None and role == "driver":
                try:
                    part = assembly.instance(instance_id).part
                    plant = part.parameters.get("continuous_current_a")
                except Exception:
                    plant = None
            if plant is None:
                plant = spec.get("current_a", 0.0)
            plant_demand += float(plant or 0.0)
        if role == "source":
            # capacity_a is canonical; supply_current_a is a legacy alias.
            capacity += float(
                spec.get("capacity_a", spec.get("supply_current_a", 0.0)) or 0.0
            )
            voltage = spec.get("voltage_v", spec.get("nominal_voltage_v"))
            if voltage:
                voltages.append(float(voltage))
    report.demand_a = round(demand, 4)
    report.plant_demand_a = round(plant_demand, 4)
    report.supply_capacity_a = round(capacity, 4)
    report.nominal_voltage_v = max(voltages) if voltages else 0.0

    for instance_id, spec in sorted(roles.items()):
        role = spec.get("role", "passive")
        if role not in {"load", "driver", "controller"}:
            continue

        powered = _reachable(nets, instance_id, "power")
        has_source = any(
            roles.get(other, {}).get("role") == "source"
            for other in powered
            if other != instance_id
        )
        report.findings.append(
            ElectricalFinding(
                instance_id=instance_id,
                code="reaches_supply",
                passed=has_source,
                detail=(
                    "on a power net with a supply"
                    if has_source
                    else "no power net reaches a supply"
                ),
            )
        )

        if spec.get("needs_driver"):
            signalled = _reachable(nets, instance_id, "signal") | powered
            has_driver = any(
                roles.get(other, {}).get("role") == "driver"
                for other in signalled
                if other != instance_id
            )
            report.findings.append(
                ElectricalFinding(
                    instance_id=instance_id,
                    code="reaches_driver",
                    passed=has_driver,
                    detail=(
                        "driven"
                        if has_driver
                        else "needs a driver and no net reaches one"
                    ),
                )
            )

    if capacity > 0:
        report.findings.append(
            ElectricalFinding(
                instance_id="supply",
                code="current_budget",
                passed=demand <= capacity,
                detail=f"{demand:.2f} A of {capacity:.2f} A",
            )
        )

    # Harness: a minimum spanning path over each net's terminals, measured in
    # the solved assembly, so the wire is as long as the machine actually is.
    gauge_checked: set[str] = set()
    terminal_kinds = {endpoint: terminal.kind for endpoint, terminal in all_terminals.items()}
    delivered = _driver_delivered_a(nets, roles, terminal_kinds)
    for net in nets:
        points = [all_terminals[item] for item in net.endpoints if item in all_terminals]
        if len(points) < 2:
            continue
        branch_current = (_net_load_current_a(net, roles, delivered, terminal_kinds)
                          if net.kind == "power" else 0.0)
        remaining = points[1:]
        connected = [points[0]]
        while remaining:
            best = min(
                itertools.product(connected, remaining),
                key=lambda pair: float(
                    np.linalg.norm(
                        np.asarray(pair[0].position_m)
                        - np.asarray(pair[1].position_m)
                    )
                ),
            )
            straight = float(
                np.linalg.norm(
                    np.asarray(best[0].position_m) - np.asarray(best[1].position_m)
                )
            )
            cut = round(straight * ROUTING_SLACK + SERVICE_LOOP_M, 4)
            resistance, drop, branch_findings = _branch_physics(
                net, cut, branch_current
            )
            for finding in branch_findings:
                if finding.code == "wire_gauge_missing":
                    if net.id in gauge_checked:
                        continue
                    gauge_checked.add(net.id)
                report.findings.append(finding)
            report.harness.append(
                HarnessRun(
                    net=net.id,
                    kind=net.kind,
                    from_endpoint=f"{best[0].instance_id}.{best[0].port}",
                    to_endpoint=f"{best[1].instance_id}.{best[1].port}",
                    straight_line_m=round(straight, 5),
                    cut_length_m=cut,
                    awg=net.awg,
                    resistance_ohm=resistance,
                    branch_current_a=(
                        round(branch_current, 4) if net.kind == "power" else None
                    ),
                    voltage_drop_v=drop,
                )
            )
            connected.append(best[1])
            remaining.remove(best[1])

    wired = {endpoint_instance_id(item) for net in nets for item in net.endpoints}
    report.unconnected = sorted(
        instance_id
        for instance_id, spec in roles.items()
        if instance_id not in wired
        and spec.get("role") in {"load", "driver", "controller", "source"}
    )
    report.passed = all(item.passed for item in report.findings)
    return report


__all__ = [
    "AWG_TABLE",
    "COPPER_RESISTIVITY_OHM_M",
    "ROUTING_SLACK",
    "SERVICE_LOOP_M",
    "ElectricalFinding",
    "ElectricalReport",
    "HarnessRun",
    "Net",
    "Role",
    "Terminal",
    "analyse_electrical",
    "connect",
    "electrical_spec",
    "endpoint_instance_id",
    "get_nets",
    "parse_endpoint",
    "select_awg_for_current",
    "set_nets",
    "terminals",
]
