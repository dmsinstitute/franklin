"""Board-level physical checks for the nets a design already declares.

:mod:`electrical` models the machine's wiring: nets, terminals, harness runs,
conductor gauge, voltage drop. It stops at the connector. Everything on the
*other* side of that connector — the copper on a board — had no representation
at all, so a design could specify a 40 A motor bus and a board that physically
cannot carry it, and nothing in Franklin would notice.

This is a board-level physical screen, deliberately not a PCB CAD tool. It does
not place components, route traces, or produce Gerbers. It answers the handful
of questions that decide whether a board is *possible*, all of which are
arithmetic on published tables:

**Trace width against current.** IPC-2221 external and internal curves. A
0.5 mm trace does not carry 10 A no matter how short it is.

**Copper temperature rise.** The same relation read the other way: given a
width, how hot does the trace get at the current the net actually draws.

**Voltage drop across the board.** Copper resistivity, temperature-corrected.
A board drop is in series with the harness drop that :mod:`electrical` already
computes, and the sum is what the load sees.

**Conductor spacing.** IPC-2221 B1 for the working voltage, which is the board
rule. A design that says it carries mains gets IEC 60664-1 creepage instead —
several times stricter, and applying it by default fails every logic trace.

**Annular ring and drill.** The via and pad geometry a fabricator will quote
against, and the aspect ratio beyond which plating becomes unreliable.

Everything is stated as a typed finding with measured, required and residual,
so a board that fails says by how much. Fidelity is ``estimated`` throughout:
these are the published curves, not a thermal or field solution, and they
assume a bare board in still air.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly

#: Copper resistivity at 20 C, ohm-metre.
COPPER_RHO_20C = 1.68e-8

#: Temperature coefficient of copper resistance, per kelvin.
COPPER_ALPHA = 0.00393

#: One ounce of copper per square foot, in metres of thickness.
OZ_TO_M = 34.79e-6

#: IPC-2221 constants: k, then the exponents on temperature rise and area.
#: External traces run cooler than internal ones because they can convect.
IPC_K = {"external": 0.048, "internal": 0.024}
IPC_TEMP_EXP = 0.44
IPC_AREA_EXP = 0.725

#: IPC-2221 B1 conductor spacing for external, uncoated conductors at sea
#: level, in millimetres by peak working voltage. Interpolated between rows.
#:
#: This is the board table, not IEC 60664-1. Using the mains creepage table
#: here demanded 0.6 mm between two 5 V logic traces, which fails every digital
#: board ever fabricated: those tables start at 50 V and clamping below that
#: applies a mains-insulation rule to signal routing. IEC 60664 is the right
#: reference when a board carries mains — that is a separate question from
#: whether the copper is spaced legally for its own working voltage.
SPACING_MM: tuple[tuple[float, float], ...] = (
    (15.0, 0.1),
    (30.0, 0.1),
    (50.0, 0.6),
    (100.0, 0.6),
    (150.0, 0.6),
    (170.0, 1.25),
    (250.0, 1.25),
    (300.0, 1.25),
    (500.0, 2.5),
)

#: Kept for a board that carries mains: IEC 60664-1 pollution degree 2,
#: material group IIIa creepage. Not applied automatically — a design has to
#: say it needs mains insulation, because the rule is far stricter and
#: applying it everywhere makes every logic trace fail.
IEC_CREEPAGE_MM: tuple[tuple[float, float], ...] = (
    (50.0, 0.6),
    (100.0, 0.71),
    (150.0, 0.8),
    (200.0, 1.0),
    (250.0, 1.25),
    (300.0, 1.6),
    (400.0, 2.0),
    (500.0, 2.5),
    (600.0, 3.2),
    (800.0, 4.0),
    (1000.0, 5.0),
)

#: Beyond this hole-depth to hole-diameter ratio, plating a via reliably stops
#: being routine and becomes a conversation with the fabricator.
MAX_ASPECT_RATIO = 8.0

#: Minimum annular ring for a fabricated board, metres. IPC class 2.
MIN_ANNULAR_RING_M = 0.05e-3


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _interpolate(table: tuple[tuple[float, float], ...], voltage: float) -> float:
    """Linear interpolation into a spacing table, clamped at the ends."""

    if voltage <= table[0][0]:
        return table[0][1]
    if voltage >= table[-1][0]:
        return table[-1][1]
    for (low_v, low_mm), (high_v, high_mm) in zip(table, table[1:], strict=False):
        if low_v <= voltage <= high_v:
            span = high_v - low_v
            fraction = (voltage - low_v) / span if span else 0.0
            return low_mm + fraction * (high_mm - low_mm)
    return table[-1][1]


def ipc_trace_width_m(
    current_a: float,
    temperature_rise_k: float,
    copper_oz: float,
    layer: Literal["external", "internal"] = "external",
) -> float:
    """Minimum trace width for a current, per IPC-2221.

    ``I = k * dT^0.44 * A^0.725`` with area in square mils, inverted for area
    and converted back to a width at the given copper weight.
    """

    if current_a <= 0:
        return 0.0
    if temperature_rise_k <= 0 or copper_oz <= 0:
        raise ValueError("temperature rise and copper weight must be positive")
    k = IPC_K[layer]
    area_mil2 = (current_a / (k * temperature_rise_k**IPC_TEMP_EXP)) ** (
        1.0 / IPC_AREA_EXP
    )
    # 1 mil = 25.4 um; area in mil^2 -> m^2, then width = area / thickness.
    area_m2 = area_mil2 * (25.4e-6**2)
    thickness_m = copper_oz * OZ_TO_M
    return area_m2 / thickness_m


def ipc_temperature_rise_k(
    current_a: float,
    width_m: float,
    copper_oz: float,
    layer: Literal["external", "internal"] = "external",
) -> float:
    """How hot a trace of this width runs at this current."""

    if current_a <= 0 or width_m <= 0:
        return 0.0
    thickness_m = copper_oz * OZ_TO_M
    area_mil2 = (width_m * thickness_m) / (25.4e-6**2)
    k = IPC_K[layer]
    return (current_a / (k * area_mil2**IPC_AREA_EXP)) ** (1.0 / IPC_TEMP_EXP)


def trace_resistance_ohm(
    length_m: float, width_m: float, copper_oz: float, temperature_c: float = 20.0
) -> float:
    """Resistance of a trace, corrected for temperature."""

    if width_m <= 0 or copper_oz <= 0:
        return math.inf
    thickness_m = copper_oz * OZ_TO_M
    rho = COPPER_RHO_20C * (1.0 + COPPER_ALPHA * (temperature_c - 20.0))
    return rho * length_m / (width_m * thickness_m)


class Trace(BaseModel):
    """One board conductor carrying one net."""

    model_config = ConfigDict(extra="forbid")

    id: str
    #: The net in :mod:`electrical` this trace carries, when it maps to one.
    net_id: str = ""
    current_a: float
    width_m: float
    length_m: float
    copper_oz: float = 1.0
    layer: Literal["external", "internal"] = "external"
    working_voltage_v: float = 0.0
    #: Distance to the nearest other conductor, metres. Absent → spacing
    #: unevaluated rather than assumed adequate.
    spacing_m: float | None = None

    @model_validator(mode="after")
    def _valid(self) -> Trace:
        if self.current_a < 0 or self.width_m <= 0 or self.length_m <= 0:
            raise ValueError(f"{self.id}: current, width and length must be positive")
        if self.copper_oz <= 0:
            raise ValueError(f"{self.id}: copper weight must be positive")
        return self


class Via(BaseModel):
    """One plated hole."""

    model_config = ConfigDict(extra="forbid")

    id: str
    drill_m: float
    pad_m: float
    board_thickness_m: float
    current_a: float = 0.0

    @model_validator(mode="after")
    def _valid(self) -> Via:
        if self.drill_m <= 0 or self.pad_m <= 0:
            raise ValueError(f"{self.id}: drill and pad must be positive")
        if self.pad_m <= self.drill_m:
            raise ValueError(
                f"{self.id}: pad {self.pad_m * 1000:.3f} mm is not larger than "
                f"drill {self.drill_m * 1000:.3f} mm, so there is no annular ring"
            )
        return self

    @property
    def annular_ring_m(self) -> float:
        return (self.pad_m - self.drill_m) / 2.0

    @property
    def aspect_ratio(self) -> float:
        return self.board_thickness_m / self.drill_m if self.drill_m else math.inf


class BoardFinding(BaseModel):
    """One rule, and whether the board passed it."""

    model_config = ConfigDict(extra="forbid")

    code: str
    subject: str
    passed: bool
    measured: float | None = None
    required: float | None = None
    unit: str = ""
    detail: str = ""
    recovery: list[str] = Field(default_factory=list)

    @property
    def residual(self) -> float | None:
        if self.measured is None or self.required is None:
            return None
        return self.measured - self.required

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["residual"] = self.residual
        return payload


class BoardReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    board_id: str = ""
    passed: bool = True
    findings: list[BoardFinding] = Field(default_factory=list)
    max_temperature_rise_k: float = 0.0
    total_drop_v: float = 0.0
    physical_validation: bool = False
    fidelity: str = "estimated_ipc2221_and_iec60664_tables"

    @property
    def failures(self) -> list[BoardFinding]:
        return [item for item in self.findings if not item.passed]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["findings"] = [item.as_dict() for item in self.findings]
        payload["failure_count"] = len(self.failures)
        payload["not_included"] = [
            "placement, routing, Gerbers, and stackup: this is not PCB CAD",
            "thermal coupling between traces, and any airflow",
            "EMC, return paths, impedance control, and crosstalk",
            "assembly: paste, reflow, and whether a part can be placed",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def _finding(
    code: str,
    subject: str,
    passed: bool,
    *,
    measured: float | None = None,
    required: float | None = None,
    unit: str = "",
    detail: str = "",
    recovery: list[str] | None = None,
) -> BoardFinding:
    return BoardFinding(
        code=code,
        subject=subject,
        passed=passed,
        measured=measured,
        required=required,
        unit=unit,
        detail=detail,
        recovery=list(recovery or []),
    )


@gated("pcb.check_board")
def check_board(
    traces: list[Trace],
    vias: list[Via] | None = None,
    *,
    board_id: str = "board",
    max_temperature_rise_k: float = 20.0,
    max_drop_fraction: float = 0.03,
    ambient_c: float = 25.0,
    mains: bool = False,
) -> BoardReport:
    """Screen a board's copper against the published tables.

    ``mains=True`` swaps conductor spacing for IEC 60664-1 creepage. Say so
    explicitly: the mains rule is several times stricter, and applying it to a
    logic board fails every trace on it.
    """

    report = BoardReport(board_id=board_id)
    findings: list[BoardFinding] = []
    hottest = 0.0
    total_drop = 0.0

    for trace in traces:
        rise = ipc_temperature_rise_k(
            trace.current_a, trace.width_m, trace.copper_oz, trace.layer
        )
        needed = ipc_trace_width_m(
            trace.current_a, max_temperature_rise_k, trace.copper_oz, trace.layer
        )
        hottest = max(hottest, rise)
        findings.append(
            _finding(
                "trace_temperature_rise",
                trace.id,
                rise <= max_temperature_rise_k,
                measured=rise,
                required=max_temperature_rise_k,
                unit="K",
                detail=(
                    f"{trace.current_a:.2f} A in a "
                    f"{trace.width_m * 1000:.2f} mm {trace.layer} trace at "
                    f"{trace.copper_oz:.0f} oz runs {rise:.1f} K hot"
                ),
                recovery=[
                    f"widen to at least {needed * 1000:.2f} mm",
                    "use heavier copper",
                    "move the trace to an external layer"
                    if trace.layer == "internal"
                    else "pour a plane instead of a trace",
                ],
            )
        )

        resistance = trace_resistance_ohm(
            trace.length_m, trace.width_m, trace.copper_oz, ambient_c + rise
        )
        drop = resistance * trace.current_a
        total_drop += drop
        if trace.working_voltage_v > 0:
            allowed = max_drop_fraction * trace.working_voltage_v
            findings.append(
                _finding(
                    "trace_voltage_drop",
                    trace.id,
                    drop <= allowed,
                    measured=drop,
                    required=allowed,
                    unit="V",
                    detail=(
                        f"{drop * 1000:.1f} mV across "
                        f"{trace.length_m * 1000:.0f} mm at "
                        f"{trace.current_a:.2f} A; this is in series with the "
                        "harness drop, and the load sees the sum"
                    ),
                    recovery=["widen the trace", "shorten the run", "raise the bus voltage"],
                )
            )

        if trace.spacing_m is not None and trace.working_voltage_v > 0:
            table = IEC_CREEPAGE_MM if mains else SPACING_MM
            required = _interpolate(table, trace.working_voltage_v) / 1000.0
            findings.append(
                _finding(
                    "creepage" if mains else "conductor_spacing",
                    trace.id,
                    trace.spacing_m >= required,
                    measured=trace.spacing_m,
                    required=required,
                    unit="m",
                    detail=(
                        f"{trace.spacing_m * 1000:.2f} mm at "
                        f"{trace.working_voltage_v:.0f} V working, against "
                        + ("IEC 60664-1 creepage" if mains else "IPC-2221 B1")
                    ),
                    recovery=(
                        ["increase spacing", "add a slot", "conformal coat and re-rate"]
                        if mains
                        else ["increase spacing", "move to an inner layer"]
                    ),
                )
            )

    for via in vias or []:
        findings.append(
            _finding(
                "annular_ring",
                via.id,
                via.annular_ring_m >= MIN_ANNULAR_RING_M,
                measured=via.annular_ring_m,
                required=MIN_ANNULAR_RING_M,
                unit="m",
                detail=(
                    f"{via.annular_ring_m * 1000:.3f} mm ring on a "
                    f"{via.drill_m * 1000:.2f} mm drill"
                ),
                recovery=["grow the pad", "shrink the drill"],
            )
        )
        findings.append(
            _finding(
                "via_aspect_ratio",
                via.id,
                via.aspect_ratio <= MAX_ASPECT_RATIO,
                measured=via.aspect_ratio,
                required=MAX_ASPECT_RATIO,
                unit="thickness/drill",
                detail=(
                    f"{via.board_thickness_m * 1000:.2f} mm board through a "
                    f"{via.drill_m * 1000:.2f} mm hole is "
                    f"{via.aspect_ratio:.1f}:1; plating gets unreliable"
                ),
                recovery=["larger drill", "thinner board", "buried or blind via"],
            )
        )

    report.findings = findings
    report.max_temperature_rise_k = hottest
    report.total_drop_v = total_drop
    report.passed = not report.failures
    return report


@gated("physical_agent.hardware.pcb.traces_from_nets")
def traces_from_nets(
    assembly: Assembly,
    *,
    width_m: float,
    length_m: float,
    copper_oz: float = 1.0,
    layer: Literal["external", "internal"] = "external",
) -> list[Trace]:
    """Turn a design's declared power nets into candidate board traces.

    A first pass only: it applies one width and length to every net, because
    Franklin holds no board layout and inventing per-net geometry would be
    fiction. What it does give is the *current* each net actually carries,
    taken from the electrical model rather than guessed, so the width you are
    proposing gets checked against the real load.
    """

    from .electrical import analyse_electrical, get_nets

    report = analyse_electrical(assembly)
    currents: dict[str, float] = {}
    for run in getattr(report, "runs", []) or []:
        net_id = getattr(run, "net", "") or getattr(run, "net_id", "")
        current = getattr(run, "current_a", None)
        if net_id and current is not None:
            currents[str(net_id)] = max(currents.get(str(net_id), 0.0), float(current))

    traces: list[Trace] = []
    for net in get_nets(assembly):
        if net.kind != "power":
            continue
        traces.append(
            Trace(
                id=f"trace_{net.id}",
                net_id=net.id,
                current_a=currents.get(net.id, 0.0),
                width_m=width_m,
                length_m=length_m,
                copper_oz=copper_oz,
                layer=layer,
                working_voltage_v=net.nominal_voltage_v,
            )
        )
    return traces


__all__ = [
    "COPPER_ALPHA",
    "COPPER_RHO_20C",
    "IEC_CREEPAGE_MM",
    "SPACING_MM",
    "IPC_K",
    "MAX_ASPECT_RATIO",
    "MIN_ANNULAR_RING_M",
    "OZ_TO_M",
    "BoardFinding",
    "BoardReport",
    "Trace",
    "Via",
    "check_board",
    "ipc_temperature_rise_k",
    "ipc_trace_width_m",
    "trace_resistance_ohm",
    "traces_from_nets",
]
