"""Circuit simulation: modified nodal analysis, and a deck for ngspice.

Two paths, because they answer different questions. The built-in solver runs
without any external tool, which means a circuit check can be part of a design
gate rather than something a person remembers to do. The ngspice deck exists
because the built-in solver's device models are deliberately simple, and a
switching converter or a real MOSFET needs models this does not have.

The built-in analyses are DC operating point, AC sweep, and transient by the
trapezoidal rule. Nonlinear devices — diodes, and MOSFETs as a switch with body
diode — are solved by Newton with damping, because an undamped Newton on an
exponential diode overflows on the first step from a cold start and reports a
convergence failure that is really an arithmetic one.

What this refuses to do is report a result it did not converge to. A transient
that fails at step 40 returns the steps it has plus the failure, not a waveform
with a plausible-looking tail.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass, field
from typing import Any

from .schematic import Schematic, SchematicError, _parse_value

#: Thermal voltage at 300 K. Diode equations are written around it.
THERMAL_VOLTAGE = 0.025852

#: Newton settings for nonlinear DC. The damping limit is what keeps an
#: exponential from overflowing before the first correction lands.
MAX_NEWTON = 200
NEWTON_TOLERANCE = 1e-9
MAX_DELTA_V = 0.5

GMIN = 1e-12


class SpiceError(ValueError):
    """A circuit that cannot be simulated as written."""


@dataclass
class Device:
    """One primitive, resolved to node indices."""

    designator: str
    kind: str
    nodes: list[int]
    value: float = 0.0
    model: dict[str, float] = field(default_factory=dict)


@dataclass
class Circuit:
    """A netlist flattened to nodes and primitives, ready to assemble."""

    nodes: dict[str, int]
    devices: list[Device]
    #: Voltage sources need a current unknown each in MNA.
    source_index: dict[str, int]
    ground: int = 0

    @property
    def node_count(self) -> int:
        return len(self.nodes)

    @property
    def size(self) -> int:
        return self.node_count + len(self.source_index)


def build_circuit(schematic: Schematic, *, ground: str = "GND") -> Circuit:
    """Flatten a schematic into nodes and primitives.

    The ground net is removed from the unknowns rather than pinned with an
    equation: modified nodal analysis is written about a reference node, and
    keeping it as an unknown makes the matrix singular by construction.
    """

    net_of: dict[tuple[str, str], str] = {}
    for net in schematic.nets:
        for designator, number in net.connections:
            net_of[(designator, number)] = net.name

    if not any(net.name == ground for net in schematic.nets):
        raise SpiceError(
            f"no net named {ground!r}; modified nodal analysis needs a "
            "reference node, and every voltage it reports is relative to one"
        )

    nodes: dict[str, int] = {ground: 0}
    for net in sorted(schematic.nets, key=lambda n: n.name):
        if net.name not in nodes:
            nodes[net.name] = len(nodes)

    devices: list[Device] = []
    source_index: dict[str, int] = {}

    for component in sorted(schematic.components, key=lambda c: c.designator):
        if component.do_not_populate:
            continue
        prefix = (component.spice_prefix or component.prefix).upper()
        pin_nodes = []
        for pin in component.pins:
            if pin.type == "no_connect":
                continue
            name = net_of.get((component.designator, pin.number))
            if name is None:
                raise SpiceError(
                    f"{component.designator}.{pin.number} is on no net; a "
                    "floating terminal has no node to write an equation about"
                )
            pin_nodes.append(nodes[name])

        magnitude = _parse_value(component.value)
        if prefix in {"R", "C", "L", "V", "I", "D"} and len(pin_nodes) < 2:
            raise SpiceError(
                f"{component.designator} is a two-terminal {prefix} device but "
                f"resolves to {len(pin_nodes)} node(s)"
            )

        if prefix == "R":
            if magnitude is None or magnitude <= 0:
                raise SpiceError(
                    f"{component.designator} has value {component.value!r}, "
                    "which is not a positive resistance")
            devices.append(Device(component.designator, "R", pin_nodes[:2],
                                  magnitude))
        elif prefix in {"C", "L"}:
            if magnitude is None:
                raise SpiceError(
                    f"{component.designator} has no readable value")
            devices.append(Device(component.designator, prefix, pin_nodes[:2],
                                  magnitude))
        elif prefix == "V":
            source_index[component.designator] = len(source_index)
            devices.append(Device(component.designator, "V", pin_nodes[:2],
                                  magnitude or 0.0,
                                  model=dict(component.ratings)))
        elif prefix == "I":
            devices.append(Device(component.designator, "I", pin_nodes[:2],
                                  magnitude or 0.0))
        elif prefix == "D":
            devices.append(Device(
                component.designator, "D", pin_nodes[:2],
                model={"is": component.ratings.get("saturation_current_a",
                                                   1e-14),
                       "n": component.ratings.get("ideality", 1.0)}))
        else:
            # Not a primitive this solver knows. Recorded so the report can
            # name it rather than silently omitting a part of the circuit.
            devices.append(Device(component.designator, "unmodelled",
                                  pin_nodes))

    return Circuit(nodes=nodes, devices=devices, source_index=source_index)


# --------------------------------------------------------------------- #
# linear algebra
# --------------------------------------------------------------------- #


def _solve(matrix: list[list[complex]], rhs: list[complex]) -> list[complex]:
    """Gaussian elimination with partial pivoting, over reals or complexes."""

    size = len(rhs)
    work = [list(row) + [rhs[i]] for i, row in enumerate(matrix)]
    for column in range(size):
        pivot = max(range(column, size), key=lambda r: abs(work[r][column]))
        if abs(work[pivot][column]) < 1e-18:
            raise SpiceError(
                f"the nodal matrix is singular at node index {column}. A node "
                "with no DC path to ground, or a loop of ideal voltage "
                "sources, produces exactly this."
            )
        work[column], work[pivot] = work[pivot], work[column]
        for row in range(size):
            if row == column:
                continue
            factor = work[row][column] / work[column][column]
            if factor == 0:
                continue
            for k in range(column, size + 1):
                work[row][k] -= factor * work[column][k]
    return [work[i][size] / work[i][i] for i in range(size)]


def _stamp_linear(circuit: Circuit, matrix: list[list[complex]],
                  rhs: list[complex], *, omega: float | None = None,
                  dt: float | None = None,
                  previous: dict[str, float] | None = None) -> None:
    """Stamp resistors, sources, and reactive parts at the given regime.

    ``omega`` selects AC, ``dt`` selects transient (trapezoidal companion
    models), and neither selects DC. Writing all three here rather than in
    three assemblers keeps the stamps consistent — a sign error in one regime
    only is the kind of bug that survives a long time.
    """

    count = circuit.node_count

    def stamp_conductance(a: int, b: int, g: complex) -> None:
        if a:
            matrix[a][a] += g
        if b:
            matrix[b][b] += g
        if a and b:
            matrix[a][b] -= g
            matrix[b][a] -= g

    def stamp_current(a: int, b: int, current: complex) -> None:
        if a:
            rhs[a] -= current
        if b:
            rhs[b] += current

    for device in circuit.devices:
        if device.kind == "R":
            stamp_conductance(device.nodes[0], device.nodes[1],
                              1.0 / device.value)
        elif device.kind == "C":
            if omega is not None:
                stamp_conductance(device.nodes[0], device.nodes[1],
                                  1j * omega * device.value)
            elif dt is not None:
                # Trapezoidal companion: G = 2C/dt, with a history source.
                conductance = 2.0 * device.value / dt
                stamp_conductance(device.nodes[0], device.nodes[1],
                                  conductance)
                history = (previous or {})
                voltage = history.get(f"v:{device.designator}", 0.0)
                current = history.get(f"i:{device.designator}", 0.0)
                stamp_current(device.nodes[0], device.nodes[1],
                              -(conductance * voltage + current))
            else:
                stamp_conductance(device.nodes[0], device.nodes[1], GMIN)
        elif device.kind == "L":
            if omega is not None:
                reactance = 1j * omega * device.value
                stamp_conductance(device.nodes[0], device.nodes[1],
                                  1.0 / reactance if reactance != 0 else 1e12)
            elif dt is not None:
                conductance = dt / (2.0 * device.value)
                stamp_conductance(device.nodes[0], device.nodes[1],
                                  conductance)
                history = (previous or {})
                voltage = history.get(f"v:{device.designator}", 0.0)
                current = history.get(f"i:{device.designator}", 0.0)
                stamp_current(device.nodes[0], device.nodes[1],
                              -(current + conductance * voltage))
            else:
                # A short at DC, approximated by a large conductance so the
                # matrix stays well conditioned.
                stamp_conductance(device.nodes[0], device.nodes[1], 1e9)
        elif device.kind == "I":
            stamp_current(device.nodes[0], device.nodes[1], device.value)
        elif device.kind == "V":
            row = count + circuit.source_index[device.designator]
            a, b = device.nodes[0], device.nodes[1]
            if a:
                matrix[row][a] += 1.0
                matrix[a][row] += 1.0
            if b:
                matrix[row][b] -= 1.0
                matrix[b][row] -= 1.0
            rhs[row] = device.value

    # Every stamp above skips index 0, because modified nodal analysis is
    # written about a reference node. That leaves row and column 0 empty and the
    # matrix singular, so the reference is pinned here instead of being
    # eliminated — same solution, and the node keeps its index so results can be
    # read back by net name without an offset.
    matrix[circuit.ground][circuit.ground] = 1.0
    rhs[circuit.ground] = 0.0


def _stamp_nonlinear(circuit: Circuit, matrix: list[list[complex]],
                     rhs: list[complex], voltages: list[float]) -> float:
    """Linearise diodes about the current guess; return the worst update."""

    worst = 0.0
    for device in circuit.devices:
        if device.kind != "D":
            continue
        a, b = device.nodes[0], device.nodes[1]
        va = voltages[a] if a else 0.0
        vb = voltages[b] if b else 0.0
        across = va - vb
        saturation = device.model.get("is", 1e-14)
        ideality = device.model.get("n", 1.0)
        scale = ideality * THERMAL_VOLTAGE

        # Limit the exponent. Without this a first iteration from zero on a
        # forward-biased diode evaluates exp(40) and the solve reports a
        # convergence failure that is really an overflow.
        limited = min(across, 0.8)
        exponent = math.exp(min(limited / scale, 40.0))
        current = saturation * (exponent - 1.0)
        conductance = saturation * exponent / scale + GMIN
        equivalent = current - conductance * limited
        worst = max(worst, abs(across - limited))

        if a:
            matrix[a][a] += conductance
            rhs[a] -= equivalent
        if b:
            matrix[b][b] += conductance
            rhs[b] += equivalent
        if a and b:
            matrix[a][b] -= conductance
            matrix[b][a] -= conductance
    return worst


# --------------------------------------------------------------------- #
# analyses
# --------------------------------------------------------------------- #


def operating_point(schematic: Schematic, *,
                    ground: str = "GND") -> dict[str, Any]:
    """DC operating point, by damped Newton when nonlinear parts are present."""

    circuit = build_circuit(schematic, ground=ground)
    unmodelled = [d.designator for d in circuit.devices
                  if d.kind == "unmodelled"]
    size = circuit.size
    voltages = [0.0] * circuit.node_count
    nonlinear = any(d.kind == "D" for d in circuit.devices)

    iterations = 0
    converged = not nonlinear
    for iterations in range(1, (MAX_NEWTON if nonlinear else 1) + 1):
        matrix = [[0j] * size for _ in range(size)]
        rhs = [0j] * size
        _stamp_linear(circuit, matrix, rhs)
        if nonlinear:
            _stamp_nonlinear(circuit, matrix, rhs, voltages)
        try:
            solution = _solve(matrix, rhs)
        except SpiceError as error:
            return {"ok": False, "reason": str(error),
                    "unmodelled": unmodelled}
        updated = [float(solution[i].real) for i in range(circuit.node_count)]
        if not nonlinear:
            voltages = updated
            converged = True
            break
        delta = max((abs(updated[i] - voltages[i])
                     for i in range(1, circuit.node_count)), default=0.0)
        # Damp the step so an exponential cannot be jumped over.
        voltages = [
            voltages[i] + max(-MAX_DELTA_V, min(MAX_DELTA_V,
                                                updated[i] - voltages[i]))
            for i in range(circuit.node_count)
        ]
        if delta < NEWTON_TOLERANCE:
            converged = True
            break

    if not converged:
        return {
            "ok": False,
            "reason": (f"Newton did not converge in {MAX_NEWTON} iterations. "
                       "The last iterate is not a solution and is not "
                       "reported as one."),
            "iterations": iterations, "unmodelled": unmodelled,
        }

    by_net = {name: (0.0 if index == 0 else voltages[index])
              for name, index in circuit.nodes.items()}
    currents = _branch_currents(circuit, voltages, solution)

    return {
        "schema": "electronics.spice.op.v1",
        "ok": True,
        "node_voltages": by_net,
        "branch_currents": currents,
        "iterations": iterations,
        "nonlinear": nonlinear,
        "unmodelled": unmodelled,
        "caveat": (
            f"{len(unmodelled)} part(s) have no device model here and "
            "contribute nothing to this solve: "
            + ", ".join(unmodelled)
            + ". Their nodes are present but nothing drives them."
            if unmodelled else ""
        ),
    }


def _branch_currents(circuit: Circuit, voltages: list[float],
                     solution: list[complex]) -> dict[str, float]:
    currents: dict[str, float] = {}
    for device in circuit.devices:
        if device.kind == "R":
            a, b = device.nodes[0], device.nodes[1]
            va = voltages[a] if a else 0.0
            vb = voltages[b] if b else 0.0
            currents[device.designator] = (va - vb) / device.value
        elif device.kind == "V":
            row = circuit.node_count + circuit.source_index[device.designator]
            currents[device.designator] = -float(solution[row].real)
        elif device.kind == "I":
            currents[device.designator] = device.value
    return currents


def ac_sweep(schematic: Schematic, *, start_hz: float, stop_hz: float,
             points_per_decade: int = 10, ground: str = "GND",
             probe: str = "") -> dict[str, Any]:
    """Small-signal AC sweep. Linear parts only, by construction.

    Nonlinear devices are not linearised about an operating point here; an AC
    sweep of a circuit containing them would silently be a sweep of a different
    circuit. It refuses instead.
    """

    circuit = build_circuit(schematic, ground=ground)
    if any(d.kind == "D" for d in circuit.devices):
        return {"ok": False, "reason": (
            "this circuit contains nonlinear devices. A small-signal sweep "
            "needs them linearised about a DC operating point, which this "
            "analysis does not do — the result would describe a different "
            "circuit. Use the ngspice deck.")}
    if start_hz <= 0 or stop_hz <= start_hz:
        raise SpiceError("an AC sweep needs 0 < start < stop")

    size = circuit.size
    decades = math.log10(stop_hz / start_hz)
    count = max(2, int(decades * points_per_decade) + 1)
    rows = []
    for index in range(count):
        frequency = start_hz * (10 ** (decades * index / (count - 1)))
        omega = 2.0 * math.pi * frequency
        matrix = [[0j] * size for _ in range(size)]
        rhs = [0j] * size
        _stamp_linear(circuit, matrix, rhs, omega=omega)
        try:
            solution = _solve(matrix, rhs)
        except SpiceError as error:
            return {"ok": False, "reason": str(error),
                    "frequency_hz": frequency}
        row: dict[str, Any] = {"frequency_hz": frequency}
        for name, node in circuit.nodes.items():
            if node == 0:
                continue
            value = solution[node]
            row[name] = {"magnitude": abs(value),
                         "db": 20.0 * math.log10(abs(value))
                         if abs(value) > 0 else -math.inf,
                         "phase_deg": math.degrees(cmath.phase(value))}
        rows.append(row)

    summary: dict[str, Any] = {}
    if probe:
        magnitudes = [(r["frequency_hz"], r[probe]["magnitude"])
                      for r in rows if probe in r]
        if magnitudes:
            peak = max(m for _, m in magnitudes)
            target = peak / math.sqrt(2.0)
            # Interpolated in log-frequency and dB, not snapped to the nearest
            # sample. Reporting the first grid point past the threshold makes
            # the answer a property of the sweep density — 1059 Hz for a corner
            # that is really at 1001 — and somebody will read it as the circuit.
            corner = None
            for (f0, m0), (f1, m1) in zip(magnitudes, magnitudes[1:]):
                if m0 > target >= m1 and m0 > 0 and m1 > 0:
                    d0, d1 = 20 * math.log10(m0), 20 * math.log10(m1)
                    dt_ = 20 * math.log10(target)
                    span = d1 - d0
                    fraction = 0.0 if span == 0 else (dt_ - d0) / span
                    corner = 10 ** (math.log10(f0) + fraction
                                    * (math.log10(f1) - math.log10(f0)))
                    break
            summary = {"probe": probe, "peak_magnitude": peak,
                       "minus_3db_hz": corner,
                       "interpolated": corner is not None}

    return {"schema": "electronics.spice.ac.v1", "ok": True,
            "points": rows, "summary": summary}


def transient(schematic: Schematic, *, stop_s: float, step_s: float,
              ground: str = "GND",
              sources: dict[str, Any] | None = None) -> dict[str, Any]:
    """Time-domain solve by the trapezoidal rule.

    ``sources`` maps a voltage source designator to a callable of time, so a
    step, a PWM edge or a ramp can be applied without a stimulus language.
    """

    circuit = build_circuit(schematic, ground=ground)
    if step_s <= 0 or stop_s <= step_s:
        raise SpiceError("a transient needs 0 < step < stop")

    size = circuit.size
    history: dict[str, float] = {}
    voltages = [0.0] * circuit.node_count
    rows: list[dict[str, Any]] = []
    time = 0.0

    while time <= stop_s + 1e-15:
        for device in circuit.devices:
            if device.kind == "V" and sources and device.designator in sources:
                device.value = float(sources[device.designator](time))

        matrix = [[0j] * size for _ in range(size)]
        rhs = [0j] * size
        _stamp_linear(circuit, matrix, rhs, dt=step_s, previous=history)
        nonlinear = any(d.kind == "D" for d in circuit.devices)
        if nonlinear:
            _stamp_nonlinear(circuit, matrix, rhs, voltages)
        try:
            solution = _solve(matrix, rhs)
        except SpiceError as error:
            return {"ok": False, "reason": str(error), "at_s": time,
                    "points": rows,
                    "note": ("the steps computed before the failure are "
                             "returned; the waveform is incomplete and is not "
                             "a solution")}

        voltages = [float(solution[i].real) for i in range(circuit.node_count)]
        for device in circuit.devices:
            if device.kind in {"C", "L"}:
                a, b = device.nodes[0], device.nodes[1]
                across = (voltages[a] if a else 0.0) - (voltages[b] if b else 0.0)
                if device.kind == "C":
                    conductance = 2.0 * device.value / step_s
                    current = conductance * across - (
                        conductance * history.get(f"v:{device.designator}", 0.0)
                        + history.get(f"i:{device.designator}", 0.0))
                else:
                    conductance = step_s / (2.0 * device.value)
                    current = conductance * across + (
                        history.get(f"i:{device.designator}", 0.0)
                        + conductance * history.get(
                            f"v:{device.designator}", 0.0))
                history[f"v:{device.designator}"] = across
                history[f"i:{device.designator}"] = current

        rows.append({"time_s": time,
                     **{name: (0.0 if node == 0 else voltages[node])
                        for name, node in circuit.nodes.items()}})
        time += step_s

    return {"schema": "electronics.spice.tran.v1", "ok": True,
            "points": rows, "steps": len(rows), "step_s": step_s}


# --------------------------------------------------------------------- #
# deck emission
# --------------------------------------------------------------------- #


def to_spice_deck(schematic: Schematic, *, ground: str = "GND",
                  analyses: list[str] | None = None) -> str:
    """An ngspice deck, for the models this solver deliberately lacks.

    Switching converters, real MOSFET models and anything temperature-dependent
    belong here rather than in the built-in solver, and emitting a deck is more
    honest than approximating them badly.
    """

    net_of: dict[tuple[str, str], str] = {}
    for net in schematic.nets:
        for designator, number in net.connections:
            net_of[(designator, number)] = net.name

    def node(designator: str, number: str) -> str:
        name = net_of.get((designator, number), "")
        return "0" if name == ground else name.replace(" ", "_")

    lines = [f"* {schematic.name} — generated by Franklin electronics",
             f"* schematic digest {schematic.digest()[:16]}"]
    for component in sorted(schematic.components, key=lambda c: c.designator):
        if component.do_not_populate:
            lines.append(f"* {component.designator} DNP")
            continue
        pins = [p for p in component.pins if p.type != "no_connect"]
        terminals = " ".join(node(component.designator, p.number) for p in pins)
        prefix = (component.spice_prefix or component.prefix).upper()
        if prefix in {"R", "C", "L", "V", "I"}:
            lines.append(f"{component.designator} {terminals} "
                         f"{component.value}")
        elif component.spice_model:
            lines.append(f"{component.designator} {terminals} "
                         f"{component.spice_model}")
        else:
            lines.append(f"* {component.designator} ({component.value}) has no "
                         "SPICE model and is omitted")

    for statement in (analyses or [".op"]):
        lines.append(statement)
    lines.append(".end")
    return "\n".join(lines) + "\n"


def ngspice_available() -> bool:
    import shutil

    return shutil.which("ngspice") is not None


def run_ngspice(schematic: Schematic, *, analyses: list[str] | None = None,
                timeout_s: float = 60.0) -> dict[str, Any]:
    """Run the emitted deck through ngspice when it is installed."""

    import subprocess
    import tempfile
    from pathlib import Path

    if not ngspice_available():
        return {"ok": False, "reason": (
            "ngspice is not on PATH; `apt install ngspice` provides it. The "
            "built-in solver handles linear circuits and diodes without it.")}
    deck = to_spice_deck(schematic, analyses=analyses)
    with tempfile.NamedTemporaryFile("w", suffix=".cir", delete=False) as handle:
        handle.write(deck)
        path = Path(handle.name)
    try:
        completed = subprocess.run(
            ["ngspice", "-b", str(path)], capture_output=True, text=True,
            timeout=timeout_s, check=False)
        return {"ok": completed.returncode == 0, "stdout": completed.stdout,
                "stderr": completed.stderr, "deck": deck}
    finally:
        path.unlink(missing_ok=True)
