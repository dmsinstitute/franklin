"""Schematics: components with typed pins, nets, and rules that can refuse.

Franklin's existing electronics layer models a motor driver as an envelope with
ports — a box of the right size with the right connectors, which is what a
harness router and a packaging check need. It is not a circuit. Nothing in it
can answer whether the gate driver has a bootstrap capacitor, whether two
outputs are shorted together, or what the shunt voltage is at stall.

This module is the circuit. The design decision that carries the most weight is
that **pins are typed** — power in, power out, output, passive, open collector —
because that is what makes an electrical rule check possible at all. A netlist
of anonymous connections can only be checked for connectivity; a netlist of
typed pins can be checked for meaning. Two push-pull outputs on one net is a
short, an input driven by nothing floats, and a power net with no source is a
rail nobody feeds. None of those are visible without pin types, and all three
are shipped on real boards regularly.

The rules refuse rather than warn where the fault is unambiguous. A net joining
two power outputs is not a style question.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

#: What a pin does electrically. The distinction between ``power_out`` and
#: ``output`` matters: a regulator output and a logic output fail differently
#: when shorted, and only the first may feed a power net.
PinType = Literal[
    "power_in", "power_out", "input", "output", "bidirectional",
    "passive", "open_collector", "open_emitter", "tristate", "no_connect",
]

NetClass = Literal["power", "ground", "signal", "differential", "analog",
                   "high_current", "high_speed"]


class SchematicError(ValueError):
    """A circuit that cannot mean what it says."""


@dataclass(frozen=True)
class Pin:
    """One electrical terminal of a component."""

    number: str
    name: str
    type: PinType = "passive"
    #: SPICE-facing: which internal node this pin is, for multi-pin devices.
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"number": self.number, "name": self.name, "type": self.type,
                "note": self.note}


@dataclass
class Component:
    """One placed part: a designator, a value, a footprint, and typed pins.

    ``footprint`` is required for anything that reaches a PCB. A component
    without one can be simulated and cannot be built, and the board layer says
    so rather than inventing a package.
    """

    designator: str
    value: str
    pins: list[Pin] = field(default_factory=list)
    footprint: str = ""
    #: SPICE primitive this maps to: R, C, L, V, I, D, Q, M, or "" for a
    #: subcircuit or a part with no electrical model.
    spice_prefix: str = ""
    spice_model: str = ""
    manufacturer: str = ""
    part_number: str = ""
    #: Ratings the board and thermal layers read.
    ratings: dict[str, float] = field(default_factory=dict)
    do_not_populate: bool = False
    note: str = ""

    def pin(self, reference: str) -> Pin:
        for item in self.pins:
            if reference in (item.number, item.name):
                return item
        raise SchematicError(
            f"{self.designator} has no pin {reference!r}; it has "
            f"{[p.number + ':' + p.name for p in self.pins]}"
        )

    @property
    def prefix(self) -> str:
        match = re.match(r"^([A-Za-z]+)", self.designator)
        return match.group(1).upper() if match else ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "designator": self.designator, "value": self.value,
            "footprint": self.footprint, "pins": [p.as_dict() for p in self.pins],
            "spice_prefix": self.spice_prefix, "spice_model": self.spice_model,
            "manufacturer": self.manufacturer, "part_number": self.part_number,
            "ratings": self.ratings, "do_not_populate": self.do_not_populate,
            "note": self.note,
        }


@dataclass
class Net:
    """A set of pins that are electrically one node."""

    name: str
    #: ``("R1", "1")`` — designator and pin number.
    connections: list[tuple[str, str]] = field(default_factory=list)
    net_class: NetClass = "signal"
    #: Current the net must carry, when known. Drives trace width and AWG.
    current_a: float = 0.0
    #: For differential pairs: the net this one pairs with.
    pair: str = ""
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "net_class": self.net_class,
                "connections": [list(c) for c in self.connections],
                "current_a": self.current_a, "pair": self.pair,
                "note": self.note}


@dataclass
class Schematic:
    """A circuit: components, nets, and the rules they must satisfy."""

    name: str
    components: list[Component] = field(default_factory=list)
    nets: list[Net] = field(default_factory=list)
    note: str = ""

    # -- building -------------------------------------------------------- #

    def add(self, component: Component) -> Component:
        if any(c.designator == component.designator for c in self.components):
            raise SchematicError(
                f"designator {component.designator!r} is already used; "
                "designators must be unique or the netlist names two parts the "
                "same thing"
            )
        self.components.append(component)
        return component

    def component(self, designator: str) -> Component:
        for item in self.components:
            if item.designator == designator:
                return item
        raise SchematicError(
            f"no component {designator!r}; the schematic has "
            f"{sorted(c.designator for c in self.components)}"
        )

    def connect(self, name: str, *pins: str,
                net_class: NetClass = "signal",
                current_a: float = 0.0) -> Net:
        """Join pins written as ``"R1.1"`` into a net."""

        connections: list[tuple[str, str]] = []
        for reference in pins:
            designator, _, pin_reference = reference.partition(".")
            component = self.component(designator)
            pin = component.pin(pin_reference)
            connections.append((designator, pin.number))

        existing = next((n for n in self.nets if n.name == name), None)
        if existing is not None:
            existing.connections.extend(connections)
            return existing
        net = Net(name=name, connections=connections, net_class=net_class,
                  current_a=current_a)
        self.nets.append(net)
        return net

    def net(self, name: str) -> Net:
        for item in self.nets:
            if item.name == name:
                return item
        raise SchematicError(f"no net {name!r}")

    def net_of(self, designator: str, pin_number: str) -> Net | None:
        for item in self.nets:
            if (designator, pin_number) in item.connections:
                return item
        return None

    def digest(self) -> str:
        return hashlib.sha256(json.dumps({
            "components": [c.as_dict() for c in
                           sorted(self.components,
                                  key=lambda x: x.designator)],
            "nets": [n.as_dict() for n in sorted(self.nets,
                                                 key=lambda x: x.name)],
        }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "digest": self.digest(),
                "components": [c.as_dict() for c in self.components],
                "nets": [n.as_dict() for n in self.nets], "note": self.note}


# --------------------------------------------------------------------- #
# electrical rule check
# --------------------------------------------------------------------- #

#: What may drive what. The table is the whole content of an ERC: a rule engine
#: without it can only count connections.
_DRIVERS = {"power_out", "output", "bidirectional", "tristate",
            "open_collector", "open_emitter"}
_SINKS = {"power_in", "input", "bidirectional", "tristate"}


def check(schematic: Schematic) -> dict[str, Any]:
    """Electrical rule check: conflicts, floats, unfed rails, stubs.

    Every finding names the pins involved, because "net VBUS has a conflict" is
    not actionable and "U1.3 and U2.7 are both push-pull outputs on VBUS" is.
    """

    errors: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    known = {c.designator: c for c in schematic.components}

    seen_pins: dict[tuple[str, str], str] = {}
    for net in schematic.nets:
        types: list[tuple[str, str, PinType]] = []
        for designator, number in net.connections:
            component = known.get(designator)
            if component is None:
                errors.append({
                    "code": "unknown_component", "net": net.name,
                    "message": (f"net {net.name!r} references {designator!r}, "
                                "which is not in this schematic")})
                continue
            pin = component.pin(number)
            types.append((designator, number, pin.type))

            previous = seen_pins.get((designator, number))
            if previous and previous != net.name:
                errors.append({
                    "code": "pin_on_two_nets", "net": net.name,
                    "message": (f"{designator}.{number} appears on both "
                                f"{previous!r} and {net.name!r}; a pin is one "
                                "node and cannot be two")})
            seen_pins[(designator, number)] = net.name

        # A single-pin net is almost always a wire that was not finished.
        if len(net.connections) < 2:
            errors.append({
                "code": "stub_net", "net": net.name,
                "message": (f"net {net.name!r} has "
                            f"{len(net.connections)} connection(s); a net that "
                            "joins nothing to nothing is an unfinished wire, "
                            "not a design decision")})
            continue

        # Push-pull output conflict: the classic short. Ground is exempt —
        # every connector and supply that references it legitimately declares
        # `power_out`, and they are all the same node by definition. Applying
        # the rule there produces an error on every correct board, which trains
        # people to ignore the check.
        push_pull = [(d, n) for d, n, t in types
                     if t in {"output", "power_out"}] \
            if net.net_class != "ground" else []
        if len(push_pull) > 1:
            errors.append({
                "code": "output_conflict", "net": net.name,
                "message": (
                    f"net {net.name!r} joins push-pull outputs "
                    + ", ".join(f"{d}.{n}" for d, n in push_pull)
                    + ". Two low-impedance drivers on one node is a short "
                      "whenever they disagree — use open-collector pins and a "
                      "pull-up if a wired-OR was intended.")})

        if any(t == "no_connect" for _, _, t in types):
            errors.append({
                "code": "no_connect_wired", "net": net.name,
                "message": (f"net {net.name!r} includes a pin marked "
                            "no-connect; the marking says the pin must be left "
                            "open, and wiring it contradicts the part's "
                            "datasheet")})

        drivers = [t for _, _, t in types if t in _DRIVERS]
        sinks = [t for _, _, t in types if t in _SINKS]
        passives = [t for _, _, t in types if t == "passive"]

        if sinks and not drivers and not passives:
            errors.append({
                "code": "undriven_input", "net": net.name,
                "message": (f"net {net.name!r} has inputs and nothing that "
                            "drives them; a floating CMOS input oscillates and "
                            "draws shoot-through current")})

        if net.net_class in {"power", "ground"}:
            if not any(t == "power_out" for _, _, t in types) and \
                    not any(t == "passive" for _, _, t in types):
                errors.append({
                    "code": "unfed_rail", "net": net.name,
                    "message": (f"{net.net_class} net {net.name!r} has no "
                                "power_out pin feeding it and no passive "
                                "connection; nothing supplies this rail")})

        if net.net_class == "differential" and not net.pair:
            warnings.append({
                "code": "unpaired_differential", "net": net.name,
                "message": (f"net {net.name!r} is class `differential` but "
                            "names no pair; length matching and impedance "
                            "control need both halves")})

    # Pins connected to nothing at all.
    for component in schematic.components:
        for pin in component.pins:
            if pin.type == "no_connect":
                continue
            if schematic.net_of(component.designator, pin.number) is None:
                severity = errors if pin.type in {"power_in", "input"} \
                    else warnings
                severity.append({
                    "code": "unconnected_pin",
                    "component": component.designator,
                    "message": (
                        f"{component.designator}.{pin.number} ({pin.name}, "
                        f"{pin.type}) is not on any net"
                        + (" — a power or input pin left open is a fault, not "
                           "an omission" if pin.type in {"power_in", "input"}
                           else "; mark it no-connect if that is intended"))})

    duplicates = _duplicate_designators(schematic)
    for designator in duplicates:
        errors.append({"code": "duplicate_designator",
                       "message": f"{designator} is used more than once"})

    return {
        "schema": "electronics.erc.v1",
        "schematic": schematic.name,
        "digest": schematic.digest()[:16],
        "ok": not errors,
        "errors": errors, "warnings": warnings,
        "components": len(schematic.components),
        "nets": len(schematic.nets),
        "verdict": ("the netlist is electrically consistent"
                    if not errors else
                    f"{len(errors)} error(s) and {len(warnings)} warning(s)"),
    }


def _duplicate_designators(schematic: Schematic) -> list[str]:
    seen: dict[str, int] = {}
    for component in schematic.components:
        seen[component.designator] = seen.get(component.designator, 0) + 1
    return sorted(k for k, v in seen.items() if v > 1)


# --------------------------------------------------------------------- #
# netlist export
# --------------------------------------------------------------------- #


def to_kicad_netlist(schematic: Schematic) -> str:
    """A KiCad-format netlist, importable into a real PCB tool.

    Written because the point of a schematic representation is that it leaves.
    A circuit that can only be read by the tool that made it is a diagram.
    """

    lines = [
        "(export (version D)",
        "  (design",
        f"    (source \"{schematic.name}\")",
        f"    (tool \"Franklin electronics {schematic.digest()[:12]}\"))",
        "  (components",
    ]
    for component in sorted(schematic.components, key=lambda c: c.designator):
        lines.extend([
            f"    (comp (ref \"{component.designator}\")",
            f"      (value \"{component.value}\")",
            f"      (footprint \"{component.footprint}\")",
            f"      (fields (field (name \"MPN\") \"{component.part_number}\")",
            f"              (field (name \"DNP\") "
            f"\"{'yes' if component.do_not_populate else 'no'}\")))",
        ])
    lines.append("  )")
    lines.append("  (nets")
    for index, net in enumerate(sorted(schematic.nets, key=lambda n: n.name),
                                start=1):
        lines.append(f"    (net (code {index}) (name \"{net.name}\")")
        for designator, number in net.connections:
            lines.append(f"      (node (ref \"{designator}\") "
                         f"(pin \"{number}\"))")
        lines.append("    )")
    lines.extend(["  )", ")"])
    return "\n".join(lines) + "\n"


def to_fel_design(schematic: Schematic) -> Any:
    """Express the circuit as a FEL design, so the system solver can run it.

    A circuit is exactly what FEL's electrical domain is for: each net is a
    junction where voltages are common and currents sum to zero, and each part
    contributes a constitutive law. Rather than build a second solver, the
    schematic hands itself to the one that already exists — which also means the
    assurance ladder, requirement binding and evidence graph apply to circuit
    results without any further wiring.
    """

    from ..fel.model import (
        Component as FelComponent, Connection, Design, Instance, Parameter,
        Port, Value,
    )

    design = Design(name=schematic.name)
    built: set[str] = set()

    for component in schematic.components:
        if component.designator in built:
            continue
        equations, parameters = _constitutive(component)
        ports = [Port(name=f"p{pin.number}", domain="electrical")
                 for pin in component.pins if pin.type != "no_connect"]
        design.components.append(FelComponent(
            name=component.designator, ports=ports,
            parameters=parameters, equations=equations,
            note=f"{component.value} ({component.part_number or 'generic'})"))
        design.instances.append(Instance(name=component.designator,
                                         component=component.designator))
        built.add(component.designator)

    for net in schematic.nets:
        endpoints = [f"{designator}.p{number}"
                     for designator, number in net.connections]
        if len(endpoints) >= 2:
            design.connections.append(Connection(
                name=_clean(net.name), endpoints=endpoints,
                note=f"{net.net_class} net"))

    return design


def _constitutive(component: Component) -> tuple[list[str], list[Any]]:
    """The equations and parameters a part contributes to the system solve."""

    from ..fel.model import Parameter, Value

    prefix = component.spice_prefix or component.prefix
    magnitude = _parse_value(component.value)

    if prefix == "R" and magnitude is not None:
        return (
            ["p1.voltage - p2.voltage == resistance * p1.current",
             "p1.current + p2.current == 0"],
            [Parameter(name="resistance", quantity="Resistance",
                       value=Value(si_value=magnitude, unit="ohm",
                                   dimension="Resistance"))],
        )
    if prefix == "V" and magnitude is not None:
        return (
            ["p1.voltage - p2.voltage == voltage",
             "p1.current + p2.current == 0"],
            [Parameter(name="voltage", quantity="Voltage",
                       value=Value(si_value=magnitude, unit="V",
                                   dimension="Voltage"))],
        )
    if prefix == "C" and magnitude is not None:
        # At a DC operating point a capacitor is an open circuit. Stated as an
        # equation rather than by deleting the part, so the node it holds up
        # still exists in the solve.
        return (["p1.current == 0", "p1.current + p2.current == 0"],
                [Parameter(name="capacitance", quantity="Capacitance",
                           value=Value(si_value=magnitude, unit="F",
                                       dimension="Capacitance"))])
    if prefix == "L" and magnitude is not None:
        # And an inductor is a short at DC.
        return (["p1.voltage - p2.voltage == 0",
                 "p1.current + p2.current == 0"],
                [Parameter(name="inductance", quantity="Inductance",
                           value=Value(si_value=magnitude, unit="H",
                                       dimension="Inductance"))])

    # Anything else contributes ports and no behaviour. The system solver will
    # report it as underdetermined rather than guessing a model.
    return ([], [])


_SUFFIXES = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3,
             "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9, "R": 1.0}


def _parse_value(text: str) -> float | None:
    """Read ``4k7``, ``100n``, ``0R1``, ``12V`` the way a schematic writes them."""

    cleaned = text.strip().rstrip("ΩFHVA").strip()
    if not cleaned:
        return None
    # Embedded-suffix form: 4k7 is 4700, 0R1 is 0.1.
    match = re.fullmatch(r"(\d+)([pnuµmkKMGR])(\d+)", cleaned)
    if match:
        whole, suffix, fraction = match.groups()
        scale = _SUFFIXES[suffix]
        return (float(whole) + float(f"0.{fraction}")) * scale
    match = re.fullmatch(r"(\d*\.?\d+)\s*([pnuµmkKMGR]?)", cleaned)
    if match:
        magnitude, suffix = match.groups()
        return float(magnitude) * _SUFFIXES.get(suffix, 1.0)
    return None


def _clean(text: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in text)
    return cleaned if cleaned[:1].isalpha() or cleaned[:1] == "_" \
        else f"n_{cleaned}"
