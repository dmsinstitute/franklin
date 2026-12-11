"""Circuits for the parts Franklin previously modelled as boxes.

``motor_driver``, ``encoder`` and ``bus_controller`` existed as envelopes with
ports and parameters: the right size, the right connectors, enough for a harness
router and a packaging check. Nothing in them could answer whether the gate
driver has its bootstrap capacitor, whether the encoder's differential receiver
is biased, or whether the transceiver's bus is terminated at both ends.

These are those parts as schematics. Each builder returns a real netlist with
typed pins, so the electrical rule check, the SPICE solver, the board layer and
the BOM all apply to them — and each carries the design notes that explain why a
part is present, because a bootstrap capacitor with no explanation gets deleted
by the next person optimising the BOM.
"""

from __future__ import annotations

from typing import Any

from .schematic import Component, Pin, Schematic

#: Decoupling that is not optional. A gate driver without local bulk sees its
#: rail collapse on every edge, and the failure looks like a control problem.
_BULK_NOTE = ("bulk decoupling: the half-bridge draws its gate charge from "
              "here, not from the supply, and without it every switching edge "
              "modulates the rail")


def _pins(*items: tuple[str, str, str]) -> list[Pin]:
    return [Pin(number=n, name=name, type=kind)  # type: ignore[arg-type]
            for n, name, kind in items]


def half_bridge_driver(*, name: str = "motor_driver",
                       bus_voltage_v: float = 48.0,
                       phase_current_a: float = 30.0,
                       shunt_ohm: float = 0.001,
                       switching_hz: float = 20e3) -> Schematic:
    """One phase of a BLDC driver: gate driver, half bridge, shunt, decoupling.

    The parts that exist for a reason, stated so they survive review:

    * the **bootstrap capacitor** supplies the high-side gate drive, and its
      charge must exceed the gate charge by a wide margin or the high-side FET
      never fully enhances and cooks;
    * the **gate resistors** set dv/dt — too small radiates, too large burns
      switching energy in the FET;
    * the **shunt** is what makes current control possible at all, and its
      value is a trade between measurement resolution and its own dissipation.
    """

    schematic = Schematic(
        name=name,
        note=(f"one phase, {bus_voltage_v:g} V bus, {phase_current_a:g} A, "
              f"{switching_hz / 1e3:g} kHz"))

    schematic.add(Component(
        "U1", "gate driver",
        pins=_pins(("1", "VDD", "power_in"), ("2", "HIN", "input"),
                   ("3", "LIN", "input"), ("4", "COM", "power_in"),
                   ("5", "HO", "output"), ("6", "VS", "passive"),
                   ("7", "LO", "output"), ("8", "VB", "power_in")),
        footprint="SOIC-8", part_number="IR2110S", manufacturer="Infineon",
        ratings={"voltage": 500.0, "temperature": 150.0},
        note="high/low side driver with bootstrap supply"))

    for designator, role in (("Q1", "high side"), ("Q2", "low side")):
        schematic.add(Component(
            designator, "N-MOSFET",
            pins=_pins(("1", "G", "input"), ("2", "D", "passive"),
                       ("3", "S", "passive")),
            footprint="TO-263", part_number="IPB017N10N5", spice_prefix="M",
            manufacturer="Infineon",
            ratings={"voltage": 100.0, "current": 180.0, "power": 300.0,
                     "temperature": 175.0},
            note=f"{role} switch"))

    schematic.add(Component(
        "D1", "bootstrap diode",
        pins=_pins(("1", "A", "passive"), ("2", "K", "passive")),
        footprint="SOD-123", part_number="MURS120T3G", spice_prefix="D",
        ratings={"voltage": 200.0, "current": 1.0},
        note="fast recovery; a slow diode here shorts the bus during recovery"))

    schematic.add(Component(
        "C1", "100n", pins=_pins(("1", "1", "passive"), ("2", "2", "passive")),
        footprint="C_0603", part_number="CGA3E2X7R1H104K",
        ratings={"voltage": 50.0, "temperature": 125.0},
        note="gate driver VDD decoupling"))
    schematic.add(Component(
        "C2", "4u7", pins=_pins(("1", "1", "passive"), ("2", "2", "passive")),
        footprint="C_0805", part_number="GRM21BR71E475KA73",
        ratings={"voltage": 25.0, "temperature": 125.0},
        note=("bootstrap capacitor — sized so its charge exceeds the high-side "
              "gate charge by at least 10x, or the FET never fully turns on")))
    schematic.add(Component(
        "C3", "470u", pins=_pins(("1", "+", "passive"), ("2", "-", "passive")),
        footprint="CP_Radial_D12", part_number="EEU-FM1J471",
        ratings={"voltage": 63.0, "temperature": 105.0},
        # 63 V, not 35 V. On a 48 V bus a 35 V part is over its absolute
        # rating before any derating policy is applied — it was in this file
        # until the derating check found it.
        note=f"electrolytic bulk, 63 V for a {{bus}} V bus. {_BULK_NOTE}"))

    for designator, role in (("R1", "high"), ("R2", "low")):
        schematic.add(Component(
            designator, "10", pins=_pins(("1", "1", "passive"),
                                         ("2", "2", "passive")),
            footprint="R_0805", part_number="RC0805FR-0710RL",
            ratings={"power": 0.125, "voltage": 150.0},
            note=f"{role}-side gate resistor; sets dv/dt"))

    schematic.add(Component(
        "R3", f"{shunt_ohm}", pins=_pins(("1", "1", "passive"),
                                         ("2", "2", "passive")),
        footprint="R_2512", part_number="WSL2512R0010FEA",
        ratings={"power": 2.0, "voltage": 50.0},
        note=("current shunt; dissipates I²R, so the value trades measurement "
              "resolution against its own heat")))

    schematic.add(Component(
        "J1", "bus in", pins=_pins(("1", "V+", "power_out"),
                                   ("2", "V-", "power_out")),
        footprint="Screw_2", part_number="1729128",
        ratings={"current": 40.0, "voltage": 300.0}))
    schematic.add(Component(
        "J2", "phase out", pins=_pins(("1", "PH", "passive"),),
        footprint="Screw_1", part_number="1729131",
        ratings={"current": 40.0, "voltage": 300.0}))
    schematic.add(Component(
        "J3", "logic", pins=_pins(("1", "HIN", "output"), ("2", "LIN", "output"),
                                  ("3", "GND", "power_out"),
                                  ("4", "VDD", "power_out"),
                                  ("5", "ISENSE", "input")),
        footprint="Conn_1x05", part_number="B5B-PH-K-S",
        ratings={"current": 2.0, "voltage": 100.0}))

    schematic.connect("VBUS", "J1.1", "Q1.2", "C3.1",
                      net_class="power", current_a=phase_current_a)
    # U1.6 (VS) and C2.2 sit on the phase node: the bootstrap capacitor
    # floats on the switching node, which is what lets it hold the high-side
    # gate above the bus. Giving VS its own net makes the pin belong to two
    # nodes, which is not a wiring style but an impossibility.
    schematic.connect("PHASE", "Q1.3", "Q2.2", "U1.6", "C2.2", "J2.1",
                      net_class="high_current", current_a=phase_current_a)
    schematic.connect("SHUNT", "Q2.3", "R3.1", "J3.5",
                      net_class="high_current", current_a=phase_current_a)
    schematic.connect("GND", "J1.2", "C3.2", "R3.2", "U1.4", "C1.2", "J3.3",
                      net_class="ground", current_a=phase_current_a)
    schematic.connect("VDD", "J3.4", "U1.1", "C1.1", "D1.1",
                      net_class="power", current_a=0.5)
    schematic.connect("VBOOT", "D1.2", "U1.8", "C2.1", net_class="power",
                      current_a=0.5)
    schematic.connect("HG", "U1.5", "R1.1")
    schematic.connect("LG", "U1.7", "R2.1")
    schematic.connect("Q1G", "R1.2", "Q1.1")
    schematic.connect("Q2G", "R2.2", "Q2.1")
    schematic.connect("HIN", "J3.1", "U1.2")
    schematic.connect("LIN", "J3.2", "U1.3")

    return schematic


def encoder_interface(*, name: str = "encoder",
                      differential: bool = True,
                      supply_v: float = 5.0) -> Schematic:
    """Quadrature encoder front end: receiver, filtering, protection.

    Differential by default because a single-ended encoder run alongside a motor
    phase picks up the switching edges and counts them, which presents as
    position drift that looks mechanical and is not.
    """

    schematic = Schematic(
        name=name,
        note=("differential quadrature receiver" if differential
              else "single-ended quadrature input"))

    if differential:
        schematic.add(Component(
            "U1", "RS-422 receiver",
            pins=_pins(("1", "A+", "input"), ("2", "A-", "input"),
                       ("3", "B+", "input"), ("4", "B-", "input"),
                       ("5", "AO", "output"), ("6", "BO", "output"),
                       ("7", "VCC", "power_in"), ("8", "GND", "power_in")),
            footprint="SOIC-8", part_number="AM26LV32E",
            manufacturer="TI", ratings={"voltage": 7.0, "temperature": 125.0}))
        for designator, pair in (("R1", "A"), ("R2", "B")):
            schematic.add(Component(
                designator, "120", pins=_pins(("1", "1", "passive"),
                                              ("2", "2", "passive")),
                footprint="R_0805", part_number="RC0805FR-07120RL",
                ratings={"power": 0.125, "voltage": 150.0},
                note=(f"{pair} channel termination; matches the cable's "
                      "characteristic impedance so the edge does not reflect")))

    schematic.add(Component(
        "C1", "100n", pins=_pins(("1", "1", "passive"), ("2", "2", "passive")),
        footprint="C_0603", part_number="CGA3E2X7R1H104K",
        ratings={"voltage": 50.0, "temperature": 125.0},
        note="receiver decoupling"))
    schematic.add(Component(
        "J1", "encoder", pins=_pins(("1", "A+", "output"), ("2", "A-", "output"),
                                    ("3", "B+", "output"), ("4", "B-", "output"),
                                    ("5", "VCC", "power_in"),
                                    ("6", "GND", "power_in")),
        footprint="Conn_1x06", part_number="B6B-PH-K-S",
        ratings={"current": 1.0, "voltage": 50.0}))
    schematic.add(Component(
        "J2", "to controller",
        pins=_pins(("1", "A", "passive"), ("2", "B", "passive"),
                   ("3", "VCC", "power_out"), ("4", "GND", "power_out")),
        footprint="Conn_1x04", part_number="B4B-PH-K-S",
        ratings={"current": 1.0, "voltage": 50.0}))

    schematic.connect("VCC", "J2.3", "U1.7", "C1.1", "J1.5",
                      net_class="power", current_a=0.1)
    schematic.connect("GND", "J2.4", "U1.8", "C1.2", "J1.6",
                      net_class="ground", current_a=0.1)
    schematic.connect("A_P", "J1.1", "U1.1", "R1.1",
                      net_class="differential").pair = "A_N"
    schematic.connect("A_N", "J1.2", "U1.2", "R1.2",
                      net_class="differential").pair = "A_P"
    schematic.connect("B_P", "J1.3", "U1.3", "R2.1",
                      net_class="differential").pair = "B_N"
    schematic.connect("B_N", "J1.4", "U1.4", "R2.2",
                      net_class="differential").pair = "B_P"
    schematic.connect("A_OUT", "U1.5", "J2.1")
    schematic.connect("B_OUT", "U1.6", "J2.2")
    return schematic


def bus_controller(*, name: str = "bus_controller",
                   nodes: int = 30,
                   terminated: bool = True) -> Schematic:
    """CAN node: transceiver, isolation barrier, split termination.

    Termination is a parameter rather than an assumption because it is the
    single most common CAN fault: every node terminated makes the bus load
    unreachable, and no node terminated makes every edge reflect. Exactly two,
    at the physical ends, is the answer — and a node in the middle of a
    30-actuator humanoid must *not* be one of them.
    """

    schematic = Schematic(
        name=name,
        note=f"CAN node for a {nodes}-node bus"
             + (", terminated (this node is at a bus end)" if terminated
                else ", unterminated (mid-bus node)"))

    schematic.add(Component(
        "U1", "CAN transceiver",
        pins=_pins(("1", "TXD", "input"), ("2", "GND", "power_in"),
                   ("3", "VCC", "power_in"), ("4", "RXD", "output"),
                   ("5", "VREF", "no_connect"), ("6", "CANL", "bidirectional"),
                   ("7", "CANH", "bidirectional"), ("8", "STB", "input")),
        footprint="SOIC-8", part_number="TJA1051T/3",
        manufacturer="NXP", ratings={"voltage": 5.5, "temperature": 150.0}))
    schematic.add(Component(
        "U2", "digital isolator",
        pins=_pins(("1", "VDD1", "power_in"), ("2", "GND1", "power_in"),
                   ("3", "INA", "input"), ("4", "OUTB", "output"),
                   ("5", "OUTA", "output"), ("6", "INB", "input"),
                   ("7", "GND2", "power_in"), ("8", "VDD2", "power_in")),
        footprint="SOIC-8", part_number="ISO7721DR",
        manufacturer="TI", ratings={"voltage": 5.5, "temperature": 125.0},
        note=("galvanic isolation: without it a ground fault at one actuator "
              "puts the whole bus at that potential")))

    schematic.add(Component(
        "C1", "100n", pins=_pins(("1", "1", "passive"), ("2", "2", "passive")),
        footprint="C_0603", part_number="CGA3E2X7R1H104K",
        ratings={"voltage": 50.0, "temperature": 125.0}))
    schematic.add(Component(
        "C2", "100n", pins=_pins(("1", "1", "passive"), ("2", "2", "passive")),
        footprint="C_0603", part_number="CGA3E2X7R1H104K",
        ratings={"voltage": 50.0, "temperature": 125.0}))

    if terminated:
        for designator in ("R1", "R2"):
            schematic.add(Component(
                designator, "60R4",
                pins=_pins(("1", "1", "passive"), ("2", "2", "passive")),
                footprint="R_0805", part_number="RC0805FR-0760R4L",
                ratings={"power": 0.125, "voltage": 150.0},
                note="split termination half"))
        schematic.add(Component(
            "C3", "4n7", pins=_pins(("1", "1", "passive"),
                                    ("2", "2", "passive")),
            footprint="C_0603", part_number="CGA3E2X7R1H472K",
            ratings={"voltage": 50.0, "temperature": 125.0},
            note=("split-termination capacitor: shunts common mode to ground "
                  "without loading the differential signal")))

    schematic.add(Component(
        "J1", "CAN", pins=_pins(("1", "CANH", "bidirectional"),
                                ("2", "CANL", "bidirectional"),
                                ("3", "SHIELD", "passive")),
        footprint="Conn_1x03", part_number="B3B-PH-K-S",
        ratings={"current": 1.0, "voltage": 60.0}))
    schematic.add(Component(
        "J2", "logic",
        # Directions are from this board's point of view: TXD arrives here and
        # therefore sources, RXD leaves and therefore sinks. Writing them from
        # the controller's point of view instead makes every signal look
        # doubly-driven or undriven, which is how a correct board fails ERC.
        pins=_pins(("1", "TXD", "output"), ("2", "RXD", "input"),
                   ("3", "VDD", "power_out"), ("4", "GND", "power_out")),
        footprint="Conn_1x04", part_number="B4B-PH-K-S",
        ratings={"current": 1.0, "voltage": 50.0}))

    schematic.connect("VDD1", "J2.3", "U2.1", "C1.1", net_class="power",
                      current_a=0.05)
    schematic.connect("GND1", "J2.4", "U2.2", "C1.2", net_class="ground",
                      current_a=0.05)
    schematic.connect("VDD2", "U2.8", "U1.3", "C2.1", net_class="power",
                      current_a=0.07)
    # STB low puts the transceiver in normal mode, so it belongs on the
    # isolated ground net rather than on a net of its own.
    schematic.connect("GND2", "U2.7", "U1.2", "C2.2", "U1.8",
                      net_class="ground", current_a=0.07)
    schematic.connect("TXD_ISO", "U2.5", "U1.1")
    schematic.connect("RXD_ISO", "U1.4", "U2.6")
    schematic.connect("TXD", "J2.1", "U2.3")
    schematic.connect("RXD", "J2.2", "U2.4")

    canh = ["U1.7", "J1.1"]
    canl = ["U1.6", "J1.2"]
    if terminated:
        canh.append("R1.1")
        canl.append("R2.2")
        schematic.connect("SPLIT", "R1.2", "R2.1", "C3.1")
        schematic.connect("SHIELD", "J1.3", "C3.2")
    else:
        # An unterminated node bonds the shield to isolated ground rather
        # than through a split-termination capacitor it does not have. It joins
        # the existing GND2 net; giving it a net of its own would put C2.2 on
        # two nodes.
        schematic.connect("GND2", "J1.3")
    schematic.connect("CANH", *canh, net_class="differential").pair = "CANL"
    schematic.connect("CANL", *canl, net_class="differential").pair = "CANH"
    return schematic


#: The builders, so an agent can enumerate what circuits exist.
CIRCUITS = {
    "motor_driver": half_bridge_driver,
    "encoder": encoder_interface,
    "bus_controller": bus_controller,
}


def build(kind: str, **options: Any) -> Schematic:
    if kind not in CIRCUITS:
        raise KeyError(
            f"no circuit {kind!r}; available: {sorted(CIRCUITS)}")
    return CIRCUITS[kind](**options)


def catalogue() -> list[dict[str, Any]]:
    """What each circuit contains, without building it."""

    rows = []
    for kind, builder in sorted(CIRCUITS.items()):
        schematic = builder()
        rows.append({
            "kind": kind,
            "components": len(schematic.components),
            "nets": len(schematic.nets),
            "note": schematic.note,
            "parts": sorted({c.part_number for c in schematic.components
                             if c.part_number}),
        })
    return rows
