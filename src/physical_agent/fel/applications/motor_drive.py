"""The Phase-1 benchmark: a motor and gearbox driving a known load.

The specification names this as the problem the first phase must handle end to
end, and it is well chosen — it is the smallest design that is genuinely
multi-domain. Torque comes from current, current makes heat, heat raises the
winding resistance, higher resistance needs more voltage for the same current,
and the gearbox that multiplies the torque also multiplies the reflected
inertia. None of those couplings can be seen from inside one domain.

What this module demonstrates end to end:

* a design assembled from catalogue entries, not from invented numbers;
* requirements stated with the assurance each demands;
* solvers run through the adapter protocol, with their validity conditions
  enforced rather than assumed;
* contracts composed, so the gearbox's guarantee discharges the motor's
  assumption instead of both being re-derived;
* an evidence graph that knows which requirement rests on which assumption;
* a coverage report that names what is *not* established.

The last point is the one worth watching. The benchmark deliberately leaves one
requirement unsupportable from catalogue data — the continuous torque claim
rests on a datasheet typical — and the report says so rather than passing.
"""

from __future__ import annotations

import math
from typing import Any

from .. import stdlib
from ..catalog import entry
from ..contracts import Assembly, Bound
from ..evidence import EvidenceGraph
from ..model import (
    Assumption, Component, Connection, Design, EvidenceRef, Instance,
    Parameter, Port, Requirement, Value,
)
from ..solvers import SolveRequest, get_adapter


def build_design(*, load_torque_nm: float = 1.2,
                 duty_fraction: float = 0.4) -> Design:
    """The Core IR for the benchmark, wired from catalogue parts."""

    motor = entry("EC-45-flat-136212")
    gearbox = entry("GP-42-C-203127")

    design = Design(
        name="motor_drive_benchmark",
        components=[
            Component(
                name="BrushlessMotor",
                parameters=[
                    Parameter(name="torque_constant", quantity="TorqueConstant",
                              value=Value(
                                  si_value=motor.spec(
                                      "electrical", "torque_constant").nominal,
                                  unit="N*m/A", dimension="TorqueConstant",
                                  note="datasheet typical")),
                    Parameter(name="resistance", quantity="Resistance",
                              value=Value(
                                  si_value=motor.spec(
                                      "electrical", "winding_resistance").nominal,
                                  unit="ohm", dimension="Resistance")),
                ],
                ports=[Port(name="phase", domain="electrical"),
                       Port(name="shaft", domain="mechanical"),
                       Port(name="case", domain="thermal")],
            ),
            Component(
                name="Gearbox",
                parameters=[
                    Parameter(name="ratio", quantity="Dimensionless",
                              value=Value(
                                  si_value=gearbox.spec(
                                      "mechanical", "ratio").nominal,
                                  dimension="Dimensionless")),
                    Parameter(name="efficiency", quantity="Dimensionless",
                              value=Value(
                                  kind="interval",
                                  si_value=0.925, lower=0.90, upper=0.95,
                                  dimension="Dimensionless",
                                  note="datasheet guaranteed minimum 0.90")),
                ],
                ports=[Port(name="input", domain="mechanical"),
                       Port(name="output", domain="mechanical"),
                       Port(name="case", domain="thermal")],
            ),
            Component(
                name="Load",
                parameters=[Parameter(
                    name="torque", quantity="Torque",
                    value=Value(si_value=load_torque_nm, unit="N*m",
                                dimension="Torque"))],
                ports=[Port(name="shaft", domain="mechanical")],
            ),
            Component(
                name="Supply",
                parameters=[Parameter(
                    name="voltage", quantity="Voltage",
                    value=Value(kind="interval", si_value=24.25, lower=23.0,
                                upper=25.5, unit="V", dimension="Voltage"))],
                ports=[Port(name="p", domain="electrical"),
                       Port(name="n", domain="electrical")],
            ),
        ],
        instances=[
            Instance(name="m", component="BrushlessMotor"),
            Instance(name="g", component="Gearbox"),
            Instance(name="load", component="Load"),
            Instance(name="psu", component="Supply"),
        ],
        connections=[
            Connection(name="drive", endpoints=["psu.p", "m.phase"]),
            Connection(name="shaft", endpoints=["m.shaft", "g.input"]),
            Connection(name="output", endpoints=["g.output", "load.shaft"]),
        ],
        assumptions=[
            Assumption(
                name="ambient_35c",
                statement="the drive operates in still air at up to 35 °C",
                rationale="enclosure specification; not measured in situ"),
            Assumption(
                name="duty_cycle",
                statement=f"the load is applied {duty_fraction:.0%} of the time "
                          "on a 60 s cycle",
                rationale="from the motion profile"),
            Assumption(
                name="mounting_heatsink",
                statement="the motor is bolted to an aluminium plate giving "
                          "8 K/W case-to-ambient, better than the 14 K/W "
                          "unmounted datasheet figure",
                rationale="estimated from plate area; not measured"),
        ],
        requirements=[
            Requirement(
                name="output_torque", category="performance",
                statement=f"output_torque >= {load_torque_nm} N*m",
                demands="bounded"),
            Requirement(
                name="winding_temperature", category="safety",
                statement="winding_temperature <= 398 K",
                demands="bounded"),
            Requirement(
                name="bus_current", category="interface",
                statement="bus_current <= 6.0 A",
                demands="simulated"),
            Requirement(
                name="continuous_torque", category="performance",
                statement="continuous_shaft_torque >= 0.26 N*m",
                demands="bounded"),
        ],
    )
    return design


def run(*, load_torque_nm: float = 1.2,
        duty_fraction: float = 0.4) -> dict[str, Any]:
    """Solve the benchmark and report what was actually established."""

    design = build_design(load_torque_nm=load_torque_nm,
                          duty_fraction=duty_fraction)
    motor = entry("EC-45-flat-136212")
    gearbox = entry("GP-42-C-203127")
    graph = EvidenceGraph(design)
    steps: list[dict[str, Any]] = []

    kt = motor.spec("electrical", "torque_constant").nominal
    winding_resistance = motor.spec("electrical", "winding_resistance").nominal
    ratio = gearbox.spec("mechanical", "ratio").nominal
    efficiency_min = gearbox.spec("mechanical", "efficiency").minimum or 0.90

    # -- 1. shaft torque the gearbox needs, worst case ------------------ #
    #
    # The interval adapter, not the symbolic one: efficiency is a range, so the
    # answer is a range, and the requirement demands a bound.
    shaft_torque_request = SolveRequest(
        design=design, quantity="shaft_torque",
        inputs={
            "load": Value(si_value=load_torque_nm, dimension="Torque"),
            "efficiency": Value(kind="interval", si_value=0.925, lower=0.90,
                                upper=0.95, dimension="Dimensionless"),
        },
        options={
            "expression": lambda s: s["load"] / (s["efficiency"] * ratio),
            "dimension": "Torque",
        },
    )
    shaft = get_adapter("interval").solve(shaft_torque_request)
    steps.append({"step": "shaft torque required", **shaft.as_dict()})
    graph.add_solver_result(shaft, supports=[], under=[])
    shaft_torque_worst = shaft.interval[1] if shaft.interval else 0.0

    # -- 2. does the gearbox deliver the output torque? ----------------- #
    output = get_adapter("interval").solve(SolveRequest(
        design=design, quantity="output_torque",
        inputs={
            "shaft": Value(kind="interval", si_value=shaft_torque_worst,
                           lower=shaft_torque_worst, upper=shaft_torque_worst,
                           dimension="Torque"),
            "efficiency": Value(kind="interval", si_value=0.925, lower=0.90,
                                upper=0.95, dimension="Dimensionless"),
        },
        options={"expression": lambda s: s["shaft"] * s["efficiency"] * ratio,
                 "dimension": "Torque"}))
    steps.append({"step": "output torque delivered", **output.as_dict()})
    graph.add_solver_result(output, supports=["output_torque"], under=[])

    # -- 3. current, and the heat it makes ------------------------------ #
    current = shaft_torque_worst / kt
    dissipation = stdlib.resolve("FEL.Electrical.joule_heating").evaluate(
        {"current_a": current, "resistance_ohm": winding_resistance})
    steps.append({"step": "winding dissipation",
                  "current_a": current, **dissipation})

    bus = get_adapter("symbolic").solve(SolveRequest(
        design=design, quantity="bus_current",
        inputs={"torque": Value(si_value=shaft_torque_worst,
                                dimension="Torque")},
        options={"expression": lambda s: s["torque"] / kt,
                 "dimension": "Current"}))
    steps.append({"step": "bus current", **bus.as_dict()})
    graph.add_solver_result(bus, supports=["bus_current"], under=[])

    # -- 4. winding temperature over the duty cycle --------------------- #
    #
    # Case-to-ambient comes from the mounting assumption, not the datasheet, so
    # the evidence cites it and goes stale if the mounting changes.
    winding_to_case = motor.spec("thermal", "winding_to_case_resistance").nominal
    case_to_ambient = 8.0
    average_power = dissipation["value"] * duty_fraction
    steady_rise = average_power * (winding_to_case + case_to_ambient)
    peak_rise = dissipation["value"] * winding_to_case + \
        average_power * case_to_ambient
    winding_k = 273.15 + 35.0 + peak_rise

    thermal_result = get_adapter("symbolic").solve(SolveRequest(
        design=design, quantity="winding_temperature",
        inputs={"power": Value(si_value=dissipation["value"],
                               dimension="Power")},
        options={
            "expression": lambda s: 273.15 + 35.0
            + s["power"] * winding_to_case
            + s["power"] * duty_fraction * case_to_ambient,
            "dimension": "Temperature"},
    ))
    steps.append({"step": "winding temperature", **thermal_result.as_dict(),
                  "steady_rise_k": steady_rise, "peak_rise_k": peak_rise})
    graph.add_solver_result(
        thermal_result, supports=["winding_temperature"],
        under=["ambient_35c", "duty_cycle", "mounting_heatsink"])

    # -- 5. continuous torque, which the catalogue cannot bound --------- #
    #
    # Deliberately left unsupportable: kt is a datasheet typical, and a
    # worst-case torque claim cannot rest on the middle of a population.
    audit = motor.audit("bounded")
    kt_spec = motor.spec("electrical", "torque_constant")
    steps.append({
        "step": "continuous torque",
        "attempted": "bound the continuous shaft torque from kt and the "
                     "thermal limit",
        "refused": True,
        "reason": (
            f"kt is a {kt_spec.source} ({kt_spec.assurance}); a bounded claim "
            "needs a guaranteed minimum or a measured tolerance interval. "
            "Nothing in the catalogue supports this requirement, and computing "
            "it from the typical would produce a number that looks like a "
            "bound and is not."
        ),
        "remedy": next((r["remedy"] for r in audit["inadequate"]
                        if r["parameter"] == "torque_constant"), ""),
    })

    # -- 6. contracts: compose rather than re-derive -------------------- #
    assembly = Assembly(
        name="motor_drive",
        environment={
            "ambient_temperature": Bound("ambient_temperature", 273.0, 308.15,
                                         "K", "Temperature"),
            "bus_voltage": Bound("bus_voltage", 23.0, 25.5, "V", "Voltage"),
            "radial_load": Bound("radial_load", 0.0, 20.0, "N", "Force"),
            "winding_temperature": Bound("winding_temperature", 233.0, 398.0,
                                         "K", "Temperature"),
            "torque": Bound("torque", 0.0, 7.5, "N*m", "Torque"),
            # The motion profile caps shaft speed; without it both contracts
            # leave a speed obligation open and the composition is incomplete.
            "shaft_speed": Bound("shaft_speed", 0.0, 600.0, "rad/s",
                                 "AngularVelocity"),
        },
    )
    assembly.add("m", motor.contract()).add("g", gearbox.contract())
    composition = assembly.compose()

    # -- 7. attach the requirement evidence ----------------------------- #
    for requirement in design.requirements:
        if requirement.name == "continuous_torque":
            requirement.evidence = EvidenceRef(
                assurance="assumed", source="catalogue",
                detail="kt is a datasheet typical; see step 5")

    graph.ingest_design()
    coverage = graph.coverage()

    return {
        "schema": "fel.benchmark.motor_drive.v1",
        "design": design.name,
        "design_sha256": design.content_sha256(),
        "inputs": {"load_torque_nm": load_torque_nm,
                   "duty_fraction": duty_fraction},
        "computed": {
            "shaft_torque_worst_nm": shaft_torque_worst,
            "current_a": current,
            "winding_dissipation_w": dissipation["value"],
            "winding_temperature_k": winding_k,
            "gearbox_efficiency_minimum": efficiency_min,
        },
        "steps": steps,
        "composition": {
            "ok": composition["ok"],
            "verdict": composition["verdict"],
            "composed_assurance": composition.get("composed_assurance"),
            "obligations": composition["obligations"],
        },
        "coverage": coverage,
        "bundle_sha256": graph.bundle()["bundle_sha256"],
        "what_this_shows": (
            "the couplings a single-domain tool cannot see: gearbox efficiency "
            "sets the shaft torque, which sets the current, which sets the "
            "heat, which the mounting assumption then converts into a winding "
            "temperature. Change the mounting and the thermal evidence goes "
            "stale automatically, because it cited the assumption."
        ),
        "what_it_refuses": (
            "the continuous torque requirement, which cannot be established "
            "from a datasheet typical however the arithmetic is arranged"
        ),
    }
