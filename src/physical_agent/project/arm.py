"""The reference project: a four-axis desktop arm, end to end.

This is the integration test for everything else. It starts from an English
sentence and runs the whole chain — compile, architect, select, interface,
synthesise, analyse, verify, revise — and it is deliberately set up so that the
first design *fails*. A pipeline that only ever demonstrates a passing case has
not shown that its verification does anything.

The arm is a good reference for the same reason it is a common first robot: it
needs mechanics, transmission, actuator sizing, electronics, thermal and
manufacturing all at once, and it is small enough to actually build.
"""

from __future__ import annotations

from typing import Any

from . import (
    analysis, components, ingest, interfaces, twin, verification,
)
from .components import Constraint, Objective
from .model import Part, Project, Provenance, new_id
from .requirements import apply_to_project, compile_requirements
from .revision import Variable, run_loop

SPECIFICATION = (
    "Design a four-axis desktop robot arm with a 500 g payload, 500 mm reach, "
    "repeatability under 1 mm, total cost under $800, and parts "
    "manufacturable with a desktop 3D printer."
)


def build_project(specification: str = SPECIFICATION, *,
                  link_section_m: float = 0.030,
                  gear_ratio: float = 5.0) -> dict[str, Any]:
    """Compile the specification and synthesise a first design.

    ``link_section_m`` and ``gear_ratio`` start deliberately small so the first
    design misses the deflection and torque requirements. The revision loop is
    what makes them right, and it can only be shown to work on a design that
    starts wrong.
    """

    ingest.bootstrap()
    project = Project(name="desktop_arm_4axis", description=specification)
    compiled = compile_requirements(specification, project_name=project.name)
    apply_to_project(project, compiled)

    payload = _target(project, "payload_kg", 0.5)
    reach = _target(project, "reach_m", 0.5)

    # --- structure ---------------------------------------------------- #
    material = components.find("PETG-1KG")
    links = []
    for name, fraction in (("upper_link", 0.5), ("fore_link", 0.5)):
        link = Part(
            id=new_id("part"), name=name, kind="printed", material="PETG",
            mass_kg=_link_mass(reach * fraction, link_section_m),
            attributes={
                "length_m": reach * fraction,
                "modulus_pa": material.value("modulus_pa") or 2.0e9,
                "section_width_m": link_section_m,
                "section_height_m": link_section_m,
                "wall_m": 0.003,
                "max_overhang_deg": 40.0,
            },
            provenance=Provenance(source="parametric synthesis",
                                  confidence="assumed"),
            note="hollow rectangular printed link")
        project.add(link)
        links.append(link)

    # --- transmission and actuation ------------------------------------ #
    gearbox_choice = components.select(
        "gearbox",
        [Constraint("ratio", "==", gear_ratio),
         Constraint("rated_torque_nm", ">=",
                    payload * 9.81 * reach, why="static hold at full reach")],
        objectives=[Objective("unit_cost", "minimize"),
                    Objective("backlash_rad", "minimize", 2.0)])
    if not gearbox_choice["ok"]:
        return {"ok": False, "stage": "gearbox selection",
                "reason": gearbox_choice["reason"], "project": project}
    gearbox = gearbox_choice["record"].as_part(name="shoulder_gearbox")
    project.add(gearbox)

    required_at_motor = (payload * 9.81 * reach * 1.5
                         / gearbox.attributes["ratio"]
                         / gearbox.attributes["efficiency"])
    motor_choice = components.select(
        "motor",
        [Constraint("continuous_torque_nm", ">=", required_at_motor,
                    why="payload at reach, through the gearbox, x1.5"),
         Constraint("rated_current_a", "<=", 3.0, why="driver limit")],
        objectives=[Objective("mass_kg", "minimize", 2.0),
                    Objective("unit_cost", "minimize", 1.0)])
    if not motor_choice["ok"]:
        # Not a failure of the pipeline — a real result, and the loop's job.
        motor_choice = components.select(
            "motor", [Constraint("rated_current_a", "<=", 3.0)],
            objectives=[Objective("continuous_torque_nm", "maximize", 2.0),
                        Objective("mass_kg", "minimize", 1.0)])
    motor = motor_choice["record"].as_part(name="shoulder_motor")
    project.add(motor)

    # The driver is selected against the motor that was chosen, not fixed in
    # advance. Picking a driver first and a motor second is how a design ends
    # up with a 2.8 A motor on a 2.0 A driver — which works on the bench at low
    # torque and folds back exactly when the payload goes on.
    driver_choice = components.select(
        "motor_driver",
        [Constraint("max_current_a", ">=",
                    motor.attributes.get("rated_current_a", 2.0),
                    why="the motor's rated phase current"),
         Constraint("max_voltage_v", ">=", 24.0, why="24 V bus")],
        objectives=[Objective("unit_cost", "minimize"),
                    Objective("microsteps", "maximize", 0.5)])
    if not driver_choice["ok"]:
        return {"ok": False, "stage": "driver selection",
                "reason": driver_choice["reason"], "project": project}
    driver = driver_choice["record"].as_part(name="shoulder_driver",
                                             quantity=4)
    supply = components.find("RS-150-24").as_part(name="supply")
    controller = components.find("STM32F407VGT6").as_part(name="controller")
    bearing = components.find("6806-2RS").as_part(name="shoulder_bearing",
                                                  quantity=2)
    for part in (driver, supply, controller, bearing):
        project.add(part)

    project.revise("synthesised the first design from the compiled "
                   "requirements",
                   created=[p.id for p in project.parts])

    # --- interfaces ---------------------------------------------------- #
    interfaces.declare(
        project, name="motor_to_gearbox", kind="mechanical",
        part_a=motor.id, part_b=gearbox.id,
        constraints={"shaft_diameter_m": "input_bore_m"})
    interfaces.declare(
        project, name="driver_to_motor", kind="electrical",
        part_a=motor.id, part_b=driver.id,
        constraints={"rated_current_a": "max_current_a"})
    interfaces.declare(
        project, name="supply_to_driver", kind="electrical",
        part_a=supply.id, part_b=driver.id,
        constraints={"output_voltage_v": "max_voltage_v"})

    return {
        "ok": True, "project": project, "compiled": compiled,
        "links": [l.id for l in links],
        "motor": motor.id, "gearbox": gearbox.id, "driver": driver.id,
        "supply": supply.id, "bearing": bearing.id,
        "selection_rationale": {
            "motor": motor_choice.get("rationale", ""),
            "gearbox": gearbox_choice.get("rationale", ""),
            "driver": driver_choice.get("rationale", ""),
        },
    }


def _link_mass(length_m: float, section_m: float,
               wall_m: float = 0.003, density: float = 1270.0) -> float:
    outer = section_m ** 2
    inner = max(0.0, (section_m - 2 * wall_m)) ** 2
    return (outer - inner) * length_m * density * 1.15  # +15% for infill/ribs


def _target(project: Project, name: str, default: float) -> float:
    for requirement in project.requirements:
        if requirement.name == name and requirement.target is not None:
            return requirement.target
    return default


def verify_all(project: Project, context: dict[str, Any]) -> None:
    """Run every analysis the requirements ask for."""

    def requirement_id(name: str) -> list[str]:
        return [r.id for r in project.requirements if r.name == name]

    payload = _target(project, "payload_kg", 0.5)
    reach = _target(project, "reach_m", 0.5)
    links = context["links"]

    analysis.run(project, "beam_analysis",
                 addresses=requirement_id("repeatability_m"),
                 inputs=links,
                 options={"link_ids": links, "payload_kg": payload})
    analysis.run(project, "actuator_sizing",
                 addresses=requirement_id("payload_kg"),
                 inputs=[context["motor"], context["gearbox"]] + links,
                 options={"payload_kg": payload, "reach_m": reach,
                          "motor_id": context["motor"],
                          "gearbox_id": context["gearbox"]})
    analysis.run(project, "kinematic_workspace",
                 addresses=requirement_id("reach_m") + requirement_id("axis_count"),
                 inputs=links,
                 options={"link_ids": links, "axis_count": 4})
    analysis.run(project, "bom_rollup", addresses=requirement_id("cost_usd"),
                 inputs=[p.id for p in project.parts], options={})
    analysis.run(project, "printability_check",
                 addresses=requirement_id("printable")
                 + requirement_id("build_volume"),
                 inputs=links, options={"build_volume_m": 0.220})
    analysis.run(project, "power_architecture",
                 addresses=requirement_id("supply_v"),
                 inputs=[context["motor"], context["supply"]],
                 options={"motor_ids": [context["motor"]],
                          "supply_id": context["supply"]})

    # The coupled twin last, because it is the only analysis whose answer is
    # simultaneously true of every domain. The sequential analyses above each
    # hold the others fixed; this one does not.
    link = project.part(links[0])
    gearbox = project.part(context["gearbox"])
    motor = project.part(context["motor"])
    twin.run_and_record(
        project,
        # Real requirement ids, not quantity names. The twin addresses
        # repeatability because its deflection is the coupled one — computed at
        # the mass the actuators actually end up being, not at an assumed mass.
        requirement_ids={name: identifier
                         for name in ("repeatability_m",)
                         for identifier in requirement_id(name)},
        inputs=links + [context["motor"], context["gearbox"]],
        options={
            "payload_kg": payload, "reach_m": reach,
            "link_section_m": link.attributes.get("section_width_m", 0.030),
            "wall_m": link.attributes.get("wall_m", 0.003),
            "modulus_pa": link.attributes.get("modulus_pa", 2.02e9),
            "gear_ratio": gearbox.attributes.get("ratio", 10.0),
            "gear_efficiency": gearbox.attributes.get("efficiency", 0.9),
            "torque_constant_nm_a": motor.attributes.get(
                "holding_torque_nm", 1.26) / max(
                    motor.attributes.get("rated_current_a", 2.8), 1e-6),
            "winding_resistance_ohm": motor.attributes.get(
                "winding_resistance_ohm", 1.6),
            "case_to_ambient_k_w": 3.0,
            "duty_fraction": 0.4, "ambient_c": 30.0,
        })


def variables(project: Project, context: dict[str, Any]) -> list[Variable]:
    """What the revision loop may change, and how far."""

    def set_section(target: Project, value: float) -> list[str]:
        touched = []
        for identifier in context["links"]:
            link = target.part(identifier)
            link.attributes["section_width_m"] = value
            link.attributes["section_height_m"] = value
            link.mass_kg = _link_mass(link.attributes["length_m"], value)
            touched.append(identifier)
        return touched

    def set_ratio(target: Project, value: float) -> list[str]:
        record = next((r for r in components.CATALOGUE.values()
                       if r.category == "gearbox"
                       and abs((r.value("ratio") or 0) - value) < 1e-6), None)
        gearbox = target.part(context["gearbox"])
        if record is not None:
            gearbox.part_number = record.part_number
            gearbox.unit_cost = record.unit_cost
            gearbox.mass_kg = record.value("mass_kg")
            gearbox.attributes = {k: v.value
                                  for k, v in record.attributes.items()}
        else:
            gearbox.attributes["ratio"] = value
        return [context["gearbox"]]

    def set_segments(target: Project, value: float) -> list[str]:
        """Split each link into printable segments joined by bolted lap joints.

        A 500 mm reach cannot come off a 220 mm printer in two pieces. This is
        the real answer to a build-volume failure and it costs something: each
        joint adds fasteners, mass and a compliance the deflection check then
        has to account for.
        """

        segments = int(value)
        touched = []
        for identifier in context["links"]:
            link = target.part(identifier)
            length = link.attributes["length_m"]
            link.attributes["segments"] = float(segments)
            link.attributes["max_part_extent_m"] = length / segments
            # Each lap joint adds a pair of M4 screws and a doubler.
            link.mass_kg = _link_mass(
                length, link.attributes["section_width_m"]) \
                + (segments - 1) * 0.018
            touched.append(identifier)
        return touched

    def set_motor(target: Project, value: float) -> list[str]:
        """Reselect the motor by required continuous torque.

        The loop needs a way to change the actuator, not only the things around
        it. Without this a design given an inadequate motor can only be fixed
        by making everything else heavier, which is the wrong answer and the
        loop correctly fails to find it.
        """

        chosen = components.select(
            "motor",
            [Constraint("continuous_torque_nm", ">=", value),
             Constraint("rated_current_a", "<=", 3.0)],
            objectives=[Objective("mass_kg", "minimize", 2.0),
                        Objective("unit_cost", "minimize", 1.0)])
        motor = target.part(context["motor"])
        if chosen["ok"]:
            record = chosen["record"]
            motor.part_number = record.part_number
            motor.unit_cost = record.unit_cost
            motor.mass_kg = record.value("mass_kg")
            motor.attributes = {k: v.value
                                for k, v in record.attributes.items()}
        return [context["motor"]]

    def set_heatsink(target: Project, value: float) -> list[str]:
        """Thermal path from the motor case to ambient.

        A thermal variable, in a loop that could previously only change
        mechanical things. Most designs that fail on temperature are fixed by
        the heat path rather than by a bigger motor, and a loop with no thermal
        variable will make the motor bigger — which adds mass, which needs more
        torque, which makes more heat.
        """

        motor = target.part(context["motor"])
        motor.attributes["case_to_ambient_k_w"] = value
        return [context["motor"]]

    def set_bus_voltage(target: Project, value: float) -> list[str]:
        """Supply voltage: an electrical variable with mechanical consequences.

        A higher bus lets a stepper hold torque to higher speed, which is what
        a cycle-time requirement actually needs — and it costs a supply and
        raises what every driver must withstand.
        """

        supply = target.part(context["supply"])
        supply.attributes["output_voltage_v"] = value
        return [context["supply"]]

    return [
        Variable(
            name="heatsink_k_w", apply=set_heatsink, current=8.0,
            options=[14.0, 8.0, 3.0, 1.5], unit="K/W",
            affects=["temperature_c", "cost_usd", "mass_kg"],
            note="a better heat path is usually cheaper than a bigger motor"),
        Variable(
            name="bus_voltage_v", apply=set_bus_voltage, current=24.0,
            options=[12.0, 24.0, 36.0, 48.0], unit="V",
            affects=["supply_v", "cost_usd", "cycle_time_s"],
            note="raises usable speed; every driver must withstand it"),
        Variable(
            name="motor_torque", apply=set_motor,
            current=0.0,
            options=[0.20, 0.30, 0.63, 1.50], unit="N*m",
            affects=["payload_kg", "cost_usd", "mass_kg"],
            note="reselect the motor against a required continuous torque"),
        Variable(
            name="link_segments", apply=set_segments, current=1.0,
            options=[1.0, 2.0, 3.0], unit="segments",
            affects=["build_volume", "max_part_extent_m"],
            note="splitting a link makes it printable and adds joints, mass "
                 "and compliance"),
        Variable(
            name="link_section", apply=set_section,
            current=project.part(context["links"][0]).attributes[
                "section_width_m"],
            options=[0.030, 0.040, 0.050, 0.060], unit="m",
            affects=["repeatability_m", "cost_usd", "build_volume"],
            note="a stiffer section cuts deflection as the fourth power of "
                 "depth, at the cost of mass and print time"),
        Variable(
            name="gear_ratio", apply=set_ratio,
            current=project.part(context["gearbox"]).attributes.get("ratio",
                                                                    5.0),
            options=[5.0, 10.0, 50.0], unit="",
            affects=["payload_kg", "cost_usd"],
            note="more reduction multiplies torque and costs backlash, speed "
                 "and money"),
    ]


def run(specification: str = SPECIFICATION, *,
        max_iterations: int = 12) -> dict[str, Any]:
    """The whole reference workflow, from sentence to verified design."""

    built = build_project(specification)
    if not built["ok"]:
        return built
    project: Project = built["project"]

    interface_report = interfaces.check_all(project)
    for row in interface_report["rows"]:
        if not row["ok"]:
            interface = next(i for i in project.interfaces
                             if i.id == row["interface"])
            interfaces.generate_adapter(project, interface)

    verify_all(project, built)
    initial = verification.report(project)

    loop = run_loop(project, variables(project, built),
                    lambda p: verify_all(p, built),
                    max_iterations=max_iterations)

    return {
        "schema": "franklin.arm_reference.v1",
        "specification": specification,
        "project": project,
        "compiled": {
            "verdict": built["compiled"]["verdict"],
            "hard": [(r.name, r.comparator, r.target, r.unit)
                     for r in built["compiled"]["hard"]],
            "open_questions": [r.statement
                               for r in built["compiled"]["open_questions"]],
            "conflicts": built["compiled"]["conflicts"],
            "inferred": built["compiled"]["inferred"],
        },
        "selection": built["selection_rationale"],
        "interfaces": interface_report,
        "initial_verification": initial,
        "loop": loop,
        "final_verification": verification.report(project),
        "summary": project.summary(),
    }
