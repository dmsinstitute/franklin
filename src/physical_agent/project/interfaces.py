"""Interface compatibility: what must match where two parts meet.

Most designs fail at the joins rather than in the parts. A motor that is
correctly sized and a gearbox that is correctly sized still do not fit together
if the shaft is 6.35 mm and the bore is 8 mm, and neither part's own analysis
can see it. This module is where that class of error is caught.

Each rule states the two attributes that must agree, the relation between them,
and — the part that makes it useful rather than merely correct — what to do when
they do not. A rule that reports "incompatible" and stops leaves the same amount
of work to do as no rule at all; one that says "the shaft is 1.65 mm smaller
than the bore, fit a shim or a 6.35→8 coupling" has done the engineering.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal

from .model import Interface, InterfaceKind, Part, Project, Provenance, new_id


@dataclass
class Rule:
    """One compatibility condition between two parts' attributes."""

    name: str
    kind: InterfaceKind
    #: Attribute on each side.
    attribute_a: str
    attribute_b: str
    #: Given (a, b), is it compatible?
    test: Callable[[float, float], bool]
    #: Given (a, b), what to say when it is not.
    explain: Callable[[float, float], str]
    #: What could fix it, when anything can.
    remedy: Callable[[float, float], str] = lambda a, b: ""
    #: Whether an adapter can bridge the gap.
    adaptable: bool = False


def _fits(clearance_m: float = 0.0) -> Callable[[float, float], bool]:
    return lambda shaft, bore: abs(shaft - bore) <= clearance_m


RULES: list[Rule] = [
    Rule(
        name="shaft_to_bore", kind="mechanical",
        attribute_a="shaft_diameter_m", attribute_b="input_bore_m",
        test=_fits(2e-5),
        explain=lambda s, b: (
            f"the shaft is {s * 1000:.2f} mm and the bore is {b * 1000:.2f} mm "
            f"— a {abs(s - b) * 1000:.2f} mm mismatch. A shaft smaller than its "
            "bore does not transmit torque reliably however tight the "
            "grub screw is; a shaft larger than its bore does not assemble."),
        remedy=lambda s, b: (
            f"fit a {s * 1000:.2f}→{b * 1000:.2f} mm rigid coupling, or bore "
            "the hub to suit" if s < b else
            f"the shaft is oversize; a {s * 1000:.2f} mm bore is needed"),
        adaptable=True),
    Rule(
        name="bearing_to_shaft", kind="mechanical",
        attribute_a="shaft_diameter_m", attribute_b="bore_diameter_m",
        test=_fits(2e-5),
        explain=lambda s, b: (
            f"a {s * 1000:.2f} mm shaft in a {b * 1000:.2f} mm bearing bore is "
            f"{abs(s - b) * 1000:.2f} mm out; a bearing inner race needs an "
            "interference or close transition fit or it spins on the shaft"),
        remedy=lambda s, b: f"select a bearing with a {s * 1000:.0f} mm bore",
        adaptable=False),
    Rule(
        name="torque_rating", kind="mechanical",
        attribute_a="applied_torque_nm", attribute_b="rated_torque_nm",
        test=lambda applied, rated: applied <= rated,
        explain=lambda applied, rated: (
            f"{applied:.2f} N·m applied against a {rated:.2f} N·m rating — "
            f"{applied / rated:.0%} of the limit"),
        remedy=lambda applied, rated: (
            "select a larger gearbox, or raise the reduction so less torque "
            "passes through this stage")),
    Rule(
        name="driver_voltage", kind="electrical",
        attribute_a="output_voltage_v", attribute_b="max_voltage_v",
        test=lambda supply, limit: supply <= limit,
        explain=lambda supply, limit: (
            f"the {supply:g} V supply exceeds the driver's {limit:g} V "
            "absolute maximum; this destroys the driver on power-up, not "
            "gradually"),
        remedy=lambda supply, limit: (
            f"select a driver rated above {supply:g} V, or drop the bus to "
            f"{limit:g} V")),
    Rule(
        name="driver_current", kind="electrical",
        attribute_a="rated_current_a", attribute_b="max_current_a",
        test=lambda motor, driver: motor <= driver,
        explain=lambda motor, driver: (
            f"the motor draws {motor:g} A and the driver delivers {driver:g} A; "
            "the driver will thermally fold back and the motor will lose "
            "torque, which presents as missed steps"),
        remedy=lambda motor, driver: (
            "select a higher-current driver, or run the motor below its rated "
            "current and re-check the torque margin")),
    Rule(
        name="logic_level", kind="logical",
        attribute_a="logic_voltage_v", attribute_b="logic_voltage_v",
        test=lambda a, b: abs(a - b) < 0.35,
        explain=lambda a, b: (
            f"{a:g} V logic driving {b:g} V logic. "
            + (f"A {a:g} V output may not reach the {b:g} V input's threshold "
               "and the link is unreliable rather than broken, which is worse."
               if a < b else
               f"A {a:g} V output into a {b:g} V input exceeds its absolute "
               "maximum and damages it.")),
        remedy=lambda a, b: (
            "add a level shifter, or select parts sharing a logic voltage"),
        adaptable=True),
    Rule(
        name="supply_headroom", kind="electrical",
        attribute_a="required_current_a", attribute_b="output_current_a",
        test=lambda need, have: need <= have * 0.8,
        explain=lambda need, have: (
            f"{need:.1f} A required from a {have:.1f} A supply — "
            f"{need / have:.0%} of its rating, above the 80% a supply should "
            "be loaded to for a usable service life"),
        remedy=lambda need, have: "select a larger supply"),
    Rule(
        name="bolt_to_hole", kind="mechanical",
        attribute_a="thread_diameter_m", attribute_b="hole_diameter_m",
        test=lambda thread, hole: 0.0 < hole - thread <= 0.0006,
        explain=lambda thread, hole: (
            f"an M{thread * 1000:.0f} screw in a {hole * 1000:.2f} mm hole: "
            + ("the hole is smaller than the thread and the screw will not "
               "pass" if hole <= thread else
               f"{(hole - thread) * 1000:.2f} mm of clearance is too much and "
               "the joint will shift under load")),
        remedy=lambda thread, hole: (
            f"a clearance hole for M{thread * 1000:.0f} is "
            f"{thread * 1000 + 0.4:.1f} mm")),
    Rule(
        name="printed_bearing_fit", kind="manufacturing",
        attribute_a="outer_diameter_m", attribute_b="housing_bore_m",
        test=lambda outer, housing: -5e-5 <= housing - outer <= 1.5e-4,
        explain=lambda outer, housing: (
            f"a {outer * 1000:.2f} mm bearing in a {housing * 1000:.2f} mm "
            f"printed housing. A printed hole comes out roughly 0.15 mm "
            "undersize, so the modelled bore must be that much larger than the "
            "bearing, not equal to it"),
        remedy=lambda outer, housing: (
            f"model the housing bore at {(outer + 1e-4) * 1000:.2f} mm and "
            "confirm on a printed test coupon"),
        adaptable=False),
]

RULES_BY_NAME = {rule.name: rule for rule in RULES}


def check_interface(project: Project, interface: Interface) -> dict[str, Any]:
    """Evaluate one declared interface against every rule that applies."""

    part_a = project.get(interface.part_a)
    part_b = project.get(interface.part_b)
    if part_a is None or part_b is None:
        interface.status = "incompatible"
        interface.findings = ["one or both parts are not in the project"]
        return {"interface": interface.id, "ok": False,
                "findings": interface.findings}

    findings, remedies, checked = [], [], []
    for attribute_a, attribute_b in interface.constraints.items():
        rule = _rule_for(attribute_a, attribute_b, interface.kind)
        value_a = part_a.attributes.get(attribute_a)
        value_b = part_b.attributes.get(attribute_b)
        if value_a is None or value_b is None:
            missing = attribute_a if value_a is None else attribute_b
            side = part_a.name if value_a is None else part_b.name
            findings.append(
                f"{side} has no {missing}, so this pairing cannot be checked — "
                "an unchecked interface is not a compatible one")
            continue
        if rule is None:
            checked.append(f"{attribute_a}/{attribute_b}: no rule, compared "
                           "for equality")
            if abs(value_a - value_b) > 1e-9:
                findings.append(
                    f"{attribute_a} {value_a:g} does not equal {attribute_b} "
                    f"{value_b:g}")
            continue
        ok = rule.test(value_a, value_b)
        checked.append(rule.name)
        if not ok:
            findings.append(f"{rule.name}: {rule.explain(value_a, value_b)}")
            remedy = rule.remedy(value_a, value_b)
            if remedy:
                remedies.append(remedy)

    interface.findings = findings
    if findings and interface.adapter_part_id:
        # The raw attributes still disagree — that is why the adapter exists.
        # Reporting it as incompatible after fitting one makes the repair
        # invisible and the design permanently "failing".
        adapter = project.get(interface.adapter_part_id)
        interface.status = "adapted"
        findings = [f"bridged by {getattr(adapter, 'name', 'an adapter')}: "
                    + "; ".join(findings)]
        interface.findings = findings
        return {
            "interface": interface.id, "name": interface.name,
            "kind": interface.kind, "parts": [part_a.name, part_b.name],
            "ok": True, "status": "adapted", "checked": checked,
            "findings": findings, "remedies": remedies,
            "adaptable": True,
            "note": ("the adapter's own mass, length and compliance are in the "
                     "project and are carried by the downstream analyses")}
    interface.status = "compatible" if not findings else "incompatible"
    return {
        "interface": interface.id, "name": interface.name,
        "kind": interface.kind,
        "parts": [part_a.name, part_b.name],
        "ok": not findings, "status": interface.status,
        "checked": checked, "findings": findings, "remedies": remedies,
        "adaptable": any(
            (_rule_for(a, b, interface.kind) or Rule(
                "", "mechanical", "", "", lambda x, y: True,
                lambda x, y: "")).adaptable
            for a, b in interface.constraints.items()),
    }


def _rule_for(attribute_a: str, attribute_b: str,
              kind: InterfaceKind) -> Rule | None:
    for rule in RULES:
        if rule.kind != kind:
            continue
        if rule.attribute_a == attribute_a and rule.attribute_b == attribute_b:
            return rule
    return None


def check_all(project: Project) -> dict[str, Any]:
    """Check every declared interface, and say what has not been declared."""

    rows = [check_interface(project, i) for i in project.interfaces]
    incompatible = [r for r in rows if not r["ok"]]
    unchecked = [i.id for i in project.interfaces if not i.constraints]

    return {
        "schema": "franklin.interfaces.v1",
        "project": project.name,
        "rows": rows,
        "ok": not incompatible,
        "incompatible": incompatible,
        "undeclared_constraints": unchecked,
        "verdict": (
            f"all {len(rows)} interface(s) compatible" if not incompatible
            else f"{len(incompatible)} of {len(rows)} interface(s) do not fit"),
        "note": (
            f"{len(unchecked)} interface(s) declare no constraints at all and "
            "were not checked; an interface with nothing to check is a note, "
            "not a verified fit" if unchecked else ""),
    }


def generate_adapter(project: Project, interface: Interface) -> dict[str, Any]:
    """Create an adapter part where one can bridge the mismatch.

    Only for mismatches an adapter genuinely fixes. A shaft-to-bore step is a
    coupling; a driver rated below the bus voltage is not adaptable, and
    offering a part for it would hide a selection error behind hardware.
    """

    outcome = check_interface(project, interface)
    if outcome["ok"]:
        return {"ok": True, "created": None,
                "note": "the interface already fits; no adapter needed"}
    if not outcome["adaptable"]:
        return {
            "ok": False, "created": None,
            "reason": ("no adapter bridges this mismatch: "
                       + "; ".join(outcome["findings"])
                       + ". This needs a different component, not a part in "
                         "between."),
            "remedies": outcome["remedies"]}

    part_a = project.part(interface.part_a)
    part_b = project.part(interface.part_b)
    shaft = part_a.attributes.get("shaft_diameter_m")
    bore = part_b.attributes.get("input_bore_m")

    if shaft is not None and bore is not None and shaft < bore:
        # Select a real coupling rather than invent a part number. An adapter
        # with a made-up designation cannot be ordered, and it carries made-up
        # mass, length and torque figures into every downstream check.
        from . import components
        from .components import Constraint, Objective

        chosen = components.select(
            "coupling",
            [Constraint("bore_a_m", "==", shaft,
                        why="the driving shaft diameter"),
             Constraint("bore_b_m", "==", bore,
                        why="the driven bore diameter")],
            objectives=[Objective("rated_torque_nm", "maximize", 1.0),
                        Objective("unit_cost", "minimize", 1.0)])
        if not chosen["ok"]:
            return {
                "ok": False, "created": None,
                "reason": (
                    f"no catalogued coupling joins a {shaft * 1000:.2f} mm "
                    f"shaft to a {bore * 1000:.2f} mm bore. "
                    + chosen.get("reason", "")
                    + " Add one with `scripts/catalogue.py import-table`, or "
                      "change a component so the shafts match."),
                "rejected": chosen.get("rejected", [])[:5],
                "remedies": outcome["remedies"]}

        adapter = chosen["record"].as_part(
            name=f"coupling_{shaft * 1000:.0f}_{bore * 1000:.0f}")
        adapter.provenance = Provenance(
            source=f"interface adapter: selected {chosen['part_number']}",
            confidence="assumed",
            citation=chosen["record"].datasheet,
            note=("a rigid coupling adds length and a torsional compliance; "
                  "both belong in the deflection and the packaging checks"))
        adapter.note = (f"selected to bridge a {shaft * 1000:.2f} mm shaft to "
                        f"a {bore * 1000:.2f} mm bore")
        project.add(adapter)
        interface.adapter_part_id = adapter.id
        interface.status = "adapted"
        project.revise(f"generated {adapter.name} to fix {interface.name}",
                       created=[adapter.id], modified=[interface.id])
        return {
            "ok": True, "created": adapter.id, "part": adapter.name,
            "part_number": adapter.part_number,
            "cost": adapter.unit_cost,
            "rationale": chosen["rationale"],
            "consequences": [
                f"adds {adapter.attributes.get('length_m', 0.025) * 1000:.0f} "
                "mm to the joint stack — re-check packaging",
                "adds a torsional compliance in series with the transmission — "
                "re-check the deflection and any bandwidth requirement",
                "adds mass at the joint, which the arm's own actuators carry"],
        }

    return {"ok": False, "created": None,
            "reason": "the mismatch is adaptable in principle but this "
                      "generator has no pattern for it",
            "remedies": outcome["remedies"]}


def declare(project: Project, *, name: str, kind: InterfaceKind,
            part_a: str, part_b: str, constraints: dict[str, str],
            port_a: str = "", port_b: str = "") -> Interface:
    """Declare an interface between two parts."""

    interface = Interface(
        id=new_id("iface"), name=name, kind=kind, part_a=part_a,
        part_b=part_b, port_a=port_a, port_b=port_b,
        constraints=dict(constraints))
    project.add(interface)
    return interface
