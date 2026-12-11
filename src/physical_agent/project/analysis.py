"""The analysis suite: one interface, many domains, structured pass/fail.

Every analysis takes the project, reads named entities, and returns a result
that names its assumptions and where it stops applying. That last field is what
makes the results composable: an analysis whose applicability is unstated gets
used outside its range, and the failure appears three steps later as a
mysterious margin.

The analyses register themselves against a *verification method* — the same
strings the requirements compiler puts in ``Requirement.verification`` — so a
requirement asking for ``structural_fea`` gets one, and one asking for a method
nothing implements is reported as unverifiable rather than quietly skipped.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

from .model import Analysis, Domain, Project
from .verification import judge, record_analysis

GRAVITY = 9.81


@dataclass
class Method:
    """One registered analysis."""

    name: str
    domain: Domain
    run: Callable[[Project, dict[str, Any]], dict[str, Any]]
    summary: str = ""


REGISTRY: dict[str, Method] = {}


def method(name: str, domain: Domain, summary: str = ""):
    def decorate(function):
        REGISTRY[name] = Method(name=name, domain=domain, run=function,
                                summary=summary)
        return function
    return decorate


# --------------------------------------------------------------------- #
# mechanical
# --------------------------------------------------------------------- #


@method("beam_analysis", "mechanical",
        "tip deflection of the arm under payload at full reach")
def beam_analysis(project: Project, options: dict[str, Any]) -> dict[str, Any]:
    """Cantilever deflection of the links carrying the payload.

    Treats the arm as a cantilever at full extension, which is the worst case
    and the one a repeatability requirement is about. Shear deflection is
    included because printed sections are stubby enough for it to matter — at
    L/h below about 10 it is a fifth of the answer, not a rounding error.
    """

    links = [project.part(i) for i in options["link_ids"]]
    payload_kg = options["payload_kg"]

    total = 0.0
    detail = []
    for link in links:
        length = link.attributes.get("length_m", 0.0)
        modulus = link.attributes.get("modulus_pa", 2.0e9)
        width = link.attributes.get("section_width_m", 0.040)
        height = link.attributes.get("section_height_m", 0.040)
        wall = link.attributes.get("wall_m", 0.003)

        outer = width * height ** 3 / 12.0
        inner = ((width - 2 * wall) * (height - 2 * wall) ** 3 / 12.0
                 if width > 2 * wall and height > 2 * wall else 0.0)
        second_moment = outer - inner
        area = width * height - max(0.0, (width - 2 * wall) * (height - 2 * wall))

        force = payload_kg * GRAVITY
        bending = force * length ** 3 / (3 * modulus * second_moment)
        # Timoshenko shear term; G ~ E/2.6 for these polymers.
        shear = force * length / (0.85 * area * modulus / 2.6)
        total += bending + shear
        detail.append({
            "link": link.name, "length_m": length,
            "bending_m": bending, "shear_m": shear,
            "slenderness": length / height,
        })

    return {
        "results": {"repeatability_m": total, "deflection_m": total},
        "assumptions": [
            "full extension, payload at the tip — the worst case",
            "links treated as hollow rectangular cantilevers",
            "joint compliance not included; it adds to this",
            f"payload {payload_kg:g} kg",
        ],
        "applicability": (
            "static droop only. It does not include backlash, joint "
            "compliance or thermal drift, so the real repeatability is worse "
            "than this number."),
        "confidence": "simulated",
        "detail": detail,
    }


@method("actuator_sizing", "mechanical",
        "joint torque required against what the actuator delivers")
def actuator_sizing(project: Project,
                    options: dict[str, Any]) -> dict[str, Any]:
    """Torque at each joint from the payload and the arm's own mass."""

    payload_kg = options["payload_kg"]
    reach_m = options["reach_m"]
    motor = project.part(options["motor_id"])
    gearbox = project.part(options["gearbox_id"]) \
        if options.get("gearbox_id") else None
    safety = options.get("safety_factor", 1.5)

    arm_mass = sum(p.mass_kg or 0.0 for p in project.parts
                   if p.kind in {"printed", "machined"})
    # The arm's own mass acts at roughly its centroid, half the reach.
    static = (payload_kg * reach_m + arm_mass * reach_m / 2.0) * GRAVITY
    required = static * safety

    ratio = gearbox.attributes.get("ratio", 1.0) if gearbox else 1.0
    efficiency = gearbox.attributes.get("efficiency", 1.0) if gearbox else 1.0
    delivered = (motor.attributes.get("continuous_torque_nm", 0.0)
                 * ratio * efficiency)

    return {
        "results": {
            "torque_nm": delivered,
            "required_torque_nm": required,
            "payload_kg": (payload_kg * delivered / required
                           if required > 0 else 0.0),
            "torque_margin": (delivered - required) / required
            if required > 0 else 0.0,
        },
        "assumptions": [
            f"payload {payload_kg:g} kg at {reach_m:g} m",
            f"arm mass {arm_mass:.3f} kg acting at half reach",
            f"safety factor {safety:g}",
            "static hold; acceleration torque is not included",
        ],
        "applicability": (
            "the static holding case at full extension. A trajectory with "
            "meaningful acceleration needs more than this, and a stepper "
            "loses torque with speed on top of that."),
        "confidence": "simulated",
    }


@method("mass_properties", "mechanical", "total mass from the part list")
def mass_properties(project: Project,
                    options: dict[str, Any]) -> dict[str, Any]:
    known = [p for p in project.parts if p.mass_kg is not None]
    unknown = [p.name for p in project.parts if p.mass_kg is None]
    total = sum(p.mass_kg * p.quantity for p in known)
    return {
        "results": {"mass_kg": total},
        "assumptions": [f"{len(known)} part(s) with a recorded mass"],
        "applicability": (
            f"{len(unknown)} part(s) have no mass and contribute nothing to "
            f"this total: {', '.join(unknown[:6])}. The real mass is higher."
            if unknown else "every part has a recorded mass"),
        "confidence": "bounded" if not unknown else "assumed",
    }


@method("bearing_life", "mechanical", "L10 life at the joint load")
def bearing_life(project: Project, options: dict[str, Any]) -> dict[str, Any]:
    bearing = project.part(options["bearing_id"])
    load = options["radial_load_n"]
    speed = options.get("speed_rpm", 30.0)
    capacity = bearing.attributes.get("dynamic_capacity_n", 0.0)
    if load <= 0 or speed <= 0 or capacity <= 0:
        return {"results": {}, "status": "failed_to_run",
                "reason": "load, speed and capacity must all be positive",
                "assumptions": [], "applicability": "", "confidence":
                    "unresolved"}
    hours = (1e6 / (60.0 * speed)) * (capacity / load) ** 3
    return {
        "results": {"life_hours": hours},
        "assumptions": [f"{load:g} N radial at {speed:g} rpm",
                        "pure radial load, no misalignment"],
        "applicability": (
            "L10 is the life 90% of bearings exceed. It is a population "
            "figure and says nothing conservative about any one bearing."),
        "confidence": "calibrated",
    }


# --------------------------------------------------------------------- #
# kinematic
# --------------------------------------------------------------------- #


@method("kinematic_workspace", "kinematic", "reach from the link lengths")
def kinematic_workspace(project: Project,
                        options: dict[str, Any]) -> dict[str, Any]:
    links = [project.part(i) for i in options["link_ids"]]
    lengths = [l.attributes.get("length_m", 0.0) for l in links]
    reach = sum(lengths)
    return {
        "results": {"reach_m": reach, "axis_count": float(options.get(
            "axis_count", len(links)))},
        "assumptions": ["fully extended, all joints aligned",
                        f"link lengths {[round(l, 3) for l in lengths]}"],
        "applicability": (
            "the geometric maximum. Joint limits, self-collision and the "
            "end effector's own length all reduce the usable reach."),
        "confidence": "bounded",
    }


# --------------------------------------------------------------------- #
# electrical and thermal
# --------------------------------------------------------------------- #


@method("power_architecture", "electrical", "supply current against demand")
def power_architecture(project: Project,
                       options: dict[str, Any]) -> dict[str, Any]:
    motors = [project.part(i) for i in options["motor_ids"]]
    supply = project.part(options["supply_id"]) \
        if options.get("supply_id") else None
    simultaneous = options.get("simultaneous_fraction", 0.6)

    peak = sum(m.attributes.get("rated_current_a", 0.0) for m in motors)
    # Not every joint pulls rated current at once; the shoulder does while the
    # wrist holds. The fraction is a modelling choice and is stated.
    demand = peak * simultaneous
    available = supply.attributes.get("output_current_a", 0.0) if supply else 0.0
    voltage = supply.attributes.get("output_voltage_v", 24.0) if supply else 24.0

    return {
        "results": {
            "current_a": demand, "peak_current_a": peak,
            "supply_current_a": available,
            "power_w": demand * voltage,
            "supply_v": voltage,
            "headroom": (available - demand) / available if available else -1.0,
        },
        "assumptions": [
            f"{len(motors)} motor(s) at rated current",
            f"{simultaneous:.0%} drawing at once",
            f"{voltage:g} V bus",
        ],
        "applicability": (
            "steady state. Stepper drivers chop current and the supply sees "
            "the average, but inrush at power-up is several times this and "
            "is not covered here."),
        "confidence": "simulated",
    }


@method("thermal_analysis", "thermal", "motor temperature at duty")
def thermal_analysis(project: Project,
                     options: dict[str, Any]) -> dict[str, Any]:
    motor = project.part(options["motor_id"])
    duty = options.get("duty_fraction", 0.4)
    ambient = options.get("ambient_c", 30.0)
    current = motor.attributes.get("rated_current_a", 0.0)
    resistance = motor.attributes.get("winding_resistance_ohm", 1.6)
    thermal_resistance = options.get("thermal_resistance_k_w", 6.0)

    dissipation = 2.0 * current ** 2 * resistance * duty
    rise = dissipation * thermal_resistance
    return {
        "results": {"temperature_c": ambient + rise,
                    "dissipation_w": dissipation, "rise_c": rise},
        "assumptions": [
            f"both phases energised at {current:g} A",
            f"{duty:.0%} duty", f"{ambient:g} °C ambient",
            f"{thermal_resistance:g} K/W motor to ambient",
        ],
        "applicability": (
            "a steady-state lumped estimate. A stepper holding position draws "
            "full current at zero speed, which is the worst thermal case and "
            "is what this assumes."),
        "confidence": "simulated",
    }


# --------------------------------------------------------------------- #
# cost and manufacturing
# --------------------------------------------------------------------- #


@method("bom_rollup", "cost", "total purchased cost")
def bom_rollup(project: Project, options: dict[str, Any]) -> dict[str, Any]:
    priced = [p for p in project.parts if p.unit_cost > 0]
    unpriced = [p.name for p in project.parts
                if p.unit_cost == 0 and p.kind == "purchased"]
    total = sum(p.unit_cost * p.quantity for p in priced)
    return {
        "results": {"cost_usd": total},
        "assumptions": [f"{len(priced)} priced line(s)", "single-unit pricing"],
        "applicability": (
            f"{len(unpriced)} purchased part(s) have no price and are missing "
            f"from this total: {', '.join(unpriced[:6])}"
            if unpriced else "every purchased part is priced"),
        "confidence": "bounded" if not unpriced else "assumed",
    }


@method("printability_check", "manufacturing", "printable geometry limits")
def printability_check(project: Project,
                       options: dict[str, Any]) -> dict[str, Any]:
    printed = [p for p in project.parts if p.kind == "printed"]
    build = options.get("build_volume_m", 0.220)
    worst_extent = 0.0
    worst_overhang = 0.0
    offenders = []
    for part in printed:
        # A segmented link prints as its longest segment, not its full span.
        extent = max(
            part.attributes.get("max_part_extent_m",
                                part.attributes.get("length_m", 0.0)),
            part.attributes.get("section_width_m", 0.0),
            part.attributes.get("section_height_m", 0.0))
        overhang = part.attributes.get("max_overhang_deg", 30.0)
        worst_extent = max(worst_extent, extent)
        worst_overhang = max(worst_overhang, overhang)
        if extent > build:
            offenders.append(f"{part.name} is {extent * 1000:.0f} mm long "
                             f"against a {build * 1000:.0f} mm build volume")
    return {
        "results": {"max_part_extent_m": worst_extent,
                    "max_overhang_deg": worst_overhang},
        "assumptions": [f"{len(printed)} printed part(s)",
                        f"{build * 1000:.0f} mm build volume"],
        "applicability": ("extent and overhang only; it does not check wall "
                          "thickness, bridging or support removal access"),
        "confidence": "bounded",
        "detail": offenders,
    }


# --------------------------------------------------------------------- #
# the runner
# --------------------------------------------------------------------- #


def run(project: Project, method_name: str, *, addresses: list[str],
        inputs: list[str], options: dict[str, Any]) -> dict[str, Any]:
    """Run one analysis, record it, and judge the requirements it addresses."""

    registered = REGISTRY.get(method_name)
    if registered is None:
        return {"ok": False, "method": method_name,
                "reason": (f"no analysis implements {method_name!r}; "
                           f"available: {sorted(REGISTRY)}")}

    try:
        outcome = registered.run(project, options)
    except Exception as error:  # noqa: BLE001 - a failed run is a result
        analysis = record_analysis(
            project, name=method_name, domain=registered.domain,
            method=method_name, addresses=addresses, inputs=inputs,
            results={}, status="failed_to_run",
            reason=f"{type(error).__name__}: {error}",
            confidence="unresolved")
        evidence = judge(project, analysis)
        return {"ok": False, "method": method_name, "analysis": analysis.id,
                "reason": analysis.reason,
                "evidence": [e.id for e in evidence]}

    analysis = record_analysis(
        project, name=method_name, domain=registered.domain,
        method=method_name, addresses=addresses, inputs=inputs,
        results=outcome.get("results", {}),
        assumptions=outcome.get("assumptions", []),
        applicability=outcome.get("applicability", ""),
        confidence=outcome.get("confidence", "simulated"),
        status=outcome.get("status", "ran"),
        reason=outcome.get("reason", ""))
    evidence = judge(project, analysis)

    return {
        "ok": True, "method": method_name, "analysis": analysis.id,
        "domain": registered.domain,
        "results": outcome.get("results", {}),
        "assumptions": outcome.get("assumptions", []),
        "applicability": outcome.get("applicability", ""),
        "confidence": outcome.get("confidence"),
        "detail": outcome.get("detail"),
        "evidence": [{"id": e.id, "requirement": e.requirement_id,
                      "status": e.status, "reason": e.reason}
                     for e in evidence],
    }


def available() -> list[dict[str, str]]:
    return [{"method": m.name, "domain": m.domain, "summary": m.summary}
            for m in sorted(REGISTRY.values(), key=lambda x: x.name)]


def unimplemented(project: Project) -> list[dict[str, Any]]:
    """Verification methods requirements ask for that nothing implements."""

    rows = []
    for requirement in project.requirements:
        missing = [m for m in requirement.verification if m not in REGISTRY]
        if missing and len(missing) == len(requirement.verification):
            rows.append({
                "requirement": requirement.name,
                "asks_for": requirement.verification,
                "why": ("no analysis implements any of these, so this "
                        "requirement cannot be verified by calculation alone")})
    return rows
