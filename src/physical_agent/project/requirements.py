"""The requirements compiler: plain English to machine-checkable constraints.

The input is the sentence an engineer actually writes — "a four-axis desktop arm
with a 500 g payload, 500 mm reach, repeatability under 1 mm, under $800, 3D
printable". The output is a set of objects each of which can be evaluated,
traced to evidence, and invalidated when something changes.

Three things this does that a parser alone would not:

**It separates hard constraints from objectives.** "Under $800" is a wall;
"as light as possible" is a direction. Treating the second as the first makes
every design infeasible, and treating the first as the second ships a design
that costs $1,200.

**It surfaces what was not said.** A payload with no reach at which to carry it,
or a repeatability with no load, is underspecified — and the missing piece
becomes an ``open_question`` rather than a silent default. The defaults a
compiler chooses are invisible and they decide the design.

**It checks the requirements against each other before any design work.** A
500 mm reach carrying 500 g with 1 mm repeatability from printed plastic is a
stiffness problem that can be shown to be marginal from the numbers alone. A
conflict found here costs a sentence; found after synthesis it costs the design.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .model import (
    Confidence, Domain, Provenance, Requirement, RequirementKind, new_id,
)

#: Units the compiler understands, to SI. Deliberately explicit rather than
#: pulled from the FEL unit parser, because the text here is prose and the
#: matching has to be forgiving in ways a unit parser must not be.
_UNITS: dict[str, tuple[float, str]] = {
    "mm": (1e-3, "m"), "cm": (1e-2, "m"), "m": (1.0, "m"),
    "g": (1e-3, "kg"), "kg": (1.0, "kg"),
    "n": (1.0, "N"), "nm": (1.0, "N*m"),
    "v": (1.0, "V"), "a": (1.0, "A"), "w": (1.0, "W"),
    "s": (1.0, "s"), "ms": (1e-3, "s"), "hz": (1.0, "Hz"),
    "deg": (math.pi / 180.0, "rad"), "rad": (1.0, "rad"),
    "c": (1.0, "degC"), "usd": (1.0, "USD"), "$": (1.0, "USD"),
}

#: Phrases that mean an upper bound, a lower bound, or an objective.
_UPPER = ("under", "less than", "below", "at most", "no more than", "maximum",
          "max", "within", "not exceed", "cheaper than")
_LOWER = ("at least", "more than", "above", "minimum", "min", "no less than",
          "greater than", "exceed")
_OBJECTIVE = ("minimise", "minimize", "maximise", "maximize", "as light",
              "as cheap", "as fast", "as small", "optimis", "optimiz")


class CompilerError(ValueError):
    """A specification that cannot be compiled into constraints."""


# --------------------------------------------------------------------- #
# quantity extraction
# --------------------------------------------------------------------- #

#: A magnitude with an optional unit. The negative lookahead keeps counts
#: attached to a noun — "4-axis", "3 joints" — out of it: those describe the
#: machine's structure, and letting one match here makes the arm's payload the
#: number of its axes.
_COUNT_NOUNS = r"axis|axes|dof|joint|joints|degree|degrees|link|links"
_QUANTITY = re.compile(
    r"(?P<currency>[$£€])?\s*(?P<value>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>mm|cm|m|kg|g|nm|n|v|a|w|ms|s|hz|deg|rad|°|usd|\$)?\b"
    rf"(?![\s-]*(?:{_COUNT_NOUNS})\b)",
    re.IGNORECASE)

#: Counts are read separately, from the whole specification.
_COUNT = re.compile(rf"(?P<value>\d+)\s*[-\s]\s*(?P<noun>{_COUNT_NOUNS})\b",
                    re.IGNORECASE)


def _to_si(value: float, unit: str) -> tuple[float, str]:
    key = (unit or "").lower().replace("°", "deg")
    factor, si = _UNITS.get(key, (1.0, unit or ""))
    return (value * factor, si)


#: What a quantity is about, inferred from the words around it. The keys are
#: matched against the clause, longest first, so "payload" beats "load".
_SUBJECTS: list[tuple[tuple[str, ...], str, Domain, str]] = [
    (("repeatability", "repeatable"), "repeatability_m", "mechanical", "m"),
    (("accuracy", "accurate"), "accuracy_m", "mechanical", "m"),
    (("payload", "carry", "lift"), "payload_kg", "mechanical", "kg"),
    (("reach", "workspace", "span"), "reach_m", "kinematic", "m"),
    (("deflection", "sag", "droop"), "deflection_m", "mechanical", "m"),
    (("cost", "budget", "price", "bom"), "cost_usd", "cost", "USD"),
    (("mass", "weight"), "mass_kg", "mechanical", "kg"),
    (("speed", "velocity"), "speed_m_s", "kinematic", "m/s"),
    (("cycle time", "cycle"), "cycle_time_s", "kinematic", "s"),
    (("torque",), "torque_nm", "mechanical", "N*m"),
    (("voltage", "supply", "rail", "bus"), "supply_v", "electrical", "V"),
    (("current", "amp"), "current_a", "electrical", "A"),
    (("power", "watt"), "power_w", "electrical", "W"),
    (("temperature", "hot", "thermal"), "temperature_c", "thermal", "degC"),
    (("backlash",), "backlash_rad", "mechanical", "rad"),
    (("axis", "axes", "dof", "degrees of freedom"), "axis_count", "kinematic",
     ""),
    (("stiffness",), "stiffness_n_m", "mechanical", "N/m"),
    (("duty",), "duty_fraction", "thermal", ""),
    (("life", "hours", "lifetime"), "life_hours", "mechanical", "h"),
]


def _classify(clause: str) -> tuple[str, Domain, str] | None:
    lowered = clause.lower()
    best: tuple[int, tuple[str, Domain, str]] | None = None
    for keys, quantity, domain, unit in _SUBJECTS:
        for key in keys:
            if key in lowered:
                score = len(key)
                if best is None or score > best[0]:
                    best = (score, (quantity, domain, unit))
    return best[1] if best else None


def _direction(clause: str) -> tuple[RequirementKind, str]:
    lowered = clause.lower()
    if any(word in lowered for word in _OBJECTIVE):
        return ("objective",
                "<=" if any(w in lowered for w in
                            ("minimis", "minimiz", "light", "cheap", "small"))
                else ">=")
    if any(word in lowered for word in _UPPER):
        return ("hard", "<=")
    if any(word in lowered for word in _LOWER):
        return ("hard", ">=")
    return ("hard", "==")


#: How each quantity should be verified, in preference order. A requirement
#: with no verification method is refused by the model, so this table is what
#: makes a compiled requirement legal.
_VERIFICATION: dict[str, list[str]] = {
    "repeatability_m": ["bench_test", "kinematic_simulation"],
    "accuracy_m": ["bench_test", "tolerance_stack"],
    "payload_kg": ["static_analysis", "actuator_sizing", "bench_test"],
    "reach_m": ["kinematic_workspace"],
    "deflection_m": ["structural_fea", "beam_analysis"],
    "cost_usd": ["bom_rollup"],
    "mass_kg": ["mass_properties"],
    "speed_m_s": ["kinematic_simulation", "actuator_sizing"],
    "cycle_time_s": ["trajectory_simulation"],
    "torque_nm": ["actuator_sizing", "bench_test"],
    "supply_v": ["power_architecture"],
    "current_a": ["power_architecture", "bench_test"],
    "power_w": ["power_architecture"],
    "temperature_c": ["thermal_analysis", "bench_test"],
    "backlash_rad": ["transmission_analysis", "bench_test"],
    "axis_count": ["architecture_review"],
    "stiffness_n_m": ["structural_fea"],
    "duty_fraction": ["thermal_analysis"],
    "life_hours": ["bearing_life", "fatigue_analysis"],
}

#: Quantities whose failure hurts a person rather than the schedule.
_SAFETY_CRITICAL = {"payload_kg"}


def compile_requirements(text: str, *, project_name: str = "",
                         safety_factor: float = 1.5) -> dict[str, Any]:
    """Turn a specification paragraph into structured requirements.

    Returns the requirements plus the things the compiler had to decide, so a
    reader can see what was inferred rather than stated.
    """

    clauses = _split(text)
    requirements: list[Requirement] = []
    inferred: list[dict[str, str]] = []
    seen: set[str] = set()

    for clause in clauses:
        match = _QUANTITY.search(clause)
        subject = _classify(clause)
        if subject is None:
            continue
        quantity, domain, unit = subject
        if quantity in seen:
            continue

        kind, comparator = _direction(clause)
        target: float | None = None
        si_unit = unit
        if match:
            raw = float(match.group("value"))
            if match.group("currency") or quantity == "cost_usd":
                target, si_unit = raw, "USD"
            else:
                target, si_unit = _to_si(raw, match.group("unit") or "")
                if not si_unit:
                    si_unit = unit
        if target is None and kind == "hard":
            # A hard constraint with no number is not a constraint.
            requirements.append(_open_question(
                f"{quantity} is required but no value was given",
                clause, domain))
            seen.add(quantity)
            continue

        if comparator == "==" and quantity != "axis_count":
            # A bare number for a quantity that is naturally bounded reads as a
            # limit, and saying so beats silently picking one.
            comparator = "<=" if quantity in {
                "cost_usd", "mass_kg", "repeatability_m", "accuracy_m",
                "deflection_m", "cycle_time_s", "backlash_rad",
                "temperature_c"} else ">="
            inferred.append({
                "quantity": quantity,
                "decision": f"read as {comparator} {target:g}",
                "why": ("the clause gave a number without a direction; this is "
                        "the direction the quantity is normally bounded in")})

        requirement = Requirement(
            id=new_id("req"),
            name=quantity,
            kind=kind,
            domain=domain,
            statement=clause.strip(),
            expression=f"{quantity} {comparator} {target:g}"
                       if target is not None else quantity,
            comparator=comparator,  # type: ignore[arg-type]
            target=target, unit=si_unit,
            priority=9 if quantity in _SAFETY_CRITICAL else 5,
            safety_critical=quantity in _SAFETY_CRITICAL,
            demands="bounded" if quantity in _SAFETY_CRITICAL else "simulated",
            verification=_VERIFICATION.get(quantity, ["review"]),
            provenance=Provenance(
                source="requirements compiler", confidence="assumed",
                citation=clause.strip()[:120]),
            rationale=f"compiled from: {clause.strip()}")
        requirements.append(requirement)
        seen.add(quantity)

    requirements.extend(_axis_count(text, seen))
    requirements.extend(_operating_conditions(text, seen, inferred))
    requirements.extend(_missing(seen, inferred))

    safety = Requirement(
        id=new_id("req"), name="safety_factor", kind="assumption",
        domain="safety",
        statement=f"structural safety factor of {safety_factor:g} on yield",
        expression=f"safety_factor >= {safety_factor:g}",
        comparator=">=", target=safety_factor, unit="",
        verification=["structural_fea"],
        provenance=Provenance(source="compiler default",
                              confidence="assumed"),
        rationale=("not stated in the specification; this is the compiler's "
                   "default and should be confirmed"))
    requirements.append(safety)
    inferred.append({
        "quantity": "safety_factor",
        "decision": f"assumed {safety_factor:g}",
        "why": "the specification did not state one"})

    conflicts = check_consistency(requirements)

    return {
        "schema": "franklin.requirements.v1",
        "project": project_name,
        "requirements": requirements,
        "hard": [r for r in requirements if r.kind == "hard"],
        "objectives": [r for r in requirements if r.kind == "objective"],
        "open_questions": [r for r in requirements
                           if r.kind == "open_question"],
        "assumptions": [r for r in requirements if r.kind == "assumption"],
        "inferred": inferred,
        "conflicts": conflicts,
        "ok": not [c for c in conflicts if c["severity"] == "error"],
        "verdict": _verdict(requirements, conflicts),
    }


#: Counts written as words. A specification says "four-axis", not "4-axis",
#: and a compiler that only reads digits drops the single most structural
#: number in the sentence.
_WORD_NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}


def _expand_word_numbers(text: str) -> str:
    result = text
    for word, value in _WORD_NUMBERS.items():
        result = re.sub(rf"\b{word}(?=[\s-](?:axis|axes|dof|joint|degree))",
                        str(value), result, flags=re.IGNORECASE)
    return result


def _split(text: str) -> list[str]:
    """Break a specification into clauses a single constraint can come from."""

    normalised = re.sub(r"\s+", " ", _expand_word_numbers(text.strip()))
    parts = re.split(r"[;.\n]|,(?![^()]*\))| and (?=\w+ (?:under|over|at|of))",
                     normalised)
    return [p.strip() for p in parts if p and p.strip()]


def _open_question(question: str, clause: str, domain: Domain) -> Requirement:
    return Requirement(
        id=new_id("req"), name=question[:48], kind="open_question",
        domain=domain, statement=question, expression="",
        comparator="bool", target=None,
        verification=["ask the requester"],
        provenance=Provenance(source="requirements compiler",
                              confidence="unresolved", citation=clause[:120]),
        rationale="the specification implies this but does not give a value")


def _axis_count(text: str, seen: set[str]) -> list[Requirement]:
    """The machine's degree-of-freedom count, read from the whole text.

    Done separately because a count binds to a noun rather than to the clause
    it sits in: "a 4-axis arm with a 500 g payload" states two numbers about
    two different things, and reading them positionally gets one of them wrong.
    """

    if "axis_count" in seen:
        return []
    match = _COUNT.search(_expand_word_numbers(text))
    if match is None:
        return []
    count = float(match.group("value"))
    seen.add("axis_count")
    return [Requirement(
        id=new_id("req"), name="axis_count", kind="hard", domain="kinematic",
        statement=match.group(0), expression=f"axis_count == {count:g}",
        comparator="==", target=count, unit="",
        verification=["architecture_review"],
        provenance=Provenance(source="requirements compiler",
                              confidence="assumed", citation=match.group(0)),
        rationale=f"stated as {match.group(0)!r}")]


def _operating_conditions(text: str, seen: set[str],
                          inferred: list[dict[str, str]]) -> list[Requirement]:
    """Conditions the design must work under, stated or defaulted."""

    lowered = text.lower()
    rows: list[Requirement] = []

    if "desktop" in lowered or "bench" in lowered:
        rows.append(Requirement(
            id=new_id("req"), name="ambient_temperature",
            kind="operating_condition", domain="thermal",
            statement="indoor ambient, 18–30 °C",
            expression="ambient_temperature_c <= 30",
            comparator="<=", target=30.0, unit="degC",
            measures="temperature_c",
            verification=["thermal_analysis"],
            provenance=Provenance(source="inferred from 'desktop'",
                                  confidence="assumed"),
            rationale="a desktop machine runs in a room"))
        inferred.append({
            "quantity": "ambient_temperature",
            "decision": "assumed indoor, up to 30 °C",
            "why": "the word 'desktop' implies an indoor environment"})

    if "print" in lowered or "3d print" in lowered:
        rows.append(Requirement(
            id=new_id("req"), name="printable", kind="hard",
            domain="manufacturing",
            statement="structural parts must be printable on a desktop FDM "
                      "machine",
            expression="max_overhang_deg <= 45",
            comparator="<=", target=45.0, unit="deg",
            measures="max_overhang_deg",
            verification=["printability_check"],
            provenance=Provenance(source="stated", confidence="assumed"),
            rationale="stated in the specification"))
        rows.append(Requirement(
            id=new_id("req"), name="build_volume", kind="hard",
            domain="manufacturing",
            statement="no printed part exceeds a 220 mm cube",
            expression="max_part_extent_m <= 0.220",
            comparator="<=", target=0.220, unit="m",
            measures="max_part_extent_m",
            verification=["printability_check"],
            provenance=Provenance(source="compiler default",
                                  confidence="assumed"),
            rationale="typical desktop FDM build volume"))
        inferred.append({
            "quantity": "build_volume",
            "decision": "assumed a 220 mm cube",
            "why": ("'desktop 3D printer' does not name a machine; this is the "
                    "common Ender/Prusa class volume and should be confirmed")})
    return rows


#: Quantities that a machine specification is incomplete without.
_ESSENTIAL: list[tuple[str, str]] = [
    ("payload_kg", "what the machine must carry"),
    ("reach_m", "how far it must reach"),
    ("supply_v", "what it runs from"),
    ("duty_fraction", "how hard it works — the thermal sizing case"),
]


def _missing(seen: set[str],
             inferred: list[dict[str, str]]) -> list[Requirement]:
    """Essential quantities the specification never mentioned."""

    rows = []
    for quantity, description in _ESSENTIAL:
        if quantity in seen:
            continue
        rows.append(_open_question(
            f"{quantity} was never specified — {description}",
            "", "system"))
    return rows


# --------------------------------------------------------------------- #
# consistency
# --------------------------------------------------------------------- #


def check_consistency(requirements: list[Requirement]) -> list[dict[str, Any]]:
    """Find requirements that fight each other, before any design work.

    The checks are physical rather than logical. Two constraints that are
    individually satisfiable and jointly impossible is the expensive case, and
    it is only detectable by putting numbers into a relation.
    """

    index = {r.name: r for r in requirements if r.target is not None}
    findings: list[dict[str, Any]] = []

    reach = index.get("reach_m")
    payload = index.get("payload_kg")
    repeatability = index.get("repeatability_m")
    printable = any(r.name == "printable" for r in requirements)
    cost = index.get("cost_usd")

    if reach and payload and repeatability:
        # Deflection of a cantilever carrying the payload at full reach, for a
        # plausible printed section. If the deflection alone exceeds the
        # repeatability budget the specification is not achievable in plastic,
        # whatever the control system does.
        modulus = 2.5e9          # PLA/PETG, printed, along the layer
        width = height = 0.045   # a generous 45 mm square section
        wall = 0.003
        second_moment = (width * height ** 3
                         - (width - 2 * wall) * (height - 2 * wall) ** 3) / 12
        force = payload.target * 9.81
        deflection = force * reach.target ** 3 / (3 * modulus * second_moment)
        if deflection > repeatability.target:
            findings.append({
                "severity": "error" if deflection > 3 * repeatability.target
                else "warning",
                "code": "stiffness_vs_repeatability",
                "requirements": [reach.id, payload.id, repeatability.id],
                "message": (
                    f"a {reach.target * 1000:.0f} mm printed arm carrying "
                    f"{payload.target * 1000:.0f} g deflects about "
                    f"{deflection * 1000:.1f} mm at full reach in a 45 mm "
                    f"square section — the repeatability budget is "
                    f"{repeatability.target * 1000:.1f} mm. Static droop alone "
                    "exceeds it, and no amount of control corrects a "
                    "load-dependent deflection the encoder cannot see."),
                "resolutions": [
                    "carry less payload, or accept looser repeatability",
                    "shorten the reach — deflection goes as the cube of it",
                    "use aluminium extrusion or carbon tube for the links "
                    "rather than printed plastic",
                    "measure at the tool rather than at the joint, so the "
                    "controller can see the deflection",
                ],
            })

    if printable and payload and payload.target > 2.0:
        findings.append({
            "severity": "warning", "code": "payload_vs_printed",
            "requirements": [payload.id],
            "message": (
                f"{payload.target:.1f} kg through printed joints is beyond "
                "what layer-adhesion strength reliably carries; the failure is "
                "usually delamination at a joint under a moment, not the link "
                "breaking"),
            "resolutions": ["print structural parts in a filled nylon or use "
                            "metal at the joints"],
        })

    if cost and payload and reach:
        # Actuator cost dominates and scales with the torque at the shoulder.
        torque = payload.target * 9.81 * reach.target
        estimate = 4 * (35.0 + 45.0 * torque)
        if estimate > cost.target:
            findings.append({
                "severity": "warning", "code": "cost_vs_torque",
                "requirements": [cost.id, payload.id, reach.id],
                "message": (
                    f"the shoulder needs about {torque:.1f} N·m to hold the "
                    f"payload at full reach; four joints of that class cost "
                    f"roughly ${estimate:.0f} before structure, electronics or "
                    f"fasteners, against a ${cost.target:.0f} budget"),
                "resolutions": [
                    "add a counterbalance or gas spring to offload the "
                    "shoulder", "reduce reach or payload",
                    "raise the budget"],
            })

    for requirement in requirements:
        if requirement.kind == "hard" and requirement.target is not None \
                and requirement.target <= 0 \
                and requirement.comparator in {"<=", "<"}:
            findings.append({
                "severity": "error", "code": "unsatisfiable",
                "requirements": [requirement.id],
                "message": (f"{requirement.name} must be at most "
                            f"{requirement.target:g}, which no physical design "
                            "achieves")})

    return findings


def _verdict(requirements: list[Requirement],
             conflicts: list[dict[str, Any]]) -> str:
    hard = [r for r in requirements if r.kind == "hard"]
    questions = [r for r in requirements if r.kind == "open_question"]
    errors = [c for c in conflicts if c["severity"] == "error"]
    parts = [f"{len(hard)} hard constraint(s)"]
    if questions:
        parts.append(f"{len(questions)} open question(s)")
    if errors:
        parts.append(f"{len(errors)} conflict(s) that block design")
    elif conflicts:
        parts.append(f"{len(conflicts)} warning(s)")
    return "; ".join(parts)


def apply_to_project(project: Any, compiled: dict[str, Any]) -> dict[str, Any]:
    """Attach compiled requirements to a project and record the revision."""

    created = []
    for requirement in compiled["requirements"]:
        project.add(requirement)
        created.append(requirement.id)
    project.revise(f"compiled {len(created)} requirement(s) from the "
                   "specification", created=created)
    return {"ok": True, "created": created,
            "conflicts": compiled["conflicts"],
            "open_questions": [r.statement
                               for r in compiled["open_questions"]]}
