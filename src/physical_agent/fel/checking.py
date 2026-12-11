"""Requirements that bind to the design, evaluate, and know what invalidates them.

A requirement used to be a label with a number in it. ``winding_temperature <=
398 K`` split on ``<=``, and the token on the left referred to nothing: no
solver produced it, no parameter defined it, and the only link between the
requirement and the thing that computed it was a human calling
``attach_evidence`` with the right name.

Here a requirement is an :class:`~physical_agent.fel.expr.Expression` over design
references. Three consequences, and they are the whole point:

*It can be evaluated.* Bind the design's parameters and the system solution into
an environment and the requirement answers for itself, at whichever assurance
the environment supports — floats give a nominal check, intervals give a bound.

*It knows its dependencies.* ``free_names()`` reports every parameter and solved
variable the requirement reads. That set is what makes invalidation exact:
changing ``m.resistance`` invalidates the requirements that read it and leaves
the rest standing, rather than forcing a full re-derivation or, worse, leaving
stale results looking current.

*It can be wrong in a way that is visible.* An unbound reference is a diagnostic
naming the missing name, not a requirement that silently never evaluates.
"""

from __future__ import annotations

from typing import Any

from .expr import Expression, ExpressionError, dimension_environment, value_environment
from .interval import Interval
from .model import (
    ASSURANCE_RANK, DOMAIN_VARIABLES, Design, FelError, Requirement,
)

#: Parsed expressions, keyed by statement text. Requirements are re-checked
#: constantly during a solve loop and the parse is pure, so caching it is free.
_CACHE: dict[str, Expression] = {}


def requirement_expression(requirement: Requirement) -> Expression:
    """Parse a requirement statement, with the parse cached."""

    statement = requirement.statement
    if statement not in _CACHE:
        _CACHE[statement] = Expression.parse(statement)
    return _CACHE[statement]


def bind_requirement(design: Design, requirement: Requirement) -> dict[str, Any]:
    """Type-check a requirement against the design, without evaluating it.

    Runs before any solve, so a requirement that names something the design does
    not have, or compares a pressure to a temperature, is caught when it is
    written rather than when somebody tries to satisfy it.
    """

    try:
        expression = requirement_expression(requirement)
    except ExpressionError as error:
        return {"requirement": requirement.name, "ok": False,
                "code": "unparsable", "message": str(error)}

    comparison = expression.comparison()
    if comparison is None:
        return {
            "requirement": requirement.name, "ok": False,
            "code": "not_a_claim",
            "message": (f"{requirement.statement!r} is not a comparison, so "
                        "there is nothing to satisfy or violate. A requirement "
                        "must state a bound."),
        }

    environment = dimension_environment(design)
    outcome = expression.check(environment)
    if not outcome["ok"]:
        return {"requirement": requirement.name, "ok": False, **outcome}

    left, operator, right = comparison
    return {
        "requirement": requirement.name, "ok": True,
        "subject": left.source, "operator": operator, "bound": right.source,
        "depends_on": sorted(expression.free_names()),
        "note": (
            "the subject is an expression over design references, so this "
            "requirement re-evaluates whenever those references change"
        ),
    }


def check_requirement(design: Design, requirement: Requirement, *,
                      solution: dict[str, float] | None = None,
                      kind: str = "nominal") -> dict[str, Any]:
    """Evaluate a requirement against the design and any solved variables.

    ``kind="interval"`` lifts every parameter to its worst-case enclosure, so
    the same requirement text yields a *bounded* answer rather than a nominal
    one. A requirement that holds nominally and fails on the interval is the
    single most useful thing this can report, and it costs one argument.
    """

    binding = bind_requirement(design, requirement)
    if not binding["ok"]:
        return {**binding, "status": "unevaluable"}

    expression = requirement_expression(requirement)
    extra: dict[str, Any] = {}
    if solution:
        for name, value in solution.items():
            extra[name] = (Interval.exact(value) if kind == "interval"
                           else value)
    environment = value_environment(design, kind=kind, extra=extra)

    missing = sorted(expression.free_names() - set(environment))
    if missing:
        return {
            "requirement": requirement.name, "status": "unevaluable",
            "ok": False, "code": "no_value",
            "message": (
                f"{missing} have no value: they are declared in the design but "
                "nothing has computed them. Solve the system, or attach a "
                "solver result, before this requirement can be checked."),
            "missing": missing, "depends_on": binding["depends_on"],
        }

    try:
        holds = bool(expression.evaluate(environment))
        left, operator, right = expression.comparison()  # type: ignore[misc]
        subject_value = left.evaluate(environment)
        bound_value = right.evaluate(environment)
    except (FelError, ZeroDivisionError, ValueError) as error:
        return {"requirement": requirement.name, "status": "unevaluable",
                "ok": False, "code": "evaluation_failed",
                "message": str(error), "depends_on": binding["depends_on"]}

    def describe(value: Any) -> Any:
        return list(value.bounds) if isinstance(value, Interval) else value

    # An interval environment produces a genuine worst-case answer; a nominal
    # one produces a point check and may not be reported as bounded.
    achieved = "bounded" if kind == "interval" else "simulated"
    return {
        "requirement": requirement.name,
        "status": "holds" if holds else "violated",
        "ok": holds,
        "statement": requirement.statement,
        "subject": left.source, "operator": operator, "bound": right.source,
        "subject_value": describe(subject_value),
        "bound_value": describe(bound_value),
        "margin": _margin(subject_value, bound_value, operator),
        "evaluated_as": kind,
        "achieved_assurance": achieved,
        "meets_demand": ASSURANCE_RANK.get(achieved, 0)
        >= ASSURANCE_RANK.get(requirement.demands, 0),
        "depends_on": binding["depends_on"],
        "note": (
            "" if kind == "interval" else
            "a nominal-point check; it says the requirement holds at the "
            "declared values, not that it holds across their ranges"
        ),
    }


def _margin(subject: Any, bound: Any, operator: str) -> float | None:
    def worst(value: Any, upper: bool) -> float:
        if isinstance(value, Interval):
            return value.high if upper else value.low
        return float(value)

    try:
        if operator in {"<=", "<"}:
            actual, limit = worst(subject, True), worst(bound, False)
            return (limit - actual) / abs(limit) if limit else None
        if operator in {">=", ">"}:
            actual, limit = worst(subject, False), worst(bound, True)
            return (actual - limit) / abs(limit) if limit else None
    except (TypeError, ValueError):
        return None
    return None


def check_all(design: Design, *, solution: dict[str, float] | None = None,
              kind: str = "nominal") -> dict[str, Any]:
    """Evaluate every requirement, and say which could not be evaluated at all."""

    rows = [check_requirement(design, requirement, solution=solution, kind=kind)
            for requirement in design.requirements]
    violated = [r for r in rows if r["status"] == "violated"]
    unevaluable = [r for r in rows if r["status"] == "unevaluable"]
    holding = [r for r in rows if r["status"] == "holds"]

    return {
        "schema": "fel.requirement_check.v1",
        "design": design.name,
        "design_sha256": design.content_sha256(),
        "evaluated_as": kind,
        "rows": rows,
        "holds": len(holding), "violated": len(violated),
        "unevaluable": len(unevaluable),
        "ok": not violated and not unevaluable,
        "verdict": (
            f"all {len(rows)} requirement(s) hold"
            if not violated and not unevaluable else
            "; ".join(filter(None, [
                f"{len(violated)} violated ("
                + ", ".join(r["requirement"] for r in violated) + ")"
                if violated else "",
                f"{len(unevaluable)} could not be evaluated ("
                + ", ".join(r["requirement"] for r in unevaluable) + ")"
                if unevaluable else "",
            ]))
        ),
    }


def impact_of_change(design: Design, changed: list[str]) -> dict[str, Any]:
    """Which requirements a change touches — and, just as usefully, which it does not.

    This is what makes incremental verification honest. Without it, a parameter
    edit either forces everything to be re-derived or leaves every previous
    result looking current; neither is right. With dependencies read off the
    expressions, the affected set is exact.
    """

    changed_set = set(changed)
    bare_changed = {name.split(".")[-1] for name in changed_set}

    # Solved port variables are coupled: a system solve propagates any parameter
    # change to every unknown it touches. A requirement reading `r1.b.voltage`
    # therefore depends on `r2.resistance` even though its text never mentions
    # it. Missing that would be the worst kind of wrong here — it would mark
    # stale results as current, which is precisely what this exists to prevent.
    solved: set[str] = set()
    for instance in design.instances:
        component = design.component(instance.component)
        if component is None:
            continue
        for port in component.ports:
            effort, _, flow, _ = DOMAIN_VARIABLES[port.domain]
            solved.add(f"{instance.name}.{port.name}.{effort}")
            solved.add(f"{instance.name}.{port.name}.{flow}")

    changed_is_parameter = any(name not in solved for name in changed_set)

    affected, untouched = [], []
    for requirement in design.requirements:
        binding = bind_requirement(design, requirement)
        depends = set(binding.get("depends_on", []))
        direct = depends & changed_set or (
            {d.split(".")[-1] for d in depends} & bare_changed)
        through_solve = changed_is_parameter and bool(depends & solved)

        if direct:
            affected.append({"requirement": requirement.name,
                             "via": "direct",
                             "reads": sorted(depends & changed_set) or
                             sorted(depends)})
        elif through_solve:
            affected.append({
                "requirement": requirement.name, "via": "system_solve",
                "reads": sorted(depends & solved),
                "why": ("reads a solved variable, and the change feeds the "
                        "system that produced it"),
            })
        else:
            untouched.append(requirement.name)

    return {
        "design": design.name,
        "changed": sorted(changed_set),
        "affected": affected,
        "untouched": untouched,
        "direct": [a["requirement"] for a in affected if a["via"] == "direct"],
        "through_solve": [a["requirement"] for a in affected
                          if a["via"] == "system_solve"],
        "verdict": (
            f"{len(affected)} of {len(design.requirements)} requirement(s) are "
            f"invalidated; the other {len(untouched)} keep the evidence they "
            "already had"
        ),
    }
