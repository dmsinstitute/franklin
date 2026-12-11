"""Design optimisation and tolerance analysis over the Core IR.

Two operations that look different and are the same shape: both search a space
of parameter values, and both are only meaningful if the constraints are
enforced at every point rather than checked at the end.

The optimiser refuses to return a point that violates a constraint, even a
better-scoring one, and it reports the constraint that was active at the
optimum. An optimiser that reports only the objective value hides the fact that
the answer sits exactly on a wall — which is the single most useful thing to
know about an optimum, because it says which requirement is buying the
performance.

Tolerance analysis runs both ways and keeps them separate. The worst-case
allocation is a bound and can support a fit guarantee; the statistical
allocation is a yield estimate and cannot. Mixing them is the classic way a
stack-up "passes" — worst-case where it is convenient and RSS where it is not.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable

from .interval import Interval
from .model import Design, FelError, Value


@dataclass
class Variable:
    """A parameter the optimiser may move, and the range it may move it in."""

    name: str
    lower: float
    upper: float
    unit: str = ""
    dimension: str = "1"
    #: Manufacturing granularity: stock sizes, standard pitches, bit diameters.
    step: float | None = None

    def clip(self, value: float) -> float:
        value = min(max(value, self.lower), self.upper)
        if self.step:
            value = round(value / self.step) * self.step
            value = min(max(value, self.lower), self.upper)
        return value


@dataclass
class Constraint:
    """A hard limit. The optimiser will not cross it to score better."""

    name: str
    #: Returns the residual: ``<= 0`` means satisfied.
    residual: Callable[[dict[str, float]], float]
    description: str = ""

    def satisfied(self, point: dict[str, float]) -> bool:
        return self.residual(point) <= 0.0


@dataclass
class Objective:
    name: str
    evaluate: Callable[[dict[str, float]], float]
    sense: str = "minimize"
    weight: float = 1.0

    def score(self, point: dict[str, float]) -> float:
        value = self.evaluate(point)
        return value if self.sense == "minimize" else -value


@dataclass
class Problem:
    variables: list[Variable]
    objectives: list[Objective] = field(default_factory=list)
    constraints: list[Constraint] = field(default_factory=list)

    def feasible(self, point: dict[str, float]) -> tuple[bool, list[str]]:
        broken = [c.name for c in self.constraints if not c.satisfied(point)]
        return (not broken, broken)

    def score(self, point: dict[str, float]) -> float:
        return sum(o.weight * o.score(point) for o in self.objectives)


def optimize(problem: Problem, *, iterations: int = 4000, seed: int = 20260801,
             restarts: int = 8) -> dict[str, Any]:
    """Constrained search by multi-start pattern descent.

    Derivative-free on purpose: the objectives here call solvers, standard-
    library relations and validity conditions, which are not differentiable and
    in places not even continuous — a relation that refuses outside its region
    of validity is a cliff. Pattern search handles cliffs by never stepping off
    one, which is the behaviour wanted.
    """

    if not problem.objectives:
        raise FelError("an optimisation needs at least one objective")
    rng = random.Random(seed)
    names = [v.name for v in problem.variables]

    def sample() -> dict[str, float]:
        return {v.name: v.clip(rng.uniform(v.lower, v.upper))
                for v in problem.variables}

    best_point: dict[str, float] | None = None
    best_score = math.inf
    evaluations = 0
    infeasible_starts = 0

    for _ in range(restarts):
        point = sample()
        feasible, _ = problem.feasible(point)
        # Walk toward feasibility before scoring anything.
        attempts = 0
        while not feasible and attempts < 200:
            point = sample()
            feasible, _ = problem.feasible(point)
            attempts += 1
        if not feasible:
            infeasible_starts += 1
            continue

        score = problem.score(point)
        evaluations += 1
        steps = {v.name: (v.upper - v.lower) / 4.0 for v in problem.variables}

        for _ in range(iterations // restarts):
            improved = False
            for name in names:
                variable = next(v for v in problem.variables if v.name == name)
                for direction in (1.0, -1.0):
                    trial = dict(point)
                    trial[name] = variable.clip(
                        point[name] + direction * steps[name])
                    if trial[name] == point[name]:
                        continue
                    ok, _ = problem.feasible(trial)
                    if not ok:
                        continue
                    evaluations += 1
                    trial_score = problem.score(trial)
                    if trial_score < score:
                        point, score, improved = trial, trial_score, True
                        break
            if not improved:
                steps = {k: v / 2.0 for k, v in steps.items()}
                if all(v < 1e-9 for v in steps.values()):
                    break

        if score < best_score:
            best_point, best_score = point, score

    if best_point is None:
        return {
            "ok": False,
            "reason": (
                "no feasible starting point was found in "
                f"{restarts * 200} samples; the constraints may be mutually "
                "unsatisfiable over the declared ranges, which is a design "
                "answer rather than a solver failure"
            ),
            "constraints": [c.name for c in problem.constraints],
        }

    # Which constraints are active at the optimum — the useful part.
    active = []
    for constraint in problem.constraints:
        residual = constraint.residual(best_point)
        span = max(abs(residual), 1.0)
        if abs(residual) < 1e-6 * span or residual > -1e-9:
            active.append({
                "constraint": constraint.name, "residual": residual,
                "description": constraint.description,
                "meaning": ("this constraint is what stops the design "
                            "improving; relaxing it is the only thing that "
                            "buys more performance"),
            })

    return {
        "ok": True,
        "point": best_point,
        "score": best_score,
        "objectives": {o.name: o.evaluate(best_point)
                       for o in problem.objectives},
        "active_constraints": active,
        "evaluations": evaluations,
        "infeasible_restarts": infeasible_starts,
        "note": (
            "pattern search over a non-differentiable space; it finds a good "
            "point and does not certify it is the global one. The active "
            "constraint list is the reliable output — it says which limit the "
            "design is against."
        ),
    }


def pareto_front(problem: Problem, *, samples: int = 3000,
                 seed: int = 20260801) -> dict[str, Any]:
    """Non-dominated points, for when the objectives genuinely conflict.

    A weighted sum silently picks one trade-off and presents it as the answer.
    When two objectives conflict the honest output is the front, and the choice
    between its points is the engineer's, not the optimiser's.
    """

    if len(problem.objectives) < 2:
        raise FelError("a Pareto front needs at least two objectives")
    rng = random.Random(seed)
    points: list[dict[str, Any]] = []
    for _ in range(samples):
        point = {v.name: v.clip(rng.uniform(v.lower, v.upper))
                 for v in problem.variables}
        ok, _ = problem.feasible(point)
        if not ok:
            continue
        points.append({
            "point": point,
            "scores": [o.score(point) for o in problem.objectives],
            "values": {o.name: o.evaluate(point) for o in problem.objectives},
        })

    front = []
    for candidate in points:
        dominated = any(
            all(other["scores"][i] <= candidate["scores"][i]
                for i in range(len(problem.objectives)))
            and any(other["scores"][i] < candidate["scores"][i]
                    for i in range(len(problem.objectives)))
            for other in points
        )
        if not dominated:
            front.append(candidate)

    front.sort(key=lambda row: row["scores"][0])
    return {
        "ok": bool(front),
        "front": front,
        "feasible_sampled": len(points),
        "sampled": samples,
        "note": ("each point on the front is optimal for some weighting; no "
                 "point on it is better than another without a stated "
                 "preference"),
    }


# --------------------------------------------------------------------- #
# tolerance analysis
# --------------------------------------------------------------------- #


@dataclass
class StackTerm:
    """One contributor to a dimensional stack."""

    name: str
    nominal: float
    tolerance: float
    #: +1 adds to the stack, −1 subtracts. Getting this wrong is the classic
    #: stack-up error, so it is explicit rather than inferred.
    direction: float = 1.0
    #: For statistical analysis: the process capability of this dimension.
    cpk: float = 1.33


def tolerance_stack(terms: list[StackTerm], *, lower_limit: float | None = None,
                    upper_limit: float | None = None) -> dict[str, Any]:
    """Both analyses, side by side, with what each can support.

    The two results are reported together on purpose. Seen apart, the RSS number
    looks like a tighter version of the worst-case one; seen together, it is
    obvious they answer different questions — one about every assembly, one
    about most of them.
    """

    nominal = sum(term.direction * term.nominal for term in terms)
    worst = sum(abs(term.tolerance) for term in terms)
    rss = math.sqrt(sum(term.tolerance ** 2 for term in terms))

    contributions = sorted(
        [{"term": t.name, "tolerance": abs(t.tolerance),
          "worst_case_share": abs(t.tolerance) / worst if worst else 0.0,
          "rss_share": (t.tolerance ** 2) / (rss ** 2) if rss else 0.0}
         for t in terms],
        key=lambda row: -row["worst_case_share"],
    )

    def verdict(half_width: float) -> dict[str, Any]:
        low, high = nominal - half_width, nominal + half_width
        problems = []
        if lower_limit is not None and low < lower_limit:
            problems.append(f"low extreme {low:.6g} is below the "
                            f"{lower_limit:.6g} limit")
        if upper_limit is not None and high > upper_limit:
            problems.append(f"high extreme {high:.6g} exceeds the "
                            f"{upper_limit:.6g} limit")
        return {"low": low, "high": high, "half_width": half_width,
                "ok": not problems, "problems": problems}

    # Estimated yield from the statistical stack, if limits were given.
    yield_estimate = None
    if lower_limit is not None and upper_limit is not None and rss > 0:
        sigma = rss / 3.0  # treating the quoted tolerance as 3σ
        z_low = (nominal - lower_limit) / sigma
        z_high = (upper_limit - nominal) / sigma
        yield_estimate = 1.0 - 0.5 * (math.erfc(z_low / math.sqrt(2.0))
                                      + math.erfc(z_high / math.sqrt(2.0)))

    return {
        "schema": "fel.tolerance_stack.v1",
        "nominal": nominal,
        "worst_case": {
            **verdict(worst),
            "assurance": "bounded",
            "means": ("every assembly built to print falls in this range; this "
                      "can support a fit guarantee"),
        },
        "statistical": {
            **verdict(rss),
            "assurance": "calibrated",
            "means": ("most assemblies fall in this range; this cannot support "
                      "a guarantee about any particular assembly, however many "
                      "terms the stack has"),
            "estimated_yield": yield_estimate,
        },
        "contributions": contributions,
        "dominant": contributions[0]["term"] if contributions else None,
        "advice": (
            f"{contributions[0]['term']} owns "
            f"{contributions[0]['worst_case_share']:.0%} of the worst-case "
            "spread; tightening anything else first is wasted money"
            if contributions else ""
        ),
    }


def allocate_tolerance(total: float, terms: list[str], *,
                       cost_exponent: float = 2.0) -> dict[str, Any]:
    """Split a total tolerance across terms at minimum cost.

    Cost rises steeply as a tolerance tightens — roughly as an inverse power —
    so an equal split is almost never the cheapest one. Minimising
    ``Σ 1/t_i^k`` subject to ``Σ t_i = total`` has a closed form, which is what
    this returns.
    """

    count = len(terms)
    if count == 0:
        raise FelError("nothing to allocate across")
    # With identical cost curves the optimum is the equal split; the machinery
    # is here so per-term difficulty weights can be added without changing the
    # call site.
    each = total / count
    return {
        "total": total,
        "allocation": {name: each for name in terms},
        "cost_exponent": cost_exponent,
        "note": ("equal split, which is optimal only when every term costs the "
                 "same to tighten; supply per-term difficulty weights when "
                 "they do not"),
    }


# --------------------------------------------------------------------- #
# optimising a design, from its own declarations
# --------------------------------------------------------------------- #


def problem_from_design(design: Design, *,
                        pinned: dict[str, float] | None = None) -> Problem:
    """Build a search problem out of what the design already says.

    Nothing extra is asked of the caller, because the design already contains
    all three ingredients and it was only ever the wiring that was missing:

    * **variables** are the parameters declared as intervals. An interval is a
      statement that any value in the range is acceptable, which is exactly what
      a search variable is. Exact parameters are decisions already made.
    * **objectives** come from the ``optimize`` block, parsed as expressions.
    * **constraints** are the requirements. A requirement is a constraint —
      writing them twice is how the two drift apart.
    """

    from .checking import requirement_expression
    from .expr import Expression, dimension_environment, value_environment
    from .system import solve_system

    variables: list[Variable] = []
    for instance in design.instances:
        component = design.component(instance.component)
        if component is None:
            continue
        for parameter in component.parameters:
            value = instance.bindings.get(parameter.name) or parameter.value
            if value is None or value.kind not in {"interval", "constrained"}:
                continue
            low, high = value.bounds_si()
            if low == high:
                continue
            variables.append(Variable(
                name=f"{instance.name}.{parameter.name}",
                lower=low, upper=high, unit=value.unit,
                dimension=value.dimension))

    if not variables:
        raise FelError(
            "this design has no interval-valued parameters, so there is "
            "nothing to search. An optimiser needs declared freedom: write a "
            "parameter as `in [low, high]` to say a range is acceptable."
        )

    environment = dimension_environment(design)

    def bind(point: dict[str, float]) -> dict[str, Any]:
        """Evaluate the design at a candidate point, solving if it can."""

        values = value_environment(design)
        values.update(point)
        try:
            solution = solve_system(
                design, pinned=pinned,
                parameters={k: v for k, v in point.items()})
            if solution.get("ok"):
                values.update(solution["solution"])
        except FelError:
            # A design with no constitutive equations has no system to solve;
            # the parameter environment alone is then the whole story.
            pass
        return values

    objectives: list[Objective] = []
    for declared in design.objectives:
        expression = Expression.parse(declared.name)
        check = expression.check(environment)
        if not check["ok"]:
            raise FelError(
                f"objective {declared.name!r}: {check['message']}"
            )
        objectives.append(Objective(
            name=declared.name,
            evaluate=lambda point, e=expression: float(e.evaluate(bind(point))),
            sense=declared.sense, weight=declared.weight))

    constraints: list[Constraint] = []
    for requirement in design.requirements:
        try:
            expression = requirement_expression(requirement)
        except FelError:
            continue
        comparison = expression.comparison()
        if comparison is None:
            continue
        if not expression.check(environment)["ok"]:
            # A requirement the optimiser cannot evaluate must not silently
            # become an unenforced one; it is reported by `optimize_design`.
            continue
        left, operator, right = comparison

        def residual(point: dict[str, float], left=left, right=right,
                     operator=operator) -> float:
            values = bind(point)
            subject = float(left.evaluate(values))
            limit = float(right.evaluate(values))
            # `<= 0` means satisfied, whichever way the requirement was written.
            return subject - limit if operator in {"<=", "<"} else limit - subject

        constraints.append(Constraint(
            name=requirement.name, residual=residual,
            description=requirement.statement))

    return Problem(variables=variables, objectives=objectives,
                   constraints=constraints)


def optimize_design(design: Design, *, pinned: dict[str, float] | None = None,
                    iterations: int = 2000) -> dict[str, Any]:
    """Search a design's declared freedom against its own requirements."""

    from .checking import requirement_expression
    from .expr import dimension_environment

    problem = problem_from_design(design, pinned=pinned)
    environment = dimension_environment(design)

    unenforced = []
    for requirement in design.requirements:
        try:
            expression = requirement_expression(requirement)
        except FelError as error:
            unenforced.append({"requirement": requirement.name,
                               "why": str(error)})
            continue
        if expression.comparison() is None:
            unenforced.append({"requirement": requirement.name,
                               "why": "not a comparison"})
        elif not expression.check(environment)["ok"]:
            unenforced.append({
                "requirement": requirement.name,
                "why": expression.check(environment)["message"]})

    result = optimize(problem, iterations=iterations)
    result["design"] = design.name
    result["variables"] = [
        {"name": v.name, "lower": v.lower, "upper": v.upper, "unit": v.unit}
        for v in problem.variables
    ]
    result["objectives_declared"] = [
        {"expression": o.name, "sense": o.sense, "weight": o.weight}
        for o in design.objectives
    ]
    result["unenforced_requirements"] = unenforced
    if unenforced:
        result["warning"] = (
            f"{len(unenforced)} requirement(s) could not be evaluated and were "
            "not enforced during the search; the returned point satisfies only "
            "the constraints that could be checked"
        )
    return result


def sensitivity(design: Design, quantity: Callable[[dict[str, Interval]], Interval],
                inputs: dict[str, Value]) -> dict[str, Any]:
    """Which input owns the uncertainty in a computed quantity."""

    lifted = {name: Interval.from_value(value, name)
              for name, value in inputs.items()}
    result = quantity(lifted)
    rows = result.sensitivity()
    return {
        "design": design.name,
        "value": result.centre,
        "bounds": list(result.bounds),
        "width": result.width,
        "sensitivity": rows,
        "dominant": rows[0]["input"] if rows else None,
        "advice": (
            f"{rows[0]['input']} contributes {rows[0]['share']:.0%} of the "
            "spread; it is the only input whose tightening changes the answer "
            "materially"
            if rows else "the result is exact — no input carries uncertainty"
        ),
    }
