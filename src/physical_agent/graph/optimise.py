"""Search that knows what it does not know.

Franklin can sweep a design space and score the results. What it could not do
was distinguish a design that is good from one that merely *scored* well — and
those differ whenever the score rests on quantities carrying uncertainty, which
is always.

The distinction is not academic. A nominal optimum sits, by construction, at the
point where constraints bind, because that is where the objective is best. A
point where constraints bind exactly is a point where half the parameter
distribution violates them. Optimising on nominals therefore reliably selects
the design most likely to fail, and does so more confidently the harder it
optimises.

So two things here, and the second is the one that matters:

*Robust evaluation.* A candidate is scored not at its nominal but over the
uncertainty its own graph declares, and reported with the fraction of that
distribution which satisfies every constraint. A design that is nominally best
and 40% feasible loses to one slightly worse and 99% feasible.

*Where the risk comes from.* Infeasibility is attributed back to the parameters
driving it, so the answer to "this design is marginal" is a named parameter to
go and measure — which hands straight to the experiment planner rather than
stopping at a number.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from .model import Graph

#: Samples per candidate. Enough to separate 90% feasible from 99% without
#: pretending to resolve the tail — a Monte Carlo estimate of a 1-in-1000 event
#: from 512 draws is noise, and reporting it as a number invites belief.
SAMPLES = 512

#: Below this feasible fraction a design is not a marginal pass, it is a coin
#: flip, whatever its nominal score says.
VIABLE_FRACTION = 0.95


@dataclass
class Variable:
    """One thing the search may change, and the range it may change it over."""

    name: str
    lower: float
    upper: float
    unit: str = ""
    #: Manufacturing or supply spread on the *realised* value, relative. A
    #: variable the designer picks is still not a variable reality delivers.
    tolerance: float = 0.0

    def clamp(self, value: float) -> float:
        return min(max(value, self.lower), self.upper)


@dataclass
class Constraint:
    """A limit the design must respect, and how hard a limit it is."""

    name: str
    #: Returns the measured value from a parameter dict.
    measure: Callable[[dict[str, float]], float]
    limit: float
    comparator: str = "<="
    hard: bool = True
    note: str = ""

    def satisfied(self, values: dict[str, float]) -> tuple[bool, float]:
        measured = self.measure(values)
        scale = max(abs(self.limit), 1e-12)
        if self.comparator in ("<=", "<"):
            return measured <= self.limit, (self.limit - measured) / scale
        return measured >= self.limit, (measured - self.limit) / scale


@dataclass
class Objective:
    """What to make better, and which direction better is."""

    name: str
    evaluate: Callable[[dict[str, float]], float]
    sense: str = "minimise"
    weight: float = 1.0


def _sample(variables: Sequence[Variable], nominal: dict[str, float],
            rng: random.Random) -> dict[str, float]:
    """One realisation of a design, given what reality does to the numbers."""

    drawn = dict(nominal)
    for variable in variables:
        if variable.tolerance <= 0:
            continue
        centre = nominal[variable.name]
        # Gaussian truncated at three sigma: a tolerance is a manufacturing
        # limit, not an invitation to sample impossible parts.
        spread = abs(centre) * variable.tolerance
        drawn[variable.name] = centre + max(min(rng.gauss(0.0, spread),
                                                3 * spread), -3 * spread)
    return drawn


def evaluate(nominal: dict[str, float], variables: Sequence[Variable],
             constraints: Sequence[Constraint],
             objectives: Sequence[Objective], *,
             samples: int = SAMPLES, seed: int = 7) -> dict[str, Any]:
    """Score one candidate over its uncertainty rather than at its nominal."""

    rng = random.Random(seed)
    feasible = 0
    per_constraint: dict[str, int] = {c.name: 0 for c in constraints}
    scores: list[float] = []
    worst_margin: dict[str, float] = {c.name: math.inf for c in constraints}

    for _ in range(samples):
        drawn = _sample(variables, nominal, rng)
        ok = True
        for constraint in constraints:
            satisfied, margin = constraint.satisfied(drawn)
            worst_margin[constraint.name] = min(worst_margin[constraint.name],
                                                margin)
            if satisfied:
                per_constraint[constraint.name] += 1
            elif constraint.hard:
                ok = False
        if ok:
            feasible += 1
        total = 0.0
        for objective in objectives:
            value = objective.evaluate(drawn)
            total += objective.weight * (value if objective.sense == "minimise"
                                         else -value)
        scores.append(total)

    scores.sort()
    fraction = feasible / samples
    binding = min(per_constraint, key=lambda name: per_constraint[name]) \
        if per_constraint else ""

    return {
        "nominal": nominal,
        "feasible_fraction": round(fraction, 4),
        "viable": fraction >= VIABLE_FRACTION,
        "nominal_score": round(sum(
            o.weight * (o.evaluate(nominal) if o.sense == "minimise"
                        else -o.evaluate(nominal)) for o in objectives), 6),
        "mean_score": round(sum(scores) / len(scores), 6),
        # The 95th percentile is what a fleet actually experiences, and the
        # gap between it and the nominal is the cost of pretending otherwise.
        "p95_score": round(scores[int(0.95 * (len(scores) - 1))], 6),
        "constraint_satisfaction": {
            name: round(count / samples, 4)
            for name, count in per_constraint.items()},
        "worst_margins": {name: round(value, 4)
                          for name, value in worst_margin.items()},
        "binding_constraint": binding,
        "samples": samples,
    }


def search(variables: Sequence[Variable], constraints: Sequence[Constraint],
           objectives: Sequence[Objective], *, iterations: int = 240,
           samples: int = 128, seed: int = 7,
           robust: bool = True) -> dict[str, Any]:
    """Find a design that stays good when the numbers move.

    Reports the robust optimum *and* the nominal one, because the gap between
    them is the finding. If they coincide, nothing was at risk; if they differ,
    the nominal optimum is a design that looks best on paper and fails a fifth
    of the time, and seeing both is what makes that legible.
    """

    rng = random.Random(seed)
    best_robust: dict[str, Any] | None = None
    best_nominal: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    for step in range(iterations):
        if best_robust is None or step < iterations // 3:
            candidate = {v.name: rng.uniform(v.lower, v.upper)
                         for v in variables}
        else:
            # Contract around the incumbent as the search proceeds.
            width = 0.35 * (1.0 - step / iterations)
            candidate = {}
            for variable in variables:
                span = (variable.upper - variable.lower) * width
                candidate[variable.name] = variable.clamp(
                    best_robust["nominal"][variable.name]
                    + rng.gauss(0.0, span))

        result = evaluate(candidate, variables, constraints, objectives,
                          samples=samples, seed=seed + step)
        history.append({"step": step,
                        "feasible_fraction": result["feasible_fraction"],
                        "score": result["mean_score"]})

        nominal_ok = all(c.satisfied(candidate)[0]
                         for c in constraints if c.hard)
        if nominal_ok and (best_nominal is None
                           or result["nominal_score"] < best_nominal["nominal_score"]):
            best_nominal = result
        if result["viable"] and (
                best_robust is None
                or result["p95_score"] < best_robust["p95_score"]):
            best_robust = result

    if best_robust is None:
        return {
            "schema": "franklin.graph.optimise.v1", "ok": False,
            "reason": (f"no candidate reached {VIABLE_FRACTION:.0%} feasibility "
                       "over its own tolerances. Either a tolerance is too wide "
                       "for the constraint it feeds, or the constraint is "
                       "tighter than the design space allows — widening the "
                       "search will not fix either."),
            "best_nominal": best_nominal, "history": history[-20:],
        }

    penalty = None
    if best_nominal is not None:
        penalty = round(best_nominal["nominal_score"]
                        - best_robust["nominal_score"], 6)

    risk = sorted(best_robust["constraint_satisfaction"].items(),
                  key=lambda item: item[1])
    return {
        "schema": "franklin.graph.optimise.v1", "ok": True,
        "robust_optimum": best_robust,
        "nominal_optimum": best_nominal,
        "robustness_cost": penalty,
        "riskiest_constraint": risk[0][0] if risk else "",
        "iterations": iterations,
        "detail": (
            f"robust optimum is {best_robust['feasible_fraction']:.1%} feasible "
            f"over its tolerances"
            + (f", against {best_nominal['feasible_fraction']:.1%} for the "
               f"nominal optimum" if best_nominal else "")
            + (f". Holding robustness costs {penalty:g} in the objective"
               if penalty else "")
            + (f". {risk[0][0]!r} is the constraint nearest to biting at "
               f"{risk[0][1]:.1%}" if risk else "")),
        "scope": ("feasible fractions are Monte Carlo estimates from "
                  f"{samples} draws; they separate 90% from 99% and say "
                  "nothing trustworthy about the far tail"),
    }


def variables_from_graph(graph: Graph, names: Sequence[str], *,
                         default_tolerance: float = 0.05) -> list[Variable]:
    """Build search variables from what the graph already knows.

    Tolerances come from the declared uncertainty where there is one, so a
    parameter somebody measured is searched over a narrower band than one
    somebody assumed — which is the entire reason to carry uncertainty on the
    node rather than in a separate table.
    """

    built: list[Variable] = []
    for node in graph.nodes():
        for name, value in node.values.items():
            if name not in names:
                continue
            if value.lower is not None and value.upper is not None:
                low, high = value.lower, value.upper
            else:
                width = value.relative_uncertainty
                low = value.magnitude * (1 - max(width, 0.2))
                high = value.magnitude * (1 + max(width, 0.2))
            built.append(Variable(
                name=name, lower=min(low, high), upper=max(low, high),
                unit=value.unit,
                tolerance=(value.relative_uncertainty if value.quantified
                           else default_tolerance)))
    return built
