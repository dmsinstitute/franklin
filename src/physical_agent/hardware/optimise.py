"""Search through constructible designs — the half of engineering Franklin lacked.

The harness Franklin runs under states the thesis plainly: engineering is
*search through constructible designs* plus *reasoning under constraints* plus
*empirical correction*. Franklin had the second in depth — thirty-odd checkers
that reject a candidate and say by how much — and the third in the prediction
ledger. It had nothing for the first. ``sweep_design`` moved one parameter of
one of two hard-coded sample builders. Everything else was a human proposing
candidates one at a time and a machine grading them.

That asymmetry shows up as a specific failure: a designer settles on the first
candidate that passes. Passing is not a ranking. A bracket that passes at 340 g
tells you nothing about the 180 g bracket that also passes, and the checkers
will never volunteer it.

What this does
--------------
Surrogate-assisted search, because the evaluations are physics solves that cost
seconds each and a genetic algorithm that wants ten thousand of them is not
usable. A space-filling sample, an RBF fit to each output, an infill point
chosen by optimising the surrogate under the surrogate's own constraint
predictions, and then a *real* evaluation there. The surrogate proposes; the
solver disposes.

Three things it reports that a bare optimiser does not, all of them from the
engineering loop rather than from optimisation theory:

**Which constraints actually shape the design.** A requirement no candidate
ever violated is not protecting you; it is noise in the specification, and
knowing that is worth more than the optimum. A requirement every candidate
violated means the concept is wrong and no amount of tuning inside this box
will fix it — the answer is to change the architecture, and an optimiser that
returns "the least infeasible point" instead of saying so is lying.

**Which variables matter.** Reported as elasticity — a 10% change in this
variable moves that output by so many percent — because that is the form a
designer can act on.

**What it did not search.** The box, the discretisation, and the fact that the
answer inherits every error in the model that produced it.

What it is not
--------------
Not a global optimiser. An RBF surrogate over a handful of samples in more than
about eight dimensions is an interpolation of noise, and this refuses rather
than pretending. Not a substitute for a concept: search moves a design within
an architecture, and the largest wins in engineering come from changing the
architecture, which is not in this box.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Callable, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

#: Above this many variables an RBF surrogate over an affordable sample is
#: fitting noise. Refusing is more useful than a confident wrong answer.
MAX_VARIABLES = 8

#: Sample points before the surrogate is trusted at all, as a multiple of the
#: number of variables. Below this the fit has no support.
INITIAL_SAMPLE_PER_VARIABLE = 6

#: How hard the infill search is pushed away from points already evaluated.
#: An RBF has no variance to exploit, so exploration has to be bought with an
#: explicit distance bonus.
EXPLORATION_WEIGHT = 0.15


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class Variable(BaseModel):
    """One thing the search is allowed to change."""

    model_config = ConfigDict(extra="forbid")

    name: str
    low: float = 0.0
    high: float = 1.0
    #: When set, the variable takes only these values. A bearing bore or a
    #: motor frame size is not continuous, and rounding a continuous optimum
    #: to the nearest catalogue part usually lands outside the feasible set.
    choices: list[float] | None = None
    unit: str = ""
    #: What the designer believes this controls. Carried through so the
    #: sensitivity report can be read against the intent.
    drives: str = ""

    @gated("physical_agent.hardware.optimise.Variable.clamp")
    def clamp(self, value: float) -> float:
        if self.choices:
            return min(self.choices, key=lambda option: abs(option - value))
        return float(min(max(value, self.low), self.high))

    @property
    def span(self) -> float:
        if self.choices:
            return max(self.choices) - min(self.choices)
        return self.high - self.low


class Requirement(BaseModel):
    """A limit a candidate must respect to count as a design at all."""

    model_config = ConfigDict(extra="forbid")

    name: str
    #: ``at_most`` means the measured value must not exceed the limit.
    sense: Literal["at_most", "at_least"]
    limit: float
    unit: str = ""

    def residual(self, value: float) -> float:
        """How far short, in the measured unit. Positive means violated."""

        return (
            value - self.limit if self.sense == "at_most" else self.limit - value
        )

    def satisfied(self, value: float) -> bool:
        return self.residual(value) <= 0.0


class Objective(BaseModel):
    """Something to push on, once the requirements are met."""

    model_config = ConfigDict(extra="forbid")

    name: str
    sense: Literal["minimise", "maximise"]
    unit: str = ""

    def signed(self, value: float) -> float:
        return value if self.sense == "minimise" else -value


class Candidate(BaseModel):
    """One evaluated design."""

    model_config = ConfigDict(extra="forbid")

    values: dict[str, float]
    measured: dict[str, float]
    feasible: bool
    #: Worst violated requirement, and by how much. Empty when feasible.
    violations: dict[str, float] = Field(default_factory=dict)
    #: Where the point came from: the initial sample, or which infill round.
    origin: str = "sample"
    failed: str = ""


class SearchReport(BaseModel):
    """What the search found, and what it did not look at."""

    model_config = ConfigDict(extra="forbid")

    evaluations: int
    feasible_count: int
    best: Candidate | None = None
    pareto: list[Candidate] = Field(default_factory=list)
    #: Per requirement: never binding, always violated, or active at the best.
    constraint_activity: dict[str, dict[str, Any]] = Field(default_factory=dict)
    #: Per variable and output: percent change in the output per ten percent
    #: change in the variable.
    elasticity: dict[str, dict[str, float]] = Field(default_factory=dict)
    #: How much the best candidate improved on the best feasible point in the
    #: initial sample. Small means the sample was already good and the search
    #: earned little; that is worth admitting.
    improvement_over_sample: float | None = None
    infeasible_everywhere: bool = False
    warnings: list[str] = Field(default_factory=list)
    box: dict[str, list[float]] = Field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["not_included"] = [
            "anything outside the box that was searched; the optimum found is "
            "an optimum of this box and often sits on its edge, which means "
            "the box was the binding constraint",
            "the architecture. Search moves a design within a concept and the "
            "largest wins come from changing the concept",
            "model error. Every number here is as right as the evaluation "
            "behind it and no righter",
            "interactions the surrogate could not see between the samples it "
            "was given",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def _latin_hypercube(count: int, variables: list[Variable], seed: int) -> np.ndarray:
    """A space-filling start. Better than random, cheaper than a full grid."""

    rng = np.random.default_rng(seed)
    dimension = len(variables)
    sample = np.zeros((count, dimension))
    for index in range(dimension):
        # One point per stratum, in a shuffled order per dimension. That is
        # what makes it space-filling rather than merely random.
        cuts = (rng.permutation(count) + rng.random(count)) / count
        sample[:, index] = cuts
    for index, variable in enumerate(variables):
        if variable.choices:
            options = sorted(variable.choices)
            picks = np.clip(
                (sample[:, index] * len(options)).astype(int), 0, len(options) - 1
            )
            sample[:, index] = np.asarray(options)[picks]
        else:
            sample[:, index] = variable.low + sample[:, index] * (
                variable.high - variable.low
            )
    return sample


def _normalise(points: np.ndarray, variables: list[Variable]) -> np.ndarray:
    scaled = np.empty_like(points, dtype=float)
    for index, variable in enumerate(variables):
        span = variable.span or 1.0
        base = min(variable.choices) if variable.choices else variable.low
        scaled[:, index] = (points[:, index] - base) / span
    return scaled


def _fit(points: np.ndarray, values: np.ndarray):
    """An RBF through the evaluated points, or None when it cannot be fitted."""

    from scipy.interpolate import RBFInterpolator

    if len(points) < 3 or not np.all(np.isfinite(values)):
        return None
    spread = float(np.ptp(values))
    if spread <= 0:
        constant = float(values[0])
        return lambda query: np.full(len(query), constant)
    try:
        # A smoothing term, because the evaluations are solver output and an
        # exact interpolant through solver noise oscillates between samples.
        model = RBFInterpolator(
            points, values, kernel="thin_plate_spline", smoothing=1e-8 * spread
        )
    except Exception:
        return None
    return model


@gated("physical_agent.hardware.optimise.search")
def search(
    evaluate: Callable[[dict[str, float]], dict[str, float]],
    variables: list[Variable],
    *,
    objectives: list[Objective],
    requirements: list[Requirement] | None = None,
    budget: int = 60,
    seed: int = 0,
    initial: int | None = None,
) -> SearchReport:
    """Search the box for the best design that meets every requirement.

    ``evaluate`` takes a dict of variable values and returns a dict of named
    measurements. Whatever it does inside — a solver, a checker, a lookup — is
    the model, and the search is only ever as good as it.

    An evaluation that raises is recorded as a failed candidate rather than
    killing the run. A design space usually contains combinations that are not
    geometrically constructible at all, and those are information: they are
    reported, and the surrogate is not fitted through them.
    """

    requirements = list(requirements or [])
    warnings: list[str] = []

    if not variables:
        raise ValueError("a search needs at least one variable")
    if not objectives:
        raise ValueError(
            "a search needs an objective; without one every feasible point is "
            "as good as every other and the answer is the first one found"
        )
    if len(variables) > MAX_VARIABLES:
        raise ValueError(
            f"{len(variables)} variables is past what a surrogate over an "
            f"affordable sample can support (limit {MAX_VARIABLES}). Fix the "
            "ones a hand calculation already decides, or split the problem — "
            "fitting this many from tens of points interpolates noise and "
            "returns it with a straight face"
        )

    names = [variable.name for variable in variables]
    minimum_initial = INITIAL_SAMPLE_PER_VARIABLE * len(variables)
    initial = initial or min(max(minimum_initial, 8), max(budget // 2, 8))
    if budget < initial + 4:
        budget = initial + 4
        warnings.append(
            f"the budget was raised to {budget}: below the initial sample plus "
            "a few infill points there is nothing for the surrogate to do"
        )

    evaluated: list[Candidate] = []
    seen: dict[tuple, Candidate] = {}

    def _run(values: dict[str, float], origin: str) -> Candidate:
        key = tuple(round(values[name], 12) for name in names)
        if key in seen:
            return seen[key]
        try:
            measured = {
                str(name): float(value) for name, value in evaluate(values).items()
            }
            failed = ""
        except Exception as error:
            measured = {}
            failed = f"{type(error).__name__}: {error}"

        violations: dict[str, float] = {}
        for requirement in requirements:
            if requirement.name not in measured:
                violations[requirement.name] = math.inf
                continue
            residual = requirement.residual(measured[requirement.name])
            if residual > 0:
                violations[requirement.name] = residual

        candidate = Candidate(
            values=dict(values),
            measured=measured,
            feasible=(not failed) and not violations,
            violations=violations,
            origin=origin,
            failed=failed,
        )
        seen[key] = candidate
        evaluated.append(candidate)
        return candidate

    # -- the space-filling start ----------------------------------------- #
    sample = _latin_hypercube(initial, variables, seed)
    for row in sample:
        _run(
            {name: variables[index].clamp(row[index]) for index, name in enumerate(names)},
            "sample",
        )

    sample_best = _best_of(evaluated, objectives)

    # -- surrogate-driven infill ------------------------------------------ #
    rng = np.random.default_rng(seed + 1)
    round_index = 0
    while len(evaluated) < budget:
        round_index += 1
        usable = [item for item in evaluated if not item.failed]
        if len(usable) < 4:
            warnings.append(
                "too few evaluations succeeded to fit a surrogate; the search "
                "fell back to sampling. Look at the failures — a design space "
                "where most points cannot be built is the wrong box"
            )
            row = _latin_hypercube(1, variables, seed + 100 + round_index)[0]
            _run(
                {
                    name: variables[index].clamp(row[index])
                    for index, name in enumerate(names)
                },
                f"fallback-{round_index}",
            )
            continue

        points = np.array([[item.values[name] for name in names] for item in usable])
        scaled = _normalise(points, variables)

        outputs = sorted({key for item in usable for key in item.measured})
        models = {}
        for output in outputs:
            column = np.array(
                [item.measured.get(output, np.nan) for item in usable], dtype=float
            )
            if np.any(~np.isfinite(column)):
                continue
            model = _fit(scaled, column)
            if model is not None:
                models[output] = model

        primary = objectives[0]
        if primary.name not in models:
            warnings.append(
                f"the objective {primary.name!r} could not be surrogated; "
                "sampling instead"
            )
            row = _latin_hypercube(1, variables, seed + 200 + round_index)[0]
            _run(
                {
                    name: variables[index].clamp(row[index])
                    for index, name in enumerate(names)
                },
                f"fallback-{round_index}",
            )
            continue

        def merit(query_scaled: np.ndarray) -> np.ndarray:
            """Objective plus a penalty for predicted violation, minus a bonus
            for being far from anything already evaluated."""

            value = np.zeros(len(query_scaled))
            for objective in objectives:
                model = models.get(objective.name)
                if model is None:
                    continue
                predicted = np.asarray(model(query_scaled), dtype=float)
                spread = np.ptp(predicted) or 1.0
                value += objective.signed(predicted) / spread

            for requirement in requirements:
                model = models.get(requirement.name)
                if model is None:
                    continue
                predicted = np.asarray(model(query_scaled), dtype=float)
                residual = np.array(
                    [requirement.residual(float(item)) for item in predicted]
                )
                reference = abs(requirement.limit) or 1.0
                # A steep, one-sided penalty: predicted violations are pushed
                # out of the search rather than traded against the objective.
                value += 12.0 * np.maximum(residual / reference, 0.0)

            distance = np.min(
                np.linalg.norm(
                    query_scaled[:, None, :] - scaled[None, :, :], axis=2
                ),
                axis=1,
            )
            return value - EXPLORATION_WEIGHT * distance

        # Multi-start on the surrogate. It is free compared with a real
        # evaluation, so throw points at it rather than trusting one descent.
        trials = rng.random((4000, len(variables)))
        scores = merit(trials)
        best_scaled = trials[int(np.argmin(scores))]

        proposal = {}
        for index, variable in enumerate(variables):
            base = min(variable.choices) if variable.choices else variable.low
            proposal[names[index]] = variable.clamp(
                base + best_scaled[index] * (variable.span or 1.0)
            )
        before = len(evaluated)
        _run(proposal, f"infill-{round_index}")
        if len(evaluated) == before:
            # The surrogate proposed a point already evaluated: it has
            # converged on what it knows. Spend the rest exploring.
            row = _latin_hypercube(1, variables, seed + 300 + round_index)[0]
            _run(
                {
                    name: variables[index].clamp(row[index])
                    for index, name in enumerate(names)
                },
                f"explore-{round_index}",
            )

    # -- what it found ---------------------------------------------------- #
    best = _best_of(evaluated, objectives)
    feasible = [item for item in evaluated if item.feasible]

    report = SearchReport(
        evaluations=len(evaluated),
        feasible_count=len(feasible),
        best=best,
        pareto=_pareto(feasible, objectives) if len(objectives) > 1 else [],
        constraint_activity=_activity(evaluated, requirements, best),
        elasticity=_elasticity(evaluated, variables, objectives, requirements),
        infeasible_everywhere=(not feasible),
        warnings=warnings,
        box={
            variable.name: (
                sorted(variable.choices)
                if variable.choices
                else [variable.low, variable.high]
            )
            for variable in variables
        },
    )

    if best is not None and sample_best is not None:
        objective = objectives[0]
        start = sample_best.measured.get(objective.name)
        end = best.measured.get(objective.name)
        if start is not None and end is not None and start != 0:
            report.improvement_over_sample = abs((end - start) / start)
            if report.improvement_over_sample < 0.01:
                report.warnings.append(
                    "the infill improved on the initial sample by under one "
                    "percent. Either the space is flat near the optimum — in "
                    "which case stop tuning and spend the margin elsewhere — "
                    "or the surrogate is not learning and the budget was wasted"
                )

    failures = [item for item in evaluated if item.failed]
    if failures:
        report.warnings.append(
            f"{len(failures)} of {len(evaluated)} candidates could not be "
            f"evaluated at all, the first being: {failures[0].failed}"
        )

    if report.infeasible_everywhere and evaluated:
        worst = min(
            (item for item in evaluated if not item.failed),
            key=lambda item: sum(item.violations.values()),
            default=None,
        )
        report.warnings.append(
            "no candidate in this box met every requirement. That is a "
            "statement about the concept, not about the search: the closest "
            "miss was "
            + (
                ", ".join(
                    f"{name} over by {value:.4g}"
                    for name, value in (worst.violations if worst else {}).items()
                )
                or "unknown"
            )
            + ". Widen the box, relax a requirement and say which, or change "
            "the architecture"
        )

    if best is not None:
        edges = [
            variable.name
            for variable in variables
            if not variable.choices
            and variable.span > 0
            and min(
                abs(best.values[variable.name] - variable.low),
                abs(best.values[variable.name] - variable.high),
            )
            < 0.02 * variable.span
        ]
        if edges:
            report.warnings.append(
                "the best candidate sits on the edge of the box in "
                + ", ".join(edges)
                + ". The bound is doing the work an optimum should; widen it "
                "and the answer will move"
            )

    return report


def _best_of(
    candidates: list[Candidate], objectives: list[Objective]
) -> Candidate | None:
    feasible = [item for item in candidates if item.feasible]
    if not feasible:
        return None
    primary = objectives[0]

    def key(item: Candidate) -> float:
        value = item.measured.get(primary.name)
        return primary.signed(value) if value is not None else math.inf

    return min(feasible, key=key)


def _pareto(
    candidates: list[Candidate], objectives: list[Objective]
) -> list[Candidate]:
    """Non-dominated set. What you can have, once you stop pretending one
    number summarises a machine."""

    front: list[Candidate] = []
    for item in candidates:
        mine = [
            objective.signed(item.measured.get(objective.name, math.inf))
            for objective in objectives
        ]
        dominated = False
        for other in candidates:
            if other is item:
                continue
            theirs = [
                objective.signed(other.measured.get(objective.name, math.inf))
                for objective in objectives
            ]
            if all(a <= b for a, b in zip(theirs, mine)) and any(
                a < b for a, b in zip(theirs, mine)
            ):
                dominated = True
                break
        if not dominated:
            front.append(item)
    return front


def _activity(
    candidates: list[Candidate],
    requirements: list[Requirement],
    best: Candidate | None,
) -> dict[str, dict[str, Any]]:
    """Which requirements shaped the design, and which were decoration.

    The most useful output here and the one an optimiser normally omits. A
    requirement nothing ever violated is not protecting the design; it is a
    line in a specification that costs nothing to keep and tells you nothing.
    A requirement everything violated means the concept cannot work and the
    answer is a different architecture, not a better search.
    """

    usable = [item for item in candidates if not item.failed]
    activity: dict[str, dict[str, Any]] = {}
    for requirement in requirements:
        values = [
            item.measured[requirement.name]
            for item in usable
            if requirement.name in item.measured
        ]
        if not values:
            activity[requirement.name] = {
                "verdict": "never measured",
                "detail": (
                    "the evaluation never returned this name, so the "
                    "requirement was not checked at all"
                ),
            }
            continue

        violated = sum(1 for value in values if not requirement.satisfied(value))
        share = violated / len(values)
        margin_at_best = None
        binding = False
        if best is not None and requirement.name in best.measured:
            margin_at_best = -requirement.residual(best.measured[requirement.name])
            reference = abs(requirement.limit) or 1.0
            binding = abs(margin_at_best) < 0.02 * reference

        if share == 0.0:
            verdict = "never binding"
            detail = (
                f"no candidate came close: the worst was "
                f"{max(values) if requirement.sense == 'at_most' else min(values):.4g} "
                f"against a limit of {requirement.limit:.4g}. This requirement "
                "is not shaping the design and could be dropped from the "
                "search without changing the answer"
            )
        elif share == 1.0:
            verdict = "always violated"
            detail = (
                "every candidate in the box failed this. Tuning will not fix "
                "it — either the requirement or the architecture has to change"
            )
        elif binding:
            verdict = "active at the optimum"
            detail = (
                "the best design sits on this limit, so it is what stopped the "
                "objective going further. Relaxing it buys the most"
            )
        else:
            verdict = "sometimes binding"
            detail = (
                f"{share:.0%} of candidates violated it, but the best design "
                f"has {margin_at_best:.4g} of margin, so something else is "
                "binding"
            )

        activity[requirement.name] = {
            "verdict": verdict,
            "violated_fraction": share,
            "margin_at_best": margin_at_best,
            "limit": requirement.limit,
            "unit": requirement.unit,
            "detail": detail,
        }
    return activity


def _elasticity(
    candidates: list[Candidate],
    variables: list[Variable],
    objectives: list[Objective],
    requirements: list[Requirement],
) -> dict[str, dict[str, float]]:
    """Percent change in each output per ten percent change in each variable.

    Reported as elasticity rather than as a partial derivative because that is
    the form a designer acts on: "ten percent more arm and the mass goes up
    eight percent" is a decision, and a gradient in kilograms per metre is a
    conversion exercise first.

    Estimated by least squares in log space over the evaluated points, which
    needs no extra evaluations and is honest about being a global average of a
    surface that is not a power law.
    """

    usable = [item for item in candidates if not item.failed]
    outputs = [objective.name for objective in objectives] + [
        requirement.name for requirement in requirements
    ]
    result: dict[str, dict[str, float]] = {}
    if len(usable) < len(variables) + 2:
        return result

    for output in dict.fromkeys(outputs):
        rows = [
            item
            for item in usable
            if output in item.measured
            and item.measured[output] > 0
            and all(item.values[variable.name] > 0 for variable in variables)
        ]
        if len(rows) < len(variables) + 2:
            continue
        design = np.column_stack(
            [
                np.log([item.values[variable.name] for item in rows])
                for variable in variables
            ]
            + [np.ones(len(rows))]
        )
        response = np.log([item.measured[output] for item in rows])
        try:
            coefficients, *_ = np.linalg.lstsq(design, response, rcond=None)
        except np.linalg.LinAlgError:
            continue
        result[output] = {
            variable.name: float(coefficients[index] * 10.0)
            for index, variable in enumerate(variables)
        }
    return result


__all__ = [
    "EXPLORATION_WEIGHT",
    "INITIAL_SAMPLE_PER_VARIABLE",
    "MAX_VARIABLES",
    "Candidate",
    "Objective",
    "Requirement",
    "SearchReport",
    "Variable",
    "search",
]
