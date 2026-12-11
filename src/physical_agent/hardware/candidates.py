"""Generate several designs, score them under constraints, keep the reasons.

Step 2 of the engineering loop — *generate candidate solutions* — had no
general tool. ``sweep_design`` varies parameters on one design and the aerial
sizer enumerates 4416 powertrains, but neither is available to an agent working
on an arbitrary subproblem, so in practice a single candidate got authored and
then defended. One candidate is a commitment, not a choice.

What this module adds is small on purpose: a caller supplies a way to build a
candidate from a parameter set and a way to evaluate one, and gets back every
candidate ranked, each carrying the constraints it violated.

The rejected candidates are the point. A search that returns only its winner
throws away the shape of the design space — which constraint was binding, how
close the runner-up was, whether the whole family fails for one reason. That
information is what tells you to change the topology rather than the numbers,
and re-deriving it costs another full sweep.

Determinism is a requirement rather than a nicety: the parameter grid is
enumerated in sorted order, ties break on the candidate id, and the report
hashes. The same search run twice ranks the same way, so a design decision can
be replayed and argued with.

This does not choose for you. ``rank`` orders by feasibility first and then by
whatever objective the caller passed; a feasible candidate always outranks an
infeasible one regardless of objective, because a design that violates a
constraint is not a cheaper design, it is not a design.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import product
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class Violation(BaseModel):
    """One constraint a candidate failed, in the typed-fault shape."""

    model_config = ConfigDict(extra="forbid")

    code: str
    detail: str = ""
    measured: float | None = None
    required: float | None = None

    @property
    def residual(self) -> float | None:
        """How far short. The number that says adjust or abandon."""

        if self.measured is None or self.required is None:
            return None
        return self.measured - self.required

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["residual"] = self.residual
        return payload


class Candidate(BaseModel):
    """One design in the space, and how it did."""

    model_config = ConfigDict(extra="forbid")

    id: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    feasible: bool = False
    #: Lower is better. Only compared among feasible candidates.
    objective: float | None = None
    objective_name: str = ""
    violations: list[Violation] = Field(default_factory=list)
    detail: dict[str, Any] = Field(default_factory=dict)
    #: Set when the candidate could not be built or evaluated at all, which is
    #: different from being evaluated and rejected.
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["violations"] = [item.as_dict() for item in self.violations]
        return payload


class SearchReport(BaseModel):
    """Every candidate considered, ranked, with the reasons."""

    model_config = ConfigDict(extra="forbid")

    name: str = "candidate search"
    objective_name: str = ""
    candidates: list[Candidate] = Field(default_factory=list)
    evaluated: int = 0
    physical_validation: bool = False
    fidelity: str = "deterministic_enumeration_of_supplied_space"

    @property
    def feasible(self) -> list[Candidate]:
        return [item for item in self.candidates if item.feasible]

    @property
    def best(self) -> Candidate | None:
        return self.feasible[0] if self.feasible else None

    @property
    def binding_constraints(self) -> dict[str, int]:
        """Which constraints did the rejecting, and how often.

        The most useful single line in the report: when one code accounts for
        nearly every rejection, the parameter space is not the problem.
        """

        counts: dict[str, int] = {}
        for candidate in self.candidates:
            for violation in candidate.violations:
                counts[violation.code] = counts.get(violation.code, 0) + 1
        return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["candidates"] = [item.as_dict() for item in self.candidates]
        payload["feasible_count"] = len(self.feasible)
        payload["binding_constraints"] = self.binding_constraints
        best = self.best
        payload["best"] = best.as_dict() if best else None
        payload["artifact_sha256"] = _sha256(payload)
        return payload


def parameter_grid(space: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Every combination in ``space``, enumerated deterministically.

    Keys are sorted and values are taken in the order given, so the same space
    always produces the same sequence — which is what lets a search be replayed
    and a candidate id mean something.
    """

    if not space:
        return [{}]
    keys = sorted(space)
    for key in keys:
        if not len(space[key]):
            raise ValueError(f"parameter {key!r} has no values to search over")
    return [dict(zip(keys, values, strict=True)) for values in product(*(space[k] for k in keys))]


def _as_violation(item: Any) -> Violation:
    if isinstance(item, Violation):
        return item
    if isinstance(item, Mapping):
        return Violation(
            code=str(item.get("code") or "constraint"),
            detail=str(item.get("detail") or ""),
            measured=item.get("measured"),
            required=item.get("required"),
        )
    return Violation(code="constraint", detail=str(item))


@gated("physical_agent.hardware.candidates.search")
def search(
    space: Mapping[str, Sequence[Any]],
    evaluate: Callable[[dict[str, Any]], Any],
    *,
    name: str = "candidate search",
    objective_name: str = "objective",
    limit: int = 0,
) -> SearchReport:
    """Enumerate the space, evaluate each point, rank the results.

    ``evaluate`` receives one parameter dict and returns either a mapping or an
    object exposing ``violations`` (iterable), ``objective`` (float or None)
    and optionally ``detail``. Raising is allowed and is recorded as an error
    against that candidate rather than ending the search: one unbuildable
    combination should not discard the rest of the sweep.

    ``limit`` caps how many points are evaluated, applied after enumeration so
    the truncation is deterministic too.
    """

    points = parameter_grid(space)
    if limit > 0:
        points = points[:limit]

    candidates: list[Candidate] = []
    for index, parameters in enumerate(points):
        candidate_id = f"c{index:04d}_{_sha256(parameters)[:8]}"
        try:
            outcome = evaluate(dict(parameters))
        except Exception as exc:
            candidates.append(
                Candidate(
                    id=candidate_id,
                    parameters=dict(parameters),
                    feasible=False,
                    objective_name=objective_name,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue

        if isinstance(outcome, Mapping):
            raw_violations: Iterable[Any] = outcome.get("violations") or []
            objective = outcome.get("objective")
            detail = dict(outcome.get("detail") or {})
        else:
            raw_violations = getattr(outcome, "violations", None) or []
            objective = getattr(outcome, "objective", None)
            detail = dict(getattr(outcome, "detail", None) or {})

        violations = [_as_violation(item) for item in raw_violations]
        value = None
        if objective is not None:
            value = float(objective)
            if not math.isfinite(value):
                violations.append(
                    Violation(
                        code="objective_not_finite",
                        detail="the objective did not evaluate to a finite number",
                    )
                )
                value = None
        candidates.append(
            Candidate(
                id=candidate_id,
                parameters=dict(parameters),
                feasible=not violations,
                objective=value,
                objective_name=objective_name,
                violations=violations,
                detail=detail,
            )
        )

    # Feasible first, then objective ascending, then id. A candidate with no
    # objective sorts after those that have one: it cannot be compared, and
    # silently treating it as zero would let it win.
    candidates.sort(
        key=lambda item: (
            0 if item.feasible else 1,
            0 if item.objective is not None else 1,
            item.objective if item.objective is not None else 0.0,
            item.id,
        )
    )
    return SearchReport(
        name=name,
        objective_name=objective_name,
        candidates=candidates,
        evaluated=len(candidates),
    )


__all__ = [
    "Candidate",
    "SearchReport",
    "Violation",
    "parameter_grid",
    "search",
]
