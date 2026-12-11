"""What the machine has to do, whether it does it, and what to change.

Franklin could already answer "did this arm put its tool at this point?".  That
is the middle step of a design loop and the only one that existed. An agent
driving a PIDE needs the two either side of it:

* **A specification.** One point is not a robot's job. A mission is the set of
  places it must reach, with the payload it must carry, and it either passes as
  a whole or it does not. Declaring that up front is what makes a later run a
  test rather than an anecdote.

* **Evidence it can act on.** ``path fouls at sample 6/16: column/upper_arm``
  is true and almost useless: it names a sample index in a discretisation the
  caller never saw. What changes a design is knowing *which pair* fouled, *at
  what joint value*, how far outside the workspace a point was, and which
  declared parameter moves that number. Every failure here carries a
  ``diagnosis`` with a measured quantity and a direction.

* **A search.** With a spec and a gradient direction, choosing parameters is
  the machine's job, not the agent's. ``search_parameters`` runs coordinate
  descent over a caller-supplied rebuild, so the thing being optimised is
  whatever the agent decided to make variable.

Nothing here invents a verdict. A mission with no reachable waypoint reports
that it was never evaluated rather than passing vacuously.
"""

from __future__ import annotations

from ..harness_gate import gated

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

#: Cap on candidate designs a search will build, so an agent cannot ask for a
#: sweep that never returns.
MAX_CANDIDATES = 240


class Waypoint(BaseModel):
    """One place the machine must put something, and what it carries there."""

    model_config = ConfigDict(extra="forbid")

    id: str
    subject: str
    target_m: tuple[float, float, float]
    payload_kg: float = 0.0
    tolerance_m: float = 0.002
    note: str = ""


class Mission(BaseModel):
    """The job a design has to do, declared before it is tested."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str = ""
    waypoints: list[Waypoint] = Field(default_factory=list)
    #: Every waypoint must pass, not merely most of them. A machine that
    #: reaches four of five places has not done the job.
    require_all: bool = True

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class WaypointResult(BaseModel):
    """What happened at one waypoint, and what it implies."""

    model_config = ConfigDict(extra="forbid")

    id: str
    passed: bool = False
    evaluated: bool = False
    residual_m: float = math.inf
    self_collisions: int = 0
    path_collision_free: bool = True
    failure: str = ""
    #: Machine-actionable cause. ``kind`` is one of ``unreachable``,
    #: ``path_blocked``, ``contact``, ``inaccurate``, ``unsettled``, ``error``.
    diagnosis: dict[str, Any] = Field(default_factory=dict)


class MissionReport(BaseModel):
    """Whether the design does the job, waypoint by waypoint."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    mission_id: str
    passed: bool = False
    evaluated_count: int = 0
    passed_count: int = 0
    results: list[WaypointResult] = Field(default_factory=list)
    #: Distinct causes across the failures, most common first. An agent fixing
    #: a design wants the pattern, not five copies of one symptom.
    causes: list[dict[str, Any]] = Field(default_factory=list)
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _diagnose(attempt: Any, waypoint: Waypoint) -> dict[str, Any]:
    """Turn an attempt into something that names a change worth making."""

    failure = (attempt.failure or "").lower()
    if not attempt.reachable:
        if "collision" in failure or "every pose" in failure:
            return {
                "kind": "unreachable",
                "reason": "poses that reach it are all in collision",
                "measured_m": round(float(attempt.residual_m), 6),
                "suggests": "lengthen a link, move the base, or widen a limit",
            }
        return {
            "kind": "unreachable",
            "reason": "outside the workspace",
            # How much further the machine has to reach. This is the number a
            # parameter change has to close, so it is the search's objective.
            "shortfall_m": round(float(attempt.residual_m), 6),
            "suggests": "increase reach or move the target closer to the base",
        }
    if getattr(attempt, "path_checked", False) and not getattr(
        attempt, "path_collision_free", True
    ):
        return {
            "kind": "path_blocked",
            "reason": getattr(attempt, "path_failure", "") or attempt.failure,
            "pair": _blocking_pair(getattr(attempt, "path_failure", "")
                                   or attempt.failure),
            "suggests": (
                "the endpoints are clear and the route is not: add clearance "
                "between the named pair, or approach through a via point"
            ),
        }
    if attempt.self_collisions:
        return {
            "kind": "contact",
            "contacts": int(attempt.self_collisions),
            "reason": "the simulated move made contact",
            "suggests": "slow the move, or add clearance along the path",
        }
    if attempt.residual_m > waypoint.tolerance_m:
        return {
            "kind": "inaccurate",
            "residual_m": round(float(attempt.residual_m), 6),
            "tolerance_m": waypoint.tolerance_m,
            "over_by_m": round(
                float(attempt.residual_m) - waypoint.tolerance_m, 6
            ),
            "suggests": "stiffen the drive, raise the gain, or relax tolerance",
        }
    if not getattr(attempt, "settled", True):
        return {
            "kind": "unsettled",
            "reason": "still moving when time ran out",
            "suggests": "allow more time, or increase damping",
        }
    return {}


def _blocking_pair(message: str) -> str:
    """Pull ``a/b`` out of a path failure, so the pair is a field not prose."""

    # "path fouls at sample 6/16: column/upper_arm" contains two slashed
    # tokens and only one of them is a pair of parts. The sample index is
    # digits either side, so skip it rather than report a fraction as geometry.
    for token in message.replace(",", " ").split():
        candidate = token.strip(".:;")
        if "/" not in candidate or candidate.startswith("/"):
            continue
        left, _, right = candidate.partition("/")
        if left.isdigit() and right.isdigit():
            continue
        if left and right:
            return candidate
    return ""


@gated("mission.run_mission")
def run_mission(
    assembly: Assembly,
    mission: Mission,
    *,
    duration_s: float = 2.5,
    samples: int = 4000,
) -> MissionReport:
    """Run every waypoint and report whether the design does the job."""

    from .robotics import run_placement_task

    report = MissionReport(
        assembly_id=assembly.id, mission_id=mission.id
    )
    known = {item.instance_id for item in assembly.instances}
    for waypoint in mission.waypoints:
        result = WaypointResult(id=waypoint.id)
        # A subject that is not in the design is a mistake in the mission, not
        # a shortcoming of the machine. Left to the solver it comes back as
        # "outside the workspace", which would send an agent off lengthening
        # links to reach a part that does not exist.
        if waypoint.subject not in known:
            reason = (
                f"{waypoint.subject!r} is not an instance in this design; "
                f"available: {sorted(known)[:8]}"
            )
            result.failure = reason
            result.diagnosis = {
                "kind": "error", "reason": reason,
                "suggests": "correct the waypoint's subject",
            }
            report.results.append(result)
            continue
        try:
            attempt = run_placement_task(
                assembly,
                waypoint.subject,
                tuple(waypoint.target_m),
                tolerance_m=waypoint.tolerance_m,
                duration_s=duration_s,
                samples=samples,
            )
        except (KeyError, ValueError) as exc:
            result.failure = str(exc)
            result.diagnosis = {"kind": "error", "reason": str(exc)}
            report.results.append(result)
            continue

        result.evaluated = True
        result.passed = bool(attempt.passed)
        result.residual_m = float(attempt.residual_m)
        result.self_collisions = int(attempt.self_collisions)
        result.path_collision_free = bool(
            getattr(attempt, "path_collision_free", True)
        )
        result.failure = attempt.failure
        if not result.passed:
            result.diagnosis = _diagnose(attempt, waypoint)
        report.results.append(result)

    report.evaluated_count = sum(1 for item in report.results if item.evaluated)
    report.passed_count = sum(1 for item in report.results if item.passed)
    if not mission.waypoints:
        report.detail = "the mission declares no waypoints, so nothing was tested"
        report.passed = False
    elif report.evaluated_count == 0:
        # Never pass something that was never run.
        report.detail = "no waypoint could be evaluated"
        report.passed = False
    else:
        report.passed = (
            report.passed_count == len(mission.waypoints)
            if mission.require_all
            else report.passed_count > 0
        )
        report.detail = (
            f"{report.passed_count} of {len(mission.waypoints)} waypoints met"
        )

    tally: dict[str, dict[str, Any]] = {}
    for item in report.results:
        kind = item.diagnosis.get("kind")
        if not kind:
            continue
        entry = tally.setdefault(
            kind, {"kind": kind, "count": 0, "waypoints": [],
                   "suggests": item.diagnosis.get("suggests", "")}
        )
        entry["count"] += 1
        entry["waypoints"].append(item.id)
    report.causes = sorted(
        tally.values(), key=lambda entry: -entry["count"]
    )
    return report


class SearchResult(BaseModel):
    """The best design found, and what was tried to find it."""

    model_config = ConfigDict(extra="forbid")

    passed: bool = False
    best_parameters: dict[str, float] = Field(default_factory=dict)
    best_score: float = math.inf
    best_passed_count: int = 0
    evaluated: int = 0
    #: Every candidate, so a search is reviewable rather than an oracle.
    trail: list[dict[str, Any]] = Field(default_factory=list)
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _score(report: MissionReport) -> float:
    """Lower is better. Ties on pass count break on how far short it fell.

    A mission is pass/fail, which gives a search nothing to descend. The
    shortfall of the worst waypoint is continuous and is exactly the distance a
    parameter change has to close, so it makes the objective differentiable in
    practice even though the verdict is not.
    """

    failures = len(report.results) - report.passed_count
    worst = 0.0
    for item in report.results:
        if item.passed:
            continue
        shortfall = item.diagnosis.get("shortfall_m")
        if shortfall is None:
            shortfall = item.diagnosis.get("over_by_m")
        if shortfall is None:
            # A blocked path or a contact has no distance; charge a fixed cost
            # so it is worse than any near miss but comparable between designs.
            shortfall = 1.0
        worst = max(worst, float(shortfall))
    return failures + min(worst, 1.0)


@gated("mission.search_parameters")
def search_parameters(
    build: Callable[[dict[str, float]], Assembly],
    mission: Mission,
    grid: dict[str, Sequence[float]],
    *,
    max_candidates: int = MAX_CANDIDATES,
    duration_s: float = 2.5,
    samples: int = 4000,
) -> SearchResult:
    """Search a parameter grid for a design that does the job.

    ``build`` maps parameter values to an assembly, so what is variable is
    whatever the caller decided to expose — a link length, a joint limit, a
    motor frame. The full product is used where it fits inside
    ``max_candidates``, and coordinate descent from the grid's midpoint where
    it does not, because an agent should get an answer rather than a timeout.
    """

    if not grid:
        raise ValueError("a search needs at least one parameter to vary")
    for name, values in grid.items():
        if not list(values):
            raise ValueError(f"parameter {name!r} has no values to try")

    names = sorted(grid)
    total = 1
    for name in names:
        total *= len(list(grid[name]))

    if total <= max_candidates:
        candidates = [
            dict(zip(names, combo, strict=True))
            for combo in itertools.product(*[list(grid[n]) for n in names])
        ]
        method = "full grid"
    else:
        middle = {
            name: list(grid[name])[len(list(grid[name])) // 2] for name in names
        }
        candidates = [dict(middle)]
        for name in names:
            for value in grid[name]:
                trial = dict(middle)
                trial[name] = value
                if trial not in candidates:
                    candidates.append(trial)
        method = "coordinate descent from the grid midpoint"

    result = SearchResult(detail=method)
    for parameters in candidates[:max_candidates]:
        entry: dict[str, Any] = {"parameters": dict(parameters)}
        try:
            report = run_mission(
                build(parameters), mission,
                duration_s=duration_s, samples=samples,
            )
        except Exception as exc:  # a candidate that will not build is a datum
            entry.update({"built": False, "error": f"{type(exc).__name__}: {exc}"})
            result.trail.append(entry)
            result.evaluated += 1
            continue
        score = _score(report)
        entry.update({
            "built": True,
            "passed": report.passed,
            "passed_count": report.passed_count,
            "score": round(score, 6),
            "causes": [item["kind"] for item in report.causes],
        })
        result.trail.append(entry)
        result.evaluated += 1
        if score < result.best_score:
            result.best_score = score
            result.best_parameters = dict(parameters)
            result.best_passed_count = report.passed_count
            result.passed = report.passed
        if report.passed:
            result.detail = f"{method}; stopped at the first design that passed"
            break
    if not result.best_parameters:
        result.detail = f"{method}; no candidate could be built"
    return result


__all__ = [
    "MAX_CANDIDATES",
    "Mission",
    "MissionReport",
    "SearchResult",
    "Waypoint",
    "WaypointResult",
    "run_mission",
    "search_parameters",
]
