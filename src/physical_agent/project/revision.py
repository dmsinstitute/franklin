"""The closed loop: run the checks, rank the failures, revise, re-check.

This is what separates a design tool from a design *system*. Everything else
produces a verdict; this acts on one, and keeps acting until the requirements
pass or it can show that they cannot.

Three properties it is built around:

**It ranks by dependency, not just severity.** A torque failure and a mass
failure are not independent — a bigger motor is heavier — so fixing them in the
wrong order oscillates. Failures are ordered by priority and then by how many
other failures the same variable touches, so the change with the most leverage
goes first.

**It does not re-try what it has already tried.** Every attempted revision is
recorded by the design state it produced. A loop that forgets converges on
nothing and looks busy doing it, which is the characteristic failure of naive
optimisation agents.

**It declares infeasibility rather than running forever.** When every adjustable
variable is at a limit and requirements still fail, that is an answer — and it
names which requirement and which exhausted variable, so the human knows what to
relax.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable

from .model import Project
from .verification import invalidate_stale, report


@dataclass
class Variable:
    """Something the loop is allowed to change, and how far."""

    name: str
    #: Applies the value to the project and returns the ids it modified.
    apply: Callable[[Project, float], list[str]]
    current: float
    options: list[float] = field(default_factory=list)
    lower: float | None = None
    upper: float | None = None
    #: Requirements this variable is expected to move, so the ranker can tell
    #: which change has leverage over which failure.
    affects: list[str] = field(default_factory=list)
    unit: str = ""
    note: str = ""

    def candidates(self) -> list[float]:
        if self.options:
            return [v for v in self.options if v != self.current]
        span = []
        if self.upper is not None and self.current < self.upper:
            span.append(min(self.upper, self.current * 1.5))
        if self.lower is not None and self.current > self.lower:
            span.append(max(self.lower, self.current * 0.67))
        return span

    def exhausted(self) -> bool:
        return not self.candidates()


@dataclass
class Attempt:
    """One revision the loop tried, and what it achieved."""

    iteration: int
    variable: str
    from_value: float
    to_value: float
    state: str
    before: dict[str, int]
    after: dict[str, int]
    accepted: bool
    reason: str = ""


def _state(project: Project) -> str:
    """A fingerprint of the design's decision variables.

    Used to recognise a state the loop has already been in. Hashing the whole
    project would include the revision log and never repeat; hashing the parts'
    attributes is what actually determines the outcome.
    """

    payload = sorted(
        (p.id, p.part_number, round(p.unit_cost, 4),
         tuple(sorted((k, round(v, 9)) for k, v in p.attributes.items())))
        for p in project.parts)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]


def rank_failures(project: Project,
                  variables: list[Variable]) -> list[dict[str, Any]]:
    """Order failures by what fixing them is worth and what they depend on."""

    verification = report(project)
    failures = [r for r in verification["rows"]
                if r["status"] in {"failed", "invalidated", "untested",
                                   "blocked"}]

    rows = []
    for row in failures:
        touching = [v.name for v in variables if row["name"] in v.affects]
        rows.append({
            **row,
            "adjustable_by": touching,
            "leverage": len(touching),
            "actionable": bool(touching),
        })

    # Failing beats untested; higher priority first; then the one with the most
    # variables able to move it, because that is the one most likely to yield.
    order = {"failed": 0, "invalidated": 1, "blocked": 2, "untested": 3}
    rows.sort(key=lambda r: (order.get(r["status"], 9), -r["priority"],
                             -r["leverage"]))
    return rows


def propose(project: Project, variables: list[Variable],
            failures: list[dict[str, Any]],
            tried: set[str]) -> dict[str, Any] | None:
    """Pick the next change to try, avoiding states already visited."""

    for failure in failures:
        if not failure["actionable"]:
            continue
        for name in failure["adjustable_by"]:
            variable = next(v for v in variables if v.name == name)
            for candidate in variable.candidates():
                probe = _probe_state(project, variable, candidate)
                if probe in tried:
                    continue
                return {
                    "variable": variable, "value": candidate,
                    "for_requirement": failure["name"],
                    "expected_state": probe,
                    "why": (f"{failure['name']} is {failure['status']}: "
                            f"{failure['reason'][:150]}"),
                }
    return None


def _probe_state(project: Project, variable: Variable,
                 value: float) -> str:
    """What the state fingerprint would be after this change, without keeping it."""

    snapshot = project.model_copy(deep=True)
    variable.apply(snapshot, value)
    return _state(snapshot)


def run_loop(project: Project, variables: list[Variable],
             verify: Callable[[Project], None], *,
             max_iterations: int = 12) -> dict[str, Any]:
    """Design, check, revise, re-check — until it passes or provably cannot.

    ``verify`` re-runs every analysis against the current design. It is passed
    in rather than assumed so the loop does not need to know which analyses a
    given project uses.
    """

    tried: set[str] = {_state(project)}
    attempts: list[Attempt] = []

    verify(project)
    history = [report(project)["counts"]]

    for iteration in range(1, max_iterations + 1):
        current = report(project)
        if current["ok"]:
            return _finish(project, attempts, history, True,
                           f"all requirements satisfied after "
                           f"{iteration - 1} revision(s)")

        failures = rank_failures(project, variables)
        actionable = [f for f in failures if f["actionable"]]
        if not actionable:
            unreachable = [f["name"] for f in failures]
            return _finish(
                project, attempts, history, False,
                (f"{len(unreachable)} requirement(s) are not satisfied and no "
                 f"declared variable affects them: {', '.join(unreachable[:6])}"
                 ". The loop cannot fix these; either add a variable it may "
                 "change, or relax the requirement."))

        proposal = propose(project, variables, failures, tried)
        if proposal is None:
            exhausted = [v.name for v in variables if v.exhausted()]
            return _finish(
                project, attempts, history, False,
                ("every remaining change leads to a design state already "
                 "tried, or every variable is at its limit"
                 + (f" ({', '.join(exhausted)})" if exhausted else "")
                 + ". This is infeasible within the declared freedom."))

        variable: Variable = proposal["variable"]
        before = current["counts"]
        was = variable.current

        modified = variable.apply(project, proposal["value"])
        variable.current = proposal["value"]
        project.revise(
            f"{variable.name}: {was:g} -> {proposal['value']:g} "
            f"({variable.unit})".strip(),
            modified=modified,
            motivated_by=[r["requirement"] for r in failures
                          if r["name"] == proposal["for_requirement"]])
        invalidate_stale(project)
        verify(project)

        after = report(project)["counts"]
        state = _state(project)
        tried.add(state)

        improved = _better(before, after)
        attempts.append(Attempt(
            iteration=iteration, variable=variable.name, from_value=was,
            to_value=proposal["value"], state=state, before=before,
            after=after, accepted=improved,
            reason=proposal["why"]))
        history.append(after)

        if not improved:
            # Keep the change but record that it did not help — reverting would
            # lose the invalidation bookkeeping, and the state fingerprint
            # already stops the loop returning here.
            attempts[-1].reason += (
                " | no improvement; this variable will not be tried at this "
                "value again")

    return _finish(project, attempts, history, False,
                   f"stopped after {max_iterations} iterations without "
                   "satisfying every requirement")


def _better(before: dict[str, int], after: dict[str, int]) -> bool:
    """Did the design get closer to passing?"""

    def score(counts: dict[str, int]) -> tuple[int, int, int]:
        return (counts.get("failed", 0) + counts.get("blocked", 0),
                counts.get("invalidated", 0) + counts.get("untested", 0),
                -counts.get("verified", 0))

    return score(after) < score(before)


def _finish(project: Project, attempts: list[Attempt],
            history: list[dict[str, int]], converged: bool,
            verdict: str) -> dict[str, Any]:
    final = report(project)
    return {
        "schema": "franklin.revision_loop.v1",
        "project": project.name,
        "converged": converged,
        "ok": converged,
        "iterations": len(attempts),
        "verdict": verdict,
        "attempts": [
            {"iteration": a.iteration, "variable": a.variable,
             "from": a.from_value, "to": a.to_value,
             "helped": a.accepted, "reason": a.reason,
             "counts_after": a.after}
            for a in attempts],
        "history": history,
        "final": {
            "counts": final["counts"],
            "verdict": final["verdict"],
            "outstanding": [r["name"] for r in final["rows"]
                            if r["status"] not in {"verified",
                                                   "provisionally_verified"}],
        },
        "revisions": len(project.revisions),
    }
