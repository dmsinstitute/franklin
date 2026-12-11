"""The propose → verify → repair driver, with the domain factored out.

:func:`physical_agent.agent.session_loop.run_planar_arm_design_session` had the
right shape and one subject. Proposing, verifying, recording a revision, and
deciding whether a bounded repair applies are not facts about planar arms; the
only planar-arm-specific things in that function were which proposer, which
verifier, and which repair. Those are now a :class:`DesignPolicy`, so the same
loop drives any domain that can supply the three.

What the loop guarantees, and what a policy therefore does not have to:

* the revision budget is enforced here, so a repair policy cannot loop forever;
* a repair that declines to apply ends the session ``blocked`` rather than
  retrying the identical proposal, because repeating an unchanged proposal
  reproduces the identical failure;
* every revision is recorded with the findings that caused it, so the session
  is a transcript of why the design changed and not only what it ended as;
* the loop never marks its own work verified. ``passed`` comes from the
  policy's verifier, which is expected to be a deterministic check rather than
  the proposer's opinion of itself.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, Field

Goal = TypeVar("Goal")
Proposal = TypeVar("Proposal")


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class RepairNotApplicable(ValueError):
    """The findings do not authorise this policy's bounded repair.

    Raised rather than returning the proposal unchanged: an unchanged proposal
    verifies identically, so silently returning one would burn the whole budget
    re-deriving a failure the loop already has.
    """


class VerificationResult(BaseModel):
    """What a verifier says about one proposal."""

    model_config = ConfigDict(extra="forbid")

    passed: bool
    findings: list[dict[str, Any]] = Field(default_factory=list)
    #: Whatever the domain wants carried forward — a sizing report, a scene.
    detail: dict[str, Any] = Field(default_factory=dict)


class DesignPolicy(Protocol[Goal, Proposal]):
    """The three domain-specific steps the loop needs."""

    name: str

    def propose(self, goal: Goal, *, revision: int) -> Proposal:
        """The first design, or a fresh one at this revision number."""

    def verify(self, goal: Goal, proposal: Proposal) -> VerificationResult:
        """A deterministic check. Not the proposer's own opinion."""

    def repair(
        self, goal: Goal, proposal: Proposal, findings: list[dict[str, Any]]
    ) -> Proposal:
        """A bounded change addressing those findings.

        Raise :class:`RepairNotApplicable` when the findings do not authorise
        one, so the session ends ``blocked`` with the reason recorded.
        """


class LoopRevision(BaseModel):
    """One trip round the loop."""

    model_config = ConfigDict(extra="forbid")

    revision: int
    passed: bool
    #: What changed to get here, or None for the first proposal.
    strategy: str | None = None
    proposal: dict[str, Any] = Field(default_factory=dict)
    findings: list[dict[str, Any]] = Field(default_factory=list)
    detail: dict[str, Any] = Field(default_factory=dict)


class LoopSession(BaseModel):
    """The whole episode: every revision, and why it stopped."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    policy: str
    status: str = "open"
    #: Why the loop stopped, in the loop's own words rather than a status code.
    termination_detail: str = ""
    goal: dict[str, Any] = Field(default_factory=dict)
    revisions: list[LoopRevision] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return bool(self.revisions) and self.revisions[-1].passed

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _as_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if isinstance(value, Mapping):
        return dict(value)
    return {"value": str(value)}


def run_design_session(
    policy: DesignPolicy[Goal, Proposal],
    goal: Goal,
    *,
    max_revisions: int = 3,
) -> LoopSession:
    """Propose, verify, repair, until it passes or the budget runs out."""

    if max_revisions < 0:
        raise ValueError("max_revisions cannot be negative")

    goal_payload = _as_payload(goal)
    session = LoopSession(
        session_id=f"{policy.name}-{_canonical_hash(goal_payload)[:12]}",
        policy=policy.name,
        goal=goal_payload,
    )
    proposal = policy.propose(goal, revision=0)
    strategy: str | None = None

    for revision in range(max_revisions + 1):
        result = policy.verify(goal, proposal)
        session.revisions.append(
            LoopRevision(
                revision=revision,
                passed=result.passed,
                strategy=strategy,
                proposal=_as_payload(proposal),
                findings=result.findings,
                detail=result.detail,
            )
        )
        if result.passed:
            session.status = "verified"
            session.termination_detail = (
                f"verified at revision {revision}"
                + (f" after {strategy}" if strategy else " as first proposed")
            )
            return session
        if revision >= max_revisions:
            session.status = "budget_exhausted"
            session.termination_detail = (
                f"{max_revisions + 1} proposals verified, none passed; the "
                "budget is a limit on effort, not evidence that no design exists"
            )
            return session
        try:
            proposal = policy.repair(goal, proposal, result.findings)
        except RepairNotApplicable as exc:
            session.status = "blocked"
            session.termination_detail = (
                f"no bounded repair applies to these findings: {exc}"
            )
            return session
        strategy = getattr(proposal, "strategy", None) or "repaired"
    return session


__all__ = [
    "DesignPolicy",
    "LoopRevision",
    "LoopSession",
    "RepairNotApplicable",
    "VerificationResult",
    "run_design_session",
]
