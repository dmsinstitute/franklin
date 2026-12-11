"""Multi-iteration generative design proposals for parametric mechanisms.

Agents propose designs; deterministic verifiers decide. This module does not
mark its own work as verified.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Mapping

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


class DesignGoal(BaseModel):
    """A typed hardware goal an agent may attempt to satisfy."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    goal_id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    seed: int = Field(ge=0)
    description: str = ""
    target_m: list[float] = Field(min_length=3, max_length=3)
    base_m: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.05])
    joint_limit_deg: float = Field(default=120.0, gt=0, le=180)
    max_link_length_m: float = Field(default=0.25, gt=0)
    min_link_length_m: float = Field(default=0.05, gt=0)
    max_revisions: int = Field(default=5, ge=1, le=20)
    initial_link_lengths_m: list[float] = Field(default_factory=lambda: [0.08, 0.08])

    @model_validator(mode="after")
    def lengths_coherent(self) -> "DesignGoal":
        if self.min_link_length_m >= self.max_link_length_m:
            raise ValueError("min_link_length_m must be < max_link_length_m")
        if len(self.initial_link_lengths_m) != 2:
            raise ValueError("planar_2dof_arm requires exactly two initial link lengths")
        for length in self.initial_link_lengths_m:
            if length <= 0:
                raise ValueError("link lengths must be positive")
        return self


class DesignParameters(BaseModel):
    """Parametric state of a planar 2-DOF arm proposal."""

    model_config = ConfigDict(extra="forbid")

    l1_m: float = Field(gt=0)
    l2_m: float = Field(gt=0)
    link_section_m: float = Field(default=0.02, gt=0)
    base_size_m: list[float] = Field(default_factory=lambda: [0.08, 0.08, 0.05])
    joint_limit_deg: float = Field(default=120.0, gt=0, le=180)


class DesignFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    status: str
    subject: str
    detail: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class DesignProposal(BaseModel):
    """One generative proposal. verification_status is never set to pass here."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    design_id: str = Field(min_length=12)
    goal_id: str
    kind: str = "planar_2dof_arm"
    seed: int = Field(ge=0)
    revision: int = Field(ge=0)
    parameters: DesignParameters
    parent_sha256: str | None = None
    proposal_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    proposed_by: str = "parametric_designer_v1"
    verification_status: str = "not_run"
    human_review_status: str = "required"
    notes: list[str] = Field(default_factory=list)


class DesignRevision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    revision: int = Field(ge=0)
    proposal: DesignProposal
    findings: list[DesignFinding]
    passed: bool
    strategy: str | None = None


class DesignSession(BaseModel):
    """A multi-iteration design session with an auditable revision history."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    session_id: str = Field(min_length=12)
    goal: DesignGoal
    revisions: list[DesignRevision] = Field(default_factory=list)
    status: str = "open"
    human_review_status: str = "required"

    @property
    def latest(self) -> DesignRevision | None:
        return self.revisions[-1] if self.revisions else None


def propose_planar_arm(
    goal: DesignGoal | Mapping[str, Any],
    *,
    parameters: DesignParameters | Mapping[str, Any] | None = None,
    revision: int = 0,
    parent_sha256: str | None = None,
    notes: list[str] | None = None,
) -> DesignProposal:
    """Propose a planar 2-DOF arm from a goal without claiming feasibility."""

    typed_goal = goal if isinstance(goal, DesignGoal) else DesignGoal.model_validate(goal)
    if typed_goal.kind != "planar_2dof_arm":
        raise ValueError(f"unsupported design kind: {typed_goal.kind}")
    if parameters is None:
        params = DesignParameters(
            l1_m=float(typed_goal.initial_link_lengths_m[0]),
            l2_m=float(typed_goal.initial_link_lengths_m[1]),
            joint_limit_deg=float(typed_goal.joint_limit_deg),
        )
    elif isinstance(parameters, DesignParameters):
        params = parameters
    else:
        params = DesignParameters.model_validate(parameters)

    payload = {
        "goal_id": typed_goal.goal_id,
        "kind": typed_goal.kind,
        "seed": typed_goal.seed,
        "revision": int(revision),
        "parameters": params.model_dump(mode="json"),
        "parent_sha256": parent_sha256,
        "target_m": typed_goal.target_m,
        "base_m": typed_goal.base_m,
    }
    digest = _canonical_hash(payload)
    return DesignProposal(
        design_id=f"design-{digest[:16]}",
        goal_id=typed_goal.goal_id,
        kind=typed_goal.kind,
        seed=typed_goal.seed,
        revision=int(revision),
        parameters=params,
        parent_sha256=parent_sha256,
        proposal_sha256=digest,
        notes=list(notes or ["Initial parametric proposal; not verified."]),
    )


def repair_unreachable_by_lengthening(
    goal: DesignGoal | Mapping[str, Any],
    proposal: DesignProposal,
    findings: list[DesignFinding] | list[Mapping[str, Any]],
    *,
    growth_m: float = 0.04,
) -> DesignProposal:
    """Lengthen links when reach verification fails, within authored bounds.

    This is a bounded parametric repair, not free-form generation. It never
    invents a longer max length than the goal declares.
    """

    typed_goal = goal if isinstance(goal, DesignGoal) else DesignGoal.model_validate(goal)
    parsed = [
        item if isinstance(item, DesignFinding) else DesignFinding.model_validate(item)
        for item in findings
    ]
    reach_failures = [
        item
        for item in parsed
        if item.status == "fail" and item.code in {"target_unreachable", "outside_workspace"}
    ]
    if not reach_failures:
        raise ValueError("lengthening repair requires a reach failure finding")

    l1 = min(typed_goal.max_link_length_m, proposal.parameters.l1_m + growth_m)
    l2 = min(typed_goal.max_link_length_m, proposal.parameters.l2_m + growth_m)
    l1 = max(typed_goal.min_link_length_m, l1)
    l2 = max(typed_goal.min_link_length_m, l2)
    if math.isclose(l1, proposal.parameters.l1_m) and math.isclose(l2, proposal.parameters.l2_m):
        raise ValueError("cannot lengthen further within goal max_link_length_m")

    return propose_planar_arm(
        typed_goal,
        parameters=DesignParameters(
            l1_m=l1,
            l2_m=l2,
            link_section_m=proposal.parameters.link_section_m,
            base_size_m=list(proposal.parameters.base_size_m),
            joint_limit_deg=proposal.parameters.joint_limit_deg,
        ),
        revision=proposal.revision + 1,
        parent_sha256=proposal.proposal_sha256,
        notes=[
            "Parametric repair: lengthened links after target_unreachable.",
            f"l1_m={l1:.4f}, l2_m={l2:.4f}",
        ],
    )


__all__ = [
    "DesignFinding",
    "DesignGoal",
    "DesignParameters",
    "DesignProposal",
    "DesignRevision",
    "DesignSession",
    "propose_planar_arm",
    "repair_unreachable_by_lengthening",
]
