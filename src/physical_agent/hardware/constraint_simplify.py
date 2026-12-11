"""Constraint operators that make problems more easily solvable.

Adding the right constraint shrinks the search space. Franklin records each
operator as an explicit assumption with a rollback token — never silent. The
operators propose; verifiers still decide whether the constrained problem
satisfies the original requirements.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode(
            "utf-8"
        )
    ).hexdigest()


ConstraintKind = Literal[
    "fix_variable",
    "add_bound",
    "decompose_goal",
    "assume_symmetry",
    "reduce_dof",
    "freeze_solved_subproblem",
    "limit_branching",
]


class ConstraintOperator(BaseModel):
    """One typed operator that reduces estimated search cost."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: ConstraintKind
    statement: str
    target: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)
    estimated_branching_before: float = Field(default=1.0, ge=1.0)
    estimated_branching_after: float = Field(default=1.0, ge=1.0)
    assumption: str = ""
    rollback_token: str = ""

    @model_validator(mode="after")
    def _validate(self) -> ConstraintOperator:
        if not self.id.strip() or not self.statement.strip():
            raise ValueError("constraint operator needs id and statement")
        if self.estimated_branching_after > self.estimated_branching_before:
            raise ValueError("constraint must not increase estimated branching")
        if not self.assumption:
            self.assumption = f"assumed for search: {self.statement}"
        if not self.rollback_token:
            self.rollback_token = _sha256([self.id, self.kind, self.statement])[:12]
        return self

    @property
    def cost_reduction(self) -> float:
        if self.estimated_branching_before <= 0:
            return 0.0
        return 1.0 - (self.estimated_branching_after / self.estimated_branching_before)


class ConstrainedProblem(BaseModel):
    """A problem after applying zero or more simplifying constraints."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.constrained_problem.v1"
    problem_id: str
    goal: dict[str, Any] = Field(default_factory=dict)
    current_state: dict[str, Any] = Field(default_factory=dict)
    operators_applied: list[ConstraintOperator] = Field(default_factory=list)
    residual_requirements: list[str] = Field(default_factory=list)
    estimated_branching: float = Field(default=8.0, ge=1.0)
    fidelity: str = "estimated"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _validate(self) -> ConstrainedProblem:
        if self.physical_validation:
            raise ValueError("constrained problems cannot claim physical_validation=True")
        if not self.problem_id.strip():
            raise ValueError("problem_id must be non-empty")
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["content_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "content_sha256"}
        )
        return payload


@gated("constraint_simplify.propose_simplifying_constraints")
def propose_simplifying_constraints(
    goal: dict[str, Any],
    *,
    current_state: dict[str, Any] | None = None,
    branching_estimate: float = 8.0,
    max_operators: int = 4,
) -> list[ConstraintOperator]:
    """Propose deterministic constraint operators that shrink search cost.

    Heuristics (honest, not claimed optimal):
    * Many requirements → decompose_goal
    * High branching → limit_branching / fix free parameters
    * Mentions of symmetry / identical limbs → assume_symmetry
    * Mentions of DoF / joints → reduce_dof on unused axes
    * Already-satisfied patterns in current_state → freeze_solved_subproblem
    """
    text = " ".join(
        [
            str(goal.get("description") or ""),
            str(goal.get("id") or ""),
            json.dumps(goal.get("requirements") or [], default=str),
        ]
    ).lower()
    state = current_state or {}
    ops: list[ConstraintOperator] = []
    branching = max(1.0, float(branching_estimate))

    reqs = list(goal.get("requirements") or [])
    if len(reqs) >= 2:
        ops.append(
            ConstraintOperator(
                id="decompose_goal",
                kind="decompose_goal",
                statement="Solve requirements sequentially; preserve earlier solutions.",
                target="requirements",
                parameters={"order": [str(r.get("id") or r.get("statement") or i) for i, r in enumerate(reqs)]},
                estimated_branching_before=branching,
                estimated_branching_after=max(1.0, branching / max(len(reqs), 1)),
            )
        )

    if branching >= 4.0:
        ops.append(
            ConstraintOperator(
                id="limit_branching",
                kind="limit_branching",
                statement="Cap candidate fan-out at 3 per step.",
                parameters={"max_branch": 3},
                estimated_branching_before=branching,
                estimated_branching_after=min(branching, 3.0),
            )
        )

    if any(token in text for token in ("symmetry", "identical", "mirrored", "bilateral", "pair")):
        ops.append(
            ConstraintOperator(
                id="assume_symmetry",
                kind="assume_symmetry",
                statement="Assume bilateral/identical components share one design choice.",
                estimated_branching_before=branching,
                estimated_branching_after=max(1.0, branching * 0.5),
            )
        )

    if any(token in text for token in ("dof", "joint", "axis", "revolute", "prismatic")):
        ops.append(
            ConstraintOperator(
                id="reduce_dof",
                kind="reduce_dof",
                statement="Freeze axes not required by the active goal until later.",
                parameters={"policy": "freeze_unused"},
                estimated_branching_before=branching,
                estimated_branching_after=max(1.0, branching * 0.6),
            )
        )

    satisfied = [
        str(item.get("proposition") or item)
        for item in (state.get("patterns") or state.get("satisfied") or [])
        if "satisfied" in str(item).lower() or (isinstance(item, dict) and item.get("kind") == "definition")
    ]
    if satisfied:
        ops.append(
            ConstraintOperator(
                id="freeze_solved",
                kind="freeze_solved_subproblem",
                statement="Do not revise already-satisfied subproblems.",
                parameters={"frozen": satisfied[:8]},
                estimated_branching_before=branching,
                estimated_branching_after=max(1.0, branching * 0.7),
            )
        )

    # Generic bound when the goal names a numeric target.
    if any(ch.isdigit() for ch in text):
        ops.append(
            ConstraintOperator(
                id="add_bound",
                kind="add_bound",
                statement="Treat stated numeric targets as hard bounds during search.",
                estimated_branching_before=branching,
                estimated_branching_after=max(1.0, branching * 0.8),
            )
        )

    ops.sort(key=lambda op: op.cost_reduction, reverse=True)
    return ops[: max(1, max_operators)]


@gated("constraint_simplify.apply_constraints")
def apply_constraints(
    goal: dict[str, Any],
    operators: list[ConstraintOperator] | list[dict[str, Any]],
    *,
    problem_id: str | None = None,
    current_state: dict[str, Any] | None = None,
    branching_estimate: float = 8.0,
) -> ConstrainedProblem:
    """Apply operators and return a constrained problem with residuals."""
    typed = [
        item if isinstance(item, ConstraintOperator) else ConstraintOperator.model_validate(item)
        for item in operators
    ]
    branching = float(branching_estimate)
    residuals = [
        str(item.get("statement") or item.get("kind") or item)
        for item in (goal.get("requirements") or [])
    ]
    if not residuals and goal.get("description"):
        residuals = [str(goal["description"])]
    for op in typed:
        branching = min(branching, float(op.estimated_branching_after))
        # Decomposition moves some residuals into ordered subgoals rather than dropping them.
        if op.kind == "decompose_goal":
            order = list(op.parameters.get("order") or [])
            if order:
                residuals = [f"subgoal:{item}" for item in order]
        if op.kind == "freeze_solved_subproblem":
            frozen = set(str(x) for x in (op.parameters.get("frozen") or []))
            residuals = [r for r in residuals if r not in frozen]
    return ConstrainedProblem(
        problem_id=problem_id or f"prob_{_sha256(goal)[:10]}",
        goal=dict(goal),
        current_state=dict(current_state or {}),
        operators_applied=typed,
        residual_requirements=residuals,
        estimated_branching=max(1.0, branching),
    )


def constraint_schema() -> dict[str, Any]:
    return {
        "operator": ConstraintOperator.model_json_schema(),
        "constrained_problem": ConstrainedProblem.model_json_schema(),
        "physical_validation": False,
    }


__all__ = [
    "ConstrainedProblem",
    "ConstraintKind",
    "ConstraintOperator",
    "apply_constraints",
    "constraint_schema",
    "propose_simplifying_constraints",
]
