"""Requirements that decompose, and roll up only as far as their evidence.

Franklin's requirements are flat: a list of typed contracts on one assembly,
each checked independently. That works for a linear axis and stops working at
the scale where requirements come from other requirements. A humanoid's ankle
torque is not a free choice — it descends from a mass budget, which descends
from a payload and an endurance, and when the payload moves every leaf under it
should be in question.

A flat list cannot express that, so three things are impossible with one:

**Tracing a leaf to its reason.** "Ankle torque ≥ 84 N·m" with no parent is a
number somebody typed. With one, it is a consequence, and when it cannot be met
the conversation is about the parent rather than about the number.

**Knowing what a change invalidates.** Editing a system requirement should mark
everything beneath it unverified. Flat requirements have no beneath.

**Seeing what is unverified rather than failing.** A requirement nobody checked
and a requirement that passed look identical in a list of passes. They are
opposites, and on a 25-DoF machine the first kind is where the surprises live.

Rollup is deliberately strict. A parent is satisfied only when every child is,
and a parent whose children are merely *unevaluated* is unevaluated too — never
satisfied. That is the same rule the flat checker already applies to a single
requirement, extended to a tree: absence of a failure is not evidence of a pass.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Level = Literal["system", "subsystem", "assembly", "part"]
Status = Literal["satisfied", "violated", "unevaluated", "blocked"]


class RequirementsError(ValueError):
    """A tree that cannot be built or rolled up as asked."""


class RequirementNode(BaseModel):
    """One requirement, and what it descends from."""

    model_config = ConfigDict(extra="forbid")

    id: str
    text: str
    level: Level = "system"
    parent: str = ""
    #: What settles this requirement: a Franklin verifier result key, an
    #: evidence id, or empty for a node satisfied only through its children.
    verified_by: str = ""
    #: Where the number came from. A requirement whose rationale is empty is a
    #: number somebody typed, and the report says so.
    rationale: str = ""
    target: float | None = None
    unit: str = ""
    owner: str = ""

    @property
    def is_leaf_claim(self) -> bool:
        return bool(self.verified_by)


class NodeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    level: Level
    status: Status
    text: str = ""
    detail: str = ""
    children: list[str] = Field(default_factory=list)
    verified_by: str = ""
    measured: float | None = None
    target: float | None = None


def _bag(assembly: Any) -> dict[str, Any]:
    store = assembly.parameter_records.setdefault(
        "requirements_tree", {"nodes": []}
    )
    store.setdefault("nodes", [])
    return store


def list_nodes(assembly: Any) -> list[RequirementNode]:
    return [RequirementNode.model_validate(row) for row in _bag(assembly)["nodes"]]


@gated("requirements_tree.add_requirement")
def add_requirement(assembly: Any, node: RequirementNode) -> RequirementNode:
    """Add or replace a node, refusing a parent that does not exist or cycles."""

    existing = {item.id: item for item in list_nodes(assembly)}
    if node.parent:
        if node.parent == node.id:
            raise RequirementsError(f"{node.id!r} cannot be its own parent")
        if node.parent not in existing:
            raise RequirementsError(
                f"parent {node.parent!r} is not in the tree; add it first"
            )
        # Walk up from the proposed parent looking for this node.
        cursor = existing[node.parent]
        seen = {node.id}
        while cursor.parent:
            if cursor.parent in seen:
                raise RequirementsError(
                    f"adding {node.id!r} under {node.parent!r} would cycle"
                )
            seen.add(cursor.id)
            cursor = existing.get(cursor.parent)
            if cursor is None:
                break
    existing[node.id] = node
    _bag(assembly)["nodes"] = [
        item.model_dump(mode="json") for item in existing.values()
    ]
    return node


def children_of(nodes: list[RequirementNode], parent_id: str) -> list[RequirementNode]:
    return [item for item in nodes if item.parent == parent_id]


@gated("requirements_tree.evaluate_tree")
def evaluate_tree(
    assembly: Any, verifier_results: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Roll the tree up from its leaves.

    ``verifier_results`` maps a ``verified_by`` key to something truthy-ish: a
    bool, or a dict carrying ``ok``/``passed`` and optionally ``measured``. A
    key that is absent leaves its leaf *unevaluated* rather than failed, because
    those are different problems: one is a design that does not meet its
    requirement, the other is a requirement nobody has checked.
    """

    results_in = verifier_results or {}
    nodes = list_nodes(assembly)
    if not nodes:
        return {"schema": "franklin.requirements_tree.v1", "nodes": 0,
                "roots": [], "results": [], "coverage": {}}

    by_id = {item.id: item for item in nodes}
    for item in nodes:
        if item.parent and item.parent not in by_id:
            raise RequirementsError(
                f"{item.id!r} names a parent {item.parent!r} that is not present"
            )

    resolved: dict[str, NodeResult] = {}

    def _leaf_status(node: RequirementNode) -> NodeResult:
        raw = results_in.get(node.verified_by)
        if raw is None:
            return NodeResult(
                id=node.id, level=node.level, status="unevaluated",
                text=node.text, verified_by=node.verified_by,
                target=node.target,
                detail=f"no result for verifier {node.verified_by!r}",
            )
        if isinstance(raw, dict):
            passed = bool(raw.get("ok", raw.get("passed", False)))
            measured = raw.get("measured")
        else:
            passed = bool(raw)
            measured = None
        return NodeResult(
            id=node.id, level=node.level,
            status="satisfied" if passed else "violated",
            text=node.text, verified_by=node.verified_by,
            measured=measured if isinstance(measured, (int, float)) else None,
            target=node.target,
            detail="" if passed else "verifier reported a failure",
        )

    def _resolve(node: RequirementNode, stack: set[str]) -> NodeResult:
        if node.id in resolved:
            return resolved[node.id]
        if node.id in stack:
            raise RequirementsError(f"requirement cycle through {node.id!r}")
        stack = stack | {node.id}
        kids = children_of(nodes, node.id)

        if not kids:
            outcome = (
                _leaf_status(node) if node.is_leaf_claim
                else NodeResult(
                    id=node.id, level=node.level, status="unevaluated",
                    text=node.text, target=node.target,
                    detail="leaf with no verifier and no children",
                )
            )
            resolved[node.id] = outcome
            return outcome

        child_results = [_resolve(child, stack) for child in kids]
        statuses = {item.status for item in child_results}
        # Strict, and in this order: a violation anywhere fails the parent, and
        # an unevaluated child leaves the parent unevaluated. A parent is never
        # satisfied by children nobody checked.
        if "violated" in statuses:
            status: Status = "violated"
            detail = "; ".join(
                item.id for item in child_results if item.status == "violated"
            )
            detail = f"violated by {detail}"
        elif "blocked" in statuses or "unevaluated" in statuses:
            status = "unevaluated"
            pending = [
                item.id for item in child_results
                if item.status in {"unevaluated", "blocked"}
            ]
            detail = f"awaiting {', '.join(pending)}"
        else:
            status = "satisfied"
            detail = f"all {len(child_results)} children satisfied"

        own = None
        if node.is_leaf_claim:
            own = _leaf_status(node)
            if own.status == "violated":
                status, detail = "violated", "own verifier failed"
            elif own.status == "unevaluated" and status == "satisfied":
                status = "unevaluated"
                detail = f"children satisfied but {node.verified_by!r} not run"

        outcome = NodeResult(
            id=node.id, level=node.level, status=status, text=node.text,
            detail=detail, children=[item.id for item in child_results],
            verified_by=node.verified_by, target=node.target,
            measured=own.measured if own else None,
        )
        resolved[node.id] = outcome
        return outcome

    roots = [item for item in nodes if not item.parent]
    for root in roots:
        _resolve(root, set())

    all_results = list(resolved.values())
    unverified = [
        item.id for item in nodes
        if not item.verified_by and not children_of(nodes, item.id)
    ]
    no_rationale = [item.id for item in nodes if not item.rationale]
    return {
        "schema": "franklin.requirements_tree.v1",
        "nodes": len(nodes),
        "roots": [item.id for item in roots],
        "results": [item.model_dump(mode="json") for item in all_results],
        "by_status": {
            status: [r.id for r in all_results if r.status == status]
            for status in ("satisfied", "violated", "unevaluated", "blocked")
            if any(r.status == status for r in all_results)
        },
        "coverage": {
            "leaves_without_a_verifier": unverified,
            "requirements_without_a_rationale": no_rationale,
            "note": (
                "a leaf with no verifier can never be satisfied, and a "
                "requirement with no rationale is a number somebody typed"
            ),
        },
        "digest": hashlib.sha256(
            json.dumps([r.model_dump(mode="json") for r in all_results],
                       sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "physical_validation": False,
    }


def impact_of_change(assembly: Any, requirement_id: str) -> dict[str, Any]:
    """Everything beneath a requirement, which a change to it puts in question.

    The question a flat list cannot answer. Changing a payload does not just
    change a payload; it invalidates every torque, mass and margin that was
    derived from it, and this is the set.
    """

    nodes = list_nodes(assembly)
    if not any(item.id == requirement_id for item in nodes):
        raise RequirementsError(f"no requirement {requirement_id!r}")
    affected: list[str] = []
    frontier = [requirement_id]
    while frontier:
        current = frontier.pop()
        for child in children_of(nodes, current):
            affected.append(child.id)
            frontier.append(child.id)
    verifiers = sorted({
        item.verified_by for item in nodes
        if item.id in affected and item.verified_by
    })
    return {
        "schema": "franklin.requirements_impact.v1",
        "changed": requirement_id,
        "descendants": affected,
        "verifiers_to_rerun": verifiers,
        "note": (
            "every descendant was derived from this requirement and is "
            "unverified until its verifier runs again"
        ),
    }
