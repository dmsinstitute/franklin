"""A single bounded repair policy for the printer-axis benchmark."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any

from physical_agent.agent.models import (
    CriticDecision,
    CriticFinding,
    PlanCandidate,
    RepairStrategy,
)
from physical_agent.agent.planner import create_candidate


class RepairNotApplicable(ValueError):
    """Raised when failures do not authorize the MVP's one repair."""


_ACCESS_CODES = {
    "fastener_inaccessible",
    "inaccessible_fastener",
    "tool_access_blocked",
    "operation_precondition_failed",
}


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def _finding(value: CriticFinding | Mapping[str, Any] | Any) -> CriticFinding:
    if isinstance(value, CriticFinding):
        return value
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="python")
    if not isinstance(value, Mapping):
        raise TypeError("critic findings must be mappings or typed models")
    code = str(value.get("code", value.get("reason_code", "unknown_failure")))
    subject = value.get("operation_id", value.get("subject", "tighten_rail"))
    blocker = value.get(
        "blocker_operation_id",
        value.get("blocked_by_operation", value.get("blocker")),
    )
    return CriticFinding(
        code=code,
        operation_id=str(subject),
        message=str(value.get("message", value.get("detail", code))),
        blocker_operation_id=(None if blocker is None else str(blocker)),
        evidence=dict(value.get("evidence") or {}),
    )


def repair_inaccessible_fastener(
    candidate: PlanCandidate,
    findings: Iterable[CriticFinding | Mapping[str, Any] | Any],
    *,
    tightening_operation_id: str = "tighten_rail_cross_pattern",
    cover_operation_id: str = "install_safety_cover",
    repaired_operation_ids: Iterable[str] | None = None,
) -> tuple[PlanCandidate, CriticDecision]:
    """Move tightening before the cover after a deterministic access failure.

    No additions, deletions, parameter changes, or safety-control changes are
    permitted.  Unsupported failures are deliberately returned to a human.
    """

    parsed = [_finding(item) for item in findings]
    relevant = [
        item
        for item in parsed
        if item.code in _ACCESS_CODES
        and item.operation_id == tightening_operation_id
    ]
    if not relevant:
        raise RepairNotApplicable(
            "the bounded critic only repairs a verified inaccessible rail fastener"
        )

    before = list(candidate.operation_ids)
    if tightening_operation_id not in before or cover_operation_id not in before:
        raise RepairNotApplicable("candidate lacks the tightening or cable-cover operation")
    if before.index(tightening_operation_id) < before.index(cover_operation_id):
        decision = CriticDecision(
            strategy=RepairStrategy.NO_CHANGE,
            applied=False,
            revision=candidate.revision,
            reason_codes=sorted({item.code for item in relevant}),
            moved_operation_id=tightening_operation_id,
            blocker_operation_id=cover_operation_id,
            before_operation_ids=before,
            after_operation_ids=before,
            before_sha256=_canonical_hash(before),
            after_sha256=_canonical_hash(before),
        )
        return candidate, decision

    if repaired_operation_ids is None:
        after = [item for item in before if item != cover_operation_id]
        after.insert(after.index(tightening_operation_id) + 1, cover_operation_id)
    else:
        after = list(repaired_operation_ids)
        if set(after) != set(before) or len(after) != len(before):
            raise RepairNotApplicable(
                "the canonical repair must preserve the complete operation set"
            )
        if after.index(tightening_operation_id) > after.index(cover_operation_id):
            raise RepairNotApplicable(
                "the canonical repair must place tightening before the safety cover"
            )
    repaired = create_candidate(
        after,
        scenario_id=candidate.scenario_id,
        seed=candidate.seed,
        revision=candidate.revision + 1,
        source_payload={
            "parent_candidate_sha256": candidate.candidate_sha256,
            "reason_codes": sorted({item.code for item in relevant}),
        },
    )
    decision = CriticDecision(
        strategy=RepairStrategy.REORDER_BEFORE_BLOCKER,
        applied=True,
        revision=repaired.revision,
        reason_codes=sorted({item.code for item in relevant}),
        moved_operation_id=cover_operation_id,
        blocker_operation_id=cover_operation_id,
        before_operation_ids=before,
        after_operation_ids=after,
        before_sha256=_canonical_hash(before),
        after_sha256=_canonical_hash(after),
    )
    return repaired, decision
