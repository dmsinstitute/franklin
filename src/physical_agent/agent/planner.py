"""Deterministic operation-order proposal."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any

from physical_agent.agent.models import PlanCandidate


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def operation_identifier(operation: Any) -> str:
    """Read an operation ID from a typed model, dataclass-like object, or mapping."""

    if isinstance(operation, str):
        value = operation
    elif isinstance(operation, Mapping):
        value = operation.get("operation_id", operation.get("id"))
    else:
        value = getattr(operation, "operation_id", getattr(operation, "id", None))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("every planned operation requires an operation_id")
    return value


def create_candidate(
    operations: Iterable[Any],
    *,
    scenario_id: str,
    seed: int,
    revision: int = 0,
    source_payload: Any | None = None,
) -> PlanCandidate:
    """Create a stable candidate without asserting that it is feasible."""

    operation_ids = [operation_identifier(item) for item in operations]
    if not operation_ids:
        raise ValueError("planning requires at least one operation")
    source = (
        source_payload
        if source_payload is not None
        else {"scenario_id": scenario_id, "operation_ids": operation_ids}
    )
    source_hash = _canonical_hash(source)
    candidate_payload = {
        "scenario_id": scenario_id,
        "seed": int(seed),
        "revision": int(revision),
        "operation_ids": operation_ids,
        "source_sha256": source_hash,
    }
    candidate_hash = _canonical_hash(candidate_payload)
    return PlanCandidate(
        candidate_id=f"candidate-{candidate_hash[:16]}",
        scenario_id=scenario_id,
        seed=seed,
        revision=revision,
        operation_ids=operation_ids,
        source_sha256=source_hash,
        candidate_sha256=candidate_hash,
    )
