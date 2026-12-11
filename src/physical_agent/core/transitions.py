"""Safe precondition/effect evaluation and immutable assembly transitions."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from physical_agent.core.models import (
    AssemblyState,
    Condition,
    Effect,
    Operation,
    ValidationResult,
    ValidationStatus,
)
from physical_agent.core.primitives import content_hash


_MISSING = object()


class StateDiff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    before: Any | None = None
    after: Any | None = None


class TransitionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operation_id: str
    status: ValidationStatus
    before_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    after_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    before_revision: int = Field(ge=0)
    after_revision: int = Field(ge=0)
    diffs: list[StateDiff]
    checks: list[ValidationResult]


def _state_payload(state: AssemblyState) -> dict[str, Any]:
    return state.model_dump(mode="python")


def _lookup(payload: Any, path: str) -> Any:
    current = payload
    for part in path.split("."):
        if isinstance(current, dict):
            if part not in current:
                return _MISSING
            current = current[part]
        else:
            return _MISSING
    return current


def evaluate_condition(state: AssemblyState, condition: Condition) -> bool:
    actual = _lookup(_state_payload(state), condition.path)
    op = condition.operator
    expected = condition.value
    if op == "exists":
        return (actual is not _MISSING) is bool(True if expected is None else expected)
    if actual is _MISSING:
        return False
    if op == "eq":
        if isinstance(actual, bool) or isinstance(expected, bool):
            return isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
        return actual == expected
    if op == "ne":
        if isinstance(actual, bool) or isinstance(expected, bool):
            return not (
                isinstance(actual, bool) and isinstance(expected, bool) and actual == expected
            )
        return actual != expected
    if op in {"lt", "le", "gt", "ge"}:
        comparable_numbers = (
            isinstance(actual, (int, float))
            and not isinstance(actual, bool)
            and isinstance(expected, (int, float))
            and not isinstance(expected, bool)
        )
        comparable_strings = isinstance(actual, str) and isinstance(expected, str)
        if not (comparable_numbers or comparable_strings):
            return False
        if op == "lt":
            return actual < expected
        if op == "le":
            return actual <= expected
        if op == "gt":
            return actual > expected
        return actual >= expected
    if op == "contains":
        if not isinstance(actual, (dict, list, str)):
            return False
        if isinstance(actual, str) and not isinstance(expected, str):
            return False
        return expected in actual
    if op == "in":
        if not isinstance(expected, (dict, list, str)):
            return False
        if isinstance(expected, str) and not isinstance(actual, str):
            return False
        return actual in expected
    raise ValueError(f"unsupported condition operator: {op}")


def _check(state: AssemblyState, condition: Condition, *, phase: str) -> ValidationResult:
    passed = evaluate_condition(state, condition)
    actual = _lookup(_state_payload(state), condition.path)
    return ValidationResult(
        verifier=f"core.operation_{phase}",
        status=ValidationStatus.PASS if passed else ValidationStatus.FAIL,
        code=condition.code or (f"{phase}_satisfied" if passed else f"{phase}_failed"),
        message=condition.message or f"{condition.path} {condition.operator} {condition.value!r}",
        subject=condition.path,
        details={
            "actual": None if actual is _MISSING else actual,
            "actual_present": actual is not _MISSING,
            "expected": condition.value,
            "operator": condition.operator,
            "path": condition.path,
        },
    )


def _set_path(payload: dict[str, Any], path: str, effect: Effect) -> None:
    parts = path.split(".")
    current: dict[str, Any] = payload
    for part in parts[:-1]:
        value = current.setdefault(part, {})
        if not isinstance(value, dict):
            raise ValueError(f"cannot descend through non-mapping state path: {path}")
        current = value
    key = parts[-1]
    prior = current.get(key, _MISSING)
    if effect.operator == "set":
        current[key] = deepcopy(effect.value)
    elif effect.operator == "increment":
        if (
            prior is _MISSING
            or isinstance(prior, bool)
            or not isinstance(prior, (int, float))
        ):
            raise ValueError(f"increment requires an existing numeric value: {path}")
        result = prior + effect.value
        if not math.isfinite(result):
            raise ValueError(f"increment produced a non-finite value: {path}")
        current[key] = result
    elif effect.operator == "add":
        if prior is _MISSING:
            current[key] = [deepcopy(effect.value)]
        elif isinstance(prior, set):
            prior.add(effect.value)
        elif isinstance(prior, list):
            if effect.value not in prior:
                prior.append(effect.value)
        else:
            raise ValueError(f"add requires a list or set: {path}")
    elif effect.operator == "remove":
        if isinstance(prior, set):
            prior.discard(effect.value)
        elif isinstance(prior, list):
            if effect.value in prior:
                prior.remove(effect.value)
        else:
            raise ValueError(f"remove requires a list or set: {path}")
    else:
        raise ValueError(f"unsupported effect operator: {effect.operator}")


def _diff(before: Any, after: Any, prefix: str = "") -> list[StateDiff]:
    if before == after:
        return []
    if isinstance(before, dict) and isinstance(after, dict):
        result: list[StateDiff] = []
        for key in sorted(before.keys() | after.keys()):
            path = f"{prefix}.{key}" if prefix else str(key)
            result.extend(_diff(before.get(key, _MISSING), after.get(key, _MISSING), path))
        return result
    clean_before = None if before is _MISSING else before
    clean_after = None if after is _MISSING else after
    return [StateDiff(path=prefix, before=clean_before, after=clean_after)]


def apply_operation(
    state: AssemblyState,
    operation: Operation,
) -> tuple[AssemblyState, TransitionRecord]:
    """Apply one operation only when all preconditions and postconditions pass."""

    before_payload = _state_payload(state)
    before_hash = content_hash(before_payload)
    preconditions = [_check(state, item, phase="precondition") for item in operation.preconditions]
    if any(not item.passed for item in preconditions):
        return state, TransitionRecord(
            operation_id=operation.id,
            status=ValidationStatus.FAIL,
            before_hash=before_hash,
            after_hash=before_hash,
            before_revision=state.revision,
            after_revision=state.revision,
            diffs=[],
            checks=preconditions,
        )

    candidate_payload = deepcopy(before_payload)
    for effect in operation.effects:
        try:
            _set_path(candidate_payload, effect.path, effect)
        except (TypeError, ValueError) as exc:
            checks = [
                *preconditions,
                ValidationResult(
                    verifier="core.operation_effect",
                    status=ValidationStatus.FAIL,
                    code="effect_application_failed",
                    message="operation effect could not be applied safely",
                    subject=effect.path,
                    details={
                        "error": str(exc),
                        "operator": effect.operator,
                        "path": effect.path,
                    },
                ),
            ]
            return state, TransitionRecord(
                operation_id=operation.id,
                status=ValidationStatus.FAIL,
                before_hash=before_hash,
                after_hash=before_hash,
                before_revision=state.revision,
                after_revision=state.revision,
                diffs=[],
                checks=checks,
            )
    candidate_payload["revision"] = state.revision + 1
    candidate_payload["applied_operations"] = [*state.applied_operations, operation.id]
    try:
        candidate = AssemblyState.model_validate(candidate_payload)
    except ValidationError as exc:
        checks = [
            *preconditions,
            ValidationResult(
                verifier="core.operation_effect",
                status=ValidationStatus.FAIL,
                code="invalid_effect_result",
                message="operation effects produced an invalid assembly state",
                subject=operation.id,
                details={
                    "errors": exc.errors(
                        include_context=False,
                        include_input=False,
                        include_url=False,
                    )
                },
            ),
        ]
        return state, TransitionRecord(
            operation_id=operation.id,
            status=ValidationStatus.FAIL,
            before_hash=before_hash,
            after_hash=before_hash,
            before_revision=state.revision,
            after_revision=state.revision,
            diffs=[],
            checks=checks,
        )
    success = [_check(candidate, item, phase="success_check") for item in operation.success_checks]
    checks = [*preconditions, *success]
    if any(not item.passed for item in success):
        return state, TransitionRecord(
            operation_id=operation.id,
            status=ValidationStatus.FAIL,
            before_hash=before_hash,
            after_hash=before_hash,
            before_revision=state.revision,
            after_revision=state.revision,
            diffs=[],
            checks=checks,
        )
    after_payload = _state_payload(candidate)
    return candidate, TransitionRecord(
        operation_id=operation.id,
        status=ValidationStatus.PASS,
        before_hash=before_hash,
        after_hash=content_hash(after_payload),
        before_revision=state.revision,
        after_revision=candidate.revision,
        diffs=_diff(before_payload, after_payload),
        checks=checks,
    )
