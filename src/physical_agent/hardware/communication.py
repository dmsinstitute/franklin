"""Communication as deliberate world-model transformation.

From the Franklin architecture: a message is an action intended to update a
receiver's model. Messages are typed records with an intended FEL/world-model
delta, ranked by a utility function that prefers probable updates, goal
progress, and information gain while penalizing ambiguity and length. Questions
are active model repair: they exist because a missing proposition blocks a
choice.

``expected_information_gain`` here is a free float, typically a count of new
propositions. It is not rewrite-compression density (high world-model extent
per rewrite — ``E=mc^2`` vs small talk). That measure lives in
``rewrite_space``.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .world_model import WorldPattern


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


MessageKind = Literal["explanation", "question", "alert", "command", "module"]


class CommunicationAct(BaseModel):
    """One message with its intended world-model update."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: MessageKind = "explanation"
    sender: str = "franklin"
    receiver: str = "user"
    message: str
    intended_update: list[WorldPattern] = Field(default_factory=list)
    intended_behavior: dict[str, Any] | None = None
    expected_information_gain: float = Field(
        default=0.0,
        ge=0.0,
        description="Free float, usually new-proposition count; not rewrite-compression density.",
    )
    ambiguity: float = Field(default=0.0, ge=0.0, le=1.0)
    receiver_processing_cost: float = Field(default=0.0, ge=0.0)
    length_cost: float = 0.0
    note: str = ""

    @model_validator(mode="after")
    def _validate_act(self) -> CommunicationAct:
        if not self.id.strip() or not self.message.strip():
            raise ValueError("communication act id and message must be non-empty")
        if self.length_cost == 0.0:
            self.length_cost = round(len(self.message) / 500.0, 4)
        return self


@gated("communication.rank_messages")
def rank_messages(
    acts: list[CommunicationAct],
    *,
    goal_progress_prior: float = 0.0,
) -> list[dict[str, Any]]:
    """Rank candidate messages by communication utility."""
    scored: list[dict[str, Any]] = []
    for act in acts:
        update_probability = (
            1.0 if act.intended_update else 0.4
        ) * max(0.0, 1.0 - act.ambiguity)
        utility = (
            update_probability
            + goal_progress_prior
            + act.expected_information_gain
            - act.ambiguity
            - act.receiver_processing_cost
            - act.length_cost
        )
        scored.append(
            {
                "id": act.id,
                "kind": act.kind,
                "message": act.message,
                "update_probability": round(update_probability, 6),
                "utility": round(utility, 6),
                "intended_update": [
                    item.model_dump(mode="json") for item in act.intended_update
                ],
                "intended_behavior": act.intended_behavior,
                "note": act.note,
            }
        )
    scored.sort(key=lambda item: item["utility"], reverse=True)
    return scored


def question_for_missing(
    *,
    goal: str,
    missing_proposition: str,
    candidates: list[str],
    reason: str = "",
) -> CommunicationAct:
    """Generate the minimum useful question when a fact blocks a choice."""
    message = (
        f"What is the value of '{missing_proposition}'? "
        f"It is required to choose among: {', '.join(candidates) or 'the candidates'}."
    )
    return CommunicationAct(
        id=f"q_{_sha256(message)[:12]}",
        kind="question",
        message=message,
        intended_update=[
            WorldPattern(
                id=f"missing_{_sha256(missing_proposition)[:10]}",
                kind="state",
                proposition=f"the value of {missing_proposition} is known",
                payload={"goal": goal, "candidates": candidates, "reason": reason},
                confidence=1.0,
                source="communication_planner",
            )
        ],
        expected_information_gain=1.0,
        ambiguity=0.0,
        note=reason or "missing proposition blocks candidate selection",
    )


class ModuleMessage(BaseModel):
    """A structured internal message between Franklin modules."""

    model_config = ConfigDict(extra="forbid")

    sender: str
    receiver: str
    world_delta: list[WorldPattern] = Field(default_factory=list)
    relevance_to_goal: list[str] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)
    requested_response: str | None = None
    timestamp_utc: str = ""

    @model_validator(mode="after")
    def _validate_message(self) -> ModuleMessage:
        if not self.sender.strip() or not self.receiver.strip():
            raise ValueError("module message sender and receiver must be non-empty")
        return self


def module_message(
    *,
    sender: str,
    receiver: str,
    world_delta: list[dict[str, Any]] | None = None,
    relevance_to_goal: list[str] | None = None,
    uncertainty: list[str] | None = None,
    requested_response: str | None = None,
) -> ModuleMessage:
    import datetime as _dt

    return ModuleMessage(
        sender=sender,
        receiver=receiver,
        world_delta=[
            WorldPattern.model_validate(item) for item in (world_delta or [])
        ],
        relevance_to_goal=list(relevance_to_goal or []),
        uncertainty=list(uncertainty or []),
        requested_response=requested_response,
        timestamp_utc=_dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
    )


class ReceiverModel(BaseModel):
    """Estimated model of what the receiver currently believes (spec §14)."""

    model_config = ConfigDict(extra="forbid")

    receiver_id: str
    known_patterns: list[str] = Field(default_factory=list)
    missing_patterns: list[str] = Field(default_factory=list)
    confidence: dict[str, float] = Field(default_factory=dict)

    def knows(self, proposition: str) -> bool:
        return proposition in self.known_patterns

    def is_missing(self, proposition: str) -> bool:
        return proposition in self.missing_patterns or proposition not in self.known_patterns


@gated("communication.estimate_receiver_update")
def estimate_receiver_update(
    *,
    fel_delta: list[WorldPattern],
    receiver: ReceiverModel,
) -> dict[str, Any]:
    """Which FEL delta items actually update the receiver's estimated model."""
    would_update: list[str] = []
    already_known: list[str] = []
    for item in fel_delta:
        if receiver.is_missing(item.proposition):
            would_update.append(item.proposition)
        else:
            already_known.append(item.proposition)
    return {
        "would_update": would_update,
        "already_known": already_known,
        "estimated_information_gain": float(len(would_update)),
        "ambiguity": 0.0 if would_update else 1.0,
    }


def compress_fel_delta(
    fel_delta: list[WorldPattern],
    *,
    receiver: ReceiverModel | None = None,
    max_propositions: int = 3,
) -> tuple[str, list[WorldPattern]]:
    """Compress FEL delta into the shortest message that still causes intended update (spec §34)."""
    if receiver is not None:
        filtered = [item for item in fel_delta if receiver.is_missing(item.proposition)]
    else:
        filtered = list(fel_delta)
    selected = filtered[:max_propositions]
    message = " ".join(item.proposition for item in selected) if selected else "No new information."
    return message, selected


def explain_for_receiver(
    target_update: list[WorldPattern],
    receiver: ReceiverModel,
    *,
    sender: str = "franklin",
) -> CommunicationAct:
    """Generate explanation optimized for estimated receiver model (spec §15)."""
    estimated = estimate_receiver_update(fel_delta=target_update, receiver=receiver)
    message, selected = compress_fel_delta(target_update, receiver=receiver)
    return CommunicationAct(
        id=f"exp_{_sha256(message)[:12]}",
        kind="explanation",
        sender=sender,
        receiver=receiver.receiver_id,
        message=message or "Explanation of the intended update.",
        intended_update=selected,
        expected_information_gain=float(estimated["estimated_information_gain"]),
        ambiguity=float(estimated["ambiguity"]),
        note=f"would_update={estimated['would_update']}",
    )


def communication_schema() -> dict[str, Any]:
    return {
        "act": CommunicationAct.model_json_schema(),
        "module_message": ModuleMessage.model_json_schema(),
        "receiver_model": ReceiverModel.model_json_schema(),
        "physical_validation": False,
    }


__all__ = [
    "CommunicationAct",
    "MessageKind",
    "ModuleMessage",
    "ReceiverModel",
    "communication_schema",
    "compress_fel_delta",
    "estimate_receiver_update",
    "explain_for_receiver",
    "module_message",
    "question_for_missing",
    "rank_messages",
]
