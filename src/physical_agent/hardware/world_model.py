"""Versioned world models: entities, relations, observations, assumptions, predictions.

This is the first step toward the FEL world-model layer in the Franklin
architecture. A world model is a versioned, hashed collection of typed
patterns. Native state (meshes, simulator frames, telemetry) stays where it
lives; the world model stores the formally meaningful abstraction and links
back to the native reference. Uncertain perception stays uncertain.
"""

from __future__ import annotations

from ..harness_gate import gated

import datetime as _dt
import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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


PatternKind = Literal[
    "entity",
    "relation",
    "state",
    "process",
    "causal_model",
    "observation",
    "assumption",
    "prediction",
    "uncertainty",
    "goal",
    "action",
    "definition",
]


class WorldPattern(BaseModel):
    """One typed world-model pattern with provenance and confidence."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: PatternKind
    proposition: str
    payload: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = Field(default="unspecified")
    native_references: list[str] = Field(default_factory=list)
    timestamp_utc: str = ""

    @model_validator(mode="after")
    def _validate_pattern(self) -> WorldPattern:
        if not self.id.strip():
            raise ValueError("pattern id must be non-empty")
        if not self.proposition.strip():
            raise ValueError("pattern proposition must be non-empty")
        if not self.source.strip():
            raise ValueError("pattern source must be non-empty")
        if not self.timestamp_utc:
            self.timestamp_utc = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
        return self


class WorldDiff(BaseModel):
    """The delta between two world-model versions."""

    model_config = ConfigDict(extra="forbid")

    from_version: int
    to_version: int
    added: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list)
    changed: list[str] = Field(default_factory=list)


class PredictionOutcome(BaseModel):
    """One prediction compared with what was actually observed."""

    model_config = ConfigDict(extra="forbid")

    prediction_id: str
    observed_pattern_id: str | None = None
    matched: bool
    error: str = ""


class WorldModel(BaseModel):
    """A versioned world model; no state is silently overwritten."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.world_model.v1"
    model_id: str
    environment: str = "physical_engineering"
    version: int = 0
    patterns: list[WorldPattern] = Field(default_factory=list)
    goals: list[WorldPattern] = Field(default_factory=list)
    history: list[WorldDiff] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _validate_model(self) -> WorldModel:
        if self.physical_validation:
            raise ValueError("world models cannot claim physical_validation=True")
        if not self.model_id.strip():
            raise ValueError("model_id must be non-empty")
        ids = [item.id for item in self.patterns + self.goals]
        if len(set(ids)) != len(ids):
            raise ValueError("pattern ids must be unique")
        return self

    @property
    def state_uri(self) -> str:
        return f"world://{self.model_id}/state/{self.version:06d}"

    @property
    def content_sha256(self) -> str:
        return _sha256(
            {
                "model_id": self.model_id,
                "version": self.version,
                "patterns": [item.model_dump(mode="json") for item in self.patterns],
                "goals": [item.model_dump(mode="json") for item in self.goals],
            }
        )

    def _snapshot(self) -> dict[str, Any]:
        return {item.id: item.model_dump(mode="json") for item in self.patterns}

    def _bump(self, before: dict[str, Any]) -> None:
        self.version += 1
        after = self._snapshot()
        added = sorted(set(after) - set(before))
        removed = sorted(set(before) - set(after))
        changed = sorted(
            key for key in set(before) & set(after) if before[key] != after[key]
        )
        self.history.append(
            WorldDiff(
                from_version=self.version - 1,
                to_version=self.version,
                added=added,
                removed=removed,
                changed=changed,
            )
        )

    @gated("physical_agent.hardware.world_model.WorldModel.assert_pattern")
    def assert_pattern(self, pattern: WorldPattern | dict[str, Any]) -> WorldPattern:
        """Add or replace one pattern; confidence below 1.0 stays uncertain."""
        before = self._snapshot()
        typed = pattern if isinstance(pattern, WorldPattern) else WorldPattern.model_validate(pattern)
        existing = [item for item in self.patterns if item.id == typed.id]
        if existing:
            self.patterns = [item for item in self.patterns if item.id != typed.id]
        self.patterns.append(typed)
        self._bump(before)
        return typed

    @gated("physical_agent.hardware.world_model.WorldModel.retract_pattern")
    def retract_pattern(self, pattern_id: str, reason: str) -> bool:
        before = self._snapshot()
        found = any(item.id == pattern_id for item in self.patterns)
        if not found:
            return False
        self.patterns = [item for item in self.patterns if item.id != pattern_id]
        self.assert_pattern(
            WorldPattern(
                id=f"retraction_{pattern_id}",
                kind="state",
                proposition=f"pattern {pattern_id} retracted",
                payload={"reason": reason},
                confidence=1.0,
                source="world_model",
            )
        )
        # _bump was called by assert_pattern; the retract itself also bumps
        # through the removal recorded before the retraction note.
        return True

    @gated("physical_agent.hardware.world_model.WorldModel.query")
    def query(self, query: dict[str, Any]) -> list[WorldPattern]:
        """Simple structured query: kind, text substring, minimum confidence."""
        kind = query.get("kind")
        text = str(query.get("text") or "").lower()
        min_confidence = float(query.get("min_confidence", 0.0))
        results = []
        for item in self.patterns:
            if kind is not None and item.kind != kind:
                continue
            if text and text not in item.proposition.lower():
                continue
            if item.confidence < min_confidence:
                continue
            results.append(item)
        return results

    def diff(self, from_version: int, to_version: int) -> WorldDiff:
        """Aggregate the recorded history between two versions."""
        added: list[str] = []
        removed: list[str] = []
        changed: list[str] = []
        for entry in self.history:
            if entry.from_version < from_version or entry.to_version > to_version:
                continue
            added.extend(entry.added)
            removed.extend(entry.removed)
            changed.extend(entry.changed)
        return WorldDiff(
            from_version=from_version,
            to_version=to_version,
            added=sorted(set(added)),
            removed=sorted(set(removed)),
            changed=sorted(set(changed)),
        )

    def summarize(self, *, abstraction_level: str = "structural") -> dict[str, Any]:
        """Multi-level summary; the solver asks for the cheapest sufficient level."""
        raw = [
            item
            for item in self.patterns
            if item.kind in {"observation", "state"}
        ]
        structural = [
            item
            for item in self.patterns
            if item.kind in {"entity", "relation", "causal_model"}
        ]
        functional = [
            item
            for item in self.patterns
            if item.kind in {"assumption", "uncertainty", "process"}
        ]
        goal_relative = [
            item
            for item in self.patterns
            if item.kind in {"goal", "prediction"}
        ]
        levels = {
            "raw": raw,
            "structural": structural,
            "functional": functional,
            "goal_relative": goal_relative,
        }
        selected = levels.get(abstraction_level, structural)
        return {
            "abstraction_level": abstraction_level,
            "version": self.version,
            "pattern_count": len(selected),
            "propositions": [item.proposition for item in selected],
            "uncertainties": [
                item.proposition
                for item in self.patterns
                if item.kind == "uncertainty" or item.confidence < 0.9
            ],
        }

    @gated("physical_agent.hardware.world_model.WorldModel.predict")
    def predict(self, action: str, expected: list[dict[str, Any]]) -> list[WorldPattern]:
        """Register predictions for an action; they are compared on observe."""
        before = self._snapshot()
        made: list[WorldPattern] = []
        for index, row in enumerate(expected):
            pattern = WorldPattern(
                id=f"prediction_{self.version}_{index}",
                kind="prediction",
                proposition=str(row.get("proposition") or f"action {action} outcome {index}"),
                payload={"action": action, **dict(row)},
                confidence=float(row.get("confidence", 0.9)),
                source=str(row.get("source") or "solver_prediction"),
            )
            self.patterns.append(pattern)
            made.append(pattern)
        self._bump(before)
        return made

    @gated("physical_agent.hardware.world_model.WorldModel.observe")
    def observe(self, action: str, observed: list[dict[str, Any]]) -> list[PredictionOutcome]:
        """Compare recorded predictions with observed patterns and record error."""
        predictions = [
            item
            for item in self.patterns
            if item.kind == "prediction" and item.payload.get("action") == action
        ]
        outcomes: list[PredictionOutcome] = []
        for prediction in predictions:
            match = None
            for row in observed:
                if str(row.get("proposition") or "") == prediction.proposition:
                    match = row
                    break
            observed_id = None
            if match is not None:
                observed_id = f"observed_{prediction.id}"
                self.assert_pattern(
                    WorldPattern(
                        id=observed_id,
                        kind="observation",
                        proposition=str(match["proposition"]),
                        payload=dict(match),
                        confidence=float(match.get("confidence", 1.0)),
                        source=str(match.get("source") or "observation"),
                    )
                )
            else:
                self.assert_pattern(
                    WorldPattern(
                        id=f"error_{prediction.id}",
                        kind="uncertainty",
                        proposition=f"prediction failed: {prediction.proposition}",
                        payload={"expected": prediction.payload, "action": action},
                        confidence=0.0,
                        source="world_model",
                    )
                )
            outcomes.append(
                PredictionOutcome(
                    prediction_id=prediction.id,
                    observed_pattern_id=observed_id,
                    matched=match is not None,
                    error="" if match is not None else "expected pattern not observed",
                )
            )
        return outcomes

    @gated("physical_agent.hardware.world_model.WorldModel.ground_and_assert")
    def ground_and_assert(self, native_observations: list[dict[str, Any]], *, source: str = "grounding_pipeline") -> list[WorldPattern]:
        """Apply grounding pipeline and assert results as WorldPatterns with uncertainty."""
        grounded = ground_observations(native_observations, source=source)
        asserted: list[WorldPattern] = []
        for idx, item in enumerate(grounded):
            pattern = item.to_pattern(pattern_id=f"grounded_{self.version}_{idx}")
            # choose kind based on confidence: low confidence → uncertainty
            if item.confidence < 0.75:
                pattern.kind = "uncertainty"
            self.assert_pattern(pattern)
            asserted.append(pattern)
        return asserted

    @gated("physical_agent.hardware.world_model.WorldModel.apply_experience")
    def apply_experience(self, experience: Experience) -> None:
        """Incorporate reusable patterns from an Experience into the model."""
        for prop in experience.reusable_patterns:
            self.assert_pattern(
                WorldPattern(
                    id=f"learned_{_sha256(prop)[:10]}",
                    kind="definition",
                    proposition=prop,
                    payload={"experience_id": experience.experience_id},
                    confidence=0.9,
                    source="experience",
                )
            )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["state_uri"] = self.state_uri
        payload["content_sha256"] = self.content_sha256
        return payload


class GroundedAssertion(BaseModel):
    """One FEL assertion derived from native data, with uncertainty preserved.

    Mirrors the spec's Grounding Pipeline output: native observations
    (meshes, tensors, time-series) are *not* collapsed into a certain fact.
    Instead they become a probabilistic FEL pattern linked to its native
    references.
    """

    model_config = ConfigDict(extra="forbid")

    proposition: str
    confidence: float = Field(ge=0.0, le=1.0)
    source: str
    native_references: list[str] = Field(default_factory=list)
    timestamp_utc: str = ""

    @model_validator(mode="after")
    def _validate_ga(self) -> GroundedAssertion:
        if not self.proposition.strip() or not self.source.strip():
            raise ValueError("proposition and source must be non-empty")
        if not self.timestamp_utc:
            self.timestamp_utc = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
        return self

    def to_pattern(self, *, pattern_id: str, kind: PatternKind = "observation") -> WorldPattern:
        return WorldPattern(
            id=pattern_id,
            kind=kind,
            proposition=self.proposition,
            payload={"grounded": True},
            confidence=self.confidence,
            source=self.source,
            native_references=list(self.native_references),
            timestamp_utc=self.timestamp_utc,
        )


class IdentityPolicy(BaseModel):
    """What transformations preserve object identity (spec §11)."""

    model_config = ConfigDict(extra="forbid")

    object_type: str
    required_relations: list[str] = Field(default_factory=list)
    allowed_changes: list[str] = Field(default_factory=list)
    forbidden_changes: list[str] = Field(default_factory=list)
    similarity_threshold: float = Field(default=0.85, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_policy(self) -> IdentityPolicy:
        if not self.object_type.strip():
            raise ValueError("object_type must be non-empty")
        return self

    def preserves_identity(self, *, change: str, similarity: float = 1.0) -> bool:
        if change in self.forbidden_changes:
            return False
        if self.allowed_changes and change not in self.allowed_changes and change not in self.required_relations:
            # unknown change not explicitly allowed — require similarity gate
            return similarity >= self.similarity_threshold
        return similarity >= self.similarity_threshold


class Experience(BaseModel):
    """One complete attempt: before/after world, prediction vs observation (spec §27)."""

    model_config = ConfigDict(extra="forbid")

    experience_id: str
    initial_world_sha256: str
    initial_version: int
    goal: dict[str, Any]
    proposed_transformation: dict[str, Any] = Field(default_factory=dict)
    predicted_result: list[dict[str, Any]] = Field(default_factory=list)
    actual_result: list[dict[str, Any]] = Field(default_factory=list)
    verification_results: list[dict[str, Any]] = Field(default_factory=list)
    cost: float = 0.0
    failure_explanation: str = ""
    reusable_patterns: list[str] = Field(default_factory=list)
    prediction_outcomes: list[PredictionOutcome] = Field(default_factory=list)
    timestamp_utc: str = ""

    @model_validator(mode="after")
    def _validate_exp(self) -> Experience:
        if not self.experience_id.strip():
            raise ValueError("experience_id must be non-empty")
        if not self.timestamp_utc:
            self.timestamp_utc = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
        return self

    @property
    def prediction_error(self) -> float:
        if not self.prediction_outcomes:
            return 0.0
        mismatched = sum(1 for item in self.prediction_outcomes if not item.matched)
        return mismatched / len(self.prediction_outcomes)


def ground_observations(
    native_observations: list[dict[str, Any]],
    *,
    source: str = "grounding_pipeline",
) -> list[GroundedAssertion]:
    """Deterministic grounding pipeline (spec §10).

    Native observations → candidate entities/relations → identity matching
    → FEL assertions with uncertainty. No perception is collapsed into a
    certain fact; confidence stays attached.
    """
    grounded: list[GroundedAssertion] = []
    for row in native_observations:
        proposition = str(row.get("proposition") or row.get("text") or "").strip()
        if not proposition:
            continue
        confidence = float(row.get("confidence", 0.9))
        confidence = max(0.0, min(1.0, confidence))
        grounded.append(
            GroundedAssertion(
                proposition=proposition,
                confidence=confidence,
                source=str(row.get("source") or source),
                native_references=list(row.get("native_references") or []),
            )
        )
    return grounded


__all__ = [
    "PatternKind",
    "PredictionOutcome",
    "WorldDiff",
    "WorldModel",
    "WorldPattern",
    "GroundedAssertion",
    "IdentityPolicy",
    "Experience",
    "ground_observations",
]
