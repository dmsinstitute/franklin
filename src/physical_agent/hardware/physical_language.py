"""Franklin Physical Language v1.0 — structured physical state and transitions.

Pixels, meshes, CAD, equations, and prose are interfaces. The canonical
internal object here is a typed physical state plus the transformations that
take it into other states. This module is the shared intermediate between
perception, reasoning, simulation, control, and design.

Two layers:

* **FEEL / explicit layer (this module):** closed vocabulary of entity,
  relation, property, capability, constraint, goal, and action primitives;
  checkable, hashable, projectable into :class:`WorldModel` and FEL.
* **Learned physical tokens:** hash-bag encoder + trainable linear codebook
  (:mod:`physical_language_runtime`) compresses states to latents and decodes
  approximately. Estimated unless sealed under measured evidence.

Core loop:

    observation → physical representation → candidate transition
    → simulation/verification → physical outcome → model update

v1.0 is the stable language contract: vocabulary, state IR, transitions,
curriculum briefs, and WorldModel projection. Runtime search, plant backends,
and sim-to-real sealing live in :mod:`physical_language_runtime`.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .world_model import WorldModel, WorldPattern

SCHEMA_ID = "franklin.physical_language.v1"
SCHEMA_ID_V0 = "franklin.physical_language.v0_1"
COMPATIBLE_SCHEMA_IDS = (SCHEMA_ID, SCHEMA_ID_V0)
LANGUAGE_VERSION = "1.0.0"
TRANSITION_SCHEMA_ID = "franklin.physical_transition.v1"

# ---------------------------------------------------------------------------
# Closed vocabulary (≈28 primitives)
# ---------------------------------------------------------------------------

EntityKind = Literal[
    "part",
    "object",
    "agent",
    "tool",
    "material",
    "surface",
    "joint",
    "fixture",
]

RelationKind = Literal[
    "connected_to",
    "inside",
    "touching",
    "supporting",
    "constrained_by",
    "aligned_with",
    "clear_of",
]

PropertyKind = Literal[
    "mass",
    "pose",
    "stiffness",
    "friction",
    "temperature",
    "dimensions",
    "velocity",
    "acceleration",
    "force",
    "torque",
    "energy",
    "charge",
]

CapabilityKind = Literal[
    "graspable",
    "rotatable",
    "actuated",
    "cuttable",
    "fastenable",
    "traversable",
]

ConstraintKind = Literal[
    "collision_limit",
    "joint_limit",
    "structural_limit",
    "safety_bound",
]

ActionKind = Literal[
    "contact",
    "constrain_relative",
    "release",
    "translate",
    "rotate",
    "actuate",
    "support_transfer",
]

GoalKind = Literal[
    "at_pose",
    "holding",
    "clear_path",
    "invariant",
]

EvidenceStatus = Literal["missing", "estimated", "declared", "computed", "measured"]

CurriculumStage = Literal[
    "actuator_control",
    "reaching_contact",
    "grasping",
    "manipulation",
    "locomotion",
    "locomotion_manipulation",
    "tool_use",
    "multi_step",
    "novel_environments",
    "autonomous_engineering",
]

PRIMITIVE_CATALOG: dict[str, tuple[str, ...]] = {
    "entity": (
        "part",
        "object",
        "agent",
        "tool",
        "material",
        "surface",
        "joint",
        "fixture",
    ),
    "relation": (
        "connected_to",
        "inside",
        "touching",
        "supporting",
        "constrained_by",
        "aligned_with",
        "clear_of",
    ),
    "property": (
        "mass",
        "pose",
        "stiffness",
        "friction",
        "temperature",
        "dimensions",
        "velocity",
        "acceleration",
        "force",
        "torque",
        "energy",
        "charge",
    ),
    "capability": (
        "graspable",
        "rotatable",
        "actuated",
        "cuttable",
        "fastenable",
        "traversable",
    ),
    "constraint": (
        "collision_limit",
        "joint_limit",
        "structural_limit",
        "safety_bound",
    ),
    "action": (
        "contact",
        "constrain_relative",
        "release",
        "translate",
        "rotate",
        "actuate",
        "support_transfer",
    ),
    "goal": ("at_pose", "holding", "clear_path", "invariant"),
}


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode(
            "utf-8"
        )
    ).hexdigest()


def _status_ok(status: EvidenceStatus) -> bool:
    return status != "missing"


# ---------------------------------------------------------------------------
# IR types
# ---------------------------------------------------------------------------


class PhysicalEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: EntityKind
    label: str = ""
    native_references: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    status: EvidenceStatus = "declared"

    @model_validator(mode="after")
    def _check(self) -> PhysicalEntity:
        if not self.id.strip():
            raise ValueError("entity id must be non-empty")
        return self


class PhysicalRelation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: RelationKind
    subject: str
    object: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    status: EvidenceStatus = "declared"
    payload: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> PhysicalRelation:
        if not self.id.strip():
            raise ValueError("relation id must be non-empty")
        if not self.subject.strip() or not self.object.strip():
            raise ValueError("relation subject/object must be non-empty")
        return self


class PhysicalProperty(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: PropertyKind
    entity: str
    value: Any = None
    unit: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    status: EvidenceStatus = "declared"

    @model_validator(mode="after")
    def _check(self) -> PhysicalProperty:
        if not self.id.strip() or not self.entity.strip():
            raise ValueError("property id and entity must be non-empty")
        if self.value is None and self.status not in {"missing", "estimated"}:
            raise ValueError("property value missing unless status is missing/estimated")
        return self


class PhysicalCapability(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: CapabilityKind
    entity: str
    enabled: bool = True
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    status: EvidenceStatus = "declared"


class PhysicalConstraint(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: ConstraintKind
    entities: list[str] = Field(default_factory=list)
    predicate: str = ""
    bounds: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    status: EvidenceStatus = "declared"


class PhysicalGoal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: GoalKind
    entities: list[str] = Field(default_factory=list)
    predicate: str = ""
    target: dict[str, Any] = Field(default_factory=dict)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    status: EvidenceStatus = "declared"


class TransitionEffect(BaseModel):
    """One predicted or required change to the physical state."""

    model_config = ConfigDict(extra="forbid")

    op: Literal["assert_relation", "retract_relation", "set_property", "assert_capability"]
    kind: str = ""
    subject: str = ""
    object: str = ""
    entity: str = ""
    value: Any = None
    payload: dict[str, Any] = Field(default_factory=dict)


class PhysicalAction(BaseModel):
    """An action as a state transition, not a robot-specific command.

    Example: grasp(hand, cup) ≈ contact → constrain_relative → cup follows hand.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: ActionKind
    actors: list[str] = Field(default_factory=list)
    patients: list[str] = Field(default_factory=list)
    preconditions: list[str] = Field(default_factory=list)
    effects: list[TransitionEffect] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    status: EvidenceStatus = "estimated"
    note: str = ""

    @model_validator(mode="after")
    def _check(self) -> PhysicalAction:
        if not self.id.strip():
            raise ValueError("action id must be non-empty")
        return self


class LearnedPhysicalToken(BaseModel):
    """Placeholder for neural physical latents (v0.1 seam only)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    concept: str = ""
    embedding_ref: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    status: EvidenceStatus = "estimated"
    fidelity: str = "estimated_latent"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _check(self) -> LearnedPhysicalToken:
        if self.physical_validation:
            raise ValueError("learned tokens cannot claim physical_validation")
        if self.status == "measured":
            raise ValueError("learned tokens cannot be measured without sealing the state")
        return self


class UncertaintyBelief(BaseModel):
    """Explicit uncertainty over an unknown physical fact (v1)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    about: str
    distribution: Literal["point", "interval", "categorical", "unknown"] = "unknown"
    mean: Any = None
    low: Any = None
    high: Any = None
    categories: dict[str, float] = Field(default_factory=dict)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    status: EvidenceStatus = "estimated"


class PhysicalState(BaseModel):
    """Canonical structured physical state for reasoning and transitions."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    language_version: str = LANGUAGE_VERSION
    state_id: str
    entities: list[PhysicalEntity] = Field(default_factory=list)
    relations: list[PhysicalRelation] = Field(default_factory=list)
    properties: list[PhysicalProperty] = Field(default_factory=list)
    capabilities: list[PhysicalCapability] = Field(default_factory=list)
    constraints: list[PhysicalConstraint] = Field(default_factory=list)
    goals: list[PhysicalGoal] = Field(default_factory=list)
    actions: list[PhysicalAction] = Field(default_factory=list)
    learned_tokens: list[LearnedPhysicalToken] = Field(default_factory=list)
    uncertainties: list[UncertaintyBelief] = Field(default_factory=list)
    uncertainty_notes: list[str] = Field(default_factory=list)
    fidelity: str = "estimated"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _check(self) -> PhysicalState:
        if not self.state_id.strip():
            raise ValueError("state_id must be non-empty")
        if self.schema_id not in COMPATIBLE_SCHEMA_IDS:
            raise ValueError(
                f"unsupported schema_id {self.schema_id!r}; "
                f"compatible={COMPATIBLE_SCHEMA_IDS}"
            )
        # Normalize legacy documents to v1 on load.
        if self.schema_id == SCHEMA_ID_V0:
            self.schema_id = SCHEMA_ID
            self.language_version = LANGUAGE_VERSION
        ids = [e.id for e in self.entities]
        if len(set(ids)) != len(ids):
            raise ValueError("entity ids must be unique")
        if self.physical_validation:
            if self.fidelity != "measured":
                raise ValueError(
                    "physical_validation=True requires fidelity='measured'"
                )
            bad_props = [p.id for p in self.properties if p.status != "measured"]
            bad_rels = [r.id for r in self.relations if r.status != "measured"]
            if bad_props or bad_rels:
                raise ValueError(
                    "physical_validation=True requires all properties/relations "
                    f"measured; open props={bad_props} rels={bad_rels}"
                )
        # Lift free-text notes into UncertaintyBelief when none declared.
        if self.uncertainty_notes and not self.uncertainties:
            self.uncertainties = [
                UncertaintyBelief(
                    id=f"note_{index}",
                    about=note,
                    distribution="unknown",
                    confidence=0.5,
                    status="estimated",
                )
                for index, note in enumerate(self.uncertainty_notes)
            ]
        return self

    @property
    def content_sha256(self) -> str:
        return _sha256(self.model_dump(mode="json"))

    def entity_ids(self) -> set[str]:
        return {item.id for item in self.entities}

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["content_sha256"] = self.content_sha256
        return payload


class TransitionPrediction(BaseModel):
    """Forward prediction of next_state given current_state + action."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = TRANSITION_SCHEMA_ID
    action_id: str
    next_state: PhysicalState
    applied_effects: list[TransitionEffect] = Field(default_factory=list)
    blocked_by: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    fidelity: str = "estimated_symbolic"
    physical_validation: bool = False
    counterfactual: bool = False

    @model_validator(mode="after")
    def _check(self) -> TransitionPrediction:
        if self.physical_validation:
            raise ValueError("transition predictions cannot claim physical_validation")
        return self


class PhysicalCheckReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ok: bool
    causes: list[str] = Field(default_factory=list)
    missing: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    primitive_counts: dict[str, int] = Field(default_factory=dict)
    content_sha256: str = ""
    fidelity: str = "estimated"
    physical_validation: bool = False


# ---------------------------------------------------------------------------
# Action macros (abstract physical operations)
# ---------------------------------------------------------------------------

ACTION_MACROS: dict[str, list[dict[str, Any]]] = {
    "grasp": [
        {"kind": "contact", "note": "establish contact between effector and object"},
        {
            "kind": "constrain_relative",
            "note": "constrain relative motion so object follows effector",
        },
    ],
    "ungrasp": [
        {"kind": "release", "note": "remove relative motion constraint"},
    ],
    "place": [
        {"kind": "contact", "note": "contact support surface"},
        {"kind": "support_transfer", "note": "transfer support to surface"},
        {"kind": "release", "note": "release effector constraint"},
    ],
}


@gated("physical_agent.hardware.physical_language.expand_action_macro")
def expand_action_macro(
    name: str,
    *,
    actor: str,
    patient: str,
    action_id: str | None = None,
) -> list[PhysicalAction]:
    """Expand an abstract operation (e.g. grasp) into primitive transitions."""

    steps = ACTION_MACROS.get(name)
    if steps is None:
        raise ValueError(f"unknown action macro {name!r}; known={sorted(ACTION_MACROS)}")
    stem = action_id or f"{name}_{actor}_{patient}"
    out: list[PhysicalAction] = []
    for index, step in enumerate(steps):
        kind = step["kind"]
        effects: list[TransitionEffect] = []
        if kind == "contact":
            effects.append(
                TransitionEffect(
                    op="assert_relation",
                    kind="touching",
                    subject=actor,
                    object=patient,
                )
            )
        elif kind == "constrain_relative":
            effects.append(
                TransitionEffect(
                    op="assert_relation",
                    kind="constrained_by",
                    subject=patient,
                    object=actor,
                    payload={"follows": True},
                )
            )
        elif kind == "release":
            effects.append(
                TransitionEffect(
                    op="retract_relation",
                    kind="constrained_by",
                    subject=patient,
                    object=actor,
                )
            )
        elif kind == "support_transfer":
            effects.append(
                TransitionEffect(
                    op="assert_relation",
                    kind="supporting",
                    subject=actor,
                    object=patient,
                )
            )
        out.append(
            PhysicalAction(
                id=f"{stem}_{index}_{kind}",
                kind=kind,  # type: ignore[arg-type]
                actors=[actor],
                patients=[patient],
                effects=effects,
                status="estimated",
                note=str(step.get("note") or ""),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Check / compile / transition
# ---------------------------------------------------------------------------


@gated("physical_language.check_physical_state")
def check_physical_state(state: PhysicalState | dict[str, Any]) -> PhysicalCheckReport:
    """Validate closed vocabulary, dangling refs, and missing evidence honesty."""

    typed = state if isinstance(state, PhysicalState) else PhysicalState.model_validate(state)
    causes: list[str] = []
    missing: list[str] = []
    warnings: list[str] = []
    known = typed.entity_ids()

    for rel in typed.relations:
        if rel.subject not in known:
            causes.append(f"relation {rel.id}: unknown subject {rel.subject!r}")
        if rel.object not in known:
            causes.append(f"relation {rel.id}: unknown object {rel.object!r}")
        if not _status_ok(rel.status) and rel.status == "missing":
            missing.append(rel.id)

    for prop in typed.properties:
        if prop.entity not in known:
            causes.append(f"property {prop.id}: unknown entity {prop.entity!r}")
        if prop.status == "missing" or prop.value is None:
            missing.append(prop.id)

    for cap in typed.capabilities:
        if cap.entity not in known:
            causes.append(f"capability {cap.id}: unknown entity {cap.entity!r}")

    for constraint in typed.constraints:
        for ent in constraint.entities:
            if ent not in known:
                causes.append(f"constraint {constraint.id}: unknown entity {ent!r}")

    for goal in typed.goals:
        for ent in goal.entities:
            if ent not in known:
                causes.append(f"goal {goal.id}: unknown entity {ent!r}")

    for action in typed.actions:
        for ent in action.actors + action.patients:
            if ent not in known:
                causes.append(f"action {action.id}: unknown entity {ent!r}")
        if not action.effects:
            warnings.append(f"action {action.id} has no effects (not a transition)")

    if typed.learned_tokens:
        warnings.append(
            f"{len(typed.learned_tokens)} learned token(s) present — estimated only"
        )

    counts = {
        "entities": len(typed.entities),
        "relations": len(typed.relations),
        "properties": len(typed.properties),
        "capabilities": len(typed.capabilities),
        "constraints": len(typed.constraints),
        "goals": len(typed.goals),
        "actions": len(typed.actions),
        "learned_tokens": len(typed.learned_tokens),
    }
    return PhysicalCheckReport(
        ok=not causes,
        causes=causes,
        missing=sorted(set(missing)),
        warnings=warnings,
        primitive_counts=counts,
        content_sha256=typed.content_sha256,
        fidelity=typed.fidelity,
        physical_validation=False,
    )


@gated("physical_language.compile_to_world_model")
def compile_to_world_model(
    state: PhysicalState | dict[str, Any],
    *,
    model_id: str | None = None,
) -> WorldModel:
    """Project a physical-language state into a versioned WorldModel."""

    typed = state if isinstance(state, PhysicalState) else PhysicalState.model_validate(state)
    report = check_physical_state(typed)
    if not report.ok:
        raise ValueError(f"physical state failed check: {report.causes}")

    world = WorldModel(model_id=model_id or f"pl_{typed.state_id}")
    for ent in typed.entities:
        world.assert_pattern(
            WorldPattern(
                id=f"entity:{ent.id}",
                kind="entity",
                proposition=f"{ent.kind}({ent.id})",
                payload={
                    "primitive": "entity",
                    "kind": ent.kind,
                    "label": ent.label,
                    "status": ent.status,
                    "language": SCHEMA_ID,
                },
                confidence=ent.confidence,
                source="physical_language",
                native_references=list(ent.native_references),
            )
        )
    for rel in typed.relations:
        world.assert_pattern(
            WorldPattern(
                id=f"relation:{rel.id}",
                kind="relation",
                proposition=f"{rel.kind}({rel.subject},{rel.object})",
                payload={
                    "primitive": "relation",
                    "kind": rel.kind,
                    "subject": rel.subject,
                    "object": rel.object,
                    "status": rel.status,
                    **rel.payload,
                    "language": SCHEMA_ID,
                },
                confidence=rel.confidence,
                source="physical_language",
            )
        )
    for prop in typed.properties:
        world.assert_pattern(
            WorldPattern(
                id=f"property:{prop.id}",
                kind="state",
                proposition=f"{prop.kind}({prop.entity})={prop.value}",
                payload={
                    "primitive": "property",
                    "kind": prop.kind,
                    "entity": prop.entity,
                    "value": prop.value,
                    "unit": prop.unit,
                    "status": prop.status,
                    "language": SCHEMA_ID,
                },
                confidence=prop.confidence,
                source="physical_language",
            )
        )
    for cap in typed.capabilities:
        world.assert_pattern(
            WorldPattern(
                id=f"capability:{cap.id}",
                kind="state",
                proposition=f"{cap.kind}({cap.entity})={cap.enabled}",
                payload={
                    "primitive": "capability",
                    "kind": cap.kind,
                    "entity": cap.entity,
                    "enabled": cap.enabled,
                    "status": cap.status,
                    "language": SCHEMA_ID,
                },
                confidence=cap.confidence,
                source="physical_language",
            )
        )
    for constraint in typed.constraints:
        world.assert_pattern(
            WorldPattern(
                id=f"constraint:{constraint.id}",
                kind="state",
                proposition=constraint.predicate
                or f"{constraint.kind}({','.join(constraint.entities)})",
                payload={
                    "primitive": "constraint",
                    "kind": constraint.kind,
                    "entities": list(constraint.entities),
                    "bounds": constraint.bounds,
                    "status": constraint.status,
                    "language": SCHEMA_ID,
                },
                confidence=constraint.confidence,
                source="physical_language",
            )
        )
    for goal in typed.goals:
        world.assert_pattern(
            WorldPattern(
                id=f"goal:{goal.id}",
                kind="goal",
                proposition=goal.predicate or f"{goal.kind}({','.join(goal.entities)})",
                payload={
                    "primitive": "goal",
                    "kind": goal.kind,
                    "entities": list(goal.entities),
                    "target": goal.target,
                    "status": goal.status,
                    "language": SCHEMA_ID,
                },
                confidence=goal.confidence,
                source="physical_language",
            )
        )
    for action in typed.actions:
        world.assert_pattern(
            WorldPattern(
                id=f"action:{action.id}",
                kind="action",
                proposition=(
                    f"{action.kind}({','.join(action.actors)};{','.join(action.patients)})"
                ),
                payload={
                    "primitive": "action",
                    "kind": action.kind,
                    "actors": list(action.actors),
                    "patients": list(action.patients),
                    "preconditions": list(action.preconditions),
                    "effects": [item.model_dump(mode="json") for item in action.effects],
                    "status": action.status,
                    "note": action.note,
                    "language": SCHEMA_ID,
                },
                confidence=action.confidence,
                source="physical_language",
            )
        )
    for token in typed.learned_tokens:
        world.assert_pattern(
            WorldPattern(
                id=f"token:{token.id}",
                kind="uncertainty",
                proposition=f"learned_token({token.concept or token.id})",
                payload={
                    "primitive": "learned_token",
                    "embedding_ref": token.embedding_ref,
                    "status": token.status,
                    "fidelity": token.fidelity,
                    "language": SCHEMA_ID,
                },
                confidence=token.confidence,
                source="physical_language_learned",
            )
        )
    for index, note in enumerate(typed.uncertainty_notes):
        world.assert_pattern(
            WorldPattern(
                id=f"uncertainty:note_{index}",
                kind="uncertainty",
                proposition=note,
                payload={"language": SCHEMA_ID},
                confidence=0.5,
                source="physical_language",
            )
        )
    return world


def _relation_key(kind: str, subject: str, object_: str) -> str:
    return f"{kind}:{subject}:{object_}"


@gated("physical_language.apply_transition")
def apply_transition(
    state: PhysicalState | dict[str, Any],
    action: PhysicalAction | dict[str, Any],
    *,
    counterfactual: bool = False,
) -> TransitionPrediction:
    """Symbolically apply one action's effects (estimated forward model).

    Does not run MuJoCo or claim physical validation. Preconditions that fail
    block the transition and are listed in ``blocked_by``.
    """

    typed = state if isinstance(state, PhysicalState) else PhysicalState.model_validate(state)
    act = action if isinstance(action, PhysicalAction) else PhysicalAction.model_validate(action)
    check = check_physical_state(typed)
    if not check.ok:
        raise ValueError(f"cannot transition invalid state: {check.causes}")

    blocked: list[str] = []
    known = typed.entity_ids()
    for ent in act.actors + act.patients:
        if ent not in known:
            blocked.append(f"unknown_entity:{ent}")
    for pre in act.preconditions:
        # Preconditions are relation ids or "kind(subject,object)" strings.
        if pre.startswith("relation:"):
            rid = pre.split(":", 1)[1]
            if not any(item.id == rid for item in typed.relations):
                blocked.append(f"missing_precondition:{pre}")
        elif "(" in pre and pre.endswith(")"):
            name, rest = pre[:-1].split("(", 1)
            parts = [p.strip() for p in rest.split(",")]
            if len(parts) == 2:
                if not any(
                    item.kind == name and item.subject == parts[0] and item.object == parts[1]
                    for item in typed.relations
                ):
                    blocked.append(f"missing_precondition:{pre}")

    next_state = typed.model_copy(deep=True)
    next_state.state_id = f"{typed.state_id}__{act.id}"
    applied: list[TransitionEffect] = []

    if blocked:
        return TransitionPrediction(
            action_id=act.id,
            next_state=next_state,
            applied_effects=[],
            blocked_by=blocked,
            confidence=0.0,
            fidelity="estimated_symbolic",
            physical_validation=False,
            counterfactual=counterfactual,
        )

    relations = {
        _relation_key(item.kind, item.subject, item.object): item for item in next_state.relations
    }
    properties = {item.id: item for item in next_state.properties}
    capabilities = {item.id: item for item in next_state.capabilities}

    for effect in act.effects:
        if effect.op == "assert_relation":
            key = _relation_key(effect.kind, effect.subject, effect.object)
            relations[key] = PhysicalRelation(
                id=key.replace(":", "_"),
                kind=effect.kind,  # type: ignore[arg-type]
                subject=effect.subject,
                object=effect.object,
                payload=dict(effect.payload),
                status="estimated",
                confidence=act.confidence,
            )
            applied.append(effect)
        elif effect.op == "retract_relation":
            key = _relation_key(effect.kind, effect.subject, effect.object)
            if key in relations:
                del relations[key]
                applied.append(effect)
        elif effect.op == "set_property":
            prop_id = effect.entity or f"{effect.kind}_{effect.subject}"
            properties[prop_id] = PhysicalProperty(
                id=prop_id,
                kind=effect.kind or "pose",  # type: ignore[arg-type]
                entity=effect.subject or effect.entity,
                value=effect.value,
                status="estimated",
                confidence=act.confidence,
            )
            applied.append(effect)
        elif effect.op == "assert_capability":
            cap_id = effect.entity or f"{effect.kind}_{effect.subject}"
            capabilities[cap_id] = PhysicalCapability(
                id=cap_id,
                kind=effect.kind or "graspable",  # type: ignore[arg-type]
                entity=effect.subject or effect.entity,
                enabled=bool(effect.value if effect.value is not None else True),
                status="estimated",
                confidence=act.confidence,
            )
            applied.append(effect)

    next_state.relations = list(relations.values())
    next_state.properties = list(properties.values())
    next_state.capabilities = list(capabilities.values())
    next_state.fidelity = "estimated_symbolic"
    next_state.physical_validation = False

    return TransitionPrediction(
        action_id=act.id,
        next_state=next_state,
        applied_effects=applied,
        blocked_by=[],
        confidence=float(act.confidence) * 0.9,
        fidelity="estimated_symbolic",
        physical_validation=False,
        counterfactual=counterfactual,
    )


@gated("physical_language.predict_transition")
def predict_transition(
    state: PhysicalState | dict[str, Any],
    action: PhysicalAction | dict[str, Any],
    *,
    counterfactual: bool = False,
) -> dict[str, Any]:
    """Public forward model: next-state distribution as a single symbolic mode."""

    prediction = apply_transition(state, action, counterfactual=counterfactual)
    return {
        "ok": not prediction.blocked_by,
        "prediction": prediction.model_dump(mode="json"),
        "next_state": prediction.next_state.model_dump(mode="json"),
        "next_state_sha256": prediction.next_state.content_sha256,
        "modes": [
            {
                "probability": prediction.confidence if not prediction.blocked_by else 0.0,
                "state_id": prediction.next_state.state_id,
                "content_sha256": prediction.next_state.content_sha256,
            }
        ],
        "fidelity": prediction.fidelity,
        "physical_validation": False,
        "note": (
            "v0.1 symbolic transition only — not MuJoCo, not measured, "
            "not a calibrated dynamics model"
        ),
    }


# ---------------------------------------------------------------------------
# Curriculum seam
# ---------------------------------------------------------------------------

CURRICULUM_STAGE_ORDER: tuple[CurriculumStage, ...] = (
    "actuator_control",
    "reaching_contact",
    "grasping",
    "manipulation",
    "locomotion",
    "locomotion_manipulation",
    "tool_use",
    "multi_step",
    "novel_environments",
    "autonomous_engineering",
)

CURRICULUM_REQUIRED_CAPABILITIES: dict[CurriculumStage, tuple[CapabilityKind, ...]] = {
    "actuator_control": ("actuated", "rotatable"),
    "reaching_contact": ("actuated", "rotatable"),
    "grasping": ("actuated", "graspable"),
    "manipulation": ("actuated", "graspable", "rotatable"),
    "locomotion": ("actuated", "traversable"),
    "locomotion_manipulation": ("actuated", "graspable", "traversable"),
    "tool_use": ("actuated", "graspable", "cuttable", "fastenable"),
    "multi_step": ("actuated", "graspable", "traversable"),
    "novel_environments": ("actuated", "traversable"),
    "autonomous_engineering": ("actuated", "graspable", "fastenable", "cuttable"),
}


def curriculum_stage_spec(
    stage: CurriculumStage,
    *,
    robot_id: str = "robot",
    seed: int = 0,
) -> dict[str, Any]:
    """Map a curriculum stage to EnvironmentSpec hints + required primitives.

    Does not train policies or claim sim-to-real closure. Returns a hashed
    curriculum brief the envgen / control stack can consume.
    """

    if stage not in CURRICULUM_STAGE_ORDER:
        raise ValueError(f"unknown curriculum stage {stage!r}")
    index = CURRICULUM_STAGE_ORDER.index(stage)
    difficulty = round((index + 1) / len(CURRICULUM_STAGE_ORDER), 3)
    caps = list(CURRICULUM_REQUIRED_CAPABILITIES[stage])
    required_actions: list[ActionKind]
    if stage in {"actuator_control"}:
        required_actions = ["actuate", "rotate"]
    elif stage in {"reaching_contact"}:
        required_actions = ["translate", "contact"]
    elif stage in {"grasping", "manipulation", "tool_use"}:
        required_actions = ["contact", "constrain_relative", "release"]
    elif stage in {"locomotion", "locomotion_manipulation"}:
        required_actions = ["actuate", "support_transfer", "translate"]
    else:
        required_actions = ["contact", "constrain_relative", "actuate", "translate"]

    brief = {
        "schema": "franklin.robot_curriculum_stage.v0_1",
        "stage": stage,
        "stage_index": index,
        "robot_id": robot_id,
        "seed": seed,
        "difficulty_target": difficulty,
        "required_capabilities": caps,
        "required_actions": required_actions,
        "required_relations": ["touching", "supporting", "constrained_by"]
        if index >= 2
        else ["touching"],
        "environment_spec_hint": {
            "spec_id": f"curriculum_{stage}_{robot_id}",
            "description": f"Curriculum stage {stage} for {robot_id}",
            "difficulty_target": difficulty,
            "learning_objective": stage,
            "constraints": [f"stage:{stage}", f"language:{SCHEMA_ID}"],
            "required_entities": [
                {"id": robot_id, "kind": "agent"},
                {"id": "workspace", "kind": "surface"},
            ],
        },
        "pipeline": [
            "robot_design",
            "generate_simulator",
            "procedural_environments",
            "increasing_task_difficulty",
            "train_or_control_policy",
            "perturb_geometry_mass_friction_sensors",
            "search_failure_cases",
            "deploy_prototype",
            "measure_sim_to_real",
            "update_physical_model",
            "regenerate_curriculum",
        ],
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Curriculum brief only. Later stages (deploy, sim-to-real, measured "
            "model update) remain open until physical evidence exists."
        ),
    }
    brief["content_sha256"] = _sha256(brief)
    return brief


@gated("physical_language.generate_robot_curriculum")
def generate_robot_curriculum(
    *,
    robot_id: str = "robot",
    through_stage: CurriculumStage = "manipulation",
    seed: int = 0,
) -> dict[str, Any]:
    """Generate ordered curriculum briefs through ``through_stage`` inclusive."""

    if through_stage not in CURRICULUM_STAGE_ORDER:
        raise ValueError(f"unknown curriculum stage {through_stage!r}")
    end = CURRICULUM_STAGE_ORDER.index(through_stage)
    stages = [
        curriculum_stage_spec(stage, robot_id=robot_id, seed=seed + index)
        for index, stage in enumerate(CURRICULUM_STAGE_ORDER[: end + 1])
    ]
    return {
        "schema": "franklin.robot_curriculum.v0_1",
        "robot_id": robot_id,
        "through_stage": through_stage,
        "stages": stages,
        "stage_count": len(stages),
        "fidelity": "estimated",
        "physical_validation": False,
        "content_sha256": _sha256({"robot_id": robot_id, "stages": stages}),
    }


# ---------------------------------------------------------------------------
# Schema / examples
# ---------------------------------------------------------------------------


def physical_language_schema() -> dict[str, Any]:
    """JSON schemas and primitive catalog for MCP / agents."""

    return {
        "schema_id": SCHEMA_ID,
        "language_version": LANGUAGE_VERSION,
        "compatible_schema_ids": list(COMPATIBLE_SCHEMA_IDS),
        "transition_schema_id": TRANSITION_SCHEMA_ID,
        "stability": "v1",
        "primitives": PRIMITIVE_CATALOG,
        "primitive_count": sum(len(v) for v in PRIMITIVE_CATALOG.values()),
        "action_macros": sorted(ACTION_MACROS),
        "curriculum_stages": list(CURRICULUM_STAGE_ORDER),
        "runtime": {
            "encode_decode": True,
            "plant_backends": ["symbolic", "analytic_finger", "mujoco_finger"],
            "inverse_plan": True,
            "trajectory_search": True,
            "optimize_toward_goal": True,
            "causal_attribution": True,
            "closed_loop": True,
            "curriculum_pipeline": True,
            "sim_to_real": True,
            "physical_validation_seal": (
                "allowed only when fidelity=measured and all facts measured "
                "under evidence with provenance"
            ),
        },
        "physical_state": PhysicalState.model_json_schema(),
        "physical_action": PhysicalAction.model_json_schema(),
        "transition_prediction": TransitionPrediction.model_json_schema(),
        "uncertainty_belief": UncertaintyBelief.model_json_schema(),
        "check_report": PhysicalCheckReport.model_json_schema(),
        "physical_validation": False,
        "design_principle": (
            "Reason about changes in the physical world, not representations "
            "of the physical world. This IR is the shared intermediate."
        ),
    }


def migrate_state_to_v1(state: PhysicalState | dict[str, Any]) -> PhysicalState:
    """Normalize a v0.1 or partial document onto the v1 contract."""

    payload = state if isinstance(state, dict) else state.model_dump(mode="json")
    payload["schema_id"] = SCHEMA_ID
    payload["language_version"] = LANGUAGE_VERSION
    return PhysicalState.model_validate(payload)


def physical_state_from_observations(
    observations: list[dict[str, Any]],
    *,
    state_id: str = "grounded",
    source: str = "observation",
) -> PhysicalState:
    """Ground native observation rows into a PhysicalState (estimated).

    Accepts rows with ``entity``/``kind``, ``relation`` triples, or
    ``proposition`` text. Confidence stays attached; never measured by default.
    """

    entities: dict[str, PhysicalEntity] = {}
    relations: list[PhysicalRelation] = []
    properties: list[PhysicalProperty] = []
    notes: list[str] = []

    def _ensure(entity_id: str, kind: str = "object") -> None:
        if entity_id not in entities:
            safe_kind = kind if kind in PRIMITIVE_CATALOG["entity"] else "object"
            entities[entity_id] = PhysicalEntity(
                id=entity_id,
                kind=safe_kind,  # type: ignore[arg-type]
                status="estimated",
                confidence=0.8,
            )

    for index, row in enumerate(observations):
        confidence = float(row.get("confidence", 0.8))
        if row.get("entity") or row.get("id") and row.get("entity_kind"):
            eid = str(row.get("entity") or row.get("id"))
            _ensure(eid, str(row.get("entity_kind") or row.get("kind") or "object"))
            entities[eid].confidence = confidence
            continue
        if row.get("relation") or row.get("kind") in PRIMITIVE_CATALOG["relation"]:
            kind = str(row.get("relation") or row.get("kind"))
            subject = str(row.get("subject") or row.get("a") or "")
            object_ = str(row.get("object") or row.get("b") or "")
            if subject and object_ and kind in PRIMITIVE_CATALOG["relation"]:
                _ensure(subject)
                _ensure(object_)
                relations.append(
                    PhysicalRelation(
                        id=str(row.get("id") or f"rel_{index}"),
                        kind=kind,  # type: ignore[arg-type]
                        subject=subject,
                        object=object_,
                        confidence=confidence,
                        status="estimated",
                    )
                )
                continue
        if row.get("property") or row.get("kind") in PRIMITIVE_CATALOG["property"]:
            kind = str(row.get("property") or row.get("kind"))
            entity = str(row.get("entity") or row.get("subject") or "")
            if entity and kind in PRIMITIVE_CATALOG["property"]:
                _ensure(entity)
                properties.append(
                    PhysicalProperty(
                        id=str(row.get("id") or f"prop_{index}"),
                        kind=kind,  # type: ignore[arg-type]
                        entity=entity,
                        value=row.get("value"),
                        unit=str(row.get("unit") or ""),
                        confidence=confidence,
                        status="estimated",
                    )
                )
                continue
        prop = str(row.get("proposition") or row.get("text") or "").strip()
        if prop:
            notes.append(prop)

    return PhysicalState(
        state_id=state_id,
        entities=list(entities.values()),
        relations=relations,
        properties=properties,
        uncertainty_notes=notes,
        fidelity="estimated",
        physical_validation=False,
    )


@gated("physical_agent.hardware.physical_language.world_model_to_physical_state")
def world_model_to_physical_state(
    world: WorldModel | dict[str, Any],
    *,
    state_id: str | None = None,
) -> PhysicalState:
    """Project WorldModel patterns tagged with physical-language payloads back."""

    typed = world if isinstance(world, WorldModel) else WorldModel.model_validate(world)
    entities: list[PhysicalEntity] = []
    relations: list[PhysicalRelation] = []
    properties: list[PhysicalProperty] = []
    capabilities: list[PhysicalCapability] = []
    constraints: list[PhysicalConstraint] = []
    goals: list[PhysicalGoal] = []
    actions: list[PhysicalAction] = []
    tokens: list[LearnedPhysicalToken] = []
    notes: list[str] = []

    for pattern in typed.patterns:
        payload = pattern.payload or {}
        if payload.get("language") not in COMPATIBLE_SCHEMA_IDS and payload.get("primitive") is None:
            if pattern.kind == "uncertainty":
                notes.append(pattern.proposition)
            continue
        primitive = str(payload.get("primitive") or "")
        if primitive == "entity" or pattern.kind == "entity":
            eid = pattern.id.split(":", 1)[-1]
            kind = str(payload.get("kind") or "object")
            if kind not in PRIMITIVE_CATALOG["entity"]:
                kind = "object"
            entities.append(
                PhysicalEntity(
                    id=eid,
                    kind=kind,  # type: ignore[arg-type]
                    label=str(payload.get("label") or ""),
                    confidence=pattern.confidence,
                    status=str(payload.get("status") or "estimated"),  # type: ignore[arg-type]
                    native_references=list(pattern.native_references),
                )
            )
        elif primitive == "relation":
            relations.append(
                PhysicalRelation(
                    id=pattern.id.split(":", 1)[-1],
                    kind=str(payload.get("kind")),  # type: ignore[arg-type]
                    subject=str(payload.get("subject")),
                    object=str(payload.get("object")),
                    confidence=pattern.confidence,
                    status=str(payload.get("status") or "estimated"),  # type: ignore[arg-type]
                    payload={
                        k: v
                        for k, v in payload.items()
                        if k
                        not in {
                            "primitive",
                            "kind",
                            "subject",
                            "object",
                            "status",
                            "language",
                        }
                    },
                )
            )
        elif primitive == "property":
            properties.append(
                PhysicalProperty(
                    id=pattern.id.split(":", 1)[-1],
                    kind=str(payload.get("kind")),  # type: ignore[arg-type]
                    entity=str(payload.get("entity")),
                    value=payload.get("value"),
                    unit=str(payload.get("unit") or ""),
                    confidence=pattern.confidence,
                    status=str(payload.get("status") or "estimated"),  # type: ignore[arg-type]
                )
            )
        elif primitive == "capability":
            capabilities.append(
                PhysicalCapability(
                    id=pattern.id.split(":", 1)[-1],
                    kind=str(payload.get("kind")),  # type: ignore[arg-type]
                    entity=str(payload.get("entity")),
                    enabled=bool(payload.get("enabled", True)),
                    confidence=pattern.confidence,
                    status=str(payload.get("status") or "estimated"),  # type: ignore[arg-type]
                )
            )
        elif primitive == "constraint":
            constraints.append(
                PhysicalConstraint(
                    id=pattern.id.split(":", 1)[-1],
                    kind=str(payload.get("kind")),  # type: ignore[arg-type]
                    entities=list(payload.get("entities") or []),
                    predicate=pattern.proposition,
                    bounds=dict(payload.get("bounds") or {}),
                    confidence=pattern.confidence,
                    status=str(payload.get("status") or "estimated"),  # type: ignore[arg-type]
                )
            )
        elif primitive == "goal" or pattern.kind == "goal":
            goals.append(
                PhysicalGoal(
                    id=pattern.id.split(":", 1)[-1],
                    kind=str(payload.get("kind") or "invariant"),  # type: ignore[arg-type]
                    entities=list(payload.get("entities") or []),
                    predicate=pattern.proposition,
                    target=dict(payload.get("target") or {}),
                    confidence=pattern.confidence,
                    status=str(payload.get("status") or "estimated"),  # type: ignore[arg-type]
                )
            )
        elif primitive == "action":
            effects = [
                TransitionEffect.model_validate(item)
                for item in (payload.get("effects") or [])
            ]
            actions.append(
                PhysicalAction(
                    id=pattern.id.split(":", 1)[-1],
                    kind=str(payload.get("kind")),  # type: ignore[arg-type]
                    actors=list(payload.get("actors") or []),
                    patients=list(payload.get("patients") or []),
                    preconditions=list(payload.get("preconditions") or []),
                    effects=effects,
                    confidence=pattern.confidence,
                    status=str(payload.get("status") or "estimated"),  # type: ignore[arg-type]
                    note=str(payload.get("note") or ""),
                )
            )
        elif primitive == "learned_token":
            tokens.append(
                LearnedPhysicalToken(
                    id=pattern.id.split(":", 1)[-1],
                    concept=pattern.proposition,
                    embedding_ref=str(payload.get("embedding_ref") or ""),
                    confidence=pattern.confidence,
                    status="estimated",
                    fidelity=str(payload.get("fidelity") or "estimated_latent"),
                )
            )
        elif pattern.kind == "uncertainty":
            notes.append(pattern.proposition)

    return PhysicalState(
        state_id=state_id or f"from_{typed.model_id}_v{typed.version}",
        entities=entities,
        relations=relations,
        properties=properties,
        capabilities=capabilities,
        constraints=constraints,
        goals=goals,
        actions=actions,
        learned_tokens=tokens,
        uncertainty_notes=notes,
        fidelity="estimated",
        physical_validation=False,
    )


def example_grasp_state() -> PhysicalState:
    """Minimal fixture: hand + cup, grasp as contact→constrain transitions."""

    hand = PhysicalEntity(id="hand", kind="agent", label="robot hand")
    cup = PhysicalEntity(id="cup", kind="object", label="cup")
    table = PhysicalEntity(id="table", kind="surface", label="table")
    actions = expand_action_macro("grasp", actor="hand", patient="cup", action_id="grasp_cup")
    return PhysicalState(
        state_id="grasp_demo",
        entities=[hand, cup, table],
        relations=[
            PhysicalRelation(
                id="cup_on_table",
                kind="supporting",
                subject="table",
                object="cup",
                status="declared",
            ),
            PhysicalRelation(
                id="cup_clear",
                kind="clear_of",
                subject="cup",
                object="hand",
                status="estimated",
            ),
        ],
        properties=[
            PhysicalProperty(
                id="cup_mass",
                kind="mass",
                entity="cup",
                value=0.2,
                unit="kg",
                status="declared",
            ),
            PhysicalProperty(
                id="hand_force",
                kind="force",
                entity="hand",
                value=0.0,
                unit="N",
                status="estimated",
            ),
        ],
        capabilities=[
            PhysicalCapability(id="cup_graspable", kind="graspable", entity="cup"),
            PhysicalCapability(id="hand_actuated", kind="actuated", entity="hand"),
        ],
        constraints=[
            PhysicalConstraint(
                id="no_crush",
                kind="safety_bound",
                entities=["hand", "cup"],
                predicate="grip_force < crush_limit",
                bounds={"max_force_n": 20.0},
                status="declared",
            )
        ],
        goals=[
            PhysicalGoal(
                id="hold_cup",
                kind="holding",
                entities=["hand", "cup"],
                predicate="holding(hand,cup)",
                target={"relation": "constrained_by"},
            )
        ],
        actions=actions,
        uncertainty_notes=["cup friction coefficient unknown"],
        fidelity="estimated",
        physical_validation=False,
    )


__all__ = [
    "SCHEMA_ID",
    "SCHEMA_ID_V0",
    "COMPATIBLE_SCHEMA_IDS",
    "LANGUAGE_VERSION",
    "TRANSITION_SCHEMA_ID",
    "PRIMITIVE_CATALOG",
    "ACTION_MACROS",
    "CURRICULUM_STAGE_ORDER",
    "PhysicalEntity",
    "PhysicalRelation",
    "PhysicalProperty",
    "PhysicalCapability",
    "PhysicalConstraint",
    "PhysicalGoal",
    "PhysicalAction",
    "TransitionEffect",
    "LearnedPhysicalToken",
    "UncertaintyBelief",
    "PhysicalState",
    "TransitionPrediction",
    "PhysicalCheckReport",
    "expand_action_macro",
    "check_physical_state",
    "compile_to_world_model",
    "apply_transition",
    "predict_transition",
    "curriculum_stage_spec",
    "generate_robot_curriculum",
    "physical_language_schema",
    "migrate_state_to_v1",
    "physical_state_from_observations",
    "world_model_to_physical_state",
    "example_grasp_state",
]
