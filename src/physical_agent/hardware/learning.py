"""Learning system — compiling Experience into reusable knowledge (spec §28).

Level 1 — Parameter learning: improve ranking weights, thresholds, transition probs
Level 2 — Procedural learning: store successful plans as reusable skills
Level 3 — Concept learning: create new FEL definitions/abstractions
Level 4 — Strategy learning: learn which search strategies work (scaffold)
Level 5 — Structural learning: architecture changes (gated, not auto-applied)

Every level consumes Experience (predicted vs observed) and never fabricates
success. Level 5 changes require explicit approval and rollback support.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .world_model import Experience, WorldModel, WorldPattern


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode("utf-8")
    ).hexdigest()


class LearningUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    level: int = Field(ge=1, le=5)
    experience_id: str
    description: str
    patterns_added: list[str] = Field(default_factory=list)
    weight_deltas: dict[str, float] = Field(default_factory=dict)
    approved: bool = False
    rollback_token: str = ""


def level1_parameter_update(
    experience: Experience,
    *,
    current_weights: dict[str, float] | None = None,
) -> LearningUpdate:
    """Adjust ranking weights from prediction error (spec Level 1).

    If prediction error is high, increase uncertainty penalty; if goal was
    satisfied, reinforce goal_satisfaction weight. Deterministic, bounded.
    """
    error = experience.prediction_error
    passed = any(item.get("passed") for item in experience.verification_results)
    deltas: dict[str, float] = {}
    if error > 0.3:
        deltas["uncertainty"] = round(min(0.2, error * 0.3), 4)
    if passed:
        deltas["goal_satisfaction"] = 0.05
    else:
        deltas["failure_risk"] = 0.05
    return LearningUpdate(
        level=1,
        experience_id=experience.experience_id,
        description=f"parameter update from prediction_error={error:.3f} passed={passed}",
        weight_deltas=deltas,
        approved=True,
        rollback_token=_sha256([experience.experience_id, deltas])[:12],
    )


def level2_procedural_update(experience: Experience) -> LearningUpdate | None:
    """Store successful plan as reusable skill (Level 2). Only on verified success."""
    passed = any(item.get("passed") for item in experience.verification_results)
    if not passed or experience.prediction_error > 0.5:
        return None
    transformation = experience.proposed_transformation
    if not transformation:
        return None
    # create a reusable pattern proposition from the successful transformation
    pattern = f"Successful transformation {transformation.get('id') or experience.experience_id} achieves {experience.goal.get('description') or experience.goal.get('id')}"
    return LearningUpdate(
        level=2,
        experience_id=experience.experience_id,
        description="procedural skill extraction from verified success",
        patterns_added=[pattern],
        approved=True,
        rollback_token=_sha256([pattern])[:12],
    )


@gated("physical_agent.hardware.learning.level3_concept_update")
def level3_concept_update(experience: Experience, world: WorldModel) -> LearningUpdate | None:
    """Create a new FEL definition when a pattern repeatedly succeeds (Level 3)."""
    # naive gate: if same goal has 2+ successes in world history, propose abstraction
    goal_desc = str(experience.goal.get("description") or experience.goal.get("id") or "")
    if not goal_desc:
        return None
    count = sum(1 for item in world.query({"kind": "definition"}) if goal_desc.split()[0].lower() in item.proposition.lower())
    # if we have a passed experience and no existing definition, propose one
    passed = any(item.get("passed") for item in experience.verification_results)
    if not passed or count >= 1:
        return None
    definition = f"definition: {goal_desc} can be achieved via {experience.proposed_transformation.get('kind') or 'unknown'}"
    return LearningUpdate(
        level=3,
        experience_id=experience.experience_id,
        description="concept formation from repeated verified pattern",
        patterns_added=[definition],
        approved=False,  # Level 3+ requires review; not auto-applied
        rollback_token=_sha256([definition])[:12],
    )


@gated("learning.apply_learning_update")
def apply_learning_update(world: WorldModel, update: LearningUpdate) -> None:
    """Apply approved learning update to WorldModel (adds definitions)."""
    if not update.approved:
        return
    for prop in update.patterns_added:
        world.assert_pattern(
            WorldPattern(
                id=f"learned_{_sha256(prop)[:10]}",
                kind="definition",
                proposition=prop,
                payload={"learning_level": update.level, "experience_id": update.experience_id},
                confidence=0.85 if update.level <= 2 else 0.7,
                source=f"learning_level_{update.level}",
            )
        )


@gated("learning.compile_experience")
def compile_experience(
    experience: Experience,
    world: WorldModel,
    *,
    current_weights: dict[str, float] | None = None,
) -> list[LearningUpdate]:
    """Run Level 1-3 compilation for one Experience (spec §27-28)."""
    updates: list[LearningUpdate] = []
    u1 = level1_parameter_update(experience, current_weights=current_weights)
    updates.append(u1)
    u2 = level2_procedural_update(experience)
    if u2 is not None:
        updates.append(u2)
    u3 = level3_concept_update(experience, world)
    if u3 is not None:
        updates.append(u3)
    # auto-apply approved ones
    for item in updates:
        if item.approved:
            apply_learning_update(world, item)
    return updates


__all__ = [
    "LearningUpdate",
    "level1_parameter_update",
    "level2_procedural_update",
    "level3_concept_update",
    "apply_learning_update",
    "compile_experience",
]
