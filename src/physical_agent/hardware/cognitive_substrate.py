"""Unified cognitive substrate: WorldModel ↔ FEL Core IR ↔ Formal English facts.

The ASI plan treats FEL as one world-model layer. Franklin historically grew
three parallel stores:

* :class:`~physical_agent.hardware.world_model.WorldModel` — MCP cognitive patterns
* :mod:`physical_agent.fel.model` — engineering Design / Requirement / Evidence
* ``fel.kernel`` Sequences — Formal English checker facts (optional)

This module is the single projection surface. Projections are lossy by design
where assurance collapses (see :mod:`physical_agent.fel.bridge`); they never
set ``physical_validation``. The Formal English kernel is used when importable;
otherwise Core-IR and WorldModel still round-trip without inventing facts.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .world_model import WorldModel, WorldPattern


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode(
            "utf-8"
        )
    ).hexdigest()


class SubstrateProjection(BaseModel):
    """One hashed projection between substrate layers."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.cognitive_substrate.v1"
    source_layer: str
    target_layer: str
    pattern_count: int = 0
    requirement_count: int = 0
    fel_fact_count: int = 0
    content_sha256: str = ""
    fidelity: str = "estimated"
    physical_validation: bool = False
    notes: list[str] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate(self) -> SubstrateProjection:
        if self.physical_validation:
            raise ValueError("cognitive substrate cannot claim physical_validation=True")
        if not self.content_sha256:
            self.content_sha256 = _sha256(
                {
                    "source": self.source_layer,
                    "target": self.target_layer,
                    "payload": self.payload,
                }
            )
        return self


@gated("physical_agent.hardware.cognitive_substrate.world_patterns_to_fel_design")
def world_patterns_to_fel_design(
    world: WorldModel,
    *,
    design_id: str | None = None,
) -> SubstrateProjection:
    """Project WorldModel patterns into a FEL Core IR Design skeleton."""
    from physical_agent.fel.model import Design, Requirement

    did = design_id or f"fel_from_{world.model_id}"
    requirements: list[Requirement] = []
    for index, pattern in enumerate(world.patterns + world.goals):
        if pattern.kind not in {"goal", "assumption", "uncertainty"} and "must" not in pattern.proposition.lower():
            continue
        rid = f"req_{pattern.id}"[:64]
        requirements.append(
            Requirement(
                name=rid,
                statement=pattern.proposition,
                category="functional",
                demands="assumed",
            )
        )
        if index > 64:
            break
    design = Design(name=did, requirements=requirements)
    notes = [
        "WorldModel→FEL Design is a structural projection, not a proof.",
        "Requirements default to demands=assumed until evidence is attached.",
    ]
    payload = {
        "design": design.model_dump(mode="json"),
        "world_state_uri": world.state_uri,
        "world_sha256": world.content_sha256,
    }
    return SubstrateProjection(
        source_layer="world_model",
        target_layer="fel_core_ir",
        pattern_count=len(world.patterns),
        requirement_count=len(requirements),
        payload=payload,
        notes=notes,
    )


def fel_design_to_world_model(
    design: Any,
    *,
    model_id: str | None = None,
) -> SubstrateProjection:
    """Project a FEL Core IR Design into a WorldModel."""
    from physical_agent.fel.model import Design

    typed = design if isinstance(design, Design) else Design.model_validate(design)
    mid = model_id or f"world_from_{typed.name}"
    world = WorldModel(model_id=mid, environment="physical_engineering")
    for req in typed.requirements:
        world.assert_pattern(
            WorldPattern(
                id=f"req_{req.name}",
                kind="goal",
                proposition=req.statement,
                payload={
                    "requirement_name": req.name,
                    "category": req.category,
                    "demands": req.demands,
                },
                confidence=1.0,
                source="fel_core_ir",
            )
        )
        if req.evidence is not None:
            world.assert_pattern(
                WorldPattern(
                    id=f"ev_{req.name}",
                    kind="observation",
                    proposition=f"evidence for {req.name} assurance={req.evidence.assurance}",
                    payload=req.evidence.model_dump(mode="json"),
                    confidence=0.9 if req.evidence.assurance != "unresolved" else 0.3,
                    source="fel_core_ir",
                )
            )
    for assumption in typed.assumptions:
        world.assert_pattern(
            WorldPattern(
                id=f"asm_{assumption.name}",
                kind="assumption",
                proposition=assumption.statement,
                payload={"assumption_name": assumption.name, "revision": assumption.revision},
                confidence=0.8,
                source="fel_core_ir",
            )
        )
    return SubstrateProjection(
        source_layer="fel_core_ir",
        target_layer="world_model",
        pattern_count=len(world.patterns),
        requirement_count=len(typed.requirements),
        payload={"world": world.as_dict(), "design_name": typed.name},
        notes=["FEL Design→WorldModel preserves statements; assurance stays assumed/estimated."],
    )


@gated("physical_agent.hardware.cognitive_substrate.world_to_formal_english_facts")
def world_to_formal_english_facts(world: WorldModel) -> SubstrateProjection:
    """Emit Formal English fact strings (and Sequences when the kernel is present)."""
    facts: list[dict[str, Any]] = []
    sequences: list[dict[str, Any]] = []
    kernel_available = False
    try:
        from fel.kernel.terms import Sequence, Symbol

        kernel_available = True
    except Exception:  # pragma: no cover - optional package layout
        Sequence = None  # type: ignore[assignment]
        Symbol = None  # type: ignore[assignment]

    for pattern in world.patterns:
        fact = {
            "id": pattern.id,
            "kind": pattern.kind,
            "text": pattern.proposition,
            "confidence": pattern.confidence,
            "provenance": "observed" if pattern.kind == "observation" else "declared",
        }
        facts.append(fact)
        if kernel_available and Sequence is not None and Symbol is not None:
            # Represent as a single atom Sequence so the checker can hold it.
            try:
                seq = Sequence([Symbol(pattern.proposition.replace(" ", "_")[:96])])
                sequences.append({"id": pattern.id, "sequence": seq.as_json(), "text": str(seq)})
            except Exception:
                pass

    return SubstrateProjection(
        source_layer="world_model",
        target_layer="fel_formal_english",
        pattern_count=len(world.patterns),
        fel_fact_count=len(facts),
        payload={
            "facts": facts,
            "sequences": sequences,
            "kernel_available": kernel_available,
            "world_state_uri": world.state_uri,
        },
        notes=[
            "Formal English projection is atomic propositions, not a full parse of English.",
            "kernel_available=False means facts are still recorded as text rows.",
        ],
    )


@gated("cognitive_substrate.check_world_against_fel")
def check_world_against_fel(
    world: WorldModel,
    *,
    design: Any | None = None,
) -> dict[str, Any]:
    """Deterministic FEL-style check used by the cognitive loop.

    When a Design is supplied, every requirement statement must appear (substring)
    in some world pattern proposition, or the check fails with a typed residual.
    Without a Design, goals in the world must not all be tagged ``satisfied``.
    """
    unsatisfied: list[dict[str, Any]] = []
    if design is not None:
        from physical_agent.fel.model import Design

        typed = design if isinstance(design, Design) else Design.model_validate(design)
        propositions = " | ".join(item.proposition.lower() for item in world.patterns + world.goals)
        for req in typed.requirements:
            needle = req.statement.lower().strip()
            if needle and needle not in propositions:
                unsatisfied.append(
                    {
                        "requirement_id": req.name,
                        "statement": req.statement,
                        "residual": "requirement statement not present in world model",
                    }
                )
    else:
        goals = world.goals + world.query({"kind": "goal"})
        for goal in goals:
            if "satisfied" not in goal.proposition.lower():
                unsatisfied.append(
                    {
                        "requirement_id": goal.id,
                        "statement": goal.proposition,
                        "residual": "goal not marked satisfied",
                    }
                )

    return {
        "passed": len(unsatisfied) == 0,
        "stage": "fel_check",
        "unsatisfied": unsatisfied,
        "world_state_uri": world.state_uri,
        "fidelity": "estimated",
        "physical_validation": False,
    }


@gated("physical_agent.hardware.cognitive_substrate.unify_substrate")
def unify_substrate(
    *,
    world: WorldModel | dict[str, Any] | None = None,
    design: Any | None = None,
) -> dict[str, Any]:
    """Build the three-layer projection set from whichever side is supplied."""
    if world is None and design is None:
        raise ValueError("unify_substrate requires world and/or design")
    typed_world = (
        None
        if world is None
        else (world if isinstance(world, WorldModel) else WorldModel.model_validate(world))
    )
    projections: list[SubstrateProjection] = []
    if typed_world is not None:
        projections.append(world_patterns_to_fel_design(typed_world))
        projections.append(world_to_formal_english_facts(typed_world))
    if design is not None:
        wm_proj = fel_design_to_world_model(design)
        projections.append(wm_proj)
        if typed_world is None:
            typed_world = WorldModel.model_validate(wm_proj.payload["world"])
    check = check_world_against_fel(typed_world, design=design) if typed_world is not None else None
    report = {
        "schema": "franklin.cognitive_substrate_report.v1",
        "projections": [item.model_dump(mode="json") for item in projections],
        "fel_check": check,
        "world": typed_world.as_dict() if typed_world is not None else None,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Unified substrate projections are structural. They do not prove "
            "requirements or set physical_validation."
        ),
    }
    report["content_sha256"] = _sha256(
        {key: value for key, value in report.items() if key != "content_sha256"}
    )
    return report


def substrate_schema() -> dict[str, Any]:
    return {
        "projection": SubstrateProjection.model_json_schema(),
        "physical_validation": False,
    }


__all__ = [
    "SubstrateProjection",
    "check_world_against_fel",
    "fel_design_to_world_model",
    "substrate_schema",
    "unify_substrate",
    "world_patterns_to_fel_design",
    "world_to_formal_english_facts",
]
