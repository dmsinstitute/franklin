"""Heteroclinic-style pattern activation field (discrete prototype).

This is the functional prototype from the Franklin architecture, not a
biologically exact neural field. FEL/world-model patterns are nodes; learned
transition strengths are weighted edges; activation dynamics produce metastable
trajectories that decode into solver candidates. The field never modifies
verified knowledge: it proposes candidates, which the deterministic verifiers
then judge.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .world_model import WorldModel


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


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class FieldNode(BaseModel):
    """One pattern node in the activation field."""

    model_config = ConfigDict(extra="forbid")

    id: str
    label: str
    kind: str = "pattern"
    evidence: str = "declared"
    base_strength: float = Field(default=0.0, ge=0.0, le=10.0)

    @model_validator(mode="after")
    def _validate_node(self) -> FieldNode:
        if not self.id.strip() or not self.label.strip():
            raise ValueError("field node id and label must be non-empty")
        return self


class FieldEdge(BaseModel):
    """A directed transition between two pattern nodes."""

    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    strength: float = Field(default=0.5, ge=0.0, le=10.0)
    learned: bool = False
    note: str = ""


class FieldState(BaseModel):
    """The current activation state of the field."""

    model_config = ConfigDict(extra="forbid")

    activations: dict[str, float] = Field(default_factory=dict)
    goal_bias: dict[str, float] = Field(default_factory=dict)
    inhibition: dict[str, float] = Field(default_factory=dict)
    transition_history: list[str] = Field(default_factory=list)


class FieldTrajectory(BaseModel):
    """The decoded sequence of activated concepts."""

    model_config = ConfigDict(extra="forbid")

    trajectory_id: str
    sequence: list[str] = Field(default_factory=list)
    final_activations: dict[str, float] = Field(default_factory=dict)
    steps: int = 0
    converged: bool = False


class ActivationField(BaseModel):
    """A discrete heteroclinic-style activation field over world-model patterns."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.activation_field.v1"
    field_id: str
    nodes: list[FieldNode] = Field(default_factory=list)
    edges: list[FieldEdge] = Field(default_factory=list)
    decay: float = Field(default=0.12, gt=0.0, le=1.0)
    noise_std: float = Field(default=0.02, ge=0.0, le=1.0)
    threshold: float = Field(default=0.65, ge=0.0, le=10.0)
    seed: int = 0
    physical_validation: bool = False

    @model_validator(mode="after")
    def _validate_field(self) -> ActivationField:
        if self.physical_validation:
            raise ValueError("activation fields cannot claim physical_validation=True")
        ids = [item.id for item in self.nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("field node ids must be unique")
        known = set(ids)
        for edge in self.edges:
            if edge.source not in known or edge.target not in known:
                raise ValueError(
                    f"field edge references unknown node {edge.source!r}->{edge.target!r}"
                )
        return self

    def _node_ids(self) -> list[str]:
        return [item.id for item in self.nodes]

    @gated("physical_agent.hardware.neural_field.ActivationField.encode")
    def encode(self, world_model: WorldModel, *, goal_id: str | None = None) -> FieldState:
        """Seed activation from the world model and the active goal."""
        activations: dict[str, float] = {}
        goal_bias: dict[str, float] = {}
        inhibition: dict[str, float] = {}
        for node in self.nodes:
            activations[node.id] = float(node.base_strength)
        for pattern in world_model.patterns:
            node_id = f"pattern_{pattern.id}"
            if node_id in activations:
                activations[node_id] = min(
                    1.0, activations[node_id] + 0.4 * max(pattern.confidence, 0.05)
                )
        for goal in world_model.goals:
            node_id = f"goal_{goal.id}"
            if node_id in activations:
                activations[node_id] = min(1.0, activations[node_id] + 0.7)
                goal_bias[node_id] = 0.6
        for pattern in world_model.patterns:
            if pattern.kind in {"uncertainty", "prediction"} and pattern.confidence < 0.5:
                node_id = f"pattern_{pattern.id}"
                inhibition[node_id] = inhibition.get(node_id, 0.0) + 0.4
        return FieldState(
            activations=activations,
            goal_bias=goal_bias,
            inhibition=inhibition,
            transition_history=[],
        )

    def step(self, state: FieldState, *, rng: np.random.Generator) -> FieldState:
        """One activation update step."""
        incoming = {node_id: 0.0 for node_id in state.activations}
        for edge in self.edges:
            if edge.source in state.activations and edge.target in state.activations:
                incoming[edge.target] += (
                    state.activations[edge.source] * edge.strength * (1.0 if not edge.learned else 1.15)
                )
        noise = rng.normal(0.0, self.noise_std, size=len(state.activations))
        new_activations: dict[str, float] = {}
        for index, node_id in enumerate(state.activations):
            value = (
                state.activations[node_id]
                + incoming.get(node_id, 0.0)
                + state.goal_bias.get(node_id, 0.0) * 0.25
                + (1.0 - state.inhibition.get(node_id, 0.0)) * 0.05
                - state.inhibition.get(node_id, 0.0)
                - self.decay * state.activations[node_id]
                + float(noise[index])
            )
            new_activations[node_id] = max(0.0, min(1.0, float(value)))
        history = list(state.transition_history)
        active = max(new_activations.items(), key=lambda item: item[1], default=(None, 0.0))
        if active[0] is not None and active[1] >= self.threshold:
            history.append(active[0])
        return FieldState(
            activations=new_activations,
            goal_bias=dict(state.goal_bias),
            inhibition=dict(state.inhibition),
            transition_history=history,
        )

    @gated("physical_agent.hardware.neural_field.ActivationField.run_until_transition")
    def run_until_transition(
        self,
        state: FieldState,
        *,
        max_steps: int = 40,
    ) -> FieldTrajectory:
        """Run the field until a metastable trajectory forms."""
        rng = np.random.default_rng(self.seed)
        current = state
        last_active = None
        for steps in range(1, max_steps + 1):
            current = self.step(current, rng=rng)
            active = max(
                current.activations.items(), key=lambda item: item[1], default=(None, 0.0)
            )
            if active[0] is not None and active[1] >= self.threshold:
                if active[0] == last_active:
                    break
                last_active = active[0]
        sequence = current.transition_history
        if not sequence and current.activations:
            top = sorted(
                current.activations.items(), key=lambda item: item[1], reverse=True
            )[:5]
            sequence = [item[0] for item in top if item[1] > 0.0]
        return FieldTrajectory(
            trajectory_id=f"traj-{uuid.uuid4().hex[:12]}",
            sequence=sequence,
            final_activations=current.activations,
            steps=steps,
            converged=bool(sequence),
        )

    @gated("physical_agent.hardware.neural_field.ActivationField.decode_candidates")
    def decode_candidates(
        self,
        trajectory: FieldTrajectory,
        *,
        world_model: WorldModel,
    ) -> list[dict[str, Any]]:
        """Map an active sequence to solver-candidate proposals (never verified)."""
        candidates: list[dict[str, Any]] = []
        for node_id in trajectory.sequence:
            node = next((item for item in self.nodes if item.id == node_id), None)
            if node is None:
                continue
            candidates.append(
                {
                    "source_node": node.id,
                    "label": node.label,
                    "kind": node.kind,
                    "activation": round(
                        float(trajectory.final_activations.get(node.id, 0.0)), 4
                    ),
                    "proposal": {
                        "note": (
                            "Field-proposed candidate. Must be formalized and "
                            "verified before use."
                        ),
                        "world_version": world_model.version,
                    },
                }
            )
        return candidates

    @gated("physical_agent.hardware.neural_field.ActivationField.reinforce")
    def reinforce(self, trajectory: FieldTrajectory, *, outcome: str) -> list[FieldEdge]:
        """Adjust transition strengths from a verified outcome."""
        learned: list[FieldEdge] = []
        positive = outcome == "success"
        sequence = trajectory.sequence
        for source, target in zip(sequence, sequence[1:], strict=False):
            edge = next(
                (
                    item
                    for item in self.edges
                    if item.source == source and item.target == target
                ),
                None,
            )
            if edge is None:
                edge = FieldEdge(
                    source=source,
                    target=target,
                    strength=0.3,
                    learned=True,
                    note="created by reinforcement",
                )
                self.edges.append(edge)
            edge.learned = True
            if positive:
                edge.strength = min(10.0, edge.strength * 1.25)
            else:
                edge.strength = max(0.0, edge.strength * 0.8)
            learned.append(edge)
        return learned

    @gated("physical_agent.hardware.neural_field.ActivationField.create_pattern")
    def create_pattern(self, node: FieldNode | dict[str, Any]) -> FieldNode:
        typed = node if isinstance(node, FieldNode) else FieldNode.model_validate(node)
        if any(item.id == typed.id for item in self.nodes):
            raise ValueError(f"field node {typed.id!r} already exists")
        self.nodes.append(typed)
        return typed

    @gated("physical_agent.hardware.neural_field.ActivationField.merge_patterns")
    def merge_patterns(
        self,
        pattern_a: str,
        pattern_b: str,
        *,
        equivalence_scope: str,
    ) -> FieldNode:
        a = next((item for item in self.nodes if item.id == pattern_a), None)
        b = next((item for item in self.nodes if item.id == pattern_b), None)
        if a is None or b is None:
            raise ValueError("cannot merge unknown field patterns")
        merged = FieldNode(
            id=f"merged_{a.id}_{b.id}",
            label=f"{a.label} / {b.label}",
            kind=a.kind,
            evidence="estimated",
            base_strength=max(a.base_strength, b.base_strength),
        )
        self.nodes = [
            item for item in self.nodes if item.id not in {pattern_a, pattern_b}
        ]
        self.nodes.append(merged)
        self.edges = [
            item
            for item in self.edges
            if item.source not in {pattern_a, pattern_b}
            and item.target not in {pattern_a, pattern_b}
        ]
        return merged

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["content_sha256"] = _sha256(payload)
        return payload


@gated("physical_agent.hardware.neural_field.save_field")
def save_field(field: ActivationField, workspace: str | Path) -> Path:
    root = Path(workspace) / "runs" / "neural_fields"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{field.field_id}.json"
    _write_json(path, field.as_dict())
    return path


def load_field(path: str | Path) -> ActivationField:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    payload.pop("content_sha256", None)
    payload.pop("schema", None)
    payload["schema_id"] = "franklin.activation_field.v1"
    return ActivationField.model_validate(payload)


def field_schema() -> dict[str, Any]:
    return {
        "field": ActivationField.model_json_schema(),
        "node": FieldNode.model_json_schema(),
        "edge": FieldEdge.model_json_schema(),
        "state": FieldState.model_json_schema(),
        "trajectory": FieldTrajectory.model_json_schema(),
        "physical_validation": False,
    }


__all__ = [
    "ActivationField",
    "FieldEdge",
    "FieldNode",
    "FieldState",
    "FieldTrajectory",
    "field_schema",
    "load_field",
    "save_field",
]
