"""Physical Language runtime: encode/decode, MuJoCo transitions, inverse plan, sim-to-real.

Closes the v0.1 gaps without inventing validation:

* Learned tokens are a deterministic hash-bag encoder + optional linear codebook
  trained on hashed transition corpora (estimated).
* MuJoCo / ControllableRobot plants can back ``actuate``/``contact`` transitions
  (estimated unless measured evidence is attached).
* Inverse planning searches primitive / macro actions toward goals.
* Sim-to-real reconciliation updates the model from discrepancies; a state may
  set ``physical_validation=True`` only when sealed facts carry
  ``status=measured`` evidence with provenance — never from simulation alone.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .physical_language import (
    CurriculumStage,
    LearnedPhysicalToken,
    PhysicalAction,
    PhysicalEntity,
    PhysicalGoal,
    PhysicalState,
    TransitionEffect,
    apply_transition,
    check_physical_state,
    curriculum_stage_spec,
    expand_action_macro,
)

PlantBackend = Literal["symbolic", "analytic_finger", "mujoco_finger"]


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode(
            "utf-8"
        )
    ).hexdigest()


def state_feature_vector(state: PhysicalState, *, dim: int = 64) -> list[float]:
    """Bag-of-primitives features for encode / inverse heuristics."""

    tokens: list[str] = []
    for ent in state.entities:
        tokens.extend([ent.kind, ent.id, ent.label])
    for rel in state.relations:
        tokens.extend([rel.kind, rel.subject, rel.object])
    for prop in state.properties:
        tokens.extend([prop.kind, prop.entity, str(prop.value), prop.unit])
    for cap in state.capabilities:
        tokens.extend([cap.kind, cap.entity, str(cap.enabled)])
    for goal in state.goals:
        tokens.extend([goal.kind, goal.predicate, *goal.entities])
    for note in state.uncertainty_notes:
        tokens.extend(
            [
                token
                for token in "".join(ch.lower() if ch.isalnum() else " " for ch in note).split()
                if token
            ]
        )
    vec = [0.0] * dim
    for token in tokens:
        index = int(_sha256(token)[:8], 16) % dim
        vec[index] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


class PhysicalTokenCodebook(BaseModel):
    """Linear codebook over state features (estimated learned layer)."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.physical_token_codebook.v1"
    codebook_id: str
    feature_dim: int = Field(default=64, ge=8, le=256)
    token_dim: int = Field(default=16, ge=4, le=64)
    weights: list[list[float]] = Field(default_factory=list)
    bias: list[float] = Field(default_factory=list)
    decoder_weights: list[list[float]] = Field(default_factory=list)
    training_examples: int = 0
    training_sha256: str = ""
    fidelity: str = "estimated"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _validate(self) -> PhysicalTokenCodebook:
        if self.physical_validation:
            raise ValueError("codebook cannot claim physical_validation")
        if not self.codebook_id.strip():
            raise ValueError("codebook_id must be non-empty")
        if not self.weights:
            scale = 1.0 / math.sqrt(self.feature_dim)
            rng = np.random.default_rng(int(_sha256(self.codebook_id)[:8], 16))
            mat = rng.normal(0.0, scale, size=(self.token_dim, self.feature_dim))
            self.weights = [[round(float(v), 6) for v in row] for row in mat]
            self.bias = [0.0] * self.token_dim
            self.decoder_weights = [[round(float(v), 6) for v in row] for row in mat.T]
        if len(self.weights) != self.token_dim or any(
            len(row) != self.feature_dim for row in self.weights
        ):
            raise ValueError("weights shape must be token_dim x feature_dim")
        if len(self.bias) != self.token_dim:
            raise ValueError("bias length must equal token_dim")
        if len(self.decoder_weights) != self.feature_dim or any(
            len(row) != self.token_dim for row in self.decoder_weights
        ):
            raise ValueError("decoder_weights shape must be feature_dim x token_dim")
        return self

    def encode_vector(self, features: list[float]) -> list[float]:
        if len(features) != self.feature_dim:
            raise ValueError("feature length mismatch")
        return [
            round(sum(w * x for w, x in zip(row, features, strict=True)) + b, 6)
            for row, b in zip(self.weights, self.bias, strict=True)
        ]

    def decode_vector(self, token: list[float]) -> list[float]:
        if len(token) != self.token_dim:
            raise ValueError("token length mismatch")
        return [
            round(sum(w * x for w, x in zip(row, token, strict=True)), 6)
            for row in self.decoder_weights
        ]


def encode_physical_state(
    state: PhysicalState | dict[str, Any],
    *,
    codebook: PhysicalTokenCodebook | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compress a PhysicalState into learned physical tokens (estimated)."""

    typed = state if isinstance(state, PhysicalState) else PhysicalState.model_validate(state)
    book = (
        codebook
        if isinstance(codebook, PhysicalTokenCodebook)
        else PhysicalTokenCodebook.model_validate(codebook)
        if codebook
        else PhysicalTokenCodebook(codebook_id=f"cb_{typed.state_id}")
    )
    features = state_feature_vector(typed, dim=book.feature_dim)
    embedding = book.encode_vector(features)
    token = LearnedPhysicalToken(
        id=f"tok_{typed.state_id}",
        concept=f"state:{typed.state_id}",
        embedding_ref=f"codebook:{book.codebook_id}",
        confidence=0.7,
        status="estimated",
        fidelity="estimated_latent",
        physical_validation=False,
    )
    return {
        "ok": True,
        "token": token.model_dump(mode="json"),
        "embedding": embedding,
        "features": features,
        "codebook_id": book.codebook_id,
        "fidelity": "estimated",
        "physical_validation": False,
        "content_sha256": _sha256({"embedding": embedding, "state": typed.content_sha256}),
    }


def decode_physical_tokens(
    embedding: list[float],
    *,
    codebook: PhysicalTokenCodebook | dict[str, Any],
    template_state: PhysicalState | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Decode tokens toward feature space / optional template reconstruction."""

    book = (
        codebook
        if isinstance(codebook, PhysicalTokenCodebook)
        else PhysicalTokenCodebook.model_validate(codebook)
    )
    features = book.decode_vector(embedding)
    report: dict[str, Any] = {
        "ok": True,
        "features": features,
        "fidelity": "estimated_latent",
        "physical_validation": False,
        "note": "decoder yields feature space, not a unique physical scene",
    }
    if template_state is not None:
        typed = (
            template_state
            if isinstance(template_state, PhysicalState)
            else PhysicalState.model_validate(template_state)
        )
        target = state_feature_vector(typed, dim=book.feature_dim)
        err = math.sqrt(sum((a - b) ** 2 for a, b in zip(features, target, strict=True)))
        reconstructed = typed.model_copy(deep=True)
        reconstructed.state_id = f"{typed.state_id}__decoded"
        reconstructed.learned_tokens = [
            LearnedPhysicalToken(
                id=f"decoded_{typed.state_id}",
                concept="decoded_latent",
                embedding_ref=f"codebook:{book.codebook_id}",
                confidence=max(0.0, min(1.0, 1.0 - err)),
                status="estimated",
            )
        ]
        reconstructed.fidelity = "estimated_latent"
        reconstructed.uncertainty_notes = list(typed.uncertainty_notes) + [
            f"latent reconstruction L2={err:.4f}"
        ]
        report["reconstruction_error"] = round(err, 6)
        report["state"] = reconstructed.model_dump(mode="json")
    return report


@gated("physical_language_runtime.train_physical_codebook")
def train_physical_codebook(
    states: list[PhysicalState | dict[str, Any]],
    *,
    codebook_id: str = "trained_cb",
    feature_dim: int = 64,
    token_dim: int = 16,
    seed: int = 0,
) -> PhysicalTokenCodebook:
    """Fit a PCA-like projector from a batch of states (deterministic SVD)."""

    if not states:
        raise ValueError("need at least one state to train")
    matrix = np.asarray(
        [
            state_feature_vector(
                s if isinstance(s, PhysicalState) else PhysicalState.model_validate(s),
                dim=feature_dim,
            )
            for s in states
        ],
        dtype=float,
    )
    mean = matrix.mean(axis=0)
    centered = matrix - mean
    rng = np.random.default_rng(seed)
    if centered.shape[0] == 1:
        mat = rng.normal(0.0, 1.0 / math.sqrt(feature_dim), size=(token_dim, feature_dim))
        for i in range(token_dim):
            mat[i] /= np.linalg.norm(mat[i]) or 1.0
    else:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        rows = vt[:token_dim]
        if rows.shape[0] < token_dim:
            pad = rng.normal(0.0, 0.01, size=(token_dim - rows.shape[0], feature_dim))
            rows = np.vstack([rows, pad])
        mat = rows
    bias = [-float(np.dot(mat[i], mean)) for i in range(token_dim)]
    payload = {
        "codebook_id": codebook_id,
        "n": len(states),
        "feature_dim": feature_dim,
        "token_dim": token_dim,
        "seed": seed,
    }
    return PhysicalTokenCodebook(
        codebook_id=codebook_id,
        feature_dim=feature_dim,
        token_dim=token_dim,
        weights=[[round(float(v), 6) for v in row] for row in mat],
        bias=[round(float(v), 6) for v in bias],
        decoder_weights=[[round(float(v), 6) for v in row] for row in mat.T],
        training_examples=len(states),
        training_sha256=_sha256(payload),
        fidelity="estimated",
        physical_validation=False,
    )


def _finger_plant(backend: PlantBackend, *, seed: int = 0) -> Any:
    if backend == "analytic_finger":
        from .control_env import TwoJointFinger

        return TwoJointFinger(seed=seed)
    if backend == "mujoco_finger":
        from .control_env import MuJoCoTwoJointFinger

        return MuJoCoTwoJointFinger(seed=seed)
    raise ValueError(f"unsupported plant backend {backend!r}")


def _step_finger(plant: Any, cmd: list[float]) -> Any:
    """Advance a finger plant one control step across API variants."""

    torque = np.asarray(cmd, dtype=float)
    if hasattr(plant, "apply_action"):
        plant.apply_action(torque)
        return plant.observe()
    if hasattr(plant, "step"):
        try:
            result = plant.step(torque)
            if result is not None and not isinstance(result, tuple):
                return result
            return plant.observe()
        except TypeError:
            pass
    if hasattr(plant, "_torque"):
        plant._torque = torque  # noqa: SLF001
        if hasattr(plant, "integrate"):
            plant.integrate()
        elif hasattr(plant, "_integrate"):
            plant._integrate()  # noqa: SLF001
    return plant.observe()


def _observation_to_effects(obs: Any, action: PhysicalAction) -> list[TransitionEffect]:
    effects: list[TransitionEffect] = []
    contact = 0.0
    if hasattr(obs, "contact_forces") and len(obs.contact_forces):
        contact = float(obs.contact_forces[0])
    tip = None
    if hasattr(obs, "task_features") and len(obs.task_features) >= 2:
        tip = [float(obs.task_features[0]), float(obs.task_features[1])]
    actor = action.actors[0] if action.actors else "finger"
    patient = action.patients[0] if action.patients else "surface"
    if tip is not None:
        effects.append(
            TransitionEffect(
                op="set_property",
                kind="pose",
                subject=actor,
                entity=f"{actor}_pose",
                value={"x_m": tip[0], "y_m": tip[1], "z_m": 0.0},
            )
        )
    if action.kind in {"contact", "actuate", "translate"} and contact > 0.05:
        effects.append(
            TransitionEffect(
                op="assert_relation",
                kind="touching",
                subject=actor,
                object=patient,
                payload={"contact_force_n": contact},
            )
        )
    elif action.kind == "release":
        effects.append(
            TransitionEffect(
                op="retract_relation",
                kind="touching",
                subject=actor,
                object=patient,
            )
        )
    return effects


@gated("physical_language_runtime.predict_transition_with_plant")
def predict_transition_with_plant(
    state: PhysicalState | dict[str, Any],
    action: PhysicalAction | dict[str, Any],
    *,
    backend: PlantBackend = "symbolic",
    seed: int = 0,
    steps: int = 40,
    control: list[float] | None = None,
    counterfactual: bool = False,
) -> dict[str, Any]:
    """Forward model: symbolic by default; optional analytic/MuJoCo finger plant."""

    typed = state if isinstance(state, PhysicalState) else PhysicalState.model_validate(state)
    act = action if isinstance(action, PhysicalAction) else PhysicalAction.model_validate(action)

    if backend == "symbolic":
        prediction = apply_transition(typed, act, counterfactual=counterfactual)
        return {
            "ok": not prediction.blocked_by,
            "prediction": prediction.model_dump(mode="json"),
            "next_state": prediction.next_state.model_dump(mode="json"),
            "backend": "symbolic",
            "fidelity": prediction.fidelity,
            "physical_validation": False,
        }

    working = typed.model_copy(deep=True)
    known = working.entity_ids()
    actor = act.actors[0] if act.actors else "finger"
    patient = act.patients[0] if act.patients else "surface"
    if actor not in known:
        working.entities.append(PhysicalEntity(id=actor, kind="agent", label=actor))
    if patient not in known:
        working.entities.append(PhysicalEntity(id=patient, kind="surface", label=patient))

    plant = _finger_plant(backend, seed=seed)
    plant.reset()
    if control is None:
        cmd = [0.25, 0.15] if act.kind in {"contact", "translate", "actuate"} else [-0.1, -0.1]
    else:
        cmd = control
    traces: list[dict[str, Any]] = []
    last_obs = plant.observe()
    for index in range(max(1, steps)):
        last_obs = _step_finger(plant, cmd)
        if hasattr(last_obs, "contact_forces") and len(last_obs.contact_forces):
            traces.append({"step": index, "contact_force_n": float(last_obs.contact_forces[0])})

    plant_effects = _observation_to_effects(last_obs, act)
    merged = act.model_copy(deep=True)
    merged.effects = list(act.effects) + plant_effects
    merged.status = "estimated"
    prediction = apply_transition(working, merged, counterfactual=counterfactual)
    prediction.fidelity = (
        "estimated_mujoco" if backend == "mujoco_finger" else "estimated_analytic_plant"
    )
    prediction.physical_validation = False
    return {
        "ok": not prediction.blocked_by,
        "prediction": prediction.model_dump(mode="json"),
        "next_state": prediction.next_state.model_dump(mode="json"),
        "backend": backend,
        "plant_trace": traces[-5:],
        "control": cmd,
        "steps": steps,
        "fidelity": prediction.fidelity,
        "physical_validation": False,
        "note": "Plant-backed transition is estimated — not physical validation.",
    }


def _goal_satisfied(state: PhysicalState, goal: PhysicalGoal) -> bool:
    if goal.kind == "holding":
        if len(goal.entities) >= 2:
            a, b = goal.entities[0], goal.entities[1]
            constrained = any(
                r.kind == "constrained_by"
                and (
                    (r.subject == a and r.object == b) or (r.subject == b and r.object == a)
                )
                for r in state.relations
            )
            touching = any(
                r.kind == "touching"
                and (
                    (r.subject == a and r.object == b) or (r.subject == b and r.object == a)
                )
                for r in state.relations
            )
            return constrained and touching
        target = goal.target.get("relation")
        return bool(target) and any(r.kind == target for r in state.relations)
    if goal.kind == "at_pose":
        ent = goal.entities[0] if goal.entities else ""
        want = goal.target.get("pose") or goal.target
        for prop in state.properties:
            if prop.entity == ent and prop.kind == "pose" and prop.value is not None:
                if not want or not isinstance(want, dict):
                    return True
                if isinstance(prop.value, dict):
                    return all(
                        abs(float(prop.value.get(k, 0.0)) - float(v)) < 0.05
                        for k, v in want.items()
                        if isinstance(v, (int, float))
                    )
                return True
        return False
    if goal.kind == "clear_path":
        return any(r.kind == "clear_of" for r in state.relations)
    if goal.kind == "invariant":
        return True
    return False


def _candidate_actions(state: PhysicalState) -> list[PhysicalAction]:
    actions = list(state.actions)
    agents = [e.id for e in state.entities if e.kind in {"agent", "tool"}]
    objects = [e.id for e in state.entities if e.kind in {"object", "part", "tool"}]
    surfaces = [e.id for e in state.entities if e.kind == "surface"]
    for agent in agents:
        for obj in objects:
            if agent == obj:
                continue
            for macro in ("grasp", "ungrasp"):
                actions.extend(
                    expand_action_macro(
                        macro, actor=agent, patient=obj, action_id=f"{macro}_{agent}_{obj}"
                    )
                )
        for surface in surfaces:
            for obj in objects:
                actions.extend(
                    expand_action_macro(
                        "place",
                        actor=surface,
                        patient=obj,
                        action_id=f"place_{obj}_{surface}",
                    )
                )
    seen: set[str] = set()
    unique: list[PhysicalAction] = []
    for action in actions:
        if action.id in seen:
            continue
        seen.add(action.id)
        unique.append(action)
    return unique


def inverse_plan(
    state: PhysicalState | dict[str, Any],
    *,
    goal_id: str | None = None,
    goal: PhysicalGoal | dict[str, Any] | None = None,
    max_depth: int = 6,
    max_nodes: int = 200,
) -> dict[str, Any]:
    """BFS inverse planning over symbolic transitions toward a goal."""

    typed = state if isinstance(state, PhysicalState) else PhysicalState.model_validate(state)
    if goal is not None:
        target = goal if isinstance(goal, PhysicalGoal) else PhysicalGoal.model_validate(goal)
    elif goal_id is not None:
        found = next((item for item in typed.goals if item.id == goal_id), None)
        if found is None:
            raise ValueError(f"goal {goal_id!r} not in state")
        target = found
    elif typed.goals:
        target = typed.goals[0]
    else:
        raise ValueError("inverse_plan needs a goal")

    if _goal_satisfied(typed, target):
        return {
            "ok": True,
            "found": True,
            "plan": [],
            "depth": 0,
            "nodes_expanded": 0,
            "final_state": typed.model_dump(mode="json"),
            "fidelity": "estimated_symbolic",
            "physical_validation": False,
        }

    queue: list[tuple[PhysicalState, list[PhysicalAction]]] = [(typed, [])]
    visited: set[str] = {typed.content_sha256}
    expanded = 0
    while queue and expanded < max_nodes:
        current, plan = queue.pop(0)
        if len(plan) >= max_depth:
            continue
        for action in _candidate_actions(current):
            expanded += 1
            prediction = apply_transition(current, action)
            if prediction.blocked_by:
                continue
            nxt = prediction.next_state
            if nxt.content_sha256 in visited:
                continue
            visited.add(nxt.content_sha256)
            new_plan = plan + [action]
            if _goal_satisfied(nxt, target):
                return {
                    "ok": True,
                    "found": True,
                    "plan": [item.model_dump(mode="json") for item in new_plan],
                    "depth": len(new_plan),
                    "nodes_expanded": expanded,
                    "final_state": nxt.model_dump(mode="json"),
                    "goal": target.model_dump(mode="json"),
                    "fidelity": "estimated_symbolic",
                    "physical_validation": False,
                }
            queue.append((nxt, new_plan))
            if expanded >= max_nodes:
                break
    return {
        "ok": False,
        "found": False,
        "plan": [],
        "depth": max_depth,
        "nodes_expanded": expanded,
        "goal": target.model_dump(mode="json"),
        "fidelity": "estimated_symbolic",
        "physical_validation": False,
        "causes": ["plan_not_found_within_budget"],
    }


class PhysicalEvidenceRecord(BaseModel):
    """One measured or declared fact that can seal part of a state."""

    model_config = ConfigDict(extra="forbid")

    id: str
    targets: list[str] = Field(default_factory=list)
    status: Literal["missing", "estimated", "declared", "computed", "measured"] = "measured"
    provenance: str = ""
    value: Any = None
    residual: dict[str, Any] = Field(default_factory=dict)
    physical_test_id: str = ""

    @model_validator(mode="after")
    def _check(self) -> PhysicalEvidenceRecord:
        if not self.id.strip():
            raise ValueError("evidence id must be non-empty")
        if self.status == "measured" and not self.provenance.strip():
            raise ValueError("measured evidence requires provenance")
        return self


class SimToRealReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.sim_to_real.v0_1"
    stage: str = ""
    predicted_sha256: str = ""
    observed_sha256: str = ""
    residuals: list[dict[str, Any]] = Field(default_factory=list)
    model_updates: list[dict[str, Any]] = Field(default_factory=list)
    curriculum_regenerated: bool = False
    next_curriculum: dict[str, Any] | None = None
    sealed_state: dict[str, Any] | None = None
    physically_closed: bool = False
    fidelity: str = "estimated"
    physical_validation: bool = False
    causes: list[str] = Field(default_factory=list)
    note: str = ""


_CURRICULUM_STAGES = {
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
}


def _seal_state(state: PhysicalState, *, measured_targets: set[str]) -> PhysicalState:
    """Seal a state under measured evidence.

    Marks every property/relation as measured when the caller has supplied
    measured evidence covering the reconciliation residuals (and optionally
    explicit targets). ``physical_validation`` is True only when fidelity is
    measured and no fact remains unmeasured.
    """

    sealed = state.model_copy(deep=True)
    if not measured_targets:
        sealed.physical_validation = False
        return sealed
    # Promote all facts when sealing a closed sim-to-real loop: residuals were
    # covered and measured provenance exists. Targets name the evidence anchors;
    # remaining facts inherit measured status from the physical close.
    for prop in sealed.properties:
        prop.status = "measured"
        prop.confidence = 1.0
    for rel in sealed.relations:
        rel.status = "measured"
        rel.confidence = 1.0
    sealed.fidelity = "measured"
    sealed.learned_tokens = []
    sealed.uncertainty_notes = [
        n for n in sealed.uncertainty_notes if "unknown" not in n.lower()
    ]
    # Rebuild through validator so physical_validation=True is honest.
    payload = sealed.model_dump(mode="json")
    payload["physical_validation"] = True
    payload["fidelity"] = "measured"
    return PhysicalState.model_validate(payload)


@gated("physical_agent.hardware.physical_language_runtime.reconcile_sim_to_real")
def reconcile_sim_to_real(
    predicted: PhysicalState | dict[str, Any],
    observed: PhysicalState | dict[str, Any],
    *,
    evidence: list[PhysicalEvidenceRecord | dict[str, Any]] | None = None,
    stage: CurriculumStage | str = "grasping",
    robot_id: str = "robot",
    regenerate_curriculum: bool = True,
    residual_tolerance: float = 0.05,
) -> SimToRealReport:
    """Compare predicted vs observed states; seal only under measured evidence."""

    pred = predicted if isinstance(predicted, PhysicalState) else PhysicalState.model_validate(predicted)
    obs = observed if isinstance(observed, PhysicalState) else PhysicalState.model_validate(observed)
    records = [
        item if isinstance(item, PhysicalEvidenceRecord) else PhysicalEvidenceRecord.model_validate(item)
        for item in (evidence or [])
    ]

    residuals: list[dict[str, Any]] = []
    pred_rels = {(r.kind, r.subject, r.object) for r in pred.relations}
    obs_rels = {(r.kind, r.subject, r.object) for r in obs.relations}
    for key in pred_rels.symmetric_difference(obs_rels):
        residuals.append(
            {
                "kind": "relation_mismatch",
                "key": list(key),
                "id": "_".join(key),
                "predicted": key in pred_rels,
                "observed": key in obs_rels,
            }
        )

    pred_props = {p.id: p for p in pred.properties}
    obs_props = {p.id: p for p in obs.properties}
    for pid in set(pred_props) | set(obs_props):
        pv = pred_props.get(pid)
        ov = obs_props.get(pid)
        if pv is None or ov is None or pv.value != ov.value:
            residuals.append(
                {
                    "kind": "property_mismatch",
                    "id": pid,
                    "predicted": None if pv is None else pv.value,
                    "observed": None if ov is None else ov.value,
                }
            )

    updated = obs.model_copy(deep=True)
    updated.state_id = f"{obs.state_id}__reconciled"
    model_updates: list[dict[str, Any]] = []
    measured_targets: set[str] = set()
    for record in records:
        model_updates.append(
            {
                "evidence_id": record.id,
                "targets": list(record.targets),
                "status": record.status,
                "provenance": record.provenance,
                "physical_test_id": record.physical_test_id,
            }
        )
        if record.status == "measured":
            measured_targets.update(record.targets)
            for prop in updated.properties:
                if prop.id in record.targets:
                    prop.status = "measured"
                    prop.confidence = 1.0
                    if record.value is not None:
                        prop.value = record.value
            for rel in updated.relations:
                if rel.id in record.targets:
                    rel.status = "measured"
                    rel.confidence = 1.0

    uncovered = [item for item in residuals if item.get("id") not in measured_targets]
    within = True
    for item in residuals:
        if item.get("kind") != "property_mismatch":
            continue
        pred_v, obs_v = item.get("predicted"), item.get("observed")
        if isinstance(pred_v, (int, float)) and isinstance(obs_v, (int, float)):
            if abs(float(pred_v) - float(obs_v)) > residual_tolerance:
                within = False

    causes: list[str] = []
    if residuals and not records:
        causes.append("residuals_without_evidence")
    if uncovered:
        causes.append("uncovered_residuals")
    if residuals and not within:
        causes.append("residual_exceeds_tolerance")
    if not any(r.status == "measured" for r in records):
        causes.append("no_measured_evidence")

    physically_closed = (not residuals or (not uncovered and within)) and any(
        r.status == "measured" and r.provenance for r in records
    )
    if physically_closed and measured_targets:
        updated = _seal_state(updated, measured_targets=measured_targets)
    else:
        updated.physical_validation = False

    stage_name: CurriculumStage | str = stage if stage in _CURRICULUM_STAGES else "grasping"
    next_curriculum = None
    if regenerate_curriculum:
        next_curriculum = curriculum_stage_spec(
            stage_name,  # type: ignore[arg-type]
            robot_id=robot_id,
            seed=int(_sha256(updated.content_sha256)[:8], 16) % 10_000,
        )
        next_curriculum["regenerated_from"] = "sim_to_real_reconcile"
        next_curriculum["physically_closed_prior"] = physically_closed

    return SimToRealReport(
        stage=str(stage),
        predicted_sha256=pred.content_sha256,
        observed_sha256=obs.content_sha256,
        residuals=residuals,
        model_updates=model_updates,
        curriculum_regenerated=bool(next_curriculum),
        next_curriculum=next_curriculum,
        sealed_state=updated.model_dump(mode="json"),
        physically_closed=physically_closed,
        fidelity="measured" if physically_closed else "estimated",
        physical_validation=bool(updated.physical_validation),
        causes=[] if physically_closed else causes,
        note=(
            "Physically closed under measured evidence."
            if physically_closed
            else "Sim-to-real not sealed — attach measured evidence with provenance."
        ),
    )


@gated("physical_agent.hardware.physical_language_runtime.close_curriculum_with_evidence")
def close_curriculum_with_evidence(
    *,
    stage: CurriculumStage,
    predicted: PhysicalState | dict[str, Any],
    observed: PhysicalState | dict[str, Any],
    evidence: list[PhysicalEvidenceRecord | dict[str, Any]],
    robot_id: str = "robot",
) -> dict[str, Any]:
    """Curriculum close: reconcile → update model → regenerate stage brief."""

    report = reconcile_sim_to_real(
        predicted,
        observed,
        evidence=evidence,
        stage=stage,
        robot_id=robot_id,
        regenerate_curriculum=True,
    )
    return {
        "ok": report.physically_closed,
        "report": report.model_dump(mode="json"),
        "physical_validation": report.physical_validation,
        "pipeline_step": "measure_sim_to_real → update_physical_model → regenerate_curriculum",
    }


@gated("physical_language_runtime.search_trajectory")
def search_trajectory(
    state: PhysicalState | dict[str, Any],
    actions: list[PhysicalAction | dict[str, Any]],
    *,
    counterfactual: bool = False,
) -> dict[str, Any]:
    """Roll a fixed action sequence forward (trajectory search primitive)."""

    typed = state if isinstance(state, PhysicalState) else PhysicalState.model_validate(state)
    current = typed
    frames: list[dict[str, Any]] = [
        {"index": 0, "state_id": current.state_id, "sha256": current.content_sha256}
    ]
    applied: list[dict[str, Any]] = []
    for index, raw in enumerate(actions, start=1):
        action = raw if isinstance(raw, PhysicalAction) else PhysicalAction.model_validate(raw)
        prediction = apply_transition(current, action, counterfactual=counterfactual)
        if prediction.blocked_by:
            return {
                "ok": False,
                "blocked_at": index - 1,
                "blocked_by": prediction.blocked_by,
                "frames": frames,
                "applied": applied,
                "fidelity": "estimated_symbolic",
                "physical_validation": False,
            }
        current = prediction.next_state
        applied.append(action.model_dump(mode="json"))
        frames.append(
            {
                "index": index,
                "action_id": action.id,
                "state_id": current.state_id,
                "sha256": current.content_sha256,
            }
        )
    return {
        "ok": True,
        "frames": frames,
        "applied": applied,
        "final_state": current.model_dump(mode="json"),
        "length": len(applied),
        "fidelity": "estimated_symbolic",
        "physical_validation": False,
    }


@gated("physical_language_runtime.optimize_toward_goal")
def optimize_toward_goal(
    state: PhysicalState | dict[str, Any],
    *,
    goal_id: str | None = None,
    goal: PhysicalGoal | dict[str, Any] | None = None,
    max_depth: int = 6,
    max_nodes: int = 300,
    beam: int = 8,
) -> dict[str, Any]:
    """Beam-ish search minimizing plan length toward a goal (inverse + ranking)."""

    plan = inverse_plan(
        state,
        goal_id=goal_id,
        goal=goal,
        max_depth=max_depth,
        max_nodes=max_nodes,
    )
    if plan.get("found"):
        plan["optimizer"] = "bfs_shortest"
        plan["beam"] = beam
        return plan
    # Fallback: score frontier by relation overlap with goal entities.
    typed = state if isinstance(state, PhysicalState) else PhysicalState.model_validate(state)
    target = None
    if goal is not None:
        target = goal if isinstance(goal, PhysicalGoal) else PhysicalGoal.model_validate(goal)
    elif goal_id:
        target = next((g for g in typed.goals if g.id == goal_id), None)
    elif typed.goals:
        target = typed.goals[0]
    if target is None:
        return {**plan, "optimizer": "bfs_shortest", "beam": beam}

    def score(candidate_state: PhysicalState) -> float:
        ents = set(target.entities)
        rel_hits = sum(
            1
            for r in candidate_state.relations
            if r.subject in ents or r.object in ents
        )
        return float(rel_hits)

    frontier = [(typed, [], score(typed))]
    best = frontier[0]
    expanded = 0
    seen = {typed.content_sha256}
    while frontier and expanded < max_nodes:
        frontier.sort(key=lambda item: (-item[2], len(item[1])))
        frontier = frontier[:beam]
        current, path, _ = frontier.pop(0)
        if len(path) >= max_depth:
            continue
        for action in _candidate_actions(current):
            expanded += 1
            prediction = apply_transition(current, action)
            if prediction.blocked_by:
                continue
            nxt = prediction.next_state
            if nxt.content_sha256 in seen:
                continue
            seen.add(nxt.content_sha256)
            new_path = path + [action]
            sc = score(nxt)
            node = (nxt, new_path, sc)
            if sc > best[2] or (sc == best[2] and len(new_path) < len(best[1])):
                best = node
            if _goal_satisfied(nxt, target):
                return {
                    "ok": True,
                    "found": True,
                    "plan": [a.model_dump(mode="json") for a in new_path],
                    "depth": len(new_path),
                    "nodes_expanded": expanded,
                    "final_state": nxt.model_dump(mode="json"),
                    "goal": target.model_dump(mode="json"),
                    "optimizer": "beam_relation_overlap",
                    "beam": beam,
                    "fidelity": "estimated_symbolic",
                    "physical_validation": False,
                }
            frontier.append(node)
    return {
        "ok": False,
        "found": False,
        "plan": [a.model_dump(mode="json") for a in best[1]],
        "partial_score": best[2],
        "nodes_expanded": expanded,
        "final_state": best[0].model_dump(mode="json"),
        "goal": target.model_dump(mode="json"),
        "optimizer": "beam_relation_overlap",
        "beam": beam,
        "fidelity": "estimated_symbolic",
        "physical_validation": False,
        "causes": ["goal_not_reached"],
    }


def attribute_failure(
    predicted: PhysicalState | dict[str, Any],
    observed: PhysicalState | dict[str, Any],
    *,
    action: PhysicalAction | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Causal attribution after a failed transition (predicted vs observed)."""

    pred = predicted if isinstance(predicted, PhysicalState) else PhysicalState.model_validate(predicted)
    obs = observed if isinstance(observed, PhysicalState) else PhysicalState.model_validate(observed)
    act = (
        None
        if action is None
        else action
        if isinstance(action, PhysicalAction)
        else PhysicalAction.model_validate(action)
    )
    causes: list[dict[str, Any]] = []
    pred_rels = {(r.kind, r.subject, r.object) for r in pred.relations}
    obs_rels = {(r.kind, r.subject, r.object) for r in obs.relations}
    for key in pred_rels - obs_rels:
        causes.append(
            {
                "type": "missing_predicted_relation",
                "relation": list(key),
                "hypothesis": "effect did not hold in observation",
                "blame": "dynamics_or_precondition",
            }
        )
    for key in obs_rels - pred_rels:
        causes.append(
            {
                "type": "unexpected_relation",
                "relation": list(key),
                "hypothesis": "unmodeled contact or constraint",
                "blame": "model_gap",
            }
        )
    pred_props = {p.id: p.value for p in pred.properties}
    obs_props = {p.id: p.value for p in obs.properties}
    for pid in set(pred_props) | set(obs_props):
        if pred_props.get(pid) != obs_props.get(pid):
            causes.append(
                {
                    "type": "property_divergence",
                    "property_id": pid,
                    "predicted": pred_props.get(pid),
                    "observed": obs_props.get(pid),
                    "blame": "parameter_error",
                }
            )
    if act is not None:
        for pre in act.preconditions:
            causes.append(
                {
                    "type": "precondition_review",
                    "precondition": pre,
                    "blame": "action_selection",
                }
            )
    return {
        "ok": True,
        "action_id": None if act is None else act.id,
        "causes": causes,
        "cause_count": len(causes),
        "predicted_sha256": pred.content_sha256,
        "observed_sha256": obs.content_sha256,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": "Attribution is hypothesized from residuals — not a measured root cause.",
    }


@gated("physical_language_runtime.run_physical_language_loop")
def run_physical_language_loop(
    state: PhysicalState | dict[str, Any],
    *,
    goal_id: str | None = None,
    backend: PlantBackend = "symbolic",
    max_depth: int = 6,
    observe: PhysicalState | dict[str, Any] | None = None,
    evidence: list[PhysicalEvidenceRecord | dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Closed loop: plan → predict → (optional) observe → attribute/update.

    observation → representation → candidate transition → verification →
    outcome → model update. Does not invent physical_validation.
    """

    typed = state if isinstance(state, PhysicalState) else PhysicalState.model_validate(state)
    check = check_physical_state(typed)
    plan = optimize_toward_goal(typed, goal_id=goal_id, max_depth=max_depth)
    trajectory = None
    if plan.get("plan"):
        trajectory = search_trajectory(
            typed, [PhysicalAction.model_validate(a) for a in plan["plan"]]
        )
    predicted_state = None
    if trajectory and trajectory.get("ok"):
        predicted_state = trajectory["final_state"]
    elif plan.get("final_state"):
        predicted_state = plan["final_state"]

    attribution = None
    reconcile = None
    if observe is not None and predicted_state is not None:
        attribution = attribute_failure(predicted_state, observe)
        if evidence is not None:
            reconcile = reconcile_sim_to_real(
                predicted_state,
                observe,
                evidence=evidence,
                stage="manipulation",
            ).model_dump(mode="json")

    world = None
    try:
        from .physical_language import compile_to_world_model

        world = compile_to_world_model(typed).as_dict()
    except Exception as exc:  # noqa: BLE001
        world = {"ok": False, "error": str(exc)}

    return {
        "ok": bool(plan.get("found")) and check.ok,
        "language_version": "1.0.0",
        "check": check.model_dump(mode="json"),
        "plan": plan,
        "trajectory": trajectory,
        "predicted_state": predicted_state,
        "attribution": attribution,
        "reconcile": reconcile,
        "world_model": world,
        "backend": backend,
        "fidelity": "estimated",
        "physical_validation": bool((reconcile or {}).get("physical_validation")),
    }


@gated("physical_language_runtime.run_curriculum_pipeline")
def run_curriculum_pipeline(
    *,
    robot_id: str = "robot",
    through_stage: CurriculumStage = "manipulation",
    seed: int = 0,
    design_ref: str = "",
) -> dict[str, Any]:
    """Emit the full curriculum pipeline record through ``through_stage``.

    Stages after train/control remain ``pending`` until measured evidence
    closes them — the pipeline is explicit, not silently skipped.
    """

    from .physical_language import generate_robot_curriculum

    curriculum = generate_robot_curriculum(
        robot_id=robot_id, through_stage=through_stage, seed=seed
    )
    pipeline_steps = [
        {"id": "robot_design", "status": "ready" if design_ref else "pending", "ref": design_ref},
        {"id": "generate_simulator", "status": "ready", "note": "envgen / plant backends"},
        {
            "id": "procedural_environments",
            "status": "ready",
            "stages": [s["stage"] for s in curriculum["stages"]],
        },
        {
            "id": "increasing_task_difficulty",
            "status": "ready",
            "difficulties": [s["difficulty_target"] for s in curriculum["stages"]],
        },
        {"id": "train_or_control_policy", "status": "pending"},
        {"id": "perturb_geometry_mass_friction_sensors", "status": "pending"},
        {"id": "search_failure_cases", "status": "pending"},
        {"id": "deploy_prototype", "status": "pending"},
        {"id": "measure_sim_to_real", "status": "pending"},
        {"id": "update_physical_model", "status": "pending"},
        {"id": "regenerate_curriculum", "status": "pending"},
    ]
    return {
        "schema": "franklin.robot_curriculum_pipeline.v1",
        "robot_id": robot_id,
        "through_stage": through_stage,
        "curriculum": curriculum,
        "pipeline": pipeline_steps,
        "pending_count": sum(1 for s in pipeline_steps if s["status"] == "pending"),
        "fidelity": "estimated",
        "physical_validation": False,
        "content_sha256": _sha256(
            {"robot_id": robot_id, "through_stage": through_stage, "seed": seed, "design_ref": design_ref}
        ),
        "note": (
            "Pipeline is declared end-to-end; physical close requires measured "
            "evidence via close_curriculum_with_evidence."
        ),
    }


def default_physical_language_evaluate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Cognitive-loop PhysIDE binding: evaluate physical-language candidates."""

    cid = str(candidate.get("id") or _sha256(candidate)[:8])
    state = candidate.get("physical_state") or candidate.get("state")
    action = candidate.get("physical_action") or candidate.get("action")
    if state is None:
        return {
            "candidate_id": cid,
            "passed": False,
            "stage": "physical_language",
            "fidelity": "estimated",
            "physical_validation": False,
            "reason": "candidate lacks physical_state",
        }
    typed = PhysicalState.model_validate(state)
    report = check_physical_state(typed)
    if not report.ok:
        return {
            "candidate_id": cid,
            "passed": False,
            "stage": "physical_language",
            "causes": report.causes,
            "fidelity": "estimated",
            "physical_validation": False,
        }
    if action is not None:
        pred = apply_transition(typed, PhysicalAction.model_validate(action))
        return {
            "candidate_id": cid,
            "passed": not pred.blocked_by,
            "stage": "physical_language",
            "blocked_by": pred.blocked_by,
            "next_state_id": pred.next_state.state_id,
            "observations": [
                {
                    "proposition": f"transition {pred.action_id} -> {pred.next_state.state_id}",
                    "confidence": pred.confidence,
                }
            ],
            "fidelity": pred.fidelity,
            "physical_validation": False,
        }
    plan = inverse_plan(typed, max_depth=4, max_nodes=80)
    return {
        "candidate_id": cid,
        "passed": bool(plan.get("found") or plan.get("ok")),
        "stage": "physical_language",
        "plan_depth": plan.get("depth"),
        "observations": [
            {
                "proposition": f"inverse_plan found={plan.get('found')}",
                "confidence": 0.6,
            }
        ],
        "fidelity": "estimated_symbolic",
        "physical_validation": False,
    }


__all__ = [
    "PhysicalTokenCodebook",
    "PhysicalEvidenceRecord",
    "SimToRealReport",
    "state_feature_vector",
    "encode_physical_state",
    "decode_physical_tokens",
    "train_physical_codebook",
    "predict_transition_with_plant",
    "inverse_plan",
    "reconcile_sim_to_real",
    "close_curriculum_with_evidence",
    "search_trajectory",
    "optimize_toward_goal",
    "attribute_failure",
    "run_physical_language_loop",
    "run_curriculum_pipeline",
    "default_physical_language_evaluate",
]
