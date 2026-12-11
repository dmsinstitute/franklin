"""Phase 8 — compact FEL-native solver trained on verified trajectories.

Learns a small linear policy over hashed goal/world features that ranks
transition choices. Training data comes only from hashed solver episodes with
``status=passed``. The policy proposes; deterministic verifiers still decide.
Never claims physical validation or replaces the trusted checker.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode(
            "utf-8"
        )
    ).hexdigest()


def _tokenize(text: str) -> list[str]:
    return [token for token in "".join(ch.lower() if ch.isalnum() else " " for ch in text).split() if token]


def feature_vector(goal: dict[str, Any], world_summary: dict[str, Any] | None = None, *, dim: int = 32) -> list[float]:
    """Bag-bag features into a fixed vector (deterministic, no learned embedder)."""
    tokens = _tokenize(str(goal.get("description") or goal.get("id") or ""))
    for req in goal.get("requirements") or []:
        tokens.extend(_tokenize(str(req.get("statement") or req.get("kind") or req)))
    if world_summary:
        tokens.extend(_tokenize(" ".join(str(item) for item in world_summary.get("propositions") or [])))
        tokens.extend(_tokenize(" ".join(str(item) for item in world_summary.get("uncertainties") or [])))
    vec = [0.0] * dim
    for token in tokens:
        index = int(_sha256(token)[:8], 16) % dim
        vec[index] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


class NativeSolverPolicy(BaseModel):
    """Linear ranking policy over feature vectors."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.native_solver_policy.v1"
    policy_id: str
    feature_dim: int = Field(default=32, ge=4, le=256)
    weights: list[float] = Field(default_factory=list)
    bias: float = 0.0
    training_episodes: int = 0
    training_sha256: str = ""
    fidelity: str = "estimated"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _validate(self) -> NativeSolverPolicy:
        if self.physical_validation:
            raise ValueError("native solver cannot claim physical_validation=True")
        if not self.policy_id.strip():
            raise ValueError("policy_id must be non-empty")
        if not self.weights:
            self.weights = [0.0] * self.feature_dim
        if len(self.weights) != self.feature_dim:
            raise ValueError("weights length must equal feature_dim")
        return self

    @gated("physical_agent.hardware.native_solver.NativeSolverPolicy.score")
    def score(self, features: list[float]) -> float:
        if len(features) != self.feature_dim:
            raise ValueError("feature length mismatch")
        return float(sum(w * x for w, x in zip(self.weights, features, strict=True)) + self.bias)

    def choose(self, candidates: list[dict[str, Any]], *, goal: dict[str, Any], world_summary: dict[str, Any] | None = None) -> dict[str, Any]:
        """Rank candidates; returns the top proposal with scores (propose only)."""
        base = feature_vector(goal, world_summary, dim=self.feature_dim)
        scored: list[dict[str, Any]] = []
        for candidate in candidates:
            # Blend goal features with a cheap candidate fingerprint.
            cand_tokens = feature_vector(
                {"description": json.dumps(candidate, sort_keys=True, default=str)[:400]},
                dim=self.feature_dim,
            )
            blended = [(a + b) * 0.5 for a, b in zip(base, cand_tokens, strict=True)]
            scored.append(
                {
                    "candidate_id": str(candidate.get("id") or _sha256(candidate)[:8]),
                    "score": round(self.score(blended), 6),
                    "candidate": candidate,
                }
            )
        scored.sort(key=lambda row: row["score"], reverse=True)
        return {
            "selected": scored[0] if scored else None,
            "ranking": scored,
            "policy_id": self.policy_id,
            "physical_validation": False,
            "note": "Native solver proposes; deterministic verifiers decide.",
        }

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["content_sha256"] = _sha256(payload)
        return payload


def load_verified_solver_trajectories(root: Path) -> list[dict[str, Any]]:
    """Load hashed solver episode reports with status=passed."""
    episode_dir = root / "runs" / "solver_episodes"
    if not episode_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(episode_dir.glob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if payload.get("status") != "passed" and not payload.get("ok"):
            continue
        rows.append(payload)
    return rows


@gated("native_solver.train_native_solver")
def train_native_solver(
    *,
    workspace: str | Path = ".",
    policy_id: str = "native_solver_v1",
    feature_dim: int = 32,
    learning_rate: float = 0.05,
    epochs: int = 8,
) -> dict[str, Any]:
    """Train a compact linear policy on verified solver episodes.

    Uses a verifier-guided perceptron-style update: pull the selected passing
    candidate score up, push lower-ranked blocked candidates down. Empty
    training sets yield a zero policy with an explicit ``not_trained`` status.
    """
    root = Path(workspace)
    trajectories = load_verified_solver_trajectories(root)
    policy = NativeSolverPolicy(policy_id=policy_id, feature_dim=feature_dim)
    if not trajectories:
        report = {
            "schema": "franklin.native_solver_train.v1",
            "status": "not_trained",
            "ok": False,
            "reason": "no verified solver episodes under runs/solver_episodes/",
            "policy": policy.as_dict(),
            "episode_count": 0,
            "physical_validation": False,
        }
        return report

    weights = list(policy.weights)
    bias = float(policy.bias)
    for _ in range(max(1, epochs)):
        for episode in trajectories:
            goal = dict((episode.get("contract") or {}).get("goal") or {})
            world = episode.get("world_model") or {}
            summary = {
                "propositions": [
                    item.get("proposition")
                    for item in (world.get("patterns") or [])
                    if isinstance(item, dict)
                ][:32],
                "uncertainties": [],
            }
            base = feature_vector(goal, summary, dim=feature_dim)
            selected_id = episode.get("selected_candidate_id")
            for row in episode.get("candidate_reports") or []:
                cid = str(row.get("candidate_id") or "")
                cand_feat = feature_vector(
                    {"description": cid + json.dumps(row.get("score") or {}, sort_keys=True)},
                    dim=feature_dim,
                )
                blended = [(a + b) * 0.5 for a, b in zip(base, cand_feat, strict=True)]
                target = 1.0 if (cid == selected_id and row.get("status") == "passed") else -0.25
                pred = sum(w * x for w, x in zip(weights, blended, strict=True)) + bias
                error = target - pred
                for i in range(feature_dim):
                    weights[i] += learning_rate * error * blended[i]
                bias += learning_rate * error * 0.1

    policy = NativeSolverPolicy(
        policy_id=policy_id,
        feature_dim=feature_dim,
        weights=[round(w, 6) for w in weights],
        bias=round(bias, 6),
        training_episodes=len(trajectories),
        training_sha256=_sha256([item.get("artifact_sha256") or item.get("episode_id") for item in trajectories]),
    )
    out_dir = root / "runs" / "native_solver"
    out_dir.mkdir(parents=True, exist_ok=True)
    policy_path = out_dir / f"{policy_id}.json"
    payload = policy.as_dict()
    policy_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {
        "schema": "franklin.native_solver_train.v1",
        "status": "trained",
        "ok": True,
        "policy": payload,
        "policy_path": str(policy_path),
        "episode_count": len(trajectories),
        "physical_validation": False,
        "note": (
            "Policy trained only on verified solver episodes. It proposes "
            "rankings; Franklin verifiers remain the decision authority."
        ),
    }


@gated("native_solver.run_native_solver_episode")
def run_native_solver_episode(
    *,
    policy: NativeSolverPolicy | dict[str, Any],
    goal: dict[str, Any],
    candidates: list[dict[str, Any]],
    world_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score candidates with a trained (or zero) native policy."""
    typed = policy if isinstance(policy, NativeSolverPolicy) else NativeSolverPolicy.model_validate(policy)
    choice = typed.choose(candidates, goal=goal, world_summary=world_summary)
    return {
        "schema": "franklin.native_solver_episode.v1",
        "ok": choice["selected"] is not None,
        "choice": choice,
        "physical_validation": False,
    }


def native_solver_schema() -> dict[str, Any]:
    return {
        "policy": NativeSolverPolicy.model_json_schema(),
        "physical_validation": False,
    }


__all__ = [
    "NativeSolverPolicy",
    "feature_vector",
    "load_verified_solver_trajectories",
    "native_solver_schema",
    "run_native_solver_episode",
    "train_native_solver",
]
