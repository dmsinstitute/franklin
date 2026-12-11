"""Franklin Cognitive Loop — the central intelligence loop (spec §2).

Goal or observation
        ↓
Construct or update FEL world model
        ↓
Identify uncertainty, requirements, and unsatisfied goals
        ↓
Generate candidate transformations
        ↓
Check candidates using FEL
        ↓
Evaluate candidates through tools or PhysIDE
        ↓
Choose and execute an action
        ↓
Observe the result
        ↓
Update FEL and solver memory

Every operation is preserved as:
  initial_world → predicted_world → observed_world
and the delta becomes the primary learning signal (Experience).

Default bindings (when callbacks are omitted):
* FEL check via :mod:`cognitive_substrate`
* PhysIDE evaluation via a lightweight structural simulator callback
* Communication questions when uncertainty blocks progress
* Experience compilation via :mod:`learning`
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field

from .world_model import Experience, WorldModel, WorldPattern, ground_observations

try:
    from .learning import compile_experience
except Exception:  # pragma: no cover
    compile_experience = None  # type: ignore[assignment]


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def default_fel_check(world: WorldModel, candidate: dict[str, Any]) -> dict[str, Any]:
    """Default FEL check: substrate projection + candidate structural screen.

    Does not require goals to already be marked satisfied — that is the loop's
    job. It does refuse candidates with no body, and surfaces open uncertainties
    as warnings rather than hard fails (communication asks for them).
    """
    from .cognitive_substrate import world_to_formal_english_facts

    projection = world_to_formal_english_facts(world)
    uncertainties = world.query({"kind": "uncertainty"})
    has_body = bool(candidate.get("transformation") or candidate.get("source") or candidate.get("kind"))
    passed = has_body
    return {
        "candidate_id": str(candidate.get("id") or ""),
        "passed": passed,
        "stage": "fel_check",
        "substrate_fact_count": projection.fel_fact_count,
        "open_uncertainties": [item.proposition for item in uncertainties],
        "reason": "" if passed else "candidate lacks transformation/source/kind",
        "physical_validation": False,
    }


def default_physide_evaluate(candidate: dict[str, Any]) -> dict[str, Any]:
    """Default PhysIDE evaluation: structural or physical-language when present.

    Codesign/manual sources are marked evaluated-but-not-compiled here; the
    solver episode remains the place for full compile. Physical-language
    candidates (``physical_state`` / ``physical_action``) are checked and
    transitioned symbolically. Never claims physical validation.
    """
    if candidate.get("physical_state") or candidate.get("state"):
        from .physical_language_runtime import default_physical_language_evaluate

        return default_physical_language_evaluate(candidate)

    cid = str(candidate.get("id") or _sha256(candidate)[:8])
    source = candidate.get("source") or candidate.get("transformation") or {}
    kind = str(candidate.get("kind") or source.get("generation") or "unknown")
    observations = list(candidate.get("predicted") or candidate.get("predicted_result") or [])
    if isinstance(observations, dict):
        observations = [observations]
    # Structural pass: non-empty source/transformation.
    passed = bool(source) or bool(observations)
    if not observations and passed:
        observations = [{"proposition": f"candidate {cid} structurally evaluated", "confidence": 0.5}]
    return {
        "candidate_id": cid,
        "passed": passed,
        "stage": "simulation",
        "kind": kind,
        "observations": observations,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": "Default PhysIDE binding is structural; use run_solver_episode for compile/gauntlet.",
    }


def default_communication_for_uncertainty(
    world: WorldModel,
    goal: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Emit questions for missing facts that block candidate selection."""
    from .communication import question_for_missing

    acts: list[dict[str, Any]] = []
    uncertainties = world.query({"kind": "uncertainty"})
    if not uncertainties:
        return acts
    candidate_ids = [str(item.get("id") or "?") for item in candidates]
    for item in uncertainties[:3]:
        act = question_for_missing(
            goal=str(goal.get("description") or goal.get("id") or "goal"),
            missing_proposition=item.proposition,
            candidates=candidate_ids,
            reason="uncertainty blocks cognitive-loop progress",
        )
        acts.append(act.model_dump(mode="json"))
    return acts


class LoopStep(BaseModel):
    """One preserved transition: before → predicted → observed."""

    model_config = ConfigDict(extra="forbid")

    step_id: str
    goal: dict[str, Any] = Field(default_factory=dict)
    before_world_sha256: str = ""
    before_version: int = 0
    predicted_patterns: list[dict[str, Any]] = Field(default_factory=list)
    observed_patterns: list[dict[str, Any]] = Field(default_factory=list)
    chosen_candidate: dict[str, Any] | None = None
    verification_results: list[dict[str, Any]] = Field(default_factory=list)
    communication_acts: list[dict[str, Any]] = Field(default_factory=list)
    experience_id: str = ""
    bindings_used: dict[str, str] = Field(default_factory=dict)


class CognitiveLoop(BaseModel):
    """Orchestrates WorldModel + Solver + PhysIDE simulation + Experience.

    This is the minimal faithful implementation of the spec's "Central
    Franklin loop" that remains deterministic and verifier-protected.
    Generators and neural fields *propose*; checks and simulators *decide*.
    """

    model_config = ConfigDict(extra="forbid")

    loop_id: str = Field(default_factory=lambda: f"loop_{uuid.uuid4().hex[:8]}")
    world: WorldModel
    seed: int = 0
    history: list[LoopStep] = Field(default_factory=list)
    experiences: list[Experience] = Field(default_factory=list)
    use_default_bindings: bool = True

    def identify_uncertainty(self) -> dict[str, Any]:
        """What blocks progress: missing facts, unsatisfied goals, violations."""
        uncertainties = self.world.query({"kind": "uncertainty"})
        goals = self.world.goals + self.world.query({"kind": "goal"})
        unsatisfied = [item for item in goals if "satisfied" not in item.proposition.lower()]
        return {
            "uncertain_patterns": [item.model_dump(mode="json") for item in uncertainties],
            "unsatisfied_goals": [item.model_dump(mode="json") for item in unsatisfied],
            "version": self.world.version,
            "state_uri": self.world.state_uri,
        }

    @gated("physical_agent.hardware.cognitive_loop.CognitiveLoop.update_from_observations")
    def update_from_observations(self, native_observations: list[dict[str, Any]], *, source: str = "sensor") -> list[WorldPattern]:
        """Ground native data → FEL assertions (spec §10), preserving uncertainty."""
        grounded = ground_observations(native_observations, source=source)
        asserted: list[WorldPattern] = []
        for idx, item in enumerate(grounded):
            pattern = item.to_pattern(pattern_id=f"obs_{self.world.version}_{idx}")
            if item.confidence < 0.75:
                pattern.kind = "uncertainty"
            self.world.assert_pattern(pattern)
            asserted.append(pattern)
        return asserted

    def step(
        self,
        *,
        goal: dict[str, Any],
        candidates: list[dict[str, Any]],
        check_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        simulate_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        rank_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    ) -> LoopStep:
        """Run one full loop iteration and record Experience.

        - candidates: list of {"id":..., "transformation":..., "predicted": [...], "cost": ...}
        - check_fn: FEL / verifier check → {"passed": bool, "reason": str}
        - simulate_fn: PhysIDE evaluation → {"passed": bool, "observations": [...]}
        - rank_fn: optional custom ranking; default uses goal_satisfaction + cost

        When ``use_default_bindings`` is True and callbacks are omitted, FEL
        substrate checks, structural PhysIDE evaluation, and communication
        questions for uncertainty are applied automatically.
        """
        before_sha = self.world.content_sha256
        before_version = self.world.version
        step_id = f"step_{_sha256([before_sha, goal, candidates])[:10]}"
        bindings_used = {
            "check": "custom" if check_fn is not None else ("default_fel" if self.use_default_bindings else "none"),
            "simulate": "custom" if simulate_fn is not None else ("default_physide" if self.use_default_bindings else "none"),
            "communication": "default" if self.use_default_bindings else "none",
            "learning": "compile_experience" if compile_experience is not None else "none",
        }

        resolved_check = check_fn
        resolved_sim = simulate_fn
        if self.use_default_bindings:
            if resolved_check is None:
                resolved_check = lambda c, _w=self.world: default_fel_check(_w, c)
            if resolved_sim is None:
                resolved_sim = default_physide_evaluate

        # 1. record goal in world
        goal_pattern = WorldPattern(
            id=f"goal_{step_id}",
            kind="goal",
            proposition=str(goal.get("description") or goal.get("id") or "unspecified goal"),
            payload=dict(goal),
            confidence=1.0,
            source="cognitive_loop",
        )
        try:
            self.world.assert_pattern(goal_pattern)
        except ValueError:
            pass  # duplicate goal id
        self.world.goals.append(goal_pattern)

        # 1b. communication as world-model repair when uncertainty blocks
        communication_acts: list[dict[str, Any]] = []
        if self.use_default_bindings:
            communication_acts = default_communication_for_uncertainty(self.world, goal, candidates)

        # 2. generate predictions from candidates (what we expect to see)
        predicted: list[dict[str, Any]] = []
        for candidate in candidates:
            pred = candidate.get("predicted") or candidate.get("predicted_result") or []
            if isinstance(pred, list):
                predicted.extend(pred)
            elif isinstance(pred, dict):
                predicted.append(pred)

        if predicted:
            self.world.predict(str(goal.get("id") or step_id), predicted)

        # 3. check + evaluate each candidate
        evaluated: list[dict[str, Any]] = []
        verification_results: list[dict[str, Any]] = []
        for candidate in candidates:
            cid = str(candidate.get("id") or _sha256(candidate)[:8])
            check_result: dict[str, Any] = {"candidate_id": cid, "passed": True, "stage": "fel_check"}
            if resolved_check is not None:
                try:
                    check_result = resolved_check(candidate)
                except Exception as exc:  # keep fault typed
                    check_result = {"candidate_id": cid, "passed": False, "reason": str(exc), "stage": "fel_check"}

            sim_result: dict[str, Any] = {"candidate_id": cid, "passed": True, "stage": "simulation"}
            if resolved_sim is not None and check_result.get("passed", True):
                try:
                    sim_result = resolved_sim(candidate)
                except Exception as exc:
                    sim_result = {"candidate_id": cid, "passed": False, "reason": str(exc), "stage": "simulation"}

            combined_passed = bool(check_result.get("passed", True) and sim_result.get("passed", True))
            verification_results.append({"candidate_id": cid, "check": check_result, "simulation": sim_result, "passed": combined_passed})
            evaluated.append({**candidate, "id": cid, "check": check_result, "simulation": sim_result, "passed": combined_passed})

        # 4. rank and choose — verifier-protected: lowest cost among those that passed, else least-bad
        passed = [item for item in evaluated if item.get("passed")]
        pool = passed if passed else evaluated
        if rank_fn is not None:
            try:
                ranked = rank_fn(pool)
            except Exception:
                ranked = sorted(pool, key=lambda c: float(c.get("cost", 0.0)))
        else:
            ranked = sorted(
                pool,
                key=lambda c: (0 if c.get("passed") else 1, float(c.get("cost", 0.0)), -float(c.get("confidence", 0.0))),
            )

        chosen = ranked[0] if ranked else None

        # 5. "execute" is observing the chosen candidate's predicted outcome
        observed: list[dict[str, Any]] = []
        if chosen is not None and resolved_sim is not None:
            sim = chosen.get("simulation") or {}
            observed = list(sim.get("observations") or sim.get("actual") or [])
            if not observed and chosen.get("predicted"):
                observed = []
        outcomes = self.world.observe(str(goal.get("id") or step_id), observed if observed else [])

        # 6. produce Experience (spec §27) — the primary learning signal
        experience = Experience(
            experience_id=f"exp_{step_id}",
            initial_world_sha256=before_sha,
            initial_version=before_version,
            goal=dict(goal),
            proposed_transformation=dict(chosen) if chosen else {},
            predicted_result=list(predicted),
            actual_result=list(observed),
            verification_results=list(verification_results),
            cost=float(chosen.get("cost", 0.0)) if chosen else 0.0,
            failure_explanation=""
            if (chosen and chosen.get("passed"))
            else str((chosen or {}).get("check", {}).get("reason") or "no passing candidate"),
            reusable_patterns=[],
            prediction_outcomes=list(outcomes),
        )
        self.experiences.append(experience)

        # 7. update FEL memory with outcome; compile Experience into reusable knowledge
        if compile_experience is not None:
            try:
                compile_experience(experience, self.world)
            except Exception:
                pass  # learning never breaks the loop

        loop_step = LoopStep(
            step_id=step_id,
            goal=dict(goal),
            before_world_sha256=before_sha,
            before_version=before_version,
            predicted_patterns=list(predicted),
            observed_patterns=list(observed),
            chosen_candidate=dict(chosen) if chosen else None,
            verification_results=list(verification_results),
            communication_acts=communication_acts,
            experience_id=experience.experience_id,
            bindings_used=bindings_used,
        )
        self.history.append(loop_step)
        return loop_step

    @gated("physical_agent.hardware.cognitive_loop.CognitiveLoop.step_with_path_inference")
    def step_with_path_inference(
        self,
        *,
        goal: dict[str, Any],
        creative_report: dict[str, Any] | None = None,
        check_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        simulate_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        seed: int = 0,
    ) -> LoopStep:
        """Generate candidates via intelligent path inference (current→future).

        Uses hyperbolic univocal semantics, heteroclinic dynamics, liquid CfC
        scoring, creative long-range edges, and simplifying constraints.
        """
        from .path_inference import infer_solution_paths

        report = infer_solution_paths(
            world=self.world,
            goal=goal,
            creative_report=creative_report,
            seed=seed or self.seed,
        )
        candidates: list[dict[str, Any]] = []
        for path in report.paths:
            candidates.append(
                {
                    "id": path.path_id,
                    "kind": "hypothesis",
                    "transformation": {
                        "op": "follow_solution_path",
                        "nodes": list(path.node_ids),
                        "edges": list(path.edge_ids),
                        "creative_jumps": path.creative_jumps,
                    },
                    "source": {
                        "path_id": path.path_id,
                        "liquid_score": path.liquid_score,
                        "hyperbolic_length": path.total_hyperbolic_length,
                        "generation": "path_inference",
                    },
                    "predicted": list(path.predicted_future),
                    "cost": path.total_cost,
                    "confidence": min(0.85, 0.4 + 0.4 * path.liquid_score),
                }
            )
        return self.step(goal=goal, candidates=candidates, check_fn=check_fn, simulate_fn=simulate_fn)

    @gated("physical_agent.hardware.cognitive_loop.CognitiveLoop.step_with_field")
    def step_with_field(
        self,
        *,
        goal: dict[str, Any],
        field: Any,
        count: int = 4,
        check_fn: Any | None = None,
        simulate_fn: Any | None = None,
    ) -> LoopStep:
        """Generate candidates via heteroclinic field trajectories (spec §20-21).

        The field proposes; verifiers decide. This keeps the proposal/judge
        split while exercising the field's associative retrieval and sequential
        activation.
        """
        try:
            state = field.encode(self.world, goal_id=str(goal.get("id") or ""))
            del state
            trajectory = field.run_until_transition() if hasattr(field, "run_until_transition") else field.step()
            candidates: list[dict[str, Any]] = []
            seq = getattr(trajectory, "sequence", []) or []
            if not seq:
                seq = [node.id for node in getattr(field, "nodes", [])][:count]
            for idx, item in enumerate(seq[:count]):
                candidates.append(
                    {
                        "id": f"field_{item}_{idx}",
                        "transformation": {"field_node": item, "trajectory": list(seq)},
                        "predicted": [{"proposition": f"field candidate {item} succeeds", "confidence": 0.6}],
                        "cost": float(idx) * 0.1,
                        "confidence": 0.6,
                        "source": {"field_trajectory": list(seq)},
                    }
                )
        except Exception:
            candidates = []
        return self.step(goal=goal, candidates=candidates, check_fn=check_fn, simulate_fn=simulate_fn)

    @gated("physical_agent.hardware.cognitive_loop.CognitiveLoop.persist")
    def persist(self, root: Path) -> Path:
        """Write hashed episode under runs/cognitive_loops/<loop_id>/."""
        run_dir = root / "cognitive_loops" / self.loop_id
        run_dir.mkdir(parents=True, exist_ok=True)
        payload = self.model_dump(mode="json")
        payload["content_sha256"] = _sha256(payload)
        _write_json(run_dir / "episode.json", payload)
        for exp in self.experiences:
            _write_json(run_dir / f"experience_{exp.experience_id}.json", exp.model_dump(mode="json"))
        return run_dir


@gated("physical_agent.hardware.cognitive_loop.candidates_from_field")
def candidates_from_field(
    field: Any,
    world: WorldModel,
    goal: dict[str, Any],
    *,
    count: int = 4,
) -> list[dict[str, Any]]:
    """Stateless helper: field → candidate list for use outside the loop."""
    try:
        field.encode(world, goal_id=str(goal.get("id") or ""))
        traj = field.run_until_transition() if hasattr(field, "run_until_transition") else field.step()
        seq = getattr(traj, "sequence", []) or []
        if not seq:
            seq = [node.id for node in getattr(field, "nodes", [])][:count]
        return [
            {
                "id": f"field_{item}_{idx}",
                "transformation": {"field_node": item},
                "predicted": [{"proposition": f"field candidate {item} succeeds"}],
                "cost": float(idx) * 0.1,
            }
            for idx, item in enumerate(seq[:count])
        ]
    except Exception:
        return []


__all__ = [
    "CognitiveLoop",
    "LoopStep",
    "candidates_from_field",
    "default_communication_for_uncertainty",
    "default_fel_check",
    "default_physide_evaluate",
]
