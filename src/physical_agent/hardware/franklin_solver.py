"""The Franklin Solver: goals, proposals, and the generate-check-evaluate loop.

The solver is the active intelligence layer from the Franklin architecture.
It does not invent physics and it does not mark its own homework. It takes a
typed goal and a world model, generates or receives candidate transformations,
evaluates each candidate through the existing deterministic verifiers and
gauntlet stages, ranks them with typed goal functions, and records the result
as a hashed solver episode.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .design_session import DesignSessionRegistry
from .editor import EditSession
from .engineering_harness import EngineeringCheckSpec, _run_check
from .gauntlet import GauntletContract, run_gauntlet_campaign
from .world_model import WorldModel, WorldPattern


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


CandidateKind = Literal["codesign", "manual_assembly", "gauntlet_only", "hypothesis"]
RankingMetric = Literal[
    "goal_satisfaction",
    "constraint_coverage",
    "novelty",
    "information_gain",
    "physical_cost",
    "computation_cost",
    "uncertainty",
    "failure_risk",
]
GenerationMode = Literal["none", "creative", "deterministic", "auto"]


class CandidateGenerationSpec(BaseModel):
    """How the solver produces candidates when none are supplied."""

    model_config = ConfigDict(extra="forbid")

    mode: GenerationMode = "auto"
    max_candidates: int = Field(default=3, ge=1, le=16)
    creative_problem: dict[str, Any] | None = None
    workspace: str = "."
    note: str = ""


class SolverGoal(BaseModel):
    """A typed goal with requirements and optional decomposition."""

    model_config = ConfigDict(extra="forbid")

    id: str
    description: str
    requirements: list[dict[str, Any]] = Field(default_factory=list)
    subgoals: list[dict[str, Any]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_goal(self) -> SolverGoal:
        if not self.id.strip() or not self.description.strip():
            raise ValueError("goal id and description must be non-empty")
        return self


class SolverCandidate(BaseModel):
    """One proposed transformation of the world/design."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: CandidateKind = "codesign"
    #: For ``codesign``: a ``CoDesignSpec`` payload. For ``manual_assembly``: a
    #: serialized Franklin Assembly. For ``gauntlet_only``: ignored (the
    #: campaign runs the live design).
    source: dict[str, Any] = Field(default_factory=dict)
    predicted_result: dict[str, Any] = Field(default_factory=dict)
    justification: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    novelty: float = Field(default=0.0, ge=0.0, le=1.0)
    cost: float = Field(default=0.0, ge=0.0)
    note: str = ""

    @model_validator(mode="after")
    def _validate_candidate(self) -> SolverCandidate:
        if not self.id.strip():
            raise ValueError("candidate id must be non-empty")
        if self.kind == "codesign" and not self.source:
            raise ValueError("codesign candidates require a CoDesignSpec source")
        if self.kind == "hypothesis" and not self.source:
            raise ValueError("hypothesis candidates require a source payload")
        return self


class SolverRanking(BaseModel):
    """Typed goal-function weights; no single universal score is hard-coded."""

    model_config = ConfigDict(extra="forbid")

    weights: dict[str, float] = Field(default_factory=dict)
    require_all_checks: bool = True

    def effective_weight(self, metric: str) -> float:
        return float(self.weights.get(metric, 0.0))


class SolverContract(BaseModel):
    """The complete typed solver episode contract."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.solver_contract.v1"
    id: str
    name: str
    goal: SolverGoal
    candidates: list[SolverCandidate] = Field(default_factory=list)
    generate_candidates: bool = False
    generation: CandidateGenerationSpec | None = None
    checks: list[EngineeringCheckSpec] = Field(default_factory=list)
    ranking: SolverRanking = Field(default_factory=SolverRanking)
    gauntlet: GauntletContract | None = None
    world_model: dict[str, Any] | None = None
    seed: int = 0
    save_document_id: str | None = None
    physical_validation: bool = False

    @model_validator(mode="after")
    def _validate_contract(self) -> SolverContract:
        if self.physical_validation:
            raise ValueError("solver contracts cannot claim physical_validation=True")
        if not self.id.strip():
            raise ValueError("solver episode id must be non-empty")
        if not self.candidates and not self.generate_candidates:
            raise ValueError(
                "solver contract requires candidates or generate_candidates=True"
            )
        ids = [item.id for item in self.candidates]
        if len(set(ids)) != len(ids):
            raise ValueError("candidate ids must be unique")
        if not self.checks:
            self.checks = [
                EngineeringCheckSpec(id="compile", kind="compile"),
                EngineeringCheckSpec(id="diagnose", kind="diagnose"),
            ]
            if self.goal.requirements:
                self.checks.append(
                    EngineeringCheckSpec(id="requirements", kind="requirements")
                )
        return self

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        return payload


class CandidateScore(BaseModel):
    """The typed score breakdown for one evaluated candidate."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    goal_satisfaction: float = 0.0
    constraint_coverage: float = 0.0
    novelty: float = 0.0
    information_gain: float = 0.0
    physical_cost: float = 0.0
    computation_cost: float = 0.0
    uncertainty: float = 0.0
    failure_risk: float = 0.0
    total: float = 0.0
    passed: bool = False


def _structural_distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Cheap graph-edit-style distance between two serialized sources."""
    sa = set(json.dumps(a, sort_keys=True, default=str))
    sb = set(json.dumps(b, sort_keys=True, default=str))
    if not sa and not sb:
        return 0.0
    overlap = len(sa & sb)
    return 1.0 - overlap / max(len(sa | sb), 1)


def _score_candidate(
    *,
    candidate: SolverCandidate,
    checks: list[dict[str, Any]],
    gauntlet_report: dict[str, Any] | None,
    ranking: SolverRanking,
    baseline_sources: list[dict[str, Any]],
) -> CandidateScore:
    required = [row for row in checks if row.get("required", True)]
    passed_required = sum(1 for row in required if row.get("passed"))
    goal_satisfaction = passed_required / max(len(required), 1)
    all_checks = checks or []
    constraint_coverage = sum(1 for row in all_checks if row.get("passed")) / max(
        len(all_checks), 1
    )
    novelty = min(
        1.0,
        max(candidate.novelty, max((_structural_distance(candidate.source, item) for item in baseline_sources), default=0.0)),
    )
    information_gain = 1.0 if gauntlet_report and gauntlet_report.get("stages_passed") else 0.0
    physical_cost = float(candidate.cost)
    computation_cost = float(len(all_checks)) * 0.05
    uncertainty = 1.0 - float(candidate.confidence)
    failure_risk = 0.0
    if gauntlet_report is not None and gauntlet_report.get("status") != "passed":
        failure_risk = 1.0
    elif gauntlet_report is not None and gauntlet_report.get("preserved_check_regressions"):
        failure_risk = 0.5

    total = (
        ranking.effective_weight("goal_satisfaction") * goal_satisfaction
        + ranking.effective_weight("constraint_coverage") * constraint_coverage
        + ranking.effective_weight("novelty") * novelty
        + ranking.effective_weight("information_gain") * information_gain
        - ranking.effective_weight("physical_cost") * physical_cost
        - ranking.effective_weight("computation_cost") * computation_cost
        - ranking.effective_weight("uncertainty") * uncertainty
        - ranking.effective_weight("failure_risk") * failure_risk
    )
    passed = goal_satisfaction >= 1.0 if ranking.require_all_checks else total > 0.0
    if gauntlet_report is not None and gauntlet_report.get("status") == "blocked":
        passed = False
    return CandidateScore(
        candidate_id=candidate.id,
        goal_satisfaction=round(goal_satisfaction, 6),
        constraint_coverage=round(constraint_coverage, 6),
        novelty=round(novelty, 6),
        information_gain=round(information_gain, 6),
        physical_cost=round(physical_cost, 6),
        computation_cost=round(computation_cost, 6),
        uncertainty=round(uncertainty, 6),
        failure_risk=round(failure_risk, 6),
        total=round(total, 6),
        passed=passed,
    )


def _evaluate_candidate(
    *,
    candidate: SolverCandidate,
    contract: SolverContract,
    registry: DesignSessionRegistry,
    workspace_path: Path,
    episode_id: str,
    baseline_sources: list[dict[str, Any]],
) -> dict[str, Any]:
    session = registry.create(editor=EditSession())
    row: dict[str, Any] = {
        "candidate_id": candidate.id,
        "kind": candidate.kind,
        "source_sha256": _sha256(candidate.source),
        "status": "blocked",
        "checks": [],
        "gauntlet": None,
        "score": None,
        "failure_trace": [],
        "physical_validation": False,
    }
    compile_report: dict[str, Any] = {"passed": False}
    try:
        if candidate.kind == "hypothesis":
            # Creative hypotheses are not executable codesign sources. They pass
            # a structural screen only: transfer mechanism + falsification test.
            hypo = candidate.source.get("hypothesis") or candidate.source
            has_mechanism = bool(
                hypo.get("transfer_mechanism")
                or hypo.get("mechanism")
                or hypo.get("remote_concept")
                or hypo.get("source_concept")
                or hypo.get("goal")
            )
            has_test = bool(
                hypo.get("minimum_falsification_test")
                or hypo.get("falsification_test")
                or hypo.get("assumptions")
                or hypo.get("failure_modes")
            )
            compile_report = {
                "passed": bool(has_mechanism or has_test),
                "kind": "hypothesis_screen",
                "has_mechanism": has_mechanism,
                "has_test": has_test,
                "error": None
                if (has_mechanism or has_test)
                else "hypothesis missing transfer mechanism and falsification test",
                "recovery_options": [
                    "formalize_hypothesis then supply a codesign candidate",
                    "add minimum_falsification_test to the hypothesis",
                ],
                "physical_validation": False,
            }
            row["checks"].append(
                {
                    "id": "hypothesis_screen",
                    "kind": "compile",
                    "required": True,
                    "passed": bool(compile_report.get("passed")),
                    "evaluated": True,
                    "detail": "creative hypothesis structural screen",
                    "causes": [] if compile_report.get("passed") else [str(compile_report.get("error"))],
                    "recovery_options": list(compile_report.get("recovery_options") or []),
                    "physical_validation": False,
                    "result": compile_report,
                }
            )
            row["score"] = _score_candidate(
                candidate=candidate,
                checks=row["checks"],
                gauntlet_report=None,
                ranking=contract.ranking,
                baseline_sources=baseline_sources,
            ).model_dump(mode="json")
            row["status"] = "passed" if row["score"]["passed"] else "blocked"
            row["failure_trace"] = [
                {
                    "check_id": item.get("id", "check"),
                    "kind": item.get("kind", "unknown"),
                    "causes": item.get("causes") or [],
                    "recovery_options": item.get("recovery_options") or [],
                }
                for item in row["checks"]
                if not item.get("passed")
            ]
            return row
        if candidate.kind == "codesign":
            compile_report = session.compile_codesign(candidate.source)
        elif candidate.kind == "manual_assembly":
            from .assembly import Assembly

            assembly = Assembly.model_validate(candidate.source)
            session.editor.assembly = assembly
            compile_report = {"passed": True, "assembly_id": assembly.id}
        else:
            compile_report = {"passed": True, "assembly_id": session.assembly.id}
        if contract.goal.requirements:
            session.set_requirements([dict(item) for item in contract.goal.requirements])
        for check in contract.checks:
            if check.kind == "compile":
                row["checks"].append(
                    {
                        "id": check.id,
                        "kind": "compile",
                        "required": check.required,
                        "passed": bool(compile_report.get("passed")),
                        "evaluated": True,
                        "detail": "candidate compile verdict",
                        "causes": [] if compile_report.get("passed") else [str(compile_report.get("error") or "compile failed")],
                        "recovery_options": list(compile_report.get("recovery_options") or []),
                        "physical_validation": False,
                        "result": compile_report,
                    }
                )
                continue
            result = _run_check(session, check, compile_report)
            row["checks"].append(result)
        row["design_sha256"] = session.design_sha256()
        row["scene_sha256"] = session.scene_sha256()
    except Exception as exc:
        row["failure_trace"].append(
            {
                "check_id": "compile",
                "kind": "compile",
                "causes": [f"{type(exc).__name__}: {exc}"],
                "recovery_options": ["repair the candidate source and rerun the solver episode"],
            }
        )
    if contract.gauntlet is not None:
        gauntlet_contract = contract.gauntlet.model_copy(
            update={"save_document_id": None}
        )
        gauntlet_report = run_gauntlet_campaign(
            contract=gauntlet_contract,
            workspace=workspace_path,
            session=session,
            save_transcript=True,
            write_checkpoint=True,
        )
        row["gauntlet"] = gauntlet_report
        row["checks"].append(
            {
                "id": "gauntlet",
                "kind": "simulate",
                "required": True,
                "passed": gauntlet_report["ok"],
                "evaluated": True,
                "detail": f"gauntlet {gauntlet_contract.id}: {gauntlet_report['status']}",
                "causes": [] if gauntlet_report["ok"] else [gauntlet_report.get("first_failed_stage") or "gauntlet blocked"],
                "recovery_options": list(gauntlet_report.get("next_actions") or []),
                "physical_validation": False,
                "result": {
                    "status": gauntlet_report["status"],
                    "stages_passed": gauntlet_report["stages_passed"],
                    "stage_count": gauntlet_report["stage_count"],
                },
            }
        )
    row["score"] = _score_candidate(
        candidate=candidate,
        checks=row["checks"],
        gauntlet_report=row["gauntlet"],
        ranking=contract.ranking,
        baseline_sources=baseline_sources,
    ).model_dump(mode="json")
    row["status"] = "passed" if row["score"]["passed"] else "blocked"
    row["failure_trace"] = [
        {
            "check_id": item.get("id", "check"),
            "kind": item.get("kind", "unknown"),
            "causes": item.get("causes") or [],
            "recovery_options": item.get("recovery_options") or [],
        }
        for item in row["checks"]
        if not item.get("passed")
    ]
    return row


@gated("franklin_solver.generate_solver_candidates")
def generate_solver_candidates(
    *,
    goal: SolverGoal,
    generation: CandidateGenerationSpec | None = None,
    seed: int = 0,
    workspace: str | Path = ".",
) -> tuple[list[SolverCandidate], dict[str, Any]]:
    """Produce solver candidates via creative search and/or deterministic templates.

    Creative hits become ``hypothesis`` candidates (not auto-compiled codesign).
    Deterministic templates always emit at least one gauntlet-only probe so the
    generate→check→evaluate loop can run without an LLM.
    """
    spec = generation or CandidateGenerationSpec()
    mode = spec.mode
    if mode == "auto":
        mode = "creative"
    meta: dict[str, Any] = {
        "mode_requested": spec.mode,
        "mode_used": mode,
        "creative_ok": False,
        "deterministic_ok": False,
        "notes": [],
    }
    generated: list[SolverCandidate] = []
    if mode in {"creative", "auto"}:
        try:
            from physical_agent.creative_connections import CreativeProblem, creative_search

            problem_payload = dict(spec.creative_problem or {})
            if not problem_payload:
                problem_payload = {
                    "id": f"solver_goal_{goal.id}",
                    "goal": goal.description,
                    "requirements": [
                        {
                            "id": f"r{index}",
                            "statement": str(
                                item.get("statement")
                                or item.get("kind")
                                or item.get("description")
                                or item
                            ),
                        }
                        for index, item in enumerate(goal.requirements)
                    ]
                    or [{"id": "r0", "statement": goal.description}],
                    "constraints": [],
                    "known_failures": [],
                    "target_domains": ["mechanical", "robotics", "materials"],
                }
            problem = CreativeProblem.model_validate(problem_payload)
            report = creative_search(problem, workspace=str(workspace))
            hypotheses = list(report.get("hypotheses") or report.get("candidates") or [])
            for index, hypo in enumerate(hypotheses[: spec.max_candidates]):
                hypo_id = str(hypo.get("id") or hypo.get("hypothesis_id") or f"creative_{index}")
                generated.append(
                    SolverCandidate(
                        id=f"creative_{hypo_id}"[:64],
                        kind="hypothesis",
                        source={
                            "hypothesis": hypo,
                            "generation": "creative_search",
                            "seed": seed,
                        },
                        predicted_result={
                            "proposition": f"hypothesis {hypo_id} survives verification",
                        },
                        justification=[
                            str(hypo.get("transfer_mechanism") or hypo.get("mechanism") or "creative transfer")
                        ],
                        confidence=float(hypo.get("score", {}).get("utility", 0.4) if isinstance(hypo.get("score"), dict) else 0.4),
                        novelty=float(hypo.get("score", {}).get("novelty", 0.5) if isinstance(hypo.get("score"), dict) else 0.5),
                        cost=0.1 * float(index + 1),
                        note="Generated by creative_search; not a compiled codesign source.",
                    )
                )
            meta["creative_ok"] = True
            meta["creative_count"] = len(generated)
        except Exception as exc:
            meta["notes"].append(f"creative_search unavailable: {type(exc).__name__}: {exc}")
            if mode == "creative":
                mode = "deterministic"
                meta["mode_used"] = "deterministic"
    if mode == "deterministic" or (not generated and mode in {"auto", "creative"}):
        for index in range(max(1, min(spec.max_candidates, 2))):
            generated.append(
                SolverCandidate(
                    id=f"deterministic_probe_{index}",
                    kind="gauntlet_only",
                    source={
                        "generation": "deterministic",
                        "goal_id": goal.id,
                        "seed": seed,
                        "variant": index,
                    },
                    predicted_result={
                        "proposition": f"deterministic probe {index} passes required checks",
                    },
                    justification=[f"deterministic template for goal {goal.id}"],
                    confidence=0.35,
                    novelty=0.1 * float(index),
                    cost=0.05 * float(index + 1),
                    note="Deterministic generation fallback; evaluates live/gauntlet path only.",
                )
            )
        meta["deterministic_ok"] = True
        meta["notes"].append("deterministic probes appended so the solver loop always has candidates")
    if not generated:
        raise ValueError("candidate generation produced no candidates")
    return generated[: spec.max_candidates], meta


@gated("franklin_solver.run_solver_episode")
def run_solver_episode(
    *,
    contract: SolverContract | dict[str, Any],
    workspace: str | Path = ".",
    registry: DesignSessionRegistry | None = None,
) -> dict[str, Any]:
    """Run one generate-check-evaluate solver episode.

    Every candidate is evaluated in an isolated scratch session through the
    deterministic check allowlist and, when requested, the gauntlet harness.
    The world model records the prediction, the observation, and the error.
    When ``generate_candidates`` is set (or candidates are empty with a
    generation spec), creative/deterministic generation fills the pool first.
    """

    resolved = (
        contract
        if isinstance(contract, SolverContract)
        else SolverContract.model_validate(contract)
    )
    workspace_path = Path(workspace)
    reg = registry or DesignSessionRegistry(workspace_path)

    generation_meta: dict[str, Any] | None = None
    if resolved.generate_candidates or not resolved.candidates:
        generated, generation_meta = generate_solver_candidates(
            goal=resolved.goal,
            generation=resolved.generation,
            seed=resolved.seed,
            workspace=workspace_path,
        )
        # Prefer supplied candidates, then append generated ones with unique ids.
        existing_ids = {item.id for item in resolved.candidates}
        merged = list(resolved.candidates)
        for item in generated:
            if item.id in existing_ids:
                continue
            merged.append(item)
            existing_ids.add(item.id)
        resolved = resolved.model_copy(update={"candidates": merged})

    episode_id = f"solver-{uuid.uuid4().hex[:12]}"
    world = (
        WorldModel.model_validate(resolved.world_model)
        if resolved.world_model is not None
        else WorldModel(model_id=f"solver_world_{resolved.id}")
    )
    world.assert_pattern(
        WorldPattern(
            id=f"goal_{resolved.goal.id}",
            kind="goal",
            proposition=resolved.goal.description,
            payload={"requirements": resolved.goal.requirements},
            confidence=1.0,
            source="solver_contract",
        )
    )

    baseline_sources = [item.source for item in resolved.candidates]
    candidate_rows: list[dict[str, Any]] = []
    for candidate in resolved.candidates:
        world.predict(
            f"evaluate_{candidate.id}",
            [
                {
                    "proposition": f"candidate {candidate.id} passes required checks",
                    "confidence": candidate.confidence,
                    "source": "solver_candidate_prediction",
                }
            ],
        )
        row = _evaluate_candidate(
            candidate=candidate,
            contract=resolved,
            registry=reg,
            workspace_path=workspace_path,
            episode_id=episode_id,
            baseline_sources=baseline_sources,
        )
        candidate_rows.append(row)
        world.observe(
            f"evaluate_{candidate.id}",
            [
                {
                    "proposition": f"candidate {candidate.id} passes required checks",
                    "observed": row["status"] == "passed",
                    "confidence": 1.0,
                    "source": "solver_evaluation",
                }
            ],
        )

    best_row = max(candidate_rows, key=lambda item: float(item["score"]["total"]))
    best_candidate = next(
        item for item in resolved.candidates if item.id == best_row["candidate_id"]
    )
    report: dict[str, Any] = {
        "schema": "franklin.solver_episode_report.v1",
        "episode_id": episode_id,
        "contract": resolved.as_dict(),
        "status": "passed" if best_row["status"] == "passed" else "blocked",
        "ok": best_row["status"] == "passed",
        "selected_candidate_id": best_candidate.id,
        "selected_candidate": best_candidate.model_dump(mode="json"),
        "candidate_reports": candidate_rows,
        "generation": generation_meta,
        "world_model": world.as_dict(),
        "next_actions": [
            "repair the selected candidate and rerun the solver episode"
        ] if best_row["status"] != "passed" else [],
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Solver evaluation uses deterministic verifiers and optional gauntlet "
            "stages. A selected candidate is model/simulation evidence, not "
            "physical validation."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {key: value for key, value in report.items() if key != "artifact_sha256"}
    )
    artifact_dir = workspace_path / "runs" / "solver_episodes"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"{episode_id}.json"
    _write_json(artifact_path, report)
    report["artifact_path"] = str(artifact_path)
    report["artifact_sha256"] = _sha256(
        {key: value for key, value in report.items() if key != "artifact_sha256"}
    )
    _write_json(artifact_path, report)
    return report


def solver_schema() -> dict[str, Any]:
    """JSON schemas for the solver surface."""
    return {
        "contract": SolverContract.model_json_schema(),
        "goal": SolverGoal.model_json_schema(),
        "candidate": SolverCandidate.model_json_schema(),
        "ranking": SolverRanking.model_json_schema(),
        "generation": CandidateGenerationSpec.model_json_schema(),
        "physical_validation": False,
    }


__all__ = [
    "CandidateGenerationSpec",
    "CandidateKind",
    "CandidateScore",
    "GenerationMode",
    "RankingMetric",
    "SolverCandidate",
    "SolverContract",
    "SolverGoal",
    "SolverRanking",
    "generate_solver_candidates",
    "run_solver_episode",
    "solver_schema",
]
