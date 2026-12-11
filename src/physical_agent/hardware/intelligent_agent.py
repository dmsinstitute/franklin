"""Intelligent agent orchestration: path inference + creativity + constraints + LNN.

One entry point that:
1. Reads / updates the world model
2. Proposes simplifying constraints
3. Optionally pulls creative long-distance edges
4. Runs heteroclinic + hyperbolic + liquid path inference (current→future)
5. Emits solver-ready candidates from the selected path

Still verifier-protected: proposals only; ``physical_validation`` stays false.
"""

from __future__ import annotations

from ..harness_gate import gated

import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .constraint_simplify import propose_simplifying_constraints
from .path_inference import (
    PathInferenceReport,
    infer_solution_paths,
    persist_path_report,
)
from .world_model import WorldModel, WorldPattern


class IntelligentAgentReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.intelligent_agent.v1"
    agent_id: str = ""
    goal: dict[str, Any] = Field(default_factory=dict)
    path_report: dict[str, Any] = Field(default_factory=dict)
    candidates: list[dict[str, Any]] = Field(default_factory=list)
    simplifying_constraints: list[dict[str, Any]] = Field(default_factory=list)
    creative_used: bool = False
    world: dict[str, Any] = Field(default_factory=dict)
    fidelity: str = "estimated"
    physical_validation: bool = False
    note: str = (
        "Intelligent agent proposes a current→future path using liquid scoring, "
        "hyperbolic univocal semantics, heteroclinic dynamics, and creative "
        "long-range edges. Deterministic verifiers decide."
    )


def _candidates_from_path(path_report: PathInferenceReport) -> list[dict[str, Any]]:
    selected = path_report.selected_path
    if selected is None:
        return []
    edge_by_id = {e.id: e for e in path_report.edges}
    steps = []
    for eid in selected.edge_ids:
        edge = edge_by_id.get(eid)
        if edge is None:
            continue
        steps.append(
            {
                "edge_id": edge.id,
                "kind": edge.kind,
                "from": edge.source,
                "to": edge.target,
                "transformation": edge.transformation,
            }
        )
    return [
        {
            "id": f"path_cand_{selected.path_id}",
            "kind": "hypothesis",
            "transformation": {
                "op": "follow_solution_path",
                "path_id": selected.path_id,
                "nodes": list(selected.node_ids),
                "steps": steps,
            },
            "source": {
                "path_id": selected.path_id,
                "creative_jumps": selected.creative_jumps,
                "liquid_score": selected.liquid_score,
                "hyperbolic_length": selected.total_hyperbolic_length,
                "generation": "intelligent_path_inference",
            },
            "predicted": list(selected.predicted_future),
            "cost": selected.total_cost,
            "confidence": min(0.85, 0.4 + 0.4 * selected.liquid_score),
            "novelty": min(1.0, 0.2 + 0.25 * selected.creative_jumps),
        }
    ]


@gated("intelligent_agent.run_intelligent_agent")
def run_intelligent_agent(
    *,
    goal: dict[str, Any],
    world_model: WorldModel | dict[str, Any] | None = None,
    creative_report: dict[str, Any] | None = None,
    run_creative_search: bool = False,
    workspace: str | Path = ".",
    seed: int = 0,
    persist: bool = True,
) -> dict[str, Any]:
    """Run one intelligent-agent episode: constrain → create → path-infer → candidates."""
    world = (
        WorldModel(model_id=f"agent_{uuid.uuid4().hex[:8]}")
        if world_model is None
        else (world_model if isinstance(world_model, WorldModel) else WorldModel.model_validate(world_model))
    )
    if not world.patterns and not world.goals:
        world.assert_pattern(
            WorldPattern(
                id="current_state",
                kind="state",
                proposition="current engineering state before solving",
                source="intelligent_agent",
            )
        )

    creative = creative_report
    creative_used = creative is not None
    if run_creative_search and creative is None:
        try:
            from physical_agent.creative_connections import CreativeProblem, creative_search

            problem = CreativeProblem.model_validate(
                {
                    "id": f"agent_{goal.get('id') or 'goal'}",
                    "goal": str(goal.get("description") or goal.get("id") or "solve"),
                    "requirements": [
                        {
                            "id": f"r{i}",
                            "statement": str(item.get("statement") or item.get("kind") or item),
                        }
                        for i, item in enumerate(goal.get("requirements") or [])
                    ]
                    or [{"id": "r0", "statement": str(goal.get("description") or "solve")}],
                    "target_domains": ["mechanical", "robotics", "materials", "biology"],
                }
            )
            creative = creative_search(problem, workspace=str(workspace))
            creative_used = True
        except Exception as exc:
            creative = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "hypotheses": []}

    ops = propose_simplifying_constraints(goal, current_state=world.as_dict())
    path_report = infer_solution_paths(
        world=world,
        goal=goal,
        creative_report=creative,
        seed=seed,
        apply_problem_constraints=True,
    )
    artifact = None
    if persist:
        artifact = str(persist_path_report(path_report, workspace=workspace))

    candidates = _candidates_from_path(path_report)
    report = IntelligentAgentReport(
        agent_id=f"agent_{uuid.uuid4().hex[:8]}",
        goal=dict(goal),
        path_report=path_report.as_dict(),
        candidates=candidates,
        simplifying_constraints=[op.model_dump(mode="json") for op in ops],
        creative_used=creative_used,
        world=world.as_dict(),
    )
    payload = report.model_dump(mode="json")
    payload["schema"] = payload.pop("schema_id")
    payload["path_artifact"] = artifact
    payload["physical_validation"] = False
    return payload


def intelligent_agent_schema() -> dict[str, Any]:
    from .constraint_simplify import constraint_schema
    from .hyperbolic_semantics import semantic_schema
    from .path_inference import path_inference_schema

    return {
        "agent_report": IntelligentAgentReport.model_json_schema(),
        "path_inference": path_inference_schema(),
        "semantics": semantic_schema(),
        "constraints": constraint_schema(),
        "physical_validation": False,
    }


__all__ = [
    "IntelligentAgentReport",
    "intelligent_agent_schema",
    "run_intelligent_agent",
]
