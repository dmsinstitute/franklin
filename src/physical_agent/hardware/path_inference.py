"""Path inference: solution = a path from current world state to a future state.

Combines:
* hyperbolic univocal semantics (hierarchical distance)
* heteroclinic field dynamics (sequential activation)
* liquid CfC scoring (efficient next-step ranking)
* creativity as long-distance (per-step) world-model edges
* constraint operators that shrink search cost

The path solver *proposes* one current→future trajectory. It is not the
agent's reachable future cone (see ``rewrite_space.future_state_space``).
Deterministic verifiers and PhysIDE still decide. ``physical_validation``
stays false.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
import uuid
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .constraint_simplify import (
    ConstrainedProblem,
    apply_constraints,
    propose_simplifying_constraints,
)
from .hyperbolic_semantics import (
    HyperbolicSemanticSpace,
    tree_from_world_patterns,
)
from .neural_field import ActivationField, FieldEdge, FieldNode
from .world_model import WorldModel, WorldPattern


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str).encode(
            "utf-8"
        )
    ).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


EdgeKind = Literal["local", "heteroclinic", "creative_long_range", "constraint"]


class WorldEdge(BaseModel):
    """One directed transition in the world-model solution graph."""

    model_config = ConfigDict(extra="forbid")

    id: str
    source: str
    target: str
    kind: EdgeKind = "local"
    cost: float = Field(default=1.0, ge=0.0)
    hyperbolic_distance: float = Field(default=0.0, ge=0.0)
    utility: float = Field(default=0.0)
    transformation: dict[str, Any] = Field(default_factory=dict)
    note: str = ""

    @model_validator(mode="after")
    def _validate(self) -> WorldEdge:
        if not self.id.strip() or not self.source.strip() or not self.target.strip():
            raise ValueError("world edge needs id, source, target")
        return self


class SolutionPath(BaseModel):
    """A proposed path: current state → … → future (goal) state."""

    model_config = ConfigDict(extra="forbid")

    path_id: str
    node_ids: list[str] = Field(default_factory=list)
    edge_ids: list[str] = Field(default_factory=list)
    total_cost: float = 0.0
    total_hyperbolic_length: float = 0.0
    creative_jumps: int = 0
    liquid_score: float = 0.0
    predicted_future: list[dict[str, Any]] = Field(default_factory=list)
    constraints_used: list[str] = Field(default_factory=list)
    fidelity: str = "estimated"
    physical_validation: bool = False

    @model_validator(mode="after")
    def _validate(self) -> SolutionPath:
        if self.physical_validation:
            raise ValueError("solution paths cannot claim physical_validation=True")
        return self


class PathInferenceReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.path_inference.v1"
    episode_id: str
    goal: dict[str, Any] = Field(default_factory=dict)
    start_node: str = ""
    goal_node: str = ""
    constrained_problem: dict[str, Any] = Field(default_factory=dict)
    edges: list[WorldEdge] = Field(default_factory=list)
    paths: list[SolutionPath] = Field(default_factory=list)
    selected_path: SolutionPath | None = None
    semantic_space_id: str = ""
    field_id: str = ""
    liquid_units: int = 0
    fidelity: str = "estimated"
    physical_validation: bool = False
    note: str = (
        "Path inference proposes current→future trajectories. "
        "Verifiers and PhysIDE decide; not physical validation."
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["content_sha256"] = _sha256(
            {k: v for k, v in payload.items() if k != "content_sha256"}
        )
        return payload


class LiquidPathScorer:
    """Compact CfC used as an efficient next-step / path scorer (not a plant controller)."""

    def __init__(self, *, input_size: int = 16, hidden_units: int = 16, seed: int = 0) -> None:
        from .control_policies import CfCPolicy

        self.policy = CfCPolicy(
            input_size=input_size,
            hidden_units=hidden_units,
            action_size=1,
            seed=seed,
        )
        self.input_size = input_size
        self.hidden_units = hidden_units

    @gated("physical_agent.hardware.path_inference.LiquidPathScorer.score_transition")
    def score_transition(
        self,
        *,
        current_embed: np.ndarray,
        goal_embed: np.ndarray,
        edge_features: np.ndarray,
        state: Any | None = None,
        dt: float = 0.05,
    ) -> tuple[float, Any]:
        from .control_interface import ControllerState

        # CfCPolicy.step concatenates observation+target to length input_size.
        target_dim = 2
        obs_dim = max(1, self.input_size - target_dim)
        parts = [
            np.asarray(current_embed, dtype=float).ravel(),
            np.asarray(edge_features, dtype=float).ravel(),
        ]
        raw = np.concatenate(parts) if parts else np.zeros(1)
        obs = np.zeros(obs_dim, dtype=float)
        obs[: min(obs_dim, raw.size)] = raw[:obs_dim]
        target = np.zeros(target_dim, dtype=float)
        g = np.asarray(goal_embed, dtype=float).ravel()
        target[: min(target_dim, g.size)] = g[:target_dim]
        ctrl_state = state if state is not None else self.policy.reset()
        if not isinstance(ctrl_state, ControllerState):
            ctrl_state = self.policy.reset()
        out = self.policy.step(obs, target, ctrl_state, dt)
        score = float(out.raw_action.ravel()[0])
        return float(0.5 + 0.5 * math.tanh(score)), out.controller_state


def _pattern_node_id(pattern: WorldPattern | dict[str, Any]) -> str:
    if isinstance(pattern, WorldPattern):
        return pattern.id
    return str(pattern.get("id") or _sha256(pattern)[:10])


@gated("path_inference.build_world_graph")
def build_world_graph(
    world: WorldModel,
    goal: dict[str, Any],
    *,
    space: HyperbolicSemanticSpace,
    creative_edges: list[dict[str, Any]] | None = None,
    max_local_degree: int = 4,
) -> tuple[list[WorldEdge], str, str]:
    """Build local + creative long-range edges over world patterns + goal."""
    patterns = list(world.patterns) + list(world.goals)
    if not patterns:
        # Seed a start node from the goal alone.
        start = WorldPattern(
            id="start_state",
            kind="state",
            proposition="current world state",
            source="path_inference",
        )
        world.assert_pattern(start)
        patterns = [start]

    tree = tree_from_world_patterns(
        [p.model_dump(mode="json") for p in patterns],
        tree_id=f"tree_{world.model_id}",
    )
    space.embed_tree(tree)

    goal_id = f"goal_{goal.get('id') or 'target'}"
    goal_text = str(goal.get("description") or goal.get("id") or "goal")
    space.embed_text(goal_id, goal_text, depth=0.9)
    # Ensure goal exists as a pattern node for path endpoints.
    if not any(p.id == goal_id for p in patterns):
        try:
            world.assert_pattern(
                WorldPattern(
                    id=goal_id,
                    kind="goal",
                    proposition=goal_text,
                    payload=dict(goal),
                    source="path_inference",
                )
            )
        except ValueError:
            pass

    node_ids = [p.id for p in patterns]
    if goal_id not in node_ids:
        node_ids.append(goal_id)

    edges: list[WorldEdge] = []
    # Local edges: hyperbolic nearest neighbors within the univocal tree kinds.
    for nid in node_ids:
        if nid == goal_id:
            continue
        neighbors = space.nearest(nid, k=max_local_degree, exclude={nid})
        for rank, neigh in enumerate(neighbors):
            tid = str(neigh["id"])
            if tid not in node_ids and tid != goal_id:
                continue
            dist = float(neigh["distance"])
            edges.append(
                WorldEdge(
                    id=f"local_{nid}_{tid}",
                    source=nid,
                    target=tid,
                    kind="local",
                    cost=0.5 + 0.25 * rank + 0.1 * dist,
                    hyperbolic_distance=dist,
                    utility=1.0 / (1.0 + dist),
                    transformation={"op": "local_transition", "from": nid, "to": tid},
                    note="hyperbolic nearest-neighbor step",
                )
            )
        # Always allow a direct step toward the goal (local planning residual).
        gdist = space.distance(nid, goal_id) or 1.0
        edges.append(
            WorldEdge(
                id=f"to_goal_{nid}",
                source=nid,
                target=goal_id,
                kind="local",
                cost=0.75 + 0.2 * float(gdist),
                hyperbolic_distance=float(gdist),
                utility=1.0 / (1.0 + float(gdist)),
                transformation={"op": "approach_goal", "from": nid},
                note="direct approach to goal embedding",
            )
        )

    # Creativity as long-distance per-step edges.
    for index, creative in enumerate(creative_edges or []):
        src = str(creative.get("source") or creative.get("from") or node_ids[0])
        tgt = str(creative.get("target") or creative.get("to") or goal_id)
        if src not in node_ids:
            src = node_ids[0]
        if tgt not in node_ids and tgt != goal_id:
            tgt = goal_id
        dist = float(creative.get("hyperbolic_distance") or space.distance(src, tgt) or 2.5)
        utility = float(creative.get("utility") or 0.6)
        edges.append(
            WorldEdge(
                id=str(creative.get("id") or f"creative_{index}"),
                source=src,
                target=tgt,
                kind="creative_long_range",
                cost=float(creative.get("cost") or max(0.2, 1.5 / (1.0 + utility))),
                hyperbolic_distance=dist,
                utility=utility,
                transformation={
                    "op": "creative_jump",
                    "mechanism": creative.get("transfer_mechanism") or creative.get("mechanism"),
                    "hypothesis": creative.get("hypothesis") or creative,
                },
                note="creative long-distance (per-step) world-model edge",
            )
        )

    start_node = node_ids[0]
    # Prefer an explicit state/observation as start when present.
    for pattern in patterns:
        if pattern.kind in {"state", "observation", "entity"}:
            start_node = pattern.id
            break
    return edges, start_node, goal_id


def _heteroclinic_edges(field: ActivationField, node_ids: list[str]) -> list[WorldEdge]:
    edges: list[WorldEdge] = []
    known = set(node_ids)
    for edge in field.edges:
        if edge.source not in known or edge.target not in known:
            continue
        edges.append(
            WorldEdge(
                id=f"het_{edge.source}_{edge.target}",
                source=edge.source,
                target=edge.target,
                kind="heteroclinic",
                cost=max(0.1, 1.0 - 0.1 * float(edge.strength)),
                hyperbolic_distance=0.0,
                utility=float(edge.strength),
                transformation={"op": "heteroclinic_transition", "strength": edge.strength},
                note="heteroclinic network dynamics edge",
            )
        )
    return edges


def _field_from_world(world: WorldModel, goal_id: str) -> ActivationField:
    nodes = [
        FieldNode(id=p.id, label=p.proposition[:80], kind=p.kind, evidence=p.source)
        for p in world.patterns + world.goals
    ]
    if not any(n.id == goal_id for n in nodes):
        nodes.append(FieldNode(id=goal_id, label=goal_id, kind="goal"))
    edges: list[FieldEdge] = []
    # Chain by kind affinity for a weak default heteroclinic skeleton.
    by_kind: dict[str, list[str]] = {}
    for node in nodes:
        by_kind.setdefault(node.kind, []).append(node.id)
    kinds = list(by_kind.keys())
    for i, kind in enumerate(kinds[:-1]):
        for src in by_kind[kind][:3]:
            for tgt in by_kind[kinds[i + 1]][:3]:
                edges.append(FieldEdge(source=src, target=tgt, strength=0.55))
    # Bias toward goal.
    for node in nodes:
        if node.id != goal_id:
            edges.append(FieldEdge(source=node.id, target=goal_id, strength=0.35))
    return ActivationField(
        field_id=f"field_{world.model_id}",
        nodes=nodes,
        edges=edges,
    )


def creative_long_range_from_search(
    creative_report: dict[str, Any] | None,
    *,
    start_node: str,
    goal_node: str,
    max_edges: int = 3,
) -> list[dict[str, Any]]:
    """Project creative_search hypotheses into long-distance world edges."""
    if not creative_report:
        return []
    hyps = list(creative_report.get("hypotheses") or creative_report.get("candidates") or [])
    edges: list[dict[str, Any]] = []
    for index, hypo in enumerate(hyps[:max_edges]):
        score = hypo.get("score") if isinstance(hypo.get("score"), dict) else {}
        utility = float(score.get("utility") or hypo.get("utility") or 0.5)
        novelty = float(score.get("novelty") or hypo.get("novelty") or 0.5)
        edges.append(
            {
                "id": f"creative_{hypo.get('id') or index}",
                "source": start_node,
                "target": goal_node,
                "utility": utility,
                "cost": max(0.15, 1.2 - utility),
                "hyperbolic_distance": 1.0 + 2.0 * novelty,
                "transfer_mechanism": hypo.get("transfer_mechanism") or hypo.get("mechanism"),
                "hypothesis": hypo,
            }
        )
    return edges


@gated("physical_agent.hardware.path_inference.infer_solution_paths")
def infer_solution_paths(
    *,
    world: WorldModel | dict[str, Any],
    goal: dict[str, Any],
    creative_report: dict[str, Any] | None = None,
    max_paths: int = 3,
    max_depth: int = 6,
    seed: int = 0,
    apply_problem_constraints: bool = True,
    liquid_hidden: int = 16,
) -> PathInferenceReport:
    """Infer current→future solution paths with LNN + hyperbolic + heteroclinic + creativity."""
    typed_world = world if isinstance(world, WorldModel) else WorldModel.model_validate(world)
    episode_id = f"path_{uuid.uuid4().hex[:10]}"

    constrained: ConstrainedProblem | None = None
    branching = 8.0
    if apply_problem_constraints:
        ops = propose_simplifying_constraints(
            goal,
            current_state=typed_world.as_dict(),
            branching_estimate=branching,
        )
        constrained = apply_constraints(
            goal,
            ops,
            current_state={"patterns": [p.model_dump(mode="json") for p in typed_world.patterns]},
            branching_estimate=branching,
        )
        branching = constrained.estimated_branching

    space = HyperbolicSemanticSpace(space_id=f"space_{typed_world.model_id}", dim=8)
    creative_edges = creative_long_range_from_search(
        creative_report,
        start_node="__pending__",
        goal_node="__pending__",
    )
    edges, start_node, goal_node = build_world_graph(
        typed_world,
        goal,
        space=space,
        creative_edges=None,
        max_local_degree=max(2, int(min(4, branching))),
    )
    # Rebind creative edges now that start/goal are known.
    creative_edges = creative_long_range_from_search(
        creative_report, start_node=start_node, goal_node=goal_node
    )
    if creative_edges:
        more, _, _ = build_world_graph(
            typed_world,
            goal,
            space=space,
            creative_edges=creative_edges,
            max_local_degree=1,
        )
        # Keep only creative edges from the second build.
        edges.extend([e for e in more if e.kind == "creative_long_range"])

    field = _field_from_world(typed_world, goal_node)
    het = _heteroclinic_edges(field, [e.source for e in edges] + [e.target for e in edges] + [start_node, goal_node])
    edges.extend(het)

    # Optional constraint edges: freeze solved nodes (self-skips with tiny cost).
    if constrained is not None:
        for op in constrained.operators_applied:
            if op.kind == "freeze_solved_subproblem":
                for frozen in op.parameters.get("frozen") or []:
                    fid = _sha256(frozen)[:10]
                    edges.append(
                        WorldEdge(
                            id=f"constraint_{fid}",
                            source=start_node,
                            target=start_node,
                            kind="constraint",
                            cost=0.01,
                            utility=0.2,
                            transformation={"op": "freeze", "statement": frozen},
                            note=op.statement,
                        )
                    )

    scorer = LiquidPathScorer(input_size=16, hidden_units=liquid_hidden, seed=seed)
    adj: dict[str, list[WorldEdge]] = {}
    for edge in edges:
        adj.setdefault(edge.source, []).append(edge)

    goal_embed = np.asarray(space.embeddings.get(goal_node) or [0.0] * space.dim, dtype=float)

    def expand(path_nodes: list[str], path_edges: list[WorldEdge], state: Any) -> list[tuple[list[str], list[WorldEdge], float, float, Any]]:
        current = path_nodes[-1]
        if current == goal_node:
            return [(path_nodes, path_edges, 0.0, 0.0, state)]
        options = adj.get(current, [])
        # Cap fan-out using constrained branching.
        options = sorted(options, key=lambda e: (-e.utility, e.cost))[: max(1, int(min(5, branching)))]
        current_embed = np.asarray(space.embeddings.get(current) or [0.0] * space.dim, dtype=float)
        expanded: list[tuple[list[str], list[WorldEdge], float, float, Any]] = []
        liquid_state = state
        for edge in options:
            if edge.target in path_nodes and edge.kind != "constraint":
                continue
            feat = np.array(
                [
                    edge.cost,
                    edge.hyperbolic_distance,
                    edge.utility,
                    1.0 if edge.kind == "creative_long_range" else 0.0,
                    1.0 if edge.kind == "heteroclinic" else 0.0,
                    1.0 if edge.kind == "local" else 0.0,
                ],
                dtype=float,
            )
            liquid_score, liquid_state = scorer.score_transition(
                current_embed=current_embed,
                goal_embed=goal_embed,
                edge_features=feat,
                state=liquid_state,
            )
            # Combined step score: prefer high liquid+utility, low cost+distance.
            step_score = (
                0.45 * liquid_score
                + 0.35 * edge.utility
                - 0.15 * edge.cost
                - 0.05 * edge.hyperbolic_distance
            )
            expanded.append(
                (
                    path_nodes + [edge.target],
                    path_edges + [edge],
                    -step_score,  # lower is better for beam
                    liquid_score,
                    liquid_state,
                )
            )
        return expanded

    # Beam search for efficient multi-path inference.
    beam: list[tuple[list[str], list[WorldEdge], float, float, Any]] = [
        ([start_node], [], 0.0, 0.0, scorer.policy.reset())
    ]
    completed: list[tuple[list[str], list[WorldEdge], float, float]] = []
    beam_width = max(2, int(min(6, branching + 1)))
    for _depth in range(max_depth):
        nxt: list[tuple[list[str], list[WorldEdge], float, float, Any]] = []
        for nodes, pedges, score, liq, state in beam:
            if nodes[-1] == goal_node:
                completed.append((nodes, pedges, score, liq))
                continue
            for cand in expand(nodes, pedges, state):
                # Accumulate score.
                nodes2, edges2, step_pen, liq2, st2 = cand
                nxt.append((nodes2, edges2, score + step_pen, liq2, st2))
        if not nxt:
            break
        nxt.sort(key=lambda row: row[2])
        beam = nxt[:beam_width]
        for nodes, pedges, score, liq, _st in beam:
            if nodes[-1] == goal_node:
                completed.append((nodes, pedges, score, liq))

    # Include best incomplete beams as partial paths.
    for nodes, pedges, score, liq, _st in beam:
        if nodes[-1] != goal_node:
            completed.append((nodes, pedges, score + 0.5, liq))

    # Deduplicate by node sequence.
    seen: set[str] = set()
    paths: list[SolutionPath] = []
    for nodes, pedges, score, liq in sorted(completed, key=lambda r: r[2]):
        key = "→".join(nodes)
        if key in seen:
            continue
        seen.add(key)
        creative_jumps = sum(1 for e in pedges if e.kind == "creative_long_range")
        hyp_len = float(sum(e.hyperbolic_distance for e in pedges))
        predicted = [
            {
                "proposition": f"state becomes {nid}",
                "confidence": 0.6,
                "source": "path_inference",
            }
            for nid in nodes[1:]
        ]
        paths.append(
            SolutionPath(
                path_id=f"path_{_sha256(key)[:10]}",
                node_ids=nodes,
                edge_ids=[e.id for e in pedges],
                total_cost=round(float(sum(e.cost for e in pedges)), 6),
                total_hyperbolic_length=round(hyp_len, 6),
                creative_jumps=creative_jumps,
                liquid_score=round(float(liq), 6),
                predicted_future=predicted,
                constraints_used=[op.id for op in (constrained.operators_applied if constrained else [])],
            )
        )
        if len(paths) >= max_paths:
            break

    selected = paths[0] if paths else None
    # Record prediction on the world model when a path is selected.
    if selected is not None and selected.predicted_future:
        typed_world.predict(f"path_{selected.path_id}", selected.predicted_future)

    report = PathInferenceReport(
        episode_id=episode_id,
        goal=dict(goal),
        start_node=start_node,
        goal_node=goal_node,
        constrained_problem=constrained.as_dict() if constrained else {},
        edges=edges,
        paths=paths,
        selected_path=selected,
        semantic_space_id=space.space_id,
        field_id=field.field_id,
        liquid_units=liquid_hidden,
    )
    return report


@gated("physical_agent.hardware.path_inference.persist_path_report")
def persist_path_report(report: PathInferenceReport, workspace: str | Path = ".") -> Path:
    root = Path(workspace) / "runs" / "path_inference"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{report.episode_id}.json"
    _write_json(path, report.as_dict())
    return path


def path_inference_schema() -> dict[str, Any]:
    return {
        "edge": WorldEdge.model_json_schema(),
        "path": SolutionPath.model_json_schema(),
        "report": PathInferenceReport.model_json_schema(),
        "physical_validation": False,
    }


__all__ = [
    "EdgeKind",
    "LiquidPathScorer",
    "PathInferenceReport",
    "SolutionPath",
    "WorldEdge",
    "build_world_graph",
    "creative_long_range_from_search",
    "infer_solution_paths",
    "path_inference_schema",
    "persist_path_report",
]
