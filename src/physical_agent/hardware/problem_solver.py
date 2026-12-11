"""Goal-directed graph working memory (Problem Solver MVP 0).

The LLM does not hold authoritative state. A working graph does. Reasoning,
planning, and acting share one loop:

    Current State → Candidate States → Constraints / Prediction
        → Selection → New State → Goal

This is the smallest system that can test that hypothesis: hashed types,
explicit goals, delta candidate states, constraint pruning with reasons,
beam / best-first search, provenance, and a machine-readable trace.

It is not a knowledge graph, not Neo4j, not RL, not a Studio debugger, and
not physical_validation. FEL is the eventual semantic layer; MVP nodes may
*reference* world-model / FEL ids rather than copying them. Hypothetical
candidate facts never silently become persistent world-model facts.

Rewrite space (``rewrite_space.py``) is a different product: information
geometry on finite graphs. This module is goal-directed search over
possible states.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import heapq
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .world_model import WorldModel, WorldPattern

NodeKind = Literal[
    "entity",
    "property",
    "relation",
    "observation",
    "variable",
    "goal",
    "constraint",
    "action",
    "hypothesis",
    "derived",
]

TruthStatus = Literal[
    "known",
    "believed",
    "assumed",
    "hypothetical",
    "predicted",
    "goal",
    "disproven",
    "unknown",
]

ConstraintStatus = Literal["VALID", "INVALID", "UNKNOWN", "PARTIALLY_VALID"]

TransformationKind = Literal[
    "physical_action",
    "logical_inference",
    "simulation",
    "observation",
    "measurement",
    "graph_rewrite",
    "hypothesis_generation",
    "information_retrieval",
    "computation",
    "assign",
]

SCHEMA_ID = "franklin.problem_solver.v1"
BALL_COLORS = ("Red", "Blue", "Green")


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


class SearchLimits(BaseModel):
    """Working-memory capacity as an experimental variable."""

    model_config = ConfigDict(extra="forbid")

    max_active_nodes: int = 64
    max_active_edges: int = 128
    max_candidate_states: int = 16
    max_search_depth: int = 6
    max_branching_factor: int = 8
    max_focus_tokens: int = 512


class Provenance(BaseModel):
    """Why Franklin believes this. Reconstruct the path from here."""

    model_config = ConfigDict(extra="forbid")

    source: str = "problem_solver"
    parent_state_id: str = ""
    transformation_id: str = ""
    tool: str = "problem_solver"
    assumptions: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    verification: str = "unverified"
    timestamp_utc: str = ""


class WorkingNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: NodeKind
    label: str
    payload: dict[str, Any] = Field(default_factory=dict)
    truth: TruthStatus = "unknown"
    #: Reference into persistent world-model / FEL knowledge; do not copy it.
    world_ref: str = ""
    provenance: Provenance = Field(default_factory=Provenance)
    active: bool = True


class WorkingEdge(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str
    target: str
    relation: str
    payload: dict[str, Any] = Field(default_factory=dict)


class WorkingGraph(BaseModel):
    """Problem-relevant graph. Authoritative for the episode; not the LLM."""

    model_config = ConfigDict(extra="forbid")

    nodes: list[WorkingNode] = Field(default_factory=list)
    edges: list[WorkingEdge] = Field(default_factory=list)
    focus_ids: list[str] = Field(default_factory=list)

    def node(self, node_id: str) -> WorkingNode:
        for item in self.nodes:
            if item.id == node_id:
                return item
        raise KeyError(node_id)

    def content_sha256(self) -> str:
        return _sha256(self.model_dump(mode="json"))

    def active_nodes(self) -> list[WorkingNode]:
        return [item for item in self.nodes if item.active]


class Goal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    statement: str
    target: dict[str, Any] = Field(default_factory=dict)
    priority: float = 1.0
    hard: bool = True
    partial: bool = False
    parent_id: str = ""
    uncertainty_tolerance: float = 0.0
    termination: str = ""


class Transformation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: TransformationKind
    label: str
    payload: dict[str, Any] = Field(default_factory=dict)
    information_seeking: bool = False


class ConstraintResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    constraint_id: str
    status: ConstraintStatus
    detail: str = ""
    measured: dict[str, Any] = Field(default_factory=dict)
    required: dict[str, Any] = Field(default_factory=dict)
    residual: dict[str, Any] = Field(default_factory=dict)


class CandidateState(BaseModel):
    """A hypothesis about the world, stored as a delta on the shared base."""

    model_config = ConfigDict(extra="forbid")

    id: str
    parent_id: str = ""
    base_graph_sha256: str = ""
    delta: dict[str, Any] = Field(default_factory=dict)
    assumptions: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    constraints: list[ConstraintResult] = Field(default_factory=list)
    transformation: Transformation | None = None
    truth: TruthStatus = "hypothetical"
    score: float = 0.0
    depth: int = 0
    status: ConstraintStatus = "UNKNOWN"
    prune_reason: str = ""

    @model_validator(mode="after")
    def _hypothetical_stays_hypothetical(self) -> CandidateState:
        if self.truth == "known":
            raise ValueError(
                "candidate states cannot be truth=known; that would smuggle "
                "a hypothesis into the persistent world model"
            )
        return self


class TraceEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str
    state_id: str = ""
    transformation_id: str = ""
    detail: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class ReasoningTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal_id: str = ""
    events: list[TraceEvent] = Field(default_factory=list)
    content_sha256: str = ""

    def add(self, kind: str, **kwargs: Any) -> None:
        self.events.append(TraceEvent(kind=kind, **kwargs))

    def seal(self) -> None:
        payload = self.model_dump(mode="json")
        payload.pop("content_sha256", None)
        self.content_sha256 = _sha256(payload)


class ProblemSolverReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    fixture: str = ""
    goal: Goal | None = None
    working_graph: WorkingGraph = Field(default_factory=WorkingGraph)
    candidates: list[CandidateState] = Field(default_factory=list)
    pruned: list[CandidateState] = Field(default_factory=list)
    selected_id: str = ""
    trace: ReasoningTrace = Field(default_factory=ReasoningTrace)
    focus_context: str = ""
    world: dict[str, Any] = Field(default_factory=dict)
    limits: SearchLimits = Field(default_factory=SearchLimits)
    truncated: bool = False
    goal_reached: bool = False
    fidelity: str = "estimated"
    physical_validation: bool = False
    note: str = (
        "MVP 0: graph working memory, candidate deltas, constraint pruning, "
        "beam search. LLM is a candidate generator, not the loop. Hypothetical "
        "states never become world-model facts. Not physical_validation."
    )

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def problem_solver_schema() -> dict[str, Any]:
    return {
        "schema_id": SCHEMA_ID,
        "core_loop": (
            "current_state → candidate_states → constraints/prediction → "
            "selection → new_state → goal"
        ),
        "authoritative_state": "working_graph",
        "llm_role": "candidate_generator_not_the_loop",
        "truth_statuses": [
            "known",
            "believed",
            "assumed",
            "hypothetical",
            "predicted",
            "goal",
            "disproven",
            "unknown",
        ],
        "constraint_statuses": [
            "VALID",
            "INVALID",
            "UNKNOWN",
            "PARTIALLY_VALID",
        ],
        "working_graph": WorkingGraph.model_json_schema(),
        "candidate_state": CandidateState.model_json_schema(),
        "goal": Goal.model_json_schema(),
        "transformation": Transformation.model_json_schema(),
        "limits": SearchLimits.model_json_schema(),
        "trace": ReasoningTrace.model_json_schema(),
        "fixtures": ["ball-color"],
        "missing": [
            "learned_search_policy",
            "studio_debugger_ui",
            "fel_native_state",
            "embedding_retrieval",
            "physical_validation",
        ],
        "physical_validation": False,
        "note": (
            "Does not replace rewrite_space or world_model. Geometry is a "
            "constraint backend (geometry_judge), not a second architecture."
        ),
    }


def retrieve_relevant(goal: Goal, graph: WorkingGraph, *, limits: SearchLimits) -> list[str]:
    """Keyword + graph-neighbour retrieval. Not embedding similarity."""

    tokens = {
        part.lower()
        for part in (goal.statement + " " + " ".join(map(str, goal.target.values()))).replace(
            ".", " "
        ).split()
        if len(part) > 2
    }
    scored: list[tuple[float, str]] = []
    neighbours = {edge.source: [] for edge in graph.edges}
    for edge in graph.edges:
        neighbours.setdefault(edge.source, []).append(edge.target)
        neighbours.setdefault(edge.target, []).append(edge.source)
    for node in graph.nodes:
        blob = f"{node.id} {node.label} {node.kind}".lower()
        hits = sum(1 for token in tokens if token in blob)
        degree = len(neighbours.get(node.id, []))
        score = float(hits) * 2.0 + 0.1 * degree
        if node.kind in {"goal", "constraint", "variable"}:
            score += 1.0
        if score > 0:
            scored.append((score, node.id))
    scored.sort(reverse=True)
    chosen = [node_id for _, node_id in scored[: limits.max_active_nodes]]
    graph.focus_ids = chosen
    return chosen


def expand_working_set(graph: WorkingGraph, node_ids: list[str], *, limits: SearchLimits) -> None:
    allowed = set(node_ids[: limits.max_active_nodes])
    for node in graph.nodes:
        node.active = node.id in allowed or node.kind in {"goal", "constraint"}
    extra = 0
    for edge in graph.edges:
        if extra >= limits.max_active_edges:
            break
        if edge.source in allowed:
            for node in graph.nodes:
                if node.id == edge.target:
                    node.active = True
                    extra += 1


def compress_working_set(graph: WorkingGraph, *, limits: SearchLimits) -> None:
    active = graph.active_nodes()
    if len(active) <= limits.max_active_nodes:
        return
    keep = {item.id for item in active if item.kind in {"goal", "constraint"}}
    for node in active:
        if len(keep) >= limits.max_active_nodes:
            break
        keep.add(node.id)
    for node in graph.nodes:
        node.active = node.id in keep


def focus_context(graph: WorkingGraph, *, limits: SearchLimits) -> str:
    rows = []
    for node in graph.active_nodes():
        rows.append(
            f"{node.kind}:{node.id} truth={node.truth} {node.label}"
        )
    text = "\n".join(rows)
    if len(text) > limits.max_focus_tokens:
        text = text[: limits.max_focus_tokens]
    return text


def explain(node_or_state: WorkingNode | CandidateState) -> dict[str, Any]:
    if isinstance(node_or_state, CandidateState):
        return {
            "id": node_or_state.id,
            "truth": node_or_state.truth,
            "delta": node_or_state.delta,
            "status": node_or_state.status,
            "prune_reason": node_or_state.prune_reason,
            "parent_state": node_or_state.parent_id,
            "transformation": (
                node_or_state.transformation.model_dump(mode="json")
                if node_or_state.transformation
                else None
            ),
            "constraints": [item.model_dump(mode="json") for item in node_or_state.constraints],
            "note": "hypothetical candidate; not a world-model fact",
        }
    return {
        "id": node_or_state.id,
        "kind": node_or_state.kind,
        "truth": node_or_state.truth,
        "label": node_or_state.label,
        "world_ref": node_or_state.world_ref,
        "provenance": node_or_state.provenance.model_dump(mode="json"),
    }


def _ball_color_graph() -> tuple[WorkingGraph, Goal]:
    nodes = [
        WorkingNode(
            id="ball",
            kind="entity",
            label="Ball",
            truth="known",
            world_ref="world://ball-color/entity/ball",
            provenance=Provenance(source="fixture:ball-color", verification="declared"),
        ),
        WorkingNode(
            id="ball.color",
            kind="variable",
            label="Ball.color ∈ {Red, Blue, Green}",
            payload={"domain": list(BALL_COLORS)},
            truth="unknown",
            provenance=Provenance(source="fixture:ball-color", verification="declared"),
        ),
        WorkingNode(
            id="goal.determine_color",
            kind="goal",
            label="Determine(Ball.color)",
            truth="goal",
            provenance=Provenance(source="fixture:ball-color", verification="declared"),
        ),
        WorkingNode(
            id="constraint.domain",
            kind="constraint",
            label="Ball.color in {Red, Blue, Green}",
            payload={"domain": list(BALL_COLORS)},
            truth="known",
            provenance=Provenance(source="fixture:ball-color", verification="declared"),
        ),
        WorkingNode(
            id="constraint.red_empty",
            kind="constraint",
            label="if Red.empty then Ball.color ≠ Red",
            payload={"if": "Red.empty", "then_not": "Red"},
            truth="known",
            provenance=Provenance(source="fixture:ball-color", verification="declared"),
        ),
    ]
    edges = [
        WorkingEdge(source="ball", target="ball.color", relation="has_property"),
        WorkingEdge(source="goal.determine_color", target="ball.color", relation="about"),
        WorkingEdge(source="constraint.domain", target="ball.color", relation="constrains"),
        WorkingEdge(source="constraint.red_empty", target="ball.color", relation="constrains"),
    ]
    goal = Goal(
        id="goal.determine_color",
        statement="Determine(Ball.color)",
        target={"ball.color": "assigned"},
        termination="exactly one consistent colour remains, or inconsistent colours pruned",
    )
    return WorkingGraph(nodes=nodes, edges=edges), goal


def generate_candidates(
    state: CandidateState,
    goal: Goal,
    graph: WorkingGraph,
    *,
    limits: SearchLimits,
    fixture: str,
) -> list[Transformation]:
    """Deterministic generators. An LLM backend can replace this later."""

    del goal  # scoring uses the goal; generation is fixture-specific for MVP.
    out: list[Transformation] = []
    if fixture == "ball-color":
        color = state.delta.get("ball.color")
        observed = bool(state.delta.get("obs.Red.empty") or _graph_has_observation(graph, "Red.empty"))
        if color is None:
            for name in BALL_COLORS[: limits.max_branching_factor]:
                out.append(
                    Transformation(
                        id=f"assign-{name}-{state.id}",
                        kind="hypothesis_generation",
                        label=f"Ball.color → {name}",
                        payload={"assign": {"ball.color": name}},
                    )
                )
        elif not observed:
            out.append(
                Transformation(
                    id=f"observe-Red.empty-{state.id}",
                    kind="observation",
                    label="observe(Red.empty)",
                    payload={"observe": {"Red.empty": True}},
                    information_seeking=True,
                )
            )
    return out[: limits.max_branching_factor]


def _graph_has_observation(graph: WorkingGraph, name: str) -> bool:
    return any(
        item.kind == "observation" and item.payload.get("name") == name
        for item in graph.nodes
    )


def apply_transformation(
    state: CandidateState,
    transformation: Transformation,
    *,
    next_id: str,
    graph_sha: str,
) -> CandidateState:
    delta = dict(state.delta)
    if transformation.kind in {"hypothesis_generation", "assign"}:
        delta.update(transformation.payload.get("assign") or {})
        truth: TruthStatus = "hypothetical"
    elif transformation.kind == "observation":
        observed = transformation.payload.get("observe") or {}
        delta.update({f"obs.{key}": value for key, value in observed.items()})
        truth = "predicted"
    else:
        delta.update(transformation.payload)
        truth = "hypothetical"
    return CandidateState(
        id=next_id,
        parent_id=state.id,
        base_graph_sha256=graph_sha,
        delta=delta,
        assumptions=list(state.assumptions) + [transformation.label],
        evidence=list(state.evidence),
        transformation=transformation,
        truth=truth,
        depth=state.depth + 1,
        status="UNKNOWN",
    )


def commit_observation(graph: WorkingGraph, name: str, value: Any) -> WorkingGraph:
    """Record a *known* observation on the working graph, not a hypothesis."""

    node = WorkingNode(
        id=f"obs.{name}",
        kind="observation",
        label=f"{name}={value}",
        payload={"name": name, "value": value},
        truth="known",
        provenance=Provenance(
            source="observation",
            tool="commit_observation",
            verification="declared",
        ),
    )
    graph.nodes.append(node)
    graph.edges.append(WorkingEdge(source="ball", target=node.id, relation="observed"))
    return graph


def evaluate_constraints(state: CandidateState, graph: WorkingGraph) -> CandidateState:
    results: list[ConstraintResult] = []
    color = state.delta.get("ball.color")
    red_empty = state.delta.get("obs.Red.empty")
    if red_empty is None and _graph_has_observation(graph, "Red.empty"):
        red_empty = True

    domain_node = next((item for item in graph.nodes if item.id == "constraint.domain"), None)
    if domain_node is not None:
        domain = list(domain_node.payload.get("domain") or BALL_COLORS)
        if color is None:
            results.append(
                ConstraintResult(
                    constraint_id="constraint.domain",
                    status="UNKNOWN",
                    detail="Ball.color not assigned",
                    required={"domain": domain},
                )
            )
        elif color in domain:
            results.append(
                ConstraintResult(
                    constraint_id="constraint.domain",
                    status="VALID",
                    detail=f"{color} ∈ domain",
                    measured={"ball.color": color},
                    required={"domain": domain},
                )
            )
        else:
            results.append(
                ConstraintResult(
                    constraint_id="constraint.domain",
                    status="INVALID",
                    detail=f"{color} not in domain",
                    measured={"ball.color": color},
                    required={"domain": domain},
                    residual={"outside_domain": True},
                )
            )

    if any(item.id == "constraint.red_empty" for item in graph.nodes):
        if red_empty is None:
            results.append(
                ConstraintResult(
                    constraint_id="constraint.red_empty",
                    status="UNKNOWN",
                    detail="Red.empty not observed",
                )
            )
        elif red_empty and color == "Red":
            results.append(
                ConstraintResult(
                    constraint_id="constraint.red_empty",
                    status="INVALID",
                    detail="Red.empty=true invalidates Ball.color=Red",
                    measured={"ball.color": "Red", "Red.empty": True},
                    required={"ball.color": "not Red"},
                    residual={"eliminated": "Red"},
                )
            )
        else:
            results.append(
                ConstraintResult(
                    constraint_id="constraint.red_empty",
                    status="VALID",
                    detail="observation consistent with this colour",
                    measured={"ball.color": color, "Red.empty": red_empty},
                )
            )

    invalid = [item for item in results if item.status == "INVALID"]
    unknown = [item for item in results if item.status == "UNKNOWN"]
    if invalid:
        status: ConstraintStatus = "INVALID"
        reason = invalid[0].detail
    elif unknown:
        status = "UNKNOWN" if color is None else "PARTIALLY_VALID"
        reason = ""
    else:
        status = "VALID"
        reason = ""
    state.constraints = results
    state.status = status
    state.prune_reason = reason
    return state


def predict(state: CandidateState, transformation: Transformation) -> dict[str, Any]:
    """Common prediction interface. MVP uses symbolic assignment, not an LLM."""

    predicted = dict(state.delta)
    predicted.update(transformation.payload.get("assign") or {})
    for key, value in (transformation.payload.get("observe") or {}).items():
        predicted[f"obs.{key}"] = value
    return {
        "backend": "symbolic",
        "predicted_delta": predicted,
        "transformation_id": transformation.id,
        "fidelity": "estimated",
        "physical_validation": False,
    }


def score(state: CandidateState, goal: Goal) -> float:
    """Configurable by problem type. Ball-color: prune progress + assignment."""

    del goal
    value = 0.0
    if state.status == "INVALID":
        return -1.0
    if state.status == "VALID":
        value += 1.0
    elif state.status == "PARTIALLY_VALID":
        value += 0.4
    if state.delta.get("ball.color"):
        value += 0.3
    if state.delta.get("obs.Red.empty"):
        value += 0.5
    if state.transformation and state.transformation.information_seeking:
        value += 0.2
    value -= 0.02 * state.depth
    state.score = round(value, 6)
    return state.score


def select_candidates(states: list[CandidateState], *, limits: SearchLimits) -> list[CandidateState]:
    viable = [item for item in states if item.status != "INVALID"]
    viable.sort(key=lambda item: item.score, reverse=True)
    return viable[: limits.max_candidate_states]


def _goal_reached(open_states: list[CandidateState], pruned: list[CandidateState]) -> bool:
    colors = {
        item.delta.get("ball.color")
        for item in open_states
        if item.delta.get("ball.color") and item.status in {"VALID", "PARTIALLY_VALID", "UNKNOWN"}
    }
    red_pruned = any(
        item.delta.get("ball.color") == "Red" and item.status == "INVALID"
        for item in pruned
    )
    observed = any(item.delta.get("obs.Red.empty") for item in open_states + pruned)
    # After the observation, Red is gone and at least one other colour remains.
    return bool(observed and red_pruned and colors and "Red" not in colors)


def _next_id(index: int) -> str:
    return f"S{index}"


@gated("physical_agent.hardware.problem_solver.run_problem_solver")
def run_problem_solver(
    *,
    fixture: str = "ball-color",
    episode: dict[str, Any] | None = None,
    limits: SearchLimits | dict[str, Any] | None = None,
    world_model: WorldModel | dict[str, Any] | None = None,
    seed: int = 0,
) -> ProblemSolverReport:
    """Run one Problem Solver episode. No LLM required."""

    del seed  # reserved for later stochastic generators
    spec = SearchLimits.model_validate(limits or {})
    name = (fixture or (episode or {}).get("fixture") or "ball-color").strip()
    if name not in {"ball-color"}:
        raise ValueError(f"unknown fixture {name!r}; MVP fixtures: ball-color")

    graph, goal = _ball_color_graph()
    retrieve_relevant(goal, graph, limits=spec)
    expand_working_set(graph, graph.focus_ids, limits=spec)
    compress_working_set(graph, limits=spec)

    world = (
        WorldModel(model_id="ball-color")
        if world_model is None
        else (
            world_model
            if isinstance(world_model, WorldModel)
            else WorldModel.model_validate(world_model)
        )
    )
    if not any(item.id == "ball" for item in world.patterns):
        world.assert_pattern(
            WorldPattern(
                id="ball",
                kind="entity",
                proposition="there is a ball",
                source="fixture:ball-color",
            )
        )

    trace = ReasoningTrace(goal_id=goal.id)
    trace.add("goal", detail=goal.statement)
    graph_sha = graph.content_sha256()
    root = CandidateState(
        id="S0",
        base_graph_sha256=graph_sha,
        truth="unknown",
        status="UNKNOWN",
        depth=0,
    )
    evaluate_constraints(root, graph)
    score(root, goal)
    trace.add("state", state_id=root.id, detail="base: Ball.color unknown")

    heap: list[tuple[float, int, CandidateState]] = []
    counter = 0
    heapq.heappush(heap, (-root.score, counter, root))
    open_states: dict[str, CandidateState] = {root.id: root}
    pruned: list[CandidateState] = []
    selected = root
    index = 1
    truncated = False
    expanded = 0

    while heap and expanded < spec.max_search_depth * spec.max_branching_factor:
        if len(open_states) + len(pruned) >= spec.max_candidate_states * 4:
            truncated = True
            break
        _, _, current = heapq.heappop(heap)
        if current.depth >= spec.max_search_depth:
            truncated = True
            continue
        selected = current
        if _goal_reached(list(open_states.values()), pruned):
            break
        transforms = generate_candidates(current, goal, graph, limits=spec, fixture=name)
        if not transforms:
            continue
        expanded += 1
        for transformation in transforms:
            child = apply_transformation(
                current, transformation, next_id=_next_id(index), graph_sha=graph_sha
            )
            index += 1
            prediction = predict(current, transformation)
            if transformation.kind == "observation":
                for key, value in (transformation.payload.get("observe") or {}).items():
                    if not _graph_has_observation(graph, key):
                        commit_observation(graph, key, value)
                        world.assert_pattern(
                            WorldPattern(
                                id=f"obs.{key}",
                                kind="observation",
                                proposition=f"{key}={value}",
                                payload={"value": value},
                                source="fixture:ball-color",
                            )
                        )
            evaluate_constraints(child, graph)
            score(child, goal)
            trace.add(
                "candidate",
                state_id=child.id,
                transformation_id=transformation.id,
                detail=transformation.label,
                payload={
                    "prediction": prediction,
                    "status": child.status,
                    "score": child.score,
                },
            )
            if transformation.kind == "observation":
                still: dict[str, CandidateState] = {}
                for live in open_states.values():
                    evaluate_constraints(live, graph)
                    score(live, goal)
                    if live.status == "INVALID":
                        pruned.append(live)
                        trace.add("prune", state_id=live.id, detail=live.prune_reason)
                    else:
                        still[live.id] = live
                open_states = still
            if child.status == "INVALID":
                pruned.append(child)
                trace.add(
                    "prune",
                    state_id=child.id,
                    detail=child.prune_reason,
                    payload={"constraints": [item.model_dump(mode="json") for item in child.constraints]},
                )
                continue
            open_states[child.id] = child
            counter += 1
            heapq.heappush(heap, (-child.score, counter, child))
            if len(open_states) > spec.max_candidate_states:
                # Keep the best-scoring live states; overflow is truncated.
                ranked = select_candidates(list(open_states.values()), limits=spec)
                keep = {item.id for item in ranked}
                open_states = {key: value for key, value in open_states.items() if key in keep}
                truncated = True
        if _goal_reached(list(open_states.values()), pruned):
            break

    live = select_candidates(list(open_states.values()), limits=spec)
    if live:
        selected = live[0]
    reached = _goal_reached(live, pruned)
    trace.add(
        "select",
        state_id=selected.id,
        detail="best remaining candidate" if not reached else "goal reached",
    )
    trace.seal()

    # Guard: no hypothetical colour may appear as a known world-model fact.
    for pattern in world.patterns:
        if pattern.kind == "observation":
            continue
        proposition = pattern.proposition.lower()
        if "ball.color" in proposition or "ball is red" in proposition:
            raise RuntimeError("hypothetical colour leaked into the world model")

    return ProblemSolverReport(
        fixture=name,
        goal=goal,
        working_graph=graph,
        candidates=live,
        pruned=pruned,
        selected_id=selected.id,
        trace=trace,
        focus_context=focus_context(graph, limits=spec),
        world=world.as_dict(),
        limits=spec,
        truncated=truncated,
        goal_reached=reached,
        physical_validation=False,
    )
