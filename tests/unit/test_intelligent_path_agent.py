"""Hyperbolic semantics, path inference, constraints, and intelligent agent."""

from __future__ import annotations

from physical_agent.hardware.cognitive_loop import CognitiveLoop
from physical_agent.hardware.constraint_simplify import (
    apply_constraints,
    propose_simplifying_constraints,
)
from physical_agent.hardware.hyperbolic_semantics import (
    HyperbolicSemanticSpace,
    UnivocalDefinitionTree,
    UnivocalNode,
    poincare_distance,
    tree_from_world_patterns,
)
from physical_agent.hardware.intelligent_agent import run_intelligent_agent
from physical_agent.hardware.path_inference import infer_solution_paths
from physical_agent.hardware.world_model import WorldModel, WorldPattern


def test_univocal_tree_and_hyperbolic_distance() -> None:
    tree = UnivocalDefinitionTree(tree_id="t")
    tree.ensure_root()
    tree.add_or_replace(
        UnivocalNode(
            id="bearing",
            lemma="bearing",
            definition="A machine element that constrains relative motion.",
            parent_id="root",
        )
    )
    tree.add_or_replace(
        UnivocalNode(
            id="ball_bearing",
            lemma="ball_bearing",
            definition="A bearing that uses balls as rolling elements.",
            parent_id="bearing",
        )
    )
    space = HyperbolicSemanticSpace(space_id="s", dim=8)
    space.embed_tree(tree)
    d_near = space.distance("bearing", "ball_bearing")
    d_root = space.distance("root", "ball_bearing")
    assert d_near is not None and d_root is not None
    assert d_near < d_root
    # Poincaré distance is symmetric.
    a = space.point("bearing")
    b = space.point("ball_bearing")
    assert a is not None and b is not None
    assert abs(poincare_distance(a, b) - poincare_distance(b, a)) < 1e-9


def test_univocality_rejects_duplicate_lemma_context() -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises((ValueError, ValidationError)):
        UnivocalDefinitionTree(
            tree_id="bad",
            nodes=[
                UnivocalNode(id="a", lemma="shaft", definition="one", parent_id=None),
                UnivocalNode(id="b", lemma="shaft", definition="two", parent_id=None),
            ],
        )


def test_constraint_operators_reduce_branching() -> None:
    goal = {
        "id": "g",
        "description": "design a bilateral arm with 6 dof joints and stroke 0.3",
        "requirements": [
            {"id": "r1", "statement": "reach 0.3 m"},
            {"id": "r2", "statement": "hold 2 N.m"},
            {"id": "r3", "statement": "identical left/right"},
        ],
    }
    ops = propose_simplifying_constraints(goal, branching_estimate=12.0)
    assert ops
    assert all(op.estimated_branching_after <= op.estimated_branching_before for op in ops)
    problem = apply_constraints(goal, ops, branching_estimate=12.0)
    assert problem.estimated_branching <= 12.0
    assert problem.physical_validation is False


def test_path_inference_current_to_future() -> None:
    world = WorldModel(model_id="w")
    world.assert_pattern(
        WorldPattern(id="state0", kind="state", proposition="assembly is incomplete", source="t")
    )
    world.assert_pattern(
        WorldPattern(id="drive", kind="entity", proposition="motor drive available", source="t")
    )
    report = infer_solution_paths(
        world=world,
        goal={"id": "g1", "description": "complete the driven axis"},
        creative_report={
            "hypotheses": [
                {
                    "id": "h1",
                    "transfer_mechanism": "bowden remote actuation",
                    "score": {"utility": 0.7, "novelty": 0.8},
                }
            ]
        },
        seed=1,
        max_paths=3,
    )
    assert report.physical_validation is False
    assert report.paths
    assert report.selected_path is not None
    assert report.start_node
    assert report.goal_node
    assert any(e.kind == "creative_long_range" for e in report.edges)
    assert any(e.kind == "heteroclinic" for e in report.edges)
    # Inference is a path from current toward future.
    assert report.selected_path.node_ids[0] == report.start_node


def test_intelligent_agent_emits_candidates(tmp_path) -> None:
    report = run_intelligent_agent(
        goal={"id": "g", "description": "size a low-cost linear axis with identical supports"},
        world_model=WorldModel(model_id="agent_w"),
        workspace=tmp_path,
        seed=0,
        run_creative_search=False,
    )
    assert report["physical_validation"] is False
    assert report["simplifying_constraints"]
    assert report["path_report"]["paths"]
    assert report["candidates"]
    cand = report["candidates"][0]
    assert cand["transformation"]["op"] == "follow_solution_path"


def test_cognitive_loop_path_inference_binding() -> None:
    world = WorldModel(model_id="loop_w")
    world.assert_pattern(
        WorldPattern(id="s0", kind="state", proposition="initial state", source="t")
    )
    loop = CognitiveLoop(world=world, use_default_bindings=True)
    step = loop.step_with_path_inference(
        goal={"id": "g", "description": "reach a verified design"},
        seed=2,
    )
    assert step.chosen_candidate is not None
    assert step.bindings_used["check"] == "default_fel"
    assert loop.experiences


def test_tree_from_world_patterns_embeds() -> None:
    patterns = [
        {"id": "a", "kind": "entity", "proposition": "rail is aluminium"},
        {"id": "b", "kind": "goal", "proposition": "stroke must be 0.3 m"},
    ]
    tree = tree_from_world_patterns(patterns, tree_id="from_world")
    space = HyperbolicSemanticSpace(space_id="emb", dim=8)
    space.embed_tree(tree)
    assert "a" in space.embeddings
    assert "kind_entity" in space.embeddings
