"""Physical Language v0.1: closed vocabulary, transitions, curriculum briefs."""

from __future__ import annotations

import pytest

from physical_agent.hardware.cognitive_substrate import unify_substrate
from physical_agent.hardware.physical_language import (
    PhysicalEntity,
    PhysicalRelation,
    PhysicalState,
    SCHEMA_ID,
    check_physical_state,
    compile_to_world_model,
    example_grasp_state,
    expand_action_macro,
    generate_robot_curriculum,
    physical_language_schema,
    predict_transition,
)


def test_schema_lists_closed_primitives() -> None:
    schema = physical_language_schema()
    assert schema["schema_id"] == SCHEMA_ID
    assert schema["language_version"] == "1.0.0"
    assert schema["stability"] == "v1"
    assert schema["primitive_count"] >= 20
    assert schema["primitive_count"] <= 60
    assert "grasp" in schema["action_macros"]
    assert schema["runtime"]["closed_loop"] is True
    assert schema["physical_validation"] is False


def test_example_grasp_compiles_and_projects() -> None:
    state = example_grasp_state()
    report = check_physical_state(state)
    assert report.ok is True
    assert report.physical_validation is False
    world = compile_to_world_model(state)
    assert world.physical_validation is False
    entities = world.query({"kind": "entity"})
    assert len(entities) >= 3
    actions = world.query({"kind": "action"})
    assert len(actions) >= 2
    substrate = unify_substrate(world=world)
    assert substrate["physical_validation"] is False


def test_grasp_transition_adds_constraint() -> None:
    state = example_grasp_state()
    contact = state.actions[0]
    step1 = predict_transition(state, contact)
    assert step1["ok"] is True
    assert step1["physical_validation"] is False
    next_state = PhysicalState.model_validate(step1["next_state"])
    assert any(item.kind == "touching" for item in next_state.relations)

    constrain = state.actions[1]
    step2 = predict_transition(next_state, constrain)
    assert step2["ok"] is True
    final = PhysicalState.model_validate(step2["next_state"])
    assert any(
        item.kind == "constrained_by" and item.subject == "cup" and item.object == "hand"
        for item in final.relations
    )


def test_known_failure_dangling_relation() -> None:
    state = PhysicalState(
        state_id="bad",
        entities=[PhysicalEntity(id="a", kind="object")],
        relations=[
            PhysicalRelation(id="r1", kind="touching", subject="a", object="missing_b")
        ],
    )
    report = check_physical_state(state)
    assert report.ok is False
    assert any("missing_b" in cause for cause in report.causes)
    with pytest.raises(ValueError, match="failed check"):
        compile_to_world_model(state)


def test_blocked_precondition() -> None:
    state = example_grasp_state()
    actions = expand_action_macro("ungrasp", actor="hand", patient="cup")
    release = actions[0]
    release.preconditions = ["constrained_by(cup,hand)"]
    result = predict_transition(state, release)
    assert result["ok"] is False
    assert result["prediction"]["blocked_by"]


def test_robot_curriculum_monotonic() -> None:
    curriculum = generate_robot_curriculum(
        robot_id="demo_arm", through_stage="grasping", seed=3
    )
    assert curriculum["physical_validation"] is False
    assert curriculum["stage_count"] == 3
    difficulties = [item["difficulty_target"] for item in curriculum["stages"]]
    assert difficulties == sorted(difficulties)
    assert curriculum["stages"][-1]["stage"] == "grasping"


def test_cannot_claim_physical_validation_without_measured_seal() -> None:
    with pytest.raises(ValueError, match="fidelity"):
        PhysicalState(state_id="x", physical_validation=True, fidelity="estimated")
