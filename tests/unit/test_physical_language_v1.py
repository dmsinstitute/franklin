"""Physical Language v1.0 contract and closed-loop surfaces."""

from __future__ import annotations

from physical_agent.hardware.cognitive_loop import CognitiveLoop, default_physide_evaluate
from physical_agent.hardware.physical_language import (
    LANGUAGE_VERSION,
    SCHEMA_ID,
    SCHEMA_ID_V0,
    compile_to_world_model,
    example_grasp_state,
    migrate_state_to_v1,
    physical_language_schema,
    physical_state_from_observations,
    world_model_to_physical_state,
)
from physical_agent.hardware.physical_language_runtime import (
    attribute_failure,
    optimize_toward_goal,
    run_curriculum_pipeline,
    run_physical_language_loop,
    search_trajectory,
)
from physical_agent.hardware.world_model import WorldModel


def test_v1_schema_stable() -> None:
    schema = physical_language_schema()
    assert schema["schema_id"] == "franklin.physical_language.v1"
    assert schema["language_version"] == "1.0.0"
    assert SCHEMA_ID_V0 in schema["compatible_schema_ids"]
    assert "force" in schema["primitives"]["property"]
    assert "energy" in schema["primitives"]["property"]


def test_migrate_v0_document() -> None:
    legacy = example_grasp_state().model_dump(mode="json")
    legacy["schema_id"] = SCHEMA_ID_V0
    legacy["language_version"] = "0.1.1"
    migrated = migrate_state_to_v1(legacy)
    assert migrated.schema_id == SCHEMA_ID
    assert migrated.language_version == LANGUAGE_VERSION
    assert migrated.uncertainties  # lifted from notes


def test_round_trip_world_model() -> None:
    state = example_grasp_state()
    world = compile_to_world_model(state)
    back = world_model_to_physical_state(world)
    assert {e.id for e in back.entities} >= {"hand", "cup", "table"}
    assert any(r.kind == "supporting" for r in back.relations)


def test_ground_observations() -> None:
    state = physical_state_from_observations(
        [
            {"entity": "block", "entity_kind": "object", "confidence": 0.9},
            {
                "relation": "touching",
                "subject": "block",
                "object": "table",
                "confidence": 0.7,
            },
            {"kind": "mass", "entity": "block", "value": 0.5, "unit": "kg"},
            {"proposition": "friction unknown"},
        ],
        state_id="obs1",
    )
    assert "block" in state.entity_ids()
    assert any(r.kind == "touching" for r in state.relations)
    assert state.uncertainty_notes


def test_closed_loop_and_trajectory() -> None:
    state = example_grasp_state()
    loop = run_physical_language_loop(state, goal_id="hold_cup", max_depth=4)
    assert loop["language_version"] == "1.0.0"
    assert loop["plan"]["found"] is True
    assert loop["trajectory"]["ok"] is True
    assert loop["physical_validation"] is False

    traj = search_trajectory(state, loop["plan"]["plan"])
    assert traj["ok"] is True
    assert traj["length"] >= 2

    opt = optimize_toward_goal(state, goal_id="hold_cup")
    assert opt["found"] is True

    failed_obs = example_grasp_state()
    failed_obs.state_id = "bad_obs"
    attr = attribute_failure(loop["predicted_state"], failed_obs)
    assert attr["cause_count"] >= 1


def test_curriculum_pipeline_declares_pending_tail() -> None:
    pipe = run_curriculum_pipeline(robot_id="arm", through_stage="grasping", seed=1)
    assert pipe["schema"] == "franklin.robot_curriculum_pipeline.v1"
    assert pipe["pending_count"] >= 5
    assert pipe["physical_validation"] is False


def test_cognitive_loop_uses_physical_language_binding() -> None:
    state = example_grasp_state()
    result = default_physide_evaluate(
        {
            "id": "c_pl",
            "physical_state": state.model_dump(mode="json"),
            "physical_action": state.actions[0].model_dump(mode="json"),
        }
    )
    assert result["stage"] == "physical_language"
    assert result["passed"] is True
    assert result["physical_validation"] is False

    world = WorldModel(model_id="pl_loop")
    loop = CognitiveLoop(world=world, use_default_bindings=True)
    step = loop.step(
        goal={"id": "g", "description": "hold the cup"},
        candidates=[
            {
                "id": "c1",
                "kind": "physical_language",
                "physical_state": state.model_dump(mode="json"),
                "transformation": {"language": "physical_language.v1"},
            }
        ],
    )
    assert step.chosen_candidate is not None
