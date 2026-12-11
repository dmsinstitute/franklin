"""Franklin intelligence + liquid control subsystems.

Covers the world model, solver, heteroclinic field, communication, and the
liquid robot-control vertical slice. These are functional prototypes with
honest estimated/missing fidelity, not physical validation.
"""

from __future__ import annotations

import numpy as np
import pytest

from physical_agent.hardware import (
    CfCPolicy,
    CommunicationAct,
    FingerEnvironment,
    HardLimitSafetyFilter,
    ActivationField,
    ActionMapper,
    ActuatorDefinition,
    WorldModel,
    WorldPattern,
)


def test_world_model_assert_and_diff() -> None:
    world = WorldModel(model_id="t")
    world.assert_pattern(
        WorldPattern(id="a", kind="entity", proposition="Cup_1 is on Table_1", source="test")
    )
    world.assert_pattern(
        WorldPattern(id="b", kind="state", proposition="Cup_1 is upright", source="test")
    )
    world.assert_pattern(
        WorldPattern(id="a", kind="entity", proposition="Cup_1 is on the floor", source="test")
    )
    assert world.version >= 3
    assert world.state_uri.startswith("world://t/state/")
    diff = world.diff(1, world.version)
    assert "a" in diff.changed


def test_world_model_predict_observe_error() -> None:
    world = WorldModel(model_id="t")
    world.predict("move", [{"proposition": "x is 3", "source": "test"}])
    outcomes = world.observe("move", [{"proposition": "x is 5", "source": "obs"}])
    assert outcomes[0].matched is False
    assert "prediction failed" in world.query({"kind": "uncertainty"})[0].proposition


def test_world_model_summarize_levels() -> None:
    world = WorldModel(model_id="t")
    world.assert_pattern(WorldPattern(id="s", kind="relation", proposition="P supports Q", source="t"))
    world.assert_pattern(WorldPattern(id="o", kind="observation", proposition="P x=1", source="t"))
    raw = world.summarize(abstraction_level="raw")
    structural = world.summarize(abstraction_level="structural")
    assert raw["pattern_count"] == 1
    assert structural["pattern_count"] == 1


def test_cfc_policy_forward_and_recurrence() -> None:
    policy = CfCPolicy(input_size=12, hidden_units=8, action_size=2, seed=0)
    state = policy.reset()
    obs = np.zeros(10)
    target = np.zeros(2)
    a = policy.step(obs, target, state, 0.01)
    b = policy.step(obs + 1.0, target, a.controller_state, 0.01)
    assert a.raw_action.shape == (2,)
    assert a.controller_state.hidden_state.shape == (8,)
    assert not np.allclose(a.raw_action, b.raw_action)


def test_cfc_policy_round_trip() -> None:
    policy = CfCPolicy(input_size=12, hidden_units=8, action_size=2, seed=1)
    payload = policy.to_dict()
    restored = CfCPolicy.from_dict(payload)
    assert np.allclose(restored.policy_W, policy.policy_W)


def test_action_mapper_and_safety_filter() -> None:
    mapper = ActionMapper(
        [
            ActuatorDefinition(actuator_id="j0", control_mode="torque", minimum=-0.2, maximum=0.2),
            ActuatorDefinition(actuator_id="j1", control_mode="torque", minimum=-0.2, maximum=0.2),
        ]
    )
    mapped = mapper.map(np.array([1.0, -1.0]))
    assert mapped[0] == pytest.approx(0.2)
    safety = HardLimitSafetyFilter(
        mapper,
        joint_position_lower=np.array([-0.4, -0.4]),
        joint_position_upper=np.array([1.6, 1.9]),
    )
    from physical_agent.hardware.control_interface import RobotObservation

    result = safety.filter(
        RobotObservation(
            joint_positions=np.array([1.7, 0.5]),
            joint_velocities=np.zeros(2),
            joint_torques=np.zeros(2),
            actuator_temperatures=np.zeros(2),
            contact_forces=np.zeros(1),
            inertial_state=np.zeros(2),
            task_features=np.zeros(1),
        ),
        np.array([1.0, 1.0]),
    )
    assert result.modified is True
    assert "joint_position_upper" in result.violations


def test_finger_environment_steps() -> None:
    env = FingerEnvironment(seed=0, horizon=20)
    obs = env.reset(seed=0)
    assert obs.shape[0] > 0
    o2, reward, done, truncated, info = env.step([0.1, -0.1])
    assert o2.shape == obs.shape
    assert isinstance(reward, float)
    assert "reward_breakdown" in info


def test_activation_field_trajectory() -> None:
    field = ActivationField(
        field_id="t",
        nodes=[{"id": n, "label": n} for n in ("a", "b", "c")],
        edges=[
            {"source": "a", "target": "b", "strength": 0.8},
            {"source": "b", "target": "c", "strength": 0.6},
        ],
    )
    world = WorldModel(model_id="w")
    world.assert_pattern(WorldPattern(id="a", kind="goal", proposition="go", source="s"))
    state = field.encode(world)
    trajectory = field.run_until_transition(state, max_steps=20)
    assert trajectory.converged or len(trajectory.sequence) > 0


def test_communication_ranking() -> None:
    from physical_agent.hardware.communication import rank_messages

    acts = [
        CommunicationAct(id="1", message="short", kind="alert", expected_information_gain=1.0),
        CommunicationAct(id="2", message="a very long ambiguous message with lots of words", ambiguity=0.9),
    ]
    ranked = rank_messages(acts)
    assert ranked[0]["id"] == "1"


def test_gauntlet_contract_refuses_physical_validation() -> None:
    from physical_agent.hardware.gauntlet import GauntletContract, quadcopter_survival_gauntlet

    payload = quadcopter_survival_gauntlet().as_dict()
    payload["physical_validation"] = True
    with pytest.raises(ValueError, match="physical_validation"):
        GauntletContract.model_validate(payload)


def test_solver_contract_refuses_physical_validation() -> None:
    from physical_agent.hardware.franklin_solver import (
        SolverCandidate,
        SolverContract,
        SolverGoal,
    )

    payload = {
        "id": "t",
        "name": "t",
        "goal": {"id": "g", "description": "g"},
        "candidates": [{"id": "c", "kind": "gauntlet_only", "source": {}}],
        "physical_validation": True,
    }
    with pytest.raises(ValueError, match="physical_validation"):
        SolverContract.model_validate(payload)


def test_harness_gate_acknowledgement_mismatch() -> None:
    from physical_agent.harness_gate import (
        acknowledge_harness,
        harness_instructions_payload,
    )

    payload = harness_instructions_payload()
    with pytest.raises(ValueError, match="content hash mismatch"):
        acknowledge_harness(
            version=payload["version"],
            content_sha256="0" * 64,
            confirmed=True,
        )
