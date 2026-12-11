"""ASI three-pillar gap closures: substrate, solver generation, cognitive loop,
MuJoCo envgen/control, authorized HIL, and native solver.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from physical_agent.hardware.cognitive_loop import CognitiveLoop
from physical_agent.hardware.cognitive_substrate import (
    unify_substrate,
    world_patterns_to_fel_design,
)
from physical_agent.hardware.franklin_solver import (
    CandidateGenerationSpec,
    SolverCandidate,
    SolverContract,
    SolverGoal,
    SolverRanking,
    generate_solver_candidates,
    run_solver_episode,
)
from physical_agent.hardware.hil import (
    HILCommand,
    HILConfig,
    open_authorized_hil_adapter,
    run_hil_session,
)
from physical_agent.hardware.native_solver import (
    NativeSolverPolicy,
    run_native_solver_episode,
    train_native_solver,
)
from physical_agent.hardware.world_generation import (
    EnvironmentSpec,
    generate_curriculum,
    generate_environment,
)
from physical_agent.hardware.world_model import WorldModel, WorldPattern


def test_cognitive_substrate_round_trips_world_to_fel() -> None:
    world = WorldModel(model_id="sub")
    world.assert_pattern(
        WorldPattern(id="g1", kind="goal", proposition="reach must clear 0.2 m", source="t")
    )
    projection = world_patterns_to_fel_design(world)
    assert projection.requirement_count >= 1
    assert projection.physical_validation is False
    report = unify_substrate(world=world)
    assert report["physical_validation"] is False
    assert report["world"]["model_id"] == "sub"
    layers = {item["target_layer"] for item in report["projections"]}
    assert "fel_core_ir" in layers
    assert "fel_formal_english" in layers


def test_solver_generates_deterministic_candidates(tmp_path: Path) -> None:
    goal = SolverGoal(id="g", description="size a low-cost linear axis")
    candidates, meta = generate_solver_candidates(
        goal=goal,
        generation=CandidateGenerationSpec(mode="deterministic", max_candidates=2),
        seed=1,
        workspace=tmp_path,
    )
    assert len(candidates) >= 1
    assert meta["deterministic_ok"] is True
    contract = SolverContract(
        id="ep",
        name="gen",
        goal=goal,
        candidates=[],
        generate_candidates=True,
        generation=CandidateGenerationSpec(mode="deterministic", max_candidates=1),
        checks=[],
    )
    report = run_solver_episode(contract=contract, workspace=tmp_path)
    assert report["generation"] is not None
    assert report["physical_validation"] is False
    assert report["selected_candidate_id"]


def test_cognitive_loop_default_bindings_and_communication() -> None:
    world = WorldModel(model_id="loop")
    world.assert_pattern(
        WorldPattern(
            id="u1",
            kind="uncertainty",
            proposition="continuous torque rating unknown",
            source="t",
            confidence=0.2,
        )
    )
    loop = CognitiveLoop(world=world, use_default_bindings=True)
    step = loop.step(
        goal={"id": "g", "description": "close fab gates"},
        candidates=[
            {
                "id": "c1",
                "kind": "hypothesis",
                "transformation": {"action": "attach_continuous_evidence"},
                "predicted": [{"proposition": "continuous torque known"}],
                "cost": 0.1,
            }
        ],
    )
    assert step.bindings_used["check"] == "default_fel"
    assert step.bindings_used["simulate"] == "default_physide"
    assert step.communication_acts
    assert loop.experiences
    assert step.chosen_candidate is not None


def test_environment_generation_compiles_mujoco() -> None:
    spec = EnvironmentSpec(
        spec_id="manip_table",
        description="tabletop with rubble clutter",
        required_entities=[{"kind": "cup"}, {"kind": "block"}],
        constraints=["obstruction near grasp"],
        difficulty_target=0.6,
        compile_mujoco=True,
    )
    env = generate_environment(spec, seed=3)
    assert env.mujoco_compiled is True
    assert env.validity_passed is True
    assert env.world_kind in {"rubble", "obstacle_course", "flat", "rough"}
    assert env.physical_validation is False
    curriculum = generate_curriculum(spec, levels=2, seed=3)
    assert len(curriculum) == 2
    assert curriculum[1].difficulty.overall >= curriculum[0].difficulty.overall - 1e-9


def test_mujoco_finger_environment_steps() -> None:
    from physical_agent.hardware.control_env import MuJoCoFingerEnvironment

    env = MuJoCoFingerEnvironment(seed=0, horizon=5)
    obs = env.reset(seed=0)
    assert obs.shape[0] > 0
    o2, reward, done, truncated, info = env.step([0.1, -0.1])
    assert o2.shape == obs.shape
    assert isinstance(reward, float)
    assert "reward_breakdown" in info
    assert env.robot.runtime.step_count > 0


def test_authorized_hil_refuses_without_authorization() -> None:
    with pytest.raises(ValueError, match="authorization_ref"):
        open_authorized_hil_adapter(authorization_ref="", exchange_fn=lambda c, t: {})

    def exchange(command, timeout_s):
        del timeout_s
        return {"t_s": command.t_s, "values": dict(command.values), "status": "ok"}

    adapter = open_authorized_hil_adapter(
        authorization_ref="lab-bench-1",
        exchange_fn=exchange,
    )
    report = run_hil_session(
        adapter,
        [HILCommand(t_s=0.0, values={"j0": 0.1})],
        HILConfig(authorization_ref="lab-bench-1", require_emergency_stop=False),
    )
    assert report["passed"] is True
    assert report["physical_validation"] is False
    assert report["authorization_ref"] == "lab-bench-1"


def test_native_solver_trains_and_ranks(tmp_path: Path) -> None:
    episode_dir = tmp_path / "runs" / "solver_episodes"
    episode_dir.mkdir(parents=True)
    episode = {
        "status": "passed",
        "ok": True,
        "episode_id": "solver-demo",
        "artifact_sha256": "abc",
        "selected_candidate_id": "c_good",
        "contract": {"goal": {"id": "g", "description": "pass checks for linear axis"}},
        "world_model": {"patterns": [{"proposition": "axis stroke 0.3"}]},
        "candidate_reports": [
            {"candidate_id": "c_good", "status": "passed", "score": {"total": 1.0}},
            {"candidate_id": "c_bad", "status": "blocked", "score": {"total": 0.0}},
        ],
    }
    (episode_dir / "solver-demo.json").write_text(json.dumps(episode), encoding="utf-8")
    train = train_native_solver(workspace=tmp_path, policy_id="p1", epochs=3)
    assert train["ok"] is True
    assert train["status"] == "trained"
    payload = dict(train["policy"])
    payload.pop("content_sha256", None)
    if "schema" in payload and "schema_id" not in payload:
        payload["schema_id"] = payload.pop("schema")
    policy = NativeSolverPolicy.model_validate(payload)
    ranked = run_native_solver_episode(
        policy=policy,
        goal={"id": "g", "description": "pass checks for linear axis"},
        candidates=[{"id": "c_good"}, {"id": "c_bad"}],
    )
    assert ranked["ok"] is True
    assert ranked["physical_validation"] is False


def test_solver_contract_requires_candidates_or_generation() -> None:
    with pytest.raises(ValueError, match="generate_candidates"):
        SolverContract(
            id="x",
            name="x",
            goal=SolverGoal(id="g", description="g"),
            candidates=[],
            generate_candidates=False,
        )


def test_hypothesis_candidate_screen(tmp_path: Path) -> None:
    contract = SolverContract(
        id="h",
        name="h",
        goal=SolverGoal(id="g", description="novel actuation"),
        candidates=[
            SolverCandidate(
                id="hyp1",
                kind="hypothesis",
                source={
                    "hypothesis": {
                        "transfer_mechanism": "bowden cable route",
                        "assumptions": ["friction known"],
                        "minimum_falsification_test": "pull test",
                    }
                },
            )
        ],
        ranking=SolverRanking(weights={"goal_satisfaction": 1.0}, require_all_checks=True),
    )
    report = run_solver_episode(contract=contract, workspace=tmp_path)
    assert report["selected_candidate_id"] == "hyp1"
    assert report["candidate_reports"][0]["checks"][0]["id"] == "hypothesis_screen"
