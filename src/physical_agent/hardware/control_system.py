"""Skills registry, controller evaluation, and the liquid-control facade.

This ties the control subsystem together the way the PhysIDE spec describes:
a skill specification (preconditions, goal, constraints, failure) compiles into
an environment, reward, target, and safety limits; a controller is trained,
evaluated, and its outcomes reported for a FEL world-model update. Physical
deployment stays behind an explicit ``missing`` boundary.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .control_env import (
    FingerEnvironment,
    FingerGoal,
    MuJoCoFingerEnvironment,
    TwoJointFinger,
)
from .control_interface import (
    ActuatorDefinition,
    ActionMapper,
    ControllerState,
    ControlOutput,
    HardLimitSafetyFilter,
    ObservationBuilder,
    RobotController,
)
from .control_policies import CfCPolicy, PIDController, save_cfc_policy
from .control_trainer import learn_controller


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


@dataclass(frozen=True)
class SkillSpec:
    """A typed robot skill compiled into environment/reward/safety."""

    skill_id: str
    description: str = ""
    target_kind: str = "contact_force"
    preconditions: tuple[str, ...] = ()
    goal: FingerGoal | None = None
    constraints: tuple[str, ...] = ()
    failure_modes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "description": self.description,
            "target_kind": self.target_kind,
            "preconditions": list(self.preconditions),
            "goal": None if self.goal is None else {
                "target_position": self.goal.target_position.tolist(),
                "target_force": self.goal.target_force,
                "position_tolerance": self.goal.position_tolerance,
                "force_tolerance": self.goal.force_tolerance,
                "joint_lower": self.goal.joint_lower.tolist(),
                "joint_upper": self.goal.joint_upper.tolist(),
            },
            "constraints": list(self.constraints),
            "failure_modes": list(self.failure_modes),
        }


FINGER_PRESS_SKILL = SkillSpec(
    skill_id="finger_press",
    description="Reach a surface and press with a target force.",
    target_kind="contact_force",
    preconditions=("target is reachable", "actuator torque within limits"),
    constraints=("joints within limits", "thermal within limits"),
    failure_modes=("insufficient_authority", "safety_intervention", "unstable"),
)


@dataclass(frozen=True)
class FailureRecord:
    """One failed episode: what was proposed, filtered, predicted, observed."""

    episode_id: str
    skill_id: str
    failure_type: str
    state_before_failure: dict
    proposed_action: list[float]
    filtered_action: list[float]
    predicted_outcome: dict
    observed_outcome: dict
    suspected_causes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "skill_id": self.skill_id,
            "failure_type": self.failure_type,
            "state_before_failure": self.state_before_failure,
            "proposed_action": self.proposed_action,
            "filtered_action": self.filtered_action,
            "predicted_outcome": self.predicted_outcome,
            "observed_outcome": self.observed_outcome,
            "suspected_causes": list(self.suspected_causes),
        }


class ControlledFingerRun:
    """Drive the trained policy through the safety filter on the finger."""

    def __init__(
        self,
        policy: CfCPolicy,
        *,
        seed: int = 0,
        goal: FingerGoal | None = None,
        # 1.0 s at the 0.5 ms timestep. The press needs about 0.4 s to reach the
        # surface and settle, so the 200-step horizon that predated the timestep
        # fix ended every episode 0.3 s before the task could be done.
        horizon: int = 2000,
        plant: str = "analytic",
    ) -> None:
        self.policy = policy
        self.goal = goal or FINGER_PRESS_SKILL.goal or FingerGoal()
        self.plant = plant
        if plant == "mujoco":
            self.env = MuJoCoFingerEnvironment(seed=seed, goal=self.goal, horizon=horizon)
        else:
            self.env = FingerEnvironment(seed=seed, goal=self.goal, horizon=horizon)
        self.obs_builder = ObservationBuilder()
        self.actuators = [
            ActuatorDefinition(f"joint_{i}", "torque", -1.0, 1.0) for i in range(2)
        ]
        self.action_mapper = ActionMapper(self.actuators)
        self.safety = HardLimitSafetyFilter(
            self.action_mapper,
            joint_position_lower=self.goal.joint_lower,
            joint_position_upper=self.goal.joint_upper,
            thermal_limit_c=80.0,
            delta_time=self.env.robot.model.timestep,
        )

    @gated("physical_agent.hardware.control_system.ControlledFingerRun.run")
    def run(self, seed: int, *, max_steps: int | None = None) -> dict[str, Any]:
        obs = self.env.reset(seed=seed)
        target = self.goal.target_position
        state = self.policy.reset()
        input_size = int(obs.shape[0]) + int(target.shape[0])
        traces: list[dict[str, Any]] = []
        violations_total = 0
        emergency = False
        success = False
        for _ in range(max_steps or self.env.horizon):
            # CfCPolicy.step appends the target internally; pass obs only.
            output: ControlOutput = self.policy.step(
                obs, target, state, self.env.robot.model.timestep
            )
            proposed = output.raw_action
            filtered = self.safety.filter(self.env.robot.observe(), proposed)
            mapped = self.action_mapper.map(filtered.safe_action)
            self.env.robot.apply_action(mapped)
            obs, reward, done, truncated, info = self.env.step(
                np.clip(mapped, -1.0, 1.0)
            )
            state = output.controller_state
            traces.append({"reward": float(reward), **info})
            violations_total += len(filtered.violations)
            emergency = bool(emergency or filtered.emergency_stop)
            success = bool(success or info["success"])
            if done or truncated or emergency:
                break
        return {
            "seed": seed,
            "success": success,
            "emergency_stop": emergency,
            "safety_violations": violations_total,
            "mean_reward": round(float(np.mean([t["reward"] for t in traces])), 6) if traces else 0.0,
            "traces": traces[-50:],
        }


@gated("control_system.evaluate_controller")
def evaluate_controller(
    *,
    policy: CfCPolicy | dict[str, Any],
    n_episodes: int = 10,
    seed: int = 0,
    plant: str = "analytic",
) -> dict[str, Any]:
    resolved = policy if isinstance(policy, CfCPolicy) else CfCPolicy.from_dict(policy)
    runs = [
        ControlledFingerRun(resolved, seed=seed + i, plant=plant).run(seed + i)
        for i in range(n_episodes)
    ]
    successes = sum(1 for item in runs if item["success"])
    violations = sum(item["safety_violations"] for item in runs)
    failures = [
        FailureRecord(
            episode_id=f"eval-{uuid.uuid4().hex[:8]}",
            skill_id="finger_press",
            failure_type="safety_intervention" if item["emergency_stop"] else "target_not_met",
            state_before_failure={},
            proposed_action=[],
            filtered_action=[],
            predicted_outcome={},
            observed_outcome={"success": item["success"], "safety_violations": item["safety_violations"]},
            suspected_causes=("safety_intervention",) if item["emergency_stop"] else ("insufficient_authority",),
        ).to_dict()
        for item in runs
        if not item["success"]
    ]
    return {
        "schema": "franklin.control_evaluation.v1",
        "episodes": n_episodes,
        "success_rate": round(successes / max(n_episodes, 1), 6),
        "mean_reward": round(float(np.mean([item["mean_reward"] for item in runs])), 6),
        "safety_violation_total": violations,
        "emergency_stops": sum(1 for item in runs if item["emergency_stop"]),
        "failures": failures,
        "fidelity": "estimated",
        "physical_validation": False,
    }


@gated("control_system.train_finger_controller")
def train_finger_controller(
    *,
    robot_id: str = "two_joint_finger_v1",
    skill_id: str = "finger_press",
    seed: int = 0,
    workspace: str | Path = ".",
    # 1.0 s at the 0.5 ms timestep. The press needs about 0.4 s to reach the
    # surface and settle, so the 200-step horizon that predated the timestep
    # fix ended every episode 0.3 s before the task could be done.
    horizon: int = 2000,
    hidden_units: int = 32,
) -> dict[str, Any]:
    """Train, save, and evaluate a liquid controller for the finger demos."""
    result = learn_controller(
        robot_id=robot_id,
        skill_id=skill_id,
        seed=seed,
        horizon=horizon,
        hidden_units=hidden_units,
        workspace=workspace,
    )
    # Save the policy separately through save_cfc_policy.
    from .control_policies import CfCPolicy, save_cfc_policy

    payload_policy = CfCPolicy.from_dict(result["policy"])
    saved = save_cfc_policy(payload_policy, workspace)
    evaluation = evaluate_controller(policy=result["policy"], n_episodes=5, seed=seed)
    result["policy_artifact_path"] = str(saved)
    result["evaluation"] = evaluation
    return result


def control_schema() -> dict[str, Any]:
    return {
        "skill": FINGER_PRESS_SKILL.to_dict(),
        "policy": CfCPolicy(input_size=20).to_dict(),
        "evaluation": {
            "schema": "franklin.control_evaluation.v1",
            "episodes": 0,
            "success_rate": 0.0,
            "fidelity": "estimated",
        },
        "physical_validation": False,
    }


__all__ = [
    "ControlledFingerRun",
    "FailureRecord",
    "FINGER_PRESS_SKILL",
    "SkillSpec",
    "control_schema",
    "evaluate_controller",
    "train_finger_controller",
]
