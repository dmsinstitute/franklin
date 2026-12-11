"""Baseline controllers: decoupled PID and a small closed-form continuous-time
(CfC) liquid policy.

The CfC implementation follows the closed-form continuous-time formulation
rather than numerical ODE integration of liquid time-constant neurons. It is a
compact recurrent network with continuous-time behaviour, variable-timestep
support, and compact size, matching the Phase 2 spec.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from .control_interface import (
    ControllerState,
    ControlOutput,
    RobotController,
)


def _sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    ).hexdigest()


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class PIDController(RobotController):
    """Decoupled per-joint PID acting on a position target."""

    def __init__(self, gains: np.ndarray | None = None, n_joints: int = 2) -> None:
        if gains is None:
            gains = np.tile([8.0, 1.0, 0.0], (n_joints, 1))
        else:
            gains = np.asarray(gains, dtype=float)
            if gains.ndim == 1:
                gains = np.tile(gains, (n_joints, 1))
        self._gains = gains
        self._n_joints = int(gains.shape[0])
        self._integral = np.zeros(self._n_joints, dtype=float)

    def reset(self) -> ControllerState:
        self._integral = np.zeros(self._n_joints, dtype=float)
        return ControllerState(hidden_state=np.zeros(self._n_joints, dtype=float))

    def step(
        self,
        observation: np.ndarray,
        target: np.ndarray,
        state: ControllerState,
        delta_time: float,
    ) -> ControlOutput:
        # Observation ordering is assumed (positions, velocities, then rest).
        n = self._n_joints
        positions = np.clip(np.asarray(observation[:n], dtype=float), -10.0, 10.0)
        velocities = np.clip(np.asarray(observation[n : 2 * n], dtype=float), -10.0, 10.0)
        target_pos = np.clip(np.asarray(target[:n], dtype=float), -10.0, 10.0)
        error = target_pos - positions
        self._integral = np.clip(
            self._integral + error * float(np.clip(delta_time, 1e-4, 0.1)),
            -5.0,
            5.0,
        )
        kp = self._gains[:, 0]
        kd = self._gains[:, 1]
        ki = self._gains[:, 2]
        action = np.clip(kp * error - kd * velocities + ki * self._integral, -1.0, 1.0)
        return ControlOutput(
            raw_action=action,
            controller_state=ControllerState(
                hidden_state=self._integral.copy(),
                elapsed_time=state.elapsed_time + float(delta_time),
            ),
        )


class TaskSpaceImpedance(RobotController):
    """Cartesian impedance at the fingertip, with gravity compensation.

    The press task is stated in task space — put the tip *here*, with *this*
    much force — so a controller for it has to be. The decoupled
    :class:`PIDController` above is a joint-space regulator, and feeding it the
    goal's Cartesian target made it drive the joints to 0.105 and 0.0 *radians*
    because that is what a joint controller does with the numbers it is given.
    That it landed near the surface at all was a coincidence of this geometry,
    and it landed there with about four times the commanded force.

    The law is ``tau = J^T (Kp e - Kd v) + g(q)``: an ideal spring and damper
    between the tip and its target, projected through the Jacobian, on top of a
    gravity term the model already knows.

    The stiffness is *derived, not tuned*. In contact the tip settles where the
    commanded spring balances the surface, so with a target set a distance ``d``
    beyond the face and a contact stiffness ``k`` the equilibrium force is
    ``k*Kp*d / (k + Kp)``. Choosing ``Kp = k`` puts the tip exactly halfway and
    delivers ``k*d/2`` — for this finger, 1200 N/m over 5 mm, so 3 N, which is
    the goal's target force. Nothing was searched for.
    """

    def __init__(self, model: Any, *, stiffness: float | None = None,
                 damping: float | None = None, gravity_feedforward: bool = True) -> None:
        self.model = model
        # Match the surface. See the class docstring for why this is the value
        # that hits the commanded force rather than merely a value that works.
        self.stiffness = float(stiffness if stiffness is not None
                               else model.contact_stiffness)
        # Critically damped against the tip's effective mass, so the finger
        # arrives at the surface without bouncing off it.
        effective_mass = float(model.mass1 / 3.0 + model.mass2)
        self.damping = float(damping if damping is not None
                             else 2.0 * math.sqrt(self.stiffness * effective_mass))
        self.gravity_feedforward = bool(gravity_feedforward)
        # A spring stiff enough to be accurate in contact is violent out of it:
        # 1200 N/m across the 71 mm the finger starts away from its target asks
        # for 86 N from a machine rated at 3. Saturating the commanded wrench
        # makes the approach a constant-force reach and leaves the spring
        # linear near the target, where the force accuracy is actually wanted.
        # The bound is the force the finger can exert at full extension, which
        # is the least it can exert in any pose it can reach.
        self.force_limit = float(model.torque_max / (model.link1 + model.link2))

    def reset(self) -> ControllerState:
        return ControllerState(hidden_state=np.zeros(2, dtype=float))

    def _jacobian(self, q0: float, q1: float) -> np.ndarray:
        l1, l2 = self.model.link1, self.model.link2
        return np.array([
            [-l1 * math.sin(q0) - l2 * math.sin(q0 + q1), -l2 * math.sin(q0 + q1)],
            [l1 * math.cos(q0) + l2 * math.cos(q0 + q1), l2 * math.cos(q0 + q1)],
        ])

    def _gravity(self, q0: float, q1: float) -> np.ndarray:
        m = self.model
        lc1, lc2 = m.link1 / 2.0, m.link2 / 2.0
        return np.array([
            (m.mass1 * lc1 + m.mass2 * m.link1) * 9.81 * math.cos(q0)
            + m.mass2 * lc2 * 9.81 * math.cos(q0 + q1),
            m.mass2 * lc2 * 9.81 * math.cos(q0 + q1),
        ])

    def step(
        self,
        observation: np.ndarray,
        target: np.ndarray,
        state: ControllerState,
        delta_time: float,
    ) -> ControlOutput:
        q = np.asarray(observation[:2], dtype=float)
        qdot = np.asarray(observation[2:4], dtype=float)
        q0, q1 = float(q[0]), float(q[1])
        l1, l2 = self.model.link1, self.model.link2
        tip = np.array([
            l1 * math.cos(q0) + l2 * math.cos(q0 + q1),
            l1 * math.sin(q0) + l2 * math.sin(q0 + q1),
        ])
        jac = self._jacobian(q0, q1)
        error = np.asarray(target[:2], dtype=float) - tip
        wrench = self.stiffness * error - self.damping * (jac @ qdot)
        magnitude = float(np.linalg.norm(wrench))
        if magnitude > self.force_limit:
            wrench = wrench * (self.force_limit / magnitude)
        torque = jac.T @ wrench
        if self.gravity_feedforward:
            torque = torque + self._gravity(q0, q1)
        # The environment takes a normalised command and scales by torque_max,
        # so hand back the fraction of rated torque, saturated honestly.
        action = np.clip(torque / self.model.torque_max, -1.0, 1.0)
        return ControlOutput(
            raw_action=action,
            controller_state=ControllerState(
                hidden_state=error.copy(),
                elapsed_time=state.elapsed_time + float(delta_time),
            ),
        )


class CfCPolicy(RobotController):
    """A single closed-form continuous-time recurrent layer with policy heads.

    Number of neurons is small and matrices are shared across inputs, so
    inference is a handful of matmuls per step even at high rates.
    """

    def __init__(
        self,
        input_size: int,
        hidden_units: int = 32,
        action_size: int = 2,
        *,
        seed: int = 0,
    ) -> None:
        rng = np.random.default_rng(seed)
        self.input_size = int(input_size)
        self.hidden_units = int(hidden_units)
        self.action_size = int(action_size)

        scale = 1.0 / math.sqrt(max(input_size, 1))
        self.W = rng.normal(0.0, scale, size=(hidden_units, input_size))
        self.u = rng.normal(0.0, scale, size=(hidden_units, hidden_units))
        self.bias = np.zeros(hidden_units)

        # CfC closed-form gates: it is parameterized via separate time-invariant
        # and time-variant paths. We use a compact equivalent: a global time-constant
        # vector plus a leaky integration gate.
        self.omega = np.full((hidden_units,), 0.3)
        self.lambda_gate = np.zeros((hidden_units,))

        # Policy and auxiliary heads.
        self.policy_W = rng.normal(0.0, 1.0 / math.sqrt(hidden_units), size=(action_size, hidden_units))
        # A direct path from the current input to the action, alongside the
        # recurrent one. The reservoir starts every episode at zero, so a
        # readout reading only the hidden state has nothing to say on the first
        # step no matter how well it was trained — measured as a 0.44
        # disagreement with the expert at t=0 that no amount of DAgger could
        # remove, because step 0 presents the same zero vector every time.
        # Initialised to zero so an untrained policy behaves as it did before.
        self.policy_X = np.zeros((action_size, input_size))
        self.policy_bias = np.zeros(action_size)
        self.value_W = rng.normal(0.0, 1.0 / math.sqrt(hidden_units), size=(1, hidden_units))
        self.value_bias = np.zeros(1)
        self.failure_W = rng.normal(0.0, 1.0 / math.sqrt(hidden_units), size=(1, hidden_units))
        self.failure_bias = np.zeros(1)
        self.predict_W = rng.normal(0.0, 1.0 / math.sqrt(hidden_units), size=(input_size, hidden_units))
        self.predict_bias = np.zeros(input_size)
        self.seed = seed

    def reset(self) -> ControllerState:
        return ControllerState(hidden_state=np.zeros(self.hidden_units, dtype=float))

    def _forward(self, x: np.ndarray, h: np.ndarray, dt: float) -> np.ndarray:
        z = self.W @ x + self.u @ h + self.bias
        # Closed-form continuous-time integration of a leaky recurrent cell.
        tau = 1.0 / (1.0 + np.exp(-(self.omega + self.lambda_gate * z)))
        a = np.tanh(z)
        # Exponential decay toward the driven value over the timestep.
        h_next = h + (a - h) * (1.0 - np.exp(-float(dt) / (tau * 0.01 + 1e-6)))
        return h_next

    def step(
        self,
        observation: np.ndarray,
        target: np.ndarray,
        state: ControllerState,
        delta_time: float,
    ) -> ControlOutput:
        x = np.concatenate([np.asarray(observation, dtype=float), np.asarray(target, dtype=float)])
        h = np.asarray(state.hidden_state, dtype=float).reshape(-1)
        h = self._forward(x, h, float(delta_time))
        action = self.policy_W @ h + self.policy_X @ x + self.policy_bias
        value = float((self.value_W @ h + self.value_bias)[0])
        failure = float((self.failure_W @ h + self.failure_bias)[0])
        predicted = self.predict_W @ h + self.predict_bias
        action = np.clip(action, -1.0, 1.0)
        confidence = 1.0 / (1.0 + float(math.exp(-(1.0 - failure))))
        return ControlOutput(
            raw_action=action,
            controller_state=ControllerState(
                hidden_state=h,
                elapsed_time=state.elapsed_time + float(delta_time),
            ),
            confidence=float(np.clip(confidence, 0.0, 1.0)),
        )

    def policy_prediction(self, observation: np.ndarray, target: np.ndarray, h: np.ndarray) -> dict[str, Any]:
        x = np.concatenate([np.asarray(observation, dtype=float), np.asarray(target, dtype=float)])
        h = np.asarray(h, dtype=float).reshape(-1)
        action = np.clip(self.policy_W @ h + self.policy_X @ x + self.policy_bias, -1.0, 1.0)
        return {
            "action_mean": [float(v) for v in action],
            "action_scale": [0.1 for _ in action],
            "state_value": float((self.value_W @ h + self.value_bias)[0]),
            "failure_probability": float(self._sigmoid_one(self.failure_W @ h + self.failure_bias)),
            "predicted_next_observation": [float(v) for v in (self.predict_W @ h + self.predict_bias)],
        }

    @staticmethod
    def _sigmoid_one(x: np.ndarray) -> float:
        return float(1.0 / (1.0 + math.exp(-float(np.clip(x[0], -30.0, 30.0)))))

    def parameters(self) -> dict[str, Any]:
        return {
            "W": self.W.tolist(),
            "u": self.u.tolist(),
            "bias": self.bias.tolist(),
            "omega": self.omega.tolist(),
            "lambda_gate": self.lambda_gate.tolist(),
            "policy_W": self.policy_W.tolist(),
            "policy_X": self.policy_X.tolist(),
            "policy_bias": self.policy_bias.tolist(),
            "value_W": self.value_W.tolist(),
            "value_bias": self.value_bias.tolist(),
            "failure_W": self.failure_W.tolist(),
            "failure_bias": self.failure_bias.tolist(),
            "predict_W": self.predict_W.tolist(),
            "predict_bias": self.predict_bias.tolist(),
        }

    def load_parameters(self, params: dict[str, Any]) -> None:
        self.W = np.asarray(params["W"], dtype=float)
        self.u = np.asarray(params["u"], dtype=float)
        self.bias = np.asarray(params["bias"], dtype=float)
        self.omega = np.asarray(params["omega"], dtype=float)
        self.lambda_gate = np.asarray(params["lambda_gate"], dtype=float)
        self.policy_W = np.asarray(params["policy_W"], dtype=float)
        # Absent in policies saved before the direct input path existed;
        # zero reproduces their behaviour exactly.
        self.policy_X = np.asarray(
            params.get("policy_X", np.zeros((self.action_size, self.input_size))),
            dtype=float,
        )
        self.policy_bias = np.asarray(params["policy_bias"], dtype=float)
        self.value_W = np.asarray(params["value_W"], dtype=float)
        self.value_bias = np.asarray(params["value_bias"], dtype=float)
        self.failure_W = np.asarray(params["failure_W"], dtype=float)
        self.failure_bias = np.asarray(params["failure_bias"], dtype=float)
        self.predict_W = np.asarray(params["predict_W"], dtype=float)
        self.predict_bias = np.asarray(params["predict_bias"], dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "franklin.control_cfc_policy.v1",
            "input_size": self.input_size,
            "hidden_units": self.hidden_units,
            "action_size": self.action_size,
            "seed": self.seed,
            "parameters": self.parameters(),
            "content_sha256": _sha256(self.parameters()),
            "fidelity": "estimated",
            "physical_validation": False,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CfCPolicy:
        policy = cls(
            input_size=int(payload["input_size"]),
            hidden_units=int(payload["hidden_units"]),
            action_size=int(payload["action_size"]),
            seed=int(payload.get("seed") or 0),
        )
        policy.load_parameters(payload["parameters"])
        return policy


@gated("physical_agent.hardware.control_policies.save_cfc_policy")
def save_cfc_policy(policy: CfCPolicy, workspace: str | Path) -> Path:
    root = Path(workspace) / "runs" / "policies"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{uuid.uuid4().hex[:12]}.json"
    _write_json(path, policy.to_dict())
    return path


def load_cfc_policy(path: str | Path) -> CfCPolicy:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return CfCPolicy.from_dict(payload)


__all__ = [
    "CfCPolicy",
    "PIDController",
    "load_cfc_policy",
    "save_cfc_policy",
]
