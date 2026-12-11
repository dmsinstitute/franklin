"""A two-joint finger environment, reward terms, and controllers' training.

This is the first-demonstration vertical slice from the liquid robot-control
spec: a simulated two-joint finger that reaches, touches, and presses a surface
with a target force. The dynamics are a simple rigid double-pendulum-like model
with torque actuation, contact stiffness at the tip, deterministic seeds, and
optional domain randomization. It is deliberately not a MuJoCo harness yet; the
``ControllableRobot`` interface is the seam that lets a MuJoCo or physical
finger replace it later.
"""

from __future__ import annotations

from ..harness_gate import gated

import json
import math
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .control_interface import (
    ActuatorDefinition,
    ActionMapper,
    ControllableRobot,
    ControllerState,
    ControlOutput,
    ObservationBuilder,
    RobotController,
    RobotObservation,
)


@dataclass(frozen=True)
class FingerModel:
    """Two-link planar finger parameters."""

    link1: float = 0.060
    link2: float = 0.050
    mass1: float = 0.02
    mass2: float = 0.015
    damping1: float = 0.12
    damping2: float = 0.10
    # 0.30 N*m was short of the task. Holding 3 N at the 0.1025 m lever the
    # geometry forces needs 0.3075, so the press was infeasible by 2.5% and no
    # controller could have closed it — see control_feasibility.check_finger_press,
    # which now says so before any training budget is spent. 0.40 clears the
    # holding torque with margin left to regulate with.
    torque_max: float = 0.40
    # 2 kHz. The distal joint carries 1.25e-5 kg m^2 and feels the 1200 N/m
    # surface as 3 N m/rad, a 490 rad/s mode; explicit integration of that
    # needs dt < 4 ms merely to be stable, and the 10 ms this used to ship was
    # unstable by a factor of two. The velocity clamp hid it by turning every
    # divergence into a saturated step.
    timestep: float = 0.0005
    surface_x: float = 0.100
    contact_stiffness: float = 1200.0
    contact_damping: float = 6.0


class TwoJointFinger(ControllableRobot):
    """A planar two-joint finger with configurable physics."""

    def __init__(
        self,
        model: FingerModel | None = None,
        *,
        seed: int = 0,
        friction_jitter: float = 0.0,
        noise_std: float = 0.0,
        torque_scale: float = 1.0,
    ) -> None:
        self.model = model or FingerModel()
        self.seed = seed
        self.friction_jitter = friction_jitter
        self.noise_std = noise_std
        self.torque_scale = torque_scale
        self._q = np.zeros(2, dtype=float)
        self._qdot = np.zeros(2, dtype=float)
        self._torque = np.zeros(2, dtype=float)
        self._contact = 0.0
        self.reset()
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        self._q = np.array([0.4, 0.9], dtype=float)
        self._qdot = np.zeros(2, dtype=float)
        self._torque = np.zeros(2, dtype=float)
        self._contact = 0.0

    def _forward_kinematics(self) -> tuple[np.ndarray, np.ndarray]:
        q0, q1 = self._q
        px = self.model.link1 * math.cos(q0) + self.model.link2 * math.cos(q0 + q1)
        py = self.model.link1 * math.sin(q0) + self.model.link2 * math.sin(q0 + q1)
        return np.array([px, py]), np.array([q0 + q1])

    @gated("physical_agent.hardware.control_env.TwoJointFinger.observe")
    def observe(self) -> RobotObservation:
        tip, _ = self._forward_kinematics()
        q, qdot = self._q.copy(), self._qdot.copy()
        if self.noise_std > 0:
            tip = tip + self._rng.normal(0.0, self.noise_std, size=2)
            # Sensor noise has to reach the sensors a controller actually reads.
            # Perturbing only the tip estimate left every joint-space controller
            # — including the analytic expert this stack compares against —
            # entirely unaffected by it, which made a noise sweep look like
            # evidence of robustness it had not been asked for. The encoder
            # figure is the tip noise referred back through the finger's reach;
            # velocity comes from differencing encoders, so it is noisier.
            encoder = self.noise_std / (self.model.link1 + self.model.link2)
            q = q + self._rng.normal(0.0, encoder, size=2)
            qdot = qdot + self._rng.normal(
                0.0, encoder / self.model.timestep * 0.05, size=2)
        return RobotObservation(
            joint_positions=q,
            joint_velocities=qdot,
            joint_torques=self._torque.copy(),
            actuator_temperatures=np.zeros(2, dtype=float),
            contact_forces=np.array([self._contact, 0.0]),
            inertial_state=np.concatenate([self._qdot.copy(), self._torque.copy()]),
            task_features=np.array([tip[0], tip[1], self._contact]),
            timestamp=0.0,
        )

    def tip_position(self) -> np.ndarray:
        tip, _ = self._forward_kinematics()
        return tip

    def _dynamics(self, action: np.ndarray) -> None:
        m = self.model
        u = np.clip(action, -1.0, 1.0) * m.torque_max * self.torque_scale
        q0, q1 = self._q
        d0, d1 = self._qdot
        # Two-link dynamics with gravity and damping. Both links are uniform
        # rods, so each contributes I + m*lc**2 = m*l**2/3 about its own pivot
        # and its centre of mass sits at lc = l/2 — which is where the halves
        # in the coupling terms come from.
        lc1, lc2 = m.link1 / 2.0, m.link2 / 2.0
        m11 = (
            m.mass1 * m.link1**2 / 3.0
            + m.mass2 * (m.link1**2 + m.link2**2 / 3.0
                         + 2.0 * m.link1 * lc2 * math.cos(q1))
        )
        m12 = m.mass2 * (m.link2**2 / 3.0 + m.link1 * lc2 * math.cos(q1))
        m22 = m.mass2 * m.link2**2 / 3.0
        c = -m.mass2 * m.link1 * lc2 * math.sin(q1)
        c1 = c * d1 * (2 * d0 + d1)
        c2 = -c * d0 * d0
        g1 = (m.mass1 * lc1 + m.mass2 * m.link1) * 9.81 * math.cos(q0) + m.mass2 * lc2 * 9.81 * math.cos(q0 + q1)
        g2 = m.mass2 * lc2 * 9.81 * math.cos(q0 + q1)
        tip, _ = self._forward_kinematics()
        contact = 0.0
        if tip[0] > m.surface_x:
            penetration = tip[0] - m.surface_x
            vx = self._tip_velocity()[0]
            contact = m.contact_stiffness * penetration + m.contact_damping * max(vx, 0.0)
        self._contact = float(contact)
        # Contact reaction on tip projects into joint torque (normal along +x).
        tau_c1 = -contact * (-m.link1 * math.sin(q0) - m.link2 * math.sin(q0 + q1))
        tau_c2 = -contact * (-m.link2 * math.sin(q0 + q1))
        # Solve M * alpha = rhs. Dividing by the determinant alone is not the
        # inverse of a matrix — the adjugate has to come with it — and doing so
        # here overstated acceleration by about a factor of a thousand. Every
        # step then hit the velocity clamp, which made the finger a bang-bang
        # velocity source rather than a machine with inertia, and made actuator
        # torque very nearly irrelevant to how it moved.
        dt = m.timestep
        # Joint damping is taken implicitly. These links are light — the distal
        # one carries 1.25e-5 kg m^2 against 0.10 N m s/rad of damping, a decay
        # rate of 8000 per second — so integrating that term explicitly would
        # need a 0.25 ms step just to stay bounded, and at anything slower the
        # velocity flips sign every step and grows. Damping is linear in
        # velocity, so moving it to the left-hand side costs nothing and makes
        # it unconditionally stable:
        #
        #     (M + dt*D) qdot_next = M qdot + dt*(tau - C - G + tau_contact)
        #
        # What remains explicit is the contact and the actuator, whose 490 rad/s
        # mode the timestep is chosen against.
        applied = np.array([
            u[0] - c1 - g1 + tau_c1,
            u[1] - c2 - g2 + tau_c2,
        ])
        rhs = np.array([
            m11 * d0 + m12 * d1 + dt * applied[0],
            m12 * d0 + m22 * d1 + dt * applied[1],
        ])
        a11 = m11 + dt * m.damping1
        a22 = m22 + dt * m.damping2
        det = a11 * a22 - m12 * m12
        if abs(det) < 1e-12:  # only reachable if a link is given zero mass
            next_qdot = self._qdot
        else:
            next_qdot = np.array([
                (a22 * rhs[0] - m12 * rhs[1]) / det,
                (a11 * rhs[1] - m12 * rhs[0]) / det,
            ])
        # The velocity clamp is a guard against a bad controller, not a part of
        # the physics; with the dynamics correct it is no longer reached in
        # normal operation.
        self._qdot = np.clip(next_qdot, -30.0, 30.0)
        self._q = self._q + self._qdot * dt
        # Mechanical hard stops. Clipping position while leaving velocity alone
        # would let the joint sit against the stop still carrying the momentum
        # that drove it there, quietly absorbing energy every step; an
        # inelastic stop kills the velocity component pushing into it.
        stopped = (self._q <= -2.0) & (self._qdot < 0.0) | (self._q >= 2.0) & (self._qdot > 0.0)
        self._qdot = np.where(stopped, 0.0, self._qdot)
        self._q = np.clip(self._q, -2.0, 2.0)
        self._torque = u.copy()

    def _tip_velocity(self) -> np.ndarray:
        m = self.model
        q0, q1 = self._q
        d0, d1 = self._qdot
        vx = -m.link1 * d0 * math.sin(q0) - m.link2 * (d0 + d1) * math.sin(q0 + q1)
        vy = m.link1 * d0 * math.cos(q0) + m.link2 * (d0 + d1) * math.cos(q0 + q1)
        return np.array([vx, vy])

    def apply_action(self, action: np.ndarray) -> None:
        self._dynamics(action)


@dataclass(frozen=True)
class RewardBreakdown:
    target_progress: float = 0.0
    task_success: float = 0.0
    stability: float = 0.0
    energy_penalty: float = 0.0
    collision_penalty: float = 0.0
    constraint_penalty: float = 0.0

    @property
    def total(self) -> float:
        return (
            self.target_progress
            + self.task_success
            + self.stability
            - self.energy_penalty
            - self.collision_penalty
            - self.constraint_penalty
        )


@dataclass
class FingerGoal:
    """A reach/press goal for the two-joint finger."""

    target_position: np.ndarray = field(default_factory=lambda: np.array([0.105, 0.0]))
    target_force: float = 3.0
    position_tolerance: float = 0.006
    force_tolerance: float = 1.0
    joint_lower: np.ndarray = field(default_factory=lambda: np.array([-0.4, -0.4]))
    joint_upper: np.ndarray = field(default_factory=lambda: np.array([1.6, 1.9]))

    def reward(self, robot: TwoJointFinger, action: np.ndarray) -> RewardBreakdown:
        tip = robot.tip_position()
        position_error = float(np.linalg.norm(tip - self.target_position))
        target_progress = 1.0 / (1.0 + 40.0 * position_error)
        contact = float(robot.observe().contact_forces[0])
        force_error = abs(contact - self.target_force)
        task_success = 1.0 / (1.0 + 2.0 * force_error) if contact > 0.0 else 0.0
        speed = float(np.linalg.norm(robot.observe().joint_velocities))
        stability = 1.0 / (1.0 + 2.0 * speed)
        energy = float(np.clip(contact, 0.0, None)) * 0.002 + float(np.linalg.norm(action)) * 0.01
        collision = 0.0
        if contact > self.target_force * 2.0:
            collision = 1.0
        constraint = 0.0
        if np.any(robot.observe().joint_positions < self.joint_lower) or np.any(
            robot.observe().joint_positions > self.joint_upper
        ):
            constraint = 1.0
        return RewardBreakdown(
            target_progress=round(target_progress, 6),
            task_success=round(task_success, 6),
            stability=round(stability, 6),
            energy_penalty=round(energy, 6),
            collision_penalty=collision,
            constraint_penalty=constraint,
        )


class FingerEnvironment:
    """Gym-like envelope over the two-joint finger for training."""

    def __init__(
        self,
        *,
        seed: int = 0,
        goal: FingerGoal | None = None,
        horizon: int = 4000,
        friction_jitter: float = 0.0,
        torque_scale: float = 1.0,
    ) -> None:
        self.goal = goal or FingerGoal()
        self.horizon = horizon
        self.robot = TwoJointFinger(seed=seed, friction_jitter=friction_jitter, torque_scale=torque_scale)
        self.obs_builder = ObservationBuilder()
        self.action_mapper = ActionMapper(
            [ActuatorDefinition(f"joint_{i}", "torque", -1.0, 1.0) for i in range(2)]
        )
        self._previous_action = np.zeros(2, dtype=float)
        self._step = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.robot.seed = seed
        self.robot.reset()
        self._previous_action = np.zeros(2, dtype=float)
        self._step = 0
        return self.obs_builder.build(self.robot.observe(), self.goal.target_position, self._previous_action)

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict]:
        normalized = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        mapped = self.action_mapper.map(normalized)
        self.robot.apply_action(mapped)
        reward = self.goal.reward(self.robot, normalized)
        obs = self.obs_builder.build(self.robot.observe(), self.goal.target_position, normalized)
        self._previous_action = normalized.copy()
        self._step += 1
        tip = self.robot.tip_position()
        force = float(self.robot.observe().contact_forces[0])
        terminated = (
            abs(force - self.goal.target_force) < self.goal.force_tolerance
            and float(np.linalg.norm(tip - self.goal.target_position)) < self.goal.position_tolerance
        )
        truncated = self._step >= self.horizon
        info = {
            "reward_breakdown": {
                "target_progress": reward.target_progress,
                "task_success": reward.task_success,
                "stability": reward.stability,
                "energy_penalty": reward.energy_penalty,
            },
            "success": bool(terminated),
            "tip": [float(v) for v in tip],
            "contact_force": force,
            "reward_total": reward.total,
        }
        return obs, float(reward.total), bool(terminated), bool(truncated), info


def _two_joint_finger_mjcf(model: FingerModel) -> str:
    """Minimal MuJoCo MJCF for a planar two-link finger with a vertical wall."""
    # Hinge axes along +Y so the finger sweeps in the XZ plane; wall at surface_x.
    return f"""
<mujoco model="franklin_two_joint_finger">
  <option timestep="{model.timestep}" gravity="0 0 -9.81"/>
  <worldbody>
    <geom name="floor" type="plane" size="0.5 0.5 0.01" rgba="0.8 0.8 0.8 1"/>
    <geom name="wall" type="box" size="0.005 0.05 0.08"
          pos="{model.surface_x} 0 0.08" rgba="0.6 0.6 0.9 1"
          friction="1 0.1 0.1" solref="0.02 1" solimp="0.9 0.95 0.001"/>
    <body name="link1" pos="0 0 0.02">
      <inertial pos="{model.link1 * 0.5} 0 0" mass="{model.mass1}"
                diaginertia="1e-6 1e-6 1e-6"/>
      <joint name="j0" type="hinge" axis="0 1 0" range="-0.4 1.6"
             damping="{model.damping1}"/>
      <geom name="g1" type="capsule" fromto="0 0 0 {model.link1} 0 0"
            size="0.006" rgba="0.2 0.5 0.8 1"/>
      <body name="link2" pos="{model.link1} 0 0">
        <inertial pos="{model.link2 * 0.5} 0 0" mass="{model.mass2}"
                  diaginertia="1e-6 1e-6 1e-6"/>
        <joint name="j1" type="hinge" axis="0 1 0" range="-0.4 1.9"
               damping="{model.damping2}"/>
        <geom name="g2" type="capsule" fromto="0 0 0 {model.link2} 0 0"
              size="0.005" rgba="0.2 0.7 0.5 1"/>
        <geom name="tip" type="sphere" size="0.004" pos="{model.link2} 0 0"
              rgba="0.9 0.3 0.2 1" friction="1 0.05 0.01"
              solref="0.02 1" solimp="0.9 0.95 0.001"/>
        <site name="tip_site" pos="{model.link2} 0 0" size="0.002"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="a_j0" joint="j0" gear="1" ctrllimited="true"
           ctrlrange="{-model.torque_max} {model.torque_max}"/>
    <motor name="a_j1" joint="j1" gear="1" ctrllimited="true"
           ctrlrange="{-model.torque_max} {model.torque_max}"/>
  </actuator>
  <sensor>
    <touch name="tip_touch" site="tip_site"/>
  </sensor>
</mujoco>
""".strip()


class MuJoCoTwoJointFinger(ControllableRobot):
    """Two-joint finger plant backed by MuJoCoRuntime (not the analytic model)."""

    def __init__(
        self,
        model: FingerModel | None = None,
        *,
        seed: int = 0,
        friction_jitter: float = 0.0,
        noise_std: float = 0.0,
        torque_scale: float = 1.0,
    ) -> None:
        from physical_agent.sim.runtime import MuJoCoRuntime

        self.model = model or FingerModel()
        self.seed = seed
        self.friction_jitter = friction_jitter
        self.noise_std = noise_std
        self.torque_scale = torque_scale
        self._rng = np.random.default_rng(seed)
        xml = _two_joint_finger_mjcf(self.model)
        self._runtime = MuJoCoRuntime(xml, adapter="mujoco_two_joint_finger_v1")
        self._model = self._runtime.model
        self._data = self._runtime.data
        self._contact = 0.0
        self.reset()

    @property
    def runtime(self):
        return self._runtime

    def reset(self) -> None:
        self._runtime.reset(seed=self.seed)
        # Match analytic finger start pose.
        self._data.qpos[:] = np.array([0.4, 0.9], dtype=float)
        self._data.qvel[:] = 0.0
        self._data.ctrl[:] = 0.0
        self._runtime.forward()
        self._contact = 0.0

    @gated("physical_agent.hardware.control_env.MuJoCoTwoJointFinger.observe")
    def observe(self) -> RobotObservation:
        q = np.asarray(self._data.qpos[:2], dtype=float).copy()
        qdot = np.asarray(self._data.qvel[:2], dtype=float).copy()
        torque = np.asarray(self._data.ctrl[:2], dtype=float).copy()
        tip = self.tip_position()
        contact = float(self._contact)
        if self._model.nsensor > 0:
            contact = max(contact, float(self._data.sensordata[0]))
        if self.noise_std > 0:
            tip = tip + self._rng.normal(0.0, self.noise_std, size=2)
            encoder = self.noise_std / (self.model.link1 + self.model.link2)
            q = q + self._rng.normal(0.0, encoder, size=2)
            qdot = qdot + self._rng.normal(0.0, encoder / self.model.timestep * 0.05, size=2)
        return RobotObservation(
            joint_positions=q,
            joint_velocities=qdot,
            joint_torques=torque,
            actuator_temperatures=np.zeros(2, dtype=float),
            contact_forces=np.array([contact, 0.0]),
            inertial_state=np.concatenate([qdot.copy(), torque.copy()]),
            task_features=np.array([tip[0], tip[1], contact]),
            timestamp=0.0,
        )

    def tip_position(self) -> np.ndarray:
        # Prefer site xpos when available; fall back to FK in XZ.
        try:
            import mujoco

            site_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "tip_site")
            if site_id >= 0:
                pos = np.asarray(self._data.site_xpos[site_id], dtype=float)
                return np.array([pos[0], pos[2]], dtype=float)
        except Exception:
            pass
        q0, q1 = float(self._data.qpos[0]), float(self._data.qpos[1])
        px = self.model.link1 * math.cos(q0) + self.model.link2 * math.cos(q0 + q1)
        pz = self.model.link1 * math.sin(q0) + self.model.link2 * math.sin(q0 + q1)
        return np.array([px, pz], dtype=float)

    def apply_action(self, action: np.ndarray) -> None:
        ctrl = np.clip(np.asarray(action, dtype=float) * self.torque_scale, -self.model.torque_max, self.model.torque_max)
        self._data.ctrl[:2] = ctrl
        # Substep to keep contact stable at the model's timestep.
        steps = max(1, int(round(0.01 / self.model.timestep)))
        self._runtime.step(steps)
        # Contact force proxy from wall penetration of the tip in X.
        tip_x = float(self.tip_position()[0])
        penetration = tip_x - self.model.surface_x
        if penetration > 0:
            self._contact = float(self.model.contact_stiffness * penetration)
        else:
            self._contact = 0.0


class MuJoCoFingerEnvironment(FingerEnvironment):
    """Gym-like envelope that trains against the MuJoCo finger plant."""

    def __init__(
        self,
        *,
        seed: int = 0,
        goal: FingerGoal | None = None,
        horizon: int = 4000,
        friction_jitter: float = 0.0,
        torque_scale: float = 1.0,
        model: FingerModel | None = None,
    ) -> None:
        self.goal = goal or FingerGoal()
        self.horizon = horizon
        self.robot = MuJoCoTwoJointFinger(
            model=model,
            seed=seed,
            friction_jitter=friction_jitter,
            torque_scale=torque_scale,
        )
        self.obs_builder = ObservationBuilder()
        self.action_mapper = ActionMapper(
            [ActuatorDefinition(f"joint_{i}", "torque", -1.0, 1.0) for i in range(2)]
        )
        self._previous_action = np.zeros(2, dtype=float)
        self._step = 0


__all__ = [
    "FingerEnvironment",
    "FingerGoal",
    "FingerModel",
    "MuJoCoFingerEnvironment",
    "MuJoCoTwoJointFinger",
    "RewardBreakdown",
    "TwoJointFinger",
]
