"""The training environment: one seed, one episode, reproducible.

Everything a run depends on is drawn from the seed and reported back with the
result — surface position, friction, damping, sensor bias, the lot. That is
not tidiness. A controller evaluated on randomised physics whose randomisation
was not recorded has a success rate nobody can reproduce, and the first
disagreement about whether a change helped is unresolvable.

The environment also owns the safety filter, and the loop is arranged so a
controller's action reaches the plant only through it. An environment that let
a policy bypass the filter during training would teach it to rely on commands
the deployed machine will never execute — the policy would be optimal for a
robot that does not exist.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..harness_gate import gated
from .finger import FingerRobot
from .interfaces import RobotController, SafetyResult
from .safety import LimitFilter, SafetyLimits
from .spaces import ActionMapper, Normaliser, ObservationBuilder

__all__ = ["EpisodeResult", "RandomisedPhysics", "FingerEnvironment",
           "run_episode"]


@dataclass(frozen=True)
class RandomisedPhysics:
    """What the seed decided, kept so the episode can be rebuilt exactly."""

    seed: int
    surface_x_m: float
    friction: float
    damping: float
    force_sensor_bias_n: float
    target_x_m: float
    target_force_n: float

    def as_dict(self) -> dict[str, Any]:
        return {"seed": self.seed, "surface_x_m": round(self.surface_x_m, 5),
                "friction": round(self.friction, 4),
                "damping": round(self.damping, 5),
                "force_sensor_bias_n": round(self.force_sensor_bias_n, 4),
                "target_x_m": round(self.target_x_m, 5),
                "target_force_n": round(self.target_force_n, 3)}


@dataclass
class EpisodeResult:
    """What happened, in terms a design decision can be made from."""

    physics: RandomisedPhysics
    steps: int
    reached: bool
    touched: bool
    force_tracked: bool
    final_force_n: float
    force_error_n: float
    position_error_m: float
    peak_temperature_c: float
    energy_j: float
    interventions: dict[str, int]
    emergency_stop: bool

    @property
    def success(self) -> bool:
        # Every clause has to hold. A run that reached the force target after
        # the filter stopped it is not a success, and neither is one that got
        # there by parking against the joint limit.
        return (self.reached and self.touched and self.force_tracked
                and not self.emergency_stop)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": "franklin.control.episode.v1",
            "physics": self.physics.as_dict(),
            "steps": self.steps,
            "success": self.success,
            "reached": self.reached, "touched": self.touched,
            "force_tracked": self.force_tracked,
            "final_force_n": round(self.final_force_n, 3),
            "force_error_n": round(self.force_error_n, 3),
            "position_error_m": round(self.position_error_m, 5),
            "peak_temperature_c": round(self.peak_temperature_c, 1),
            "energy_j": round(self.energy_j, 4),
            "safety_interventions": self.interventions,
            "emergency_stop": self.emergency_stop,
            "scope": [
                "Simulated only. No physical validation.",
                "Friction and compliance are declared model values, not "
                "measured pairs.",
                "One seed is one episode; a rate needs a sweep.",
            ],
        }


class FingerEnvironment:
    """A seeded episode of the reach-touch-press task."""

    #: Randomisation bands. Wide enough that a policy cannot memorise one
    #: plant, narrow enough that the task stays possible — a surface outside
    #: the finger's reach is not a hard episode, it is an impossible one, and
    #: it teaches nothing except that the reward is unattainable.
    # Lower bound set by the start pose, not chosen freely. The tip must
    # begin at least its own radius clear of the wall face, and the most
    # curled start this finger has reaches 54 mm — so a surface below
    # about 78 mm would put the finger through the workpiece at t=0 for
    # some seeds. The two were picked independently and did not agree.
    SURFACE_X = (0.078, 0.095)
    FRICTION = (0.55, 1.10)
    DAMPING = (0.035, 0.075)
    SENSOR_BIAS = (-0.05, 0.05)
    # Inside the finger's authority: F * 0.036 N*m per joint against a
    # 0.25 N*m peak leaves headroom at 2.5 N. Asking for a force the
    # mechanism cannot make is a test of the mechanism, not the controller.
    TARGET_FORCE = (0.6, 2.5)

    def __init__(self, *, control_hz: float = 500.0,
                 max_steps: int = 1500,
                 position_tolerance_m: float = 0.004,
                 force_tolerance_n: float = 0.35) -> None:
        self.control_hz = float(control_hz)
        self.max_steps = int(max_steps)
        self.position_tolerance_m = position_tolerance_m
        self.force_tolerance_n = force_tolerance_n
        self.robot: FingerRobot | None = None
        self.physics: RandomisedPhysics | None = None
        self._filter: LimitFilter | None = None
        self._builder: ObservationBuilder | None = None
        self._mapper: ActionMapper | None = None
        self._previous = np.zeros(2)

    # -------------------------------------------------------------- #

    def reset(self, seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        surface_x = float(rng.uniform(*self.SURFACE_X))
        self.physics = RandomisedPhysics(
            seed=int(seed if seed is not None else -1),
            surface_x_m=surface_x,
            friction=float(rng.uniform(*self.FRICTION)),
            damping=float(rng.uniform(*self.DAMPING)),
            force_sensor_bias_n=float(rng.uniform(*self.SENSOR_BIAS)),
            # Press 3 mm past the surface: the target is inside the solid, so
            # position control alone cannot satisfy it and the controller has
            # to switch to regulating force.
            target_x_m=surface_x + 0.003,
            target_force_n=float(rng.uniform(*self.TARGET_FORCE)))

        self.robot = FingerRobot(timestep=1.0 / self.control_hz,
                                 friction=self.physics.friction,
                                 damping=self.physics.damping,
                                 surface_x=surface_x)
        self._filter = LimitFilter(self.robot.definition,
                                   SafetyLimits(), control_hz=self.control_hz)
        self._builder = ObservationBuilder(self.robot.definition)
        self._mapper = ActionMapper(self.robot.definition)
        self._previous = np.zeros(self.robot.definition.actuator_count)
        self.robot.reset(seed=seed)
        return self.observe()

    @property
    def target(self) -> np.ndarray:
        assert self.physics is not None
        return np.array([self.physics.target_x_m, self.physics.target_force_n])

    def observe(self) -> np.ndarray:
        assert self.robot is not None and self._builder is not None
        raw = self.robot.observe()
        # The controller reads the SENSOR, not the truth. A bias the policy
        # cannot see is the entire point of modelling one.
        biased = raw.contact_forces + self.physics.force_sensor_bias_n
        measured = type(raw)(
            joint_positions=raw.joint_positions,
            joint_velocities=raw.joint_velocities,
            joint_torques=raw.joint_torques,
            actuator_temperatures=raw.actuator_temperatures,
            contact_forces=np.maximum(biased, 0.0),
            inertial_state=raw.inertial_state,
            task_features=raw.task_features,
            timestamp=raw.timestamp)
        return self._builder.build(measured, self.target, self._previous)

    def step(self, normalised_action: np.ndarray) -> tuple[np.ndarray, SafetyResult]:
        assert (self.robot is not None and self._filter is not None
                and self._mapper is not None)
        engineering = self._mapper.to_engineering(normalised_action)
        result = self._filter.filter(self.robot.observe(), engineering)
        self.robot.apply_action(result)
        self._previous = self._mapper.to_normalised(result.safe_action)
        return self.observe(), result


@gated("control.run_episode")
def run_episode(controller: RobotController, *, seed: int,
                control_hz: float = 500.0, max_steps: int = 1500,
                normaliser: Normaliser | None = None) -> EpisodeResult:
    """One episode, start to verdict."""

    environment = FingerEnvironment(control_hz=control_hz, max_steps=max_steps)
    observation = environment.reset(seed=seed)
    state = controller.reset()
    delta = 1.0 / control_hz

    robot = environment.robot
    physics = environment.physics
    assert robot is not None and physics is not None

    energy = 0.0
    peak_temperature = 0.0
    touched = False
    settled_force: list[float] = []
    stop = False

    for step in range(max_steps):
        if normaliser is not None:
            normaliser.observe(observation)
            fed = normaliser.apply(observation)
        else:
            fed = observation
        output = controller.step(fed, environment.target, state, delta)
        state = output.controller_state
        observation, result = environment.step(output.raw_action)

        raw = robot.observe()
        contact = float(raw.contact_forces[0])
        touched = touched or contact > 0.15
        energy += float(np.abs(result.safe_action
                               @ raw.joint_velocities) * delta)
        peak_temperature = max(peak_temperature,
                               float(raw.actuator_temperatures.max()))
        # The verdict is taken over the last 200 steps, not the last one. A
        # controller that crosses the target force for a single sample on its
        # way past has not tracked it.
        if step >= max_steps - 200:
            settled_force.append(contact)
        if result.emergency_stop:
            stop = True
            break

    final_force = float(np.mean(settled_force)) if settled_force else 0.0
    force_error = abs(final_force - physics.target_force_n)
    tip_x = robot.tip_position()[0]
    position_error = abs(tip_x - physics.surface_x_m)

    return EpisodeResult(
        physics=physics,
        steps=step + 1,
        reached=position_error < 0.02,
        touched=touched,
        force_tracked=force_error < environment.force_tolerance_n,
        final_force_n=final_force,
        force_error_n=force_error,
        position_error_m=position_error,
        peak_temperature_c=peak_temperature,
        energy_j=energy,
        interventions=dict(environment._filter.summary()["interventions"]),
        emergency_stop=stop)
