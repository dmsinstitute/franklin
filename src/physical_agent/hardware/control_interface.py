"""Control core: interfaces, observations, actions, and deterministic safety.

This is the Phase 1 control API from the PhysIDE liquid robot-control spec. It
defines the pure data contracts and deterministic filters. Nothing here depends
on a physics engine: adapters (simulation or later hardware) implement
``ControllableRobot``, and the safety layer never trusts the learned policy.
"""

from __future__ import annotations

from ..harness_gate import gated

import datetime as _dt
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class RobotObservation:
    """Measured or estimated state of the robot at one timestep."""

    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    joint_torques: np.ndarray
    actuator_temperatures: np.ndarray
    contact_forces: np.ndarray
    inertial_state: np.ndarray
    task_features: np.ndarray
    timestamp: float = 0.0


@dataclass(frozen=True)
class ActuatorDefinition:
    """One commandable actuator and its legal action bounds."""

    actuator_id: str
    control_mode: str = "torque"  # torque | velocity | position_offset | current
    minimum: float = -1.0
    maximum: float = 1.0
    maximum_rate: float = 1e6


class ControllableRobot(Protocol):
    @gated("physical_agent.hardware.control_interface.ControllableRobot.observe")
    def observe(self) -> RobotObservation: ...

    def apply_action(self, action: np.ndarray) -> None: ...

    def reset(self) -> None: ...


@dataclass(frozen=True)
class ControllerState:
    """The recurrent state carried between controller steps."""

    hidden_state: np.ndarray
    elapsed_time: float = 0.0


@dataclass(frozen=True)
class ControlOutput:
    """A controller step's action and its carried state."""

    raw_action: np.ndarray
    controller_state: ControllerState
    confidence: float = 1.0


class RobotController(Protocol):
    def reset(self) -> ControllerState: ...

    def step(
        self,
        observation: np.ndarray,
        target: np.ndarray,
        state: ControllerState,
        delta_time: float,
    ) -> ControlOutput: ...


@dataclass(frozen=True)
class SafetyResult:
    """The filtered action plus what the safety layer changed."""

    safe_action: np.ndarray
    modified: bool
    violations: tuple[str, ...] = ()
    emergency_stop: bool = False


class SafetyFilter(Protocol):
    def filter(
        self,
        observation: RobotObservation,
        proposed_action: np.ndarray,
    ) -> SafetyResult: ...


@dataclass(frozen=True)
class ActuatorState:
    """Controller-side bookkeeping for a rate-limited actuator."""

    last_command: float = 0.0
    applied: float = 0.0


@dataclass
class ActionMapper:
    """Convert normalized [-1,1] actions into legal actuator units."""

    actuators: list[ActuatorDefinition] = field(default_factory=list)

    def map(self, normalized: np.ndarray) -> np.ndarray:
        out = np.zeros(len(self.actuators), dtype=float)
        for index, actuator in enumerate(self.actuators):
            value = float(np.clip(normalized[index], -1.0, 1.0))
            value = 0.5 * (value + 1.0) * (actuator.maximum - actuator.minimum) + actuator.minimum
            out[index] = value
        return out

    @gated("physical_agent.hardware.control_interface.ActionMapper.unmap")
    def unmap(self, raw: np.ndarray) -> np.ndarray:
        out = np.zeros(len(self.actuators), dtype=float)
        for index, actuator in enumerate(self.actuators):
            span = max(actuator.maximum - actuator.minimum, 1e-9)
            normalized = 2.0 * (float(raw[index]) - actuator.minimum) / span - 1.0
            out[index] = float(np.clip(normalized, -1.0, 1.0))
        return out


class ObservationBuilder:
    """Concatenate the standard observation vector from a robot + target."""

    @gated("physical_agent.hardware.control_interface.ObservationBuilder.build")
    def build(
        self,
        robot: RobotObservation,
        target: np.ndarray,
        previous_action: np.ndarray,
    ) -> np.ndarray:
        values = [
            robot.joint_positions,
            robot.joint_velocities,
            robot.joint_torques,
            robot.actuator_temperatures,
            robot.contact_forces,
            robot.inertial_state,
            robot.task_features,
            target,
            previous_action,
        ]
        return np.concatenate([np.asarray(value, dtype=np.float32) for value in values])


_NOW = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


class HardLimitSafetyFilter:
    """Deterministic joint-limit, velocity, range, and rate safety filter."""

    def __init__(
        self,
        action_mapper: ActionMapper,
        *,
        joint_position_lower: np.ndarray | None = None,
        joint_position_upper: np.ndarray | None = None,
        velocity_limit: float | None = None,
        rate_limit: float | None = None,
        delta_time: float = 0.01,
        thermal_limit_c: float | None = None,
        torque_limit: float | None = None,
    ) -> None:
        self.action_mapper = action_mapper
        self.position_lower = (
            None if joint_position_lower is None else np.asarray(joint_position_lower, dtype=float)
        )
        self.position_upper = (
            None if joint_position_upper is None else np.asarray(joint_position_upper, dtype=float)
        )
        self.velocity_limit = velocity_limit
        self.rate_limit = rate_limit
        self.delta_time = delta_time
        self.thermal_limit_c = thermal_limit_c
        self.torque_limit = torque_limit
        self.previous: dict[str, ActuatorState] = {}

    def filter(
        self,
        observation: RobotObservation,
        proposed_action: np.ndarray,
    ) -> SafetyResult:
        mapped = self.action_mapper.map(proposed_action)
        violations: list[str] = []
        emergency = False
        modified = False

        positions = np.asarray(observation.joint_positions, dtype=float)
        velocities = np.asarray(observation.joint_velocities, dtype=float)
        torques = np.asarray(observation.joint_torques, dtype=float)
        temperatures = np.asarray(observation.actuator_temperatures, dtype=float)

        if self.position_lower is not None and len(self.position_lower) == len(positions):
            below = positions < self.position_lower
            mapped[below] = np.maximum(mapped[below], 0.0)
            if below.any():
                violations.append("joint_position_lower")
                modified = True
        if self.position_upper is not None and len(self.position_upper) == len(positions):
            above = positions > self.position_upper
            mapped[above] = np.minimum(mapped[above], 0.0)
            if above.any():
                violations.append("joint_position_upper")
                modified = True

        if self.velocity_limit is not None and velocities.size:
            if float(np.max(np.abs(velocities))) > self.velocity_limit:
                violations.append("velocity_limit")
                emergency = True

        if self.thermal_limit_c is not None and temperatures.size:
            if float(np.max(temperatures)) > self.thermal_limit_c:
                violations.append("thermal_limit")
                emergency = True

        if self.torque_limit is not None and torques.size:
            if float(np.max(np.abs(torques))) > self.torque_limit:
                violations.append("torque_limit")

        if self.rate_limit is not None and self.delta_time > 1e-9:
            for index, actuator in enumerate(self.action_mapper.actuators):
                state = self.previous.setdefault(
                    actuator.actuator_id, ActuatorState()
                )
                max_delta = self.rate_limit * self.delta_time
                delta = float(np.clip(mapped[index] - state.last_command, -max_delta, max_delta))
                if abs(delta) > 1e-9:
                    mapped[index] = state.last_command + delta
                    violations.append(f"rate_limit_{actuator.actuator_id}")
                    modified = True
                state.last_command = mapped[index]

        return SafetyResult(
            safe_action=mapped,
            modified=modified,
            violations=tuple(dict.fromkeys(violations)),
            emergency_stop=emergency,
        )


def safety_events_report(result: SafetyResult) -> dict[str, Any]:
    """Structured safety-event report suitable for a FEL world-model update."""
    return {
        "modified": result.modified,
        "violations": list(result.violations),
        "emergency_stop": result.emergency_stop,
        "source": "hard_limit_safety_filter",
        "timestamp_utc": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
    }


__all__ = [
    "ActionMapper",
    "ActuatorDefinition",
    "ActuatorState",
    "ControllableRobot",
    "ControllerState",
    "ControlOutput",
    "HardLimitSafetyFilter",
    "ObservationBuilder",
    "RobotController",
    "RobotObservation",
    "SafetyFilter",
    "SafetyResult",
    "safety_events_report",
]
