"""What a controller, a robot and a safety filter are, and nothing else.

These are the seams the rest of the control subsystem is built from, so they
are stated once and depended on rather than re-invented per robot. Three
protocols and the records they exchange:

    RobotController   proposes an action from an observation and a target
    ControllableRobot supplies observations and accepts an action
    SafetyFilter      stands between them and is not optional

The ordering matters and is the whole safety argument. A controller never
reaches an actuator; it reaches a filter, and the filter reaches the actuator.
That is a structural property of the interfaces rather than a convention
anybody has to remember, because :class:`ControllableRobot.apply_action` takes
a :class:`SafetyResult` and not a bare array — a learned policy has no type it
can construct to get past it.

Nothing here knows what a finger, an arm or a drone is. A controller sees a
vector of numbers with a declared layout, which is what makes one trained
policy reusable across bodies whose observation spaces agree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np

__all__ = [
    "ControllerState", "ControlOutput", "RobotController",
    "RobotObservation", "ControllableRobot",
    "SafetyResult", "SafetyFilter", "SafetyViolation",
    "ActuatorDefinition", "RobotDefinition",
]


# ------------------------------------------------------------------ #
# controller
# ------------------------------------------------------------------ #


@dataclass(frozen=True)
class ControllerState:
    """A controller's memory between steps.

    Explicit rather than hidden inside the controller object, because a
    recurrent policy that carries state implicitly cannot be evaluated in
    parallel, replayed from a checkpoint, or reset deterministically — and all
    three are needed before any of this is trustworthy.
    """

    hidden_state: np.ndarray
    elapsed_time: float = 0.0

    def with_time(self, delta_time: float) -> "ControllerState":
        return ControllerState(self.hidden_state, self.elapsed_time + delta_time)


@dataclass(frozen=True)
class ControlOutput:
    """What a controller proposes. Note the word: proposes."""

    #: Normalised to [-1, 1] per actuator. Engineering units are the action
    #: mapper's job, so a policy trained against one robot's torque range is
    #: not silently wrong on another's.
    raw_action: np.ndarray
    controller_state: ControllerState
    #: The controller's own estimate of whether it is in distribution. Advisory
    #: — the safety filter does not consult it, because a policy that is wrong
    #: about the world is usually also wrong about its own confidence.
    confidence: float = 1.0


@runtime_checkable
class RobotController(Protocol):
    """Anything that turns an observation and a target into an action."""

    def reset(self) -> ControllerState:
        ...

    def step(
        self,
        observation: np.ndarray,
        target: np.ndarray,
        state: ControllerState,
        delta_time: float,
    ) -> ControlOutput:
        ...


# ------------------------------------------------------------------ #
# robot
# ------------------------------------------------------------------ #


@dataclass(frozen=True)
class ActuatorDefinition:
    """One actuator's legal envelope, in engineering units.

    These are the numbers the safety filter enforces, and they come from the
    machine's own component data — not from a training config. A limit that
    can be edited to make training easier is not a limit.
    """

    actuator_id: str
    control_mode: str = "torque"
    minimum: float = -1.0
    maximum: float = 1.0
    #: Largest change per second. A step change in commanded torque is not
    #: physically realisable and is a common way for a learned policy to look
    #: good in simulation and destroy a gearbox on contact.
    maximum_rate: float = np.inf
    #: Continuous thermal rating, distinct from the peak above.
    continuous: float | None = None


@dataclass(frozen=True)
class RobotDefinition:
    """Enough about a robot to build its observation and action spaces.

    Derived from the PhysIDE model rather than written by hand, so the vectors
    a controller sees cannot drift from the machine it is driving.
    """

    robot_id: str
    joint_names: tuple[str, ...]
    actuators: tuple[ActuatorDefinition, ...]
    joint_lower_rad: np.ndarray
    joint_upper_rad: np.ndarray
    joint_velocity_limit: np.ndarray
    #: Names of bodies whose contact forces are part of the observation.
    contact_bodies: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def actuator_count(self) -> int:
        return len(self.actuators)

    @property
    def joint_count(self) -> int:
        return len(self.joint_names)


@dataclass(frozen=True)
class RobotObservation:
    """One instant of a robot's measurable state.

    Every field is something a real machine can actually report. Anything a
    simulator knows and a robot does not — exact object poses, true friction,
    the contact normal — belongs in ``task_features`` only when a perception
    system would supply an estimate of it, or the controller learns to depend
    on information it will not have.
    """

    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    joint_torques: np.ndarray
    actuator_temperatures: np.ndarray
    contact_forces: np.ndarray
    inertial_state: np.ndarray
    task_features: np.ndarray
    timestamp: float = 0.0


@runtime_checkable
class ControllableRobot(Protocol):
    """A machine that can be observed and driven.

    ``apply_action`` takes a :class:`SafetyResult`, not an array. That is the
    filter being structural: there is no signature a policy can satisfy to
    command an actuator directly.
    """

    definition: RobotDefinition

    def observe(self) -> RobotObservation:
        ...

    def apply_action(self, action: "SafetyResult") -> None:
        ...

    def reset(self, seed: int | None = None) -> RobotObservation:
        ...


# ------------------------------------------------------------------ #
# safety
# ------------------------------------------------------------------ #


class SafetyViolation(RuntimeError):
    """Raised when an action reaches an actuator without being filtered."""


@dataclass(frozen=True)
class SafetyResult:
    """A command that has passed the filter, and what the filter did to it.

    Carries the original alongside the safe version deliberately. "The filter
    intervened" is one of the most informative signals the system produces —
    it means the policy wanted something the machine cannot do — and throwing
    away the proposal to keep only the correction destroys it.
    """

    safe_action: np.ndarray
    proposed_action: np.ndarray
    modified: bool = False
    violations: tuple[str, ...] = ()
    emergency_stop: bool = False

    @property
    def intervention_magnitude(self) -> float:
        """How far the filter had to move the command, in action units."""

        return float(np.abs(self.safe_action - self.proposed_action).max()
                     if self.safe_action.size else 0.0)


@runtime_checkable
class SafetyFilter(Protocol):
    def filter(
        self,
        observation: RobotObservation,
        proposed_action: np.ndarray,
    ) -> SafetyResult:
        ...

    def reset(self) -> None:
        ...
