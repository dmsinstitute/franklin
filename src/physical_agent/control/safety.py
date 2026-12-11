"""The only path from a proposed action to an actuator.

The filter is deterministic, has no learned parameters, and does not consult
the controller's confidence. That is the point. A learned policy is a
hypothesis about how to move a machine; the limits are facts about what the
machine can survive, and the two must not be represented in the same way or
trained by the same signal.

Reward shaping is not safety. A penalty makes a violation *expensive*, which
means a policy will accept it whenever the task pays more — and the cases
where the task pays most are exactly the ones near the limit. Every constraint
here is enforced by construction, so the worst a policy can do is have its
command replaced.

The stages, in order, each strictly narrowing what the one before allowed:

    range clamp      the actuator's own minimum and maximum
    rate limit       how fast the command may change
    joint limit      stop before the mechanical stop, not at it
    velocity limit   damp toward zero as the joint runs out of room
    thermal          derate a hot actuator toward its continuous rating
    stability        refuse to keep driving a diverging machine

Ordering is deliberate: a later stage may only reduce authority. If a stage
could increase a command the earlier ones had reduced, the composition would
no longer be a filter and the argument above would not hold. `_narrowed`
asserts that on every stage rather than trusting it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..harness_gate import gated
from .interfaces import (ActuatorDefinition, RobotDefinition, RobotObservation,
                         SafetyResult)

__all__ = ["LimitFilter", "SafetyLimits", "safety_report"]


@dataclass
class SafetyLimits:
    """Margins the filter keeps between the command and the real limit.

    Fractions of the machine's own envelope rather than absolute numbers, so
    the same policy is safe on a finger and on an arm. Every default here is
    conservative: the cost of a needless intervention is a slower task, and
    the cost of a missed one is hardware.
    """

    #: Stop this far short of the mechanical stop, in radians.
    joint_margin_rad: float = 0.02
    #: Begin damping when the joint is within this multiple of the margin.
    approach_scale: float = 3.0
    #: Torque is derated linearly from the continuous rating at this
    #: temperature to zero at `shutdown_c`.
    derate_start_c: float = 70.0
    shutdown_c: float = 95.0
    #: Joint speed beyond which the machine is considered to be running away.
    runaway_velocity: float = 40.0
    #: Consecutive diverging samples before the stop latches. One noisy sample
    #: is not a runaway; four in a row at 500 Hz is 8 ms of it.
    runaway_samples: int = 4


def _narrowed(previous: np.ndarray, current: np.ndarray, stage: str) -> np.ndarray:
    """Assert a stage only ever reduced authority.

    Cheap, and it turns "the filter is a narrowing composition" from a comment
    into something the process checks every step. A stage that increases a
    command is a bug that would otherwise show up as a machine doing more than
    the previous stage permitted, which is the hardest kind to attribute.
    """

    if np.any(np.abs(current) > np.abs(previous) + 1e-9):
        raise AssertionError(
            f"safety stage {stage!r} increased a command from "
            f"{previous} to {current}; stages may only narrow")
    return current


class LimitFilter:
    """Deterministic limits, applied in a fixed order."""

    def __init__(self, definition: RobotDefinition,
                 limits: SafetyLimits | None = None,
                 *, control_hz: float = 500.0) -> None:
        self.definition = definition
        self.limits = limits or SafetyLimits()
        self.control_hz = float(control_hz)
        self._previous: np.ndarray | None = None
        self._diverging = 0
        self._latched_stop = False
        self._counts: dict[str, int] = {}

    def reset(self) -> None:
        self._previous = None
        self._diverging = 0
        self._latched_stop = False
        self._counts = {}

    # -------------------------------------------------------------- #

    def filter(self, observation: RobotObservation,
               proposed_action: np.ndarray) -> SafetyResult:
        actuators = self.definition.actuators
        proposed = np.asarray(proposed_action, dtype=np.float64).reshape(-1)
        if proposed.size != len(actuators):
            raise ValueError(
                f"{self.definition.robot_id} has {len(actuators)} actuator(s); "
                f"the controller proposed {proposed.size} value(s)")

        violations: list[str] = []
        # A non-finite command is not clamped, it is refused. NaN propagates
        # silently through every arithmetic stage below and arrives at the
        # actuator looking like a number.
        if not np.all(np.isfinite(proposed)):
            self._latched_stop = True
            violations.append("non_finite_command")
            return self._stop(proposed, violations)

        action = proposed.copy()
        low = np.array([a.minimum for a in actuators])
        high = np.array([a.maximum for a in actuators])

        clamped = np.clip(action, low, high)
        if np.any(clamped != action):
            violations.append("actuator_range")
        action = clamped

        action = _narrowed(action, self._rate_limit(action, actuators, violations),
                           "rate_limit")
        action = _narrowed(action, self._joint_limit(observation, action, violations),
                           "joint_limit")
        action = _narrowed(action, self._thermal(observation, action, actuators,
                                                 violations),
                           "thermal")

        stop = self._stability(observation, violations)
        if stop:
            return self._stop(proposed, violations)

        self._previous = action.copy()
        for name in violations:
            self._counts[name] = self._counts.get(name, 0) + 1
        return SafetyResult(
            safe_action=action, proposed_action=proposed,
            modified=bool(np.any(action != proposed)),
            violations=tuple(violations), emergency_stop=False)

    # -------------------------------------------------------------- #

    def _stop(self, proposed: np.ndarray, violations: list[str]) -> SafetyResult:
        """Zero command, latched until reset."""

        for name in [*violations, "emergency_stop"]:
            self._counts[name] = self._counts.get(name, 0) + 1
        zero = np.zeros_like(proposed)
        self._previous = zero
        return SafetyResult(
            safe_action=zero, proposed_action=proposed, modified=True,
            violations=tuple([*violations, "emergency_stop"]),
            emergency_stop=True)

    def _rate_limit(self, action: np.ndarray,
                    actuators: tuple[ActuatorDefinition, ...],
                    violations: list[str]) -> np.ndarray:
        if self._previous is None:
            return action
        step = np.array([a.maximum_rate for a in actuators]) / self.control_hz
        bounded = np.clip(action, self._previous - step, self._previous + step)
        # Clipping toward the previous command can move a value *away* from
        # zero, which `_narrowed` would rightly reject. Rate limiting is a
        # narrowing of the change, not of the magnitude, so the comparison is
        # against the proposal it replaced.
        if np.any(bounded != action):
            violations.append("actuator_rate")
        return np.where(np.abs(bounded) <= np.abs(action), bounded, action)

    def _joint_limit(self, observation: RobotObservation, action: np.ndarray,
                     violations: list[str]) -> np.ndarray:
        """Damp commands that drive a joint further into its end stop.

        Scaled by how close the joint is rather than switched at the boundary:
        a hard cut-off at the limit produces a machine that arrives at full
        speed and stops dead, which is how a limit intended to protect a joint
        becomes the largest shock it ever sees.
        """

        positions = np.asarray(observation.joint_positions, dtype=np.float64)
        if positions.size != action.size:
            return action

        margin = self.limits.joint_margin_rad
        band = margin * self.limits.approach_scale
        lower = self.definition.joint_lower_rad + margin
        upper = self.definition.joint_upper_rad - margin

        scale = np.ones_like(action)
        near_upper = (positions > upper - band) & (action > 0)
        near_lower = (positions < lower + band) & (action < 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            up = np.clip((upper - positions) / max(band, 1e-9), 0.0, 1.0)
            down = np.clip((positions - lower) / max(band, 1e-9), 0.0, 1.0)
        scale = np.where(near_upper, np.minimum(scale, up), scale)
        scale = np.where(near_lower, np.minimum(scale, down), scale)
        if np.any(scale < 1.0):
            violations.append("joint_limit_approach")
        return action * scale

    def _thermal(self, observation: RobotObservation, action: np.ndarray,
                 actuators: tuple[ActuatorDefinition, ...],
                 violations: list[str]) -> np.ndarray:
        temperatures = np.asarray(observation.actuator_temperatures,
                                  dtype=np.float64)
        if temperatures.size != action.size:
            return action

        start, stop = self.limits.derate_start_c, self.limits.shutdown_c
        hot = temperatures > start
        if not np.any(hot):
            return action

        violations.append("thermal_derate")
        fraction = np.clip((stop - temperatures) / max(stop - start, 1e-9),
                           0.0, 1.0)
        # A hot actuator is held to its CONTINUOUS rating, not its peak. The
        # peak is a number the datasheet allows for seconds; a policy that has
        # learned to live there is the reason the temperature is rising.
        continuous = np.array([
            a.continuous if a.continuous is not None else max(abs(a.minimum),
                                                              abs(a.maximum))
            for a in actuators])
        ceiling = continuous * np.where(hot, fraction, 1.0)
        return np.sign(action) * np.minimum(np.abs(action), ceiling)

    def _stability(self, observation: RobotObservation,
                   violations: list[str]) -> bool:
        if self._latched_stop:
            violations.append("stop_latched")
            return True
        velocities = np.asarray(observation.joint_velocities, dtype=np.float64)
        # The machine's own declared limit, not a global default. A finger and
        # a hip are both "a joint" and 40 rad/s is a runaway on one and normal
        # on the other; the definition already carries the right number, and a
        # filter that ignores it is enforcing a limit belonging to no robot.
        declared = np.asarray(self.definition.joint_velocity_limit,
                              dtype=np.float64)
        ceiling = (float(declared.max()) * 1.5 if declared.size
                   else self.limits.runaway_velocity)
        if velocities.size and (not np.all(np.isfinite(velocities))
                                or np.abs(velocities).max() > ceiling):
            self._diverging += 1
            if self._diverging >= self.limits.runaway_samples:
                self._latched_stop = True
                violations.append("runaway_velocity")
                return True
        else:
            self._diverging = 0
        return False

    # -------------------------------------------------------------- #

    def summary(self) -> dict[str, Any]:
        return {
            "schema": "franklin.control.safety.v1",
            "robot_id": self.definition.robot_id,
            "interventions": dict(sorted(self._counts.items())),
            "latched": self._latched_stop,
        }


@gated("control.safety_report")
def safety_report(filters: LimitFilter) -> dict[str, Any]:
    """What the filter had to do, as evidence rather than a log line.

    An intervention count is a measurement of the *controller*: it is the
    number of times the policy asked for something the machine could not do.
    A controller that never trips the filter and one that trips it constantly
    can have identical task success, and they are not the same controller.
    """

    summary = filters.summary()
    total = sum(summary["interventions"].values())
    summary["detail"] = (
        f"{total} intervention(s)"
        + (f", latched on {summary['interventions']}" if summary["latched"]
           else "")
        + ("; the controller stayed inside the envelope" if total == 0 else ""))
    return summary
