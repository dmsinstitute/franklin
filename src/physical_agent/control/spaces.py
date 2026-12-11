"""What a controller sees, and what its numbers mean when they come back.

Two conversions, and both are places a learned controller silently goes wrong
if they are approximate.

*Observations* are assembled from the robot definition rather than written per
robot, and every field carries its own name and slice. A policy trained on a
layout and run against a different one is not a bug that raises — it is a
policy reading joint velocity out of the temperature channel and producing
plausible nonsense. :meth:`ObservationBuilder.layout` is what a stored model
is checked against before it is allowed to drive anything.

*Actions* arrive normalised to [-1, 1] and leave in engineering units. Keeping
the policy in normalised space is what lets one controller move between
machines whose torque ranges differ by two orders of magnitude; doing the
conversion in one place is what stops half the codebase disagreeing about
whether 0.5 means half of peak or half a newton-metre.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..harness_gate import gated
from .interfaces import RobotDefinition, RobotObservation

__all__ = ["ObservationBuilder", "ObservationLayout", "Normaliser",
           "ActionMapper"]


@dataclass(frozen=True)
class ObservationLayout:
    """Which slice of the observation vector is which quantity."""

    names: tuple[str, ...]
    spans: tuple[tuple[str, int, int], ...]

    @property
    def size(self) -> int:
        return len(self.names)

    def slice_of(self, group: str) -> slice:
        for name, start, stop in self.spans:
            if name == group:
                return slice(start, stop)
        raise KeyError(f"no observation group {group!r}; have "
                       f"{[s[0] for s in self.spans]}")

    def digest(self) -> str:
        """Identity of this layout, for checking a stored policy against it."""

        import hashlib

        return hashlib.sha256("|".join(self.names).encode()).hexdigest()[:16]


class ObservationBuilder:
    """Builds the controller input from a robot's own definition.

    Deliberately excludes anything a real machine cannot measure. A simulator
    knows the exact surface position and the true contact normal; a finger
    knows its joint angles and what its force sensor reports. Feeding the
    former produces a controller that works perfectly until it is deployed,
    and then does not work at all — the failure arrives at the hardware, which
    is the most expensive place to discover it.

    ``task_features`` is the one channel where estimated world state belongs,
    and it is named that way so it is obvious that a perception system has to
    supply it on a real robot.
    """

    def __init__(self, definition: RobotDefinition, *,
                 include_task_features: bool = True) -> None:
        self.definition = definition
        self.include_task_features = include_task_features
        self.layout = self._layout()

    def _layout(self) -> ObservationLayout:
        names: list[str] = []
        spans: list[tuple[str, int, int]] = []

        def add(group: str, labels: list[str]) -> None:
            start = len(names)
            names.extend(labels)
            spans.append((group, start, len(names)))

        joints = list(self.definition.joint_names)
        add("joint_position", [f"q.{j}" for j in joints])
        add("joint_velocity", [f"qd.{j}" for j in joints])
        add("joint_torque", [f"tau.{j}" for j in joints])
        add("temperature", [f"temp.{a.actuator_id}"
                            for a in self.definition.actuators])
        add("contact", [f"contact.{b}" for b in self.definition.contact_bodies]
            or ["contact.total"])
        add("inertial", ["tip.x", "tip.z"])
        if self.include_task_features:
            add("task", ["task.0"])
        add("target", ["target.position", "target.force"])
        add("previous_action", [f"prev.{a.actuator_id}"
                                for a in self.definition.actuators])
        return ObservationLayout(tuple(names), tuple(spans))

    def build(self, robot: RobotObservation, target: np.ndarray,
              previous_action: np.ndarray) -> np.ndarray:
        parts = [
            robot.joint_positions, robot.joint_velocities, robot.joint_torques,
            robot.actuator_temperatures, robot.contact_forces,
            robot.inertial_state,
        ]
        if self.include_task_features:
            parts.append(robot.task_features)
        parts.extend([np.asarray(target, dtype=np.float64),
                      np.asarray(previous_action, dtype=np.float64)])
        vector = np.concatenate([np.asarray(p, dtype=np.float64).reshape(-1)
                                 for p in parts])
        if vector.size != self.layout.size:
            raise ValueError(
                f"observation is {vector.size} wide, the layout declares "
                f"{self.layout.size}; the robot and the builder disagree")
        return vector


@dataclass
class Normaliser:
    """Running mean and variance, frozen once training ends.

    Normalisation statistics are part of the model, not of the training run.
    A policy deployed against raw units it never saw is not degraded, it is
    reading a different function — so `freeze` exists to make the moment the
    statistics stop moving explicit rather than incidental.
    """

    size: int
    mean: np.ndarray = field(default=None)  # type: ignore[assignment]
    variance: np.ndarray = field(default=None)  # type: ignore[assignment]
    count: float = 1e-4
    frozen: bool = False

    def __post_init__(self) -> None:
        if self.mean is None:
            self.mean = np.zeros(self.size)
        if self.variance is None:
            self.variance = np.ones(self.size)

    def observe(self, sample: np.ndarray) -> None:
        if self.frozen:
            return
        # Welford, batched over one sample: stable, and it does not need the
        # history kept.
        self.count += 1.0
        delta = sample - self.mean
        self.mean = self.mean + delta / self.count
        self.variance = self.variance + (delta * (sample - self.mean)
                                         - self.variance) / self.count

    def apply(self, sample: np.ndarray) -> np.ndarray:
        return np.clip((sample - self.mean)
                       / np.sqrt(np.maximum(self.variance, 1e-8)), -10.0, 10.0)

    def freeze(self) -> "Normaliser":
        self.frozen = True
        return self

    def as_dict(self) -> dict[str, Any]:
        return {"size": self.size, "count": self.count, "frozen": self.frozen,
                "mean": self.mean.tolist(),
                "variance": self.variance.tolist()}


class ActionMapper:
    """Normalised [-1, 1] to engineering units, and back.

    The inverse matters as much as the forward direction: imitation training
    needs a demonstrator's real torques expressed in the policy's own space,
    and doing that conversion by hand somewhere else is how a policy learns to
    imitate a scaled copy of the teacher.
    """

    def __init__(self, definition: RobotDefinition) -> None:
        self.definition = definition
        self.low = np.array([a.minimum for a in definition.actuators])
        self.high = np.array([a.maximum for a in definition.actuators])
        self.centre = (self.high + self.low) / 2.0
        self.span = (self.high - self.low) / 2.0

    def to_engineering(self, normalised: np.ndarray) -> np.ndarray:
        value = np.clip(np.asarray(normalised, dtype=np.float64).reshape(-1),
                        -1.0, 1.0)
        return self.centre + value * self.span

    def to_normalised(self, engineering: np.ndarray) -> np.ndarray:
        value = np.asarray(engineering, dtype=np.float64).reshape(-1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(self.span > 0, (value - self.centre) / self.span, 0.0)
        return np.clip(out, -1.0, 1.0)


@gated("control.describe_spaces")
def describe(builder: ObservationBuilder, mapper: ActionMapper) -> dict[str, Any]:
    """The exact shape of the controller's world, for the record."""

    return {
        "schema": "franklin.control.spaces.v1",
        "robot_id": builder.definition.robot_id,
        "observation_size": builder.layout.size,
        "observation_layout": [
            {"group": name, "start": start, "stop": stop}
            for name, start, stop in builder.layout.spans],
        "observation_digest": builder.layout.digest(),
        "action_size": len(mapper.low),
        "action_low": mapper.low.tolist(),
        "action_high": mapper.high.tolist(),
        "detail": (f"{builder.layout.size} observation(s) -> "
                   f"{len(mapper.low)} normalised action(s); layout "
                   f"{builder.layout.digest()}"),
    }
