"""Typed observations read out of the simulator.

Every field here is measured from ``mjData`` after a step.  Nothing is authored
by the planner, the UI, or the agent layer.  If a quantity is not observable it
is absent rather than defaulted.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Pose(BaseModel):
    """Position plus a unit quaternion in ``w x y z`` order (MuJoCo order)."""

    model_config = ConfigDict(extra="forbid")

    position_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]

    @classmethod
    def from_arrays(
        cls, position: Sequence[float], quaternion: Sequence[float]
    ) -> Pose:
        return cls(
            position_m=(float(position[0]), float(position[1]), float(position[2])),
            quaternion_wxyz=(
                float(quaternion[0]),
                float(quaternion[1]),
                float(quaternion[2]),
                float(quaternion[3]),
            ),
        )


class BodyState(BaseModel):
    """Observed state of one rigid body."""

    model_config = ConfigDict(extra="forbid")

    body: str
    pose: Pose
    linear_velocity_m_s: tuple[float, float, float]
    angular_velocity_rad_s: tuple[float, float, float]

    @property
    def speed_m_s(self) -> float:
        return sum(value * value for value in self.linear_velocity_m_s) ** 0.5

    @property
    def angular_speed_rad_s(self) -> float:
        return sum(value * value for value in self.angular_velocity_rad_s) ** 0.5


class GripperState(BaseModel):
    """Observed gripper aperture and pad contact."""

    model_config = ConfigDict(extra="forbid")

    opening_m: float
    left_pad_contact: bool
    right_pad_contact: bool

    @property
    def both_pads_in_contact(self) -> bool:
        return self.left_pad_contact and self.right_pad_contact


class ContactSummary(BaseModel):
    """A single resolved contact pair, named by geom."""

    model_config = ConfigDict(extra="forbid")

    geom_a: str
    geom_b: str
    normal_force_n: float


class ObservedState(BaseModel):
    """A complete, timestamped readout of authoritative simulator state."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    sim_time_s: float
    step_count: int
    tcp_position_m: tuple[float, float, float]
    joint_positions_m: dict[str, float]
    gripper: GripperState
    bodies: dict[str, BodyState]
    contacts: list[ContactSummary] = Field(default_factory=list)

    def body(self, name: str) -> BodyState:
        if name not in self.bodies:
            raise KeyError(f"body {name!r} is not present in the observed state")
        return self.bodies[name]

    def touching(self, geom_a: str, geom_b: str) -> bool:
        pair = {geom_a, geom_b}
        return any(pair == {item.geom_a, item.geom_b} for item in self.contacts)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


__all__ = [
    "BodyState",
    "ContactSummary",
    "GripperState",
    "ObservedState",
    "Pose",
]
