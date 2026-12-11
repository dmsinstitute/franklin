"""Collision checking and transit-height search against the pinned engine.

The continuation plan is explicit: *invoke a real motion planner or simulator
API; do not precompute the animation*, and *orchestrate — do not reimplement
physics or motion planning*.  So this module does not implement its own geometry
kernel.  It samples a candidate path, poses a private copy of the same MJCF at
each sample, and asks MuJoCo what is in contact.

What this is: a collision oracle plus a one-dimensional search over transit
height.  What it is not: a general motion planner.  It cannot route around an
obstacle laterally, only lift over one.  That boundary is stated rather than
implied.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .runtime import MuJoCoRuntime
from .scene import BlockMoveScene

#: Contacts that are expected rather than faults.
GRASP_PAIRS = frozenset(
    {
        frozenset({"block_geom", "finger_left_pad"}),
        frozenset({"block_geom", "finger_right_pad"}),
    }
)
RESTING_PAIRS = frozenset({frozenset({"block_geom", "table_top"})})


class PathCollision(BaseModel):
    """The first place a sampled path intersects the scene."""

    model_config = ConfigDict(extra="forbid")

    fraction: float
    tcp_position_m: tuple[float, float, float]
    colliding_pairs: list[tuple[str, str]] = Field(default_factory=list)

    @property
    def geoms(self) -> list[str]:
        names: set[str] = set()
        for first, second in self.colliding_pairs:
            names.update({first, second})
        return sorted(names)


class PathCheck(BaseModel):
    """Result of sweeping a candidate path through the scene."""

    model_config = ConfigDict(extra="forbid")

    collision_free: bool
    sample_count: int
    step_m: float
    first_collision: PathCollision | None = None

    @property
    def blocking_geoms(self) -> list[str]:
        if self.first_collision is None:
            return []
        return [
            name
            for name in self.first_collision.geoms
            if name not in {"finger_left_pad", "finger_right_pad", "block_geom"}
        ]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["blocking_geoms"] = self.blocking_geoms
        return payload


class PathValidator:
    """Ask the engine whether a Cartesian path is collision-free.

    Holds a private ``MjModel``/``MjData`` so checking a candidate never
    perturbs the live simulation being planned for.
    """

    def __init__(self, scene: BlockMoveScene) -> None:
        self.scene = scene
        self._runtime = MuJoCoRuntime(
            scene.to_mjcf(), adapter="mujoco_path_validator_v1"
        )
        self._model = self._runtime.model
        self._data = self._runtime.data
        self._joint_address = {
            name: self._model.jnt_qposadr[
                mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name)
            ]
            for name in (
                "slide_x",
                "slide_y",
                "slide_z",
                "finger_left_slide",
                "finger_right_slide",
            )
        }
        self._block_address = self._model.jnt_qposadr[
            mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "block_free")
        ]

    def _geom_name(self, index: int) -> str:
        name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, int(index))
        return name if name is not None else f"geom_{int(index)}"

    def _pose(
        self,
        tcp: Sequence[float],
        *,
        gripper_opening_m: float,
        block_position_m: Sequence[float],
    ) -> list[tuple[str, str]]:
        """Pose the private model and return unexpected contact pairs."""

        self._data.qpos[self._joint_address["slide_x"]] = float(tcp[0])
        self._data.qpos[self._joint_address["slide_y"]] = float(tcp[1])
        self._data.qpos[self._joint_address["slide_z"]] = float(tcp[2])
        half = float(gripper_opening_m) / 2.0
        self._data.qpos[self._joint_address["finger_left_slide"]] = half
        self._data.qpos[self._joint_address["finger_right_slide"]] = half

        address = self._block_address
        self._data.qpos[address + 0] = float(block_position_m[0])
        self._data.qpos[address + 1] = float(block_position_m[1])
        self._data.qpos[address + 2] = float(block_position_m[2])
        self._data.qpos[address + 3 : address + 7] = np.array([1.0, 0.0, 0.0, 0.0])
        self._data.qvel[:] = 0.0

        # mj_forward runs collision detection without advancing time.
        self._runtime.forward()

        faults: list[tuple[str, str]] = []
        for index in range(self._data.ncon):
            contact = self._data.contact[index]
            first = self._geom_name(contact.geom1)
            second = self._geom_name(contact.geom2)
            pair = frozenset({first, second})
            if pair in GRASP_PAIRS or pair in RESTING_PAIRS:
                continue
            faults.append((first, second) if first <= second else (second, first))
        return sorted(set(faults))

    def check(
        self,
        waypoints: Sequence[Sequence[float]],
        *,
        gripper_opening_m: float,
        block_position_m: Sequence[float],
        carried: bool,
        carried_offset_m: Sequence[float] | None = None,
        step_m: float = 0.004,
    ) -> PathCheck:
        """Sample the polyline through ``waypoints`` and report the first fault.

        When ``carried`` the block travels with the tool.  Pass
        ``carried_offset_m`` to state where the payload hangs relative to the
        TCP; without it the offset is taken from the path's start pose, which
        under-predicts clearance once the object settles in the grasp.
        """

        if len(waypoints) < 2:
            raise ValueError("a path needs at least two waypoints")
        if step_m <= 0:
            raise ValueError("step_m must be positive")

        points = [np.asarray(item, dtype=float) for item in waypoints]
        offset = None
        if carried:
            offset = (
                np.asarray(carried_offset_m, dtype=float)
                if carried_offset_m is not None
                else np.asarray(block_position_m, dtype=float) - points[0]
            )

        samples = 0
        for start, end in zip(points[:-1], points[1:], strict=True):
            span = float(np.linalg.norm(end - start))
            count = max(2, int(np.ceil(span / step_m)) + 1)
            for index in range(count):
                ratio = index / (count - 1)
                tcp = start + (end - start) * ratio
                block = (
                    tcp + offset
                    if offset is not None
                    else np.asarray(block_position_m, dtype=float)
                )
                faults = self._pose(
                    tcp,
                    gripper_opening_m=gripper_opening_m,
                    block_position_m=block,
                )
                samples += 1
                if faults:
                    return PathCheck(
                        collision_free=False,
                        sample_count=samples,
                        step_m=step_m,
                        first_collision=PathCollision(
                            fraction=ratio,
                            tcp_position_m=(
                                float(tcp[0]),
                                float(tcp[1]),
                                float(tcp[2]),
                            ),
                            colliding_pairs=faults,
                        ),
                    )
        return PathCheck(
            collision_free=True, sample_count=samples, step_m=step_m
        )


class TransitHeightPlanner:
    """Search the lowest transit height whose traverse is collision-free.

    A one-dimensional search over a parameterised path family — lift, traverse,
    lower — not a general planner.  It returns ``None`` when no height in the
    joint range clears the scene, which is a real answer, not a fallback.
    """

    def __init__(
        self, scene: BlockMoveScene, validator: PathValidator | None = None
    ) -> None:
        self.scene = scene
        self._validator = validator or PathValidator(scene)

    def transit_waypoints(
        self,
        start_m: Sequence[float],
        target_xy_m: Sequence[float],
        *,
        transit_z_m: float,
        release_z_m: float,
    ) -> list[tuple[float, float, float]]:
        """The lift → traverse → lower polyline a placement will follow."""

        return [
            (float(start_m[0]), float(start_m[1]), float(start_m[2])),
            (float(start_m[0]), float(start_m[1]), float(transit_z_m)),
            (float(target_xy_m[0]), float(target_xy_m[1]), float(transit_z_m)),
            (float(target_xy_m[0]), float(target_xy_m[1]), float(release_z_m)),
        ]

    def check_height(
        self,
        start_m: Sequence[float],
        target_xy_m: Sequence[float],
        *,
        transit_z_m: float,
        release_z_m: float,
        gripper_opening_m: float,
        block_position_m: Sequence[float],
        carried: bool,
        step_m: float = 0.004,
    ) -> PathCheck:
        return self._validator.check(
            self.transit_waypoints(
                start_m,
                target_xy_m,
                transit_z_m=transit_z_m,
                release_z_m=release_z_m,
            ),
            gripper_opening_m=gripper_opening_m,
            block_position_m=block_position_m,
            carried=carried,
            carried_offset_m=self.conservative_carry_offset_m() if carried else None,
            step_m=step_m,
        )

    def conservative_carry_offset_m(self) -> tuple[float, float, float]:
        """Where a carried object is assumed to hang relative to the TCP."""

        return (0.0, 0.0, -self.scene.max_carry_sag_m)

    def lowest_clear_height(
        self,
        start_m: Sequence[float],
        target_xy_m: Sequence[float],
        *,
        release_z_m: float,
        gripper_opening_m: float,
        block_position_m: Sequence[float],
        carried: bool,
        increment_m: float = 0.01,
        step_m: float = 0.006,
        clearance_margin_m: float = 0.006,
    ) -> tuple[float | None, list[PathCheck]]:
        """Scan upward for the lowest clear height, plus a safety margin.

        The check is quasi-static and execution is not, so the first clear
        height is returned raised by ``clearance_margin_m`` and re-verified.
        Returns ``None`` when nothing in the joint range clears.
        """

        low = self.scene.transit_tcp_z_m
        high = self.scene.slide_z_range_m.high
        attempts: list[PathCheck] = []
        candidate = low
        while candidate <= high + 1e-9:
            result = self.check_height(
                start_m,
                target_xy_m,
                transit_z_m=candidate,
                release_z_m=release_z_m,
                gripper_opening_m=gripper_opening_m,
                block_position_m=block_position_m,
                carried=carried,
                step_m=step_m,
            )
            attempts.append(result)
            if result.collision_free:
                margined = min(candidate + clearance_margin_m, high)
                verified = self.check_height(
                    start_m,
                    target_xy_m,
                    transit_z_m=margined,
                    release_z_m=release_z_m,
                    gripper_opening_m=gripper_opening_m,
                    block_position_m=block_position_m,
                    carried=carried,
                    step_m=step_m,
                )
                attempts.append(verified)
                if verified.collision_free:
                    return margined, attempts
                return candidate, attempts
            candidate += increment_m
        return None, attempts


__all__ = [
    "PathCheck",
    "PathCollision",
    "PathValidator",
    "TransitHeightPlanner",
]
