"""MuJoCo adapter: the simulator owns authoritative scene state.

This module is the only place allowed to advance physical time.  Everything
above it reads state through :class:`~physical_agent.sim.state.ObservedState`
and can therefore never invent a pose, a contact, or an outcome.

The engine is pinned: :func:`backend_report` records the exact MuJoCo version
and the hash of the compiled MJCF so a trace can be tied to the model that
produced it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np

from .runtime import MuJoCoRuntime, RuntimeCompileError, SimulationTrace
from .scene import BlockMoveScene
from .state import BodyState, ContactSummary, GripperState, ObservedState, Pose

ADAPTER_NAME = "mujoco_blockmove_v1"

#: Bodies whose state is reported on every observation.
TRACKED_BODIES = ("block", "container", "table", "column")

#: Joints reported as the robot's configuration.
TRACKED_JOINTS = (
    "slide_x",
    "slide_y",
    "slide_z",
    "finger_left_slide",
    "finger_right_slide",
)


class SimulationError(RuntimeError):
    """Raised when the engine is asked for something it cannot deliver."""


class MuJoCoEngine:
    """Load, reset, step, and observe a :class:`BlockMoveScene`."""

    def __init__(self, scene: BlockMoveScene) -> None:
        self.scene = scene
        self._mjcf = scene.to_mjcf()
        try:
            self._runtime = MuJoCoRuntime(self._mjcf, adapter=ADAPTER_NAME)
        except RuntimeCompileError as exc:  # pragma: no cover - compile errors are fatal
            raise SimulationError(f"MJCF failed to compile: {exc}") from exc
        # Keep these aliases for existing domain code and tests. The runtime is
        # the owner; callers must not construct a second model/data pair.
        self._model = self._runtime.model
        self._data = self._runtime.data
        self._seed: int | None = None

        self._body_ids = {
            name: mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in TRACKED_BODIES
        }
        missing = [name for name, index in self._body_ids.items() if index < 0]
        if missing:
            raise SimulationError(f"scene is missing expected bodies: {missing}")

        self._joint_ids = {
            name: mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in TRACKED_JOINTS
        }
        self._block_joint = mujoco.mj_name2id(
            self._model, mujoco.mjtObj.mjOBJ_JOINT, "block_free"
        )
        self._actuators = {
            name: mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            for name in (
                "act_x",
                "act_y",
                "act_z",
                "act_finger_left",
                "act_finger_right",
            )
        }

    # ------------------------------------------------------------------ #
    # Provenance
    # ------------------------------------------------------------------ #

    @property
    def mjcf(self) -> str:
        return self._mjcf

    def backend_report(self) -> dict[str, Any]:
        """Pinned-engine provenance recorded into every trace."""

        return {
            **self._runtime.backend_report(),
            "scene_parameters_sha256": self.scene.content_sha256,
        }

    # ------------------------------------------------------------------ #
    # Reset and stepping
    # ------------------------------------------------------------------ #

    def reset(
        self,
        *,
        seed: int,
        block_position_jitter_m: float = 0.0,
        settle_steps: int = 400,
    ) -> ObservedState:
        """Deterministically reset to the scene's initial state.

        ``seed`` drives any authored randomization.  With ``jitter = 0`` the
        reset is exactly reproducible; with jitter it is reproducible per seed.
        """

        self._runtime.reset(seed=seed)
        self._seed = int(seed)

        generator = np.random.default_rng(seed)
        offset_x = offset_y = 0.0
        if block_position_jitter_m > 0.0:
            offset_x, offset_y = generator.uniform(
                -block_position_jitter_m, block_position_jitter_m, size=2
            )

        start_x, start_y = self.scene.block_start_xy_m
        address = self._model.jnt_qposadr[self._block_joint]
        self._data.qpos[address + 0] = start_x + float(offset_x)
        self._data.qpos[address + 1] = start_y + float(offset_y)
        self._data.qpos[address + 2] = self.scene.block_rest_z_m
        self._data.qpos[address + 3 : address + 7] = np.array([1.0, 0.0, 0.0, 0.0])

        # Park the gantry above the block start pose with the gripper open so
        # the initial state is a valid, non-colliding configuration.
        self._set_joint(
            "slide_x", float(np.clip(start_x, *self._range("slide_x")))
        )
        self._set_joint(
            "slide_y", float(np.clip(start_y, *self._range("slide_y")))
        )
        self._set_joint("slide_z", self.scene.transit_tcp_z_m)
        half_open = self.scene.finger_open_m / 2.0
        self._set_joint("finger_left_slide", half_open)
        self._set_joint("finger_right_slide", half_open)

        self._data.qvel[:] = 0.0
        self._runtime.forward()
        self._hold_current_configuration()
        if settle_steps > 0:
            self.step(settle_steps)
        self._runtime.mark_initial_state()
        return self.observe()

    def _range(self, joint: str) -> tuple[float, float]:
        index = self._joint_ids[joint]
        low, high = self._model.jnt_range[index]
        return float(low), float(high)

    def _set_joint(self, joint: str, value: float) -> None:
        address = self._model.jnt_qposadr[self._joint_ids[joint]]
        self._data.qpos[address] = value

    def _joint_value(self, joint: str) -> float:
        address = self._model.jnt_qposadr[self._joint_ids[joint]]
        return float(self._data.qpos[address])

    def _hold_current_configuration(self) -> None:
        """Set every servo target to where the joint currently is."""

        self._data.ctrl[self._actuators["act_x"]] = self._joint_value("slide_x")
        self._data.ctrl[self._actuators["act_y"]] = self._joint_value("slide_y")
        self._data.ctrl[self._actuators["act_z"]] = self._joint_value("slide_z")
        self._data.ctrl[self._actuators["act_finger_left"]] = self._joint_value(
            "finger_left_slide"
        )
        self._data.ctrl[self._actuators["act_finger_right"]] = self._joint_value(
            "finger_right_slide"
        )

    def command(
        self,
        *,
        x_m: float | None = None,
        y_m: float | None = None,
        z_m: float | None = None,
        gripper_opening_m: float | None = None,
    ) -> None:
        """Set servo targets.  Values outside a joint range are rejected."""

        for name, value, actuator in (
            ("slide_x", x_m, "act_x"),
            ("slide_y", y_m, "act_y"),
            ("slide_z", z_m, "act_z"),
        ):
            if value is None:
                continue
            low, high = self._range(name)
            if not (low <= value <= high):
                raise SimulationError(
                    f"{name} target {value:.4f} m is outside its range "
                    f"[{low:.4f}, {high:.4f}] m"
                )
            self._data.ctrl[self._actuators[actuator]] = float(value)

        if gripper_opening_m is not None:
            if gripper_opening_m < 0.0 or gripper_opening_m > self.scene.finger_open_m:
                raise SimulationError(
                    f"gripper opening {gripper_opening_m:.4f} m is outside "
                    f"[0, {self.scene.finger_open_m:.4f}] m"
                )
            half = float(gripper_opening_m) / 2.0
            self._data.ctrl[self._actuators["act_finger_left"]] = half
            self._data.ctrl[self._actuators["act_finger_right"]] = half

    def step(self, steps: int = 1) -> ObservedState:
        """Advance physical time.  This is the only mutation of world state."""

        if steps < 1:
            raise SimulationError("steps must be a positive integer")
        try:
            self._runtime.step(steps)
        except ValueError as exc:
            raise SimulationError(str(exc)) from exc
        return self.observe()

    @property
    def runtime(self) -> MuJoCoRuntime:
        """The shared lifecycle owner for this task plant."""

        return self._runtime

    def mark_initial_state(self) -> str:
        """Mark the beginning of a trace, including resumed task runs."""

        return self._runtime.mark_initial_state()

    def simulation_trace(self) -> SimulationTrace:
        return self._runtime.trace()

    def step_until(
        self,
        predicate: Callable[[ObservedState], bool],
        *,
        max_steps: int,
        check_every: int = 10,
    ) -> tuple[ObservedState, bool]:
        """Step until ``predicate`` holds or ``max_steps`` is exhausted.

        Returns the final observation and whether the predicate was satisfied.
        This is a closed-loop wait on measured state, not a fixed animation.
        """

        if max_steps < 1:
            raise SimulationError("max_steps must be a positive integer")
        observed = self.observe()
        if predicate(observed):
            return observed, True
        remaining = max_steps
        while remaining > 0:
            chunk = min(check_every, remaining)
            observed = self.step(chunk)
            remaining -= chunk
            if predicate(observed):
                return observed, True
        return observed, False

    # ------------------------------------------------------------------ #
    # Observation
    # ------------------------------------------------------------------ #

    def _geom_name(self, index: int) -> str:
        name = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_GEOM, int(index))
        return name if name is not None else f"geom_{int(index)}"

    def _contacts(self) -> list[ContactSummary]:
        summaries: list[ContactSummary] = []
        force = np.zeros(6, dtype=float)
        for index in range(self._data.ncon):
            contact = self._data.contact[index]
            mujoco.mj_contactForce(self._model, self._data, index, force)
            summaries.append(
                ContactSummary(
                    geom_a=self._geom_name(contact.geom1),
                    geom_b=self._geom_name(contact.geom2),
                    normal_force_n=float(force[0]),
                )
            )
        summaries.sort(key=lambda item: (item.geom_a, item.geom_b))
        return summaries

    def observe(self) -> ObservedState:
        """Read authoritative state out of ``mjData``."""

        bodies: dict[str, BodyState] = {}
        velocity = np.zeros(6, dtype=float)
        for name, index in self._body_ids.items():
            mujoco.mj_objectVelocity(
                self._model,
                self._data,
                mujoco.mjtObj.mjOBJ_BODY,
                index,
                velocity,
                False,
            )
            bodies[name] = BodyState(
                body=name,
                pose=Pose.from_arrays(self._data.xpos[index], self._data.xquat[index]),
                # mj_objectVelocity returns [angular(3), linear(3)].
                angular_velocity_rad_s=(
                    float(velocity[0]),
                    float(velocity[1]),
                    float(velocity[2]),
                ),
                linear_velocity_m_s=(
                    float(velocity[3]),
                    float(velocity[4]),
                    float(velocity[5]),
                ),
            )

        contacts = self._contacts()
        pad_contact = {"finger_left_pad": False, "finger_right_pad": False}
        for item in contacts:
            for pad in pad_contact:
                other = (
                    item.geom_b
                    if item.geom_a == pad
                    else item.geom_a
                    if item.geom_b == pad
                    else None
                )
                if other is not None and other != "table_top":
                    pad_contact[pad] = True

        joints = {name: self._joint_value(name) for name in TRACKED_JOINTS}
        opening = joints["finger_left_slide"] + joints["finger_right_slide"]

        return ObservedState(
            sim_time_s=float(self._data.time),
            step_count=self._runtime.step_count,
            tcp_position_m=(
                joints["slide_x"],
                joints["slide_y"],
                joints["slide_z"],
            ),
            joint_positions_m=joints,
            gripper=GripperState(
                opening_m=opening,
                left_pad_contact=pad_contact["finger_left_pad"],
                right_pad_contact=pad_contact["finger_right_pad"],
            ),
            bodies=bodies,
            contacts=contacts,
        )


__all__ = ["ADAPTER_NAME", "MuJoCoEngine", "SimulationError"]
