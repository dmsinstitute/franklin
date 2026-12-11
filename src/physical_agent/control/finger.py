"""The two-joint finger of section 23, as a real MuJoCo machine.

Small enough to debug and large enough to exercise the whole architecture:
two actuated joints, a contact surface, and a task — reach a position, touch,
then hold a commanded force — that cannot be done by position control alone.
Force control against an uncertain surface is where a controller's model of
its own dynamics starts to matter, which is the property the rest of this
subsystem exists to test.

The finger is built as MJCF directly rather than through the assembly
compiler. That is a deliberate scope choice for the first demonstration: the
compiler brings mass properties, bearings and fasteners, none of which change
the control problem, and all of which would make this file about assembly
instead of about control. A later robot adapter should wrap
`compile_articulated` so any Franklin machine can be driven; the interface it
has to satisfy is `ControllableRobot`, and nothing in the controller, the
observation builder or the safety filter knows what a finger is.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..harness_gate import gated
from .interfaces import (ActuatorDefinition, ControllableRobot,
                         RobotDefinition, RobotObservation, SafetyResult,
                         SafetyViolation)

__all__ = ["FingerRobot", "finger_definition", "FINGER_MJCF"]

#: Height of the pivot above the world origin. The surface pad is centred
#: on it, so the fingertip's arc actually crosses the thing it presses.
BASE_Z = 0.080

#: Proximal and distal link lengths, metres.
LINK_A = 0.060
LINK_B = 0.045

#: Peak and continuous torque per joint.
#:
#: Sized against the link inertia rather than picked. A 45 mm finger link is
#: about 2.4e-5 kg*m^2 including armature, so 0.9 N*m is 37,000 rad/s^2 — the
#: joint crosses its own declared speed limit in under a millisecond and the
#: safety filter latches a runaway stop before the controller has done anything.
#: An actuator that cannot be commanded without tripping the machine's own
#: limits is not a hard control problem, it is an inconsistent machine.
#:
#: The lower bound comes from the task. Pressing F newtons at the fingertip
#: needs about F * 0.036 N*m at each joint, so a 2.5 N press wants 0.09 N*m and
#: 0.10 N*m peak left the finger unable to reach its own commanded force. Peak
#: torque, joint damping and the force target are one sizing problem, not three
#: independent constants.
PEAK_TORQUE_NM = 0.25
CONTINUOUS_TORQUE_NM = 0.10

FINGER_MJCF = """
<mujoco model="two_joint_finger">
  <compiler angle="radian"/>
  <option timestep="{timestep:.6g}" gravity="0 0 -9.80665"
          integrator="implicitfast" cone="elliptic" impratio="10"/>
  <default>
    <joint type="hinge" axis="0 1 0" limited="true" damping="{damping:.6g}"
           armature="{armature:.6g}"/>
    <!-- Links do not collide. The task is about what the FINGERTIP does to
         the surface; a link intersecting the pad is a modelling artefact that
         would silently shrink the reachable set. -->
    <geom type="capsule" size="0.006" density="1200" contype="0" conaffinity="0"
          friction="{friction:.6g} 0.02 0.001"/>
  </default>
  <worldbody>
    <light name="key" pos="0 -0.3 0.5" dir="0 0.4 -1"/>
    <!-- The surface the finger presses. Its x position is randomised, so a
         controller cannot learn one trajectory and must actually find the
         contact. -->
    <!-- Centred on the base height, not on the world origin. The pad used to
         sit at z=0 spanning +/-50 mm while the finger pivots at z=80 mm and
         sweeps a 105 mm arc about it: the tip passed clean over the top and no
         gain could have made contact. A task the plant makes impossible reads
         exactly like a controller that cannot do it. -->
    <body name="surface" pos="{surface_x:.6g} 0 {base_z:.6g}">
      <geom name="surface_pad" type="box" size="0.004 0.03 0.07"
            contype="1" conaffinity="1"
            friction="{friction:.6g} 0.02 0.001" rgba="0.45 0.42 0.38 1"/>
    </body>
    <body name="base" pos="0 0 {base_z:.6g}">
      <body name="proximal">
        <joint name="joint_a" range="{a_lo:.6g} {a_hi:.6g}"/>
        <geom name="link_a" fromto="0 0 0 {link_a:.6g} 0 0"/>
        <body name="distal" pos="{link_a:.6g} 0 0">
          <joint name="joint_b" range="{b_lo:.6g} {b_hi:.6g}"/>
          <geom name="link_b" fromto="0 0 0 {link_b:.6g} 0 0"/>
          <body name="tip" pos="{link_b:.6g} 0 0">
            <geom name="fingertip" type="sphere" size="0.008" density="1400"
                  contype="1" conaffinity="1"
                  friction="{friction:.6g} 0.02 0.001" rgba="0.82 0.84 0.86 1"/>
            <site name="tip_site" pos="0 0 0" size="0.002"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="motor_a" joint="joint_a" gear="1" ctrllimited="true"
           ctrlrange="{neg_peak:.6g} {peak:.6g}"/>
    <motor name="motor_b" joint="joint_b" gear="1" ctrllimited="true"
           ctrlrange="{neg_peak:.6g} {peak:.6g}"/>
  </actuator>
  <sensor>
    <force name="tip_force" site="tip_site"/>
  </sensor>
</mujoco>
"""

JOINT_A_RANGE = (-0.35, 1.40)
JOINT_B_RANGE = (-0.10, 1.75)


def finger_definition() -> RobotDefinition:
    """The finger's envelope, as the safety filter and builders read it."""

    return RobotDefinition(
        robot_id="two_joint_finger",
        joint_names=("joint_a", "joint_b"),
        actuators=(
            ActuatorDefinition("motor_a", "torque", -PEAK_TORQUE_NM,
                               PEAK_TORQUE_NM, maximum_rate=2.0,
                               continuous=CONTINUOUS_TORQUE_NM),
            ActuatorDefinition("motor_b", "torque", -PEAK_TORQUE_NM,
                               PEAK_TORQUE_NM, maximum_rate=2.0,
                               continuous=CONTINUOUS_TORQUE_NM),
        ),
        joint_lower_rad=np.array([JOINT_A_RANGE[0], JOINT_B_RANGE[0]]),
        joint_upper_rad=np.array([JOINT_A_RANGE[1], JOINT_B_RANGE[1]]),
        joint_velocity_limit=np.array([12.0, 12.0]),
        contact_bodies=("fingertip",),
        metadata={"link_a_m": LINK_A, "link_b_m": LINK_B,
                  "peak_torque_nm": PEAK_TORQUE_NM,
                  "continuous_torque_nm": CONTINUOUS_TORQUE_NM},
    )


class FingerRobot(ControllableRobot):
    """A MuJoCo two-joint finger behind the ``ControllableRobot`` interface.

    Physical parameters are constructor arguments rather than constants so the
    training environment can randomise them. A controller trained against one
    exact friction and one exact surface position has learned that simulator,
    not the task.
    """

    def __init__(self, *, timestep: float = 0.002, friction: float = 0.9,
                 damping: float = 0.050, armature: float = 2.0e-5,
                 surface_x: float = 0.082,
                 temperature_ambient_c: float = 24.0) -> None:
        import mujoco

        self.definition = finger_definition()
        self.timestep = float(timestep)
        self.surface_x = float(surface_x)
        self._ambient = float(temperature_ambient_c)
        xml = FINGER_MJCF.format(
            timestep=timestep, damping=damping, armature=armature,
            friction=friction, surface_x=surface_x,
            link_a=LINK_A, link_b=LINK_B,
            a_lo=JOINT_A_RANGE[0], a_hi=JOINT_A_RANGE[1],
            b_lo=JOINT_B_RANGE[0], b_hi=JOINT_B_RANGE[1],
            peak=PEAK_TORQUE_NM, neg_peak=-PEAK_TORQUE_NM,
            base_z=BASE_Z)
        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self._temperature = np.full(2, self._ambient)
        self._elapsed = 0.0

    # -------------------------------------------------------------- #

    def reset(self, seed: int | None = None) -> RobotObservation:
        self._mujoco.mj_resetData(self.model, self.data)
        # Curled, so the fingertip starts on the NEAR side of the surface.
        #
        # The old start (distal joint near 0.25 rad) left the tip extended to
        # 102 mm with the wall at 84 mm: the finger began past its own target
        # and spent every episode pressing the back face of the surface, which
        # the force sensor reported as a real but tiny contact. A task whose
        # initial condition is on the wrong side of the workpiece cannot be
        # rescued by any controller.
        if seed is not None:
            rng = np.random.default_rng(seed)
            self.data.qpos[:] = rng.uniform([-0.05, 1.50], [0.10, 1.70])
        else:
            self.data.qpos[:] = np.array([0.0, 1.60])
        self._mujoco.mj_forward(self.model, self.data)
        self._temperature = np.full(2, self._ambient)
        self._elapsed = 0.0
        return self.observe()

    def observe(self) -> RobotObservation:
        contact = self._tip_contact_force()
        return RobotObservation(
            joint_positions=np.array(self.data.qpos[:2], dtype=np.float64),
            joint_velocities=np.array(self.data.qvel[:2], dtype=np.float64),
            # Applied torque, which is what a current sensor reports. Not the
            # constraint force the solver computed, which no real machine can
            # see.
            joint_torques=np.array(self.data.ctrl[:2], dtype=np.float64),
            actuator_temperatures=self._temperature.copy(),
            contact_forces=np.array([contact], dtype=np.float64),
            inertial_state=np.array(self.tip_position(), dtype=np.float64),
            task_features=np.array([self.surface_x], dtype=np.float64),
            timestamp=self._elapsed)

    def apply_action(self, action: SafetyResult) -> None:
        """Step the plant. Takes a filtered result and nothing else."""

        if not isinstance(action, SafetyResult):
            raise SafetyViolation(
                "apply_action takes a SafetyResult. A raw array here would be "
                "a command that never passed the filter, which is the one "
                "thing the interface exists to prevent.")
        self.data.ctrl[:2] = action.safe_action
        self._mujoco.mj_step(self.model, self.data)
        self._elapsed += self.timestep
        self._update_temperature(action.safe_action)

    # -------------------------------------------------------------- #

    def tip_position(self) -> tuple[float, float]:
        """Fingertip x and z, from the joint angles.

        Closed form rather than read from the simulator, because the same
        expression has to run on hardware where there is no simulator to ask.
        """

        a, b = float(self.data.qpos[0]), float(self.data.qpos[1])
        x = LINK_A * math.cos(a) + LINK_B * math.cos(a + b)
        z = BASE_Z + LINK_A * math.sin(a) + LINK_B * math.sin(a + b)
        return (x, z)

    def _tip_contact_force(self) -> float:
        """Normal force between the fingertip and the surface, newtons."""

        total = 0.0
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            names = {
                self._mujoco.mj_id2name(self.model,
                                        self._mujoco.mjtObj.mjOBJ_GEOM, g)
                for g in (contact.geom1, contact.geom2)}
            if "fingertip" in names and "surface_pad" in names:
                wrench = np.zeros(6)
                self._mujoco.mj_contactForce(self.model, self.data, index,
                                             wrench)
                total += abs(float(wrench[0]))
        return total

    def _update_temperature(self, torque: np.ndarray) -> None:
        """First-order thermal rise from I^2R, with Newtonian cooling.

        Crude, and honest about it: the point is that a policy which parks at
        peak torque gets derated by the safety filter, so the thermal path has
        to exist and move. The coefficients are declared, not measured.
        """

        continuous = np.array([a.continuous or 1.0
                               for a in self.definition.actuators])
        # Rise proportional to the square of the overload ratio.
        load = (np.abs(torque) / np.maximum(continuous, 1e-9)) ** 2
        rise = 42.0 * load * self.timestep
        cool = 0.18 * (self._temperature - self._ambient) * self.timestep
        self._temperature = self._temperature + rise - cool


@gated("control.describe_finger")
def describe(robot: FingerRobot) -> dict[str, Any]:
    """What this machine is, in the numbers a controller has to respect."""

    definition = robot.definition
    return {
        "schema": "franklin.control.robot.v1",
        "robot_id": definition.robot_id,
        "joints": list(definition.joint_names),
        "actuators": [
            {"id": a.actuator_id, "mode": a.control_mode,
             "peak_nm": a.maximum, "continuous_nm": a.continuous,
             "max_rate_nm_s": a.maximum_rate}
            for a in definition.actuators],
        "joint_range_rad": [list(map(float, definition.joint_lower_rad)),
                            list(map(float, definition.joint_upper_rad))],
        "reach_m": LINK_A + LINK_B,
        "surface_x_m": robot.surface_x,
        "timestep_s": robot.timestep,
        "detail": (
            f"two-joint finger, {LINK_A * 1000:.0f}+{LINK_B * 1000:.0f} mm, "
            f"{PEAK_TORQUE_NM:.2f} N*m peak and "
            f"{CONTINUOUS_TORQUE_NM:.2f} N*m continuous per joint"),
    }
