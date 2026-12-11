"""The baseline the learned controller has to beat.

Phase 1 of the spec calls for a PID baseline, and the reason is not that PID
is a good controller for this task — it is that a learned policy with no
baseline is unfalsifiable. "The liquid controller reached the target" means
nothing without "and the two-line classical controller reached it in 0.4 s
using half the energy". Section 24 is explicit that the liquid architecture is
kept only if it wins on efficiency, robustness, adaptability or transfer, and
that comparison needs an opponent that exists before the champion does.

Two modes, because the finger task has two regimes and one gain set cannot
serve both:

*Free space* — position control on the tip. The surface is not touched, the
contact force is zero, and the job is to get somewhere.

*Contact* — force control through the joints. Position feedback here fights
the surface: the tip cannot reach the commanded point because something solid
is in the way, so a position loop winds up and presses harder and harder. The
switch is on measured contact, not on commanded position, because whether the
finger is touching is a fact about the world rather than about the plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..harness_gate import gated
from .interfaces import (ControllerState, ControlOutput, RobotController,
                         RobotDefinition)
from .spaces import ActionMapper

__all__ = ["PIDGains", "FingerPID"]


@dataclass(frozen=True)
class PIDGains:
    """Gains for both regimes.

    Hand-tuned against this finger and honest about it: these are `declared`
    values, not the output of any tuning procedure Franklin ran. A different
    finger needs different numbers, which is one of the arguments for learning
    the controller instead.
    """

    #: Joint-space stiffness and damping, N*m per rad and per rad/s.
    position_p: float = 0.15
    position_d: float = 0.010
    position_i: float = 0.05
    #: Newtons of commanded push per newton of force error. Near unity,
    #: because the loop's output IS a force and the integral carries the
    #: steady state.
    force_p: float = 0.85
    force_i: float = 4.0
    #: Contact below this is treated as free space, in newtons. Above the
    #: sensor's own noise floor, or the controller chatters between regimes.
    contact_threshold_n: float = 0.15
    #: Integrator clamp, in normalised action units. Without it, a target the
    #: finger cannot reach — the usual case in contact — winds the integrator
    #: to whatever the loop runs long enough to accumulate.
    integral_limit: float = 0.05
    #: Separate clamp, in newtons: the position integral is in N*m and
    #: sharing one number silently applied a torque limit to a force.
    force_integral_limit: float = 3.0


class FingerPID(RobotController):
    """Position-then-force control for the two-joint finger.

    Uses the analytic Jacobian rather than a numerical one. For two links it
    is three lines, it is exact, and it is the same expression that would run
    on the hardware — a finite-difference Jacobian would need a plant to
    perturb, which a real finger does not have.
    """

    def __init__(self, definition: RobotDefinition, mapper: ActionMapper, *,
                 gains: PIDGains | None = None,
                 link_a: float = 0.060, link_b: float = 0.045,
                 base_z: float = 0.080) -> None:
        self.definition = definition
        self.mapper = mapper
        self.gains = gains or PIDGains()
        self.link_a = link_a
        self.link_b = link_b
        self.base_z = base_z
        self._integral = np.zeros(definition.actuator_count)
        self._force_integral = 0.0

    def reset(self) -> ControllerState:
        self._integral = np.zeros(self.definition.actuator_count)
        self._force_integral = 0.0
        # Hidden state is empty: a PID's memory is its integrator, which lives
        # on the object. The field exists so the interface is the same one a
        # recurrent policy satisfies.
        return ControllerState(hidden_state=np.zeros(0), elapsed_time=0.0)

    # -------------------------------------------------------------- #

    def _jacobian(self, angles: np.ndarray) -> np.ndarray:
        """d(tip x, tip z) / d(joint a, joint b)."""

        a, b = float(angles[0]), float(angles[1])
        sa, ca = math.sin(a), math.cos(a)
        sab, cab = math.sin(a + b), math.cos(a + b)
        return np.array([
            [-self.link_a * sa - self.link_b * sab, -self.link_b * sab],
            [self.link_a * ca + self.link_b * cab, self.link_b * cab],
        ])

    def _tip(self, angles: np.ndarray) -> np.ndarray:
        a, b = float(angles[0]), float(angles[1])
        return np.array([
            self.link_a * math.cos(a) + self.link_b * math.cos(a + b),
            self.base_z + self.link_a * math.sin(a) + self.link_b * math.sin(a + b),
        ])

    def _pose_for_reach(self, target_x: float) -> np.ndarray:
        """Joint angles that put the tip at ``target_x``, proximal joint level.

        The two-link inverse kinematics is closed form, and the redundancy is
        resolved the simplest way that stays inside the joint limits: hold the
        proximal joint at zero and use the distal one to set reach. Solving for
        the tip at the pivot height instead needs a proximal angle of -0.50 rad,
        which is outside this finger's -0.35 stop — a target the mechanism
        cannot adopt reads as a controller that will not converge.
        """

        # With the proximal joint held at zero the tip's x is simply
        # L1 + L2*cos(distal). Solving the general two-link problem instead
        # gives the RADIAL distance, and those agree only when the tip is at
        # pivot height — which it is not. That mismatch commanded a pose whose
        # tip was 11 mm short of the wall, so the finger never made contact and
        # the integrator drove it into its own stop looking for one.
        cosine = (target_x - self.link_a) / self.link_b
        distal = math.acos(float(np.clip(cosine, -1.0, 1.0)))
        lower = self.definition.joint_lower_rad
        upper = self.definition.joint_upper_rad
        return np.clip(np.array([0.0, distal]), lower, upper)

    def step(self, observation: np.ndarray, target: np.ndarray,
             state: ControllerState, delta_time: float) -> ControlOutput:
        # The layout is fixed by ObservationBuilder; these are its first three
        # groups plus the contact channel.
        angles = observation[0:2]
        rates = observation[2:4]
        contact = float(observation[8])
        target_x = float(target[0])
        target_force = float(target[1])

        jacobian = self._jacobian(angles)
        touching = contact > self.gains.contact_threshold_n

        if not touching:
            # Free space: joint-space PD onto an inverse-kinematic pose.
            #
            # Not Jacobian-transpose Cartesian control, which was tried and is
            # the wrong baseline for this arm. Near full extension the tip
            # moves 6.7 mm per radian of the distal joint, so a sane Cartesian
            # stiffness produces about a milli-newton-metre and the finger sits
            # still while the loop reports a large error. Joint space has no
            # such conditioning problem: the same gain means the same thing at
            # every pose.
            wanted = self._pose_for_reach(target_x)
            error = wanted - angles
            command = (self.gains.position_p * error
                       - self.gains.position_d * rates)
            self._integral = np.clip(
                self._integral + self.gains.position_i * error * delta_time,
                -self.gains.integral_limit, self.gains.integral_limit)
            command = command + self._integral
            self._force_integral = 0.0
        else:
            # Contact: regulate the measured normal force. The tip cannot move
            # to fix a force error, so the loop acts along the contact normal
            # through the transpose and never asks for a position.
            error = target_force - contact
            self._force_integral = float(np.clip(
                self._force_integral + self.gains.force_i * error * delta_time,
                -self.gains.force_integral_limit,
                self.gains.force_integral_limit))
            push = self.gains.force_p * error + self._force_integral
            command = jacobian.T @ np.array([push, 0.0])
            command = command - self.gains.position_d * 0.5 * rates
            self._integral *= 0.0

        normalised = self.mapper.to_normalised(command)
        return ControlOutput(
            raw_action=normalised,
            controller_state=state.with_time(delta_time),
            # A classical loop has no opinion about whether it is in
            # distribution. Reporting 1.0 would be a claim; the regime is what
            # it actually knows.
            confidence=1.0 if not touching else 0.9)


@gated("control.describe_pid")
def describe(controller: FingerPID) -> dict[str, Any]:
    gains = controller.gains
    return {
        "schema": "franklin.control.baseline.v1",
        "kind": "pid",
        "robot_id": controller.definition.robot_id,
        "gains": {"position_p": gains.position_p, "position_d": gains.position_d,
                  "position_i": gains.position_i, "force_p": gains.force_p,
                  "force_i": gains.force_i},
        "evidence": "declared",
        "detail": ("hand-tuned two-regime PID; gains are declared, not the "
                   "product of a tuning procedure Franklin ran"),
    }
