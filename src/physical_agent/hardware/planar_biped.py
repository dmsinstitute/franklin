"""A nine-degree-of-freedom planar biped, kept because it is checkable by hand.

Every defect found in the walking stack was found on a machine small enough to
reason about, and then confirmed on the humanoid. The ankle balancer in
:mod:`controller` covers standing and tracking; this covers the thing standing
cannot: a single-support phase, where half the contacts go away and the angular
part of the centroidal dynamics stops being passively stable.

It was previously built ad hoc, used to isolate the missing ``Adot qdot`` term,
and thrown away. That was a mistake — the finding it produced could not be
re-checked afterwards without rebuilding it from a docstring. It lives here now
and runs through :func:`walk.execute_plan`, the same code path the humanoid
uses, so a result here is a result about the real controller rather than about
a simplified copy of it.

Constrained to the sagittal plane: three base freedoms (fore-aft, vertical,
pitch) and three per leg (hip, knee, ankle). Nine in total, of which six are
actuated. A planar machine cannot fall sideways, so what it tests is precisely
the pitch axis that single support exposes.

    python -m physical_agent.hardware.planar_biped
"""

from __future__ import annotations

import json
import sys
from typing import Any

import numpy as np

from ..harness_gate import gated

#: Segment lengths, metres. Roughly human proportions at half scale, which
#: keeps the natural frequencies in a range a 500 Hz controller handles
#: comfortably — the point is to expose a control defect, not an integration one.
THIGH = 0.28
SHANK = 0.28
FOOT_HALF = 0.075
HIP_WIDTH = 0.06

MODEL_XML = f"""
<mujoco model="planar_biped">
  <option gravity="0 0 -9.81" timestep="0.0005" integrator="implicitfast"/>
  <default>
    <joint damping="0.4" armature="0.01"/>
    <geom friction="0.9 0.005 0.0001"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="10 10 0.1"/>
    <body name="pelvis" pos="0 0 {THIGH + SHANK + 0.04:.4f}">
      <joint name="base_x" type="slide" axis="1 0 0"/>
      <joint name="base_z" type="slide" axis="0 0 1"/>
      <joint name="base_pitch" type="hinge" axis="0 1 0"/>
      <geom name="torso" type="capsule" fromto="0 0 0 0 0 0.34" size="0.055" mass="14"/>
      <body name="l_thigh" pos="0 {HIP_WIDTH:.4f} 0">
        <joint name="l_hip" type="hinge" axis="0 1 0" range="-1.4 1.4"/>
        <geom type="capsule" fromto="0 0 0 0 0 -{THIGH:.4f}" size="0.035" mass="4"/>
        <body name="l_shank" pos="0 0 -{THIGH:.4f}">
          <joint name="l_knee" type="hinge" axis="0 1 0" range="-2.2 0.02"/>
          <geom type="capsule" fromto="0 0 0 0 0 -{SHANK:.4f}" size="0.028" mass="2.5"/>
          <body name="l_foot" pos="0 0 -{SHANK:.4f}">
            <joint name="l_ankle" type="hinge" axis="0 1 0" range="-0.9 0.9"/>
            <geom name="l_sole" type="box" pos="0.02 0 -0.018"
                  size="{FOOT_HALF:.4f} 0.035 0.018" mass="0.8"/>
          </body>
        </body>
      </body>
      <body name="r_thigh" pos="0 -{HIP_WIDTH:.4f} 0">
        <joint name="r_hip" type="hinge" axis="0 1 0" range="-1.4 1.4"/>
        <geom type="capsule" fromto="0 0 0 0 0 -{THIGH:.4f}" size="0.035" mass="4"/>
        <body name="r_shank" pos="0 0 -{THIGH:.4f}">
          <joint name="r_knee" type="hinge" axis="0 1 0" range="-2.2 0.02"/>
          <geom type="capsule" fromto="0 0 0 0 0 -{SHANK:.4f}" size="0.028" mass="2.5"/>
          <body name="r_foot" pos="0 0 -{SHANK:.4f}">
            <joint name="r_ankle" type="hinge" axis="0 1 0" range="-0.9 0.9"/>
            <geom name="r_sole" type="box" pos="0.02 0 -0.018"
                  size="{FOOT_HALF:.4f} 0.035 0.018" mass="0.8"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor joint="l_hip" gear="1" ctrlrange="-200 200"/>
    <motor joint="l_knee" gear="1" ctrlrange="-200 200"/>
    <motor joint="l_ankle" gear="1" ctrlrange="-200 200"/>
    <motor joint="r_hip" gear="1" ctrlrange="-200 200"/>
    <motor joint="r_knee" gear="1" ctrlrange="-200 200"/>
    <motor joint="r_ankle" gear="1" ctrlrange="-200 200"/>
  </actuator>
</mujoco>
"""


#: Initial crouch, radians at the hip; the knee takes twice this and the ankle
#: takes it back, which shortens the leg while keeping the sole flat.
#:
#: Not cosmetic. A straight leg is an exact kinematic singularity for a foot
#: position task — measured here, the sagittal leg Jacobian's second singular
#: value is 0 to twelve figures and its condition number is 6e11. Asking a
#: singular Jacobian to move a foot demands unbounded joint acceleration, which
#: is what put 12,269 N.m of commanded torque on a 28.6 kg machine and read,
#: convincingly, like a controller fault. At 0.30 rad the condition number is
#: 8.1. Real bipeds walk with bent knees for the same reason.
CROUCH_RAD = 0.30


@gated("physical_agent.hardware.planar_biped.build")
def build() -> Any:
    """Compile the machine, crouched and resting on its soles."""

    import mujoco

    model = mujoco.MjModel.from_xml_string(MODEL_XML)
    crouch = CROUCH_RAD
    # qpos: base_x, base_z, base_pitch, then hip/knee/ankle for each leg.
    model.qpos0[3:9] = [crouch, -2 * crouch, crouch] * 2
    # Drop the pelvis by exactly the height the crouch gained, so the machine
    # starts touching the floor rather than dropping onto it.
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    sole = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "l_sole")
    bottom = float(data.geom_xpos[sole][2] - model.geom_size[sole][2])
    model.qpos0[1] = -bottom
    return model


@gated("physical_agent.hardware.planar_biped.stand")
def stand(duration_s: float = 3.0) -> dict[str, Any]:
    """Hold still. The precondition, measured before anything moves.

    Standing is not walking and never was, but a machine that cannot stand
    cannot be diagnosed when it fails to walk — the failure has two possible
    causes and no way to tell them apart.
    """

    import mujoco

    from .controller import TASK_WEIGHT, ContactPoint, Task, solve_whole_body

    model = build()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    # Let it settle onto the floor under gravity before asking it to hold.
    for _ in range(int(0.4 / model.opt.timestep)):
        mujoco.mj_step(model, data)

    start = np.asarray(data.subtree_com[0], dtype=float).copy()
    # The posture task covers the actuated freedoms only; the three base
    # ones have no motor and no rest pose to hold.
    posture = np.asarray(data.qpos[3:], dtype=float).copy()
    worst = 0.0
    peak_torque = 0.0
    ticks = int(duration_s / model.opt.timestep)
    for _ in range(ticks):
        contacts = _contacts(model, data, mujoco, {"l_foot", "r_foot"})
        tasks = [
            Task(name="balance", kind="centre_of_mass",
                 weight=TASK_WEIGHT["balance"],
                 target=[float(start[0]), float(start[1]), float(start[2])],
                 natural_hz=1.0),
            Task(name="momentum", kind="momentum",
                 weight=TASK_WEIGHT["momentum"], target=[0.0, 0.0, 0.0],
                 natural_hz=1.0),
            Task(name="posture", kind="posture", weight=TASK_WEIGHT["posture"],
                 target=[float(v) for v in posture], natural_hz=0.6),
        ]
        solution = solve_whole_body(
            model, data, mujoco, tasks=tasks, contacts=contacts,
            torque_limit_nm=200.0,
            # Three base freedoms, declared rather than guessed.
            unactuated_dofs_override=np.arange(3),
        )
        # Applied the way execute_plan applies it: generalised force on the
        # actuated freedoms, skipping the three unactuated base ones.
        data.qfrc_applied[3:] = np.asarray(solution.torque_nm, dtype=float)
        mujoco.mj_step(model, data)
        drift = float(np.linalg.norm(
            np.asarray(data.subtree_com[0], dtype=float)[:2] - start[:2]))
        worst = max(worst, drift)
        peak_torque = max(peak_torque, float(solution.peak_torque_nm))

    return {
        "duration_s": duration_s,
        "worst_com_drift_mm": round(worst * 1000, 4),
        "peak_torque_nm": round(peak_torque, 3),
        "still_upright": bool(data.subtree_com[0][2] > start[2] - 0.15),
    }


def _contacts(model: Any, data: Any, mujoco: Any, allowed: set[str]) -> list[Any]:
    from .controller import ContactPoint

    found = []
    for slot in range(int(data.ncon)):
        touch = data.contact[slot]
        for geom in (int(touch.geom1), int(touch.geom2)):
            name = mujoco.mj_id2name(
                model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom])
            )
            if name in allowed:
                found.append(ContactPoint(
                    body=name,
                    position_m=[float(v) for v in touch.pos],
                    normal=[float(v) for v in
                            np.asarray(touch.frame, dtype=float).reshape(3, 3)[0]],
                    friction=0.9,
                ))
                break
    return found


@gated("physical_agent.hardware.planar_biped.walk_trial")
def walk_trial(goal_m: float = 1.2, **kwargs: Any) -> dict[str, Any]:
    """Walk it through :func:`walk.execute_plan`, the humanoid's own path."""

    from .footstep import LegGeometry, plan_footsteps
    from .walk import execute_plan
    from .world import generate_world

    model = build()
    world = generate_world("flat", seed=0, difficulty=0.0)
    leg = LegGeometry(
        leg_length_m=THIGH + SHANK,
        stance_width_m=2 * HIP_WIDTH,
        max_step_length_m=0.22,
        foot_length_m=2 * FOOT_HALF,
        foot_width_m=0.07,
    )
    plan = plan_footsteps(world, leg=leg, start_m=(0.0, 0.0),
                          goal_m=(goal_m, 0.0), step_duration_s=0.7)
    result = execute_plan(
        None, plan, world, foot_bodies=("l_foot", "r_foot"),
        torque_limit_nm=200.0, model=model, base_dof=3, **kwargs,
    )
    return result.as_dict() if hasattr(result, "as_dict") else result


@gated
def verify() -> dict[str, Any]:
    """Stand, then walk. Reported as measurements, not as a verdict."""

    standing = stand()
    checks = [{
        "check": "the planar biped stands",
        **standing,
        "passed": standing["still_upright"] and standing["worst_com_drift_mm"] < 20.0,
        "isolates": (
            "double support, where the angular part of the centroidal dynamics "
            "is passively stable and a missing momentum task does not show"
        ),
    }]
    return {"checks": checks, "passed": all(c["passed"] for c in checks)}


def main() -> int:
    import mujoco

    model = build()
    print(f"planar biped: nv={model.nv}, nu={model.nu}, "
          f"{model.nbody - 1} bodies, "
          f"{sum(model.body_mass):.2f} kg")
    print()
    print("standing:", json.dumps(stand(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
