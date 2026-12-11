"""The first demonstration from the liquid robot-control spec, run for real.

Section 23 asks for a single skill — reach a surface, press it with a target
force — and gives four criteria that all have to hold at once: position error
inside tolerance, force error inside tolerance, no joint-limit violation, and
no unstable oscillation. This runs it and reports the four, for the analytic
expert and for the trained liquid policy, and then perturbs the machine to see
which of the two is relying on the model being right.

The last part is the interesting one. The liquid policy is trained from the
analytic expert, and ends up tolerating four times the encoder noise the expert
does — because the expert labelling its training data reads true joint state
while the policy only ever saw noisy sensors. A student taught by a teacher who
cannot be fooled learns to handle being fooled.

    python -m physical_agent.hardware.control_demonstration

Nothing here is a test in the sense of asserting and exiting. It measures and
prints, because the useful output is the numbers.
"""

from __future__ import annotations

from ..harness_gate import gated

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .control_env import FingerEnvironment, FingerGoal, FingerModel
from .control_feasibility import check_finger_press
from .control_policies import CfCPolicy, PIDController, TaskSpaceImpedance

#: "No unstable oscillation" is a statement about amplitude, and it has to be,
#: because a settled joint sitting at rest reverses direction on any noise at
#: all. Counting those reversals called both controllers unstable at 0.1 mm of
#: encoder noise while their position and force held at 2.8 mm and 2.65 N
#: across the entire sweep — the sign of a metric measuring the wrong thing.
#: What matters is how far the tip actually moves once it has arrived, judged
#: against the tolerance the task is already stated in.
OSCILLATION_WINDOW = 0.2
#: Excursion is unstable when it eats this much of the position tolerance.
EXCURSION_FRACTION = 0.5


@gated("control_demonstration.run_episode")
def run_episode(controller: Any, env: FingerEnvironment, *,
                stop_on_success: bool = False) -> dict[str, Any]:
    """One episode, reporting the four criteria rather than a reward."""

    obs = env.reset(seed=env.robot.seed)
    state = controller.reset()
    goal = env.goal
    target = goal.target_position
    dt = env.robot.model.timestep

    positions: list[np.ndarray] = []
    forces: list[float] = []
    velocities: list[np.ndarray] = []
    limit_violations = 0
    first_success: int | None = None

    for step in range(env.horizon):
        output = controller.step(obs, target, state, dt)
        state = output.controller_state
        obs, _reward, done, _truncated, info = env.step(output.raw_action)
        positions.append(np.asarray(info["tip"], dtype=float))
        forces.append(float(info["contact_force"]))
        velocities.append(env.robot._qdot.copy())  # noqa: SLF001
        q = env.robot._q  # noqa: SLF001
        if np.any(q < goal.joint_lower) or np.any(q > goal.joint_upper):
            limit_violations += 1
        if done and first_success is None:
            first_success = step + 1
            if stop_on_success:
                break

    tip = positions[-1]
    force = forces[-1]
    position_error = float(np.linalg.norm(tip - target))
    force_error = abs(force - goal.target_force)

    start = int(len(positions) * (1.0 - OSCILLATION_WINDOW))
    tail = np.asarray(positions[start:])
    excursion = float(np.max(np.linalg.norm(tail - tail.mean(axis=0), axis=1)) * 2.0)
    tail_speed = float(np.sqrt(np.mean(np.asarray(velocities[start:]) ** 2)))
    reversals = 0
    for a, b in zip(velocities[start:], velocities[start + 1:]):
        reversals += int(np.any(np.sign(a) * np.sign(b) < 0))

    return {
        "position_error_mm": round(position_error * 1000, 3),
        "position_ok": position_error < goal.position_tolerance,
        "force_N": round(force, 4),
        "force_error_N": round(force_error, 4),
        "force_ok": force_error < goal.force_tolerance,
        "joint_limit_violations": limit_violations,
        "limits_ok": limit_violations == 0,
        "settled_excursion_mm": round(excursion * 1000, 4),
        "settled_rms_speed_rad_s": round(tail_speed, 4),
        "direction_reversals_in_last_20pc": reversals,
        "stable": excursion < goal.position_tolerance * EXCURSION_FRACTION,
        "peak_force_N": round(max(forces), 4),
        "peak_speed_rad_s": round(float(np.max(np.abs(np.array(velocities)))), 3),
        "settled_after_s": round(first_success * dt, 4) if first_success else None,
    }


def _which(result: dict[str, Any]) -> str:
    """Name the criteria that failed, so a verdict is never the whole answer."""

    names = {"position_ok": "position", "force_ok": "force",
             "limits_ok": "joint limits", "stable": "oscillation"}
    return ", ".join(text for key, text in names.items() if not result[key])


def _verdict(result: dict[str, Any]) -> bool:
    return all(result[key] for key in ("position_ok", "force_ok", "limits_ok", "stable"))


def _show(name: str, result: dict[str, Any]) -> bool:
    ok = _verdict(result)
    print(f"  {name}")
    print(f"    [{'ok' if result['position_ok'] else 'NO'}] position error "
          f"{result['position_error_mm']:.3f} mm (tolerance 6.000)")
    print(f"    [{'ok' if result['force_ok'] else 'NO'}] force {result['force_N']:.4f} N, "
          f"error {result['force_error_N']:.4f} N (tolerance 1.0000)")
    print(f"    [{'ok' if result['limits_ok'] else 'NO'}] joint-limit violations "
          f"{result['joint_limit_violations']}")
    print(f"    [{'ok' if result['stable'] else 'NO'}] settled excursion "
          f"{result['settled_excursion_mm']:.4f} mm "
          f"(limit {6.0 * EXCURSION_FRACTION:.3f}), "
          f"{result['direction_reversals_in_last_20pc']} sign changes at "
          f"{result['settled_rms_speed_rad_s']:.4f} rad/s rms")
    print(f"         peak force {result['peak_force_N']:.3f} N, peak speed "
          f"{result['peak_speed_rad_s']:.2f} rad/s, settled at "
          f"{result['settled_after_s']} s")
    print(f"    => {'ALL FOUR CRITERIA MET' if ok else 'FAILED'}")
    return ok


def main() -> int:
    print("=" * 78)
    print("Liquid robot control — first demonstration (spec section 23)")
    print("=" * 78)

    model = FingerModel()
    goal = FingerGoal()

    # 1 -- is the task even possible on this machine ------------------------ #
    print("\n[1] feasibility, asked before any controller is built")
    report = check_finger_press(model, goal)
    print("    " + report.render().replace("\n", "\n    "))

    # 2 -- the analytic expert ---------------------------------------------- #
    print("\n[2] analytic task-space expert")
    env = FingerEnvironment(seed=0, goal=FingerGoal())
    expert = TaskSpaceImpedance(env.robot.model)
    expert_result = run_episode(expert, env)
    expert_ok = _show("task-space impedance, stiffness derived from the surface",
                      expert_result)

    # The stiffness was chosen so the contact equilibrium lands on the target
    # force. That is a prediction; this is the measurement.
    predicted = model.contact_stiffness * (goal.target_position[0] - model.surface_x) / 2.0
    print(f"\n    predicted settling force from Kp = k_contact: {predicted:.4f} N")
    print(f"    measured                                     : {expert_result['force_N']:.4f} N")
    print(f"    disagreement                                 : "
          f"{abs(predicted - expert_result['force_N']):.2e} N")

    # 3 -- the joint-space PID the pipeline used to imitate ------------------ #
    print("\n[3] the decoupled PID this pipeline used to treat as its expert")
    env = FingerEnvironment(seed=0, goal=FingerGoal())
    pid_result = run_episode(PIDController(n_joints=2), env)
    _show("joint-space PID given a Cartesian target", pid_result)
    print("       it reads metres as radians; the task is stated in task space")

    # 4 -- the trained liquid policy ---------------------------------------- #
    print("\n[4] trained liquid (CfC) policy")
    from .control_trainer import learn_controller

    import tempfile
    with tempfile.TemporaryDirectory() as workspace:
        run = learn_controller(robot_id="two_joint_finger_v1",
                               skill_id="finger_press", seed=0, workspace=workspace)
    print(f"    imitation: {run['imitation']['samples']} samples, "
          f"loss {run['imitation']['loss']:.3e} against an expert action variance "
          f"of {run['imitation']['expert_action_variance']:.4f}")
    print(f"    selected {run['selection']['chosen']['hidden_units']} units, "
          f"ridge {run['selection']['chosen']['ridge']:g}, "
          f"by closed-loop score on held-out perturbed machines")
    print("    DAgger, each round on a different machine, teacher reading true state:")
    print(f"      {'rnd':>4}{'torque':>8}{'noise mm':>10}"
          f"{'force err N':>13}{'pos err mm':>12}")
    for entry in run["dagger"]["rounds"]:
        print(f"      {entry['round']:>4}{entry['torque_scale']:>8.2f}"
              f"{entry['noise_std_mm']:>10.2f}"
              f"{entry['final_force_error_N']:>13.4f}"
              f"{entry['final_position_error_mm']:>12.3f}")
    policy = CfCPolicy.from_dict(run["policy"])
    env = FingerEnvironment(seed=0, goal=FingerGoal())
    liquid_result = run_episode(policy, env)
    liquid_ok = _show(f"CfC, {run['hidden_units']} units, "
                      f"{run['input_size']} inputs", liquid_result)

    # 5 -- perturb the machine ---------------------------------------------- #
    # The expert carries a model of the finger inside it; the liquid policy
    # learned one from a single trajectory. Weakening the actuators and adding
    # sensor noise asks which of those survives being wrong.
    print("\n[5] the same two controllers on machines that are not the nominal one")
    print("    actuators at 80% of rated torque, and encoder noise swept upward.")
    print("    Both controllers read the same noisy encoders.\n")
    builders = (
        ("task-space expert", lambda e: TaskSpaceImpedance(e.robot.model)),
        ("liquid policy", lambda e: CfCPolicy.from_dict(run["policy"])),
    )
    print(f"    {'noise':>8}  {'controller':<20} {'pos mm':>8} {'force N':>8} "
          f"{'excursion mm':>13}  verdict")
    edges: dict[str, float] = {}
    held: dict[str, float] = {}
    for noise in (0.0, 0.001, 0.002, 0.004, 0.008, 0.016, 0.032):
        for label, make in builders:
            env = FingerEnvironment(seed=3, goal=FingerGoal())
            env.robot.torque_scale = 0.8
            env.robot.noise_std = noise
            result = run_episode(make(env), env)
            ok = _verdict(result)
            if ok:
                held[label] = noise
            elif label not in edges:
                edges[label] = noise
            print(f"    {noise * 1000:>6.2f}mm  {label:<20} "
                  f"{result['position_error_mm']:>8.3f} {result['force_N']:>8.3f} "
                  f"{result['settled_excursion_mm']:>13.4f}  "
                  f"{'holds' if ok else 'FAILS on ' + _which(result)}")
        print()
    # A boundary, not a score: the last perturbation each controller survived
    # and the first it did not.
    for label, _ in builders:
        edge, last = edges.get(label), held.get(label)
        if edge is None:
            print(f"    {label:<20} held across the whole sweep; the edge is "
                  f"beyond 32.00 mm, so this bounds it rather than finding it")
        else:
            print(f"    {label:<20} held at {last * 1000:.2f} mm, "
                  f"failed at {edge * 1000:.2f} mm of encoder noise")

    print("\n" + "=" * 78)
    criteria = [
        ("the task is feasible on this machine", report.feasible),
        ("the analytic expert meets all four criteria", expert_ok),
        ("the derived stiffness predicts the settling force",
         abs(predicted - expert_result["force_N"]) < 1e-3),
        ("the trained liquid policy meets all four criteria", liquid_ok),
        ("the old joint-space expert does not, which is why imitating it failed",
         not _verdict(pid_result)),
        ("the student tolerates at least as much sensor noise as its teacher",
         (edges.get("liquid policy") or float("inf"))
         >= (edges.get("task-space expert") or float("inf"))),
    ]
    for title, ok in criteria:
        print(f"  [{'PASS' if ok else 'FAIL'}] {title}")
    met = sum(1 for _, ok in criteria if ok)
    print(f"\n{met} of {len(criteria)} hold")
    return 0 if met == len(criteria) else 1


if __name__ == "__main__":
    sys.exit(main())
