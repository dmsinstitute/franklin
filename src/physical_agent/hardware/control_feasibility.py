"""Can this machine do this task at all? Asked before a controller is trained.

The existing control stack trains a CfC policy on the two-joint finger, reports
zero percent success, and classifies every episode as ``insufficient_authority``
— which is correct and arrives far too late. The finger needs 0.3075 N·m to
hold 3 N at full extension and its actuator provides 0.30. No controller can
close that gap, and no amount of reinforcement learning will find one.

Being short by two and a half percent is what makes it dangerous. A task that
misses by a factor of ten looks broken; one that misses by a fortieth looks
like a tuning problem, and a training budget gets spent proving otherwise.

So this is a *static* check that runs before any policy is created. It answers
one question — is there any admissible actuator command that satisfies the
task's own success condition — and when the answer is no it says which limit
binds and by how much. That converts ten million simulation steps into one
sentence, and it turns the result into the thing Franklin's co-design loop
actually needs: whether the failure is mechanical or control-related.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: How close to a limit still counts as reachable. A task needing exactly the
#: rated torque is not achievable in practice — there is nothing left to
#: regulate with, and any disturbance is unrecoverable.
CONTROL_MARGIN = 0.10


@dataclass
class FeasibilityFinding:
    """One reason a task is or is not achievable on a given machine."""

    name: str
    required: float
    available: float
    unit: str
    satisfied: bool
    detail: str = ""

    @property
    def shortfall(self) -> float:
        return max(self.required - self.available, 0.0)

    @property
    def utilisation(self) -> float:
        return self.required / self.available if self.available else math.inf

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "required": round(self.required, 6),
            "available": round(self.available, 6),
            "unit": self.unit,
            "satisfied": self.satisfied,
            "utilisation": round(self.utilisation, 4),
            "shortfall": round(self.shortfall, 6),
            "detail": self.detail,
        }


@dataclass
class FeasibilityReport:
    """Whether a controller could exist, and what to change if not."""

    robot_id: str
    skill_id: str
    findings: list[FeasibilityFinding] = field(default_factory=list)
    #: ``mechanical`` when a limit binds, ``control`` when nothing does. This
    #: is the field Franklin's co-design loop branches on, and getting it
    #: wrong sends the whole loop after the wrong subsystem.
    failure_class: str = ""
    recommendations: list[str] = field(default_factory=list)
    schema: str = "franklin.control_feasibility.v1"
    physical_validation: bool = False

    @property
    def feasible(self) -> bool:
        return all(item.satisfied for item in self.findings)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "robot_id": self.robot_id,
            "skill_id": self.skill_id,
            "feasible": self.feasible,
            "failure_class": self.failure_class,
            "findings": [item.as_dict() for item in self.findings],
            "recommendations": list(self.recommendations),
            "physical_validation": self.physical_validation,
            "not_included": [
                "dynamics: this is a static admissibility check, so a task "
                "that is statically reachable may still be dynamically hard",
                "the controller itself; a feasible task can still be failed by "
                "a bad policy, which is what training then finds out",
                "friction and backlash, which reduce the usable envelope "
                "further and are not in the rated figures",
            ],
        }

    def render(self) -> str:
        lines = [
            f"{'FEASIBLE' if self.feasible else 'INFEASIBLE'}  "
            f"{self.skill_id} on {self.robot_id}"
        ]
        for item in self.findings:
            mark = "ok " if item.satisfied else "NO "
            lines.append(
                f"  [{mark}] {item.name}: needs {item.required:.4g} "
                f"{item.unit}, has {item.available:.4g} "
                f"({item.utilisation:.0%} used)"
            )
            if item.detail:
                lines.append(f"        {item.detail}")
        if not self.feasible:
            lines.append(f"  failure class: {self.failure_class}")
            for hint in self.recommendations:
                lines.append(f"    - {hint}")
        return "\n".join(lines)


@gated("control_feasibility.check_finger_press")
def check_finger_press(model: Any, goal: Any, *, robot_id: str = "two_joint_finger_v1",
                       skill_id: str = "finger_press") -> FeasibilityReport:
    """Static admissibility of the press task on a two-joint finger.

    Four questions, each closed form:

    * can the tip *reach* the contact point at all;
    * does the position target agree with the force target, given the contact
      stiffness that links them;
    * is there enough joint torque to hold the commanded force at the lever
      arm the geometry forces;
    * is there margin left over to regulate with.
    """

    report = FeasibilityReport(robot_id=robot_id, skill_id=skill_id)

    reach = float(model.link1 + model.link2)
    penetration = float(goal.target_force) / float(model.contact_stiffness)
    contact_x = float(model.surface_x) + penetration
    target_x = float(goal.target_position[0])

    report.findings.append(FeasibilityFinding(
        name="kinematic reach", required=contact_x, available=reach, unit="m",
        satisfied=contact_x <= reach,
        detail=(
            f"holding {goal.target_force:g} N against a "
            f"{model.contact_stiffness:g} N/m surface puts the tip "
            f"{penetration * 1000:.2f} mm past the face at "
            f"x = {model.surface_x:g} m"
        ),
    ))

    disagreement = abs(contact_x - target_x)
    report.findings.append(FeasibilityFinding(
        name="position and force targets agree",
        required=disagreement, available=float(goal.position_tolerance), unit="m",
        satisfied=disagreement <= float(goal.position_tolerance),
        detail=(
            "the contact stiffness ties position to force, so the two targets "
            "are one target stated twice; they must agree within the position "
            "tolerance or no state satisfies both"
        ),
    ))

    # The lever arm is the whole extended finger, because pressing a surface in
    # front of the base is what the task asks for.
    torque_needed = float(goal.target_force) * contact_x
    report.findings.append(FeasibilityFinding(
        name="joint torque to hold the force",
        required=torque_needed, available=float(model.torque_max), unit="N*m",
        satisfied=torque_needed <= float(model.torque_max),
        detail=(
            f"{goal.target_force:g} N at a {contact_x:.4f} m lever from the "
            "proximal joint, with the finger extended to reach the surface"
        ),
    ))

    report.findings.append(FeasibilityFinding(
        name="torque margin to regulate with",
        required=torque_needed * (1.0 + CONTROL_MARGIN),
        available=float(model.torque_max), unit="N*m",
        satisfied=torque_needed * (1.0 + CONTROL_MARGIN) <= float(model.torque_max),
        detail=(
            f"a controller needs headroom above the holding torque or it has "
            f"nothing to reject a disturbance with; {CONTROL_MARGIN:.0%} is the "
            "margin assumed here"
        ),
    ))

    _classify(report, torque_needed, model, goal)
    return report


def _classify(report: FeasibilityReport, torque_needed: float, model: Any,
              goal: Any) -> None:
    """Name the failure class and say what would fix it.

    The distinction Franklin branches on. A binding *limit* is mechanical: the
    body is wrong, and no controller will rescue it. Nothing binding means the
    task is admissible and any failure that follows belongs to the controller,
    the reward, or the training — which is where a training budget is worth
    spending.
    """

    if report.feasible:
        report.failure_class = ""
        return

    binding = [item for item in report.findings if not item.satisfied]
    hard = [i for i in binding if i.name != "torque margin to regulate with"]
    report.failure_class = "insufficient actuator authority" if hard else \
        "no control margin"

    for item in binding:
        if item.name == "joint torque to hold the force":
            needed = item.required * (1.0 + CONTROL_MARGIN)
            softer = float(model.torque_max) / (1.0 + CONTROL_MARGIN) / (
                float(model.surface_x) + float(goal.target_force)
                / float(model.contact_stiffness)
            )
            report.recommendations.append(
                f"mechanical: raise the actuator limit to at least "
                f"{needed:.3f} N*m (currently {model.torque_max:g})"
            )
            report.recommendations.append(
                f"task: lower the target force to about {softer:.2f} N, which "
                f"the present actuator can hold with {CONTROL_MARGIN:.0%} margin"
            )
            report.recommendations.append(
                "mechanical: shorten the finger or move the surface closer; "
                "the lever arm is what turns a modest force into a torque the "
                "joint cannot make"
            )
        elif item.name == "kinematic reach":
            report.recommendations.append(
                "mechanical: the tip cannot reach the contact point; lengthen "
                "the links or move the surface"
            )
        elif item.name == "position and force targets agree":
            report.recommendations.append(
                "task: the position and force targets describe different "
                "states; pick one as primary and derive the other from the "
                "contact stiffness"
            )
        elif item.name == "torque margin to regulate with":
            report.recommendations.append(
                "the task is statically reachable but only at the actuator's "
                "limit, leaving nothing to regulate with; expect a controller "
                "that holds in the nominal case and fails on any disturbance"
            )


def feasibility_evidence(report: FeasibilityReport) -> list[str]:
    """FEL sentences recording the finding, for the world model.

    A feasibility verdict is a fact about the machine and the task, so it
    belongs in the world model rather than in a log — the next attempt at the
    same skill should not have to rediscover it.
    """

    lines: list[str] = []
    for item in report.findings:
        verdict = "satisfies" if item.satisfied else "violates"
        lines.append(
            f"{report.robot_id} {verdict} the {item.name} requirement of "
            f"{report.skill_id}: needs {item.required:.4g} {item.unit}, "
            f"has {item.available:.4g} {item.unit}"
        )
    if not report.feasible:
        lines.append(
            f"{report.skill_id} is not achievable on {report.robot_id} by any "
            f"controller; the failure class is {report.failure_class}"
        )
    return lines


__all__ = [
    "CONTROL_MARGIN",
    "FeasibilityFinding",
    "FeasibilityReport",
    "check_finger_press",
    "feasibility_evidence",
]
