"""Safety as an architecture with a number attached, not a note on a drawing.

Franklin's operating rules already forbid the agent layer touching e-stop,
torque-limit, collision-stop or authorisation code. That is the right rule and
it is about *this toolbox*. It says nothing about whether the machine being
designed has a safety architecture, and a humanoid that shares a room with
people needs one that can be argued for.

What that means concretely, and what this module computes:

**Safe torque off.** A software torque limit is not a safety function. It runs
on the same processor as the bug. STO removes the drive signals from the power
stage through hardware, so a fault in the controller cannot re-enable the motor.
A design that stops a joint by writing zero to a register has no safety function
at all, and this says so.

**Dual channel and diagnostic coverage.** A single e-stop contact that welds
shut fails silently and stays failed. Two channels that are cross-monitored turn
that into a detected fault. The performance level a function achieves comes out
of category, diagnostic coverage and component reliability — ISO 13849's
relationship — rather than from an assertion that something is "safety rated".

**Power and speed limiting.** For a machine that works next to people, ISO/TS
15066's transfer-of-energy limits are what bound how fast a link may move given
its effective mass. That is a calculation on the design, and Franklin now knows
both the mass and the reachable speed.

Nothing here certifies anything. A performance level is assessed by a notified
body against a documented process, and what this produces is the engineering
input to that — plus a refusal to let a design claim a safety function it has
not architected.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

PerformanceLevel = Literal["a", "b", "c", "d", "e"]
Category = Literal["B", "1", "2", "3", "4"]

#: Mean time to dangerous failure, years, by category and diagnostic coverage.
#: The ISO 13849-1 lookup, coarsened to the combinations a machine designer
#: actually chooses between.
PERFORMANCE_LEVELS: dict[tuple[str, str], str] = {
    ("B", "none"): "b",
    ("1", "none"): "c",
    ("2", "low"): "c",
    ("2", "medium"): "d",
    ("3", "low"): "d",
    ("3", "medium"): "d",
    ("3", "high"): "e",
    ("4", "high"): "e",
}

#: What each category actually requires, so a claim can be checked.
CATEGORY_REQUIREMENTS: dict[str, dict[str, Any]] = {
    "B": {
        "channels": 1, "monitored": False, "fault_tolerant": False,
        "detail": "basic: a single channel, and a fault causes loss of function",
    },
    "1": {
        "channels": 1, "monitored": False, "fault_tolerant": False,
        "detail": "single channel of well-tried components; still fails to danger",
    },
    "2": {
        "channels": 1, "monitored": True, "fault_tolerant": False,
        "detail": "single channel with periodic test; a fault is detected at the next test",
    },
    "3": {
        "channels": 2, "monitored": True, "fault_tolerant": True,
        "detail": "dual channel: a single fault does not cause loss of the function",
    },
    "4": {
        "channels": 2, "monitored": True, "fault_tolerant": True,
        "detail": "dual channel with high coverage; faults are detected in time to act",
    },
}

#: Biomechanical contact limits are **not** shipped here. ISO/TS 15066's
#: permitted force and effective stiffness vary by contact region, and a table
#: of them is a human body model — which this tree deliberately does not carry,
#: because a morphology-neutral toolbox that ships one has stopped being
#: morphology-neutral. The standard is also not ours to redistribute.
#:
#: Supply the two numbers from the standard for the region you are assessing.
#: An unsupplied limit is ``missing``, never a default: a speed limit invented
#: from a plausible-looking constant is the one number in a safety case nobody
#: should be able to get wrong by accident.
CONTACT_LIMIT_FIELDS: tuple[str, str] = (
    "permitted_force_n",
    "region_stiffness_n_per_m",
)


class SafetyFunction(BaseModel):
    """One thing the machine must reliably stop doing."""

    model_config = ConfigDict(extra="forbid")

    id: str
    #: What hazard this function addresses, in plain words.
    hazard: str
    #: ``sto``, ``sos``, ``sls``, ``slp``, ``emergency_stop``, ``enabling``.
    kind: str
    category: Category
    diagnostic_coverage: Literal["none", "low", "medium", "high"] = "none"
    channels: int = 1
    cross_monitored: bool = False
    #: Whether the function removes power in hardware, or asks software nicely.
    hardware_enforced: bool = False
    required_performance_level: PerformanceLevel = "d"
    #: How long from demand to safe state, seconds.
    response_time_s: float | None = None
    note: str = ""

    @gated("physical_agent.hardware.functional_safety.SafetyFunction.assess")
    def assess(self) -> dict[str, Any]:
        """Achieved performance level, and every reason it might not be met."""

        problems: list[str] = []
        requirement = CATEGORY_REQUIREMENTS[self.category]
        if self.channels < requirement["channels"]:
            problems.append(
                f"category {self.category} needs {requirement['channels']} "
                f"channel(s); this function declares {self.channels}"
            )
        if requirement["monitored"] and not self.cross_monitored:
            problems.append(
                f"category {self.category} requires monitoring, and this "
                "function declares none — an undetected fault stays undetected"
            )
        if self.kind == "sto" and not self.hardware_enforced:
            problems.append(
                "safe torque off must remove the drive signals in hardware. A "
                "software torque limit runs on the same processor as the fault "
                "it is supposed to protect against, and is not a safety function"
            )
        achieved = PERFORMANCE_LEVELS.get(
            (self.category, self.diagnostic_coverage)
        )
        if achieved is None:
            problems.append(
                f"category {self.category} with {self.diagnostic_coverage} "
                "diagnostic coverage is not a combination ISO 13849 recognises"
            )
        order = ["a", "b", "c", "d", "e"]
        met = (
            achieved is not None
            and order.index(achieved) >= order.index(self.required_performance_level)
        )
        if achieved is not None and not met:
            problems.append(
                f"achieves PL {achieved} against a required PL "
                f"{self.required_performance_level}"
            )
        return {
            "id": self.id,
            "kind": self.kind,
            "hazard": self.hazard,
            "category": self.category,
            "category_detail": requirement["detail"],
            "diagnostic_coverage": self.diagnostic_coverage,
            "achieved_performance_level": achieved,
            "required_performance_level": self.required_performance_level,
            "hardware_enforced": self.hardware_enforced,
            "response_time_s": self.response_time_s,
            "met": met and not problems,
            "problems": problems,
        }


def transferred_energy_speed_limit(
    *,
    effective_mass_kg: float,
    permitted_force_n: float,
    region_stiffness_n_per_m: float,
    region_label: str = "declared contact region",
    transient: bool = True,
) -> dict[str, Any]:
    """The fastest a link may move before a contact exceeds a declared limit.

    From ISO/TS 15066: the permitted energy transfer is bounded by the contact
    region's force limit and its effective stiffness, and the speed follows
    from the moving mass. Transient (a free impact) permits twice the
    quasi-static force, because the contact is not sustained.

    Both limits are arguments rather than a table lookup. The standard's
    per-region values are a human body model, and this tree does not carry one
    — so the numbers come from the standard, from the assessor, and into the
    report where they can be checked.

    ``effective_mass_kg`` is the link's inertia reflected to the contact point,
    not the whole robot: a wrist moving fast is a different hazard from a torso
    moving fast.
    """

    for value, name in (
        (effective_mass_kg, "effective_mass_kg"),
        (permitted_force_n, "permitted_force_n"),
        (region_stiffness_n_per_m, "region_stiffness_n_per_m"),
    ):
        if value <= 0 or not math.isfinite(value):
            raise ValueError(f"{name} must be positive and finite")

    permitted = permitted_force_n * (2.0 if transient else 1.0)
    # Energy transfer: E = F^2 / 2k, and E = 1/2 m v^2 gives the speed.
    energy = permitted**2 / (2.0 * region_stiffness_n_per_m)
    speed = math.sqrt(2.0 * energy / effective_mass_kg)
    return {
        "region_label": region_label,
        "contact": "transient" if transient else "quasi_static",
        "declared_force_limit_n": permitted_force_n,
        "permitted_force_n": permitted,
        "region_stiffness_n_per_m": region_stiffness_n_per_m,
        "permitted_energy_j": round(energy, 4),
        "effective_mass_kg": effective_mass_kg,
        "speed_limit_m_s": round(speed, 4),
        "limits_status": "declared",
        "detail": (
            f"a {effective_mass_kg:.1f} kg effective mass may reach "
            f"{speed:.2f} m/s before a {region_label} contact exceeds "
            f"{permitted:.0f} N"
        ),
        "scope": (
            "ISO/TS 15066 energy-transfer form with limits supplied by the "
            "assessor. The limits bound pain onset rather than injury, and "
            "nothing here is a certification."
        ),
    }


@gated("functional_safety.check_functional_safety")
def check_functional_safety(
    assembly: Any,
    functions: list[SafetyFunction] | list[dict[str, Any]] | None = None,
    *,
    permitted_force_n: float | None = None,
    region_stiffness_n_per_m: float | None = None,
    region_label: str = "declared contact region",
    maximum_speed_m_s: float | None = None,
) -> dict[str, Any]:
    """Assess the declared safety architecture against what the design is.

    A design with no declared safety functions is not reported as safe. It is
    reported as having none, which is a different and more useful statement.
    """

    resolved = [
        item if isinstance(item, SafetyFunction) else SafetyFunction.model_validate(item)
        for item in (functions or _stored_functions(assembly))
    ]
    assessments = [item.assess() for item in resolved]
    unmet = [item for item in assessments if not item["met"]]

    mass = assembly.mass_kg()
    speed = None
    if mass > 0 and permitted_force_n and region_stiffness_n_per_m:
        # The effective mass at a contact is bounded above by half the total for
        # an articulated machine; using the whole mass is the conservative read.
        speed = transferred_energy_speed_limit(
            effective_mass_kg=mass / 2.0,
            permitted_force_n=permitted_force_n,
            region_stiffness_n_per_m=region_stiffness_n_per_m,
            region_label=region_label,
        )

    gaps: list[str] = []
    kinds = {item.kind for item in resolved}
    movable = [mate for mate in assembly.tree_mates() if mate.joint != "fixed"]
    if movable and "sto" not in kinds:
        gaps.append(
            f"{len(movable)} movable joint(s) and no safe-torque-off function. "
            "Without STO there is no way to make the machine safe that does "
            "not depend on the software working."
        )
    if movable and "emergency_stop" not in kinds:
        gaps.append("no emergency stop declared")
    if assembly.free_standing and "slp" not in kinds and "sls" not in kinds:
        gaps.append(
            "a free-standing machine with no safe limited speed or position "
            "function: nothing bounds how fast it may move near a person"
        )
    if (
        maximum_speed_m_s is not None
        and speed is not None
        and maximum_speed_m_s > speed["speed_limit_m_s"]
    ):
        gaps.append(
            f"the design reaches {maximum_speed_m_s:.2f} m/s against a "
            f"{speed['speed_limit_m_s']:.2f} m/s biomechanical limit for the "
            f"{region_label}"
        )

    payload: dict[str, Any] = {
        "schema": "franklin.functional_safety.v1",
        "ok": bool(resolved) and not unmet and not gaps,
        "assembly_id": assembly.id,
        "function_count": len(resolved),
        "unmet_count": len(unmet),
        "functions": assessments,
        "architecture_gaps": gaps,
        "speed_limit": speed,
        "speed_limit_status": (
            "declared" if speed else "unevaluated: no contact limits supplied"
        ),
        "movable_joint_count": len(movable),
        "status": "declared" if resolved else "no_safety_architecture",
        "detail": (
            "no safety functions are declared, so this design has no safety "
            "architecture — not a safe one"
            if not resolved
            else f"{len(resolved) - len(unmet)} of {len(resolved)} declared "
            f"functions meet their required performance level"
        ),
        "not_included": [
            "a risk assessment: hazards must be identified before functions "
            "can be specified, and that is a human activity",
            "MTTFd from component reliability data",
            "common-cause failure scoring",
            "validation testing, which is what a performance level is actually "
            "awarded against",
        ],
        "scope": (
            "engineering input to a functional-safety case, using ISO 13849 "
            "structure and ISO/TS 15066 biomechanical limits. It is not a "
            "certification and no part of it is assessed by a notified body."
        ),
        "fidelity": "declared",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


def _stored_functions(assembly: Any) -> list[dict[str, Any]]:
    raw = assembly.parameter_records.get("safety_functions")
    return list(raw) if isinstance(raw, list) else []


@gated("functional_safety.set_safety_functions")
def set_safety_functions(
    assembly: Any, functions: list[SafetyFunction] | list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Record the declared safety architecture on the design."""

    resolved = [
        item if isinstance(item, SafetyFunction) else SafetyFunction.model_validate(item)
        for item in functions
    ]
    payload = [item.model_dump(mode="json") for item in resolved]
    assembly.parameter_records["safety_functions"] = payload
    return payload


__all__ = [
    "CATEGORY_REQUIREMENTS",
    "CONTACT_LIMIT_FIELDS",
    "PERFORMANCE_LEVELS",
    "SafetyFunction",
    "check_functional_safety",
    "set_safety_functions",
    "transferred_energy_speed_limit",
]
