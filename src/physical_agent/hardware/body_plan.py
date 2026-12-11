"""Proposing a body plan. The half of "builder" that was the user's job.

Franklin has two morphology modules and neither proposes a morphology, which is
deliberate and stated twice. :mod:`morphology` turns agent-supplied segment
lengths into acceptance requirements — "Missing evidence stays missing; nothing
here invents a standard figure or joint count." :mod:`morphology_synthesis`
expands a functional graph into geometry — "There is no morphology table here.
A body, arm, walking machine... is the graph supplied by the caller."

Both are right to refuse. A compiler that knew about humanoids could not also
build a gantry, and the neutrality is why one pipeline serves both. But between
them there was nothing, and the consequence was concrete: every length, mass
and joint of a humanoid was typed by hand, so Franklin's contribution began
only after every decision that determines whether the machine can work had
already been made. The loop ran backwards.

This closes it from the other side. It holds the body table the other two
correctly refuse to hold, and it emits a ``FunctionalMorphologySpec`` — the
same source program a human would have authored — so the existing synthesizer,
compiler, and every checker downstream are unchanged and can still be handed a
hand-written graph instead. Nothing here is load-bearing for any other
morphology; a gantry never imports it.

Where the numbers come from
---------------------------
Segment lengths as fractions of stature, and segment masses as fractions of
body mass, are among the most thoroughly measured quantities in biomechanics:
Drillis and Contini for the lengths, Dempster's series as tabulated by Winter
for the masses and radii of gyration. They are factual constants, replicated
for seventy years.

They are a starting point, not an answer. A robot carries batteries in its
torso, concentrates actuator mass at the joints instead of distributing muscle
along the limb, and usually needs a bigger foot because it has no ankle
reflexes. So the anthropometric fractions are applied and then corrected by
*named* adjustments, each with its reason, and every segment reports whether it
is anthropometric or corrected.

What it produces besides geometry
---------------------------------
The static joint torques the proposed body implies, at a declared worst-case
pose. That is the number that picks an actuator, and producing it before
anything is drawn is what makes this a proposal rather than a shape. Handed to
:mod:`legged_duty`, it closes the chain from "how tall is it" to "will these
motors survive walking".

What is not here
----------------
No structural sizing: segments are hollow members with a mass, not stressed
ones, so an assembly FEA still has to be run on anything load-bearing. No
optimisation over the proportions — :mod:`optimise` does that, and this is the
starting point such a search would move.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: Segment lengths as a fraction of standing height (Drillis and Contini).
SEGMENT_LENGTH_FRACTION: dict[str, float] = {
    "head_neck": 0.130,
    "torso": 0.288,
    "upper_arm": 0.186,
    "forearm": 0.146,
    "hand": 0.108,
    "thigh": 0.245,
    "shank": 0.246,
    "foot_length": 0.152,
    "foot_height": 0.039,
    "shoulder_width": 0.259,
    "hip_width": 0.191,
}

#: Segment mass as a fraction of total body mass, per side where paired
#: (Dempster, as tabulated by Winter). These sum to 1.0 with both sides
#: counted, which :func:`verify` checks rather than assumes.
SEGMENT_MASS_FRACTION: dict[str, float] = {
    "head_neck": 0.081,
    "torso": 0.497,
    "upper_arm": 0.028,
    "forearm": 0.016,
    "hand": 0.006,
    "thigh": 0.100,
    "shank": 0.0465,
    "foot": 0.0145,
}

#: Which segments exist twice.
PAIRED: frozenset[str] = frozenset(
    {"upper_arm", "forearm", "hand", "thigh", "shank", "foot"}
)

#: Radius of gyration about the segment's own centre of mass, as a fraction of
#: segment length. What turns a mass into an inertia without a solid model.
RADIUS_OF_GYRATION: dict[str, float] = {
    "head_neck": 0.495, "torso": 0.500, "upper_arm": 0.322, "forearm": 0.303,
    "hand": 0.297, "thigh": 0.323, "shank": 0.302, "foot": 0.475,
}

#: Centre of mass along the segment from its proximal end, as a fraction.
COM_FRACTION: dict[str, float] = {
    "head_neck": 0.500, "torso": 0.500, "upper_arm": 0.436, "forearm": 0.430,
    "hand": 0.506, "thigh": 0.433, "shank": 0.433, "foot": 0.500,
}

#: A robot is not a person. Named corrections, each with its reason.
ROBOT_CORRECTIONS: dict[str, tuple[float, str]] = {
    "torso_mass": (
        1.15,
        "batteries and computing live in the torso, which a cadaver series "
        "does not account for",
    ),
    "foot_length": (
        1.25,
        "a bigger foot buys support polygon, which a machine without ankle "
        "reflexes needs more than a person does",
    ),
    "thigh_mass": (
        1.20,
        "hip and knee actuators sit at the top of the thigh rather than being "
        "distributed as muscle",
    ),
    "shank_mass": (
        0.85,
        "less distal mass than a leg: swinging it is what costs energy and "
        "what the knee actuator has to accelerate",
    ),
}

#: Reference machine for the mass scaling: a 1.60 m biped at 18 kg. Roughly a
#: third of human areal density, which is what a structure of aluminium and
#: voids rather than muscle and bone comes to.
REFERENCE_HEIGHT_M = 1.60
REFERENCE_MASS_KG = 18.0

BodyPlan = Literal["humanoid", "biped_no_arms"]

GRAVITY = 9.80665


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class Segment(BaseModel):
    """One proposed body segment."""

    model_config = ConfigDict(extra="forbid")

    name: str
    length_m: float
    mass_kg: float
    #: About the segment's own centre of mass, about the swing axis.
    inertia_kg_m2: float
    com_from_proximal_m: float
    paired: bool = False
    provenance: str = "anthropometric"


class JointTorque(BaseModel):
    """Static torque a joint has to hold, and where it came from."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    static_nm: float
    #: With the dynamic factor applied. What actually sizes the actuator.
    sizing_nm: float
    moment_arm_m: float
    supported_mass_kg: float
    note: str = ""


class BodyProposal(BaseModel):
    """A proposed body, and what it will demand of its actuators."""

    model_config = ConfigDict(extra="forbid")

    plan: str
    height_m: float
    total_mass_kg: float
    segments: list[Segment] = Field(default_factory=list)
    joint_torques: list[JointTorque] = Field(default_factory=list)
    #: Standing centre-of-mass height. Sets the inverted pendulum and therefore
    #: everything about the balance problem.
    com_height_m: float = 0.0
    leg_length_m: float = 0.0
    foot_length_m: float = 0.0
    stance_width_m: float = 0.0
    #: sqrt(h/g): how long the machine has before a lean becomes a fall.
    pendulum_time_constant_s: float = 0.0
    #: Largest lean the ankle alone can recover, degrees.
    ankle_recovery_deg: float = 0.0
    dynamic_factor: float = 2.5
    corrections_applied: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    physical_validation: bool = False

    def segment(self, name: str) -> Segment:
        for item in self.segments:
            if item.name == name:
                return item
        raise KeyError(name)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["not_included"] = [
            "structural sizing: segments are members with a mass, not stressed "
            "ones; run an assembly FEA on anything load-bearing",
            "actuator and harness placement, which changes the mass "
            "distribution these proportions assume",
            "any optimisation over the proportions — this is the starting "
            "point a search would move, not the end of one",
            "the fractions are human, and a machine differs from a person in "
            "ways only the named corrections capture",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload


@gated("physical_agent.hardware.body_plan.propose")
def propose(
    *,
    height_m: float = 1.60,
    total_mass_kg: float | None = None,
    plan: BodyPlan = "humanoid",
    payload_kg: float = 0.0,
    dynamic_factor: float = 2.5,
    apply_robot_corrections: bool = True,
) -> BodyProposal:
    """Propose a body for a target height, and say what it will demand.

    ``total_mass_kg`` defaults to a density-scaled estimate rather than a human
    mass: a robot at 1.6 m is not 60 kg because it is not made of water. Mass
    scales with height cubed from the reference machine, which is the right law
    for a geometrically similar structure — and the reason a large legged
    machine is a far harder problem than a small one, since torque then scales
    with height to the fourth.
    """

    if height_m <= 0.2:
        raise ValueError(
            "a height below 200 mm is outside the range these proportions were "
            "measured over; the fractions are not scale-free below the size of "
            "the smallest subject"
        )

    warnings: list[str] = []
    if total_mass_kg is None:
        total_mass_kg = REFERENCE_MASS_KG * (height_m / REFERENCE_HEIGHT_M) ** 3
    structural_mass = float(total_mass_kg)

    corrections: dict[str, str] = {}
    segments: list[Segment] = []

    for name, mass_fraction in SEGMENT_MASS_FRACTION.items():
        if plan == "biped_no_arms" and name in {"upper_arm", "forearm", "hand"}:
            continue
        length = SEGMENT_LENGTH_FRACTION[
            "foot_length" if name == "foot" else name
        ] * height_m
        mass = mass_fraction * structural_mass
        provenance = "anthropometric"

        if apply_robot_corrections:
            key = f"{name}_mass"
            if key in ROBOT_CORRECTIONS:
                factor, reason = ROBOT_CORRECTIONS[key]
                mass *= factor
                corrections[key] = f"x{factor:.2f}: {reason}"
                provenance = "anthropometric, corrected"
            if name == "foot":
                factor, reason = ROBOT_CORRECTIONS["foot_length"]
                length *= factor
                corrections["foot_length"] = f"x{factor:.2f}: {reason}"
                provenance = "anthropometric, corrected"

        gyration = RADIUS_OF_GYRATION[name] * length
        segments.append(
            Segment(
                name=name,
                length_m=length,
                mass_kg=mass,
                inertia_kg_m2=mass * gyration**2,
                com_from_proximal_m=COM_FRACTION[name] * length,
                paired=name in PAIRED,
                provenance=provenance,
            )
        )

    by_name = {item.name: item for item in segments}
    assembled = sum(item.mass_kg * (2 if item.paired else 1) for item in segments)
    if apply_robot_corrections and structural_mass > 0:
        drift = assembled / structural_mass - 1.0
        if abs(drift) > 0.02:
            corrections["mass_closure"] = (
                f"the corrections move the total by {drift:+.1%}; the reported "
                "mass is the sum of the corrected segments, not the target"
            )

    leg = by_name["thigh"].length_m + by_name["shank"].length_m
    foot_height = SEGMENT_LENGTH_FRACTION["foot_height"] * height_m
    hip_height = leg + foot_height
    torso = by_name["torso"]

    # Standing centre of mass: the mass-weighted height of every segment.
    heights = {
        "foot": foot_height / 2.0,
        "shank": foot_height + by_name["shank"].com_from_proximal_m,
        "thigh": foot_height
        + by_name["shank"].length_m
        + by_name["thigh"].com_from_proximal_m,
        "torso": hip_height + torso.com_from_proximal_m,
        "head_neck": hip_height
        + torso.length_m
        + by_name["head_neck"].com_from_proximal_m,
    }
    shoulder = hip_height + torso.length_m
    if "upper_arm" in by_name:
        heights["upper_arm"] = shoulder - by_name["upper_arm"].com_from_proximal_m
        heights["forearm"] = (
            shoulder
            - by_name["upper_arm"].length_m
            - by_name["forearm"].com_from_proximal_m
        )
        heights["hand"] = (
            shoulder
            - by_name["upper_arm"].length_m
            - by_name["forearm"].length_m
            - by_name["hand"].com_from_proximal_m
        )

    moments = 0.0
    mass_total = 0.0
    for item in segments:
        count = 2 if item.paired else 1
        moments += item.mass_kg * count * heights[item.name]
        mass_total += item.mass_kg * count
    com_height = moments / mass_total if mass_total > 0 else hip_height * 0.55

    foot_length = by_name["foot"].length_m
    stance_width = SEGMENT_LENGTH_FRACTION["hip_width"] * height_m
    supported = mass_total + payload_kg

    # Static torques at a declared worst case: single support, swing leg out.
    ankle_arm = foot_length * 0.5
    knee_mass = supported - 2 * (by_name["foot"].mass_kg + by_name["shank"].mass_kg)
    knee_arm = by_name["shank"].length_m * 0.25
    swing = (
        by_name["thigh"].mass_kg + by_name["shank"].mass_kg + by_name["foot"].mass_kg
    )
    swing_arm = leg * 0.45
    hip_roll_arm = stance_width * 0.5

    torques = [
        JointTorque(
            joint="ankle_pitch",
            static_nm=supported * GRAVITY * ankle_arm,
            sizing_nm=supported * GRAVITY * ankle_arm * dynamic_factor,
            moment_arm_m=ankle_arm,
            supported_mass_kg=supported,
            note=(
                "the whole machine on one foot with the centre of pressure at "
                "the edge of the sole. This is the torque that recovers a "
                "lean, which makes foot length a control decision as much as a "
                "packaging one"
            ),
        ),
        JointTorque(
            joint="knee_pitch",
            static_nm=knee_mass * GRAVITY * knee_arm,
            sizing_nm=knee_mass * GRAVITY * knee_arm * dynamic_factor,
            moment_arm_m=knee_arm,
            supported_mass_kg=knee_mass,
            note="everything above the knee, at a quarter-shank crouch offset",
        ),
        JointTorque(
            joint="hip_pitch",
            static_nm=swing * GRAVITY * swing_arm,
            sizing_nm=swing * GRAVITY * swing_arm * dynamic_factor,
            moment_arm_m=swing_arm,
            supported_mass_kg=swing,
            note="holding the swing leg out horizontally, the worst static case",
        ),
        JointTorque(
            joint="hip_roll",
            static_nm=supported * GRAVITY * hip_roll_arm,
            sizing_nm=supported * GRAVITY * hip_roll_arm * dynamic_factor,
            moment_arm_m=hip_roll_arm,
            supported_mass_kg=supported,
            note=(
                "single support: the whole machine hangs off one hip, offset by "
                "half the stance width. Usually the largest torque in the "
                "machine and the one most often missed, because it does not "
                "appear at all in a sagittal-plane sketch"
            ),
        ),
    ]

    recovery = math.degrees(math.atan2(ankle_arm, com_height)) if com_height else 0.0
    proposal = BodyProposal(
        plan=plan,
        height_m=height_m,
        total_mass_kg=supported,
        segments=segments,
        joint_torques=torques,
        com_height_m=com_height,
        leg_length_m=leg,
        foot_length_m=foot_length,
        stance_width_m=stance_width,
        pendulum_time_constant_s=math.sqrt(com_height / GRAVITY) if com_height else 0.0,
        ankle_recovery_deg=recovery,
        dynamic_factor=dynamic_factor,
        corrections_applied=corrections,
        warnings=warnings,
    )

    if recovery < 4.0:
        proposal.warnings.append(
            f"the ankle alone recovers only {recovery:.1f}° of lean. Below "
            "about four degrees a machine cannot absorb a normal disturbance "
            "without stepping, so this needs a stepping recovery controller or "
            "a longer foot — it is not a machine that can stand still and be "
            "pushed"
        )
    if payload_kg > 0.4 * structural_mass:
        proposal.warnings.append(
            f"the {payload_kg:.1f} kg payload is "
            f"{payload_kg / structural_mass:.0%} of the structural mass. The "
            "anthropometric distribution these proportions assume no longer "
            "describes this machine, and where the payload sits now matters "
            "more than any of it"
        )
    return proposal


def leg_geometry(proposal: BodyProposal) -> Any:
    """The footstep planner's leg limits, from the proposed body.

    The planner takes reach and step-height limits that somebody has to decide.
    Deriving them from the proposal keeps the plan and the body consistent —
    a footstep plan for a leg the machine does not have is the failure this
    prevents.
    """

    from .footstep import LegGeometry

    thigh = proposal.segment("thigh").length_m
    shank = proposal.segment("shank").length_m
    return LegGeometry(
        foot_length_m=proposal.foot_length_m,
        foot_width_m=proposal.foot_length_m * 0.45,
        stance_width_m=proposal.stance_width_m,
        # Reach at a comfortable working angle rather than at full extension:
        # a leg planned to its kinematic limit has no force capacity there.
        max_step_length_m=0.62 * (thigh + shank),
        max_step_rise_m=0.30 * (thigh + shank),
        max_lateral_deviation_m=proposal.stance_width_m * 0.5,
        leg_length_m=proposal.leg_length_m,
    )


def to_functional_spec(
    proposal: BodyProposal,
    *,
    identifier: str = "proposed_biped",
    name: str = "Proposed biped",
    material: str = "6061-T6 aluminium",
    wall_fraction: float = 0.14,
) -> dict[str, Any]:
    """Emit the proposal as a ``FunctionalMorphologySpec`` payload.

    A dict rather than the model, so it fails inside the existing synthesizer
    with that module's own message rather than here with a worse one. Sections
    are hollow, sized as a fraction of segment length — a member's stiffness
    goes with its depth cubed, so a constant section on a scaled machine is
    either absurdly heavy at the small end or a noodle at the large one.
    """

    segments: list[dict[str, Any]] = []
    torso = proposal.segment("torso")
    height = proposal.height_m

    def _section(length: float, slenderness: float = 0.16) -> tuple[float, float]:
        side = max(length * slenderness, 0.012)
        return (round(side, 5), round(side, 5))

    torso_section = (
        round(max(proposal.stance_width_m * 0.85, 0.03), 5),
        round(max(height * 0.075, 0.025), 5),
    )
    segments.append(
        {
            "id": "torso",
            "name": "torso",
            "parent": None,
            "span_m": [0.0, 0.0, round(torso.length_m, 5)],
            "section_m": list(torso_section),
            "wall_thickness_m": round(min(torso_section) * wall_fraction, 5),
            "material": material,
            "joint_kind": "fixed",
            "mass_kg": round(torso.mass_kg, 5),
            "mass_status": "estimated",
        }
    )

    head = proposal.segment("head_neck")
    segments.append(
        {
            "id": "head",
            "name": "head and neck",
            "parent": "torso",
            "parent_attachment_m": [0.0, 0.0, round(torso.length_m, 5)],
            "span_m": [0.0, 0.0, round(head.length_m, 5)],
            "section_m": list(_section(head.length_m, 0.42)),
            "wall_thickness_m": round(head.length_m * 0.42 * wall_fraction, 5),
            "material": material,
            "joint_kind": "revolute",
            "joint_axis_in_parent": [0.0, 0.0, 1.0],
            "joint_limits": [-0.8, 0.8],
            "mass_kg": round(head.mass_kg, 5),
            "mass_status": "estimated",
        }
    )

    thigh = proposal.segment("thigh")
    shank = proposal.segment("shank")
    foot = proposal.segment("foot")
    half_stance = proposal.stance_width_m / 2.0

    for side, sign in (("l", 1.0), ("r", -1.0)):
        segments.append(
            {
                "id": f"{side}_thigh",
                "name": f"{side} thigh",
                "parent": "torso",
                "parent_attachment_m": [0.0, round(sign * half_stance, 5), 0.0],
                "span_m": [0.0, 0.0, round(-thigh.length_m, 5)],
                "section_m": list(_section(thigh.length_m)),
                "wall_thickness_m": round(
                    thigh.length_m * 0.16 * wall_fraction, 5
                ),
                "material": material,
                "joint_kind": "revolute",
                "joint_axis_in_parent": [0.0, 1.0, 0.0],
                "joint_limits": [-1.6, 1.6],
                "mass_kg": round(thigh.mass_kg, 5),
                "mass_status": "estimated",
            }
        )
        segments.append(
            {
                "id": f"{side}_shank",
                "name": f"{side} shank",
                "parent": f"{side}_thigh",
                "parent_attachment_m": [0.0, 0.0, round(-thigh.length_m, 5)],
                "span_m": [0.0, 0.0, round(-shank.length_m, 5)],
                "section_m": list(_section(shank.length_m, 0.14)),
                "wall_thickness_m": round(
                    shank.length_m * 0.14 * wall_fraction, 5
                ),
                "material": material,
                "joint_kind": "revolute",
                "joint_axis_in_parent": [0.0, 1.0, 0.0],
                "joint_limits": [-2.2, 0.0],
                "mass_kg": round(shank.mass_kg, 5),
                "mass_status": "estimated",
            }
        )
        segments.append(
            {
                "id": f"{side}_foot",
                "name": f"{side} foot",
                "parent": f"{side}_shank",
                "parent_attachment_m": [0.0, 0.0, round(-shank.length_m, 5)],
                "span_m": [round(foot.length_m, 5), 0.0, 0.0],
                # Span is +X (forward). Beam local X ≈ world Z (vertical) and
                # local Y ≈ world −Y (lateral) — put thickness first, width second
                # so the support polygon is not a knife edge.
                "section_m": [
                    round(height * 0.035, 5),
                    round(foot.length_m * 0.40, 5),
                ],
                "wall_thickness_m": round(
                    min(height * 0.035, foot.length_m * 0.40) * wall_fraction, 5
                ),
                "material": material,
                "joint_kind": "revolute",
                "joint_axis_in_parent": [0.0, 1.0, 0.0],
                "joint_limits": [-0.7, 0.7],
                "mass_kg": round(foot.mass_kg, 5),
                "mass_status": "estimated",
            }
        )

    if proposal.plan == "humanoid":
        upper = proposal.segment("upper_arm")
        fore = proposal.segment("forearm")
        half_shoulder = SEGMENT_LENGTH_FRACTION["shoulder_width"] * height / 2.0
        for side, sign in (("l", 1.0), ("r", -1.0)):
            segments.append(
                {
                    "id": f"{side}_upper_arm",
                    "name": f"{side} upper arm",
                    "parent": "torso",
                    "parent_attachment_m": [
                        0.0,
                        round(sign * half_shoulder, 5),
                        round(torso.length_m, 5),
                    ],
                    "span_m": [0.0, 0.0, round(-upper.length_m, 5)],
                    "section_m": list(_section(upper.length_m, 0.13)),
                    "wall_thickness_m": round(
                        upper.length_m * 0.13 * wall_fraction, 5
                    ),
                    "material": material,
                    "joint_kind": "revolute",
                    "joint_axis_in_parent": [0.0, 1.0, 0.0],
                    "joint_limits": [-2.6, 2.6],
                    "mass_kg": round(upper.mass_kg, 5),
                    "mass_status": "estimated",
                }
            )
            segments.append(
                {
                    "id": f"{side}_forearm",
                    "name": f"{side} forearm",
                    "parent": f"{side}_upper_arm",
                    "parent_attachment_m": [0.0, 0.0, round(-upper.length_m, 5)],
                    "span_m": [0.0, 0.0, round(-fore.length_m, 5)],
                    "section_m": list(_section(fore.length_m, 0.12)),
                    "wall_thickness_m": round(
                        fore.length_m * 0.12 * wall_fraction, 5
                    ),
                    "material": material,
                    "joint_kind": "revolute",
                    "joint_axis_in_parent": [0.0, 1.0, 0.0],
                    "joint_limits": [0.0, 2.4],
                    "mass_kg": round(fore.mass_kg, 5),
                    "mass_status": "estimated",
                }
            )

    return {
        "schema_version": "1.0",
        "id": identifier,
        "name": name,
        "description": (
            f"{proposal.height_m:.2f} m {proposal.plan} proposed from "
            "anthropometric proportions with declared robot corrections"
        ),
        "root_transform": {
            "position_m": [
                0.0,
                0.0,
                round(proposal.leg_length_m + proposal.height_m * 0.039, 5),
            ],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": True,
        "segments": segments,
        "random_seed": 0,
    }


@gated("body_plan.verify")
def verify() -> dict[str, Any]:
    """Check the proposal against things that must be true of any body.

    The tables are published constants, so what is worth checking is not the
    numbers but that they are applied consistently: that the masses close, that
    the proportions scale the way geometric similarity requires, that the
    derived torques answer to the geometry rather than being independent of it,
    and that what comes out is something the existing compiler accepts.
    """

    checks: list[dict[str, Any]] = []

    total = sum(
        value * (2 if name in PAIRED else 1)
        for name, value in SEGMENT_MASS_FRACTION.items()
    )
    checks.append(
        {
            "check": "segment mass fractions close to the whole body",
            "sum": total,
            "passed": abs(total - 1.0) < 0.005,
            "isolates": (
                "the table itself: the fractions sum to one with both sides "
                "counted, so a failure here is a segment double-counted or "
                "missed"
            ),
        }
    )

    small = propose(height_m=0.80)
    large = propose(height_m=1.60)
    mass_ratio = large.total_mass_kg / small.total_mass_kg
    checks.append(
        {
            "check": "doubling height multiplies mass by eight",
            "mass_0m8_kg": round(small.total_mass_kg, 3),
            "mass_1m6_kg": round(large.total_mass_kg, 3),
            "ratio": mass_ratio,
            "passed": abs(mass_ratio - 8.0) < 0.05,
            "isolates": "geometric similarity: mass goes as length cubed",
        }
    )

    small_hip = next(t for t in small.joint_torques if t.joint == "hip_roll")
    large_hip = next(t for t in large.joint_torques if t.joint == "hip_roll")
    torque_ratio = large_hip.sizing_nm / small_hip.sizing_nm
    checks.append(
        {
            "check": "joint torque scales as height to the fourth",
            "hip_roll_0m8_nm": round(small_hip.sizing_nm, 2),
            "hip_roll_1m6_nm": round(large_hip.sizing_nm, 2),
            "ratio": torque_ratio,
            "expected": 16.0,
            "passed": abs(torque_ratio - 16.0) < 0.4,
            "isolates": (
                "that the torques answer to the geometry. Mass cubes and the "
                "moment arm scales, so torque goes as the fourth power — which "
                "is why actuator difficulty outruns size so badly, and a "
                "torque model that missed it would still look plausible at one "
                "scale"
            ),
        }
    )

    proposal = propose(height_m=1.24)
    spec = to_functional_spec(proposal)
    compiled = None
    error = ""
    try:
        from .morphology_synthesis import FunctionalMorphologySpec

        compiled = FunctionalMorphologySpec.model_validate(spec)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    checks.append(
        {
            "check": "the emitted graph validates against the synthesizer's schema",
            "segments": len(spec["segments"]),
            "validated": compiled is not None,
            "error": error[:300],
            "passed": compiled is not None,
            "isolates": (
                "that this produces the same source program a human would have "
                "authored. If it does not validate, the proposal is a shape "
                "rather than a machine and nothing downstream can consume it"
            ),
        }
    )

    # The proposal has to be consistent with the planner it feeds.
    leg = leg_geometry(proposal)
    checks.append(
        {
            "check": "the leg limits handed to the footstep planner are sane",
            "max_step_length_m": round(leg.max_step_length_m, 4),
            "leg_length_m": round(leg.leg_length_m, 4),
            "foot_length_m": round(leg.foot_length_m, 4),
            "passed": (
                0.3 * leg.leg_length_m < leg.max_step_length_m < leg.leg_length_m
                and leg.foot_length_m > 0.05
            ),
            "isolates": (
                "that a plan made for this body is a plan the body could "
                "execute: a step longer than the leg is not a step"
            ),
        }
    )

    payload = {"checks": checks, "passed": all(item["passed"] for item in checks)}
    payload["artifact_sha256"] = _sha256(payload)
    return payload


__all__ = [
    "COM_FRACTION",
    "PAIRED",
    "RADIUS_OF_GYRATION",
    "REFERENCE_HEIGHT_M",
    "REFERENCE_MASS_KG",
    "ROBOT_CORRECTIONS",
    "SEGMENT_LENGTH_FRACTION",
    "SEGMENT_MASS_FRACTION",
    "BodyProposal",
    "JointTorque",
    "Segment",
    "leg_geometry",
    "propose",
    "to_functional_spec",
    "verify",
]
