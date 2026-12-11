"""Prose → MorphologyBrief / CapabilityBrief for autonomous hand+arm seeds.

Parses dextrous-hand / arm-with-hand language into a branched
``architecture_intent`` (arm chain + palm + finger chains) and typed
capability requirements. Declared defaults are tagged ASSUMED / ESTIMATED;
missing fingertip-force evidence stays missing — never a silent pass.
"""

from __future__ import annotations

from ..harness_gate import gated

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .requirements import Requirement, get_requirements, set_requirements

BaseKind = Literal["fixed", "mobile", "free_standing"]
EndEffectorKind = Literal["hand", "gripper", "none"]

_HAND_TOKENS = (
    "dextrous",
    "dexterous",
    "multi-finger",
    "multifinger",
    "multi finger",
    "fingered",
    "robot hand",
    "robotic hand",
    "anthropomorphic hand",
    "dextrous hand",
    "dexterous hand",
)

_GRIPPER_TOKENS = ("gripper", "parallel jaw", "parallel-jaw")

_ARM_TOKENS = ("arm", "manipulator", "with arm", "arm with")


class EndEffectorBrief(BaseModel):
    """One end-effector declaration parsed from the goal (not a catalogue SKU)."""

    model_config = ConfigDict(extra="forbid")

    kind: EndEffectorKind = "hand"
    fingers: int = 4
    joints_per_finger: int = 3
    palm: bool = True
    note: str = ""

    @model_validator(mode="after")
    def _bounds(self) -> EndEffectorBrief:
        if self.kind == "hand" and self.fingers < 2:
            raise ValueError("hand end-effector needs at least two fingers")
        if self.joints_per_finger < 1:
            raise ValueError("joints_per_finger must be >= 1")
        return self

    @property
    def grasp_dof(self) -> int:
        if self.kind == "none":
            return 0
        if self.kind == "gripper":
            return max(1, self.fingers)  # typically 1 actuated DoF
        return int(self.fingers) * int(self.joints_per_finger)


class MorphologyBrief(BaseModel):
    """Branched morphology intent derived from goal prose (+ optional fields)."""

    model_config = ConfigDict(extra="forbid")

    goal: str
    base: BaseKind = "fixed"
    arm_link_count: int = 3
    reach_m: float | None = None
    end_effectors: list[EndEffectorBrief] = Field(default_factory=list)
    source: str = "goal_parse"
    assumptions: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _valid(self) -> MorphologyBrief:
        if not self.goal.strip():
            raise ValueError("goal must be non-empty")
        if self.arm_link_count < 1:
            raise ValueError("arm_link_count must be >= 1")
        if self.reach_m is not None and self.reach_m <= 0.0:
            raise ValueError("reach_m must be positive")
        return self

    @property
    def has_hand(self) -> bool:
        return any(item.kind in {"hand", "gripper"} for item in self.end_effectors)

    @property
    def grasp_dof(self) -> int:
        return sum(item.grasp_dof for item in self.end_effectors)

    @property
    def total_dof_hint(self) -> int:
        wrist = 1 if self.has_hand else 0
        return int(self.arm_link_count) + wrist + self.grasp_dof


class CapabilityBrief(BaseModel):
    """Typed capability targets extracted from the goal / morphology."""

    model_config = ConfigDict(extra="forbid")

    grasp_dof_min: int | None = None
    fingertip_force_min_n: float | None = None
    reach_span_min_m: float | None = None
    payload_kg: float | None = None
    dof_count_min: int | None = None
    assumptions: list[str] = Field(default_factory=list)

    def to_requirements(self) -> list[Requirement]:
        """Expand into assembly Requirement records (honest kinds only)."""

        items: list[Requirement] = []
        if self.dof_count_min is not None:
            items.append(
                Requirement(
                    id="cap_dof_count",
                    kind="dof_count_min",
                    value=float(self.dof_count_min),
                    note="capability: minimum movable joints from goal morphology",
                )
            )
        if self.grasp_dof_min is not None:
            items.append(
                Requirement(
                    id="cap_grasp_dof",
                    kind="grasp_dof_min",
                    value=float(self.grasp_dof_min),
                    note="capability: finger/digit DoF for dextrous grasp",
                )
            )
        if self.reach_span_min_m is not None:
            items.append(
                Requirement(
                    id="cap_reach_span",
                    kind="reach_span_min_m",
                    value=float(self.reach_span_min_m),
                    subject="palm.link_1",
                    note="capability: workspace span proxy at palm",
                )
            )
        if self.payload_kg is not None and self.payload_kg > 0.0:
            items.append(
                Requirement(
                    id="cap_payload",
                    kind="stands_with_payload_kg",
                    value=float(self.payload_kg),
                    note="capability: tip/payload hold from goal mass token",
                )
            )
        if self.fingertip_force_min_n is not None:
            items.append(
                Requirement(
                    id="cap_fingertip_force",
                    kind="fingertip_force_min_n",
                    value=float(self.fingertip_force_min_n),
                    note=(
                        "capability: fingertip force — stays missing until "
                        "actuator/thermal/tactile evidence exists"
                    ),
                )
            )
        return items


def wants_arm_with_hand(goal: str, *, template: str | None = None) -> bool:
    """True when prose asks for a dextrous / multi-finger hand on an arm."""

    text = goal.lower()
    tmpl = (template or "").lower()
    if tmpl in {"arm_with_hand", "dextrous_hand", "robot_hand", "hand_arm"}:
        return True
    has_hand = any(token in text for token in _HAND_TOKENS) or (
        "hand" in text
        and any(token in text for token in ("finger", "dextrous", "dexterous", "grasp"))
    )
    has_gripper = any(token in text for token in _GRIPPER_TOKENS)
    has_arm = any(token in text for token in _ARM_TOKENS) or "with arm" in text
    if "hand with arm" in text or "arm with hand" in text:
        return True
    if has_hand and has_arm:
        return True
    if has_gripper and has_arm and ("finger" in text or "dextrous" in text or "dexterous" in text):
        return True
    return False


_SERIAL_ARM_EXCLUDE = (
    "drone",
    "quadcopter",
    "gantry",
    "linear axis",
    "biped",
    "humanoid",
    "quadruped",
    "hand",
    "gripper",
    "finger",
)


def wants_serial_arm(goal: str, *, template: str | None = None) -> bool:
    """True for an N-DoF serial arm/manipulator, not a hand or a walking plant."""

    if wants_arm_with_hand(goal, template=template):
        return False
    tmpl = (template or "").strip().lower()
    if tmpl in {"serial_arm", "manipulator", "revolute_arm"}:
        return True
    text = goal.lower()
    if any(token in text for token in _SERIAL_ARM_EXCLUDE):
        return False
    return bool(re.search(r"\b(arm|manipulator)\b", text))


_BRAIN_INTERFACE_NEEDLES = (
    "brain interface",
    "brain-interface",
    "neural interface",
    "neural headset",
    "eeg headset",
    "eeg cap",
    "meg helmet",
    "fnirs headset",
    "nirs headset",
    "non-invasive bci",
    "noninvasive bci",
    "non-invasive brain",
    "noninvasive brain",
    "wearable bci",
    "bci headset",
)


def wants_brain_interface(goal: str, *, template: str | None = None) -> bool:
    """True for a wearable non-invasive neural interface, not an arm or implant."""

    tmpl = (template or "").strip().lower()
    if tmpl in {"brain_interface", "nibi", "bci_headset", "eeg_headset"}:
        return True
    text = goal.lower()
    if wants_arm_with_hand(goal, template=template) or wants_serial_arm(
        goal, template=template
    ):
        return False
    if any(needle in text for needle in _BRAIN_INTERFACE_NEEDLES):
        return True
    return bool(re.search(r"\bbci\b", text))


def _parse_finger_count(text: str) -> int | None:
    match = re.search(
        r"(\d+)\s*[- ]?\s*(finger|digit|phalanx)",
        text.lower(),
    )
    if match:
        return max(2, min(6, int(match.group(1))))
    if "five-finger" in text or "five finger" in text:
        return 5
    if "three-finger" in text or "three finger" in text:
        return 3
    return None


def _parse_force_n(text: str) -> float | None:
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(n(?:ewton)?s?)\b",
        text.lower(),
    )
    if match:
        return float(match.group(1))
    match = re.search(
        r"(\d+(?:\.\d+)?)\s*(?:n(?:ewton)?s?)\s*(?:fingertip|pinch|grasp)?\s*force",
        text.lower(),
    )
    if match:
        return float(match.group(1))
    match = re.search(
        r"(?:fingertip|pinch|grasp)\s*force\s*(?:of\s*)?(\d+(?:\.\d+)?)\s*n",
        text.lower(),
    )
    if match:
        return float(match.group(1))
    return None


def _parse_mass_kg(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*kg\b", text.lower())
    return float(match.group(1)) if match else None


def _parse_reach_m(text: str) -> float | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(mm|cm|m)\b", text.lower())
    if not match:
        return None
    value = float(match.group(1))
    unit = match.group(2)
    if unit == "mm":
        return value / 1000.0
    if unit == "cm":
        return value / 100.0
    return value


def _parse_dof(text: str) -> int | None:
    match = re.search(r"(\d+)\s*[- ]?\s*(dof|degree)", text.lower())
    return max(0, int(match.group(1))) if match else None


@gated("morphology_brief.parse_morphology_brief")
def parse_morphology_brief(
    goal: str,
    *,
    template: str | None = None,
    arm_link_count: int | None = None,
    reach_m: float | None = None,
    free_standing: bool | None = None,
) -> MorphologyBrief:
    """Parse a MorphologyBrief from goal prose. Empty end_effectors if not hand+arm."""

    text = goal.lower()
    assumptions: list[str] = []
    base: BaseKind = "fixed"
    if free_standing is True or any(
        token in text for token in ("free-standing", "free standing", "freestanding")
    ):
        base = "free_standing"
    elif any(token in text for token in ("mobile", "wheeled", "rover")):
        base = "mobile"

    if not wants_arm_with_hand(goal, template=template):
        serial = wants_serial_arm(goal, template=template)
        links = arm_link_count
        if links is None:
            links = _parse_dof(text) if serial else 1
            if serial:
                if links is None:
                    links = 3
                    assumptions.append("ASSUMED arm_link_count=3 for serial arm (DoF not stated)")
                else:
                    assumptions.append(f"arm_link_count={links} from stated DoF")
            links = links or 1
        reach = reach_m or _parse_reach_m(text)
        if reach is None and serial:
            reach = max(0.30, 0.12 * int(links))
            assumptions.append(f"ESTIMATED reach_m={reach:.3f} from serial-arm scale")
        return MorphologyBrief(
            goal=goal.strip(),
            base=base,
            arm_link_count=int(links),
            reach_m=reach,
            end_effectors=[],
            assumptions=assumptions,
        )

    fingers = _parse_finger_count(text)
    if fingers is None:
        fingers = 4
        assumptions.append("ASSUMED fingers=4 for dextrous hand (not stated in goal)")
    joints_per_finger = 3
    assumptions.append(
        "ASSUMED joints_per_finger=3 (proximal/middle/distal) for dextrous hand"
    )
    kind: EndEffectorKind = "hand"
    if any(token in text for token in _GRIPPER_TOKENS) and "hand" not in text:
        kind = "gripper"
        fingers = 2
        joints_per_finger = 1
        assumptions.append("ASSUMED parallel gripper: 2 jaws, 1 actuated DoF")

    arm_links = arm_link_count
    if arm_links is None:
        explicit = _parse_dof(text)
        # Explicit N DoF in a hand brief usually means whole machine; keep a
        # usable arm chain and let grasp DoF dominate the remainder.
        arm_links = 3 if explicit is None or explicit >= 6 else max(2, explicit // 3)
        assumptions.append(f"ASSUMED arm_link_count={arm_links}")

    reach = reach_m if reach_m is not None else _parse_reach_m(text)
    if reach is None:
        reach = max(0.50, 0.12 * arm_links + 0.06 * fingers * joints_per_finger)
        assumptions.append(f"ESTIMATED reach_m={reach:.3f} from arm/hand scale")

    return MorphologyBrief(
        goal=goal.strip(),
        base=base,
        arm_link_count=int(arm_links),
        reach_m=float(reach),
        end_effectors=[
            EndEffectorBrief(
                kind=kind,
                fingers=int(fingers),
                joints_per_finger=int(joints_per_finger),
                palm=True,
                note="parsed from goal; geometry is declared/estimated, not anthropometric claim",
            )
        ],
        assumptions=assumptions,
    )


@gated("morphology_brief.parse_capability_brief")
def parse_capability_brief(
    goal: str,
    morphology: MorphologyBrief | None = None,
    *,
    payload_kg: float | None = None,
    fingertip_force_min_n: float | None = None,
    reach_m: float | None = None,
    dof_min: int | None = None,
) -> CapabilityBrief:
    """Extract capability targets; tag assumed defaults explicitly."""

    morph = morphology or parse_morphology_brief(goal)
    text = goal.lower()
    assumptions = list(morph.assumptions)
    grasp_dof = morph.grasp_dof if morph.has_hand else None
    if grasp_dof is not None and grasp_dof > 0:
        assumptions.append(f"grasp_dof_min={grasp_dof} from finger×joints morphology")

    force = fingertip_force_min_n
    if force is None:
        force = _parse_force_n(text)
    if force is None and morph.has_hand:
        force = 5.0
        assumptions.append(
            "ASSUMED fingertip_force_min_n=5.0 (dextrous-hand default; not measured)"
        )

    payload = payload_kg
    if payload is None:
        payload = _parse_mass_kg(text)

    reach = reach_m if reach_m is not None else morph.reach_m
    total_dof = dof_min if dof_min is not None else morph.total_dof_hint
    serial_dof: int | None = None
    if not morph.has_hand:
        if dof_min is not None:
            serial_dof = int(dof_min)
        else:
            parsed = _parse_dof(text)
            if parsed is not None:
                serial_dof = parsed
            elif wants_serial_arm(goal):
                serial_dof = int(morph.arm_link_count)

    return CapabilityBrief(
        grasp_dof_min=int(grasp_dof) if grasp_dof else None,
        fingertip_force_min_n=float(force) if force is not None else None,
        reach_span_min_m=float(reach) if reach is not None else None,
        payload_kg=float(payload) if payload is not None else None,
        dof_count_min=int(total_dof) if morph.has_hand else serial_dof,
        assumptions=assumptions,
    )


def arm_with_hand_architecture_intent(
    morphology: MorphologyBrief,
    *,
    seed: int = 0,
    section_m: tuple[float, float] = (0.04, 0.04),
    description: str = "",
) -> dict[str, Any]:
    """Emit architecture_intent: arm → palm → N finger chains (branched tree)."""

    if not morphology.has_hand:
        raise ValueError("arm_with_hand_architecture_intent requires a hand end-effector")
    ee = morphology.end_effectors[0]
    reach = float(morphology.reach_m or 0.40)
    arm_joints = max(1, int(morphology.arm_link_count))
    arm_reach = max(0.28, reach * 0.70)
    palm_len = max(0.06, reach * 0.12)
    # Each finger link must survive joint-interface clearances after codesign
    # auto-resize (~20 mm length floors). Keep per-link span comfortably above that.
    joints_per = max(1, int(ee.joints_per_finger))
    finger_len = max(0.055 * joints_per, reach * 0.30)
    arm_section = (
        max(section_m[0], min(0.06, arm_reach / arm_joints * 0.45)),
        max(section_m[1], min(0.06, arm_reach / arm_joints * 0.45)),
    )
    finger_section = (
        max(0.014, min(0.022, arm_section[0] * 0.35)),
        max(0.012, min(0.020, arm_section[1] * 0.35)),
    )
    free_standing = morphology.base == "free_standing"

    arm_joint_specs = [
        {
            "kind": "revolute",
            "axis_in_parent": [0.0, 0.0, 1.0] if index % 2 == 0 else [0.0, 1.0, 0.0],
            "limits": [-1.2, 1.2],
        }
        for index in range(arm_joints)
    ]
    chains: list[dict[str, Any]] = [
        {
            "id": "arm",
            "name": "Arm chain",
            "parent": "root",
            "parent_attachment_m": [max(0.08, arm_reach / arm_joints * 0.5), 0.0, 0.0],
            "end_offset_m": [arm_reach, 0.0, 0.0],
            "joints": arm_joint_specs,
            "section": {"method": "explicit", "section_m": list(arm_section)},
            "metadata": {"role": "arm"},
        },
        {
            "id": "palm",
            "name": "Palm",
            "parent": "arm",
            "parent_attachment_m": [arm_reach / arm_joints, 0.0, 0.0],
            "end_offset_m": [palm_len, 0.0, 0.0],
            "joints": [
                {
                    "kind": "revolute",
                    "axis_in_parent": [1.0, 0.0, 0.0],
                    "limits": [-0.8, 0.8],
                }
            ],
            "section": {
                "method": "explicit",
                "section_m": [arm_section[0] * 0.7, arm_section[1] * 1.1],
            },
            "metadata": {"role": "palm"},
        },
    ]
    span = 0.028 if ee.fingers <= 4 else 0.022
    for digit in range(int(ee.fingers)):
        y = -span * (ee.fingers - 1) / 2.0 + digit * span
        chains.append(
            {
                "id": f"finger_{digit}",
                "name": f"Finger {digit}",
                "parent": "palm",
                "parent_attachment_m": [palm_len * 0.85, y, 0.012],
                "end_offset_m": [finger_len, 0.0, 0.0],
                "joints": [
                    {
                        "kind": "revolute",
                        "axis_in_parent": [0.0, 0.0, 1.0],
                        "limits": [-0.1, 1.5],
                    }
                    for _ in range(int(ee.joints_per_finger))
                ],
                "section": {"method": "explicit", "section_m": list(finger_section)},
                "metadata": {"role": "finger", "digit": digit},
            }
        )

    capability = parse_capability_brief(morphology.goal, morphology)
    contract: dict[str, Any] = {
        "note": "capability contract from MorphologyBrief; fingertip force stamped separately",
    }
    if capability.dof_count_min is not None:
        contract["dof_count_min"] = int(capability.dof_count_min)
    if capability.payload_kg is not None and capability.payload_kg > 0.0:
        contract["payload_kg"] = float(capability.payload_kg)

    return {
        "id": "auto_arm_hand",
        "name": "Autonomous arm with dextrous hand",
        "description": description or morphology.goal,
        "root_transform": {
            "position_m": [0.0, 0.0, 0.0],
            "rotation_euler_xyz_rad": [0.0, 0.0, 0.0],
        },
        "free_standing": free_standing,
        "root": {
            "id": "root",
            "span_m": [max(0.08, arm_reach / arm_joints * 0.5), 0.0, 0.0],
            "section": {"method": "explicit", "section_m": list(arm_section)},
        },
        "chains": chains,
        "contract": contract,
        "random_seed": seed,
    }


@gated("morphology_brief.stamp_capability_requirements")
def stamp_capability_requirements(
    assembly: Any,
    capability: CapabilityBrief | dict[str, Any],
) -> list[dict[str, Any]]:
    """Merge capability requirements onto the assembly without dropping others."""

    brief = (
        capability
        if isinstance(capability, CapabilityBrief)
        else CapabilityBrief.model_validate(capability)
    )
    existing = {item.id: item for item in get_requirements(assembly)}
    for item in brief.to_requirements():
        existing[item.id] = item
    set_requirements(assembly, list(existing.values()))
    return [item.as_dict() for item in existing.values()]


CAPABILITY_GATE_KINDS = frozenset(
    {
        "dof_count_min",
        "grasp_dof_min",
        "reach_span_min_m",
        "stands_with_payload_kg",
        "fingertip_force_min_n",
    }
)


def capability_gate_passed(requirement_report: dict[str, Any] | Any) -> bool:
    """True only when every stamped capability kind is evaluated and passed."""

    results = (
        requirement_report.get("results")
        if isinstance(requirement_report, dict)
        else getattr(requirement_report, "results", None)
    )
    if not results:
        return True
    gated_rows = [
        row
        for row in results
        if (row.get("kind") if isinstance(row, dict) else getattr(row, "kind", None))
        in CAPABILITY_GATE_KINDS
        and (
            str(row.get("id") if isinstance(row, dict) else getattr(row, "id", "")).startswith(
                "cap_"
            )
            or str(row.get("id") if isinstance(row, dict) else getattr(row, "id", "")).startswith(
                "morph_"
            )
        )
    ]
    if not gated_rows:
        return True
    for row in gated_rows:
        if isinstance(row, dict):
            if not row.get("evaluated", True) or not row.get("passed"):
                return False
        else:
            if not getattr(row, "evaluated", True) or not getattr(row, "passed", False):
                return False
    return True


__all__ = [
    "CAPABILITY_GATE_KINDS",
    "CapabilityBrief",
    "EndEffectorBrief",
    "MorphologyBrief",
    "arm_with_hand_architecture_intent",
    "capability_gate_passed",
    "parse_capability_brief",
    "parse_morphology_brief",
    "stamp_capability_requirements",
    "wants_arm_with_hand",
    "wants_brain_interface",
    "wants_serial_arm",
]
