"""Wrist segment as one library compound.

A 2-DOF pitch/yaw module that mates onto a forearm stub the same way
``attach_to_joint`` hangs a link off a shaft. Agents should not rediscover
bearing seat + link + flange order when composing limbs.

Uses existing catalogue builders and grounded bearing designations only —
no new PartSpec rows, no withdrawn end-effectors.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .joints import JointBuild, add_revolute_joint, attach_to_joint
from .sourcing import BomCompleteness, bom_completeness


class WristBuild(BaseModel):
    """What ``add_wrist`` placed, and whether its BOM is honest."""

    model_config = ConfigDict(extra="forbid")

    name: str
    forearm: str = ""
    pitch: str = ""
    yaw: str = ""
    link: str = ""
    flange: str = ""
    pitch_joint: JointBuild | None = None
    yaw_joint: JointBuild | None = None
    instances: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    bom_complete: bool = False
    bom_summary: str = ""
    missing_part_ids: list[str] = Field(default_factory=list)

    @property
    def built(self) -> bool:
        return (
            not self.problems
            and self.bom_complete
            and bool(self.pitch_joint and self.pitch_joint.built)
            and bool(self.yaw_joint and self.yaw_joint.built)
        )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["built"] = self.built
        return payload


@gated("wrist.add_wrist")
def add_wrist(
    session: Any,
    *,
    name: str = "wrist",
    forearm_length_m: float = 0.30,
    pitch_limits: tuple[float, float] = (-0.5, 0.5),
    yaw_limits: tuple[float, float] = (-1.5, 1.5),
    parent: str | None = None,
    parent_port: str = "slot_yp",
) -> WristBuild:
    """Add a 2-DOF wrist onto ``parent`` (or a new forearm stub).

    Pitch limits stay modest so the flange clears the pitch housing through
    the swept range — the known failure at ±0.7 rad fouls housing/flange.
    """

    build = WristBuild(name=name)
    if forearm_length_m < 0.10 or forearm_length_m > 0.60:
        build.problems.append(
            f"forearm_length_m={forearm_length_m} out of supported range [0.10, 0.60]"
        )
        return build

    try:
        if parent is None:
            forearm = session.add(
                "tslot_extrusion",
                {"profile": "2020", "length_m": forearm_length_m},
                instance_id=f"{name}_forearm",
                position_m=(0.0, 0.0, forearm_length_m / 2.0),
            )
            parent = forearm
            parent_port = "slot_yp"
        build.forearm = parent
        build.instances.append(parent)

        pitch = add_revolute_joint(
            session,
            name=f"{name}_pitch",
            parent=parent,
            parent_port=parent_port,
            designation="6001-2RS",
            limits=pitch_limits,
            intent="slide",
        )
        build.pitch_joint = pitch
        build.pitch = pitch.rotating
        build.instances.extend(pitch.instances)
        if not pitch.built:
            build.problems.extend(pitch.problems)
            return build

        link = session.add(
            "machined_link",
            {
                "length_m": 0.070,
                "bore_m": 0.012,
                "width_m": 0.034,
                "thickness_m": 0.010,
            },
            instance_id=f"{name}_link",
        )
        build.link = link
        build.instances.append(link)
        attached = attach_to_joint(session, pitch, link)
        if not attached.passed:
            build.problems.append(
                f"link onto pitch shaft: "
                f"{attached.problems[0].code if attached.problems else attached.failure}"
            )
            return build

        yaw = add_revolute_joint(
            session,
            name=f"{name}_yaw",
            parent=link,
            parent_port="face_b",
            designation="625-2RS",
            limits=yaw_limits,
            intent="flush",
        )
        build.yaw_joint = yaw
        build.yaw = yaw.rotating
        build.instances.extend(yaw.instances)
        if not yaw.built:
            build.problems.extend(yaw.problems)
            return build

        flange = session.add(
            "machined_link",
            {
                "length_m": 0.040,
                "bore_m": 0.005,
                "width_m": 0.034,
                "thickness_m": 0.010,
            },
            instance_id=f"{name}_flange",
        )
        build.flange = flange
        build.instances.append(flange)
        flanged = attach_to_joint(session, yaw, flange)
        if not flanged.passed:
            build.problems.append(
                f"flange onto yaw shaft: "
                f"{flanged.problems[0].code if flanged.problems else flanged.failure}"
            )
            return build
    except Exception as exc:  # noqa: BLE001 — surface as compound problem
        build.problems.append(f"{type(exc).__name__}: {exc}")
        return build

    completeness: BomCompleteness = bom_completeness(session.assembly)
    build.bom_complete = completeness.complete
    build.bom_summary = completeness.summary()
    build.missing_part_ids = [
        line.part_id for line in completeness.lines if line.resolution == "missing"
    ]
    if not completeness.complete:
        build.problems.append(f"BOM incomplete: {build.bom_summary}")
    return build


__all__ = ["WristBuild", "add_wrist"]
