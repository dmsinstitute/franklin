"""Agent-supplied morphology acceptance contracts (no built-in body template).

Segment lengths, DoF maps, and payload limits are data the agent provides.
This module only turns those numbers into ``Requirement`` records that existing
verifiers can check. Missing evidence stays missing — nothing here invents a
standard figure or joint count.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .requirements import Requirement, set_requirements


class JointTravelSpec(BaseModel):
    """Minimum travel on one named joint (SI: metres or radians)."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    min_travel: float
    note: str = ""


class LinkLengthSpec(BaseModel):
    """Length bounds on one named instance (AABB longest edge, metres)."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    min_m: float | None = None
    max_m: float | None = None
    note: str = ""


class MorphologyContract(BaseModel):
    """Stated morphology acceptance targets — all agent-authored."""

    model_config = ConfigDict(extra="forbid")

    envelope_max_m: float | None = None
    mass_max_kg: float | None = None
    payload_kg: float | None = None
    support_margin_min_m: float | None = None
    tipping_angle_min_deg: float | None = None
    dof_count_min: int | None = None
    joint_travels: list[JointTravelSpec] = Field(default_factory=list)
    link_lengths: list[LinkLengthSpec] = Field(default_factory=list)
    #: Maximum CoM height above the support plane (metres).
    com_height_max_m: float | None = None
    #: Maximum axis-aligned footprint extent in XY (metres).
    footprint_max_m: float | None = None
    #: Require a short floating-base hold without tip (free-standing only).
    require_floating_base_hold: bool = False
    zmp_margin_min_m: float | None = None
    #: Require stamped support-cycle / harness-ROM / joint-service reports.
    require_support_cycle: bool = False
    require_harness_rom: bool = False
    require_joint_service: bool = False
    #: Analytic/FEA structural path must pass; waivers cannot close the gate.
    disallow_structural_waiver: bool = False
    note: str = ""


def morphology_requirements(contract: MorphologyContract) -> list[Requirement]:
    """Expand a morphology contract into concrete requirement records."""

    items: list[Requirement] = []
    if contract.envelope_max_m is not None:
        items.append(
            Requirement(
                id="morph_envelope",
                kind="envelope_max_m",
                value=float(contract.envelope_max_m),
                note=contract.note or "morphology envelope",
            )
        )
    if contract.mass_max_kg is not None:
        items.append(
            Requirement(
                id="morph_mass",
                kind="mass_max_kg",
                value=float(contract.mass_max_kg),
                note=contract.note or "morphology mass ceiling",
            )
        )
    if contract.payload_kg is not None:
        items.append(
            Requirement(
                id="morph_payload",
                kind="stands_with_payload_kg",
                value=float(contract.payload_kg),
                note=contract.note or "morphology payload hold",
            )
        )
    if contract.support_margin_min_m is not None:
        items.append(
            Requirement(
                id="morph_support_margin",
                kind="stability_margin_min_m",
                value=float(contract.support_margin_min_m),
                note=contract.note or "static support margin",
            )
        )
    if contract.tipping_angle_min_deg is not None:
        items.append(
            Requirement(
                id="morph_tipping_angle",
                kind="tipping_angle_min_deg",
                value=float(contract.tipping_angle_min_deg),
                note=contract.note or "static tipping angle",
            )
        )
    if contract.dof_count_min is not None:
        items.append(
            Requirement(
                id="morph_dof_count",
                kind="dof_count_min",
                value=float(contract.dof_count_min),
                note=contract.note or "minimum movable joints",
            )
        )
    for index, travel in enumerate(contract.joint_travels):
        items.append(
            Requirement(
                id=f"morph_travel_{travel.joint}",
                kind="joint_travel_min",
                value=float(travel.min_travel),
                subject=travel.joint,
                note=travel.note or f"morphology travel[{index}]",
            )
        )
    if contract.require_floating_base_hold:
        items.append(
            Requirement(
                id="morph_floating_base_hold",
                kind="floating_base_holds",
                value=1.0,
                note=contract.note or "floating-base hold without tip",
            )
        )
    if contract.zmp_margin_min_m is not None:
        items.append(
            Requirement(
                id="morph_zmp_margin",
                kind="zmp_margin_min_m",
                value=float(contract.zmp_margin_min_m),
                note=contract.note or "estimated ZMP/CoP margin during hold",
            )
        )
    for index, link in enumerate(contract.link_lengths):
        if link.min_m is not None:
            items.append(
                Requirement(
                    id=f"morph_link_min_{link.instance_id}",
                    kind="link_length_min_m",
                    value=float(link.min_m),
                    subject=link.instance_id,
                    note=link.note or f"link length min[{index}]",
                )
            )
        if link.max_m is not None:
            items.append(
                Requirement(
                    id=f"morph_link_max_{link.instance_id}",
                    kind="link_length_max_m",
                    value=float(link.max_m),
                    subject=link.instance_id,
                    note=link.note or f"link length max[{index}]",
                )
            )
    if contract.com_height_max_m is not None:
        items.append(
            Requirement(
                id="morph_com_height",
                kind="com_height_max_m",
                value=float(contract.com_height_max_m),
                note=contract.note or "CoM height ceiling",
            )
        )
    if contract.footprint_max_m is not None:
        items.append(
            Requirement(
                id="morph_footprint",
                kind="footprint_max_m",
                value=float(contract.footprint_max_m),
                note=contract.note or "XY footprint ceiling",
            )
        )
    if contract.require_support_cycle:
        items.append(
            Requirement(
                id="morph_support_cycle",
                kind="support_cycle_holds",
                value=1.0,
                note=contract.note or "support-cycle contract must pass",
            )
        )
    if contract.require_harness_rom:
        items.append(
            Requirement(
                id="morph_harness_rom",
                kind="harness_rom_ok",
                value=1.0,
                note=contract.note or "harness must clear joint travel",
            )
        )
    if contract.require_joint_service:
        items.append(
            Requirement(
                id="morph_joint_service",
                kind="joint_service_ok",
                value=1.0,
                note=contract.note or "drive-stack service envelope + cable exit",
            )
        )
    return items


@gated("morphology.apply_morphology_contract")
def apply_morphology_contract(
    assembly: Assembly, contract: MorphologyContract | dict[str, Any]
) -> list[Requirement]:
    """Write morphology requirements onto the assembly; return what was stored."""

    if isinstance(contract, dict):
        contract = MorphologyContract.model_validate(contract)
    if contract.disallow_structural_waiver:
        from .mechanism_duty import set_disallow_structural_waiver

        set_disallow_structural_waiver(assembly, True)
    items = morphology_requirements(contract)
    set_requirements(assembly, items)
    return items


__all__ = [
    "JointTravelSpec",
    "LinkLengthSpec",
    "MorphologyContract",
    "apply_morphology_contract",
    "morphology_requirements",
]
