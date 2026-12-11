"""Compile intent-level architecture constraints into a functional graph.

``FunctionalMorphologySpec`` is Franklin's precise geometry source: it names
every load-carrying segment and joint.  That is the correct *output* of design
synthesis, but it is still unnecessarily close to CAD for an agent that starts
with an architectural brief.  This module adds a deliberately small input
language that describes a rooted set of serial kinematic chains by their
attachments, end offsets, joint contracts, structural loads, and material
choices.  It expands that into the existing functional morphology IR.

There are no named body templates, canonical dimensions, or part-number
defaults.  The author supplies the topology and stated load cases; Franklin
derives a conservative first section size only when the material strength and
load assumptions are explicit.  The result is a candidate, not a released
structure: tolerance, joints, fatigue, fastening, and physical evidence remain
separate gates downstream.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from collections import Counter
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .articulated_structure import StructureTransformSpec
from .materials import resolve_material
from .morphology import MorphologyContract
from .morphology_synthesis import (
    FunctionalMorphologySpec,
    FunctionalSegmentSpec,
    ManufacturingEvidenceSpec,
)

Vector3 = tuple[float, float, float]
JointKind = Literal["fixed", "prismatic", "revolute"]


def _finite_vector(value: Vector3, field: str, *, nonzero: bool = False) -> Vector3:
    output = tuple(float(item) for item in value)
    if len(output) != 3 or not all(math.isfinite(item) for item in output):
        raise ValueError(f"{field} must contain three finite SI values")
    if nonzero and float(np.linalg.norm(np.asarray(output, dtype=float))) <= 1e-9:
        raise ValueError(f"{field} cannot be zero")
    return output  # type: ignore[return-value]


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class IntentJointSpec(BaseModel):
    """One desired proximal joint in a generated serial chain."""

    model_config = ConfigDict(extra="forbid")

    kind: JointKind = "revolute"
    axis_in_parent: Vector3 = (0.0, 0.0, 1.0)
    limits: tuple[float, float] = (-1.0, 1.0)
    pose: float = 0.0
    name: str = ""
    required_joint_torque_nm: float | None = None
    note: str = ""

    @model_validator(mode="after")
    def _valid_joint(self) -> IntentJointSpec:
        self.axis_in_parent = _finite_vector(
            self.axis_in_parent, "axis_in_parent", nonzero=True
        )
        low, high = (float(item) for item in self.limits)
        if self.kind == "fixed":
            if (low, high) != (0.0, 0.0) or float(self.pose) != 0.0:
                raise ValueError("fixed intent joints require zero limits and pose")
        elif not all(math.isfinite(item) for item in (low, high, float(self.pose))) or high <= low:
            raise ValueError("movable intent joints need finite increasing limits")
        elif not low <= float(self.pose) <= high:
            raise ValueError("intent joint pose must lie inside its limits")
        self.limits = (low, high)
        if self.required_joint_torque_nm is not None and (
            not math.isfinite(self.required_joint_torque_nm)
            or self.required_joint_torque_nm <= 0.0
        ):
            raise ValueError("required_joint_torque_nm must be positive and finite")
        return self


class SectionSizingSpec(BaseModel):
    """An explicit section or a first-pass bending sizing assumption.

    ``bending_screen`` is intentionally a simple cantilever screen.  It is
    useful for producing a constructible first candidate from an architectural
    load, but does not replace the structural verifier or external FEA.
    """

    model_config = ConfigDict(extra="forbid")

    method: Literal["explicit", "bending_screen"] = "explicit"
    section_m: tuple[float, float] | None = None
    wall_thickness_m: float | None = None
    material: str = "6061-T6 aluminium"
    load_force_n: float | None = None
    safety_factor: float = 2.0
    allowable_yield_fraction: float = 0.35
    aspect_ratio: float = 1.0
    minimum_section_m: float = 0.020
    maximum_section_m: float = 0.250
    manufacturing: ManufacturingEvidenceSpec = Field(default_factory=ManufacturingEvidenceSpec)

    @model_validator(mode="after")
    def _valid_section(self) -> SectionSizingSpec:
        if self.method == "explicit":
            if self.section_m is None:
                raise ValueError("explicit section sizing needs section_m")
        else:
            if self.load_force_n is None:
                raise ValueError("bending_screen section sizing needs load_force_n")
            material = resolve_material(self.material)
            if material.yield_strength_pa is None:
                raise ValueError(
                    f"material {material.name!r} has no yield strength for bending_screen"
                )
        if self.section_m is not None:
            width, height = (float(item) for item in self.section_m)
            valid = width > 0.0 and height > 0.0 and all(
                math.isfinite(item) for item in (width, height)
            )
            if not valid:
                raise ValueError("section_m must contain positive finite values")
            self.section_m = (width, height)
        if self.wall_thickness_m is not None and (
            not math.isfinite(self.wall_thickness_m) or self.wall_thickness_m <= 0.0
        ):
            raise ValueError("wall_thickness_m must be positive and finite")
        for value, field in (
            (self.safety_factor, "safety_factor"),
            (self.allowable_yield_fraction, "allowable_yield_fraction"),
            (self.aspect_ratio, "aspect_ratio"),
            (self.minimum_section_m, "minimum_section_m"),
            (self.maximum_section_m, "maximum_section_m"),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{field} must be positive and finite")
        if not 0.0 < self.allowable_yield_fraction <= 1.0:
            raise ValueError("allowable_yield_fraction must be in (0, 1]")
        if self.minimum_section_m > self.maximum_section_m:
            raise ValueError("minimum_section_m cannot exceed maximum_section_m")
        if self.load_force_n is not None and (
            not math.isfinite(self.load_force_n) or self.load_force_n <= 0.0
        ):
            raise ValueError("load_force_n must be positive and finite")
        return self


class RootIntentSpec(BaseModel):
    """The anchored initial member of an architecture program."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str = ""
    span_m: Vector3
    section: SectionSizingSpec
    mass_kg: float | None = None
    mass_status: Literal["measured", "manufacturer", "estimated", "missing"] = "missing"
    color_hex: str = "#9AA5AF"

    @model_validator(mode="after")
    def _valid_root(self) -> RootIntentSpec:
        self.span_m = _finite_vector(self.span_m, "root span_m", nonzero=True)
        if self.mass_kg is not None and (
            not math.isfinite(self.mass_kg) or self.mass_kg <= 0.0
        ):
            raise ValueError("root mass_kg must be positive and finite")
        if self.mass_kg is None and self.mass_status != "missing":
            raise ValueError("root mass_status needs a supplied mass_kg")
        return self


class SerialChainIntent(BaseModel):
    """A topology-neutral chain joining a named parent anchor to an end offset.

    ``parent`` is either the root id or an earlier chain id; in the latter case
    it means that chain's terminal segment.  The order therefore describes a
    rooted tree without requiring the caller to know compiler-generated ids.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str = ""
    parent: str
    parent_attachment_m: Vector3
    end_offset_m: Vector3
    joints: list[IntentJointSpec] = Field(min_length=1)
    segment_length_weights: list[float] = Field(default_factory=list)
    section: SectionSizingSpec
    interface_outer_radius_m: float | None = None
    interface_wall_m: float | None = None
    interface_length_m: float | None = None
    color_hex: str = "#9AA5AF"
    mass_per_segment_kg: float | None = None
    mass_status: Literal["measured", "manufacturer", "estimated", "missing"] = "missing"
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_chain(self) -> SerialChainIntent:
        if not self.id.strip() or not self.parent.strip():
            raise ValueError("chain id and parent must be non-empty")
        self.parent_attachment_m = _finite_vector(
            self.parent_attachment_m, "parent_attachment_m"
        )
        self.end_offset_m = _finite_vector(self.end_offset_m, "end_offset_m", nonzero=True)
        if self.segment_length_weights:
            if len(self.segment_length_weights) != len(self.joints):
                raise ValueError("segment_length_weights must match the joint count")
            if any(not math.isfinite(item) or item <= 0.0 for item in self.segment_length_weights):
                raise ValueError("segment_length_weights must contain positive finite values")
        if self.mass_per_segment_kg is not None and (
            not math.isfinite(self.mass_per_segment_kg) or self.mass_per_segment_kg <= 0.0
        ):
            raise ValueError("mass_per_segment_kg must be positive and finite")
        if self.mass_per_segment_kg is None and self.mass_status != "missing":
            raise ValueError("mass_status needs mass_per_segment_kg")
        values = (
            self.interface_outer_radius_m,
            self.interface_wall_m,
            self.interface_length_m,
        )
        if any(value is not None for value in values):
            if any(value is None for value in values):
                raise ValueError(
                    "joint interface radius, wall, and length must be supplied together"
                )
            outer, wall, length = (float(value) for value in values)  # type: ignore[arg-type]
            if outer <= 0.0 or wall <= 0.0 or length <= 0.0 or wall >= outer:
                raise ValueError("joint interface dimensions are invalid")
        return self


class ArchitectureIntentSpec(BaseModel):
    """A general architecture brief compiled to Franklin's functional IR."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    id: str
    name: str
    description: str = ""
    root_transform: StructureTransformSpec
    free_standing: bool = True
    root: RootIntentSpec
    chains: list[SerialChainIntent] = Field(default_factory=list)
    contract: MorphologyContract = Field(default_factory=MorphologyContract)
    random_seed: int = 0

    @model_validator(mode="after")
    def _valid_program(self) -> ArchitectureIntentSpec:
        ids = [item.id for item in self.chains]
        duplicates = [item for item, count in Counter(ids).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate chain ids {duplicates}")
        known = {self.root.id}
        for chain in self.chains:
            if chain.id == self.root.id:
                raise ValueError("a chain id cannot reuse the root id")
            if chain.parent not in known:
                raise ValueError(
                    f"chain {chain.id!r} parent {chain.parent!r} must be the root "
                    "or an earlier chain"
                )
            known.add(chain.id)
        return self

    @property
    def content_sha256(self) -> str:
        return _sha256(self.model_dump(mode="json"))


def _section_for(
    section: SectionSizingSpec, *, span_m: float
) -> tuple[tuple[float, float], dict[str, Any]]:
    """Return an explicit or bounded conservative first-pass section.

    For a square section, the elastic section modulus is ``s^3 / 6``.  The
    screen sizes ``s`` from declared cantilever moment and allowable handbook
    yield stress.  Hollow-wall effects, local buckling, holes, joints, fatigue,
    and off-axis loading intentionally remain for structural analysis.
    """

    if section.method == "explicit":
        assert section.section_m is not None
        return section.section_m, {
            "method": "explicit",
            "status": "declared_geometry",
            "section_m": list(section.section_m),
        }
    material = resolve_material(section.material)
    assert section.load_force_n is not None
    assert material.yield_strength_pa is not None
    allowable = (
        material.yield_strength_pa
        * section.allowable_yield_fraction
        / section.safety_factor
    )
    moment = section.load_force_n * span_m
    # Rectangular solid approximation about the strong axis: Z = b*h^2 / 6,
    # with b = h / aspect_ratio.  Thus h = cbrt(6*M*aspect/Zstress).
    height = (6.0 * moment * section.aspect_ratio / allowable) ** (1.0 / 3.0)
    height = min(max(height, section.minimum_section_m), section.maximum_section_m)
    width = height / section.aspect_ratio
    return (width, height), {
        "method": "bending_screen",
        "status": "computed_from_declared_load",
        "span_m": span_m,
        "load_force_n": section.load_force_n,
        "moment_nm": moment,
        "material": material.name,
        "yield_strength_pa": material.yield_strength_pa,
        "allowable_stress_pa": allowable,
        "safety_factor": section.safety_factor,
        "allowable_yield_fraction": section.allowable_yield_fraction,
        "section_m": [width, height],
        "not_included": [
            "hollow-section reduction and local buckling",
            "joint, fastener, and interface load paths",
            "fatigue, impact, and manufacturing tolerance",
            "external FEA and physical validation",
        ],
    }


@gated("physical_agent.hardware.architecture_synthesis.synthesize_functional_morphology")
def synthesize_functional_morphology(
    specification: ArchitectureIntentSpec | dict[str, Any],
) -> tuple[FunctionalMorphologySpec, dict[str, Any]]:
    """Compile one architecture intent into the ordinary functional graph."""

    source = (
        specification
        if isinstance(specification, ArchitectureIntentSpec)
        else ArchitectureIntentSpec.model_validate(specification)
    )
    root_section, root_sizing = _section_for(
        source.root.section, span_m=float(np.linalg.norm(source.root.span_m))
    )
    root = FunctionalSegmentSpec(
        id=source.root.id,
        name=source.root.name or source.root.id,
        span_m=source.root.span_m,
        section_m=root_section,
        wall_thickness_m=source.root.section.wall_thickness_m,
        material=source.root.section.material,
        color_hex=source.root.color_hex,
        mass_kg=source.root.mass_kg,
        mass_status=source.root.mass_status,
        manufacturing=source.root.section.manufacturing,
        metadata={"architecture_sizing": root_sizing, "architecture_role": "root"},
    )
    segments = [root]
    anchors = {source.root.id: source.root.id}
    chain_reports: list[dict[str, Any]] = []

    for chain in source.chains:
        parent = anchors[chain.parent]
        total = float(np.linalg.norm(chain.end_offset_m))
        weights = chain.segment_length_weights or [1.0] * len(chain.joints)
        scale = sum(weights)
        last = parent
        link_ids: list[str] = []
        sizing_rows: list[dict[str, Any]] = []
        for index, joint in enumerate(chain.joints):
            fraction = weights[index] / scale
            span = tuple(float(value) * fraction for value in chain.end_offset_m)
            section, sizing = _section_for(chain.section, span_m=total * fraction)
            segment_id = f"{chain.id}.link_{index + 1}"
            attachment = chain.parent_attachment_m if index == 0 else tuple(segments[-1].span_m)
            # `last` is the actual parent.  Retain every generated segment in a
            # map rather than making an assumption about ordering outside this loop.
            parent_segment = next(item for item in segments if item.id == last)
            attachment = chain.parent_attachment_m if index == 0 else parent_segment.span_m
            segment = FunctionalSegmentSpec(
                id=segment_id,
                name=joint.name or segment_id,
                parent=last,
                parent_attachment_m=attachment,
                span_m=span,
                section_m=section,
                wall_thickness_m=chain.section.wall_thickness_m,
                material=chain.section.material,
                color_hex=chain.color_hex,
                joint_kind=joint.kind,
                joint_axis_in_parent=joint.axis_in_parent,
                joint_limits=joint.limits,
                joint_pose=joint.pose,
                interface_outer_radius_m=(
                    chain.interface_outer_radius_m if joint.kind == "revolute" else None
                ),
                interface_wall_m=(
                    chain.interface_wall_m if joint.kind == "revolute" else None
                ),
                interface_length_m=(
                    chain.interface_length_m if joint.kind == "revolute" else None
                ),
                mass_kg=chain.mass_per_segment_kg,
                mass_status=chain.mass_status,
                manufacturing=chain.section.manufacturing,
                metadata={
                    **chain.metadata,
                    "architecture_chain": chain.id,
                    "architecture_joint_index": index,
                    "architecture_sizing": sizing,
                    "required_joint_torque_nm": joint.required_joint_torque_nm,
                },
            )
            segments.append(segment)
            link_ids.append(segment_id)
            sizing_rows.append(sizing)
            last = segment_id
        anchors[chain.id] = last
        chain_reports.append(
            {
                "id": chain.id,
                "parent": chain.parent,
                "terminal_segment": last,
                "segment_ids": link_ids,
                "joint_count": sum(item.kind != "fixed" for item in chain.joints),
                "sizing": sizing_rows,
            }
        )

    compiled = FunctionalMorphologySpec(
        id=source.id,
        name=source.name,
        description=source.description,
        root_transform=source.root_transform,
        free_standing=source.free_standing,
        segments=segments,
        contract=source.contract,
        random_seed=source.random_seed,
    )
    report = {
        "schema": "franklin.architecture_synthesis.v1",
        "source_sha256": source.content_sha256,
        "functional_morphology_sha256": compiled.content_sha256,
        "root_segment": source.root.id,
        "chain_count": len(source.chains),
        "segment_count": len(segments),
        "movable_joint_count": sum(item.joint_kind != "fixed" for item in segments),
        "chains": chain_reports,
        "fidelity": "intent_to_constructive_parametric_candidate",
        "physical_validation": False,
        "not_included": [
            "topology search from unconstrained natural language",
            "joint and fastener release detail",
            "external FEA, fatigue, and physical validation",
        ],
    }
    report["artifact_sha256"] = _sha256(report)
    return compiled, report


def architecture_intent_schema() -> dict[str, Any]:
    return ArchitectureIntentSpec.model_json_schema()


__all__ = [
    "ArchitectureIntentSpec",
    "IntentJointSpec",
    "RootIntentSpec",
    "SectionSizingSpec",
    "SerialChainIntent",
    "architecture_intent_schema",
    "synthesize_functional_morphology",
]
