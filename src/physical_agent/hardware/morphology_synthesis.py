"""Requirements-to-geometry synthesis for arbitrary articulated mechanisms.

The articulated IR is intentionally explicit: every solid and frame is named.
That makes it a good compilation target, but a poor authoring format for an
agent that is still deciding the mechanism.  This module supplies the missing
source language.  A functional graph describes load-carrying spans, attachment
locations, joint axes, manufacturing evidence, and acceptance requirements.
It deterministically expands those statements into constructive geometry and
the ordinary :mod:`articulated_structure` IR. Generated members are dressed
by default (joint housings, tapered links, covers, cable exits) so a compiled
machine reads as one product, not a stack of boxes. ``envelope_style="prism"``
keeps the older rectangular envelope.

There is no morphology table here.  A body, arm, walking machine, deployable
mechanism, or gimbal is the graph supplied by the caller.  Missing tolerance or
load evidence remains missing; the synthesizer never turns a chosen dimension
into proof that the dimension is strong enough.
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

from .articulated_structure import (
    ArticulatedStructureSpec,
    StructureJointSpec,
    StructureLinkSpec,
    StructureSiteSpec,
    StructureSolidSpec,
    StructureTransformSpec,
    compile_articulated_structure,
)
from .mechanism_dress import (
    SCHEMA as DRESS_SCHEMA,
    dress_link_solids,
    joint_span_clearance_m,
)
from .morphology import MorphologyContract, apply_morphology_contract
from .solids import Transform

Vector3 = tuple[float, float, float]
JointKind = Literal["fixed", "prismatic", "revolute"]
EvidenceStatus = Literal["measured", "manufacturer", "estimated", "declared", "missing"]


def _vector(value: Vector3, field: str) -> Vector3:
    result = tuple(float(item) for item in value)
    if len(result) != 3 or not all(math.isfinite(item) for item in result):
        raise ValueError(f"{field} must contain three finite SI values")
    return result  # type: ignore[return-value]


def _norm(value: Vector3) -> float:
    return float(np.linalg.norm(np.asarray(value, dtype=float)))


def _x_for_z(z_axis: Vector3) -> Vector3:
    """A deterministic local +X that is not parallel to ``z_axis``."""

    z = np.asarray(z_axis, dtype=float)
    z = z / np.linalg.norm(z)
    trial = np.array([1.0, 0.0, 0.0])
    if abs(float(np.dot(z, trial))) > 0.85:
        trial = np.array([0.0, 0.0, 1.0])
    x = trial - z * float(np.dot(trial, z))
    x = x / np.linalg.norm(x)
    return tuple(float(item) for item in x)  # type: ignore[return-value]


class ManufacturingEvidenceSpec(BaseModel):
    """Fabrication and load evidence carried onto every generated link."""

    model_config = ConfigDict(extra="forbid")

    process: str = ""
    tolerance_m: float | None = None
    tolerance_status: EvidenceStatus = "missing"
    load_rating_force_n: float | None = None
    load_rating_moment_nm: float | None = None
    load_rating_status: EvidenceStatus = "missing"
    source: str = ""

    @model_validator(mode="after")
    def _honest_evidence(self) -> ManufacturingEvidenceSpec:
        if self.tolerance_m is not None:
            if not math.isfinite(self.tolerance_m) or self.tolerance_m <= 0.0:
                raise ValueError("tolerance_m must be positive and finite")
            if self.tolerance_status == "missing":
                raise ValueError("a supplied tolerance cannot have missing status")
        elif self.tolerance_status != "missing":
            raise ValueError("tolerance_status needs a supplied tolerance_m")
        ratings = (self.load_rating_force_n, self.load_rating_moment_nm)
        if any(value is not None for value in ratings):
            if self.load_rating_status == "missing":
                raise ValueError("a supplied load rating cannot have missing status")
        elif self.load_rating_status != "missing":
            raise ValueError("load_rating_status needs a supplied load rating")
        for value in ratings:
            if value is not None and (not math.isfinite(value) or value <= 0.0):
                raise ValueError("load ratings must be positive finite SI values")
        return self


class FunctionalSegmentSpec(BaseModel):
    """One generated load-carrying member and its proximal joint.

    ``span_m`` runs from this link's local origin to its distal point.  Children
    state their attachment position in this member with
    ``parent_attachment_m``; branches therefore need no special cases.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str = ""
    parent: str | None = None
    parent_attachment_m: Vector3 | None = None
    span_m: Vector3
    section_m: tuple[float, float]
    wall_thickness_m: float | None = None
    material: str = "6061-T6 aluminium"
    color_hex: str = "#9AA5AF"
    joint_kind: JointKind = "fixed"
    joint_axis_in_parent: Vector3 = (0.0, 0.0, 1.0)
    joint_limits: tuple[float, float] = (0.0, 0.0)
    joint_pose: float = 0.0
    interface_outer_radius_m: float | None = None
    interface_wall_m: float | None = None
    interface_length_m: float | None = None
    mass_kg: float | None = None
    mass_status: Literal["measured", "manufacturer", "estimated", "missing"] = "missing"
    manufacturing: ManufacturingEvidenceSpec = Field(default_factory=ManufacturingEvidenceSpec)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_segment(self) -> FunctionalSegmentSpec:
        self.span_m = _vector(self.span_m, "span_m")
        self.joint_axis_in_parent = _vector(self.joint_axis_in_parent, "joint_axis_in_parent")
        if _norm(self.span_m) <= 1e-6:
            raise ValueError(f"segment {self.id!r} span must be longer than 1 µm")
        if _norm(self.joint_axis_in_parent) <= 1e-9:
            raise ValueError(f"segment {self.id!r} joint axis cannot be zero")
        width, height = (float(value) for value in self.section_m)
        if not all(math.isfinite(value) and value > 0.0 for value in (width, height)):
            raise ValueError(f"segment {self.id!r} section_m must be positive")
        self.section_m = (width, height)
        if self.wall_thickness_m is not None:
            wall = float(self.wall_thickness_m)
            if wall <= 0.0 or 2.0 * wall >= min(width, height):
                raise ValueError(
                    f"segment {self.id!r} wall_thickness_m must leave a hollow section"
                )
        if self.parent is None:
            if self.parent_attachment_m is not None:
                raise ValueError("the root segment cannot have parent_attachment_m")
            if self.joint_kind != "fixed":
                raise ValueError("the root segment has no proximal joint")
        elif self.parent_attachment_m is None:
            raise ValueError(f"segment {self.id!r} needs parent_attachment_m")
        else:
            self.parent_attachment_m = _vector(self.parent_attachment_m, "parent_attachment_m")
        low, high = (float(value) for value in self.joint_limits)
        self.joint_limits = (low, high)
        if self.joint_kind == "fixed":
            if self.joint_limits != (0.0, 0.0) or self.joint_pose != 0.0:
                raise ValueError("fixed joints require zero limits and pose")
        elif high <= low or not low <= self.joint_pose <= high:
            raise ValueError(f"segment {self.id!r} has invalid joint limits/pose")
        interface = (
            self.interface_outer_radius_m,
            self.interface_wall_m,
            self.interface_length_m,
        )
        if any(value is not None for value in interface):
            if any(value is None for value in interface):
                raise ValueError(
                    "interface_outer_radius_m, interface_wall_m, and "
                    "interface_length_m must be supplied together"
                )
            outer, wall, length = (float(value) for value in interface)  # type: ignore[arg-type]
            if outer <= 0.0 or wall <= 0.0 or length <= 0.0 or wall >= outer:
                raise ValueError(f"segment {self.id!r} has invalid joint interface shell")
        return self


class FunctionalMorphologySpec(BaseModel):
    """A general requirements-and-layout source program for physical design."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    id: str
    name: str
    description: str = ""
    root_transform: StructureTransformSpec
    free_standing: bool = True
    segments: list[FunctionalSegmentSpec] = Field(min_length=1)
    contract: MorphologyContract = Field(default_factory=MorphologyContract)
    random_seed: int = 0
    #: ``industrial`` is the default generated look: joint modules, tapered
    #: links, covers, cable exits. ``prism`` keeps the rectangular envelope
    #: for tests and for authors who asked for a structural box.
    envelope_style: Literal["industrial", "prism"] = "industrial"
    source_units: dict[str, str] = Field(
        default_factory=lambda: {
            "length": "m",
            "angle": "rad",
            "mass": "kg",
            "force": "N",
            "moment": "N*m",
        }
    )

    @model_validator(mode="after")
    def _valid_graph(self) -> FunctionalMorphologySpec:
        ids = [item.id for item in self.segments]
        duplicates = [item for item, count in Counter(ids).items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate segment ids {duplicates}")
        roots = [item.id for item in self.segments if item.parent is None]
        if len(roots) != 1:
            raise ValueError(f"functional morphology needs one root, found {roots}")
        known = set(ids)
        parent_of: dict[str, str] = {}
        for item in self.segments:
            if item.parent is None:
                continue
            if item.parent not in known:
                raise ValueError(f"segment {item.id!r} has missing parent {item.parent!r}")
            parent_of[item.id] = item.parent
        root = roots[0]
        for item in ids:
            seen: set[str] = set()
            cursor = item
            while cursor != root:
                if cursor in seen:
                    raise ValueError(f"functional morphology contains a cycle at {cursor!r}")
                seen.add(cursor)
                cursor = parent_of[cursor]
        expected = {
            "length": "m",
            "angle": "rad",
            "mass": "kg",
            "force": "N",
            "moment": "N*m",
        }
        if self.source_units != expected:
            raise ValueError("functional morphology input must use the declared SI contract")
        return self

    @property
    def content_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(
                self.model_dump(mode="json"),
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()


def _beam_solids(
    segment: FunctionalSegmentSpec,
    *,
    proximal_clearance_m: float = 0.0,
    distal_clearance_m: float = 0.0,
) -> list[StructureSolidSpec]:
    """Construct a solid or four-wall rectangular member along ``span_m``."""

    span = np.asarray(segment.span_m, dtype=float)
    full_length = float(np.linalg.norm(span))
    length = full_length - proximal_clearance_m - distal_clearance_m
    if length <= 1e-6:
        raise ValueError(f"segment {segment.id!r} joint clearances consume its full span")
    z_axis = span / full_length
    x_axis = np.asarray(_x_for_z(tuple(z_axis)), dtype=float)
    centre = z_axis * (proximal_clearance_m + length / 2.0)
    base = Transform.from_basis(x_axis, z_axis, centre)
    width, height = segment.section_m

    def solid(size: tuple[float, float, float], offset: Vector3) -> StructureSolidSpec:
        transform = base.compose(Transform(position_m=offset))
        return StructureSolidSpec(
            shape="box",
            size_m=size,
            position_m=transform.position_m,
            rotation_euler_xyz_rad=transform.rotation_euler_xyz_rad,
            color_hex=segment.color_hex,
        )

    wall = segment.wall_thickness_m
    if wall is None:
        return [solid((width, height, length), (0.0, 0.0, 0.0))]
    return [
        solid((wall, height, length), (-(width - wall) / 2.0, 0.0, 0.0)),
        solid((wall, height, length), ((width - wall) / 2.0, 0.0, 0.0)),
        solid((width - 2.0 * wall, wall, length), (0.0, -(height - wall) / 2.0, 0.0)),
        solid((width - 2.0 * wall, wall, length), (0.0, (height - wall) / 2.0, 0.0)),
    ]


def _joint_collar(segment: FunctionalSegmentSpec) -> StructureSolidSpec | None:
    if segment.parent is None or segment.interface_outer_radius_m is None:
        return None
    axis = tuple(-float(value) for value in segment.joint_axis_in_parent)
    transform = Transform.from_basis(_x_for_z(axis), axis, (0.0, 0.0, 0.0))
    outer = float(segment.interface_outer_radius_m)
    wall = float(segment.interface_wall_m or 0.0)
    return StructureSolidSpec(
        shape="tube",
        radius_m=outer,
        inner_radius_m=outer - wall,
        height_m=float(segment.interface_length_m),
        position_m=transform.position_m,
        rotation_euler_xyz_rad=transform.rotation_euler_xyz_rad,
        color_hex=segment.color_hex,
    )


def synthesize_articulated_spec(
    specification: FunctionalMorphologySpec | dict[str, Any],
) -> tuple[ArticulatedStructureSpec, dict[str, Any]]:
    """Expand one functional graph into the existing explicit articulated IR."""

    source = (
        specification
        if isinstance(specification, FunctionalMorphologySpec)
        else FunctionalMorphologySpec.model_validate(specification)
    )
    by_id = {item.id: item for item in source.segments}
    sites: dict[str, list[StructureSiteSpec]] = {item.id: [] for item in source.segments}
    joints: list[StructureJointSpec] = []

    # Approximate segment origins in the root frame (attachments only). Used so
    # distal hinges whose attachment is along the limb — orthogonal to the joint
    # axis — still face outboard on opposite sides of a branched machine.
    root_positions: dict[str, np.ndarray] = {}
    pending = list(source.segments)
    while pending:
        progress = False
        remaining: list[Any] = []
        for item in pending:
            if item.parent is None:
                root_positions[item.id] = np.zeros(3, dtype=float)
                progress = True
                continue
            parent_pos = root_positions.get(item.parent)
            if parent_pos is None:
                remaining.append(item)
                continue
            offset = (
                np.asarray(item.parent_attachment_m, dtype=float)
                if item.parent_attachment_m is not None
                else np.zeros(3, dtype=float)
            )
            root_positions[item.id] = parent_pos + offset
            progress = True
        if not progress:
            break
        pending = remaining

    for child in source.segments:
        if child.parent is None:
            continue
        parent = by_id[child.parent]
        axis = tuple(
            float(value) / _norm(child.joint_axis_in_parent) for value in child.joint_axis_in_parent
        )
        # Face the parent mount so +Z points outboard. Prefer the attachment
        # offset when it carries a component along the joint axis (hips /
        # shoulders). When the attachment is along the limb and orthogonal to
        # the axis (knees / elbows / ankles), use the parent's root-frame
        # lateral so opposite branches do not both stack the same world way.
        axis_vec = np.asarray(axis, dtype=float)
        lateral = 0.0
        if child.parent_attachment_m is not None:
            attachment = np.asarray(child.parent_attachment_m, dtype=float)
            lateral = float(np.dot(attachment, axis_vec))
        if abs(lateral) <= 1e-9:
            parent_pos = root_positions.get(parent.id)
            if parent_pos is not None:
                lateral = float(np.dot(parent_pos, axis_vec))
        if abs(lateral) > 1e-9 and lateral < 0.0:
            axis = tuple(-float(value) for value in axis)
        parent_site = f"to_{child.id}"
        child_site = f"from_{parent.id}"
        evidence = child.manufacturing
        site_common = {
            "interface_class": "generated_rotary_module"
            if child.joint_kind == "revolute"
            else "generated_structural_joint",
            "mount_envelope_radius_m": child.interface_outer_radius_m,
            "mount_envelope_depth_m": child.interface_length_m,
            "tolerance_m": evidence.tolerance_m,
            "load_limit_force_n": evidence.load_rating_force_n,
            "load_limit_moment_nm": evidence.load_rating_moment_nm,
            "metadata": {
                "evidence_source": evidence.source,
                "synthesizer": "franklin.functional_morphology.v1",
            },
        }
        sites[parent.id].append(
            StructureSiteSpec(
                id=parent_site,
                position_m=child.parent_attachment_m,  # type: ignore[arg-type]
                x_axis=_x_for_z(axis),
                z_axis=axis,
                **site_common,
            )
        )
        child_axis = tuple(-value for value in axis)
        sites[child.id].append(
            StructureSiteSpec(
                id=child_site,
                position_m=(0.0, 0.0, 0.0),
                x_axis=_x_for_z(child_axis),
                z_axis=child_axis,
                **site_common,
            )
        )
        joints.append(
            StructureJointSpec(
                id=f"joint_{parent.id}_{child.id}",
                parent=parent.id,
                parent_site=parent_site,
                child=child.id,
                child_site=child_site,
                kind=child.joint_kind,
                limits=child.joint_limits,
                pose=child.joint_pose,
            )
        )

    industrial = source.envelope_style == "industrial"
    links: list[StructureLinkSpec] = []
    for segment in source.segments:
        span = np.asarray(segment.span_m, dtype=float)
        span_length = float(np.linalg.norm(span))
        span_axis = span / span_length
        distal_clearance = 0.0
        distal_radius = 0.0
        for child in source.segments:
            if child.parent != segment.id or child.parent_attachment_m is None:
                continue
            attachment = np.asarray(child.parent_attachment_m, dtype=float)
            along = float(np.dot(attachment, span_axis))
            lateral = float(np.linalg.norm(attachment - along * span_axis))
            if lateral > max(segment.section_m) * 0.25 or abs(along - span_length) > 1e-6:
                continue
            if industrial:
                child_clearance = joint_span_clearance_m(
                    joint_kind=child.joint_kind,
                    interface_outer_radius_m=child.interface_outer_radius_m,
                    section_m=child.section_m,
                    has_parent=True,
                )
                if child_clearance > 0.0:
                    distal_clearance = max(distal_clearance, child_clearance)
                    distal_radius = max(distal_radius, child_clearance)
            elif child.interface_outer_radius_m is not None:
                distal_clearance = max(distal_clearance, float(child.interface_outer_radius_m))
        if industrial:
            proximal_clearance = joint_span_clearance_m(
                joint_kind=segment.joint_kind,
                interface_outer_radius_m=segment.interface_outer_radius_m,
                section_m=segment.section_m,
                has_parent=segment.parent is not None,
            )
            dressed = dress_link_solids(
                segment_id=segment.id,
                span_m=segment.span_m,
                section_m=segment.section_m,
                color_hex=segment.color_hex,
                wall_thickness_m=segment.wall_thickness_m,
                joint_kind=segment.joint_kind,
                joint_axis_in_parent=segment.joint_axis_in_parent,
                interface_outer_radius_m=segment.interface_outer_radius_m,
                interface_wall_m=segment.interface_wall_m,
                interface_length_m=segment.interface_length_m,
                proximal_clearance_m=proximal_clearance,
                distal_clearance_m=distal_clearance,
                distal_radius_m=distal_radius,
                is_root=segment.parent is None,
            )
            solids = list(dressed.solids)
            sites[segment.id].extend(dressed.sites)
        else:
            proximal_clearance = (
                float(segment.interface_outer_radius_m)
                if segment.parent is not None and segment.interface_outer_radius_m is not None
                else 0.0
            )
            solids = _beam_solids(
                segment,
                proximal_clearance_m=proximal_clearance,
                distal_clearance_m=distal_clearance,
            )
            collar = _joint_collar(segment)
            if collar is not None:
                solids.append(collar)
        evidence = segment.manufacturing
        links.append(
            StructureLinkSpec(
                id=segment.id,
                name=segment.name or segment.id.replace("_", " ").title(),
                material=segment.material,
                solids=solids,
                sites=sites[segment.id],
                mass_kg=segment.mass_kg,
                mass_status=segment.mass_status,
                geometry_status="constructive_shell",
                manufacturing_process=evidence.process,
                tolerance_m=evidence.tolerance_m,
                tolerance_status=evidence.tolerance_status,
                load_rating_force_n=evidence.load_rating_force_n,
                load_rating_moment_nm=evidence.load_rating_moment_nm,
                load_rating_status=evidence.load_rating_status,
                metadata={
                    **segment.metadata,
                    "functional_span_m": list(segment.span_m),
                    "section_m": list(segment.section_m),
                    "wall_thickness_m": segment.wall_thickness_m,
                    "proximal_joint_clearance_m": proximal_clearance,
                    "distal_joint_clearance_m": distal_clearance,
                    "envelope_style": source.envelope_style,
                    "dress_schema": DRESS_SCHEMA if industrial else None,
                    "evidence_source": evidence.source,
                    "physical_validation": False,
                },
            )
        )

    root = next(item.id for item in source.segments if item.parent is None)
    compiled = ArticulatedStructureSpec(
        id=source.id,
        name=source.name,
        description=source.description,
        root_link=root,
        root_transform=source.root_transform,
        free_standing=source.free_standing,
        links=links,
        joints=joints,
    )
    report = {
        "schema": "franklin.functional_morphology_synthesis.v1",
        "source_sha256": source.content_sha256,
        "articulated_sha256": compiled.content_sha256,
        "segment_count": len(source.segments),
        "joint_count": len(joints),
        "constructive_shell_count": len(links),
        "hollow_member_count": sum(item.wall_thickness_m is not None for item in source.segments),
        "tolerance_evidence_count": sum(
            item.manufacturing.tolerance_status != "missing" for item in source.segments
        ),
        "load_rating_evidence_count": sum(
            item.manufacturing.load_rating_status != "missing" for item in source.segments
        ),
        "random_seed": source.random_seed,
        "envelope_style": source.envelope_style,
        "dress_schema": DRESS_SCHEMA if industrial else None,
        "fidelity": "constructive_parametric_geometry",
        "physical_validation": False,
    }
    report["artifact_sha256"] = hashlib.sha256(
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return compiled, report


@gated("morphology_synthesis.compile_functional_morphology")
def compile_functional_morphology(
    specification: FunctionalMorphologySpec | dict[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Synthesize geometry, compile the articulated graph, and attach its contract."""

    source = (
        specification
        if isinstance(specification, FunctionalMorphologySpec)
        else FunctionalMorphologySpec.model_validate(specification)
    )
    articulated, synthesis = synthesize_articulated_spec(source)
    assembly, structure = compile_articulated_structure(articulated)
    requirements = apply_morphology_contract(assembly, source.contract)
    assembly.parameter_records["functional_morphology"] = {
        **synthesis,
        "contract": source.contract.model_dump(mode="json"),
        "requirement_count": len(requirements),
        "source_specification": source.model_dump(mode="json"),
    }
    structure["synthesis"] = synthesis
    structure["requirement_count"] = len(requirements)
    structure["design_input_sha256"] = source.content_sha256
    return assembly, structure


def functional_morphology_schema() -> dict[str, Any]:
    return FunctionalMorphologySpec.model_json_schema()


__all__ = [
    "FunctionalMorphologySpec",
    "FunctionalSegmentSpec",
    "ManufacturingEvidenceSpec",
    "compile_functional_morphology",
    "functional_morphology_schema",
    "synthesize_articulated_spec",
]
