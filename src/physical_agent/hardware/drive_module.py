"""Select and compile physical rotary drive modules into a joint tree.

A motor and reducer sitting near a joint are not a joint.  A credible module
has a stator load path to the parent, a rotating output load path to the child,
and an actuation binding on the same revolute coordinate.  This module builds
that topology by replacing one logical parent→child mate with:

``parent → reducer housing → output carrier → child``

The housing is fixed, the carrier is revolute, and the child is fixed to the
carrier.  Motor and shaft adapter are fixed branches off the housing.  Selection
is driven by analytic gravity/inertia requirements and real grounded catalogue
records when requested; unsupported requirements are refused rather than
filled with an invented actuator.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
import re
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .actuation_program import (
    ActuationProgramSpec,
    JointActuationSpec,
    RotaryActuatorSpec,
    TransmissionStageSpec,
    compile_actuation_program,
)
from .assembly import Assembly
from .catalogue import NEMA_FRAMES, STRAIN_WAVE_SIZES, CatalogPart, Port
from .editor import EditSession, make_part
from .grounded_catalogue import load_grounded_components
from .mechanics import build_chain, gravity_torque, mass_matrix
from .solids import Solid, Transform

EvidenceStatus = Literal["manufacturer", "measured", "estimated", "declared", "missing"]


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode()
    ).hexdigest()


def _slug(value: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.:-]+", "_", value).strip("_") or "item"
    return text if text[0].isalpha() else f"item_{text}"


class JointDynamicRequirement(BaseModel):
    """Agent-authored operating requirement for one logical joint."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    acceleration_rad_s2: float | None = None
    additional_peak_torque_nm: float = 0.0
    duty_cycle: float = 1.0
    design_margin: float | None = None
    maximum_module_radius_m: float | None = None
    note: str = ""

    @model_validator(mode="after")
    def _valid_requirement(self) -> JointDynamicRequirement:
        for value, field, allow_zero in (
            (self.acceleration_rad_s2, "acceleration_rad_s2", True),
            (self.additional_peak_torque_nm, "additional_peak_torque_nm", True),
            (self.design_margin, "design_margin", False),
            (self.maximum_module_radius_m, "maximum_module_radius_m", False),
        ):
            if value is None:
                continue
            if not math.isfinite(value) or value < 0.0 or (not allow_zero and value == 0.0):
                raise ValueError(f"{field} must be a finite positive SI value")
        if not 0.0 < self.duty_cycle <= 1.0:
            raise ValueError("duty_cycle must be in (0, 1]")
        return self


class DriveSelectionPolicy(BaseModel):
    """Technology-neutral constraints for deterministic candidate ranking."""

    model_config = ConfigDict(extra="forbid")

    design_margin: float = 1.5
    default_acceleration_rad_s2: float | None = None
    allowed_motor_frames: list[str] = Field(default_factory=lambda: ["NEMA14", "NEMA17", "NEMA23"])
    allowed_reducer_sizes: list[str] = Field(
        default_factory=lambda: [
            "size-11",
            "size-14",
            "size-17",
            "size-20",
            "size-25",
            "size-32",
        ]
    )
    allowed_ratios: list[int] = Field(default_factory=lambda: [50, 80, 100, 120, 160])
    requirements: list[JointDynamicRequirement] = Field(default_factory=list)
    excluded_joints: list[str] = Field(default_factory=list)
    require_grounded_components: bool = True
    #: When False, skip motor/reducer selection and interposition so the
    #: kinematic chain stays parent→child at each revolute. Studio serial-arm
    #: Propose uses this so the preview is one machine; fab-ready co-design
    #: leaves it True. Not a packaging pass.
    install_modules: bool = True
    workspace: str | None = None

    @model_validator(mode="after")
    def _valid_policy(self) -> DriveSelectionPolicy:
        if not math.isfinite(self.design_margin) or self.design_margin <= 0.0:
            raise ValueError("design_margin must be positive")
        if self.default_acceleration_rad_s2 is not None and (
            not math.isfinite(self.default_acceleration_rad_s2)
            or self.default_acceleration_rad_s2 < 0.0
        ):
            raise ValueError("default_acceleration_rad_s2 must be non-negative")
        unknown_frames = sorted(set(self.allowed_motor_frames) - set(NEMA_FRAMES))
        unknown_sizes = sorted(set(self.allowed_reducer_sizes) - set(STRAIN_WAVE_SIZES))
        if unknown_frames:
            raise ValueError(f"unknown motor frames {unknown_frames}")
        if unknown_sizes:
            raise ValueError(f"unknown reducer sizes {unknown_sizes}")
        duplicates = [
            item.joint
            for index, item in enumerate(self.requirements)
            if item.joint in {other.joint for other in self.requirements[:index]}
        ]
        if duplicates:
            raise ValueError(f"duplicate joint dynamic requirements {duplicates}")
        if len(set(self.excluded_joints)) != len(self.excluded_joints):
            raise ValueError("excluded_joints contains duplicates")
        overlap = sorted(set(self.excluded_joints) & {item.joint for item in self.requirements})
        if overlap:
            raise ValueError(
                f"excluded joints cannot also have per-joint drive requirements: {overlap}"
            )
        return self


class DriveModuleSelection(BaseModel):
    """One traceable motor/reducer choice at a computed operating load."""

    model_config = ConfigDict(extra="forbid")

    logical_joint: str
    parent: str
    motor_frame: str
    motor_component_id: str | None = None
    motor_part_number: str | None = None
    motor_manufacturer: str | None = None
    motor_source_urls: list[str] = Field(default_factory=list)
    motor_holding_torque_nm: float
    motor_mass_kg: float | None = None
    reducer_size: str
    ratio: int
    reducer_component_id: str | None = None
    reducer_part_number: str | None = None
    reducer_manufacturer: str | None = None
    reducer_source_urls: list[str] = Field(default_factory=list)
    reducer_rated_torque_nm: float
    reducer_mass_kg: float | None = None
    reducer_efficiency: float = 0.8
    gravity_torque_nm: float
    inertia_torque_nm: float
    additional_peak_torque_nm: float
    required_peak_torque_nm: float
    required_continuous_torque_nm: float
    available_peak_torque_nm: float
    continuous_margin: float
    design_margin: float
    duty_cycle: float
    evidence_status: EvidenceStatus
    selection_rank: tuple[float, float, float]
    notes: list[str] = Field(default_factory=list)


class DriveSelectionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.drive_selection.v1"
    assembly_id: str = ""
    passed: bool = False
    selections: list[DriveModuleSelection] = Field(default_factory=list)
    refused: list[dict[str, Any]] = Field(default_factory=list)
    excluded: list[dict[str, Any]] = Field(default_factory=list)
    loads: list[dict[str, Any]] = Field(default_factory=list)
    candidate_count: int = 0
    policy_sha256: str = ""
    fidelity: str = "estimated_analytic_load_and_catalogue_selection"
    physical_validation: bool = False
    artifact_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {key: value for key, value in payload.items() if key != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload


def _interface_standard(record: dict[str, Any]) -> str | None:
    for item in record.get("interfaces") or []:
        parameters = item.get("parameters") if isinstance(item, dict) else None
        if isinstance(parameters, dict) and parameters.get("standard"):
            return str(parameters["standard"])
    return None


def _motor_candidates(policy: DriveSelectionPolicy) -> list[dict[str, Any]]:
    records = [
        item
        for item in load_grounded_components(policy.workspace)
        if item.get("kind") == "rotary_actuator" and item.get("status") == "real_component"
    ]
    candidates: list[dict[str, Any]] = []
    for item in records:
        frame = _interface_standard(item)
        holding = (item.get("performance") or {}).get("holding_torque_nm")
        if frame not in policy.allowed_motor_frames or holding is None:
            continue
        candidates.append(
            {
                **item,
                "frame": frame,
                "holding_torque_nm": float(holding),
            }
        )
    if not policy.require_grounded_components:
        grounded_frames = {item["frame"] for item in candidates}
        for frame in policy.allowed_motor_frames:
            if frame in grounded_frames:
                continue
            candidates.append(
                {
                    "component_id": None,
                    "manufacturer": None,
                    "part_number": None,
                    "source_urls": [],
                    "mass_kg": None,
                    "frame": frame,
                    "holding_torque_nm": float(NEMA_FRAMES[frame]["holding_nm"]),
                    "status": "estimated",
                }
            )
    return candidates


def _reducer_candidates(policy: DriveSelectionPolicy) -> list[dict[str, Any]]:
    records = [
        item
        for item in load_grounded_components(policy.workspace)
        if item.get("kind") == "strain_wave_gearset" and item.get("status") == "real_component"
    ]
    candidates: list[dict[str, Any]] = []
    for item in records:
        performance = item.get("performance") or {}
        ratio = performance.get("ratio")
        rated = performance.get("rated_torque_nm")
        box = item.get("bounding_box_m") or []
        if ratio is None or rated is None or len(box) != 3:
            continue
        outer = max(float(box[0]), float(box[1]))
        size = min(
            STRAIN_WAVE_SIZES,
            key=lambda candidate: abs(float(STRAIN_WAVE_SIZES[candidate]["outer"]) - outer),
        )
        nominal_outer = float(STRAIN_WAVE_SIZES[size]["outer"])
        if abs(nominal_outer - outer) > max(0.003, 0.08 * outer):
            continue
        ratio_i = int(round(float(ratio)))
        if (
            size not in policy.allowed_reducer_sizes
            or ratio_i not in policy.allowed_ratios
            or ratio_i not in STRAIN_WAVE_SIZES[size]["ratios"]
        ):
            continue
        # The placeable family table and the real record can disagree.  Use
        # the lower rating until that discrepancy is resolved.
        table_rated = float(STRAIN_WAVE_SIZES[size]["rated_nm"])
        candidates.append(
            {
                **item,
                "size": size,
                "ratio": ratio_i,
                "rated_torque_nm": min(float(rated), table_rated),
                "published_rated_torque_nm": float(rated),
                "outer_m": nominal_outer,
            }
        )
    if not policy.require_grounded_components:
        grounded = {(item["size"], item["ratio"]) for item in candidates}
        for size in policy.allowed_reducer_sizes:
            spec = STRAIN_WAVE_SIZES[size]
            for ratio in spec["ratios"]:
                if ratio not in policy.allowed_ratios or (size, ratio) in grounded:
                    continue
                candidates.append(
                    {
                        "component_id": None,
                        "manufacturer": None,
                        "part_number": None,
                        "source_urls": [],
                        "mass_kg": None,
                        "status": "estimated",
                        "size": size,
                        "ratio": int(ratio),
                        "rated_torque_nm": float(spec["rated_nm"]),
                        "published_rated_torque_nm": None,
                        "outer_m": float(spec["outer"]),
                    }
                )
    return candidates


@gated("drive_module.select_drive_modules")
def select_drive_modules(
    assembly: Assembly,
    policy: DriveSelectionPolicy | dict[str, Any] | None = None,
) -> DriveSelectionReport:
    """Compute joint loads and choose the smallest grounded feasible modules."""

    policy = (
        DriveSelectionPolicy()
        if policy is None
        else policy
        if isinstance(policy, DriveSelectionPolicy)
        else DriveSelectionPolicy.model_validate(policy)
    )
    report = DriveSelectionReport(
        assembly_id=assembly.id,
        policy_sha256=_sha256(policy.model_dump(mode="json")),
    )
    if not policy.install_modules:
        # Honest empty selection: the chain is still a mechanism; drives were
        # not asked for. compile_codesign skips interposition when selections
        # is empty and still treats a passed report as converged.
        report.passed = True
        return report
    movable = [mate for mate in assembly.tree_mates() if mate.joint == "revolute"]
    if not movable:
        report.refused.append({"reason": "assembly has no revolute joints"})
        return report

    chain = build_chain(assembly, samples=4_000)
    q = {mate.child: mate.pose for mate in movable}
    gravity = gravity_torque(chain, q)
    inertia = mass_matrix(chain, q)
    index = {name: offset for offset, name in enumerate(chain.joint_names)}
    requirements = {item.joint: item for item in policy.requirements}
    identity = assembly.parameter_records.get("joint_identity_map")
    identity = identity if isinstance(identity, dict) else {}
    compiled_to_logical = {str(value): str(key) for key, value in identity.items()}
    requested_exclusions = set(policy.excluded_joints)
    observed_exclusions: set[str] = set()
    original_parents: dict[str, str] = {}
    module_records = assembly.parameter_records.get("joint_modules")
    if isinstance(module_records, list):
        for item in module_records:
            if isinstance(item, dict) and item.get("logical_joint") and item.get("parent"):
                original_parents[str(item["logical_joint"])] = str(item["parent"])
    motors = _motor_candidates(policy)
    reducers = _reducer_candidates(policy)
    report.candidate_count = len(motors) * len(reducers)

    for mate in movable:
        logical_joint = compiled_to_logical.get(mate.child, mate.child)
        if logical_joint in requested_exclusions:
            observed_exclusions.add(logical_joint)
            report.excluded.append(
                {
                    "joint": logical_joint,
                    "evaluated_joint": mate.child,
                    "reason": "reserved for explicitly compiled non-module actuation",
                }
            )
            continue
        requirement = requirements.get(logical_joint) or JointDynamicRequirement(
            joint=logical_joint
        )
        acceleration = requirement.acceleration_rad_s2
        if acceleration is None:
            acceleration = policy.default_acceleration_rad_s2
        gravity_nm = abs(float(gravity.get(mate.child, 0.0)))
        inertia_nm = (
            0.0
            if acceleration is None
            else abs(float(inertia[index[mate.child], index[mate.child]]) * acceleration)
        )
        margin = requirement.design_margin or policy.design_margin
        raw_peak = gravity_nm + inertia_nm + requirement.additional_peak_torque_nm
        required_peak = raw_peak * margin
        required_continuous = raw_peak * math.sqrt(requirement.duty_cycle) * margin
        load = {
            "joint": logical_joint,
            "evaluated_joint": mate.child,
            "parent": original_parents.get(logical_joint, mate.parent),
            "gravity_torque_nm": gravity_nm,
            "inertia_torque_nm": inertia_nm,
            "acceleration_rad_s2": acceleration,
            "additional_peak_torque_nm": requirement.additional_peak_torque_nm,
            "required_peak_torque_nm": required_peak,
            "required_continuous_torque_nm": required_continuous,
            "design_margin": margin,
            "duty_cycle": requirement.duty_cycle,
            "load_fidelity": "estimated_analytic_rigid_body",
        }
        report.loads.append(load)
        if raw_peak <= 1e-12 and acceleration is None:
            report.refused.append(
                {
                    **load,
                    "reason": (
                        "zero gravity demand and no acceleration requirement; "
                        "dynamic sizing would require an invented default"
                    ),
                    "recovery_options": ["supply acceleration_rad_s2 or additional_peak_torque_nm"],
                }
            )
            continue

        feasible: list[
            tuple[tuple[float, float, float], dict[str, Any], dict[str, Any], float]
        ] = []
        for reducer in reducers:
            radius = float(reducer["outer_m"]) / 2.0
            if (
                requirement.maximum_module_radius_m is not None
                and radius > requirement.maximum_module_radius_m
            ):
                continue
            for motor in motors:
                peak = min(
                    float(motor["holding_torque_nm"]) * 0.70 * int(reducer["ratio"]) * 0.8,
                    float(reducer["rated_torque_nm"]),
                )
                if peak + 1e-12 < required_peak:
                    continue
                if float(reducer["rated_torque_nm"]) + 1e-12 < required_continuous:
                    continue
                motor_box = (
                    motor.get("bounding_box_m") or [NEMA_FRAMES[motor["frame"]]["frame"]] * 3
                )
                volume = float(np.prod(np.asarray(motor_box, dtype=float)))
                rank = (radius, volume, peak)
                feasible.append((rank, motor, reducer, peak))
        if not feasible:
            report.refused.append(
                {
                    **load,
                    "reason": "no allowed grounded motor/reducer pair meets load and envelope",
                    "motor_candidate_count": len(motors),
                    "reducer_candidate_count": len(reducers),
                }
            )
            continue
        rank, motor, reducer, available = min(feasible, key=lambda item: item[0])
        status: EvidenceStatus = (
            "manufacturer"
            if motor.get("component_id") and reducer.get("component_id")
            else "estimated"
        )
        notes: list[str] = []
        published = reducer.get("published_rated_torque_nm")
        if (
            published is not None
            and abs(float(published) - float(reducer["rated_torque_nm"])) > 1e-9
        ):
            notes.append(
                "real record and placeable family table disagree; lower reducer rating used"
            )
        report.selections.append(
            DriveModuleSelection(
                logical_joint=logical_joint,
                parent=original_parents.get(logical_joint, mate.parent),
                motor_frame=str(motor["frame"]),
                motor_component_id=motor.get("component_id"),
                motor_part_number=motor.get("part_number"),
                motor_manufacturer=motor.get("manufacturer"),
                motor_source_urls=list(motor.get("source_urls") or []),
                motor_holding_torque_nm=float(motor["holding_torque_nm"]),
                motor_mass_kg=motor.get("mass_kg"),
                reducer_size=str(reducer["size"]),
                ratio=int(reducer["ratio"]),
                reducer_component_id=reducer.get("component_id"),
                reducer_part_number=reducer.get("part_number"),
                reducer_manufacturer=reducer.get("manufacturer"),
                reducer_source_urls=list(reducer.get("source_urls") or []),
                reducer_rated_torque_nm=float(reducer["rated_torque_nm"]),
                reducer_mass_kg=reducer.get("mass_kg"),
                gravity_torque_nm=gravity_nm,
                inertia_torque_nm=inertia_nm,
                additional_peak_torque_nm=requirement.additional_peak_torque_nm,
                required_peak_torque_nm=required_peak,
                required_continuous_torque_nm=required_continuous,
                available_peak_torque_nm=available,
                continuous_margin=(
                    float(reducer["rated_torque_nm"]) / required_continuous
                    if required_continuous > 1e-12
                    else 100.0
                ),
                design_margin=margin,
                duty_cycle=requirement.duty_cycle,
                evidence_status=status,
                selection_rank=rank,
                notes=notes,
            )
        )
    for joint in sorted(requested_exclusions - observed_exclusions):
        report.refused.append(
            {
                "joint": joint,
                "reason": "excluded joint does not name a movable logical joint",
            }
        )
    report.passed = (
        len(report.selections) + len(report.excluded) == len(movable) and not report.refused
    )
    payload = report.as_dict()
    report.artifact_sha256 = payload["artifact_sha256"]
    return report


def _stack_overlaps(assembly: Any, first: str, second: str) -> bool:
    """Whether two placed instances share any volume worth calling a clash.

    Deliberately an AABB test on the placed collision proxies rather than the
    sampled volume used by ``check_interference``: this runs inside the mate
    loop that is choosing a stand-off sign, so it has to be cheap, and at this
    point the question is only "is the link still inside the gearbox", which a
    box test answers.
    """

    import numpy as np

    try:
        placements = assembly.solve()
        boxes = []
        for name in (first, second):
            mesh = assembly.instance(name).part.collision_mesh().transformed(
                placements[name]
            )
            low, high = mesh.bounds()
            boxes.append((np.asarray(low, dtype=float), np.asarray(high, dtype=float)))
    except Exception:
        # A stand-off that cannot even be solved is not one to prefer, but it
        # is also not evidence of a clash; leave the decision to the caller's
        # next candidate.
        return True
    (low_a, high_a), (low_b, high_b) = boxes
    overlap = np.minimum(high_a, high_b) - np.maximum(low_a, low_b)
    return bool(np.all(overlap > 1e-6))


def _carrier_part(selection: DriveModuleSelection) -> CatalogPart:
    spec = STRAIN_WAVE_SIZES[selection.reducer_size]
    radius = float(spec["outer"]) * 0.38
    thickness = max(float(spec["width"]) * 0.24, 0.004)
    # Hole geometry lives on bolt_pattern (expanded by fastener_schedule).
    # Explicit clearance_hole ports would fail interfaces_closed as unmated
    # until fastener instances are placed — schedule ISO lines are enough for
    # a shop kit without inventing placed-hardware mates.
    hole_count = 6
    hole_diameter_m = 0.003
    pitch_circle_m = float(spec["outer"]) * 0.62
    return CatalogPart(
        id=f"carrier_{selection.reducer_size.replace('-', '')}",
        name=f"Joint output carrier, {selection.reducer_size}",
        category="custom",
        standard="generated reducer-output carrier",
        material="6061-T6 aluminium",
        solids=[
            Solid(
                shape="tube",
                radius_m=radius,
                inner_radius_m=radius * 0.35,
                height_m=thickness,
                color_hex="#A7B0BA",
                material="6061-T6 aluminium",
            )
        ],
        ports=[
            Port(
                id="reducer_output",
                kind="bolt_pattern",
                transform=Transform(position_m=(0.0, 0.0, -thickness / 2.0)),
                designation=f"{hole_count} x M3 on {pitch_circle_m * 1000:.0f} mm PCD",
                parameters={
                    "generated_for": selection.reducer_size,
                    "spacing_m": pitch_circle_m,
                    "count": hole_count,
                    "hole_diameter_m": hole_diameter_m,
                },
            ),
            Port(
                id="child_mount",
                kind="face",
                transform=Transform(
                    position_m=(0.0, 0.0, thickness / 2.0),
                    rotation_euler_xyz_rad=(math.pi, 0.0, 0.0),
                ),
                parameters={"interface_class": "structural_child_mount"},
            ),
        ],
        parameters={
            "builder": "generated_joint_output_carrier",
            "procurement": "fabricate",
            "fabrication": (
                "export STEP or STL; FFF print or machine from aluminium stock"
            ),
            "geometry_status": "constructive_shell",
            "tolerance_status": "missing",
            "load_rating_status": "estimated",
            "rated_torque_nm": selection.reducer_rated_torque_nm,
            "source_unit": "N*m",
        },
    )


def _shaft_adapter_part(selection: DriveModuleSelection) -> CatalogPart:
    motor_d = float(NEMA_FRAMES[selection.motor_frame]["shaft_d"])
    gear_d = float(STRAIN_WAVE_SIZES[selection.reducer_size]["bore"])
    length = max(0.012, gear_d * 0.9)
    radius = max(motor_d, gear_d) * 0.70
    return CatalogPart(
        id=(
            f"shaft_adapter_{selection.motor_frame.lower()}_"
            f"{selection.reducer_size.replace('-', '')}"
        ),
        name=f"Generated shaft adapter {selection.motor_frame} to {selection.reducer_size}",
        category="custom",
        standard="generated concentric motor-to-wave-generator adapter",
        material="carbon steel",
        solids=[
            Solid(
                shape="tube",
                radius_m=radius,
                inner_radius_m=min(motor_d, gear_d) * 0.35,
                height_m=length,
                color_hex="#777F87",
                material="carbon steel",
            )
        ],
        ports=[
            Port(
                id="gear_shaft",
                kind="shaft",
                transform=Transform(position_m=(0.0, 0.0, -length / 2.0)),
                parameters={"diameter_m": gear_d},
            ),
            Port(
                id="motor_bore",
                kind="bore",
                transform=Transform(
                    position_m=(0.0, 0.0, length / 2.0),
                    rotation_euler_xyz_rad=(math.pi, 0.0, 0.0),
                ),
                parameters={"diameter_m": motor_d},
            ),
        ],
        parameters={
            "builder": "generated_shaft_adapter",
            "procurement": "fabricate",
            "fabrication": (
                "export STEP or STL; machine from carbon steel bar stock"
            ),
            "geometry_status": "constructive_shell",
            "tolerance_status": "missing",
            "load_rating_status": "missing",
            "motor_shaft_diameter_m": motor_d,
            "reducer_input_diameter_m": gear_d,
        },
    )


class JointModuleBuild(BaseModel):
    model_config = ConfigDict(extra="forbid")

    logical_joint: str
    compiled_joint: str = ""
    parent: str = ""
    child: str = ""
    housing: str = ""
    output_carrier: str = ""
    shaft_adapter: str = ""
    motor: str = ""
    mounted: bool = False
    problems: list[str] = Field(default_factory=list)
    selection: DriveModuleSelection

    @property
    def built(self) -> bool:
        return self.mounted and not self.problems

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["built"] = self.built
        payload["instances"] = [
            self.housing,
            self.output_carrier,
            self.shaft_adapter,
            self.motor,
        ]
        payload["fidelity"] = "estimated_constructive_joint_module"
        payload["physical_validation"] = False
        return payload


def _stamp_grounding(part: CatalogPart, selection: DriveModuleSelection, *, role: str) -> None:
    if role == "motor":
        values = {
            "component_id": selection.motor_component_id,
            "manufacturer": selection.motor_manufacturer,
            "part_number": selection.motor_part_number,
            "source_urls": selection.motor_source_urls,
            "capability_status": selection.evidence_status,
            "holding_torque_nm": selection.motor_holding_torque_nm,
        }
        if selection.motor_mass_kg is not None:
            part.mass_kg = selection.motor_mass_kg
    else:
        values = {
            "component_id": selection.reducer_component_id,
            "manufacturer": selection.reducer_manufacturer,
            "part_number": selection.reducer_part_number,
            "source_urls": selection.reducer_source_urls,
            "capability_status": selection.evidence_status,
            "rated_torque_nm": selection.reducer_rated_torque_nm,
        }
        if selection.reducer_mass_kg is not None:
            part.mass_kg = selection.reducer_mass_kg
    part.parameters["grounded_component"] = values


@gated("physical_agent.hardware.drive_module.interpose_drive_module")
def interpose_drive_module(
    editor: EditSession,
    selection: DriveModuleSelection,
) -> JointModuleBuild:
    """Atomically replace one revolute mate with a physical drive load path."""

    build = JointModuleBuild(
        logical_joint=selection.logical_joint,
        parent=selection.parent,
        child=selection.logical_joint,
        selection=selection,
    )
    scratch = editor.assembly.model_copy(deep=True)
    original = next(
        (
            mate
            for mate in scratch.tree_mates()
            if mate.child == selection.logical_joint and mate.joint == "revolute"
        ),
        None,
    )
    if original is None:
        build.problems.append(
            f"{selection.logical_joint!r} is not the child of a revolute tree mate"
        )
        return build

    stem = _slug(f"{selection.logical_joint}_drive")
    housing_id = f"{stem}_housing"
    carrier_id = f"{stem}_output"
    adapter_id = f"{stem}_adapter"
    motor_id = f"{stem}_motor"
    if any(
        candidate in {item.instance_id for item in scratch.instances}
        for candidate in (housing_id, carrier_id, adapter_id, motor_id)
    ):
        build.problems.append("joint module instance ids already exist")
        return build

    try:
        housing = make_part(
            "strain_wave_gearset",
            {"size": selection.reducer_size, "ratio": selection.ratio},
        )
        motor = make_part("stepper_motor", {"frame": selection.motor_frame})
        _stamp_grounding(housing, selection, role="reducer")
        _stamp_grounding(motor, selection, role="motor")
        carrier = _carrier_part(selection)
        adapter = _shaft_adapter_part(selection)
        scratch.mates = [mate for mate in scratch.mates if mate is not original]
        scratch.add(housing_id, housing)
        scratch.add(carrier_id, carrier)
        scratch.add(adapter_id, adapter)
        scratch.add(motor_id, motor)

        # The original parent/child frames are preserved at the two ends.  The
        # reducer's axial size now creates genuine packaging space instead of
        # overlapping decorative parts at the old zero-thickness joint plane.
        scratch.mate(
            housing_id,
            "circular_spline",
            original.parent,
            original.parent_port,
            joint="fixed",
        )
        scratch.mate(
            carrier_id,
            "reducer_output",
            housing_id,
            "output_flange",
            roll_rad=original.roll_rad,
            offset_m=original.offset_m,
            slide_m=original.slide_m,
            joint="revolute",
            joint_axis=original.joint_axis,
            limits=original.limits,
            pose=original.pose,
        )
        # Stand the child link off the reducer along the joint axis.
        #
        # ``child_mount`` sits one carrier half-thickness proud of the carrier
        # — about 2.4 mm on a size-14 — while the reducer it is bolted to is
        # 20 mm wide. Mating the link straight onto that face left it in the
        # same axial band as the housing, so every co-designed joint produced a
        # link with the gearbox inside it: 4.6 cm3 of shared material per
        # joint, reported as ``stack_interference`` and blocking the packaging
        # gate. ``joints.attach_to_joint`` has always applied this stand-off
        # when a link is put on a joint by hand; the module path never did.
        from .joints import RUNNING_CLEARANCE_M

        reducer_half = float(STRAIN_WAVE_SIZES[selection.reducer_size]["width"]) / 2.0
        child_part = scratch.instance(original.child).part
        low, high = child_part.mesh().bounds()
        # Thinnest axis is the link's thickness, and it is the thin direction
        # that stacks along the shaft.
        child_half = min(high[index] - low[index] for index in range(3)) / 2.0
        stand_off = reducer_half + RUNNING_CLEARANCE_M + child_half

        scratch.mate(
            original.child,
            original.child_port,
            carrier_id,
            "child_mount",
            joint="fixed",
            offset_m=stand_off,
        )
        scratch.mate(
            adapter_id,
            "gear_shaft",
            housing_id,
            "input_bore",
            joint="fixed",
        )
        scratch.mate(
            motor_id,
            "shaft",
            adapter_id,
            "motor_bore",
            joint="fixed",
        )
        scratch.solve()

        # Stand-off sign and magnitude: try both directions and a few larger
        # clearances. Nominal stand_off can land in an AABB dead zone where the
        # child still clips the housing; a slightly larger offset clears while
        # the opposite sign collapses the limb inboard (support polygon and
        # neighbouring stacks then fail for free-standing kits).
        import numpy as np

        def _standoff_metrics(offset: float) -> tuple[float, float] | None:
            for mate in scratch.mates:
                if mate.child == original.child and mate.parent == carrier_id:
                    mate.offset_m = offset
                    break
            try:
                scratch.solve()
            except Exception:
                return None
            if _stack_overlaps(scratch, housing_id, original.child):
                return None
            places = scratch.solve()
            # Score against a world root when present so opposite limbs do not
            # both stack the same world way and collapse the support polygon.
            # Prefer lateral spread (XY distance from root) so outboard
            # feet/arms win over a slightly closer 3-D inboard pose.
            root_ids = [
                item.instance_id
                for item in scratch.instances
                if item.world_transform is not None
            ]
            origin_id = root_ids[0] if root_ids else original.parent
            origin = np.asarray(places[origin_id].position_m, dtype=float)
            child_pos = np.asarray(places[original.child].position_m, dtype=float)
            delta = child_pos - origin
            lateral = float(np.linalg.norm(delta[:2]))
            radial = float(np.linalg.norm(delta))
            return lateral, radial

        # Magnitudes: nominal first, then inflate past housing AABB dead zones.
        magnitudes = (
            stand_off,
            stand_off * 1.25,
            stand_off * 1.5,
            stand_off * 1.75,
            stand_off * 2.0,
        )
        best_offset = stand_off
        # Maximize lateral, then radial; prefer the smallest |offset| that wins.
        best_key = (float("-inf"), float("-inf"), float("inf"))
        for magnitude in magnitudes:
            for candidate in (magnitude, -magnitude):
                metrics = _standoff_metrics(candidate)
                if metrics is None:
                    continue
                lateral, radial = metrics
                key = (lateral, radial, abs(candidate))
                if key[0] > best_key[0] + 1e-9 or (
                    abs(key[0] - best_key[0]) <= 1e-9
                    and (
                        key[1] > best_key[1] + 1e-9
                        or (
                            abs(key[1] - best_key[1]) <= 1e-9
                            and key[2] < best_key[2]
                        )
                    )
                ):
                    best_key = key
                    best_offset = candidate
        for mate in scratch.mates:
            if mate.child == original.child and mate.parent == carrier_id:
                mate.offset_m = best_offset
                break
        scratch.solve()

        findings = scratch.check_interfaces()
        failed = [item.detail for item in findings if not item.passed]
        if failed:
            raise ValueError(f"joint module interfaces failed: {failed}")
    except Exception as exc:
        build.problems.append(str(exc))
        return build

    build.housing = housing_id
    build.output_carrier = carrier_id
    build.shaft_adapter = adapter_id
    build.motor = motor_id
    build.compiled_joint = carrier_id
    build.mounted = True
    records = scratch.parameter_records.setdefault("joint_modules", [])
    records.append(build.as_dict())
    # Packaging uses the actual moving child.  ``logical_joint`` preserves the
    # user-facing graph identity for diagnostics and requirements.
    stacks = scratch.parameter_records.setdefault("drive_stacks", [])
    stacks.append(
        {
            "name": stem,
            "joint": carrier_id,
            "logical_joint": original.child,
            "actuator": motor_id,
            "gearset": housing_id,
            "instances": [housing_id, carrier_id, adapter_id, motor_id],
            "mounted": True,
            "built": True,
            "capability_status": selection.evidence_status,
            "continuous_torque_nm": selection.reducer_rated_torque_nm,
            "continuous_torque_status": selection.evidence_status,
            "continuous_reference": "joint_output",
            "selection_sha256": _sha256(selection.model_dump(mode="json")),
            "problems": [],
        }
    )
    mapping = scratch.parameter_records.setdefault("joint_identity_map", {})
    mapping[original.child] = carrier_id
    editor.replace_assembly(scratch)
    return build


@gated("drive_module.compile_selected_drive_modules")
def compile_selected_drive_modules(
    editor: EditSession,
    selections: list[DriveModuleSelection] | list[dict[str, Any]],
    *,
    coverage_required: bool = True,
) -> tuple[list[JointModuleBuild], dict[str, Any]]:
    """Interpose selected modules and compile one matching actuation program."""

    parsed = [
        item
        if isinstance(item, DriveModuleSelection)
        else DriveModuleSelection.model_validate(item)
        for item in selections
    ]
    # One outer transaction: a bad 17th joint cannot leave 16 modules behind.
    working = EditSession(editor.assembly.model_copy(deep=True))
    builds: list[JointModuleBuild] = []
    for selection in parsed:
        build = interpose_drive_module(working, selection)
        builds.append(build)
        if not build.built:
            return builds, {
                "ok": False,
                "atomic": True,
                "committed": False,
                "failed_joint": selection.logical_joint,
                "problems": build.problems,
            }

    actuators: list[RotaryActuatorSpec] = []
    stages: list[TransmissionStageSpec] = []
    bindings: list[JointActuationSpec] = []
    for build in builds:
        selection = build.selection
        actuator_id = _slug(f"actuator_{selection.logical_joint}")
        stage_id = _slug(f"reducer_{selection.logical_joint}")
        binding_id = _slug(f"binding_{selection.logical_joint}")
        actuators.append(
            RotaryActuatorSpec(
                id=actuator_id,
                name=(
                    f"{selection.motor_manufacturer or selection.motor_frame} "
                    f"{selection.motor_part_number or 'stepper'}"
                ),
                source_instance=build.motor,
                rated_torque_nm=selection.motor_holding_torque_nm * 0.70,
                peak_torque_nm=selection.motor_holding_torque_nm,
                continuous_torque_nm=selection.reducer_rated_torque_nm,
                continuous_torque_status=selection.evidence_status,
                continuous_reference="joint_output",
                capability_status=selection.evidence_status,
                mass_kg=selection.motor_mass_kg,
                metadata={
                    "logical_joint": selection.logical_joint,
                    "motor_component_id": selection.motor_component_id,
                    "reducer_component_id": selection.reducer_component_id,
                    "holding_torque_derating": 0.70,
                },
            )
        )
        stages.append(
            TransmissionStageSpec(
                id=stage_id,
                kind="rotary_ratio",
                technology="strain_wave",
                domain="rotary",
                ratio=selection.ratio,
                efficiency=selection.reducer_efficiency,
                capability_status=selection.evidence_status,
                metadata={
                    "source_instance": build.housing,
                    "component_id": selection.reducer_component_id,
                },
            )
        )
        bindings.append(
            JointActuationSpec(
                id=binding_id,
                joint=build.compiled_joint,
                actuator=actuator_id,
                stages=[stage_id],
                joint_effort_limit=selection.available_peak_torque_nm,
                duty_cycle=selection.duty_cycle,
                acceleration=(
                    selection.inertia_torque_nm / max(selection.required_peak_torque_nm, 1e-12)
                ),
                metadata={"logical_joint": selection.logical_joint},
            )
        )
    program = ActuationProgramSpec(
        id="selected_joint_modules",
        name="Load-selected physical joint modules",
        coverage_required=coverage_required,
        actuators=actuators,
        stages=stages,
        bindings=bindings,
    )
    try:
        compiled, actuation = compile_actuation_program(working.assembly, program)
    except Exception as exc:
        return builds, {
            "ok": False,
            "atomic": True,
            "committed": False,
            "problems": [f"actuation compile failed: {exc}"],
        }
    compiled.parameter_records["drive_module_compile"] = {
        "module_count": len(builds),
        "logical_to_compiled_joint": {item.logical_joint: item.compiled_joint for item in builds},
        "program_sha256": program.content_sha256,
        "actuation_sha256": actuation.get("compiled_sha256"),
    }
    editor.replace_assembly(compiled)
    report = {
        "ok": True,
        "atomic": True,
        "committed": True,
        "module_count": len(builds),
        "logical_to_compiled_joint": {item.logical_joint: item.compiled_joint for item in builds},
        "actuation": actuation,
        "fidelity": "estimated_constructive_joint_modules",
        "physical_validation": False,
    }
    report["artifact_sha256"] = _sha256(report)
    return builds, report


__all__ = [
    "DriveModuleSelection",
    "DriveSelectionPolicy",
    "DriveSelectionReport",
    "JointDynamicRequirement",
    "JointModuleBuild",
    "compile_selected_drive_modules",
    "interpose_drive_module",
    "select_drive_modules",
]
