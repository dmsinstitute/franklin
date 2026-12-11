"""General complete physical-system specification and campaign compiler.

Franklin already has strong domain compilers, but an agent still had to stitch
their outputs together by hand.  This module is the typed integration contract
for an *arbitrary* machine: a robot, drone, mechanism, laboratory rig, or
future physical program.  It binds a co-design source to joint resources,
catalogue traceability, power, controls, manufacturing, and verification.

The compiler is intentionally conservative.  It can prove that records are
present and that the authored co-design compiles; it cannot turn an envelope
into release CAD, an estimated plant into calibrated dynamics, or a model
answer into physical validation.  Those remain explicit gaps in the report.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .codesign import CoDesignSpec, compile_codesign
from .completeness import check_completeness
from .maturity import evaluate_maturity

EvidenceStatus = Literal[
    "missing",
    "estimated",
    "declared",
    "computed",
    "simulated",
    "manufacturer",
    "measured",
    "external_fea",
]
SpecificationStage = Literal["concept", "detailed", "release"]
FindingStatus = Literal["pass", "fail", "missing", "estimated", "not_applicable"]


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


def _positive_vector(value: tuple[float, float, float], field: str) -> tuple[float, float, float]:
    result = tuple(float(item) for item in value)
    if len(result) != 3 or any(item <= 0.0 for item in result):
        raise ValueError(f"{field} must contain three positive SI values")
    return result  # type: ignore[return-value]


class PartReference(BaseModel):
    """One traceable purchased, imported, or custom part in a system BOM."""

    model_config = ConfigDict(extra="forbid")

    id: str
    role: str = ""
    status: Literal["real_component", "custom", "estimated", "missing"] = "missing"
    component_id: str = ""
    manufacturer: str = ""
    part_number: str = ""
    source_urls: list[str] = Field(default_factory=list)
    quantity: int = Field(default=1, ge=1)
    bounding_box_m: tuple[float, float, float] | None = None
    mass_kg: float | None = None
    mass_status: EvidenceStatus = "missing"
    geometry_sha256: str = ""
    drawing_sha256: str = ""
    tolerance_scheme: str = ""
    load_rating_status: EvidenceStatus = "missing"
    thermal_status: EvidenceStatus = "missing"
    notes: str = ""

    @model_validator(mode="after")
    def _honest_identity(self) -> PartReference:
        if not self.id.strip():
            raise ValueError("part id must be non-empty")
        if self.bounding_box_m is not None:
            self.bounding_box_m = _positive_vector(self.bounding_box_m, "bounding_box_m")
        if self.mass_kg is not None and self.mass_kg <= 0.0:
            raise ValueError("mass_kg must be positive when supplied")
        if self.mass_kg is None and self.mass_status != "missing":
            raise ValueError("mass_status needs mass_kg")
        if self.status == "real_component":
            if not self.component_id or not self.manufacturer or not self.part_number:
                raise ValueError(
                    "real_component requires component_id, manufacturer, and part_number"
                )
            if not self.source_urls or not all(
                url.startswith(("http://", "https://")) for url in self.source_urls
            ):
                raise ValueError("real_component requires manufacturer source_urls")
        if self.status == "custom" and not self.geometry_sha256:
            raise ValueError("custom parts require geometry_sha256")
        if self.drawing_sha256 and not self.geometry_sha256:
            raise ValueError("a drawing hash requires a corresponding geometry hash")
        if self.tolerance_scheme and self.status == "missing":
            raise ValueError("tolerance_scheme cannot belong to a missing part")
        return self


class JointResourceSpec(BaseModel):
    """The physical and electrical resources assigned to one movable joint."""

    model_config = ConfigDict(extra="forbid")

    joint: str
    actuator_part_id: str = ""
    reducer_part_id: str = ""
    bearing_part_ids: list[str] = Field(default_factory=list)
    driver_part_id: str = ""
    encoder_part_id: str = ""
    sensor_part_ids: list[str] = Field(default_factory=list)
    bus: str = ""
    bus_address: str = ""
    homing_method: str = ""
    continuous_torque_nm: float | None = None
    peak_torque_nm: float | None = None
    continuous_status: EvidenceStatus = "missing"
    transmission_status: EvidenceStatus = "missing"
    thermal_status: EvidenceStatus = "missing"
    safety_limit_nm: float | None = None
    shared_resource_group: str = ""
    notes: str = ""

    @model_validator(mode="after")
    def _valid_effort(self) -> JointResourceSpec:
        if not self.joint.strip():
            raise ValueError("joint resource needs a joint id")
        if self.continuous_torque_nm is not None and self.continuous_torque_nm <= 0.0:
            raise ValueError("continuous_torque_nm must be positive")
        if self.peak_torque_nm is not None and self.peak_torque_nm <= 0.0:
            raise ValueError("peak_torque_nm must be positive")
        if (
            self.continuous_torque_nm is not None
            and self.peak_torque_nm is not None
            and self.peak_torque_nm < self.continuous_torque_nm
        ):
            raise ValueError("peak_torque_nm cannot be below continuous_torque_nm")
        if self.safety_limit_nm is not None and self.safety_limit_nm <= 0.0:
            raise ValueError("safety_limit_nm must be positive")
        return self


class PowerSystemSpec(BaseModel):
    """System-level power and energy contract; values are SI."""

    model_config = ConfigDict(extra="forbid")

    battery_part_id: str = ""
    bms_part_id: str = ""
    bus_voltage_v: float | None = None
    continuous_current_a: float | None = None
    peak_current_a: float | None = None
    energy_wh: float | None = None
    rails: dict[str, float] = Field(default_factory=dict)
    power_budget_status: EvidenceStatus = "missing"
    battery_sag_status: EvidenceStatus = "missing"
    thermal_status: EvidenceStatus = "missing"
    grounding_scheme: str = ""
    emergency_disconnect: str = ""
    notes: str = ""

    @model_validator(mode="after")
    def _valid_power(self) -> PowerSystemSpec:
        for value, field in (
            (self.bus_voltage_v, "bus_voltage_v"),
            (self.continuous_current_a, "continuous_current_a"),
            (self.peak_current_a, "peak_current_a"),
            (self.energy_wh, "energy_wh"),
        ):
            if value is not None and value <= 0.0:
                raise ValueError(f"{field} must be positive")
        if (
            self.continuous_current_a is not None
            and self.peak_current_a is not None
            and self.peak_current_a < self.continuous_current_a
        ):
            raise ValueError("peak_current_a cannot be below continuous_current_a")
        if any(value <= 0.0 for value in self.rails.values()):
            raise ValueError("rail voltages must be positive")
        return self


class ControlSystemSpec(BaseModel):
    """Control, calibration, and safety configuration for the machine."""

    model_config = ConfigDict(extra="forbid")

    firmware_ref: str = ""
    controller_type: str = ""
    joint_gains: dict[str, dict[str, float]] = Field(default_factory=dict)
    joint_limits: dict[str, float] = Field(default_factory=dict)
    safety_constraints: list[str] = Field(default_factory=list)
    emergency_stop_ref: str = ""
    calibration_status: EvidenceStatus = "missing"
    whole_body_status: EvidenceStatus = "missing"
    gait_or_task_policy_status: EvidenceStatus = "missing"
    hardware_in_loop_status: EvidenceStatus = "missing"
    notes: str = ""


class SimulationSystemSpec(BaseModel):
    """Plant, contact, and dynamic-control evidence contract."""

    model_config = ConfigDict(extra="forbid")

    engine: str = "MuJoCo"
    plant_status: EvidenceStatus = "estimated"
    actuator_model_status: EvidenceStatus = "estimated"
    contact_model_status: EvidenceStatus = "estimated"
    friction_status: EvidenceStatus = "declared"
    contact_dynamics_status: EvidenceStatus = "missing"
    tendon_model_status: EvidenceStatus = "missing"
    balance_controller_status: EvidenceStatus = "estimated"
    gait_mpc_status: EvidenceStatus = "missing"
    gait_or_task_simulation_status: EvidenceStatus = "missing"
    calibration_evidence_ids: list[str] = Field(default_factory=list)
    contact_artifact_sha256: str = ""
    gait_mpc_artifact_sha256: str = ""
    required_scenarios: list[str] = Field(default_factory=list)
    notes: str = ""


class DetailedCADSpec(BaseModel):
    """Part-level manufacturing CAD and release evidence contract."""

    model_config = ConfigDict(extra="forbid")

    status: EvidenceStatus = "missing"
    package_id: str = ""
    package_sha256: str = ""
    part_model_status: EvidenceStatus = "missing"
    drawing_status: EvidenceStatus = "missing"
    tolerance_status: EvidenceStatus = "missing"
    process_status: EvidenceStatus = "missing"
    inspection_status: EvidenceStatus = "missing"
    structural_evidence_status: EvidenceStatus = "missing"
    artifact_ids: list[str] = Field(default_factory=list)
    notes: str = ""


class HardwareInLoopSpec(BaseModel):
    """HIL execution and traceability contract for any physical system."""

    model_config = ConfigDict(extra="forbid")

    status: EvidenceStatus = "missing"
    adapter: str = ""
    authorization_ref: str = ""
    calibration_evidence_ids: list[str] = Field(default_factory=list)
    trace_sha256: str = ""
    sample_count: int = Field(default=0, ge=0)
    emergency_stop_verified: bool = False
    notes: str = ""


class ManufacturingSystemSpec(BaseModel):
    """Manufacturing, inspection, and release evidence references."""

    model_config = ConfigDict(extra="forbid")

    stage: SpecificationStage = "concept"
    process_by_part: dict[str, str] = Field(default_factory=dict)
    step_hash_by_part: dict[str, str] = Field(default_factory=dict)
    drawing_hash_by_part: dict[str, str] = Field(default_factory=dict)
    tolerance_by_part: dict[str, str] = Field(default_factory=dict)
    structural_evidence_by_part: dict[str, str] = Field(default_factory=dict)
    inspection_plan: list[str] = Field(default_factory=list)
    assembly_sequence_ref: str = ""
    service_plan: list[str] = Field(default_factory=list)
    detailed_cad: DetailedCADSpec = Field(default_factory=DetailedCADSpec)
    notes: str = ""


class VerificationPlanItem(BaseModel):
    """Requirement-to-test row in the generated verification matrix."""

    model_config = ConfigDict(extra="forbid")

    id: str
    requirement_id: str
    method: str
    status: FindingStatus = "missing"
    evidence_ids: list[str] = Field(default_factory=list)
    pass_criteria: str = ""
    failure_recovery: str = ""
    notes: str = ""


class PhysicalSystemSpecification(BaseModel):
    """Complete, general system specification consumed by the compiler."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    id: str
    name: str
    target_stage: SpecificationStage = "concept"
    co_design: dict[str, Any]
    requirements: list[dict[str, Any]] = Field(default_factory=list)
    parts: list[PartReference] = Field(default_factory=list)
    joint_resources: list[JointResourceSpec] = Field(default_factory=list)
    power: PowerSystemSpec = Field(default_factory=PowerSystemSpec)
    controls: ControlSystemSpec = Field(default_factory=ControlSystemSpec)
    simulation: SimulationSystemSpec = Field(default_factory=SimulationSystemSpec)
    manufacturing: ManufacturingSystemSpec = Field(default_factory=ManufacturingSystemSpec)
    hil: HardwareInLoopSpec = Field(default_factory=HardwareInLoopSpec)
    verification: list[VerificationPlanItem] = Field(default_factory=list)
    end_effectors: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = ""

    @model_validator(mode="after")
    def _validate_sources(self) -> PhysicalSystemSpecification:
        if not self.id.strip() or not self.name.strip():
            raise ValueError("system specification id and name must be non-empty")
        CoDesignSpec.model_validate(self.co_design)
        part_ids = [part.id for part in self.parts]
        if len(set(part_ids)) != len(part_ids):
            raise ValueError("part ids must be unique")
        joint_ids = [item.joint for item in self.joint_resources]
        if len(set(joint_ids)) != len(joint_ids):
            raise ValueError("joint resource ids must be unique")
        verification_ids = [item.id for item in self.verification]
        if len(set(verification_ids)) != len(verification_ids):
            raise ValueError("verification ids must be unique")
        return self

    @property
    def content_sha256(self) -> str:
        return _sha256(self.model_dump(mode="json"))


class SystemDesignBrief(BaseModel):
    """Natural-language design contract passed to a systems-architect model."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    id: str
    name: str
    goal: str
    requirements: list[dict[str, Any]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    target_stage: SpecificationStage = "concept"
    candidate_count: int = Field(default=3, ge=1, le=12)
    excluded_technologies: list[str] = Field(default_factory=list)
    desired_outputs: list[str] = Field(
        default_factory=lambda: [
            "typed co-design source",
            "parts and joint-resource records",
            "power and controls contract",
            "verification matrix",
        ]
    )
    notes: str = ""

    @model_validator(mode="after")
    def _valid_brief(self) -> SystemDesignBrief:
        if not self.id.strip() or not self.name.strip() or not self.goal.strip():
            raise ValueError("design brief id, name, and goal must be non-empty")
        return self


class SpecificationFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    status: FindingStatus
    detail: str
    subjects: list[str] = Field(default_factory=list)
    evidence: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)


class PhysicalSystemSpecificationReport(BaseModel):
    """Auditable result of compiling and grading a complete specification."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.physical_system_specification.v1"
    specification_sha256: str
    assembly_id: str = ""
    compiled: bool = False
    complete: bool = False
    target_stage: SpecificationStage = "concept"
    findings: list[SpecificationFinding] = Field(default_factory=list)
    co_design: dict[str, Any] = Field(default_factory=dict)
    completeness: dict[str, Any] = Field(default_factory=dict)
    maturity: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    recovery_options: list[str] = Field(default_factory=list)
    fidelity: str = "estimated_integrated_system_spec"
    physical_validation: bool = False
    artifact_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["artifact_sha256"] = _sha256(
            {key: value for key, value in payload.items() if key != "artifact_sha256"}
        )
        return payload


def _joint_records(assembly: Any) -> list[dict[str, Any]]:
    records = assembly.parameter_records.get("articulated_structure", {}).get("joint_records", [])
    by_child = {
        str(item.get("child")): str(item.get("id"))
        for item in records
        if item.get("child") and item.get("id")
    }
    logical_to_compiled = {
        str(key): str(value)
        for key, value in (assembly.parameter_records.get("joint_identity_map") or {}).items()
    }
    compiled_to_logical = {value: key for key, value in logical_to_compiled.items()}
    result: list[dict[str, Any]] = []
    for mate in assembly.tree_mates():
        if mate.joint == "fixed":
            continue
        compiled_id = by_child.get(mate.child, mate.child)
        result.append(
            {
                "id": compiled_to_logical.get(compiled_id, compiled_id),
                "compiled_id": compiled_id,
                "child": mate.child,
                "parent": mate.parent,
                "kind": mate.joint,
                "limits": list(mate.limits),
            }
        )
    return result


def _finding(
    finding_id: str,
    status: FindingStatus,
    detail: str,
    *,
    subjects: list[str] | None = None,
    evidence: list[str] | None = None,
    recovery: list[str] | None = None,
) -> SpecificationFinding:
    return SpecificationFinding(
        id=finding_id,
        status=status,
        detail=detail,
        subjects=subjects or [],
        evidence=evidence or [],
        recovery_options=recovery or [],
    )


def _grade_specification(
    specification: PhysicalSystemSpecification,
    assembly: Any,
    co_design_report: Any,
) -> tuple[list[SpecificationFinding], list[str]]:
    parts = {part.id: part for part in specification.parts}
    joints = _joint_records(assembly)
    resources = {item.joint: item for item in specification.joint_resources}
    findings: list[SpecificationFinding] = []
    recovery: list[str] = []

    findings.append(
        _finding(
            "co_design_compile",
            "pass",
            "co-design source compiled into the ordinary Franklin assembly IR",
            evidence=[co_design_report.output_design_sha256 or ""],
        )
    )

    uncovered = [joint["id"] for joint in joints if joint["id"] not in resources]
    if uncovered:
        findings.append(
            _finding(
                "joint_resource_coverage",
                "missing",
                f"{len(uncovered)} movable joints have no resource record",
                subjects=uncovered,
                recovery=[
                    "add actuator, transmission, sensing, driver, and safety records "
                    "for every movable joint or declare a shared_resource_group"
                ],
            )
        )
        recovery.append("author joint resources for: " + ", ".join(uncovered))
    else:
        resource_gaps: list[str] = []
        referenced_parts: set[str] = set()
        for joint in joints:
            item = resources[joint["id"]]
            fields = {
                "actuator": item.actuator_part_id,
                "driver": item.driver_part_id,
                "encoder": item.encoder_part_id,
            }
            referenced_parts.update(value for value in fields.values() if value)
            if not item.actuator_part_id and not item.shared_resource_group:
                resource_gaps.append(f"{joint['id']}: actuator")
            if not item.driver_part_id and not item.shared_resource_group:
                resource_gaps.append(f"{joint['id']}: driver")
            if not item.encoder_part_id:
                resource_gaps.append(f"{joint['id']}: encoder")
            if not item.bus and not item.shared_resource_group:
                resource_gaps.append(f"{joint['id']}: bus")
            if not item.homing_method and not item.shared_resource_group:
                resource_gaps.append(f"{joint['id']}: homing")
            referenced_parts.update(item.bearing_part_ids)
            referenced_parts.update(item.sensor_part_ids)
            if item.reducer_part_id:
                referenced_parts.add(item.reducer_part_id)
        if resource_gaps:
            findings.append(
                _finding(
                    "joint_resource_closure",
                    "missing",
                    "; ".join(resource_gaps),
                    recovery=[
                        "bind real or custom resources and provide the missing "
                        "encoder/driver/bus/homing evidence"
                    ],
                )
            )
            recovery.append("close joint resource gaps before detailed design")
        else:
            findings.append(
                _finding(
                    "joint_resource_closure",
                    "pass",
                    f"all {len(joints)} movable joints have authored resource records",
                )
            )

        missing_refs = sorted(item for item in referenced_parts if item not in parts)
        if missing_refs:
            findings.append(
                _finding(
                    "catalogue_traceability",
                    "missing",
                    "resource records reference parts absent from the specification",
                    subjects=missing_refs,
                    recovery=["add each referenced part with a grounded or custom identity"],
                )
            )
            recovery.append("resolve missing part references")
        else:
            findings.append(
                _finding(
                    "catalogue_traceability",
                    "pass",
                    "all referenced joint resources resolve to specification parts",
                )
            )

    power_fields = (
        specification.power.battery_part_id,
        specification.power.bus_voltage_v,
        specification.power.continuous_current_a,
        specification.power.peak_current_a,
        specification.power.emergency_disconnect,
    )
    power_missing = [
        label
        for label, value in zip(
            (
                "battery_part_id",
                "bus_voltage_v",
                "continuous_current_a",
                "peak_current_a",
                "emergency_disconnect",
            ),
            power_fields,
            strict=True,
        )
        if value in (None, "")
    ]
    if power_missing:
        findings.append(
            _finding(
                "power_closure",
                "missing",
                "power system is incomplete: " + ", ".join(power_missing),
                recovery=["close battery/BMS, rail, current, sag, thermal, and disconnect records"],
            )
        )
        recovery.append("close the electrical power contract")
    else:
        findings.append(
            _finding("power_closure", "pass", "power rails and protection are authored")
        )

    control_missing = [
        label
        for label, value in (
            ("firmware_ref", specification.controls.firmware_ref),
            ("controller_type", specification.controls.controller_type),
            ("emergency_stop_ref", specification.controls.emergency_stop_ref),
            ("safety_constraints", specification.controls.safety_constraints),
        )
        if not value
    ]
    missing_gains = [
        joint["id"] for joint in joints if joint["id"] not in specification.controls.joint_gains
    ]
    if missing_gains:
        control_missing.append("joint_gains:" + ",".join(missing_gains))
    if control_missing:
        findings.append(
            _finding(
                "control_safety_closure",
                "missing",
                "control/safety contract is incomplete: " + "; ".join(control_missing),
                recovery=["provide bounded firmware, gains, calibration, and safety references"],
            )
        )
        recovery.append("close control and safety configuration")
    else:
        findings.append(
            _finding(
                "control_safety_closure", "pass", "control and safety references cover all joints"
            )
        )

    manufacture_missing: list[str] = []
    if specification.target_stage in {"detailed", "release"}:
        for part in specification.parts:
            if part.status in {"missing", "estimated"}:
                manufacture_missing.append(f"{part.id}:identity")
            if not part.geometry_sha256:
                manufacture_missing.append(f"{part.id}:geometry")
            if not part.drawing_sha256:
                manufacture_missing.append(f"{part.id}:drawing")
            if not part.tolerance_scheme:
                manufacture_missing.append(f"{part.id}:tolerance")
        if (
            specification.target_stage == "release"
            and not specification.manufacturing.inspection_plan
        ):
            manufacture_missing.append("inspection_plan")
    if manufacture_missing:
        findings.append(
            _finding(
                "manufacturing_release",
                "missing",
                "release-detail evidence is missing: " + ", ".join(manufacture_missing),
                recovery=[
                    "attach revisioned STEP, drawings, tolerances, processes, and "
                    "inspection evidence"
                ],
            )
        )
        recovery.append("supply detailed manufacturing evidence")
    else:
        findings.append(
            _finding(
                "manufacturing_release",
                "pass" if specification.target_stage == "concept" else "estimated",
                "manufacturing evidence is sufficient for the requested stage",
            )
        )

    cad_values = {
        "part_model": specification.manufacturing.detailed_cad.part_model_status,
        "drawing": specification.manufacturing.detailed_cad.drawing_status,
        "tolerance": specification.manufacturing.detailed_cad.tolerance_status,
        "process": specification.manufacturing.detailed_cad.process_status,
        "inspection": specification.manufacturing.detailed_cad.inspection_status,
    }
    cad_missing = [
        name for name, status in cad_values.items() if status in {"missing", "estimated"}
    ]
    if specification.target_stage in {"detailed", "release"} and cad_missing:
        findings.append(
            _finding(
                "detailed_cad_package",
                "missing",
                "part-level manufacturing CAD evidence is not closed: " + ", ".join(cad_missing),
                evidence=[specification.manufacturing.detailed_cad.package_sha256]
                if specification.manufacturing.detailed_cad.package_sha256
                else [],
                recovery=[
                    "run generate_manufacturing_cad_package and attach reviewed per-part artifacts"
                ],
            )
        )
        recovery.append("close detailed CAD, process, and inspection artifacts")
    else:
        findings.append(
            _finding(
                "detailed_cad_package",
                "pass" if specification.target_stage == "concept" else "estimated",
                "detailed CAD package is not required at the current stage"
                if specification.target_stage == "concept"
                else "detailed CAD package evidence is supplied",
            )
        )

    requirement_ids = {str(item.get("id")) for item in specification.requirements if item.get("id")}
    mapped = {item.requirement_id for item in specification.verification}
    missing_requirements = sorted(requirement_ids - mapped)
    if missing_requirements:
        findings.append(
            _finding(
                "verification_traceability",
                "missing",
                "requirements without verification rows: " + ", ".join(missing_requirements),
                recovery=[
                    "add a deterministic check, pass criterion, and evidence path "
                    "for each requirement"
                ],
            )
        )
        recovery.append("complete the verification matrix")
    elif not specification.verification and specification.requirements:
        findings.append(
            _finding("verification_traceability", "missing", "verification matrix is empty")
        )
        recovery.append("complete the verification matrix")
    else:
        findings.append(
            _finding(
                "verification_traceability", "pass", "requirements are mapped to verification rows"
            )
        )

    hil_status = specification.hil.status
    if hil_status in {
        "missing",
        "estimated",
    } and specification.controls.hardware_in_loop_status not in {"measured", "manufacturer"}:
        findings.append(
            _finding(
                "calibration_and_hil",
                "missing",
                "calibrated plant and hardware-in-loop evidence are not closed",
                recovery=[
                    "identify actuator/contact parameters and attach replayable HIL evidence"
                ],
            )
        )
        recovery.append("calibrate plant and run hardware-in-loop tests")
    else:
        findings.append(
            _finding(
                "calibration_and_hil",
                "pass",
                "HIL status is explicitly supplied",
                evidence=[specification.hil.trace_sha256] if specification.hil.trace_sha256 else [],
            )
        )

    dynamic_values = {
        "plant": specification.simulation.plant_status,
        "actuator_model": specification.simulation.actuator_model_status,
        "contact_model": specification.simulation.contact_model_status,
        "contact_dynamics": specification.simulation.contact_dynamics_status,
        "tendon_model": specification.simulation.tendon_model_status,
        "balance_controller": specification.simulation.balance_controller_status,
        "gait_mpc": specification.simulation.gait_mpc_status,
        "gait_or_task": specification.simulation.gait_or_task_simulation_status,
    }
    dynamic_missing = [
        name for name, status in dynamic_values.items() if status in {"missing", "estimated"}
    ]
    if dynamic_missing:
        findings.append(
            _finding(
                "dynamics_and_contact",
                "missing",
                "dynamics/contact/control evidence is not closed: " + ", ".join(dynamic_missing),
                recovery=[
                    "calibrate the plant and attach contact, actuator, tendon, balance, "
                    "and gait/task simulation evidence"
                ],
            )
        )
        recovery.append("close dynamics and contact evidence")
    else:
        findings.append(
            _finding(
                "dynamics_and_contact",
                "pass",
                "dynamic model and required control scenarios are evidenced",
            )
        )

    if not co_design_report.passed:
        findings.append(
            _finding(
                "co_design_verdict",
                "fail",
                "co-design did not close its requested deterministic checks",
                recovery=list(co_design_report.recovery_options),
            )
        )
        recovery.extend(co_design_report.recovery_options)
    else:
        findings.append(_finding("co_design_verdict", "pass", "co-design checks passed"))
    return findings, list(dict.fromkeys(recovery))


@gated("system_specification.compile_system_specification")
def compile_system_specification(
    specification: PhysicalSystemSpecification | dict[str, Any],
) -> tuple[Any | None, PhysicalSystemSpecificationReport]:
    """Compile and grade an arbitrary complete system specification."""

    spec = (
        specification
        if isinstance(specification, PhysicalSystemSpecification)
        else PhysicalSystemSpecification.model_validate(specification)
    )
    try:
        assembly, co_design_report = compile_codesign(spec.co_design)
    except (ValueError, TypeError, KeyError) as exc:
        report = PhysicalSystemSpecificationReport(
            specification_sha256=spec.content_sha256,
            target_stage=spec.target_stage,
            findings=[
                _finding(
                    "co_design_compile",
                    "fail",
                    f"co-design source could not compile: {exc}",
                    recovery=["repair the typed structure, drive policy, and interface references"],
                )
            ],
            recovery_options=["repair the co-design source and rerun the compiler"],
        )
        report.artifact_sha256 = report.as_dict()["artifact_sha256"]
        return None, report

    findings, recovery = _grade_specification(spec, assembly, co_design_report)
    release_detail: dict[str, Any] | None = None
    if spec.target_stage == "release":
        from .release_detail import check_release_detail

        release_detail = check_release_detail(assembly)
        if release_detail.get("passed"):
            findings.append(
                _finding(
                    "release_detail_gate",
                    "pass",
                    "all applicable fabricated instances have current release-detail evidence",
                    evidence=[str(release_detail.get("artifact_sha256") or "")],
                )
            )
        else:
            findings.append(
                _finding(
                    "release_detail_gate",
                    "missing",
                    "detailed-CAD release gate is not closed",
                    subjects=list(release_detail.get("fabricated_instances") or []),
                    evidence=[str(release_detail.get("artifact_sha256") or "")],
                    recovery=list(release_detail.get("recovery_options") or []),
                )
            )
            recovery.extend(release_detail.get("recovery_options") or [])
    complete = all(item.status == "pass" for item in findings)
    maturity = evaluate_maturity(assembly, spec.target_stage).as_dict()
    completeness = check_completeness(assembly)
    report = PhysicalSystemSpecificationReport(
        specification_sha256=spec.content_sha256,
        assembly_id=assembly.id,
        compiled=True,
        complete=complete,
        target_stage=spec.target_stage,
        findings=findings,
        co_design=co_design_report.as_dict(),
        completeness=completeness,
        maturity=maturity,
        outputs={
            "joint_records": _joint_records(assembly),
            "part_count": len(spec.parts),
            "movable_joint_count": len(_joint_records(assembly)),
            "estimated_mass_kg": assembly.mass_kg(),
            "release_detail": release_detail,
            "simulation": spec.simulation.model_dump(mode="json"),
            "manufacturing": spec.manufacturing.model_dump(mode="json"),
            "hil": spec.hil.model_dump(mode="json"),
        },
        recovery_options=recovery,
    )
    report.artifact_sha256 = report.as_dict()["artifact_sha256"]
    return assembly, report


class SystemSpecificationCandidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    specification: PhysicalSystemSpecification | dict[str, Any]
    revision_of: str | None = None
    note: str = ""

    @model_validator(mode="after")
    def _valid_candidate(self) -> SystemSpecificationCandidate:
        if not self.id.strip():
            raise ValueError("candidate id must be non-empty")
        self.specification = PhysicalSystemSpecification.model_validate(self.specification)
        if self.revision_of == self.id:
            raise ValueError("candidate cannot revise itself")
        return self


class SystemSynthesisResult(BaseModel):
    """Model proposal result; candidates remain uncompiled until a verifier runs."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.system_synthesis.v1"
    status: Literal["model", "not_configured", "error"]
    provider: str
    brief_sha256: str
    prompt_sha256: str
    response_sha256: str = ""
    candidates: list[SystemSpecificationCandidate] = Field(default_factory=list)
    validation_errors: list[str] = Field(default_factory=list)
    physical_validation: bool = False
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["candidate_count"] = len(self.candidates)
        payload["artifact_sha256"] = _sha256(payload)
        return payload


@gated("physical_agent.hardware.system_specification.synthesize_system_specifications")
def synthesize_system_specifications(
    brief: SystemDesignBrief | dict[str, Any],
    *,
    adapter: Any | None = None,
) -> SystemSynthesisResult:
    """Ask an optional model to propose typed complete-system candidates.

    This is deliberately a proposal boundary.  Candidates are schema-validated
    here and still require ``compile_system_specification`` and its
    deterministic gates before they can affect a design session.
    """

    resolved = (
        brief if isinstance(brief, SystemDesignBrief) else SystemDesignBrief.model_validate(brief)
    )
    from ..creative_roles import role_adapter_from_environment

    provider = adapter or role_adapter_from_environment()
    provider_status = provider.status()
    prompt = json.dumps(
        {
            "role": "SystemsArchitect",
            "brief": resolved.model_dump(mode="json"),
            "required_output": {
                "candidates": [
                    {
                        "id": "candidate_id",
                        "specification": PhysicalSystemSpecification.model_json_schema(),
                    }
                ]
            },
            "constraints": [
                "return JSON only",
                "do not invent manufacturer part numbers or evidence",
                "use missing or estimated statuses when data is unavailable",
                "keep topology and technology choices general rather than using a product template",
            ],
        },
        sort_keys=True,
    )
    prompt_hash = _sha256(prompt)
    brief_hash = _sha256(resolved.model_dump(mode="json"))
    if not provider_status.get("configured"):
        result = SystemSynthesisResult(
            status="not_configured",
            provider=str(provider_status.get("provider", getattr(provider, "name", "unknown"))),
            brief_sha256=brief_hash,
            prompt_sha256=prompt_hash,
            note="Set FRANKLIN_LLM_URL to enable model-backed systems-architect synthesis.",
        )
        return result
    try:
        payload = provider.complete("SystemsArchitect", prompt)
        response_hash = _sha256(payload)
        rows = payload.get("candidates") or []
        if not isinstance(rows, list):
            raise ValueError("systems architect response candidates must be a list")
    except (OSError, ValueError, TypeError, KeyError, TimeoutError, json.JSONDecodeError) as exc:
        return SystemSynthesisResult(
            status="error",
            provider=str(getattr(provider, "name", "unknown")),
            brief_sha256=brief_hash,
            prompt_sha256=prompt_hash,
            validation_errors=[str(exc)],
            note="The model response was rejected before compilation.",
        )

    candidates: list[SystemSpecificationCandidate] = []
    errors: list[str] = []
    for index, row in enumerate(rows[: resolved.candidate_count]):
        try:
            candidates.append(
                SystemSpecificationCandidate.model_validate(
                    row
                    if isinstance(row, dict)
                    else {"id": f"candidate_{index}", "specification": row}
                )
            )
        except (TypeError, ValueError) as exc:
            errors.append(f"candidate[{index}]: {exc}")
    return SystemSynthesisResult(
        status="model",
        provider=str(getattr(provider, "name", "unknown")),
        brief_sha256=brief_hash,
        prompt_sha256=prompt_hash,
        response_sha256=response_hash,
        candidates=candidates,
        validation_errors=errors,
        note="Candidates are provisional until compiled and checked by Franklin.",
    )


class SystemSpecificationCampaign(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    id: str
    name: str
    candidates: list[SystemSpecificationCandidate] = Field(min_length=1)
    max_candidates: int | None = None
    note: str = "Candidates are agent-authored; verifiers select without weakening requirements."

    @model_validator(mode="after")
    def _unique_candidates(self) -> SystemSpecificationCampaign:
        ids = [item.id for item in self.candidates]
        if len(set(ids)) != len(ids):
            raise ValueError("candidate ids must be unique")
        if self.max_candidates is not None and self.max_candidates < 1:
            raise ValueError("max_candidates must be positive")
        return self


@gated("system_specification.write_system_specification_package")
def write_system_specification_package(
    specification: PhysicalSystemSpecification | dict[str, Any],
    output_dir: str | Path,
    *,
    assembly: Any | None = None,
    report: PhysicalSystemSpecificationReport | None = None,
) -> dict[str, Any]:
    """Write a reproducible complete-system package under an explicit directory."""

    spec = (
        specification
        if isinstance(specification, PhysicalSystemSpecification)
        else PhysicalSystemSpecification.model_validate(specification)
    )
    if assembly is None or report is None:
        assembly, report = compile_system_specification(spec)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    files: dict[str, str] = {}
    spec_path = destination / "specification.json"
    spec_path.write_text(json.dumps(spec.model_dump(mode="json"), indent=2, sort_keys=True) + "\n")
    files["specification"] = str(spec_path)
    report_path = destination / "specification_report.json"
    report_path.write_text(json.dumps(report.as_dict(), indent=2, sort_keys=True) + "\n")
    files["report"] = str(report_path)
    matrix_path = destination / "verification_matrix.json"
    matrix_path.write_text(
        json.dumps(
            [item.model_dump(mode="json") for item in spec.verification], indent=2, sort_keys=True
        )
        + "\n"
    )
    files["verification_matrix"] = str(matrix_path)
    if assembly is not None:
        assembly_path = destination / "assembly.json"
        assembly_path.write_text(
            json.dumps(assembly.model_dump(mode="json"), indent=2, sort_keys=True, default=str)
            + "\n"
        )
        files["assembly"] = str(assembly_path)
    manifest = {
        "schema": "franklin.physical_system_package.v1",
        "specification_sha256": spec.content_sha256,
        "report_sha256": report.artifact_sha256,
        "files": files,
        "complete": report.complete,
        "physical_validation": False,
        "not_included": [
            "reviewed manufacturing release or inspection of fabricated parts",
            "calibrated contact/actuator plant identification from hardware",
            "physical validation or safety certification",
        ],
    }
    manifest["artifact_sha256"] = _sha256(
        {key: value for key, value in manifest.items() if key != "artifact_sha256"}
    )
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    files["manifest"] = str(manifest_path)
    return {"ok": report.compiled, "files": files, "manifest": manifest, "report": report.as_dict()}


@gated("system_specification.run_system_specification_campaign")
def run_system_specification_campaign(
    campaign: SystemSpecificationCampaign | dict[str, Any],
    *,
    workspace: str | Path = ".",
    write_package: bool = True,
) -> dict[str, Any]:
    """Compile candidates, select the strongest verified result, and package it."""

    resolved = (
        campaign
        if isinstance(campaign, SystemSpecificationCampaign)
        else SystemSpecificationCampaign.model_validate(campaign)
    )
    candidates = resolved.candidates[: resolved.max_candidates]
    results: list[dict[str, Any]] = []
    selected: tuple[int, Any, PhysicalSystemSpecificationReport] | None = None
    for index, candidate in enumerate(candidates):
        assembly, report = compile_system_specification(candidate.specification)
        result = {
            "candidate_id": candidate.id,
            "revision_of": candidate.revision_of,
            "report": report.as_dict(),
            "score": sum(item.status == "pass" for item in report.findings),
            "blocking_gap_count": sum(
                item.status in {"fail", "missing"} for item in report.findings
            ),
        }
        results.append(result)
        rank = (result["score"], -result["blocking_gap_count"], report.complete, -index)
        if selected is None or rank > selected[0]:
            selected = (rank, assembly, report)

    assert selected is not None
    selected_rank, selected_assembly, selected_report = selected
    selected_candidate = candidates[-selected_rank[3]] if selected_rank[3] < 0 else candidates[0]
    # Use the report's specification hash to find the selected candidate.  This
    # avoids relying on the negative index tie-breaker for package naming.
    selected_candidate = next(
        item
        for item in candidates
        if PhysicalSystemSpecification.model_validate(item.specification).content_sha256
        == selected_report.specification_sha256
    )
    campaign_id = f"{resolved.id}-{selected_candidate.id}"
    destination = Path(workspace) / "runs" / "system_specifications" / campaign_id
    package = (
        write_system_specification_package(
            selected_candidate.specification,
            destination,
            assembly=selected_assembly,
            report=selected_report,
        )
        if write_package
        else None
    )
    return {
        "schema": "franklin.system_specification_campaign.v1",
        "campaign_id": campaign_id,
        "selected_candidate": selected_candidate.id,
        "selected_score": selected_rank[:3],
        "candidates": results,
        "package": package,
        "complete": selected_report.complete,
        "physical_validation": False,
        "next_actions": selected_report.recovery_options,
    }


def system_specification_schema() -> dict[str, Any]:
    return {
        "brief": SystemDesignBrief.model_json_schema(),
        "specification": PhysicalSystemSpecification.model_json_schema(),
        "campaign": SystemSpecificationCampaign.model_json_schema(),
        "synthesis_result": SystemSynthesisResult.model_json_schema(),
        "physical_validation": False,
        "fidelity": "estimated_integrated_system_spec",
        "status_values": ["pass", "fail", "missing", "estimated", "not_applicable"],
    }


__all__ = [
    "ControlSystemSpec",
    "JointResourceSpec",
    "ManufacturingSystemSpec",
    "PartReference",
    "PhysicalSystemSpecification",
    "PhysicalSystemSpecificationReport",
    "PowerSystemSpec",
    "SimulationSystemSpec",
    "SpecificationFinding",
    "SystemSpecificationCampaign",
    "SystemSpecificationCandidate",
    "SystemDesignBrief",
    "SystemSynthesisResult",
    "VerificationPlanItem",
    "compile_system_specification",
    "run_system_specification_campaign",
    "system_specification_schema",
    "synthesize_system_specifications",
    "write_system_specification_package",
]
