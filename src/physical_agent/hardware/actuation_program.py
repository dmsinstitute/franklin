"""Compile agent-supplied actuation networks onto arbitrary jointed assemblies.

The representation is intentionally mechanical rather than product-specific.
Transmission stages describe coordinate transforms, efficiency, compliance,
and evidence; ``technology`` is a free label such as ``strain_wave``,
``planetary``, or ``cable_spool`` and never selects hard-coded behavior.

The compiler reduces each path to an enhanced :class:`robotics.Drive`, which is
consumed by the existing articulated MJCF and sizing adapters. Cable routes are
geometrically measured and hashed, but routing contact and capstan friction are
explicitly not promoted to simulated dynamics.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
import re
from collections import Counter
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly, Mate
from .drive_curves import TorqueSpeedPoint
from .robotics import Drive, get_drives, set_drives

Vector3 = tuple[float, float, float]
Domain = Literal["rotary", "linear"]
EvidenceStatus = Literal["manufacturer", "measured", "estimated", "declared", "missing"]
StageKind = Literal["rotary_ratio", "rotary_to_linear", "elastic", "coupling"]

_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]*$")


def _identifier(value: str, field: str) -> str:
    if not _ID.fullmatch(value):
        raise ValueError(
            f"{field} {value!r} must start with a letter and contain only "
            "letters, digits, '_', '-', '.', or ':'"
        )
    return value


def _positive(value: float | None, field: str, *, allow_zero: bool = False) -> None:
    if value is None:
        return
    if not math.isfinite(value) or value < 0.0 or (not allow_zero and value == 0.0):
        adjective = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{field} must be a finite {adjective} SI value")


class RotaryActuatorSpec(BaseModel):
    """A rotary effort source; capability may be grounded or still missing."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    source_instance: str | None = None
    rated_torque_nm: float | None = None
    peak_torque_nm: float | None = None
    continuous_torque_nm: float | None = None
    #: Coordinate frame of ``continuous_torque_nm``.  Motor datasheets usually
    #: publish shaft torque, while reducer datasheets publish allowable output
    #: torque. Comparing those values before applying the transmission is a
    #: dimensional-model error even though both use N·m.
    continuous_reference: Literal["motor", "joint_output"] = "motor"
    max_speed_rad_s: float | None = None
    rotor_inertia_kg_m2: float | None = None
    mass_kg: float | None = None
    capability_status: EvidenceStatus
    continuous_torque_status: EvidenceStatus = "missing"
    torque_speed_curve: list[TorqueSpeedPoint] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_actuator(self) -> RotaryActuatorSpec:
        _identifier(self.id, "actuator id")
        if not self.name.strip():
            raise ValueError(f"actuator {self.id!r} needs a name")
        if self.source_instance is not None:
            _identifier(self.source_instance, "source_instance")
        for value, field in (
            (self.rated_torque_nm, "rated_torque_nm"),
            (self.peak_torque_nm, "peak_torque_nm"),
            (self.continuous_torque_nm, "continuous_torque_nm"),
            (self.max_speed_rad_s, "max_speed_rad_s"),
            (self.rotor_inertia_kg_m2, "rotor_inertia_kg_m2"),
            (self.mass_kg, "mass_kg"),
        ):
            _positive(value, field)
        if (
            self.rated_torque_nm is not None
            and self.peak_torque_nm is not None
            and self.peak_torque_nm < self.rated_torque_nm
        ):
            raise ValueError(f"actuator {self.id!r} peak torque is below rated torque")
        if (
            self.continuous_reference == "motor"
            and self.continuous_torque_nm is not None
            and self.peak_torque_nm is not None
            and self.peak_torque_nm < self.continuous_torque_nm
        ):
            raise ValueError(f"actuator {self.id!r} peak torque is below continuous torque")
        if self.continuous_torque_status == "missing" and self.continuous_torque_nm is not None:
            raise ValueError(
                f"actuator {self.id!r} supplies continuous torque but marks it missing"
            )
        if self.continuous_torque_status != "missing" and self.continuous_torque_nm is None:
            raise ValueError(
                f"actuator {self.id!r} marks continuous "
                f"{self.continuous_torque_status!r} without continuous torque evidence"
            )
        # Normalized curve points only describe the *shape* of a torque curve;
        # they do not establish its absolute scale. A declared torque or a
        # placed catalogue instance is required as the capability evidence.
        has_capability = self.rated_torque_nm is not None or self.source_instance is not None
        if self.capability_status == "missing" and has_capability:
            raise ValueError(f"actuator {self.id!r} supplies capability but marks it missing")
        if self.capability_status != "missing" and not has_capability:
            raise ValueError(
                f"actuator {self.id!r} marks capability "
                f"{self.capability_status!r} without torque evidence"
            )
        return self


class TransmissionStageSpec(BaseModel):
    """One physics-typed stage in an otherwise technology-neutral path."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: StageKind
    technology: str
    domain: Domain | None = None
    ratio: float | None = None
    output_m_per_input_rad: float | None = None
    efficiency: float
    joint_side_backlash: float = 0.0
    joint_side_stiffness: float | None = None
    joint_side_damping: float | None = None
    capability_status: EvidenceStatus
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_stage(self) -> TransmissionStageSpec:
        _identifier(self.id, "stage id")
        if not self.technology.strip():
            raise ValueError(f"stage {self.id!r} needs a technology label")
        if not math.isfinite(self.efficiency) or not 0.0 < self.efficiency <= 1.0:
            raise ValueError(f"stage {self.id!r} efficiency must be in (0, 1]")
        _positive(self.joint_side_backlash, "joint_side_backlash", allow_zero=True)
        _positive(self.joint_side_stiffness, "joint_side_stiffness")
        _positive(self.joint_side_damping, "joint_side_damping", allow_zero=True)

        if self.kind == "rotary_ratio":
            _positive(self.ratio, "ratio")
            if self.domain not in {None, "rotary"}:
                raise ValueError("rotary_ratio domain is rotary")
            if self.output_m_per_input_rad is not None:
                raise ValueError("rotary_ratio does not use output_m_per_input_rad")
        elif self.kind == "rotary_to_linear":
            _positive(self.output_m_per_input_rad, "output_m_per_input_rad")
            if self.domain is not None:
                raise ValueError("rotary_to_linear domains are implied")
            if self.ratio is not None:
                raise ValueError("rotary_to_linear does not use ratio")
        else:
            if self.domain is None:
                raise ValueError(f"{self.kind} stage needs domain")
            if self.ratio is not None or self.output_m_per_input_rad is not None:
                raise ValueError(f"{self.kind} does not change coordinates")
        if self.kind == "elastic" and self.joint_side_stiffness is None:
            raise ValueError("elastic stage needs joint_side_stiffness")
        return self


class CablePointSpec(BaseModel):
    """A route point expressed in one existing link's local coordinates."""

    model_config = ConfigDict(extra="forbid")

    link: str
    position_m: Vector3

    @model_validator(mode="after")
    def _valid_point(self) -> CablePointSpec:
        _identifier(self.link, "cable point link")
        if len(self.position_m) != 3 or not all(
            math.isfinite(float(value)) for value in self.position_m
        ):
            raise ValueError("cable point position_m needs three finite SI values")
        self.position_m = tuple(float(value) for value in self.position_m)
        return self


class CableRouteSpec(BaseModel):
    """A polyline route retained as physical evidence, not decorative wiring."""

    model_config = ConfigDict(extra="forbid")

    id: str
    points: list[CablePointSpec] = Field(min_length=2)
    diameter_m: float | None = None
    pretension_n: float | None = None
    axial_stiffness_n_m: float | None = None
    route_status: EvidenceStatus
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_route(self) -> CableRouteSpec:
        _identifier(self.id, "cable route id")
        _positive(self.diameter_m, "diameter_m")
        _positive(self.pretension_n, "pretension_n", allow_zero=True)
        _positive(self.axial_stiffness_n_m, "axial_stiffness_n_m")
        return self


class JointActuationSpec(BaseModel):
    """Bind one actuator and an ordered stage path to one movable joint."""

    model_config = ConfigDict(extra="forbid")

    id: str
    joint: str
    actuator: str
    stages: list[str]
    cable_routes: list[str] = Field(default_factory=list)
    direction: Literal[-1, 1] = 1
    #: Relative fixed-tendon coordinate coefficient.  This carries routing
    #: leverage / differential sign into MJCF instead of coupling every joint
    #: with an implicit 1:1 coefficient.
    tendon_coefficient: float = 1.0
    position_gain: float | None = None
    joint_effort_limit: float | None = None
    coulomb_friction: float = 0.0
    viscous_friction: float = 0.0
    acceleration: float = 0.0
    duty_cycle: float = 1.0
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _valid_binding(self) -> JointActuationSpec:
        for value, field in (
            (self.id, "binding id"),
            (self.joint, "joint"),
            (self.actuator, "actuator"),
        ):
            _identifier(value, field)
        if len(set(self.stages)) != len(self.stages):
            raise ValueError(f"binding {self.id!r} repeats a transmission stage")
        if len(set(self.cable_routes)) != len(self.cable_routes):
            raise ValueError(f"binding {self.id!r} repeats a cable route")
        for value, field in (
            (self.position_gain, "position_gain"),
            (self.joint_effort_limit, "joint_effort_limit"),
            (self.coulomb_friction, "coulomb_friction"),
            (self.viscous_friction, "viscous_friction"),
            (self.acceleration, "acceleration"),
        ):
            _positive(value, field, allow_zero=field not in {"position_gain", "joint_effort_limit"})
        if not math.isfinite(self.duty_cycle) or not 0.0 < self.duty_cycle <= 1.0:
            raise ValueError("duty_cycle must be in (0, 1]")
        if not math.isfinite(self.tendon_coefficient) or abs(self.tendon_coefficient) <= 1e-12:
            raise ValueError("tendon_coefficient must be finite and non-zero")
        return self


class ActuationProgramSpec(BaseModel):
    """Transport-neutral actuation program for an arbitrary joint graph."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    id: str
    name: str
    coverage_required: bool
    actuators: list[RotaryActuatorSpec] = Field(min_length=1)
    stages: list[TransmissionStageSpec] = Field(default_factory=list)
    cable_routes: list[CableRouteSpec] = Field(default_factory=list)
    bindings: list[JointActuationSpec] = Field(min_length=1)
    source_units: dict[str, str] = Field(
        default_factory=lambda: {
            "length": "m",
            "angle": "rad",
            "effort_rotary": "N*m",
            "effort_linear": "N",
            "stiffness_rotary": "N*m/rad",
            "stiffness_linear": "N/m",
        }
    )

    @model_validator(mode="after")
    def _valid_program(self) -> ActuationProgramSpec:
        _identifier(self.id, "program id")
        if not self.name.strip():
            raise ValueError("actuation program name cannot be empty")
        expected_units = {
            "length": "m",
            "angle": "rad",
            "effort_rotary": "N*m",
            "effort_linear": "N",
            "stiffness_rotary": "N*m/rad",
            "stiffness_linear": "N/m",
        }
        if self.source_units != expected_units:
            raise ValueError("actuation input must use the declared SI unit contract")

        groups = {
            "actuator": [item.id for item in self.actuators],
            "stage": [item.id for item in self.stages],
            "cable route": [item.id for item in self.cable_routes],
            "binding": [item.id for item in self.bindings],
        }
        for label, values in groups.items():
            duplicates = [item for item, count in Counter(values).items() if count > 1]
            if duplicates:
                raise ValueError(f"duplicate {label} ids {duplicates}")

        actuators = set(groups["actuator"])
        stages = set(groups["stage"])
        routes = set(groups["cable route"])
        joints: set[str] = set()
        for binding in self.bindings:
            if binding.joint in joints:
                raise ValueError(f"joint {binding.joint!r} has multiple bindings")
            joints.add(binding.joint)
            if binding.actuator not in actuators:
                raise ValueError(
                    f"binding {binding.id!r} references missing actuator {binding.actuator!r}"
                )
            missing_stages = sorted(set(binding.stages) - stages)
            if missing_stages:
                raise ValueError(
                    f"binding {binding.id!r} references missing stages {missing_stages}"
                )
            missing_routes = sorted(set(binding.cable_routes) - routes)
            if missing_routes:
                raise ValueError(
                    f"binding {binding.id!r} references missing cable routes {missing_routes}"
                )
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


def _joint_map(assembly: Assembly) -> tuple[dict[str, Mate], dict[str, str]]:
    movable = {mate.child: mate for mate in assembly.tree_mates() if mate.joint != "fixed"}
    aliases = {child: child for child in movable}
    records = assembly.parameter_records.get("articulated_structure", {}).get("joint_records", [])
    for record in records:
        child = str(record.get("child") or "")
        joint_id = str(record.get("id") or "")
        if child in movable and joint_id:
            aliases[joint_id] = child
    identity = assembly.parameter_records.get("joint_identity_map")
    if isinstance(identity, dict):
        for logical, compiled in identity.items():
            if str(compiled) in movable:
                aliases[str(logical)] = str(compiled)
    return movable, aliases


def _cable_route_length(
    assembly: Assembly,
    route: CableRouteSpec,
    placements: dict[str, Any],
) -> tuple[float, list[list[float]]]:
    points: list[np.ndarray] = []
    for item in route.points:
        if item.link not in placements:
            raise ValueError(f"cable route {route.id!r} references missing link {item.link!r}")
        local = np.array([*item.position_m, 1.0], dtype=float)
        world = placements[item.link].matrix @ local
        points.append(world[:3])
    length = sum(
        float(np.linalg.norm(second - first))
        for first, second in zip(points, points[1:], strict=False)
    )
    return length, [[float(value) for value in point] for point in points]


def _series_equivalent(values: list[float]) -> float | None:
    if not values:
        return None
    return 1.0 / sum(1.0 / value for value in values)


def _compile_binding(
    binding: JointActuationSpec,
    actuator: RotaryActuatorSpec,
    path: list[TransmissionStageSpec],
    mate: Mate,
    program_id: str,
) -> tuple[Drive, dict[str, Any]]:
    domain: Domain = "rotary"
    output_per_motor_coordinate = 1.0
    efficiency = 1.0
    stiffnesses: list[float] = []
    dampings: list[float] = []
    backlash = 0.0

    stage_evidence = []
    for stage in path:
        before = domain
        if stage.kind == "rotary_ratio":
            if domain != "rotary":
                raise ValueError(
                    f"binding {binding.id!r}: rotary ratio {stage.id!r} follows "
                    f"a {domain} coordinate"
                )
            output_per_motor_coordinate /= float(stage.ratio)
        elif stage.kind == "rotary_to_linear":
            if domain != "rotary":
                raise ValueError(
                    f"binding {binding.id!r}: rotary-to-linear stage "
                    f"{stage.id!r} follows a {domain} coordinate"
                )
            output_per_motor_coordinate *= float(stage.output_m_per_input_rad)
            domain = "linear"
        elif stage.domain != domain:
            raise ValueError(
                f"binding {binding.id!r}: {stage.id!r} expects {stage.domain}, "
                f"but the path is {domain}"
            )
        efficiency *= stage.efficiency
        backlash += stage.joint_side_backlash
        if stage.kind == "elastic" and stage.joint_side_stiffness is not None:
            stiffnesses.append(stage.joint_side_stiffness)
            if stage.joint_side_damping is not None and stage.joint_side_damping > 0:
                dampings.append(stage.joint_side_damping)
        stage_evidence.append(
            {
                "stage_id": stage.id,
                "kind": stage.kind,
                "technology": stage.technology,
                "input_domain": before,
                "output_domain": domain,
                "output_per_motor_coordinate": output_per_motor_coordinate,
                "efficiency_cumulative": efficiency,
                "capability_status": stage.capability_status,
            }
        )

    joint_domain: Domain = "rotary" if mate.joint == "revolute" else "linear"
    if domain != joint_domain:
        raise ValueError(
            f"binding {binding.id!r} ends in {domain}, but joint "
            f"{binding.joint!r} is {joint_domain}"
        )
    scale = abs(output_per_motor_coordinate)
    if scale <= 0.0:
        raise ValueError(f"binding {binding.id!r} has zero coordinate transfer")

    ratio = 1.0 / scale if joint_domain == "rotary" else 1.0
    linear = scale if joint_domain == "linear" else 0.0
    reflected = float(actuator.rotor_inertia_kg_m2 or 0.0) / (scale * scale)
    available_peak = actuator.peak_torque_nm or actuator.rated_torque_nm
    derived_limit = None
    if available_peak is not None:
        derived_limit = (
            available_peak * efficiency / linear
            if joint_domain == "linear"
            else available_peak * ratio * efficiency
        )
    effort_limit = binding.joint_effort_limit
    if effort_limit is None:
        effort_limit = derived_limit
    elif derived_limit is not None:
        effort_limit = min(effort_limit, derived_limit)

    stiffness = _series_equivalent(stiffnesses)
    damping = _series_equivalent(dampings)
    motor_ref = actuator.source_instance or actuator.id
    drive = Drive(
        joint=mate.child,
        motor=motor_ref,
        transmission=(
            "compiled_rotary" if joint_domain == "rotary" else "compiled_rotary_to_linear"
        ),
        ratio=ratio,
        efficiency=efficiency,
        linear_m_per_motor_rad=linear,
        reflected_inertia=reflected,
        position_gain=binding.position_gain,
        effort_limit=effort_limit,
        series_stiffness=stiffness,
        series_damping=damping,
        coulomb_friction=binding.coulomb_friction,
        viscous_friction=binding.viscous_friction,
        acceleration=binding.acceleration,
        duty_cycle=binding.duty_cycle,
        torque_speed_curve=actuator.torque_speed_curve,
        rated_torque_nm=actuator.rated_torque_nm,
        rated_torque_status=actuator.capability_status,
        continuous_torque_nm=actuator.continuous_torque_nm,
        continuous_torque_status=actuator.continuous_torque_status,
        continuous_reference=actuator.continuous_reference,
        actuation_program_id=program_id,
        binding_id=binding.id,
    )
    return drive, {
        "binding_id": binding.id,
        "requested_joint_id": binding.joint,
        "compiled_joint": mate.child,
        "joint_kind": mate.joint,
        "joint_domain": joint_domain,
        "actuator_id": actuator.id,
        "source_instance": actuator.source_instance,
        "stage_path": [item.id for item in path],
        "stage_evidence": stage_evidence,
        "overall_efficiency": efficiency,
        "motor_rad_per_joint_rad": ratio if joint_domain == "rotary" else None,
        "joint_m_per_motor_rad": linear if joint_domain == "linear" else None,
        "reflected_inertia": reflected,
        "series_stiffness": stiffness,
        "series_damping": damping,
        "joint_side_backlash": backlash,
        "joint_effort_limit": effort_limit,
        "direction": binding.direction,
        "tendon_coefficient": binding.tendon_coefficient,
        "cable_routes": list(binding.cable_routes),
        "fidelity": "estimated_compiled_parameters",
    }


@gated("actuation_program.compile_actuation_program")
def compile_actuation_program(
    assembly: Assembly,
    specification: ActuationProgramSpec | dict[str, Any],
) -> tuple[Assembly, dict[str, Any]]:
    """Compile a complete actuation network without partially mutating input."""

    spec = (
        specification
        if isinstance(specification, ActuationProgramSpec)
        else ActuationProgramSpec.model_validate(specification)
    )
    if not assembly.instances:
        raise ValueError("actuation compilation needs a non-empty assembly")
    candidate = assembly.model_copy(deep=True)
    candidate.solve()
    movable, aliases = _joint_map(candidate)
    instances_by_id = {item.instance_id: item for item in candidate.instances}
    actuator_by_id = {item.id: item for item in spec.actuators}
    stage_by_id = {item.id: item for item in spec.stages}
    route_by_id = {item.id: item for item in spec.cable_routes}

    compiled: list[dict[str, Any]] = []
    drives: list[Drive] = []
    bound_children: set[str] = set()
    for binding in spec.bindings:
        child = aliases.get(binding.joint)
        if child is None:
            raise ValueError(
                f"binding {binding.id!r} references missing or fixed joint {binding.joint!r}"
            )
        if child in bound_children:
            raise ValueError(f"joint {binding.joint!r} has multiple compiled bindings")
        bound_children.add(child)
        actuator = actuator_by_id[binding.actuator]
        if actuator.source_instance is not None:
            source = instances_by_id.get(actuator.source_instance)
            if source is None:
                raise ValueError(
                    f"actuator {actuator.id!r} references missing source instance "
                    f"{actuator.source_instance!r}"
                )
            if actuator.rated_torque_nm is None:
                grounded_torque = source.part.parameters.get("holding_nm")
                if not grounded_torque or float(grounded_torque) <= 0.0:
                    raise ValueError(
                        f"actuator {actuator.id!r} source instance "
                        f"{actuator.source_instance!r} has no rated torque evidence; "
                        "declare rated_torque_nm or use a grounded motor instance"
                    )
                actuator = actuator.model_copy(update={"rated_torque_nm": float(grounded_torque)})
            # Propagate continuous evidence from the placed catalogue part when
            # present; never invent a continuous rating.
            if (
                actuator.continuous_torque_nm is None
                or actuator.continuous_torque_status == "missing"
            ):
                part_continuous = source.part.parameters.get("continuous_torque_nm")
                part_status = str(
                    source.part.parameters.get("continuous_torque_status") or "missing"
                )
                if part_continuous is not None and part_status != "missing":
                    actuator = actuator.model_copy(
                        update={
                            "continuous_torque_nm": float(part_continuous),
                            "continuous_torque_status": part_status,
                        }
                    )
                elif actuator.continuous_torque_status == "missing":
                    actuator = actuator.model_copy(update={"continuous_torque_status": "missing"})
        drive, evidence = _compile_binding(
            binding,
            actuator,
            [stage_by_id[item] for item in binding.stages],
            movable[child],
            spec.id,
        )
        drives.append(drive)
        compiled.append(evidence)

    missing_joints = sorted(set(movable) - bound_children)
    if spec.coverage_required and missing_joints:
        raise ValueError(f"movable joints without actuation bindings: {missing_joints}")

    placements = candidate.solve()
    route_reports = []
    for route in spec.cable_routes:
        length, points = _cable_route_length(candidate, route, placements)
        route_reports.append(
            {
                "route_id": route.id,
                "length_m": length,
                "point_count": len(points),
                "world_points_m": points,
                "route_status": route.route_status,
                "diameter_m": route.diameter_m,
                "pretension_n": route.pretension_n,
                "axial_stiffness_n_m": route.axial_stiffness_n_m,
                "dynamics_status": "not_compiled_polyline_evidence_only",
            }
        )

    set_drives(candidate, drives)
    shared = sorted(
        item
        for item, count in Counter(binding.actuator for binding in spec.bindings).items()
        if count > 1
    )
    used_stages = {item for binding in spec.bindings for item in binding.stages}
    used_routes = {item for binding in spec.bindings for item in binding.cable_routes}
    unused_stages = sorted(set(stage_by_id) - used_stages)
    unused_routes = sorted(set(route_by_id) - used_routes)

    compiled_payload = {
        "bindings": compiled,
        "cable_routes": route_reports,
        "missing_joints": missing_joints,
        "shared_actuators": shared,
        "unused_stages": unused_stages,
        "unused_routes": unused_routes,
    }
    compiled_sha = hashlib.sha256(
        json.dumps(compiled_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    candidate.parameter_records["actuation_program"] = {
        "schema_version": spec.schema_version,
        "program_id": spec.id,
        "specification_sha256": spec.content_sha256,
        "compiled_sha256": compiled_sha,
        "source_units": spec.source_units,
        "specification": spec.model_dump(mode="json"),
        "compiled": compiled_payload,
        "compiler": "physical_agent.hardware.actuation_program",
        "dynamics_fidelity": "equivalent_joint_parameters_estimated",
    }
    report = inspect_actuation_program(candidate)
    return candidate, report


@gated("physical_agent.hardware.actuation_program.inspect_actuation_program")
def inspect_actuation_program(assembly: Assembly) -> dict[str, Any]:
    """Inspect compiled coverage, transfer mechanics, and missing evidence."""

    record = assembly.parameter_records.get("actuation_program")
    movable, _ = _joint_map(assembly)
    drives = get_drives(assembly)
    bound = {item.joint for item in drives}
    missing_joints = sorted(set(movable) - bound)
    if record is None:
        return {
            "ok": False,
            "status": "missing",
            "movable_joint_count": len(movable),
            "bound_joint_count": len(bound & set(movable)),
            "missing_joints": missing_joints,
            "missing_evidence": [
                {
                    "code": "actuation_program_missing",
                    "required_for": "controlled articulated dynamics",
                }
            ],
        }

    spec = ActuationProgramSpec.model_validate(record["specification"])
    compiled = record["compiled"]
    actuator_by_id = {item.id: item for item in spec.actuators}
    missing_evidence: list[dict[str, Any]] = []
    for actuator in spec.actuators:
        if actuator.source_instance is None:
            missing_evidence.append(
                {
                    "code": "actuator_mounting_geometry_missing",
                    "actuator_id": actuator.id,
                    "required_for": "packaging and collision qualification",
                }
            )
        if actuator.capability_status in {"estimated", "declared", "missing"}:
            missing_evidence.append(
                {
                    "code": "actuator_capability_unvalidated",
                    "actuator_id": actuator.id,
                    "status": actuator.capability_status,
                    "required_for": "actuator sizing qualification",
                }
            )
        if actuator.continuous_torque_nm is None or actuator.continuous_torque_status == "missing":
            missing_evidence.append(
                {
                    "code": "actuator_thermal_model_missing",
                    "actuator_id": actuator.id,
                    "required_for": "continuous-duty qualification",
                }
            )
        else:
            missing_evidence.append(
                {
                    "code": "actuator_continuous_rating_estimated",
                    "actuator_id": actuator.id,
                    "continuous_torque_nm": actuator.continuous_torque_nm,
                    "status": actuator.continuous_torque_status,
                    "required_for": (
                        "nonlinear I²t / winding-temperature validation "
                        "(continuous rating compared as RMS proxy only)"
                    ),
                }
            )
    for route in compiled.get("cable_routes", []):
        missing_evidence.append(
            {
                "code": "cable_contact_and_wrap_dynamics_missing",
                "route_id": route["route_id"],
                "required_for": "cable transmission validation",
            }
        )
    for binding in compiled.get("bindings", []):
        if binding.get("joint_side_backlash", 0.0) > 0.0:
            missing_evidence.append(
                {
                    "code": "backlash_not_compiled_to_mjcf",
                    "binding_id": binding["binding_id"],
                    "required_for": "reversal dynamics",
                }
            )
        if binding.get("series_stiffness") is not None:
            missing_evidence.append(
                {
                    "code": "series_elastic_curve_unvalidated",
                    "binding_id": binding["binding_id"],
                    "required_for": "compliance qualification",
                }
            )
    for actuator_id in compiled.get("shared_actuators", []):
        coupled = [
            item for item in compiled.get("bindings", []) if item.get("actuator_id") == actuator_id
        ]
        if len(coupled) >= 2:
            missing_evidence.append(
                {
                    "code": "shared_actuator_plant_tendon_estimated",
                    "actuator_id": actuator_id,
                    "joint_count": len(coupled),
                    "required_for": (
                        "differential / wrap / capstan validation "
                        "(fixed-tendon plant is estimated only)"
                    ),
                }
            )
        else:
            missing_evidence.append(
                {
                    "code": "shared_actuator_coupling_unmodeled",
                    "actuator_id": actuator_id,
                    "required_for": "differential control",
                }
            )

    status = "pass" if not missing_joints else "partial"
    return {
        "ok": status == "pass",
        "status": status,
        "qualification": "compiled_equivalent_joint_actuation",
        "program_id": record["program_id"],
        "specification_sha256": record["specification_sha256"],
        "compiled_sha256": record["compiled_sha256"],
        "movable_joint_count": len(movable),
        "bound_joint_count": len(bound & set(movable)),
        "missing_joints": missing_joints,
        "actuator_count": len(actuator_by_id),
        "stage_count": len(spec.stages),
        "binding_count": len(spec.bindings),
        "cable_route_count": len(spec.cable_routes),
        "bindings": compiled.get("bindings", []),
        "cable_routes": compiled.get("cable_routes", []),
        "unused_stages": compiled.get("unused_stages", []),
        "unused_routes": compiled.get("unused_routes", []),
        "missing_evidence": missing_evidence,
        "simulation_readiness": (
            "estimated_equivalent_joint_model"
            if status == "pass"
            else "blocked_by_unactuated_joints"
        ),
        "operation": {
            "id": "compile_actuation_program",
            "preconditions": [
                "a solved assembly with movable joints",
                "finite SI actuator and stage declarations",
                "dimensionally valid ordered transmission paths",
            ],
            "effects": [
                "binds arbitrary actuator paths to existing movable joints",
                "compiles ratios, efficiency, inertia, compliance, and limits",
                "measures and hashes cable route geometry",
            ],
            "checks": [
                "joint and component reference validation",
                "rotary/linear coordinate-domain validation",
                "required full-joint coverage",
                "deterministic specification and compiled hashes",
            ],
            "failure_modes": [
                "missing/fixed joint or duplicate binding",
                "dimensionally invalid stage order",
                "missing source instance or required joint coverage",
            ],
            "recovery_options": [
                "repair the reported reference or stage path and compile again",
                "add bindings for each missing movable joint",
                "supply measured actuator, spring, thermal, and cable evidence",
            ],
        },
    }


def actuation_program_schema() -> dict[str, Any]:
    """JSON Schema for API/MCP clients; contains no motor or robot presets."""

    return ActuationProgramSpec.model_json_schema()


__all__ = [
    "ActuationProgramSpec",
    "CablePointSpec",
    "CableRouteSpec",
    "JointActuationSpec",
    "RotaryActuatorSpec",
    "TransmissionStageSpec",
    "actuation_program_schema",
    "compile_actuation_program",
    "inspect_actuation_program",
]
