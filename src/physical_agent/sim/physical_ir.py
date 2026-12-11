"""Morphology-neutral physical-system IR for simulator orchestration.

The IR is deliberately smaller than either a CAD assembly or a task schema. It
describes the identities and contracts that an adapter must honour, while the
adapter source retains the domain-specific input needed to compile a real
plant. All values crossing this boundary are SI values; source units and
provenance remain attached when a value came from another representation.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, TypeAdapter, model_validator

SCHEMA_ID = "franklin.physical_system_ir.v1"
ACTION_SCHEMA_ID = "franklin.physical_action.v1"
_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.:-]*$")

EntityKind = Literal[
    "body",
    "link",
    "object",
    "fixture",
    "environment",
    "tool",
    "payload",
    "controller",
]
JointKind = Literal["fixed", "revolute", "prismatic"]
EvidenceClass = Literal[
    "measured",
    "computed",
    "declared",
    "manufacturer",
    "estimated",
    "missing",
    "external_fea",
]
SIUnit = Literal[
    "1",
    "m",
    "rad",
    "kg",
    "s",
    "m/s",
    "rad/s",
    "m/s2",
    "rad/s2",
    "N",
    "N*m",
    "A",
    "V",
    "K",
]


def _ensure_finite(value: Any, path: str = "value") -> None:
    """Reject NaN and infinity, including inside metadata/configuration."""

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="python")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{path} must be finite")
    if isinstance(value, list | tuple):
        for index, item in enumerate(value):
            _ensure_finite(item, f"{path}[{index}]")
    elif isinstance(value, dict):
        for key, item in value.items():
            _ensure_finite(item, f"{path}.{key}")


def _check_id(value: str, field: str) -> str:
    if not _ID.fullmatch(value):
        raise ValueError(
            f"{field} {value!r} must start with a letter and contain only "
            "letters, digits, '_', '-', '.', or ':'"
        )
    return value


def _unique(values: list[str], field: str) -> None:
    duplicates = [item for item, count in Counter(values).items() if count > 1]
    if duplicates:
        raise ValueError(f"duplicate {field} ids {sorted(duplicates)}")


def canonical_sha256(value: Any) -> str:
    """Hash JSON-compatible content using one deterministic representation."""

    if isinstance(value, BaseModel):
        value = value.model_dump(mode="json")
    _ensure_finite(value)
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class IRModel(BaseModel):
    """Base configuration shared by every physical-system record."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    @model_validator(mode="after")
    def _finite_values(self) -> IRModel:
        _ensure_finite(self.model_dump(mode="python"), type(self).__name__)
        return self

    @property
    def content_sha256(self) -> str:
        return canonical_sha256(self.model_dump(mode="json"))

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["content_sha256"] = self.content_sha256
        return payload


class Provenance(IRModel):
    """Where a declared quantity came from, without copying source text."""

    source: str = Field(min_length=1)
    evidence: EvidenceClass = "declared"
    citation: str | None = None
    source_units: dict[str, str] = Field(default_factory=dict)
    note: str = ""


class SIQuantity(IRModel):
    """One scalar normalised to SI while retaining its source representation."""

    value_si: float
    si_unit: str
    dimension: str
    source_value: float | None = None
    source_unit: str | None = None
    provenance: Provenance | None = None

    @model_validator(mode="after")
    def _quantity_is_coherent(self) -> SIQuantity:
        if not self.si_unit.strip():
            raise ValueError("si_unit cannot be empty")
        if not self.dimension.strip():
            raise ValueError("dimension cannot be empty")
        if (self.source_value is None) != (self.source_unit is None):
            raise ValueError("source_value and source_unit must be supplied together")
        return self


class SIInterval(IRModel):
    """Closed interval in one SI unit."""

    low_si: float
    high_si: float
    si_unit: str
    source_low: float | None = None
    source_high: float | None = None
    source_unit: str | None = None
    provenance: Provenance | None = None

    @model_validator(mode="after")
    def _interval_is_coherent(self) -> SIInterval:
        if self.low_si > self.high_si:
            raise ValueError("interval low_si must be <= high_si")
        supplied = (self.source_low, self.source_high, self.source_unit)
        if any(item is not None for item in supplied) and not all(
            item is not None for item in supplied
        ):
            raise ValueError("source interval requires source_low, source_high, and source_unit")
        return self


class PoseSpec(IRModel):
    """SI position and a unit quaternion in w, x, y, z order."""

    position_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    provenance: Provenance | None = None

    @model_validator(mode="after")
    def _pose_is_valid(self) -> PoseSpec:
        norm = math.sqrt(sum(value * value for value in self.quaternion_wxyz))
        if norm <= 1e-12 or abs(norm - 1.0) > 1e-5:
            raise ValueError("quaternion_wxyz must be a finite unit quaternion")
        return self


class PhysicalEntity(IRModel):
    """A named physical thing visible to a plant adapter."""

    id: str
    kind: EntityKind
    pose: PoseSpec = Field(default_factory=lambda: PoseSpec(position_m=(0.0, 0.0, 0.0)))
    parent_id: str | None = None
    mass: SIQuantity | None = None
    provenance: Provenance | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _entity_id(self) -> PhysicalEntity:
        _check_id(self.id, "entity id")
        if self.parent_id is not None:
            _check_id(self.parent_id, "entity parent_id")
        return self


class JointSpec(IRModel):
    """A typed relation between two entity frames."""

    id: str
    parent_entity_id: str
    child_entity_id: str
    kind: JointKind
    axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    limits: SIInterval
    position: SIQuantity
    provenance: Provenance | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _joint_is_coherent(self) -> JointSpec:
        _check_id(self.id, "joint id")
        _check_id(self.parent_entity_id, "joint parent_entity_id")
        _check_id(self.child_entity_id, "joint child_entity_id")
        if self.parent_entity_id == self.child_entity_id:
            raise ValueError(f"joint {self.id!r} cannot join an entity to itself")
        axis_norm = math.sqrt(sum(value * value for value in self.axis))
        if axis_norm <= 1e-12:
            raise ValueError(f"joint {self.id!r} axis must be non-zero")
        if self.kind == "fixed":
            if self.limits.low_si != 0.0 or self.limits.high_si != 0.0:
                raise ValueError(f"fixed joint {self.id!r} must have zero limits")
            if self.position.value_si != 0.0:
                raise ValueError(f"fixed joint {self.id!r} must have zero position")
            if self.limits.si_unit != "1" or self.position.si_unit != "1":
                raise ValueError(f"fixed joint {self.id!r} must use dimensionless SI units")
        else:
            expected_unit = "rad" if self.kind == "revolute" else "m"
            if self.limits.si_unit != expected_unit or self.position.si_unit != expected_unit:
                raise ValueError(f"{self.kind} joint {self.id!r} must use {expected_unit} SI units")
        return self


class ActuatorSpec(IRModel):
    """A commandable interface associated with a joint."""

    id: str
    joint_id: str
    kind: Literal["position", "velocity", "effort", "generic"] = "position"
    command_unit: str
    limits: SIInterval | None = None
    provenance: Provenance | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _actuator_id(self) -> ActuatorSpec:
        _check_id(self.id, "actuator id")
        _check_id(self.joint_id, "actuator joint_id")
        if not self.command_unit.strip():
            raise ValueError("actuator command_unit cannot be empty")
        return self


class SensorSpec(IRModel):
    """A measured interface attached to an entity or joint."""

    id: str
    kind: Literal["pose", "joint_position", "joint_velocity", "contact", "generic"]
    quantity: str
    unit: str
    entity_id: str | None = None
    joint_id: str | None = None
    provenance: Provenance | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sensor_reference(self) -> SensorSpec:
        _check_id(self.id, "sensor id")
        if not self.quantity.strip() or not self.unit.strip():
            raise ValueError("sensor quantity and unit cannot be empty")
        if (self.entity_id is None) == (self.joint_id is None):
            raise ValueError("sensor must reference exactly one entity_id or joint_id")
        if self.entity_id is not None:
            _check_id(self.entity_id, "sensor entity_id")
        if self.joint_id is not None:
            _check_id(self.joint_id, "sensor joint_id")
        return self


class ScenarioSpec(IRModel):
    """Seed and adapter configuration needed to rebuild the initial plant."""

    seed: StrictInt
    configuration: dict[str, Any] = Field(default_factory=dict)
    initial_poses: dict[str, PoseSpec] = Field(default_factory=dict)
    source_units: dict[str, str] = Field(default_factory=dict)
    provenance: Provenance | None = None

    @model_validator(mode="after")
    def _seed_is_integer(self) -> ScenarioSpec:
        if isinstance(self.seed, bool):
            raise ValueError("scenario seed must be an integer, not a boolean")
        return self


class ObjectiveCheckDefinition(IRModel):
    """A named check a domain judge is expected to report."""

    id: str
    description: str
    required: bool = True

    @model_validator(mode="after")
    def _check_id_value(self) -> ObjectiveCheckDefinition:
        _check_id(self.id, "objective check id")
        return self


class ObjectiveSpec(IRModel):
    """Domain objective configuration; the adapter owns the actual judge."""

    id: str
    kind: str
    description: str = ""
    checks: list[ObjectiveCheckDefinition] = Field(default_factory=list)
    configuration: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance | None = None

    @model_validator(mode="after")
    def _objective_is_coherent(self) -> ObjectiveSpec:
        _check_id(self.id, "objective id")
        _check_id(self.kind, "objective kind")
        _unique([item.id for item in self.checks], "objective check")
        return self


class BlockMoveSource(IRModel):
    """Serialized source for the existing ``MuJoCoEngine`` adapter."""

    kind: Literal["block_move_scene"] = "block_move_scene"
    scene: dict[str, Any]
    block_position_jitter_m: float = 0.0


class AuthoredAssemblySource(IRModel):
    """Serialized source for the existing articulated compiler."""

    kind: Literal["authored_articulated_structure"] = "authored_articulated_structure"
    specification: dict[str, Any]


class LiveAssemblySource(IRModel):
    """Serialized source for the live editable Franklin assembly."""

    kind: Literal["live_assembly"] = "live_assembly"
    assembly: dict[str, Any]
    scene_sha256: str = ""
    design_sha256: str = ""


type PhysicalSource = Annotated[
    BlockMoveSource | AuthoredAssemblySource | LiveAssemblySource,
    Field(discriminator="kind"),
]


class PhysicalSystemContract(IRModel):
    """Complete adapter-neutral contract for one simulated physical system."""

    schema_id: str = SCHEMA_ID
    system_id: str
    name: str
    adapter_id: str
    entities: list[PhysicalEntity] = Field(min_length=1)
    joints: list[JointSpec] = Field(default_factory=list)
    actuators: list[ActuatorSpec] = Field(default_factory=list)
    sensors: list[SensorSpec] = Field(default_factory=list)
    scenario: ScenarioSpec
    objective: ObjectiveSpec
    source: PhysicalSource
    source_units: dict[str, str] = Field(default_factory=dict)
    provenance: Provenance | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _contract_references(self) -> PhysicalSystemContract:
        _check_id(self.system_id, "system_id")
        _check_id(self.adapter_id, "adapter_id")
        if not self.name.strip():
            raise ValueError("system name cannot be empty")

        entity_ids = [item.id for item in self.entities]
        joint_ids = [item.id for item in self.joints]
        actuator_ids = [item.id for item in self.actuators]
        sensor_ids = [item.id for item in self.sensors]
        _unique(entity_ids, "entity")
        _unique(joint_ids, "joint")
        _unique(actuator_ids, "actuator")
        _unique(sensor_ids, "sensor")
        entity_set = set(entity_ids)
        joint_set = set(joint_ids)

        for entity in self.entities:
            if entity.parent_id is not None and entity.parent_id not in entity_set:
                raise ValueError(
                    f"entity {entity.id!r} references unknown parent_id {entity.parent_id!r}"
                )
        for joint in self.joints:
            for reference in (joint.parent_entity_id, joint.child_entity_id):
                if reference not in entity_set:
                    raise ValueError(f"joint {joint.id!r} references unknown entity {reference!r}")
        for actuator in self.actuators:
            if actuator.joint_id not in joint_set:
                raise ValueError(
                    f"actuator {actuator.id!r} references unknown joint {actuator.joint_id!r}"
                )
        for sensor in self.sensors:
            if sensor.entity_id is not None and sensor.entity_id not in entity_set:
                raise ValueError(
                    f"sensor {sensor.id!r} references unknown entity {sensor.entity_id!r}"
                )
            if sensor.joint_id is not None and sensor.joint_id not in joint_set:
                raise ValueError(
                    f"sensor {sensor.id!r} references unknown joint {sensor.joint_id!r}"
                )
        for entity_id in self.scenario.initial_poses:
            if entity_id not in entity_set:
                raise ValueError(f"scenario initial_poses references unknown entity {entity_id!r}")

        # Parent links are part of the contract too; reject a malformed tree
        # before a domain compiler has a chance to make an arbitrary choice.
        parents = {item.id: item.parent_id for item in self.entities if item.parent_id}
        for entity_id in entity_ids:
            seen: set[str] = set()
            cursor: str | None = entity_id
            while cursor in parents:
                if cursor in seen:
                    raise ValueError(f"entity parent links contain a cycle through {cursor!r}")
                seen.add(cursor)
                cursor = parents[cursor]

        expected_source = {
            "block_move_scene": "mujoco_blockmove_v1",
            "authored_articulated_structure": "mujoco_authored_assembly_v1",
            "live_assembly": "mujoco_live_assembly_v1",
        }[self.source.kind]
        if self.adapter_id != expected_source:
            raise ValueError(
                f"source kind {self.source.kind!r} requires adapter_id {expected_source!r}"
            )
        return self


class RecoveryOption(IRModel):
    """A bounded next step suggested by a deterministic failure."""

    id: str
    description: str
    action_kind: str | None = None
    parameters: dict[str, Any] = Field(default_factory=dict)
    preconditions: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _recovery_ids(self) -> RecoveryOption:
        _check_id(self.id, "recovery option id")
        if self.action_kind is not None:
            _check_id(self.action_kind, "recovery action_kind")
        return self


class FailureRecord(IRModel):
    """Typed causal failure evidence emitted by validation, compilation, or a judge."""

    code: str
    phase: Literal["contract", "compile", "reset", "action", "objective", "replay"]
    detail: str
    evidence: dict[str, Any] = Field(default_factory=dict)
    recovery_options: list[RecoveryOption] = Field(default_factory=list)
    recoverable: bool = True

    @model_validator(mode="after")
    def _failure_code(self) -> FailureRecord:
        _check_id(self.code, "failure code")
        if not self.detail.strip():
            raise ValueError("failure detail cannot be empty")
        return self


class ObjectiveCheck(IRModel):
    """One measured result from a domain-specific objective judge."""

    check_id: str
    passed: bool
    measured: Any = None
    expected: Any = None
    detail: str = ""
    evidence_class: EvidenceClass = "measured"

    @model_validator(mode="after")
    def _check_name(self) -> ObjectiveCheck:
        _check_id(self.check_id, "objective check_id")
        return self


class MeasuredEntity(IRModel):
    """A measured entity projection retained alongside a native observation."""

    entity_id: str
    pose: PoseSpec | None = None
    quantities: dict[str, SIQuantity] = Field(default_factory=dict)
    state: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _entity_reference(self) -> MeasuredEntity:
        _check_id(self.entity_id, "measured entity_id")
        return self


class MeasuredObservation(IRModel):
    """Typed measured observation with an unflattened native domain payload."""

    index: int
    sim_time_s: float
    entities: list[MeasuredEntity] = Field(default_factory=list)
    quantities: dict[str, SIQuantity] = Field(default_factory=dict)
    domain_payload: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _observation_entities(self) -> MeasuredObservation:
        if self.index < 0:
            raise ValueError("observation index must be non-negative")
        _unique([item.entity_id for item in self.entities], "measured entity")
        return self

    @property
    def state_sha256(self) -> str:
        return canonical_sha256(
            {
                "sim_time_s": self.sim_time_s,
                "entities": [item.model_dump(mode="json") for item in self.entities],
                "quantities": {
                    name: item.model_dump(mode="json") for name, item in self.quantities.items()
                },
                "domain_payload": self.domain_payload,
            }
        )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["state_sha256"] = self.state_sha256
        return payload


class TaskOperation(IRModel):
    """Typed envelope around one existing task operation payload."""

    kind: str
    operation_id: str
    parameters: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _normalise_flat_payload(cls, value: Any) -> Any:
        if isinstance(value, BaseModel):
            value = value.model_dump(mode="json")
        if not isinstance(value, dict):
            return value
        payload = dict(value)
        parameters = payload.pop("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("task operation parameters must be an object")
        kind = payload.pop("kind", None)
        operation_id = payload.pop("operation_id", None)
        return {
            "kind": kind,
            "operation_id": operation_id,
            "parameters": {**payload, **parameters},
        }

    @model_validator(mode="after")
    def _operation_ids(self) -> TaskOperation:
        if not self.kind.strip():
            raise ValueError("task operation kind cannot be empty")
        _check_id(self.operation_id, "operation_id")
        return self


class TaskPlanAction(IRModel):
    """A typed block-move plan carrying existing task operations."""

    kind: Literal["task_plan"] = "task_plan"
    action_id: str
    operations: list[TaskOperation] = Field(min_length=1)

    @model_validator(mode="after")
    def _operations_have_identity(self) -> TaskPlanAction:
        _check_id(self.action_id, "action_id")
        return self


class AssemblyMotionAction(IRModel):
    """A typed joint target command for the authored-assembly adapter."""

    kind: Literal["assembly_motion"] = "assembly_motion"
    action_id: str
    targets: dict[str, float] = Field(min_length=1)
    duration_s: float = Field(default=2.5, gt=0)
    frame_rate: float = Field(default=30.0, gt=0)
    profile: Literal["hold", "smooth"] = "hold"
    tracking_tolerance: float = Field(default=1e-3, gt=0)

    @model_validator(mode="after")
    def _motion_id(self) -> AssemblyMotionAction:
        _check_id(self.action_id, "action_id")
        return self


class SetActuatorAction(IRModel):
    """Generic typed actuator command for adapters that expose one scalar port."""

    kind: Literal["set_actuator"] = "set_actuator"
    action_id: str
    actuator_id: str
    value: SIQuantity
    duration_s: float = Field(default=0.1, gt=0)

    @model_validator(mode="after")
    def _actuator_action_ids(self) -> SetActuatorAction:
        _check_id(self.action_id, "action_id")
        _check_id(self.actuator_id, "actuator_id")
        return self


type PhysicalAction = Annotated[
    TaskPlanAction | AssemblyMotionAction | SetActuatorAction,
    Field(discriminator="kind"),
]
_ACTION_ADAPTER = TypeAdapter(PhysicalAction)


def action_from_payload(value: PhysicalAction | dict[str, Any]) -> PhysicalAction:
    """Validate a serialized action without allowing an unknown action kind."""

    if isinstance(value, (TaskPlanAction, AssemblyMotionAction, SetActuatorAction)):
        return value
    return _ACTION_ADAPTER.validate_python(value)


class ContractValidation(IRModel):
    """Non-throwing contract validation result used by transports and directors."""

    passed: bool
    contract_sha256: str | None = None
    failures: list[FailureRecord] = Field(default_factory=list)


def physical_system_schema() -> dict[str, Any]:
    """Return the JSON schema exposed to local callers and MCP transports."""

    return PhysicalSystemContract.model_json_schema()


def physical_action_schema() -> dict[str, Any]:
    """Return the discriminated typed-action schema."""

    return _ACTION_ADAPTER.json_schema()


__all__ = [
    "ACTION_SCHEMA_ID",
    "ActuatorSpec",
    "AssemblyMotionAction",
    "AuthoredAssemblySource",
    "BlockMoveSource",
    "ContractValidation",
    "EntityKind",
    "FailureRecord",
    "JointSpec",
    "LiveAssemblySource",
    "JointKind",
    "MeasuredEntity",
    "MeasuredObservation",
    "ObjectiveCheck",
    "ObjectiveCheckDefinition",
    "ObjectiveSpec",
    "PhysicalAction",
    "PhysicalEntity",
    "PhysicalSource",
    "PhysicalSystemContract",
    "PoseSpec",
    "Provenance",
    "RecoveryOption",
    "SIInterval",
    "SIQuantity",
    "ScenarioSpec",
    "SensorSpec",
    "SetActuatorAction",
    "TaskOperation",
    "TaskPlanAction",
    "canonical_sha256",
    "action_from_payload",
    "physical_action_schema",
    "physical_system_schema",
]
