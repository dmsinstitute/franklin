"""Typed domain-neutral physical engineering records."""

from __future__ import annotations

from enum import StrEnum
import math
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from physical_agent.core.primitives import UnitValue


class CoreModel(BaseModel):
    model_config = ConfigDict(
        allow_inf_nan=False,
        extra="forbid",
        populate_by_name=True,
        str_strip_whitespace=True,
    )


_STATE_PATH_PATTERN = r"^[A-Za-z_][A-Za-z0-9_-]*(?:\.[A-Za-z_][A-Za-z0-9_-]*)*$"
_MUTABLE_STATE_ROOTS = {
    "installed_components",
    "tool_occupancy",
    "unavailable_components",
    "values",
}


def _validate_state_path(path: str) -> str:
    if any(part.startswith("__") for part in path.split(".")):
        raise ValueError("state paths cannot contain dunder segments")
    return path


def _validate_json_value(value: Any, *, location: str = "value") -> Any:
    """Reject executable/custom values from the symbolic state language."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{location} must be finite")
        return value
    if isinstance(value, list):
        for index, item in enumerate(value):
            _validate_json_value(item, location=f"{location}[{index}]")
        return value
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise ValueError(f"{location} mappings require string keys")
        for key, item in value.items():
            _validate_json_value(item, location=f"{location}.{key}")
        return value
    raise ValueError(f"{location} must be a JSON-compatible value")


class ValidationStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    WARNING = "warning"


class Evidence(CoreModel):
    kind: str = Field(min_length=1)
    source: str = Field(min_length=1)
    claim: str | None = None
    value: Any | None = None
    artifact_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


class Uncertainty(CoreModel):
    distribution: str | None = None
    low: float | None = None
    high: float | None = None
    confidence: float | None = Field(default=None, ge=0, le=1)
    label: str | None = None
    unresolved: bool = False
    reason: str | None = None

    @model_validator(mode="after")
    def interval_is_ordered(self) -> "Uncertainty":
        if self.low is not None and self.high is not None and self.low > self.high:
            raise ValueError("uncertainty low cannot exceed high")
        if self.unresolved and not self.reason:
            raise ValueError("unresolved uncertainty requires a reason")
        return self


class ArtifactRef(CoreModel):
    path: str = Field(min_length=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    media_type: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)


class ValidationResult(CoreModel):
    verifier: str = Field(min_length=1)
    status: ValidationStatus
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    subject: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)
    evidence: list[Evidence] = Field(default_factory=list)
    uncertainty: list[Uncertainty] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status == ValidationStatus.PASS


class Geometry(CoreModel):
    cad_file: str | None = None
    mass_kg: float = Field(ge=0)
    frame: str = Field(min_length=1)
    bounding_box_m: tuple[float, float, float]
    center_m: tuple[float, float, float] | None = None

    @field_validator("bounding_box_m")
    @classmethod
    def positive_bounds(cls, value: tuple[float, float, float]) -> tuple[float, float, float]:
        if any(item <= 0 for item in value):
            raise ValueError("bounding-box dimensions must be positive")
        return value


class Port(CoreModel):
    id: str = Field(min_length=1)
    type: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class Provenance(CoreModel):
    record_source: str = Field(min_length=1)
    geometry_source: str = Field(min_length=1)
    physical_validation: bool
    retrieved_on: str | None = None
    unresolved: list[str] = Field(default_factory=list)
    content_hash: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    #: For a record whose ratings came from a scaling model rather than a
    #: datasheet: the model, written out. A reader asking "where did 221 N*m
    #: come from?" should find the answer on the record, not have to locate the
    #: generator and reconstruct the fit.
    sizing_model: str | None = None


class Component(CoreModel):
    schema_version: str = "1.0"
    id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    manufacturer: str = Field(min_length=1)
    part_number: str = Field(min_length=1)
    source_urls: list[str] = Field(default_factory=list)
    #: How much of this record came from the manufacturer.
    #:
    #: ``real_component`` was transcribed from a published datasheet.
    #: ``standard`` is a commodity defined by a standard rather than a vendor —
    #: AWG10 silicone wire, 6061-T6, a GT2 belt — orderable by specification
    #: from anyone. ``estimated`` is a size that exists in a published grid
    #: with ratings produced by a scaling model, which is enough to trade a
    #: design against and not enough to buy.
    #:
    #: The importer keys availability off this, so a token added here without a
    #: matching decision there is a modelled part on a purchase order.
    status: Literal["real_component", "standard", "estimated",
                    "manufacturable_custom", "invalid_fixture"]
    geometry: Geometry
    interfaces: list[Port] = Field(default_factory=list)
    performance: dict[str, Any] = Field(default_factory=dict)
    manufacturing: dict[str, Any] | None = None
    models: dict[str, str] = Field(default_factory=dict)
    uncertainty: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance
    expected_validation: dict[str, Any] | None = None

    @model_validator(mode="after")
    def port_ids_are_unique(self) -> "Component":
        ids = [item.id for item in self.interfaces]
        if len(ids) != len(set(ids)):
            raise ValueError("component interface IDs must be unique")
        return self


class ToolInterface(CoreModel):
    type: str = Field(min_length=1)
    parameters: dict[str, Any] = Field(default_factory=dict)


class Tool(CoreModel):
    schema_version: str = "1.0"
    id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    status: Literal["real_component", "manufacturable_custom"]
    manufacturer: str = Field(min_length=1)
    part_number: str = Field(min_length=1)
    source_urls: list[str] = Field(default_factory=list)
    description: str | None = None
    interfaces: list[Port] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
    geometry: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance | dict[str, Any]


class RobotWorkspace(CoreModel):
    arm_id: str = Field(min_length=1)
    shoulder_position_m: tuple[float, float, float]
    minimum_reach_m: float = Field(ge=0)
    maximum_reach_m: float = Field(gt=0)
    minimum_z_m: float
    maximum_z_m: float

    @model_validator(mode="after")
    def bounds_are_ordered(self) -> "RobotWorkspace":
        if self.minimum_reach_m > self.maximum_reach_m:
            raise ValueError("minimum reach cannot exceed maximum reach")
        if self.minimum_z_m > self.maximum_z_m:
            raise ValueError("minimum z cannot exceed maximum z")
        return self


class RobotKinematics(CoreModel):
    model_type: str = Field(min_length=1)
    workspaces: list[RobotWorkspace] = Field(min_length=1)


class Robot(CoreModel):
    schema_version: str = "1.0"
    id: str = Field(min_length=1)
    kind: str = Field(min_length=1)
    status: Literal["simulation_model", "real_robot"]
    base_frame: str = Field(min_length=1)
    description: str | None = None
    kinematics: RobotKinematics
    tool_mounts: list[dict[str, Any]] = Field(default_factory=list)
    safety_limits: dict[str, Any] = Field(default_factory=dict)
    provenance: Provenance | dict[str, Any]


ConditionOperator = Literal["eq", "ne", "lt", "le", "gt", "ge", "exists", "contains", "in"]
EffectOperator = Literal["set", "add", "remove", "increment"]


class Condition(CoreModel):
    path: str = Field(min_length=1, pattern=_STATE_PATH_PATTERN)
    operator: ConditionOperator = "eq"
    value: Any | None = None
    code: str | None = None
    message: str | None = None

    @field_validator("path")
    @classmethod
    def path_is_safe(cls, value: str) -> str:
        return _validate_state_path(value)

    @field_validator("value")
    @classmethod
    def value_is_data_only(cls, value: Any) -> Any:
        return _validate_json_value(value)

    @model_validator(mode="after")
    def exists_value_is_boolean(self) -> "Condition":
        if self.operator == "exists" and self.value is not None and not isinstance(self.value, bool):
            raise ValueError("exists conditions require a boolean or null value")
        return self


class Effect(CoreModel):
    path: str = Field(min_length=1, pattern=_STATE_PATH_PATTERN)
    operator: EffectOperator = "set"
    value: Any | None = None

    @field_validator("path")
    @classmethod
    def path_is_safe_and_mutable(cls, value: str) -> str:
        _validate_state_path(value)
        root = value.split(".", maxsplit=1)[0]
        if root not in _MUTABLE_STATE_ROOTS:
            raise ValueError(
                "effect paths must target values, installed_components, "
                "unavailable_components, or tool_occupancy"
            )
        return value

    @field_validator("value")
    @classmethod
    def value_is_data_only(cls, value: Any) -> Any:
        return _validate_json_value(value)

    @model_validator(mode="after")
    def operator_value_is_valid(self) -> "Effect":
        if self.operator == "increment" and (
            isinstance(self.value, bool) or not isinstance(self.value, (int, float))
        ):
            raise ValueError("increment effects require a numeric value")
        return self


class Operation(CoreModel):
    schema_version: str = "1.0"
    id: str = Field(
        min_length=1,
        validation_alias=AliasChoices("id", "operation_id"),
        serialization_alias="operation_id",
    )
    description: str = Field(min_length=1)
    actor: str = Field(min_length=1)
    objects: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)
    preconditions: list[Condition] = Field(default_factory=list)
    stages: list[str] = Field(default_factory=list)
    effects: list[Effect] = Field(default_factory=list)
    success_checks: list[Condition] = Field(default_factory=list)
    failure_modes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    target_pose_m: tuple[float, float, float] | None = None
    torque_nm: float | None = Field(default=None, ge=0)
    acceptance_test: bool = False

    @property
    def operation_id(self) -> str:
        return self.id


class AssemblyState(CoreModel):
    schema_version: str = "1.0"
    revision: int = Field(default=0, ge=0)
    values: dict[str, Any] = Field(default_factory=dict)
    installed_components: set[str] = Field(default_factory=set)
    unavailable_components: set[str] = Field(default_factory=set)
    tool_occupancy: dict[str, str | None] = Field(default_factory=dict)
    applied_operations: list[str] = Field(default_factory=list)

    @field_validator("values")
    @classmethod
    def values_are_data_only(cls, value: dict[str, Any]) -> dict[str, Any]:
        _validate_json_value(value, location="values")
        return value


class AcceptanceCriterion(CoreModel):
    id: str = Field(min_length=1)
    description: str = Field(min_length=1)
    condition: Condition


class Scenario(CoreModel):
    schema_version: str = "1.0"
    id: str = Field(min_length=1)
    goal: str = Field(min_length=1)
    seed: int = Field(ge=0)
    component_files: list[str] = Field(default_factory=list)
    tool_files: list[str] = Field(default_factory=list)
    robot_file: str | None = None
    operations: list[Operation] = Field(min_length=1)
    initial_state: AssemblyState = Field(default_factory=AssemblyState)
    acceptance_criteria: list[AcceptanceCriterion] = Field(default_factory=list)
    invalid_variant_files: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def operation_ids_are_unique(self) -> "Scenario":
        ids = [item.id for item in self.operations]
        if len(ids) != len(set(ids)):
            raise ValueError("scenario operation IDs must be unique")
        return self


AcceptanceOperator = Literal[
    "equal",
    "greater_than_or_equal",
    "less_than_or_equal",
    "within_closed_interval",
]


class BenchmarkAcceptanceCriterion(CoreModel):
    """One authored acceptance threshold for the benchmark envelope."""

    id: str = Field(min_length=1)
    verifier: str = Field(min_length=1)
    metric: str = Field(min_length=1)
    operator: AcceptanceOperator
    threshold: Any | None = None
    minimum: float | None = None
    maximum: float | None = None
    unit: str | None = None
    fixture: str | None = None
    operation_id: str | None = None
    required_blocker: str | None = None
    required_count: int | None = Field(default=None, ge=1)
    same_query_geometry_as_initial: bool | None = None
    additional_requirement: str | None = None
    scope_scene: str | None = None
    scope_note: str | None = None
    ignored_assembled_contact_pairs: list[tuple[str, str]] = Field(default_factory=list)

    @field_validator("threshold")
    @classmethod
    def threshold_is_data_only(cls, value: Any) -> Any:
        return _validate_json_value(value, location="threshold")

    @model_validator(mode="after")
    def operator_has_bounds(self) -> "BenchmarkAcceptanceCriterion":
        if self.operator == "within_closed_interval":
            if self.minimum is None or self.maximum is None:
                raise ValueError("closed-interval criteria require minimum and maximum")
            if self.minimum > self.maximum:
                raise ValueError("acceptance minimum cannot exceed maximum")
        elif self.threshold is None:
            raise ValueError(f"{self.operator} criteria require a threshold")
        return self


class AcceptanceCriteriaSet(CoreModel):
    schema_version: Literal["1.0"] = "1.0"
    criteria_set_id: str = Field(min_length=1)
    all_required: bool = True
    criteria: list[BenchmarkAcceptanceCriterion] = Field(min_length=1)

    @model_validator(mode="after")
    def criterion_ids_are_unique(self) -> "AcceptanceCriteriaSet":
        ids = [item.id for item in self.criteria]
        if len(ids) != len(set(ids)):
            raise ValueError("acceptance criterion IDs must be unique")
        return self


class BenchmarkObservation(CoreModel):
    path: str = Field(min_length=1, pattern=_STATE_PATH_PATTERN)
    value: Any
    unit: str = Field(min_length=1)
    method: str = Field(min_length=1)
    source_ref: str = Field(min_length=1)
    sample_count: int | None = Field(default=None, ge=1)
    minimum_observed: float | None = None
    maximum_observed: float | None = None
    uncertainty: dict[str, Any] = Field(default_factory=dict)

    @field_validator("path")
    @classmethod
    def path_is_safe(cls, value: str) -> str:
        return _validate_state_path(value)

    @field_validator("value")
    @classmethod
    def value_is_data_only(cls, value: Any) -> Any:
        return _validate_json_value(value)

    @model_validator(mode="after")
    def observed_range_is_ordered(self) -> "BenchmarkObservation":
        if (
            self.minimum_observed is not None
            and self.maximum_observed is not None
            and self.minimum_observed > self.maximum_observed
        ):
            raise ValueError("minimum_observed cannot exceed maximum_observed")
        return self


class ObservationSet(CoreModel):
    schema_version: Literal["1.0"] = "1.0"
    observation_set_id: str = Field(min_length=1)
    scenario_id: str = Field(min_length=1)
    evidence_scope: Literal["deterministic_benchmark_fixture"]
    physical_validation: Literal[False]
    observations: list[BenchmarkObservation] = Field(min_length=1)

    @model_validator(mode="after")
    def observation_paths_are_unique(self) -> "ObservationSet":
        paths = [item.path for item in self.observations]
        if len(paths) != len(set(paths)):
            raise ValueError("observation paths must be unique")
        return self


class BenchmarkScenario(CoreModel):
    """Strict manifest joining the benchmark's bounded input graph."""

    schema_version: Literal["1.0"] = "1.0"
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    safety_classification: Literal["tier_a_benign_design"]
    goal: str = Field(min_length=1)
    component_manifest: str = Field(min_length=1)
    tools: list[str] = Field(min_length=1)
    robot: str = Field(min_length=1)
    initial_operation_sequence: str = Field(min_length=1)
    repaired_operation_sequence: str = Field(min_length=1)
    initial_access_scene: str = Field(min_length=1)
    repaired_access_scene: str = Field(min_length=1)
    viewer_scene: str = Field(min_length=1)
    reachability_targets: str = Field(min_length=1)
    invalid_variants: list[str] = Field(min_length=2)
    acceptance_criteria: str = Field(min_length=1)
    observations: str = Field(min_length=1)
    seeds: str = Field(min_length=1)
    adapter_claims: dict[str, str] = Field(default_factory=dict)
    unresolved_uncertainties: list[str] = Field(default_factory=list)


PhysicalValue = UnitValue | float | int
