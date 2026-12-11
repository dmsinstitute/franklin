"""Typed, backend-neutral boundaries for geometry and motion adapters.

The core package owns engineering-domain models.  Adapters intentionally accept
small immutable value objects so that simulator-specific objects never leak into
planning code.  ``DeterministicSceneAdapter`` (in :mod:`geometry`) is the bridge
from core models or plain fixture mappings into these types.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Iterable, Mapping, Protocol, Sequence, runtime_checkable


def _finite(value: float, *, name: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _rounded(value: float) -> float:
    """Normalize adapter output without hiding meaningful sub-micron values."""

    return round(float(value), 12)


@dataclass(frozen=True, order=True)
class Vector3:
    """A three-dimensional vector in SI metres unless stated otherwise."""

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", _finite(self.x, name="x"))
        object.__setattr__(self, "y", _finite(self.y, name="y"))
        object.__setattr__(self, "z", _finite(self.z, name="z"))

    @classmethod
    def from_value(cls, value: Vector3 | Sequence[float]) -> Vector3:
        if isinstance(value, cls):
            return value
        if len(value) != 3:
            raise ValueError("a 3D vector requires exactly three values")
        return cls(float(value[0]), float(value[1]), float(value[2]))

    def as_list(self) -> list[float]:
        return [_rounded(self.x), _rounded(self.y), _rounded(self.z)]

    def __add__(self, other: Vector3) -> Vector3:
        return Vector3(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: Vector3) -> Vector3:
        return Vector3(self.x - other.x, self.y - other.y, self.z - other.z)

    def scaled(self, factor: float) -> Vector3:
        return Vector3(self.x * factor, self.y * factor, self.z * factor)

    @property
    def norm(self) -> float:
        return math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)

    def normalized(self) -> Vector3:
        length = self.norm
        if length == 0:
            raise ValueError("a zero-length direction is not valid")
        return self.scaled(1.0 / length)


@dataclass(frozen=True)
class AxisAlignedBoundingBox:
    """An axis-aligned bounding box expressed in metres."""

    minimum_m: Vector3
    maximum_m: Vector3

    def __post_init__(self) -> None:
        if (
            self.maximum_m.x < self.minimum_m.x
            or self.maximum_m.y < self.minimum_m.y
            or self.maximum_m.z < self.minimum_m.z
        ):
            raise ValueError("AABB maximum must be greater than or equal to minimum")

    @classmethod
    def from_center_size(
        cls,
        center_m: Vector3 | Sequence[float],
        size_m: Vector3 | Sequence[float],
    ) -> AxisAlignedBoundingBox:
        center = Vector3.from_value(center_m)
        size = Vector3.from_value(size_m)
        if size.x <= 0 or size.y <= 0 or size.z <= 0:
            raise ValueError("AABB dimensions must all be positive")
        half = size.scaled(0.5)
        return cls(center - half, center + half)

    @property
    def center_m(self) -> Vector3:
        return (self.minimum_m + self.maximum_m).scaled(0.5)

    @property
    def size_m(self) -> Vector3:
        return self.maximum_m - self.minimum_m

    def inflated(self, radius_m: float) -> AxisAlignedBoundingBox:
        radius = _finite(radius_m, name="radius_m")
        if radius < 0:
            raise ValueError("radius_m cannot be negative")
        delta = Vector3(radius, radius, radius)
        return AxisAlignedBoundingBox(self.minimum_m - delta, self.maximum_m + delta)

    def as_dict(self) -> dict[str, list[float]]:
        return {
            "minimum_m": self.minimum_m.as_list(),
            "maximum_m": self.maximum_m.as_list(),
        }


@dataclass(frozen=True)
class SceneObject:
    """One collision object in an analytic scene."""

    object_id: str
    bounds: AxisAlignedBoundingBox
    category: str = "component"
    collision_enabled: bool = True
    source_hash: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict, compare=False)

    def __post_init__(self) -> None:
        if not self.object_id or self.object_id.strip() != self.object_id:
            raise ValueError("object_id must be a non-empty trimmed string")

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "object_id": self.object_id,
            "category": self.category,
            "collision_enabled": self.collision_enabled,
            "bounds": self.bounds.as_dict(),
        }
        if self.source_hash is not None:
            result["source_hash"] = self.source_hash
        if self.metadata:
            result["metadata"] = dict(sorted(self.metadata.items()))
        return result


@dataclass(frozen=True)
class SceneManifest:
    """A deterministic scene snapshot."""

    objects: tuple[SceneObject, ...]
    seed: int
    frame: str = "world"
    length_unit: str = "m"
    schema_version: str = "1.0"

    def __post_init__(self) -> None:
        ids = [item.object_id for item in self.objects]
        if ids != sorted(ids):
            raise ValueError("scene objects must be sorted by object_id")
        if len(ids) != len(set(ids)):
            raise ValueError("scene object IDs must be unique")

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "adapter": "analytic_aabb",
            "seed": int(self.seed),
            "frame": self.frame,
            "length_unit": self.length_unit,
            "objects": [item.as_dict() for item in self.objects],
        }

    def canonical_json(self) -> str:
        return json.dumps(self.as_dict(), indent=2, sort_keys=True) + "\n"


@dataclass(frozen=True)
class ClearanceFinding:
    object_a: str
    object_b: str
    clearance_m: float
    status: str
    penetration_m: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "object_a": self.object_a,
            "object_b": self.object_b,
            "clearance_m": _rounded(self.clearance_m),
            "penetration_m": _rounded(self.penetration_m),
            "status": self.status,
        }


@dataclass(frozen=True)
class ClearanceReport:
    passed: bool
    minimum_required_clearance_m: float
    minimum_observed_clearance_m: float | None
    findings: tuple[ClearanceFinding, ...]
    checked_pair_count: int
    ignored_pair_count: int
    seed: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "adapter": "analytic_aabb",
            "check": "clearance",
            "passed": self.passed,
            "seed": int(self.seed),
            "minimum_required_clearance_m": _rounded(
                self.minimum_required_clearance_m
            ),
            "minimum_observed_clearance_m": (
                None
                if self.minimum_observed_clearance_m is None
                else _rounded(self.minimum_observed_clearance_m)
            ),
            "checked_pair_count": self.checked_pair_count,
            "ignored_pair_count": self.ignored_pair_count,
            "findings": [item.as_dict() for item in self.findings],
        }


@dataclass(frozen=True)
class AccessibilityQuery:
    """Straight-line tool approach query.

    The segment begins at ``target_m`` and extends in ``approach_direction``.
    ``tool_radius_m`` inflates scene obstacles, approximating a capsule sweep.
    """

    query_id: str
    target_m: Vector3
    approach_direction: Vector3
    approach_distance_m: float
    tool_radius_m: float
    ignored_object_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.query_id:
            raise ValueError("query_id is required")
        if self.approach_distance_m <= 0:
            raise ValueError("approach_distance_m must be positive")
        if self.tool_radius_m < 0:
            raise ValueError("tool_radius_m cannot be negative")
        self.approach_direction.normalized()


@dataclass(frozen=True)
class AccessibilityResult:
    query_id: str
    accessible: bool
    blocked_by: tuple[str, ...]
    nearest_blocker_distance_m: float | None
    seed: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "adapter": "analytic_capsule_sweep",
            "check": "tool_accessibility",
            "query_id": self.query_id,
            "accessible": self.accessible,
            "blocked_by": list(self.blocked_by),
            "nearest_blocker_distance_m": (
                None
                if self.nearest_blocker_distance_m is None
                else _rounded(self.nearest_blocker_distance_m)
            ),
            "seed": int(self.seed),
        }


@dataclass(frozen=True)
class RobotWorkspace:
    """Bounded spherical approximation of one robot arm's workspace."""

    arm_id: str
    shoulder_position_m: Vector3
    minimum_reach_m: float
    maximum_reach_m: float
    minimum_z_m: float
    maximum_z_m: float

    def __post_init__(self) -> None:
        if not self.arm_id:
            raise ValueError("arm_id is required")
        if self.minimum_reach_m < 0:
            raise ValueError("minimum_reach_m cannot be negative")
        if self.maximum_reach_m <= self.minimum_reach_m:
            raise ValueError("maximum_reach_m must exceed minimum_reach_m")
        if self.maximum_z_m < self.minimum_z_m:
            raise ValueError("maximum_z_m must be >= minimum_z_m")


@dataclass(frozen=True)
class ReachabilityQuery:
    query_id: str
    target_m: Vector3
    allowed_arms: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReachabilityResult:
    query_id: str
    reachable: bool
    selected_arm: str | None
    distance_m: float | None
    evaluated_arms: tuple[str, ...]
    reason_code: str
    seed: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "adapter": "analytic_spherical_workspace",
            "check": "reachability",
            "query_id": self.query_id,
            "reachable": self.reachable,
            "selected_arm": self.selected_arm,
            "distance_m": (
                None if self.distance_m is None else _rounded(self.distance_m)
            ),
            "evaluated_arms": list(self.evaluated_arms),
            "reason_code": self.reason_code,
            "seed": int(self.seed),
        }


@runtime_checkable
class ClearanceAdapter(Protocol):
    def check(
        self,
        scene: SceneManifest,
        minimum_clearance_m: float,
        *,
        ignored_pairs: Iterable[tuple[str, str]] = (),
    ) -> ClearanceReport: ...


@runtime_checkable
class AccessibilityAdapter(Protocol):
    def check_access(
        self,
        scene: SceneManifest,
        query: AccessibilityQuery,
    ) -> AccessibilityResult: ...


@runtime_checkable
class ReachabilityAdapter(Protocol):
    def check(
        self,
        query: ReachabilityQuery,
    ) -> ReachabilityResult: ...
