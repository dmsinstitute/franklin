"""Deterministic scene construction, AABB clearance, and tool access checks."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from typing import TYPE_CHECKING, Any, Iterable, Mapping, Sequence

from .types import (
    AccessibilityQuery,
    AccessibilityResult,
    AxisAlignedBoundingBox,
    ClearanceFinding,
    ClearanceReport,
    SceneManifest,
    SceneObject,
    Vector3,
)

if TYPE_CHECKING:
    # The adapters use structural conversion at runtime so core stays free to
    # evolve, but these anticipated types document the intended boundary.
    from physical_agent.core.models import Component


def _mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump(mode="python")
        if isinstance(dumped, Mapping):
            return dumped
    if is_dataclass(value):
        dumped = asdict(value)
        if isinstance(dumped, Mapping):
            return dumped
    if hasattr(value, "__dict__"):
        return vars(value)
    raise TypeError(f"cannot convert {type(value).__name__} to a scene record")


def _nested(record: Mapping[str, Any], *paths: tuple[str, ...]) -> Any | None:
    for path in paths:
        current: Any = record
        for key in path:
            try:
                current = (
                    current.get(key)
                    if isinstance(current, Mapping)
                    else getattr(current, key)
                )
            except (AttributeError, TypeError):
                current = None
            if current is None:
                break
        if current is not None:
            return current
    return None


def _vector(value: Any, *, field_name: str) -> Vector3:
    if isinstance(value, Vector3):
        return value
    if isinstance(value, Mapping):
        if {"x", "y", "z"}.issubset(value):
            return Vector3(float(value["x"]), float(value["y"]), float(value["z"]))
        if "value" in value:
            return _vector(value["value"], field_name=field_name)
    if hasattr(value, "value"):
        return _vector(value.value, field_name=field_name)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return Vector3.from_value(value)
    raise ValueError(f"{field_name} must be a three-element SI vector")


def canonical_record_hash(record: Mapping[str, Any]) -> str:
    payload = json.dumps(record, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DeterministicSceneAdapter:
    """Convert core components or fixture mappings into sorted AABB scenes."""

    def object_from_record(
        self,
        component: "Component | Mapping[str, Any] | Any",
        *,
        center_m: Sequence[float] | Vector3 | None = None,
    ) -> SceneObject:
        record = _mapping(component)
        object_id = _nested(
            record,
            ("id",),
            ("component_id",),
            ("entity_id",),
            ("object_id",),
        )
        if not isinstance(object_id, str):
            raise ValueError("component record requires a string id")

        dimensions = _nested(
            record,
            ("geometry", "bounding_box_m"),
            ("geometry", "dimensions_m"),
            ("bounding_box_m",),
            ("dimensions_m",),
            ("size_m",),
        )
        scale = 1.0
        if dimensions is None:
            dimensions = _nested(
                record,
                ("geometry", "bounding_box_mm"),
                ("bounding_box_mm",),
            )
            scale = 0.001
        if dimensions is None:
            raise ValueError(
                f"component {object_id!r} has no explicit bounding-box dimensions"
            )
        size = _vector(dimensions, field_name="bounding_box") .scaled(scale)

        resolved_center = center_m
        if resolved_center is None:
            resolved_center = _nested(
                record,
                ("pose", "position_m"),
                ("geometry", "center_m"),
                ("center_m",),
                ("position_m",),
            )
        if resolved_center is None:
            resolved_center = (0.0, 0.0, 0.0)
        center = _vector(resolved_center, field_name="center_m")

        category = str(_nested(record, ("kind",), ("category",)) or "component")
        source_hash = _nested(
            record,
            ("content_hash",),
            ("artifact_hash",),
            ("provenance", "content_hash"),
        )
        return SceneObject(
            object_id=object_id,
            bounds=AxisAlignedBoundingBox.from_center_size(center, size),
            category=category,
            collision_enabled=bool(record.get("collision_enabled", True)),
            source_hash=(
                str(source_hash)
                if source_hash is not None
                else canonical_record_hash(record)
            ),
        )

    def build_scene(
        self,
        objects: Iterable[SceneObject | Mapping[str, Any] | Any],
        *,
        seed: int,
        frame: str = "world",
    ) -> SceneManifest:
        converted = [
            item if isinstance(item, SceneObject) else self.object_from_record(item)
            for item in objects
        ]
        return SceneManifest(
            objects=tuple(sorted(converted, key=lambda item: item.object_id)),
            seed=int(seed),
            frame=frame,
        )


def _axis_gap(
    first_minimum: float,
    first_maximum: float,
    second_minimum: float,
    second_maximum: float,
) -> float:
    return max(first_minimum - second_maximum, second_minimum - first_maximum, 0.0)


def _overlap_depths(
    first: AxisAlignedBoundingBox,
    second: AxisAlignedBoundingBox,
) -> Vector3:
    return Vector3(
        min(first.maximum_m.x, second.maximum_m.x)
        - max(first.minimum_m.x, second.minimum_m.x),
        min(first.maximum_m.y, second.maximum_m.y)
        - max(first.minimum_m.y, second.minimum_m.y),
        min(first.maximum_m.z, second.maximum_m.z)
        - max(first.minimum_m.z, second.minimum_m.z),
    )


def aabb_clearance_m(
    first: AxisAlignedBoundingBox,
    second: AxisAlignedBoundingBox,
) -> float:
    gaps = Vector3(
        _axis_gap(
            first.minimum_m.x,
            first.maximum_m.x,
            second.minimum_m.x,
            second.maximum_m.x,
        ),
        _axis_gap(
            first.minimum_m.y,
            first.maximum_m.y,
            second.minimum_m.y,
            second.maximum_m.y,
        ),
        _axis_gap(
            first.minimum_m.z,
            first.maximum_m.z,
            second.minimum_m.z,
            second.maximum_m.z,
        ),
    )
    return gaps.norm


class AABBClearanceAdapter:
    """Conservative broad-phase clearance checker."""

    def __init__(self, *, collision_tolerance_m: float = 1e-12) -> None:
        if collision_tolerance_m < 0:
            raise ValueError("collision_tolerance_m cannot be negative")
        self._collision_tolerance_m = collision_tolerance_m

    def check(
        self,
        scene: SceneManifest,
        minimum_clearance_m: float,
        *,
        ignored_pairs: Iterable[tuple[str, str]] = (),
    ) -> ClearanceReport:
        if minimum_clearance_m < 0:
            raise ValueError("minimum_clearance_m cannot be negative")
        ignored = {tuple(sorted(pair)) for pair in ignored_pairs}
        for pair in ignored:
            if len(pair) != 2:
                raise ValueError("every ignored pair requires two object IDs")

        findings: list[ClearanceFinding] = []
        checked = 0
        ignored_count = 0
        minimum_observed: float | None = None
        enabled = [item for item in scene.objects if item.collision_enabled]
        for index, first in enumerate(enabled):
            for second in enabled[index + 1 :]:
                pair = (first.object_id, second.object_id)
                if pair in ignored:
                    ignored_count += 1
                    continue
                checked += 1
                overlap = _overlap_depths(first.bounds, second.bounds)
                colliding = (
                    overlap.x > self._collision_tolerance_m
                    and overlap.y > self._collision_tolerance_m
                    and overlap.z > self._collision_tolerance_m
                )
                clearance = aabb_clearance_m(first.bounds, second.bounds)
                minimum_observed = (
                    clearance
                    if minimum_observed is None
                    else min(minimum_observed, clearance)
                )
                if colliding:
                    findings.append(
                        ClearanceFinding(
                            object_a=first.object_id,
                            object_b=second.object_id,
                            clearance_m=0.0,
                            penetration_m=min(overlap.x, overlap.y, overlap.z),
                            status="interference",
                        )
                    )
                elif clearance < minimum_clearance_m:
                    findings.append(
                        ClearanceFinding(
                            object_a=first.object_id,
                            object_b=second.object_id,
                            clearance_m=clearance,
                            status="insufficient_clearance",
                        )
                    )

        return ClearanceReport(
            passed=not findings,
            minimum_required_clearance_m=minimum_clearance_m,
            minimum_observed_clearance_m=minimum_observed,
            findings=tuple(findings),
            checked_pair_count=checked,
            ignored_pair_count=ignored_count,
            seed=scene.seed,
        )


def _segment_entry_distance(
    start: Vector3,
    direction: Vector3,
    length_m: float,
    bounds: AxisAlignedBoundingBox,
) -> float | None:
    unit_direction = direction.normalized()
    lower = 0.0
    upper = float(length_m)
    axes = (
        (start.x, unit_direction.x, bounds.minimum_m.x, bounds.maximum_m.x),
        (start.y, unit_direction.y, bounds.minimum_m.y, bounds.maximum_m.y),
        (start.z, unit_direction.z, bounds.minimum_m.z, bounds.maximum_m.z),
    )
    for origin, component, minimum, maximum in axes:
        if math.isclose(component, 0.0, abs_tol=1e-15):
            if origin < minimum or origin > maximum:
                return None
            continue
        near = (minimum - origin) / component
        far = (maximum - origin) / component
        if near > far:
            near, far = far, near
        lower = max(lower, near)
        upper = min(upper, far)
        if lower > upper:
            return None
    return max(0.0, lower) if lower <= length_m else None


class ToolAccessibilityAdapter:
    """Capsule-like straight approach test against inflated AABBs."""

    def check_access(
        self,
        scene: SceneManifest,
        query: AccessibilityQuery,
    ) -> AccessibilityResult:
        hits: list[tuple[float, str]] = []
        for item in scene.objects:
            if not item.collision_enabled or item.object_id in query.ignored_object_ids:
                continue
            distance = _segment_entry_distance(
                query.target_m,
                query.approach_direction,
                query.approach_distance_m,
                item.bounds.inflated(query.tool_radius_m),
            )
            if distance is not None:
                hits.append((distance, item.object_id))
        hits.sort(key=lambda item: (item[0], item[1]))
        return AccessibilityResult(
            query_id=query.query_id,
            accessible=not hits,
            blocked_by=tuple(object_id for _, object_id in hits),
            nearest_blocker_distance_m=(None if not hits else hits[0][0]),
            seed=scene.seed,
        )
