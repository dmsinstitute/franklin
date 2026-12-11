"""Deterministic inspection and comparison of simulator episodes.

The debugger is intentionally episode-based. It does not rerun a plant or
invent a hidden state; it navigates the measured observations and native
payloads already recorded by a ``SimulationEpisode``. A later backend can add
checkpoint restoration without changing this inspection contract.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .episode import SimulationEpisode, SimulationObservation

BreakpointKind = Literal[
    "time",
    "failure_code",
    "action_kind",
    "state_change",
]


class SimulationBreakpoint(BaseModel):
    """A typed pause condition over recorded episode evidence."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: BreakpointKind
    value: str | float
    enabled: bool = True


class DebugTimelinePoint(BaseModel):
    """One navigable measured point in an episode."""

    model_config = ConfigDict(extra="forbid")

    index: int
    sim_time_s: float
    state_sha256: str
    action_indices: list[int] = Field(default_factory=list)
    payload: dict[str, Any] = Field(default_factory=dict)


class SimulationDivergence(BaseModel):
    """The first differing field between two measured payloads."""

    model_config = ConfigDict(extra="forbid")

    index: int
    path: str
    expected: Any = None
    observed: Any = None
    delta: float | None = None
    detail: str


class DebugComparison(BaseModel):
    """Deterministic comparison of two recorded episodes."""

    model_config = ConfigDict(extra="forbid")

    identical: bool
    mismatches: list[SimulationDivergence] = Field(default_factory=list)
    left_episode_id: str
    right_episode_id: str
    left_status: str
    right_status: str


class DebugStop(BaseModel):
    """Result of continuing a debugger until a breakpoint or episode end."""

    model_config = ConfigDict(extra="forbid")

    stopped: bool
    reason: str
    point: DebugTimelinePoint | None = None
    breakpoint_id: str | None = None


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key in sorted(value):
            path = f"{prefix}.{key}" if prefix else str(key)
            result.update(_flatten(value[key], path))
        return result
    if isinstance(value, list):
        result = {}
        for index, item in enumerate(value):
            result.update(_flatten(item, f"{prefix}[{index}]"))
        return result
    return {prefix: value}


def _numeric_delta(left: Any, right: Any) -> float | None:
    if isinstance(left, bool) or isinstance(right, bool):
        return None
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if math.isfinite(float(left)) and math.isfinite(float(right)):
            return float(right) - float(left)
    return None


class SimulationDebugger:
    """Navigate, pause, and compare one or two recorded episodes."""

    def __init__(self, episode: SimulationEpisode | dict[str, Any]) -> None:
        self.episode = (
            episode
            if isinstance(episode, SimulationEpisode)
            else SimulationEpisode.model_validate(episode)
        )

    def timeline(self) -> list[DebugTimelinePoint]:
        """Return all measured observations in recorded order."""

        action_indices = [item.index for item in self.episode.actions]
        return [
            DebugTimelinePoint(
                index=observation.index,
                sim_time_s=observation.sim_time_s,
                state_sha256=observation.state_sha256,
                action_indices=action_indices if index == 0 else [],
                payload=observation.payload,
            )
            for index, observation in enumerate(self.episode.observations)
        ]

    def inspect(self, index: int) -> DebugTimelinePoint:
        points = self.timeline()
        if index < 0 or index >= len(points):
            raise IndexError(f"observation index {index} is outside [0, {len(points)})")
        return points[index]

    def continue_until(self, breakpoints: list[SimulationBreakpoint]) -> DebugStop:
        """Stop at the first enabled breakpoint in timeline order."""

        points = self.timeline()
        enabled = [item for item in breakpoints if item.enabled]
        for point in points:
            for breakpoint in enabled:
                if self._matches(breakpoint, point):
                    return DebugStop(
                        stopped=True,
                        reason=f"breakpoint {breakpoint.id} matched",
                        point=point,
                        breakpoint_id=breakpoint.id,
                    )
        return DebugStop(
            stopped=False,
            reason="episode timeline exhausted without a breakpoint",
            point=points[-1] if points else None,
        )

    def first_divergence(
        self,
        expected: list[dict[str, Any]],
        *,
        tolerance: float = 0.0,
    ) -> SimulationDivergence | None:
        """Find the first differing observation field against a reference trace."""

        actual = self.episode.observations
        count = min(len(actual), len(expected))
        for index in range(count):
            actual_fields = _flatten(actual[index].payload)
            expected_fields = _flatten(expected[index])
            for path in sorted(set(actual_fields) | set(expected_fields)):
                left = expected_fields.get(path)
                right = actual_fields.get(path)
                if left == right:
                    continue
                delta = _numeric_delta(left, right)
                if delta is not None and abs(delta) <= tolerance:
                    continue
                return SimulationDivergence(
                    index=index,
                    path=path,
                    expected=left,
                    observed=right,
                    delta=delta,
                    detail="reference and measured observation differ",
                )
        if len(actual) != len(expected):
            return SimulationDivergence(
                index=count,
                path="observations.length",
                expected=len(expected),
                observed=len(actual),
                detail="reference and measured observation counts differ",
            )
        return None

    def compare(self, other: SimulationEpisode | dict[str, Any]) -> DebugComparison:
        """Compare runtime lineage, actions, and measured state hashes."""

        right = (
            other
            if isinstance(other, SimulationEpisode)
            else SimulationEpisode.model_validate(other)
        )
        mismatches: list[SimulationDivergence] = []
        left_actions = [item.model_dump(mode="json") for item in self.episode.actions]
        right_actions = [item.model_dump(mode="json") for item in right.actions]
        if left_actions != right_actions:
            mismatches.append(
                SimulationDivergence(
                    index=0,
                    path="actions",
                    expected=left_actions,
                    observed=right_actions,
                    detail="typed action sequences differ",
                )
            )
        left_observations = [item.state_sha256 for item in self.episode.observations]
        right_observations = [item.state_sha256 for item in right.observations]
        if left_observations != right_observations:
            mismatches.append(
                SimulationDivergence(
                    index=0,
                    path="observations.state_sha256",
                    expected=left_observations,
                    observed=right_observations,
                    detail="measured observation hashes differ",
                )
            )
        left_trace = self.episode.simulation_trace
        right_trace = right.simulation_trace
        if (left_trace is None) != (right_trace is None):
            mismatches.append(
                SimulationDivergence(
                    index=0,
                    path="simulation_trace",
                    expected=left_trace is not None,
                    observed=right_trace is not None,
                    detail="one episode lacks plant provenance",
                )
            )
        elif left_trace is not None and right_trace is not None:
            if left_trace.trace_sha256 != right_trace.trace_sha256:
                mismatches.append(
                    SimulationDivergence(
                        index=0,
                        path="simulation_trace.trace_sha256",
                        expected=left_trace.trace_sha256,
                        observed=right_trace.trace_sha256,
                        detail="compiled plant or raw state lineage differs",
                    )
                )
        return DebugComparison(
            identical=not mismatches,
            mismatches=mismatches,
            left_episode_id=self.episode.episode_id,
            right_episode_id=right.episode_id,
            left_status=self.episode.status,
            right_status=right.status,
        )

    def _matches(self, breakpoint: SimulationBreakpoint, point: DebugTimelinePoint) -> bool:
        if breakpoint.kind == "time":
            return point.sim_time_s >= float(breakpoint.value)
        if breakpoint.kind == "state_change":
            if point.index == 0:
                return False
            previous = self.episode.observations[point.index - 1]
            return previous.state_sha256 != point.state_sha256
        if breakpoint.kind == "failure_code":
            return str(self.episode.failure_code or "") == str(breakpoint.value)
        if breakpoint.kind == "action_kind":
            return any(item.kind == breakpoint.value for item in self.episode.actions)
        return False


def debug_simulation_episode_schema() -> dict[str, Any]:
    return {
        "breakpoint": SimulationBreakpoint.model_json_schema(),
        "timeline_point": DebugTimelinePoint.model_json_schema(),
        "divergence": SimulationDivergence.model_json_schema(),
        "comparison": DebugComparison.model_json_schema(),
        "stop": DebugStop.model_json_schema(),
    }


__all__ = [
    "DebugComparison",
    "DebugStop",
    "DebugTimelinePoint",
    "SimulationBreakpoint",
    "SimulationDebugger",
    "SimulationDivergence",
    "debug_simulation_episode_schema",
]
