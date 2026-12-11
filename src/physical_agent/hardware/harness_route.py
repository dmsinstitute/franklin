"""Persist a 3D harness polyline on the assembly and screen it.

Point-to-point lengths already exist. This stores waypoints so the route is
part of the design rather than a one-shot screen. Flex life stays missing.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly
from .harness_bends import screen_harness_bends

SCHEMA_ID = "franklin.harness_route.v1"


class HarnessRoute(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = SCHEMA_ID
    id: str
    waypoints_m: list[list[float]] = Field(default_factory=list)
    min_radius_m: float | None = None
    flex_life: str = "missing"
    clip_points: list[str] = Field(default_factory=list)
    physical_validation: bool = False

    @model_validator(mode="after")
    def _lock(self) -> HarnessRoute:
        if self.physical_validation:
            raise ValueError("harness route cannot claim physical_validation")
        if len(self.waypoints_m) < 2:
            raise ValueError("harness route needs at least two waypoints")
        for point in self.waypoints_m:
            if len(point) != 3:
                raise ValueError("each waypoint must be [x, y, z] metres")
        return self


@gated("physical_agent.hardware.harness_route.set_harness_route")
def set_harness_route(assembly: Assembly, route: HarnessRoute) -> dict[str, Any]:
    screen = (
        screen_harness_bends(
            route.waypoints_m, min_radius_m=route.min_radius_m, harness_id=route.id
        )
        if route.min_radius_m is not None
        else {"status": "unchecked", "note": "min_radius_m not declared"}
    )
    payload = route.model_dump(mode="json")
    payload["screen"] = screen
    payload["fidelity"] = "estimated"
    payload["physical_validation"] = False
    payload["note"] = "Stored polyline. Flex life and harness stiffness stay missing."
    log = list(assembly.parameter_records.get("harness_routes") or [])
    log = [item for item in log if item.get("id") != route.id]
    log.append(payload)
    assembly.parameter_records["harness_routes"] = log
    return payload


def get_harness_routes(assembly: Assembly) -> list[dict[str, Any]]:
    return list(assembly.parameter_records.get("harness_routes") or [])


__all__ = ["SCHEMA_ID", "HarnessRoute", "get_harness_routes", "set_harness_route"]
