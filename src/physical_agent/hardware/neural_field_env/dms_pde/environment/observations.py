"""Observation payload. The field sees I(x), not this dict."""

from typing import Any

from .causal_graph import CausalWorld


def observe(world: CausalWorld) -> dict[str, Any]:
    return {"state": dict(world.state), "t": world.t, "physical_validation": False}
