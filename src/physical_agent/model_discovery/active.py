"""Choose an intervention that disagrees most between two models."""

from __future__ import annotations

from typing import Any

import numpy as np

from physical_agent.model_discovery.simulate import rollout
from physical_agent.model_discovery.types import CandidateModel, DiscoveryDataset


def discriminating_input(
    ds: DiscoveryDataset,
    models: list[CandidateModel],
    *,
    start: int | None = None,
    n_steps: int = 8,
    grid: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 1.5),
) -> dict[str, Any]:
    """v0.1: scan a scalar scale on the first control or first state bump."""
    if len(models) < 2:
        return {"ok": True, "action": None, "reason": "need at least two candidates"}
    start = ds.n_times // 2 if start is None else int(start)
    best_a = 0.0
    best_div = -1.0
    field = ds.state_names()[0]
    for a in grid:
        ds_a = _bump(ds, field, float(a))
        p0 = rollout(models[0], ds_a, start=start, n_steps=n_steps)
        p1 = rollout(models[1], ds_a, start=start, n_steps=n_steps)
        k = field
        div = float(np.mean((p0[k] - p1[k]) ** 2))
        if div > best_div:
            best_div = div
            best_a = float(a)
    return {
        "ok": True,
        "action": {"bump_state": field, "amplitude": best_a},
        "disagreement": best_div,
        "physical_validation": False,
        "notes": ["discriminates candidates by simulated disagreement; not an executed experiment"],
    }


def _bump(ds: DiscoveryDataset, field: str, amp: float) -> DiscoveryDataset:
    obs = {k: np.array(v, copy=True) for k, v in ds.observations.items()}
    obs[field] = obs[field] + float(amp)
    return DiscoveryDataset(
        timestamps=ds.timestamps,
        observations=obs,
        controls=ds.controls,
        spatial_coordinates=ds.spatial_coordinates,
        dx=ds.dx,
        dt=ds.dt,
        kind=ds.kind,
        metadata=ds.metadata,
    )
