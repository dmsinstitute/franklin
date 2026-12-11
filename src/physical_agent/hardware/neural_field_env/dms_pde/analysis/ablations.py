"""State ablations: reset u, reset m, shuffle m, restore."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..agent.interface import ClosedLoop
from ..pde.fields import FieldState


def snapshot_fields(loop: ClosedLoop) -> FieldState:
    return loop.state.copy()


def restore_fields(loop: ClosedLoop, saved: FieldState) -> None:
    loop.state = saved.copy()


def reset_fast(loop: ClosedLoop, rng: np.random.Generator | None = None) -> None:
    rng = rng or np.random.default_rng(0)
    loop.state.u = 0.02 * rng.standard_normal(loop.state.u.shape)
    loop.state.e = np.zeros_like(loop.state.e)


def reset_memory(loop: ClosedLoop) -> None:
    loop.state.m = np.zeros_like(loop.state.m)


def shuffle_memory(loop: ClosedLoop, rng: np.random.Generator) -> None:
    flat = loop.state.m.ravel().copy()
    rng.shuffle(flat)
    loop.state.m = flat.reshape(loop.state.m.shape)


def run_ablations(loop: ClosedLoop, probe) -> dict[str, Any]:
    """probe(loop) -> metrics dict. Restores the original state at the end."""

    saved = snapshot_fields(loop)
    rng = np.random.default_rng(loop.seed + 17)
    rows: dict[str, Any] = {}
    rows["intact"] = probe(loop)
    restore_fields(loop, saved)
    reset_fast(loop, rng)
    rows["reset_u"] = probe(loop)
    restore_fields(loop, saved)
    reset_memory(loop)
    rows["reset_m"] = probe(loop)
    restore_fields(loop, saved)
    shuffle_memory(loop, rng)
    rows["shuffle_m"] = probe(loop)
    restore_fields(loop, saved)
    rows["restored"] = probe(loop)
    restore_fields(loop, saved)
    return {"ok": True, "ablations": rows, "physical_validation": False}
