"""Shared deterministic lifecycle for MuJoCo-backed physical models.

Domain adapters decide how a model is compiled, which controls are written, and
how observations are interpreted.  This module owns the common plant lifecycle:
compile, reset, forward, step, and raw simulator-state provenance.  Keeping
those operations here prevents each domain adapter from quietly inventing a
different stepping or replay contract.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict


def _canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class RuntimeCompileError(RuntimeError):
    """Raised when a MuJoCo runtime cannot compile its model."""


class SimulationTrace(BaseModel):
    """Deterministic provenance for one run on one compiled plant."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.simulation_trace.v1"
    adapter: str
    backend: str = "mujoco"
    backend_version: str
    model_sha256: str
    seed: int | None = None
    timestep_s: float
    step_count: int
    duration_s: float
    initial_state_sha256: str
    final_state_sha256: str

    @property
    def trace_sha256(self) -> str:
        return _canonical_sha256(
            self.model_dump(mode="json")
        )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["trace_sha256"] = self.trace_sha256
        return payload


class MuJoCoRuntime:
    """Own a compiled MuJoCo model and its authoritative mutable data.

    ``step`` is intentionally the only method in Franklin's shared runtime
    that calls ``mujoco.mj_step``.  Domain adapters may write controls or
    inspect ``model``/``data`` between calls, but they do not advance time
    directly.
    """

    def __init__(self, mjcf: str, *, adapter: str) -> None:
        self._mjcf = str(mjcf)
        self.adapter = str(adapter)
        try:
            self._model = mujoco.MjModel.from_xml_string(self._mjcf)
        except ValueError as exc:  # pragma: no cover - kernel diagnostics vary
            raise RuntimeCompileError(f"MJCF failed to compile: {exc}") from exc
        self._data = mujoco.MjData(self._model)
        self._step_count = 0
        self._seed: int | None = None
        self._initial_state_sha256: str | None = None

    @property
    def mjcf(self) -> str:
        return self._mjcf

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @property
    def data(self) -> mujoco.MjData:
        return self._data

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def seed(self) -> int | None:
        return self._seed

    @property
    def model_sha256(self) -> str:
        return hashlib.sha256(self._mjcf.encode("utf-8")).hexdigest()

    def backend_report(self) -> dict[str, Any]:
        """Return model/backend facts shared by all MuJoCo adapters."""

        return {
            "adapter": self.adapter,
            "backend": "mujoco",
            "backend_version": mujoco.__version__,
            "mjcf_sha256": self.model_sha256,
            "timestep_s": float(self._model.opt.timestep),
            "degrees_of_freedom": int(self._model.nv),
            "body_count": int(self._model.nbody),
            "geom_count": int(self._model.ngeom),
        }

    def reset(self, *, seed: int | None = None) -> None:
        """Reset mutable simulator state without imposing domain semantics."""

        mujoco.mj_resetData(self._model, self._data)
        self._step_count = 0
        self._seed = None if seed is None else int(seed)
        self._initial_state_sha256 = None

    def forward(self) -> None:
        """Recompute derived state without advancing physical time."""

        mujoco.mj_forward(self._model, self._data)

    def step(self, steps: int = 1) -> None:
        """Advance physical time by a positive number of solver steps."""

        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError("steps must be a positive integer")
        for _ in range(steps):
            mujoco.mj_step(self._model, self._data)
        self._step_count += steps

    def state_snapshot(self) -> dict[str, Any]:
        """Capture the mutable plant state that determines future behaviour."""

        def values(name: str) -> list[float]:
            array = np.asarray(getattr(self._data, name)).reshape(-1)
            return [float(value) for value in array]

        return {
            "time_s": float(self._data.time),
            "step_count": self._step_count,
            "qpos": values("qpos"),
            "qvel": values("qvel"),
            "act": values("act"),
            "ctrl": values("ctrl"),
            "qfrc_applied": values("qfrc_applied"),
            "xfrc_applied": values("xfrc_applied"),
        }

    def state_sha256(self) -> str:
        return _canonical_sha256(self.state_snapshot())

    def mark_initial_state(self) -> str:
        """Set the start of the current run and return its state digest."""

        self._initial_state_sha256 = self.state_sha256()
        return self._initial_state_sha256

    def trace(self) -> SimulationTrace:
        """Return deterministic provenance for the current run."""

        if self._initial_state_sha256 is None:
            self.mark_initial_state()
        return SimulationTrace(
            adapter=self.adapter,
            backend_version=mujoco.__version__,
            model_sha256=self.model_sha256,
            seed=self._seed,
            timestep_s=float(self._model.opt.timestep),
            step_count=self._step_count,
            duration_s=float(self._data.time),
            initial_state_sha256=self._initial_state_sha256,
            final_state_sha256=self.state_sha256(),
        )


__all__ = [
    "MuJoCoRuntime",
    "RuntimeCompileError",
    "SimulationTrace",
]
