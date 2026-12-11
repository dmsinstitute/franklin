"""Replayable hardware-in-the-loop execution contracts.

HIL is an adapter boundary, not a hidden network or deployment path.  The
default adapter runs Franklin's compiled plant in a deterministic command /
telemetry loop; an external adapter can implement the same protocol in a
separate, explicitly authorised process.  Every exchange is recorded and
hashed, command limits are checked before sending, and emergency stop is
called on any fault.  A successful simulator-in-the-loop run is not silently
promoted to physical validation.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..sim.runtime import MuJoCoRuntime, SimulationTrace


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class HILConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_rate_hz: float = Field(default=100.0, gt=0.0)
    timeout_s: float = Field(default=0.25, gt=0.0)
    command_limits: dict[str, tuple[float, float]] = Field(default_factory=dict)
    telemetry_tolerances: dict[str, float] = Field(default_factory=dict)
    require_emergency_stop: bool = True
    calibration_evidence_ids: list[str] = Field(default_factory=list)
    authorization_ref: str = ""
    seed: int = 0


class HILCommand(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_s: float = Field(ge=0.0)
    values: dict[str, float] = Field(default_factory=dict)


class HILTelemetry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_s: float = Field(ge=0.0)
    values: dict[str, float] = Field(default_factory=dict)
    status: str = "ok"


class HILAdapter(Protocol):
    name: str

    def exchange(self, command: HILCommand, timeout_s: float) -> HILTelemetry: ...

    def emergency_stop(self) -> None: ...

    @gated("physical_agent.hardware.hil.HILAdapter.close")
    def close(self) -> None: ...


@dataclass
class ReplayHILAdapter:
    """Deterministic adapter for tests, replay, and controller bring-up."""

    telemetry: list[dict[str, Any]]
    name: str = "replay"
    _index: int = 0
    stopped: bool = False

    @gated("physical_agent.hardware.hil.ReplayHILAdapter.exchange")
    def exchange(self, command: HILCommand, timeout_s: float) -> HILTelemetry:
        del timeout_s
        if self.stopped:
            raise RuntimeError("HIL adapter is stopped")
        if self._index >= len(self.telemetry):
            return HILTelemetry(t_s=command.t_s, values=dict(command.values))
        row = self.telemetry[self._index]
        self._index += 1
        return HILTelemetry.model_validate(row)

    def emergency_stop(self) -> None:
        self.stopped = True

    @gated("physical_agent.hardware.hil.ReplayHILAdapter.close")
    def close(self) -> None:
        return None


class MuJoCoHILAdapter:
    """Software HIL adapter: controller commands exchange with a real plant."""

    name = "mujoco_plant"

    def __init__(self, assembly: Any, *, timestep_s: float | None = None) -> None:
        import mujoco

        from .articulated import compile_articulated

        xml, _report, _frames = compile_articulated(assembly, float_base=False)
        self._mujoco = mujoco
        self._runtime = MuJoCoRuntime(xml, adapter="mujoco_hil_v1")
        self._model = self._runtime.model
        if timestep_s is not None:
            self._model.opt.timestep = float(timestep_s)
        self._data = self._runtime.data
        self._runtime.forward()
        self._runtime.mark_initial_state()
        self._joint_by_channel: dict[str, int] = {}
        for index in range(int(self._model.nu)):
            actuator = mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_ACTUATOR, index) or ""
            if actuator.startswith("a_"):
                self._joint_by_channel[actuator[2:]] = index
        self.stopped = False

    def exchange(self, command: HILCommand, timeout_s: float) -> HILTelemetry:
        del timeout_s
        if self.stopped:
            raise RuntimeError("MuJoCo HIL adapter is stopped")
        for channel, value in command.values.items():
            actuator = self._joint_by_channel.get(channel)
            if actuator is not None:
                self._data.ctrl[actuator] = float(value)
        self._runtime.step()
        values: dict[str, float] = {}
        for channel, actuator in self._joint_by_channel.items():
            joint = int(self._model.actuator_trnid[actuator, 0])
            if joint >= 0:
                values[channel] = float(self._data.qpos[int(self._model.jnt_qposadr[joint])])
        return HILTelemetry(t_s=float(self._data.time), values=values)

    def emergency_stop(self) -> None:
        self.stopped = True
        self._data.ctrl[:] = 0.0

    @gated("physical_agent.hardware.hil.MuJoCoHILAdapter.close")
    def close(self) -> None:
        self.emergency_stop()

    @property
    def runtime(self) -> MuJoCoRuntime:
        return self._runtime


class HILRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.hil.v1"
    adapter: str
    status: str = "failed"
    sample_count: int = 0
    duration_s: float = 0.0
    max_tracking_error: dict[str, float] = Field(default_factory=dict)
    limit_violations: list[str] = Field(default_factory=list)
    telemetry_faults: list[str] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)
    calibration: dict[str, Any] = Field(default_factory=dict)
    passed: bool = False
    physical_validation: bool = False
    simulation_trace: SimulationTrace | None = None
    artifact_sha256: str = ""
    not_included: list[str] = Field(
        default_factory=lambda: [
            "automatic authorization of external hardware",
            "safety certification or emergency-stop validation",
            "physical_validation without reviewed hardware evidence",
        ]
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["artifact_sha256"] = _hash(
            {key: value for key, value in payload.items() if key != "artifact_sha256"}
        )
        return payload


class AuthorizedExternalHILAdapter:
    """Opt-in external hardware adapter that refuses to run without authorization.

    This is the Phase-5 robot-runtime seam. It does **not** talk to real
    hardware by itself. Callers must:

    1. supply a non-empty ``authorization_ref`` matching the HIL config
    2. provide a concrete ``exchange_fn`` / ``emergency_stop_fn`` bound in an
       explicitly authorised process

    Successful exchanges never set ``physical_validation``. Calibration evidence
    ids remain required for any claim beyond software HIL.
    """

    name = "authorized_external"

    def __init__(
        self,
        *,
        authorization_ref: str,
        exchange_fn: Any,
        emergency_stop_fn: Any | None = None,
        close_fn: Any | None = None,
    ) -> None:
        if not str(authorization_ref).strip():
            raise ValueError(
                "AuthorizedExternalHILAdapter requires a non-empty authorization_ref"
            )
        if exchange_fn is None:
            raise ValueError("AuthorizedExternalHILAdapter requires exchange_fn")
        self.authorization_ref = str(authorization_ref).strip()
        self._exchange_fn = exchange_fn
        self._emergency_stop_fn = emergency_stop_fn
        self._close_fn = close_fn
        self.stopped = False

    def exchange(self, command: HILCommand, timeout_s: float) -> HILTelemetry:
        if self.stopped:
            raise RuntimeError("authorized external HIL adapter is stopped")
        result = self._exchange_fn(command, timeout_s)
        if isinstance(result, HILTelemetry):
            return result
        return HILTelemetry.model_validate(result)

    def emergency_stop(self) -> None:
        self.stopped = True
        if self._emergency_stop_fn is not None:
            self._emergency_stop_fn()

    @gated("physical_agent.hardware.hil.AuthorizedExternalHILAdapter.close")
    def close(self) -> None:
        if self._close_fn is not None:
            self._close_fn()


def open_authorized_hil_adapter(
    *,
    authorization_ref: str,
    config: HILConfig | dict[str, Any] | None = None,
    exchange_fn: Any = None,
    emergency_stop_fn: Any | None = None,
    close_fn: Any | None = None,
) -> AuthorizedExternalHILAdapter:
    """Factory that enforces authorization before returning an external adapter."""
    resolved = config if isinstance(config, HILConfig) else HILConfig.model_validate(config or {})
    ref = str(authorization_ref or resolved.authorization_ref or "").strip()
    if not ref:
        raise ValueError(
            "external HIL requires authorization_ref on the adapter or HILConfig"
        )
    if resolved.authorization_ref and resolved.authorization_ref != ref:
        raise ValueError(
            "authorization_ref does not match HILConfig.authorization_ref"
        )
    if exchange_fn is None:
        raise ValueError(
            "external HIL requires an explicitly supplied exchange_fn; "
            "Franklin does not invent a hardware transport"
        )
    return AuthorizedExternalHILAdapter(
        authorization_ref=ref,
        exchange_fn=exchange_fn,
        emergency_stop_fn=emergency_stop_fn,
        close_fn=close_fn,
    )


@gated("hil.run_hil_session")
def run_hil_session(
    adapter: HILAdapter,
    commands: list[HILCommand] | list[dict[str, Any]],
    config: HILConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a bounded command/telemetry trace through a HIL adapter."""

    resolved = config if isinstance(config, HILConfig) else HILConfig.model_validate(config or {})
    # External adapters must carry matching authorization.
    if getattr(adapter, "name", "") == "authorized_external":
        adapter_ref = str(getattr(adapter, "authorization_ref", "") or "")
        if not adapter_ref:
            raise ValueError("authorized_external adapter missing authorization_ref")
        if resolved.authorization_ref and resolved.authorization_ref != adapter_ref:
            raise ValueError("HILConfig.authorization_ref does not match adapter")
        if not resolved.authorization_ref:
            resolved = resolved.model_copy(update={"authorization_ref": adapter_ref})
    parsed = [
        command if isinstance(command, HILCommand) else HILCommand.model_validate(command)
        for command in commands
    ]
    if not parsed:
        raise ValueError("HIL session requires at least one command")
    np.random.seed(resolved.seed)
    limits: list[str] = []
    trace: list[dict[str, Any]] = []
    errors: dict[str, float] = {}
    faults: list[str] = []
    simulation_trace: SimulationTrace | None = None
    start = time.perf_counter()
    stopped = False
    try:
        for command in parsed:
            for channel, value in command.values.items():
                bounds = resolved.command_limits.get(channel)
                if bounds is not None and not (float(bounds[0]) <= value <= float(bounds[1])):
                    limits.append(f"{channel}:{value} outside [{bounds[0]}, {bounds[1]}]")
            if limits:
                raise ValueError("command limit exceeded")
            telemetry = adapter.exchange(command, resolved.timeout_s)
            row = {
                "command": command.model_dump(mode="json"),
                "telemetry": telemetry.model_dump(mode="json"),
            }
            trace.append(row)
            if telemetry.status != "ok":
                faults.append(f"telemetry status {telemetry.status!r} at {telemetry.t_s}")
            for channel, target in command.values.items():
                if channel not in telemetry.values:
                    continue
                error = abs(float(telemetry.values[channel]) - float(target))
                errors[channel] = max(errors.get(channel, 0.0), error)
        tolerance_ok = all(
            errors.get(channel, 0.0) <= tolerance
            for channel, tolerance in resolved.telemetry_tolerances.items()
        )
        passed = not limits and not faults and tolerance_ok
    except Exception as exc:
        faults.append(f"{type(exc).__name__}: {exc}")
        passed = False
    finally:
        runtime = getattr(adapter, "runtime", None)
        if runtime is not None:
            simulation_trace = runtime.trace()
        if not passed and resolved.require_emergency_stop:
            adapter.emergency_stop()
            stopped = True
        adapter.close()
    calibration = {
        "status": "measured_trace" if resolved.calibration_evidence_ids else "missing",
        "evidence_ids": list(resolved.calibration_evidence_ids),
    }
    result = HILRunResult(
        adapter=str(getattr(adapter, "name", type(adapter).__name__)),
        status="passed" if passed else "failed",
        sample_count=len(trace),
        duration_s=(parsed[-1].t_s - parsed[0].t_s) if parsed else 0.0,
        max_tracking_error=errors,
        limit_violations=limits,
        telemetry_faults=faults,
        trace=trace,
        calibration=calibration,
        passed=passed,
        physical_validation=False,
        simulation_trace=simulation_trace,
    )
    payload = result.as_dict()
    payload["wall_time_s"] = time.perf_counter() - start
    payload["emergency_stop_called"] = stopped
    payload["authorization_ref"] = resolved.authorization_ref or None
    payload["note"] = (
        "Authorized external HIL traces are hashed evidence packages. "
        "They do not set physical_validation without reviewed hardware evidence."
        if getattr(adapter, "name", "") == "authorized_external"
        else "Software or replay HIL; not physical validation."
    )
    return payload


def hil_schema() -> dict[str, Any]:
    return {
        "config": HILConfig.model_json_schema(),
        "command": HILCommand.model_json_schema(),
        "telemetry": HILTelemetry.model_json_schema(),
        "result": HILRunResult.model_json_schema(),
        "physical_validation": False,
        "authorized_external": {
            "requires": ["authorization_ref", "exchange_fn"],
            "entrypoint": "physical_agent.hardware.hil.open_authorized_hil_adapter",
        },
    }


__all__ = [
    "AuthorizedExternalHILAdapter",
    "HILAdapter",
    "HILCommand",
    "HILConfig",
    "HILRunResult",
    "HILTelemetry",
    "MuJoCoHILAdapter",
    "ReplayHILAdapter",
    "hil_schema",
    "open_authorized_hil_adapter",
    "run_hil_session",
]
