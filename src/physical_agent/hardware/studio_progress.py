"""Honest staged progress for Design Studio AI mode.

Records real lifecycle stages (LLM call, dry-run, fab loop, staging) with
timestamps. Never invents evidence or sets ``physical_validation``.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable


ProgressHook = Callable[[dict[str, Any]], None]


class ProgressTrail:
    """Thread-safe list of stages for one AI operation."""

    def __init__(self, operation: str, *, on_update: ProgressHook | None = None) -> None:
        self.operation = str(operation)
        self.on_update = on_update
        self._lock = threading.Lock()
        self._t0 = time.monotonic()
        self._status = "running"
        self._current: str | None = None
        self._stages: list[dict[str, Any]] = []
        self._error: str | None = None

    def _elapsed_ms(self) -> int:
        return int(round((time.monotonic() - self._t0) * 1000.0))

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema": "franklin.studio_ai_progress.v1",
                "operation": self.operation,
                "status": self._status,
                "current": self._current,
                "elapsed_ms": self._elapsed_ms(),
                "stages": [dict(row) for row in self._stages],
                "error": self._error,
                "physical_validation": False,
            }

    def _publish(self) -> None:
        payload = self.as_dict()
        if self.on_update is not None:
            self.on_update(payload)

    def begin(self, stage_id: str, label: str, *, detail: str | None = None) -> None:
        """Mark ``stage_id`` as the current running stage."""

        with self._lock:
            now = self._elapsed_ms()
            for row in self._stages:
                if row["id"] == stage_id:
                    row["status"] = "running"
                    row["label"] = label
                    row["t_ms"] = now
                    if detail:
                        row["detail"] = detail
                    break
            else:
                row = {
                    "id": stage_id,
                    "label": label,
                    "status": "running",
                    "t_ms": now,
                }
                if detail:
                    row["detail"] = detail
                self._stages.append(row)
            self._current = stage_id
            self._status = "running"
        self._publish()

    def complete(
        self, stage_id: str, *, detail: str | None = None, label: str | None = None
    ) -> None:
        """Mark a stage done (creates it if never begun)."""

        with self._lock:
            now = self._elapsed_ms()
            for row in self._stages:
                if row["id"] == stage_id:
                    row["status"] = "done"
                    row["t_ms"] = now
                    if label:
                        row["label"] = label
                    if detail:
                        row["detail"] = detail
                    break
            else:
                row = {
                    "id": stage_id,
                    "label": label or stage_id,
                    "status": "done",
                    "t_ms": now,
                }
                if detail:
                    row["detail"] = detail
                self._stages.append(row)
            if self._current == stage_id:
                self._current = None
        self._publish()

    def skip(self, stage_id: str, label: str, *, detail: str | None = None) -> None:
        """Record a stage that was intentionally not run."""

        with self._lock:
            now = self._elapsed_ms()
            row = {
                "id": stage_id,
                "label": label,
                "status": "skipped",
                "t_ms": now,
            }
            if detail:
                row["detail"] = detail
            self._stages.append(row)
        self._publish()

    def fail(self, stage_id: str, *, detail: str, label: str | None = None) -> None:
        with self._lock:
            now = self._elapsed_ms()
            for row in self._stages:
                if row["id"] == stage_id:
                    row["status"] = "error"
                    row["t_ms"] = now
                    row["detail"] = detail
                    if label:
                        row["label"] = label
                    break
            else:
                self._stages.append(
                    {
                        "id": stage_id,
                        "label": label or stage_id,
                        "status": "error",
                        "t_ms": now,
                        "detail": detail,
                    }
                )
            self._current = stage_id
            self._status = "error"
            self._error = detail
        self._publish()

    def finish(self, *, ok: bool = True, detail: str | None = None) -> dict[str, Any]:
        with self._lock:
            self._status = "done" if ok else "error"
            if detail and not ok:
                self._error = detail
            self._current = None
        payload = self.as_dict()
        if self.on_update is not None:
            self.on_update(payload)
        return payload


def idle_progress() -> dict[str, Any]:
    return {
        "schema": "franklin.studio_ai_progress.v1",
        "operation": None,
        "status": "idle",
        "current": None,
        "elapsed_ms": 0,
        "stages": [],
        "error": None,
        "physical_validation": False,
    }


__all__ = ["ProgressTrail", "ProgressHook", "idle_progress"]
