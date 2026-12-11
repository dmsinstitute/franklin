"""Persist replayable sessions to disk.

Every attempt is written out in full, so a session directory alone is enough to
re-derive what happened: the scene parameters, the compiled MJCF hash, the plan,
every measured observation, and the judged outcome.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .session import TaskSession


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return path


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_session(session: TaskSession, output_dir: str | Path) -> dict[str, Any]:
    """Write a session and its traces; return a manifest of what was written."""

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {}
    for attempt in session.attempts:
        relative = f"attempt-{attempt.attempt}/trace.json"
        path = _write_json(root / relative, attempt.trace.as_dict())
        files[relative] = _file_sha256(path)

    summary_path = _write_json(root / "session.json", session.summary())
    files["session.json"] = _file_sha256(summary_path)

    manifest = {
        "schema_version": "1.0",
        "session_id": session.session_id,
        "objective_id": session.objective_id,
        "seed": session.seed,
        "status": session.status,
        "revision_count": session.revision_count,
        "backend": session.attempts[0].trace.backend if session.attempts else None,
        "files": files,
        "human_review_status": "required",
    }
    _write_json(root / "manifest.json", manifest)
    return manifest


__all__ = ["write_session"]
