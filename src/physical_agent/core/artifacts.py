"""Content-addressed artifacts and a tamper-evident local audit log."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import os
from pathlib import Path
import tempfile
from typing import Any

from physical_agent.core.io import write_json
from physical_agent.core.models import ArtifactRef
from physical_agent.core.primitives import content_hash, file_hash


class ArtifactStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _target(self, digest: str) -> Path:
        return self.root / "sha256" / digest[:2] / digest

    @staticmethod
    def _reject_symlink(path: Path) -> None:
        if path.is_symlink():
            raise RuntimeError(f"content-addressed path cannot be a symlink: {path}")

    def _verify_target(self, target: Path, digest: str, size_bytes: int) -> bool:
        if target.is_symlink() or not target.is_file():
            return False
        try:
            return target.stat().st_size == size_bytes and file_hash(target) == digest
        except OSError:
            return False

    def put_bytes(
        self,
        data: bytes,
        *,
        media_type: str = "application/octet-stream",
    ) -> ArtifactRef:
        digest = hashlib.sha256(data).hexdigest()
        target = self._target(digest)
        self._reject_symlink(self.root)
        target.parent.mkdir(parents=True, exist_ok=True)
        self._reject_symlink(self.root / "sha256")
        self._reject_symlink(target.parent)
        self._reject_symlink(target)
        if not target.exists():
            descriptor, temporary_name = tempfile.mkstemp(
                dir=target.parent,
                prefix=f".{digest}.tmp-",
            )
            temporary = Path(temporary_name)
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                temporary.chmod(0o444)
                try:
                    os.link(temporary, target)
                except FileExistsError:
                    pass
            finally:
                temporary.unlink(missing_ok=True)
        if not self._verify_target(target, digest, len(data)):
            raise RuntimeError(f"content-addressed artifact is corrupt: {target}")
        return ArtifactRef(
            path=target.as_posix(),
            sha256=digest,
            media_type=media_type,
            size_bytes=len(data),
        )

    def put_file(self, path: str | Path, *, media_type: str | None = None) -> ArtifactRef:
        source = Path(path)
        detected = mimetypes.guess_type(source.name)[0] or "application/octet-stream"
        return self.put_bytes(source.read_bytes(), media_type=media_type or detected)

    def verify(self, artifact: ArtifactRef) -> bool:
        """Verify that a reference names intact content in this store."""

        expected = self._target(artifact.sha256)
        if Path(artifact.path) != expected:
            return False
        return self._verify_target(expected, artifact.sha256, artifact.size_bytes)

    def read_bytes(self, artifact: ArtifactRef) -> bytes:
        """Read a referenced artifact only after verifying its hash and size."""

        if not self.verify(artifact):
            raise RuntimeError(f"artifact reference failed integrity verification: {artifact.path}")
        return self._target(artifact.sha256).read_bytes()

    def write_manifest(self, path: str | Path, artifacts: list[ArtifactRef], **metadata: Any) -> Path:
        reserved = {"artifacts", "schema_version"} & metadata.keys()
        if reserved:
            names = ", ".join(sorted(reserved))
            raise ValueError(f"manifest metadata cannot replace reserved fields: {names}")
        return write_json(
            path,
            {
                "schema_version": "1.0",
                "artifacts": [item.model_dump(mode="json") for item in artifacts],
                **metadata,
            },
        )


class AuditLog:
    """Append-only JSONL whose entries include the previous and current hashes."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    @staticmethod
    def _verify_text(text: str) -> tuple[bool, int, str | None]:
        if not text:
            return True, 0, None
        if not text.endswith("\n"):
            return False, 0, None
        lines = text.splitlines()
        if any(not line for line in lines):
            return False, 0, None
        previous: str | None = None
        for expected_sequence, line in enumerate(lines):
            try:
                def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
                    value: dict[str, Any] = {}
                    for key, item in pairs:
                        if key in value:
                            raise ValueError(f"duplicate audit-entry key: {key}")
                        value[key] = item
                    return value

                entry = json.loads(line, object_pairs_hook=unique_object)
            except (json.JSONDecodeError, TypeError, ValueError):
                return False, 0, None
            if not isinstance(entry, dict):
                return False, 0, None
            claimed = entry.get("entry_hash")
            if (
                entry.get("schema_version") != "1.0"
                or not isinstance(entry.get("event"), str)
                or not entry["event"]
                or not isinstance(entry.get("payload"), dict)
                or isinstance(entry.get("sequence"), bool)
                or entry.get("sequence") != expected_sequence
                or entry.get("previous_hash") != previous
                or not isinstance(claimed, str)
                or len(claimed) != 64
            ):
                return False, 0, None
            unsigned = dict(entry)
            unsigned.pop("entry_hash")
            try:
                actual = content_hash(unsigned)
            except (TypeError, ValueError):
                return False, 0, None
            if claimed != actual:
                return False, 0, None
            previous = claimed
        return True, len(lines), previous

    @staticmethod
    def _lock(handle: Any) -> None:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - non-POSIX fallback
            return
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)

    @staticmethod
    def _unlock(handle: Any) -> None:
        try:
            import fcntl
        except ImportError:  # pragma: no cover - non-POSIX fallback
            return
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def append(self, event: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(event, str) or not event.strip():
            raise ValueError("audit events require a non-empty name")
        if not isinstance(payload, dict):
            raise TypeError("audit payloads must be mappings")
        if self.path.is_symlink():
            raise RuntimeError(f"audit log cannot be a symlink: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = os.O_APPEND | os.O_CREAT | os.O_RDWR
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(self.path, flags, 0o600)
        with os.fdopen(descriptor, "r+", encoding="utf-8") as handle:
            self._lock(handle)
            try:
                handle.seek(0)
                valid, sequence, previous = self._verify_text(handle.read())
                if not valid:
                    raise RuntimeError("refusing to append to a corrupt audit log")
                unsigned = {
                    "schema_version": "1.0",
                    "sequence": sequence,
                    "event": event.strip(),
                    "payload": payload,
                    "previous_hash": previous,
                }
                entry = {**unsigned, "entry_hash": content_hash(unsigned)}
                handle.write(json.dumps(entry, sort_keys=True, ensure_ascii=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                return entry
            finally:
                self._unlock(handle)

    def count(self) -> int:
        if self.path.is_symlink():
            raise RuntimeError(f"audit log cannot be a symlink: {self.path}")
        if not self.path.exists():
            return 0
        try:
            valid, count, _ = self._verify_text(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError):
            valid, count = False, 0
        if not valid:
            raise RuntimeError("audit log failed integrity verification")
        return count

    def verify(self) -> bool:
        if self.path.is_symlink():
            return False
        if not self.path.exists():
            return True
        try:
            valid, _, _ = self._verify_text(self.path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError):
            return False
        return valid
