"""Install PhysIDE updates over HTTPS without replacing the workspace."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
from urllib.request import build_opener, HTTPRedirectHandler, Request

CHANNEL = "https://physide.org/static/studio-updates"
MAX_FILE_BYTES = 12_000_000
ROOT = Path(__file__).resolve().parent
STATE = ROOT / ".studio-updates"
REVISION = STATE / "revision"
TRANSACTION = STATE / "transaction"


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch(path: str, limit: int) -> bytes:
    request = Request(f"{CHANNEL}/{path}", headers={
        "User-Agent": "PhysIDE-Studio-Updater/1.0",
        "Cache-Control": "no-cache",
    })
    with build_opener(NoRedirects()).open(request, timeout=12) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError("Update exceeds the download limit.")
    return data


def managed_path(raw: str) -> Path:
    if not isinstance(raw, str) or not re.fullmatch(r"[A-Za-z0-9_.\-/]+", raw):
        raise ValueError("Invalid managed path.")
    path = PurePosixPath(raw)
    if path.is_absolute() or any(part.startswith(".") for part in path.parts) or raw != path.as_posix():
        raise ValueError("Invalid managed path.")
    code = path.parts[:2] == ("src", "physical_agent")
    catalogue = path.parts[:2] == ("components", "catalogue") and path.suffix == ".json"
    launcher = raw in {"claude-gui.py", "start-local.sh", "README.md", "DESIGN-PROMPT.txt"}
    if not (code or catalogue or launcher):
        raise ValueError("Update would write outside the Studio application.")
    destination = ROOT / path
    if destination.resolve() != destination:
        raise ValueError("A managed file or directory is a symbolic link.")
    return Path(path)


def manifest() -> tuple[int, dict[Path, str]]:
    result = json.loads(fetch("manifest.json", 512_000))
    if result.get("schema") != 1 or type(result.get("revision")) is not int or result["revision"] < 1:
        raise ValueError("Unsupported update manifest.")
    files = result["files"]
    if not isinstance(files, dict) or not files or len(files) > 2500:
        raise ValueError("Invalid update file list.")
    validated = {}
    for name, checksum in files.items():
        if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
            raise ValueError("Invalid update checksum.")
        validated[managed_path(name)] = checksum
    return result["revision"], validated


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def current_revision() -> int:
    return int(REVISION.read_text()) if REVISION.is_file() else 0


def atomic_write(target: Path, data: bytes, mode: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), mode)
            stream.close()
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)


@contextmanager
def exclusive():
    STATE.mkdir(mode=0o700, exist_ok=True)
    with (STATE / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def check() -> dict[str, int | bool]:
    revision, _ = manifest()
    installed = current_revision()
    return {"available": revision > installed, "installed": installed, "revision": revision}


def restore(backup: Path) -> None:
    changes = json.loads((backup / "changes.json").read_text())
    for name, mode in changes["files"].items():
        relative = managed_path(name)
        target = ROOT / relative
        if mode is None:
            target.unlink(missing_ok=True)
        else:
            atomic_write(target, (backup / relative).read_bytes(), mode)
    atomic_write(REVISION, str(changes["revision"]).encode(), 0o600)


def apply() -> dict[str, int | bool]:
    with exclusive():
        if TRANSACTION.is_file():
            incomplete = int(TRANSACTION.read_text())
            if current_revision() != incomplete:
                restore(STATE / f"backup-{incomplete}")
            TRANSACTION.unlink()
        installed = current_revision()
        revision, files = manifest()
        if revision <= installed:
            return {"updated": False, "revision": installed, "files": 0}
        with tempfile.TemporaryDirectory(dir=STATE) as directory:
            staging = Path(directory)
            backup = staging / "backup"
            backup.mkdir()
            changes = {}
            pending = staging / "pending"
            for path, checksum in files.items():
                target = ROOT / path
                original = target.read_bytes() if target.is_file() else None
                if original is not None and digest(original) == checksum:
                    continue
                content = fetch(f"files/{checksum}.bin", MAX_FILE_BYTES)
                if digest(content) != checksum:
                    raise ValueError(f"Update checksum mismatch for {path}.")
                if path.suffix == ".py":
                    compile(content, str(path), "exec")
                atomic_write(pending / path, content, 0o600)
                mode = target.stat().st_mode & 0o777 if original is not None else None
                changes[str(path)] = mode
                if original is not None:
                    atomic_write(backup / path, original, 0o600)
            atomic_write(backup / "changes.json", json.dumps({
                "revision": installed, "files": changes,
            }).encode(), 0o600)
            recovery = STATE / f"backup-{revision}"
            if recovery.exists():
                shutil.rmtree(recovery)
            os.replace(backup, recovery)
            atomic_write(TRANSACTION, str(revision).encode(), 0o600)
            try:
                for name, mode in changes.items():
                    path = Path(name)
                    atomic_write(ROOT / path, (pending / path).read_bytes(), mode or 0o644)
                atomic_write(REVISION, str(revision).encode(), 0o600)
            except BaseException:
                restore(recovery)
                TRANSACTION.unlink()
                raise
            TRANSACTION.unlink()
        return {"updated": True, "revision": revision, "files": len(changes)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("check", "apply", "rollback"))
    action = parser.parse_args().action
    try:
        if action == "rollback":
            with exclusive():
                backup = STATE / f"backup-{current_revision()}"
                if not backup.is_dir():
                    raise ValueError("No backup is available for this revision.")
                restore(backup)
            result = {"revision": current_revision()}
        else:
            result = check() if action == "check" else apply()
        print(json.dumps({"ok": True, **result}))
    except (OSError, ValueError, KeyError, TypeError, SyntaxError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
