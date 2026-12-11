"""Browser session isolation for Design Studio.

Maps cookie ``franklin_sid`` → per-browser ``EditSession`` + ``DesignSession`` +
pending proposal + allowlisted workspace. Hosted multi-user prerequisite;
local ``design-studio`` uses the same path.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from http.cookies import SimpleCookie
from pathlib import Path
from typing import Any, Callable

from .design_session import DesignSession
from .editor import EditSession

COOKIE_NAME = "franklin_sid"


@dataclass
class BrowserStudioSession:
    """One browser-bound Studio workspace."""

    session_id: str
    editor: EditSession
    design: DesignSession
    workspace: Path
    pending_proposal: Any = None
    last_fab_report: dict[str, Any] | None = None
    #: Live AI Propose / Build / Apply progress (pollable while a request runs).
    ai_progress: dict[str, Any] | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)


SeedFactory = Callable[[Path], EditSession]


def _default_seed(_workspace: Path) -> EditSession:
    return EditSession()


class StudioSessionRegistry:
    """Thread-safe store of browser Studio sessions under a root workspace."""

    def __init__(
        self,
        root: Path | str,
        *,
        seed_factory: SeedFactory | None = None,
        demo_path: Path | None = None,
        sample: str | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.seed_factory = seed_factory or _default_seed
        self.demo_path = demo_path
        self.sample = sample
        self._sessions: dict[str, BrowserStudioSession] = {}
        self._lock = threading.Lock()

    def _session_workspace(self, session_id: str) -> Path:
        path = self.root / ".studio" / session_id
        path.mkdir(parents=True, exist_ok=True)
        (path / "artifacts").mkdir(exist_ok=True)
        (path / "designs").mkdir(exist_ok=True)
        return path

    def _new_editor(self, workspace: Path) -> EditSession:
        return self.seed_factory(workspace)

    def create(self, session_id: str | None = None) -> BrowserStudioSession:
        sid = session_id or uuid.uuid4().hex
        workspace = self._session_workspace(sid)
        editor = self._new_editor(workspace)
        design = DesignSession(
            session_id=f"studio-{sid[:12]}",
            workspace=workspace,
            editor=editor,
            sample=self.sample,
            source_path=None if self.demo_path is None else str(self.demo_path),
        )
        bound = BrowserStudioSession(
            session_id=sid,
            editor=editor,
            design=design,
            workspace=workspace,
        )
        with self._lock:
            self._sessions[sid] = bound
        return bound

    def get(self, session_id: str) -> BrowserStudioSession | None:
        with self._lock:
            return self._sessions.get(session_id)

    def get_or_create(self, session_id: str | None) -> tuple[BrowserStudioSession, bool]:
        """Return ``(session, created)``. Invalid ids mint a new session."""

        if session_id:
            existing = self.get(session_id)
            if existing is not None:
                return existing, False
        return self.create(), True

    def parse_cookie(self, cookie_header: str | None) -> str | None:
        if not cookie_header:
            return None
        jar = SimpleCookie()
        try:
            jar.load(cookie_header)
        except (TypeError, ValueError):
            return None
        morsel = jar.get(COOKIE_NAME)
        if morsel is None:
            return None
        value = (morsel.value or "").strip()
        if not value or len(value) > 64 or "/" in value or ".." in value:
            return None
        return value

    def set_cookie_header(self, session_id: str, *, secure: bool = False) -> str:
        parts = [
            f"{COOKIE_NAME}={session_id}",
            "Path=/",
            "HttpOnly",
            "SameSite=Lax",
        ]
        if secure:
            parts.append("Secure")
        return "; ".join(parts)


__all__ = [
    "COOKIE_NAME",
    "BrowserStudioSession",
    "StudioSessionRegistry",
]
