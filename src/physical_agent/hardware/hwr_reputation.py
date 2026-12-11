"""Optional reputation points for signed-in downloads of published HWR releases."""

from __future__ import annotations

from contextlib import closing
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import sqlite3

from .public_hosts import PHYSIDE_HOSTS, request_hostname
from .studio_auth import load_google_oauth_config, verify_auth_cookie

_REPUTATION_ROOT = Path(os.environ.get("FRANKLIN_HWR_REPUTATION_DIR") or Path.home() / ".local/state/franklin/hwr-reputation")
_PAGE = "/designs/reputation"
_DOWNLOAD = "/designs/download/"
_ARCHIVE = re.compile(r"([0-9a-f]{64})\.fdev\.zip")
_ARCHIVE_LINK = re.compile(
    rb'href="/static/designs/([0-9a-f]{64}\.fdev\.zip)"'
)
_LOG = logging.getLogger(__name__)


def enabled() -> bool:
    """The hosted operator must explicitly opt in before the feature records data."""
    return os.environ.get("FRANKLIN_HWR_REPUTATION", "").strip() == "1"


def _account(email: str) -> str:
    return sha256(email.strip().casefold().encode()).hexdigest()


def _email(handler) -> str:
    config = load_google_oauth_config()
    user = verify_auth_cookie(config, handler.headers.get("Cookie")) if config else None
    return str((user or {}).get("email") or "").strip()


def _owner(digest: str) -> str:
    """A private, operator-maintained map of released digests to verified owners."""
    path = _REPUTATION_ROOT / "owners.json"
    if not path.is_file():
        return ""
    owners = json.loads(path.read_text(encoding="utf-8"))
    value = owners.get(digest) if isinstance(owners, dict) else None
    return value.strip() if isinstance(value, str) and "@" in value else ""


def _connect() -> sqlite3.Connection:
    _REPUTATION_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(_REPUTATION_ROOT / "downloads.sqlite3")
    db.execute("""
        CREATE TABLE IF NOT EXISTS downloads (
            release TEXT NOT NULL,
            downloader TEXT NOT NULL,
            owner TEXT NOT NULL,
            PRIMARY KEY (release, downloader)
        )
    """)
    return db


def record_download(digest: str, email: str) -> None:
    if not enabled() or not email:
        return
    owner = _owner(digest)
    if not owner or _account(owner) == _account(email):
        return
    with closing(_connect()) as db, db:
        db.execute(
            "INSERT INTO downloads (release, downloader, owner) VALUES (?, ?, ?) "
            "ON CONFLICT(release, downloader) DO NOTHING",
            (digest, _account(email), _account(owner)),
        )


def _points(email: str) -> int:
    with closing(_connect()) as db:
        return int(db.execute(
            "SELECT count(*) FROM downloads WHERE owner = ?", (_account(email),)
        ).fetchone()[0])


def decorate(payload: bytes, host: str | None, kind: str, route: str) -> bytes:
    if not enabled() or request_hostname(host) not in PHYSIDE_HOSTS or kind != "text/html":
        return payload
    if route == "/designs":
        payload = payload.replace(
            b"</nav>", b'<a href="/designs/reputation">My reputation</a></nav>', 1
        )
    if route.startswith("/package/"):
        payload = _ARCHIVE_LINK.sub(rb'href="/designs/download/\1"', payload)
    return payload


def handle(handler, route: str, static_root: Path) -> bool:
    if request_hostname(handler.headers.get("Host")) not in PHYSIDE_HOSTS:
        return False
    if route != _PAGE and not route.startswith(_DOWNLOAD):
        return False
    if not enabled():
        handler._send(b"Not found", "text/plain", 404)
        return True

    email = _email(handler)
    if route == _PAGE:
        if not email:
            handler._login_page()
            return True
        try:
            points = _points(email)
        except (OSError, sqlite3.Error):
            handler._send(b"Reputation is temporarily unavailable", "text/plain", 503)
            return True
        page = (
            '<!doctype html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<title>My reputation · PhysIDE</title></head><body><main>'
            '<nav><a href="/designs">Hardware Repository</a></nav>'
            '<h1>My reputation</h1>'
            f'<p>{points} {"point" if points == 1 else "points"}</p>'
            '<p>Earn one point when a signed-in account downloads a published '
            'release of your design for the first time.</p></main></body></html>'
        )
        handler._send(page.encode())
        return True

    filename = route.removeprefix(_DOWNLOAD)
    release = _ARCHIVE.fullmatch(filename)
    if not release:
        handler._send(b"Not found", "text/plain", 404)
        return True
    archive = static_root / "designs" / filename
    if not archive.is_file():
        handler._send(b"Not found", "text/plain", 404)
        return True
    data = archive.read_bytes()
    if sha256(data).hexdigest() != release[1]:
        handler._send(b"Download unavailable", "text/plain", 503)
        return True
    if handler.headers.get("Sec-Fetch-Site") != "cross-site":
        try:
            record_download(release[1], email)
        except (OSError, ValueError, sqlite3.Error):
            _LOG.warning("Unable to record an HWR reputation point for release %s", release[1])
    handler._send_binary(data, "application/zip", filename=filename)
    return True
