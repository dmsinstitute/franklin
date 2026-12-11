"""Hosted shared-gate fallback behaviour."""

from __future__ import annotations

import os
from unittest.mock import patch

from physical_agent.hardware import app as studio_app


class _FakeHandler(studio_app._Handler):
    """Minimal stand-in: skip BaseHTTPRequestHandler.__init__."""

    def __init__(self, headers: dict[str, str], path: str = "/") -> None:
        self.headers = headers
        self.path = path
        self._gate_cookie = None
        self._extra_cookies = None
        self._auth_user = None


def test_empty_secret_allows_all() -> None:
    with patch.dict(
        os.environ,
        {
            "FRANKLIN_HOSTED_SHARED_SECRET": "",
            "GOOGLE_CLIENT_ID": "",
            "GOOGLE_CLIENT_SECRET": "",
        },
        clear=False,
    ):
        assert _FakeHandler({})._gate_authorized() is True
        assert _FakeHandler({})._google_auth_ok() is True


def test_auth_open_skips_google_and_invite_gates() -> None:
    with patch.dict(
        os.environ,
        {
            "GOOGLE_CLIENT_ID": "cid.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "csec",
            "FRANKLIN_INVITE_CODE": "beta-secret",
            "FRANKLIN_AUTH_OPEN": "1",
            "FRANKLIN_HOSTED_SHARED_SECRET": "",
        },
        clear=False,
    ):
        handler = _FakeHandler({})
        assert handler._google_auth_ok() is True
        assert handler._invite_ok() is True
        assert handler._require_studio_access(html=False) is True


def test_shared_secret_cookie_and_query() -> None:
    with patch.dict(
        os.environ,
        {
            "FRANKLIN_HOSTED_SHARED_SECRET": "tok-test",
            "GOOGLE_CLIENT_ID": "",
            "GOOGLE_CLIENT_SECRET": "",
            "FRANKLIN_SHARED_GATE_FALLBACK": "",
        },
        clear=False,
    ):
        denied = _FakeHandler({})
        assert denied._gate_authorized() is False
        cookie = _FakeHandler({"Cookie": "franklin_gate=tok-test"})
        assert cookie._gate_authorized() is True
        gated = _FakeHandler({}, path="/?gate=tok-test")
        assert gated._gate_authorized() is True
        assert gated._gate_cookie is not None
