"""In-app Google OAuth helpers for hosted Studio."""

from __future__ import annotations

import os
from unittest.mock import patch

from physical_agent.hardware import studio_auth as auth


def test_local_without_google_is_open() -> None:
    with patch.dict(
        os.environ,
        {
            "GOOGLE_CLIENT_ID": "",
            "GOOGLE_CLIENT_SECRET": "",
            "FRANKLIN_HOSTED_SHARED_SECRET": "",
            "FRANKLIN_INVITE_CODE": "",
        },
        clear=False,
    ):
        assert auth.google_oauth_configured() is False
        assert auth.shared_gate_enabled() is False
        assert auth.load_google_oauth_config() is None
        assert auth.invite_code_required() is False


def test_shared_gate_off_when_google_configured() -> None:
    with patch.dict(
        os.environ,
        {
            "GOOGLE_CLIENT_ID": "cid.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "csec",
            "FRANKLIN_HOSTED_SHARED_SECRET": "legacy-token",
            "FRANKLIN_SHARED_GATE_FALLBACK": "",
        },
        clear=False,
    ):
        assert auth.google_oauth_configured() is True
        assert auth.shared_gate_enabled() is False


def test_auth_cookie_roundtrip_and_allowlist() -> None:
    with patch.dict(
        os.environ,
        {
            "GOOGLE_CLIENT_ID": "cid.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "csec",
            "FRANKLIN_AUTH_ALLOWLIST": "owner@example.com",
            "FRANKLIN_AUTH_SECRET": "unit-test-secret",
            "FRANKLIN_INVITE_CODE": "",
        },
        clear=False,
    ):
        config = auth.load_google_oauth_config()
        assert config is not None
        cookie = auth.issue_auth_cookie(config, email="owner@example.com", name="Owner")
        token = cookie.split(";", 1)[0].split("=", 1)[1]
        user = auth.verify_auth_cookie(config, f"franklin_auth={token}")
        assert user is not None
        assert user["email"] == "owner@example.com"
        denied = auth.issue_auth_cookie(config, email="other@example.com")
        other_token = denied.split(";", 1)[0].split("=", 1)[1]
        assert auth.verify_auth_cookie(config, f"franklin_auth={other_token}") is None


def test_empty_allowlist_allows_any_google_email() -> None:
    with patch.dict(
        os.environ,
        {
            "GOOGLE_CLIENT_ID": "cid.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "csec",
            "FRANKLIN_AUTH_ALLOWLIST": "",
            "FRANKLIN_AUTH_SECRET": "unit-test-secret",
            "FRANKLIN_INVITE_CODE": "beta-secret",
        },
        clear=False,
    ):
        config = auth.load_google_oauth_config()
        assert config is not None
        assert config.allowlist == frozenset()
        assert auth.email_allowed(config, "anyone@gmail.com") is True
        assert auth.invite_code_required() is True
        assert config.invite_code == "beta-secret"


def test_invite_cookie_roundtrip_and_rotation() -> None:
    with patch.dict(
        os.environ,
        {
            "FRANKLIN_AUTH_SECRET": "unit-test-secret",
            "FRANKLIN_INVITE_CODE": "invite-one",
        },
        clear=False,
    ):
        assert auth.invite_code_matches("invite-one", "invite-one")
        assert not auth.invite_code_matches("wrong", "invite-one")
        assert not auth.invite_code_matches("", "invite-one")
        cookie = auth.issue_invite_cookie("invite-one")
        token = cookie.split(";", 1)[0].split("=", 1)[1]
        assert auth.verify_invite_cookie(f"franklin_invite={token}", "invite-one")
        # Rotating the invite invalidates prior cookies.
        assert not auth.verify_invite_cookie(f"franklin_invite={token}", "invite-two")
        assert auth.verify_invite_cookie(None, "") is True


def test_invite_unset_placeholder_is_off() -> None:
    with patch.dict(os.environ, {"FRANKLIN_INVITE_CODE": "unset"}, clear=False):
        assert auth.invite_code_required() is False
        assert auth.configured_invite_code() == ""


def test_auth_open_bypasses_google_and_invite() -> None:
    with patch.dict(
        os.environ,
        {
            "GOOGLE_CLIENT_ID": "cid.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "csec",
            "FRANKLIN_INVITE_CODE": "beta-secret",
            "FRANKLIN_AUTH_OPEN": "1",
        },
        clear=False,
    ):
        assert auth.google_oauth_configured() is True
        assert auth.configured_invite_code() == "beta-secret"
        assert auth.auth_open_enabled() is True
        assert auth.invite_code_required() is False


def test_auth_open_off_by_default_and_zero() -> None:
    with patch.dict(
        os.environ,
        {
            "FRANKLIN_AUTH_OPEN": "",
            "FRANKLIN_AUTH_DISABLED": "",
            "FRANKLIN_INVITE_CODE": "beta",
            "GOOGLE_CLIENT_ID": "cid.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "csec",
        },
        clear=False,
    ):
        assert auth.auth_open_enabled() is False
        assert auth.invite_code_required() is True
    with patch.dict(os.environ, {"FRANKLIN_AUTH_OPEN": "0"}, clear=False):
        assert auth.auth_open_enabled() is False
    with patch.dict(
        os.environ,
        {"FRANKLIN_AUTH_OPEN": "0", "FRANKLIN_AUTH_DISABLED": "1"},
        clear=False,
    ):
        assert auth.auth_open_enabled() is True


def test_begin_login_sets_state_cookie() -> None:
    with patch.dict(
        os.environ,
        {
            "GOOGLE_CLIENT_ID": "cid.apps.googleusercontent.com",
            "GOOGLE_CLIENT_SECRET": "csec",
            "GOOGLE_REDIRECT_URI": "https://physide.org/auth/google/callback",
            "FRANKLIN_INVITE_CODE": "",
        },
        clear=False,
    ):
        config = auth.load_google_oauth_config()
        assert config is not None
        url, state_cookie = auth.begin_login(config)
        assert "accounts.google.com" in url
        assert "client_id=cid.apps.googleusercontent.com" in url
        assert "redirect_uri=" in url
        assert state_cookie.startswith("franklin_oauth_state=")


def test_login_page_mentions_google() -> None:
    html = auth.login_page_html().decode("utf-8")
    assert "Sign in with Google" in html
    assert "/auth/google/login" in html


def test_invite_page_mentions_code() -> None:
    html = auth.invite_page_html(email="user@example.com").decode("utf-8")
    assert "Invite code" in html
    assert "/auth/invite" in html
    assert "user@example.com" in html
    assert "spam filter" in html
