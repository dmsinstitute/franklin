"""In-app Google OAuth for hosted Design Studio.

Cloudflare Access is rejected for PhysIDE MVP. Hosted ``physide.org`` uses
this module when ``GOOGLE_CLIENT_ID`` + ``GOOGLE_CLIENT_SECRET`` are set.
Optional ``FRANKLIN_INVITE_CODE`` adds a shared beta invite after Google.
Optional ``FRANKLIN_AUTH_ALLOWLIST`` restricts emails when non-empty; empty
allowlist + invite = any Google user who knows the invite.
Local ``make design-studio`` leaves those unset and skips auth entirely.

Temporary open access: set ``FRANKLIN_AUTH_OPEN=1`` (hosted deployments) to skip Google and invite for Studio UI and
``/api/*``. Opt-in only; unset or ``0`` restores the normal gates. Google
and invite code paths stay installed — they are only bypassed while open.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from http.cookies import SimpleCookie
from typing import Any

AUTH_COOKIE = "franklin_auth"
STATE_COOKIE = "franklin_oauth_state"
INVITE_COOKIE = "franklin_invite"
SESSION_TTL_S = 60 * 60 * 24 * 7  # 7 days
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"


@dataclass(frozen=True)
class GoogleOAuthConfig:
    client_id: str
    client_secret: str
    redirect_uri: str
    allowlist: frozenset[str]
    #: When set, Google identity alone is not enough — user must enter this
    #: shared beta invite once; proof is stored in ``INVITE_COOKIE``.
    invite_code: str


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def google_oauth_configured() -> bool:
    """True when hosted Google sign-in is enabled."""

    client_id = _env("GOOGLE_CLIENT_ID")
    client_secret = _env("GOOGLE_CLIENT_SECRET")
    if not client_id or not client_secret:
        return False
    if client_id.lower() == "unset" or client_secret.lower() == "unset":
        return False
    return True


def _truthy_env(name: str) -> bool:
    value = _env(name).lower()
    return value in {"1", "true", "yes", "on"}


def auth_open_enabled() -> bool:
    """True when Studio skips Google OAuth and invite (temporary open MVP).

    Opt-in via ``FRANKLIN_AUTH_OPEN=1`` (preferred) or
    ``FRANKLIN_AUTH_DISABLED=1``. Unset / ``0`` / ``false`` keeps normal
    hosted gates. Local studio is already open when Google is unset.
    """

    if _truthy_env("FRANKLIN_AUTH_OPEN"):
        return True
    if _truthy_env("FRANKLIN_AUTH_DISABLED"):
        return True
    return False


def shared_gate_enabled() -> bool:
    """Legacy ``?gate=`` only when explicitly kept as fallback.

    Default: off when Google OAuth is configured. Set
    ``FRANKLIN_SHARED_GATE_FALLBACK=1`` to keep the shared secret alongside
    Google, or leave Google unset and set ``FRANKLIN_HOSTED_SHARED_SECRET``.
    """

    secret = _env("FRANKLIN_HOSTED_SHARED_SECRET")
    if not secret or secret.lower() == "unset":
        return False
    if google_oauth_configured():
        return _env("FRANKLIN_SHARED_GATE_FALLBACK") == "1"
    return True


def configured_invite_code() -> str:
    """Return the shared beta invite when set; empty means no invite gate.

    Local ``make design-studio`` leaves ``FRANKLIN_INVITE_CODE`` unset.
    Hosted deployments may configure an invite code. Placeholder
    ``unset`` is treated as off.
    """

    raw = _env("FRANKLIN_INVITE_CODE")
    if not raw or raw.lower() == "unset":
        return ""
    return raw


def invite_code_required() -> bool:
    """True when hosted beta requires the shared invite after Google sign-in.

    Open-auth mode (``FRANKLIN_AUTH_OPEN``) bypasses the invite gate without
    clearing the configured code, so turning the flag off restores it.
    """

    if auth_open_enabled():
        return False
    return bool(configured_invite_code())


def load_google_oauth_config() -> GoogleOAuthConfig | None:
    if not google_oauth_configured():
        return None
    redirect = _env("GOOGLE_REDIRECT_URI") or "https://physide.org/auth/google/callback"
    raw_allow = _env("FRANKLIN_AUTH_ALLOWLIST")
    allowlist = frozenset(
        part.strip().lower()
        for part in raw_allow.split(",")
        if part.strip()
    )
    return GoogleOAuthConfig(
        client_id=_env("GOOGLE_CLIENT_ID"),
        client_secret=_env("GOOGLE_CLIENT_SECRET"),
        redirect_uri=redirect,
        allowlist=allowlist,
        invite_code=configured_invite_code(),
    )


def _signing_key(config: GoogleOAuthConfig) -> bytes:
    material = _env("FRANKLIN_AUTH_SECRET") or config.client_secret
    return hashlib.sha256(f"physide-auth:{material}".encode()).digest()


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64url_decode(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + pad)


def issue_auth_cookie(config: GoogleOAuthConfig, *, email: str, name: str = "") -> str:
    payload = {
        "email": email.lower().strip(),
        "name": name.strip(),
        "exp": int(time.time()) + SESSION_TTL_S,
    }
    body = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode())
    sig = _b64url_encode(
        hmac.new(_signing_key(config), body.encode(), hashlib.sha256).digest()
    )
    token = f"{body}.{sig}"
    return (
        f"{AUTH_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; Secure; "
        f"Max-Age={SESSION_TTL_S}"
    )


def clear_auth_cookie() -> str:
    return f"{AUTH_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Secure; Max-Age=0"


def parse_cookie_value(cookie_header: str | None, name: str) -> str | None:
    if not cookie_header:
        return None
    jar = SimpleCookie()
    try:
        jar.load(cookie_header)
    except (TypeError, ValueError):
        return None
    morsel = jar.get(name)
    if morsel is None:
        return None
    value = (morsel.value or "").strip()
    return value or None


def verify_auth_cookie(
    config: GoogleOAuthConfig, cookie_header: str | None
) -> dict[str, Any] | None:
    token = parse_cookie_value(cookie_header, AUTH_COOKIE)
    if not token or "." not in token:
        return None
    body, _, sig = token.partition(".")
    expected = _b64url_encode(
        hmac.new(_signing_key(config), body.encode(), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        payload = json.loads(_b64url_decode(body))
    except (ValueError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    exp = int(payload.get("exp") or 0)
    if exp < int(time.time()):
        return None
    email = str(payload.get("email") or "").strip().lower()
    if not email or "@" not in email:
        return None
    if config.allowlist and email not in config.allowlist:
        return None
    return {"email": email, "name": str(payload.get("name") or "")}


def email_allowed(config: GoogleOAuthConfig, email: str) -> bool:
    """Empty allowlist = any verified Google email (invite may still apply)."""

    normalized = email.strip().lower()
    if not normalized:
        return False
    if not config.allowlist:
        return True
    return normalized in config.allowlist


def _invite_signing_key(invite_code: str) -> bytes:
    material = _env("FRANKLIN_AUTH_SECRET") or invite_code
    return hashlib.sha256(f"physide-invite:{invite_code}:{material}".encode()).digest()


def issue_invite_cookie(invite_code: str) -> str:
    """Mark this browser as having entered the shared beta invite once."""

    payload = {"v": 1, "ok": 1, "exp": int(time.time()) + SESSION_TTL_S}
    body = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode())
    sig = _b64url_encode(
        hmac.new(_invite_signing_key(invite_code), body.encode(), hashlib.sha256).digest()
    )
    token = f"{body}.{sig}"
    return (
        f"{INVITE_COOKIE}={token}; Path=/; HttpOnly; SameSite=Lax; Secure; "
        f"Max-Age={SESSION_TTL_S}"
    )


def clear_invite_cookie() -> str:
    return f"{INVITE_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Secure; Max-Age=0"


def verify_invite_cookie(cookie_header: str | None, invite_code: str) -> bool:
    if not invite_code:
        return True
    token = parse_cookie_value(cookie_header, INVITE_COOKIE)
    if not token or "." not in token:
        return False
    body, _, sig = token.partition(".")
    expected = _b64url_encode(
        hmac.new(_invite_signing_key(invite_code), body.encode(), hashlib.sha256).digest()
    )
    if not hmac.compare_digest(sig, expected):
        return False
    try:
        payload = json.loads(_b64url_decode(body))
    except (ValueError, json.JSONDecodeError):
        return False
    if not isinstance(payload, dict) or int(payload.get("ok") or 0) != 1:
        return False
    exp = int(payload.get("exp") or 0)
    return exp >= int(time.time())


def invite_code_matches(submitted: str, expected: str) -> bool:
    left = submitted.strip().encode()
    right = expected.strip().encode()
    if not left or not right:
        return False
    # Hash first so compare_digest never raises on unequal lengths.
    return hmac.compare_digest(hashlib.sha256(left).digest(), hashlib.sha256(right).digest())


def begin_login(config: GoogleOAuthConfig) -> tuple[str, str]:
    """Return ``(redirect_url, set_cookie_header)`` for the OAuth start."""

    state = secrets.token_urlsafe(24)
    params = {
        "client_id": config.client_id,
        "redirect_uri": config.redirect_uri,
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "access_type": "online",
        "prompt": "select_account",
    }
    url = f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"
    cookie = (
        f"{STATE_COOKIE}={state}; Path=/; HttpOnly; SameSite=Lax; Secure; Max-Age=600"
    )
    return url, cookie


def clear_state_cookie() -> str:
    return f"{STATE_COOKIE}=; Path=/; HttpOnly; SameSite=Lax; Secure; Max-Age=0"


def _http_json(method: str, url: str, data: dict[str, str] | None = None) -> dict[str, Any]:
    body = None if data is None else urllib.parse.urlencode(data).encode()
    request = urllib.request.Request(
        url,
        data=body,
        method=method,
        headers={"Accept": "application/json", "User-Agent": "PhysIDE-Studio/1.0"},
    )
    if body is not None:
        request.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Google OAuth HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Google OAuth network error: {exc}") from exc
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise RuntimeError("Google OAuth returned a non-object payload")
    return payload


def finish_login(
    config: GoogleOAuthConfig,
    *,
    code: str,
    state: str,
    cookie_header: str | None,
) -> tuple[dict[str, Any], str]:
    """Exchange ``code`` for identity. Returns ``(user, auth_set_cookie)``."""

    expected = parse_cookie_value(cookie_header, STATE_COOKIE)
    if not expected or not state or not hmac.compare_digest(expected, state):
        raise RuntimeError("OAuth state mismatch")
    token_payload = _http_json(
        "POST",
        GOOGLE_TOKEN_URL,
        {
            "code": code,
            "client_id": config.client_id,
            "client_secret": config.client_secret,
            "redirect_uri": config.redirect_uri,
            "grant_type": "authorization_code",
        },
    )
    access_token = str(token_payload.get("access_token") or "").strip()
    if not access_token:
        raise RuntimeError("Google token response missing access_token")
    request = urllib.request.Request(
        GOOGLE_USERINFO_URL,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/json",
            "User-Agent": "PhysIDE-Studio/1.0",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            info = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Google userinfo HTTP {exc.code}: {detail}") from exc
    email = str(info.get("email") or "").strip().lower()
    if not email:
        raise RuntimeError("Google account has no email")
    if info.get("email_verified") is False:
        raise RuntimeError("Google email is not verified")
    if not email_allowed(config, email):
        raise RuntimeError(f"Email {email} is not on the PhysIDE allowlist")
    user = {"email": email, "name": str(info.get("name") or "")}
    return user, issue_auth_cookie(config, email=email, name=user["name"])


def login_page_html(
    *, error: str = "", product_name: str = "PhysIDE", include_neural_field: bool = True
) -> bytes:
    err = ""
    if error:
        safe = (
            error.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )
        err = f'<p class="err">{safe}</p>'
    safe_name = (
        product_name.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )
    lab_note = ""
    if include_neural_field and product_name == "PhysIDE":
        lab_note = (
            '<p class="note"><a href="/neural-field">Neural-field lab</a> '
            "is public (no sign-in).</p>"
        )
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sign in · {safe_name}</title>
<style>
@font-face {{
  font-family:"Syne"; font-weight:700; font-display:swap;
  src:url("/static/fonts/Syne-Bold.ttf") format("truetype");
}}
@font-face {{
  font-family:"IBM Plex Sans"; font-weight:400; font-display:swap;
  src:url("/static/fonts/IBMPlexSans-Regular.ttf") format("truetype");
}}
@font-face {{
  font-family:"IBM Plex Sans"; font-weight:600; font-display:swap;
  src:url("/static/fonts/IBMPlexSans-SemiBold.ttf") format("truetype");
}}
:root {{
  color-scheme:dark; --bg:#0c0f14; --line:#2c343f;
  --text:#eef0f5; --dim:#9aa4b4; --mute:#6e7788; --select:#3b82f6; --teal:#2a9d8f;
  --font:"IBM Plex Sans", system-ui, sans-serif;
  --font-brand:"Syne","IBM Plex Sans", system-ui, sans-serif;
}}
* {{ box-sizing:border-box; }}
body {{
  margin:0; min-height:100vh; font-family:var(--font); color:var(--text);
  display:grid; place-items:center; padding:2rem;
  background:
    radial-gradient(ellipse 80% 50% at 0% 0%, rgba(59,130,246,.18), transparent 55%),
    radial-gradient(ellipse 60% 40% at 100% 10%, rgba(42,157,143,.12), transparent 50%),
    var(--bg);
}}
main {{
  width:min(26rem,100%); background:rgba(14,18,24,.82);
  border:1px solid var(--line); border-radius:16px; padding:2rem 1.75rem 1.7rem;
  box-shadow:0 18px 44px rgba(0,0,0,.45); backdrop-filter:blur(16px);
  overflow:hidden; position:relative;
}}
main::before {{
  content:""; position:absolute; inset:0 auto auto 0; width:100%; height:3px;
  background:linear-gradient(90deg, var(--select), var(--teal));
}}
.mark {{
  display:flex; align-items:center; gap:.55rem; margin-bottom:.9rem;
  font:0.66rem var(--font); letter-spacing:.18em; text-transform:uppercase;
  color:var(--mute);
}}
.mark i {{
  display:block; width:.9rem; height:.9rem; border-radius:4px;
  background:linear-gradient(135deg, var(--select) 0 46%, var(--teal) 54% 100%);
}}
h1 {{ font-family:var(--font-brand); font-size:1.7rem; letter-spacing:-.03em;
  margin:0 0 .4rem; font-weight:700; }}
p {{ margin:0 0 1.1rem; color:var(--dim); line-height:1.5; }}
.err {{ color:#fecaca; background:#3a1c1c; border:1px solid #6d2f2f;
  padding:.65rem .8rem; border-radius:8px; }}
a.btn {{
  display:inline-flex; align-items:center; gap:.55rem; text-decoration:none;
  background:linear-gradient(180deg,#4a90f6,var(--select)); color:#fff;
  font-weight:600; padding:.75rem 1.05rem; border-radius:999px;
  box-shadow:0 1px 0 rgba(255,255,255,.18) inset, 0 8px 18px rgba(37,99,235,.22);
}}
a.btn:hover {{ filter:brightness(1.06); }}
.note {{ font-size:.82rem; margin-top:1.2rem; color:var(--mute); }}
.note a {{ color:#93c5fd; }}
</style></head>
<body><main>
  <div class="mark"><i></i> Limited public demo</div>
  <h1>{safe_name}</h1>
  <p>Sign in with Google to continue. This box is a capacity-capped demo.
    Real work runs as a local checkout.</p>
  {err}
  <a class="btn" href="/auth/google/login">Sign in with Google</a>
  <p class="note">After Google, a shared beta invite code may be required once
    per browser.</p>
  {lab_note}
</main></body></html>"""
    return body.encode("utf-8")


def invite_page_html(*, error: str = "", email: str = "") -> bytes:
    err = ""
    if error:
        safe = (
            error.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )
        err = f'<p class="err">{safe}</p>'
    who = ""
    if email:
        safe_email = (
            email.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
        )
        who = f'<p class="who">Signed in as <strong>{safe_email}</strong></p>'
    body = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Invite code · PhysIDE</title>
<style>
@font-face {{
  font-family:"Syne"; font-weight:700; font-display:swap;
  src:url("/static/fonts/Syne-Bold.ttf") format("truetype");
}}
@font-face {{
  font-family:"IBM Plex Sans"; font-weight:400; font-display:swap;
  src:url("/static/fonts/IBMPlexSans-Regular.ttf") format("truetype");
}}
@font-face {{
  font-family:"IBM Plex Sans"; font-weight:600; font-display:swap;
  src:url("/static/fonts/IBMPlexSans-SemiBold.ttf") format("truetype");
}}
:root {{
  color-scheme:dark; --bg:#0c0f14; --line:#2c343f; --text:#eef0f5;
  --dim:#9aa4b4; --mute:#6e7788; --select:#3b82f6; --teal:#2a9d8f;
  --font:"IBM Plex Sans", system-ui, sans-serif;
  --font-brand:"Syne","IBM Plex Sans", system-ui, sans-serif;
}}
* {{ box-sizing:border-box; }}
body {{
  margin:0; min-height:100vh; font-family:var(--font); color:var(--text);
  display:grid; place-items:center; padding:2rem;
  background:
    radial-gradient(ellipse 80% 50% at 0% 0%, rgba(59,130,246,.18), transparent 55%),
    radial-gradient(ellipse 60% 40% at 100% 10%, rgba(42,157,143,.12), transparent 50%),
    var(--bg);
}}
main {{
  width:min(26rem,100%); background:rgba(14,18,24,.82);
  border:1px solid var(--line); border-radius:16px; padding:2rem 1.75rem 1.7rem;
  box-shadow:0 18px 44px rgba(0,0,0,.45); backdrop-filter:blur(16px);
  overflow:hidden; position:relative;
}}
main::before {{
  content:""; position:absolute; inset:0 auto auto 0; width:100%; height:3px;
  background:linear-gradient(90deg, var(--select), var(--teal));
}}
h1 {{ font-family:var(--font-brand); font-size:1.7rem; letter-spacing:-.03em;
  margin:0 0 .4rem; font-weight:700; }}
p {{ margin:0 0 1.1rem; color:var(--dim); line-height:1.5; }}
.who {{ font-size:.9rem; }}
.err {{ color:#fecaca; background:#3a1c1c; border:1px solid #6d2f2f;
  padding:.65rem .8rem; border-radius:8px; }}
label {{ display:block; font-size:.85rem; font-weight:600; margin:0 0 .35rem; color:var(--text); }}
input {{
  width:100%; padding:.7rem .8rem; border:1px solid var(--line); border-radius:10px;
  font:inherit; margin-bottom:1rem; background:#0c0f14; color:var(--text);
}}
button {{
  display:inline-flex; align-items:center; gap:.55rem; border:0; cursor:pointer;
  background:linear-gradient(180deg,#4a90f6,var(--select)); color:#fff; font-weight:600;
  padding:.75rem 1.05rem; border-radius:999px; font:inherit;
}}
button:hover {{ filter:brightness(1.06); }}
.note {{ font-size:.82rem; margin-top:1.2rem; color:var(--mute); }}
a {{ color:#93c5fd; }}
</style></head>
<body><main>
  <h1>Beta invite</h1>
  <p>Enter the shared invite code to open PhysIDE Studio. This is a casual
    spam filter for open beta — not a security boundary.</p>
  {who}
  {err}
  <form method="post" action="/auth/invite">
    <label for="code">Invite code</label>
    <input id="code" name="code" type="text" autocomplete="one-time-code"
      autocapitalize="off" spellcheck="false" required autofocus>
    <button type="submit">Continue</button>
  </form>
  <p class="note"><a href="/auth/logout">Sign out</a></p>
</main></body></html>"""
    return body.encode("utf-8")


__all__ = [
    "AUTH_COOKIE",
    "INVITE_COOKIE",
    "GoogleOAuthConfig",
    "auth_open_enabled",
    "begin_login",
    "clear_auth_cookie",
    "clear_invite_cookie",
    "clear_state_cookie",
    "configured_invite_code",
    "email_allowed",
    "finish_login",
    "google_oauth_configured",
    "invite_code_matches",
    "invite_code_required",
    "invite_page_html",
    "issue_auth_cookie",
    "issue_invite_cookie",
    "load_google_oauth_config",
    "login_page_html",
    "parse_cookie_value",
    "shared_gate_enabled",
    "verify_auth_cookie",
    "verify_invite_cookie",
]
