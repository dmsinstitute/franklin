"""Franklin Design Studio: an interactive editor for physical designs.

Serves the editor page plus a JSON API over a cookie-scoped
:class:`EditSession` (``franklin_sid``). Every mutation the browser makes goes
through the same validated editor the tests exercise, so the UI cannot put the
design into a state the Python API would reject.

Local ``design-studio`` and the hosted product share this server. Offline by
construction for the shell (bundled fonts, no CDN required); hosted deploys may
use a reverse proxy for static assets while Studio keeps EditSession authority.
"""

from __future__ import annotations

from ..harness_gate import gated

import gzip
import hashlib
import html
import json
import math
import mimetypes
import os
import signal
import subprocess
import sys
import threading
import webbrowser
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote as url_quote, unquote, urlparse, urlsplit

from .document import (
    list_document_summaries,
    load_document,
    new_document,
    save_document,
)
from .cad_formats import mime_for_path
from .editor import EditorError, EditSession, builder_specs
from . import hwr_reputation, hwr_submissions
from .institute_links import public_institute_links
from .public_hosts import (
    PHYSIDE_HOSTS,
    PUBLIC_HOSTS,
    request_hostname,
    is_bio_public_host,
    oauth_callback_uri,
    relocated_public_fel,
    www_redirect_apex,
)
from .samples import SAMPLES
from .sequence import build_guide_markdown, plan_build
from .studio_auth import (
    auth_open_enabled,
    begin_login,
    clear_auth_cookie,
    clear_invite_cookie,
    clear_state_cookie,
    configured_invite_code,
    finish_login,
    google_oauth_configured,
    invite_code_matches,
    invite_code_required,
    invite_page_html,
    issue_invite_cookie,
    load_google_oauth_config,
    login_page_html,
    shared_gate_enabled,
    verify_auth_cookie,
    verify_invite_cookie,
)
from .studio_sessions import BrowserStudioSession, StudioSessionRegistry
from . import live_view
from .ui import EDITOR_HTML, HOSTED_EDITOR_HTML

_FONTS_DIR = Path(__file__).resolve().parent / "static" / "fonts"
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_DEFAULT_DEMO = Path("designs") / "library_linear_axis.json"


def _load_hardware_module(stem: str, *, required: bool = True) -> Any:
    """Load a hardware submodule by package name, then as a sibling file.

    Hosted PhysIDE has copied a newer ``app.py`` without every neighbour
    (``science_modules.py``, ``landing.py``). ``from .landing import …`` then
    raises ``ModuleNotFoundError: physical_agent.hardware.landing`` and `/`
    500s. Loading from ``Path(__file__).parent`` recovers the file when it
    actually sits next to this process's ``app.py``.
    """

    import importlib
    import sys

    name = f"physical_agent.hardware.{stem}"
    cached = sys.modules.get(name)
    if cached is not None:
        return cached
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        missing = getattr(exc, "name", None)
        if missing not in {name, stem}:
            raise
        import importlib.util

        path = Path(__file__).resolve().parent / f"{stem}.py"
        if not path.is_file():
            if not required:
                return None
            raise ImportError(
                f"{stem}.py is not next to the Design Studio ({path}). "
                f"Copy src/physical_agent/hardware/{stem}.py onto this host "
                "and restart the studio."
            ) from None
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load {stem} from {path}") from None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


def _load_science_modules():
    """Load the Bio/Nano/Neuro studio bridge as a sibling file, not a package export.

    ``from physical_agent.hardware import science_modules`` goes through
    ``hardware/__init__.py``. That file does not re-export the submodule, and a
    host that has a newer ``app.py`` without ``science_modules.py`` next to it
    must not interrupt the rest of Design Studio.
    """

    return _load_hardware_module("science_modules")


def _load_landing():
    """Front-door chooser. Optional so a missing copy cannot 500 ``/``."""

    return _load_hardware_module("landing", required=False)


def _json_browser_safe(value: Any) -> Any:
    """Replace non-finite floats so ``JSON.parse`` in the browser succeeds."""

    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _json_browser_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_browser_safe(item) for item in value]
    return value

_PAGE_STYLE = """
@font-face {
  font-family: "Syne"; font-style: normal; font-weight: 400;
  font-display: swap; src: url("/static/fonts/Syne-Regular.ttf") format("truetype");
}
@font-face {
  font-family: "Syne"; font-style: normal; font-weight: 700;
  font-display: swap; src: url("/static/fonts/Syne-Bold.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Sans"; font-style: normal; font-weight: 400;
  font-display: swap;
  src: url("/static/fonts/IBMPlexSans-Regular.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Sans"; font-style: normal; font-weight: 500;
  font-display: swap;
  src: url("/static/fonts/IBMPlexSans-Medium.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Sans"; font-style: normal; font-weight: 600;
  font-display: swap;
  src: url("/static/fonts/IBMPlexSans-SemiBold.ttf") format("truetype");
}
@font-face {
  font-family: "IBM Plex Mono"; font-style: normal; font-weight: 400;
  font-display: swap;
  src: url("/static/fonts/IBMPlexMono-Regular.ttf") format("truetype");
}
:root {
  color-scheme: dark;
  /* Bundled OFL faces served from /static/fonts — offline, no CDN. */
  --font: "IBM Plex Sans", system-ui, sans-serif;
  --font-brand: "Syne", "IBM Plex Sans", sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, monospace;
  --bg: #0a0e12; --text: #e8eef4; --dim: #8b9aab; --mute: #667687;
  --line: rgba(148,172,196,.16); --accent: #3dd6c6; --ok: #5fd39a; --bad: #ef7a6a;
  --warn: #e0b35a;
  font-family: var(--font);
}
body {
  margin: 0; color: var(--text);
  background:
    radial-gradient(900px 500px at 10% -20%, rgba(61,214,198,.08), transparent 55%),
    linear-gradient(180deg, #0c1218, var(--bg));
}
main { max-width: 900px; margin: 0 auto; padding: 1.8rem 1.4rem 4rem; }
h1 {
  font-family: var(--font-brand); font-size: 1.35rem; letter-spacing: -.02em;
  margin: 0 0 .35rem;
}
.eyebrow {
  font-size: .62rem; text-transform: uppercase; letter-spacing: .14em;
  color: var(--mute); font-weight: 600; margin: 0 0 .55rem;
}
a { color: #7ec8ff; }
pre {
  background: rgba(16,22,29,.92); border: 1px solid var(--line); border-radius: 10px;
  padding: .95rem; overflow-x: auto; font-size: .78rem; line-height: 1.5;
  font-family: var(--mono);
}
dl {
  display: grid; grid-template-columns: auto 1fr; gap: .4rem 1.2rem; font-size: .86rem;
}
dt { color: var(--dim); } dd { margin: 0; font-variant-numeric: tabular-nums;
  font-family: var(--mono); }
.pill {
  display: inline-block; font-size: .68rem; padding: .15rem .5rem;
  border-radius: 999px; font-weight: 700; letter-spacing: .04em;
}
.pass { background: rgba(18,53,39,.9); color: var(--ok); }
.fail { background: rgba(58,28,28,.9); color: var(--bad); }
.warn { background: rgba(58,46,20,.9); color: var(--warn); }
.note { color: var(--warn); font-size: .8rem; line-height: 1.5; }
table.ref { width: 100%; border-collapse: collapse; margin: .5rem 0 2rem; }
table.ref th {
  text-align: left; font-size: .62rem; text-transform: uppercase;
  letter-spacing: .12em; color: var(--mute); font-weight: 600;
  padding: .4rem .7rem .4rem 0; border-bottom: 1px solid var(--line);
}
table.ref td {
  vertical-align: top; padding: .7rem .7rem .7rem 0; font-size: .82rem;
  line-height: 1.5; border-bottom: 1px solid var(--line);
}
table.ref td .sub {
  font-family: var(--mono); font-size: .68rem; color: var(--mute);
  margin-top: .2rem;
}
table.ref td.lim { color: var(--dim); }
dl.steps {
  display: grid; grid-template-columns: minmax(9rem, auto) 1fr;
  gap: .75rem 1.4rem; font-size: .84rem; margin: .9rem 0 1.6rem;
}
dl.steps dt { color: var(--text); font-weight: 600; font-family: var(--font); }
dl.steps dd { margin: 0; color: var(--dim); line-height: 1.6;
  font-family: var(--font); font-variant-numeric: normal; }
@media (max-width: 720px) {
  dl.steps { grid-template-columns: 1fr; gap: .2rem; }
  dl.steps dd { margin-bottom: .9rem; }
}
h2 { font-family: var(--font-brand); font-size: 1rem; margin: 2rem 0 .3rem; }
.lede { color: var(--dim); font-size: .88rem; line-height: 1.6; }
@media (max-width: 720px) {
  table.ref, table.ref tbody, table.ref tr, table.ref td { display: block; }
  table.ref thead { display: none; }
  table.ref tr { padding: .6rem 0; border-bottom: 1px solid var(--line); }
  table.ref td { border: 0; padding: .15rem 0; }
}
h3 { font-size: .95rem; margin: 1.4rem 0 .4rem; color: var(--text); }
.doc-list { margin: .2rem 0 1rem 1.1rem; padding: 0; color: var(--dim);
  font-size: .9rem; line-height: 1.5; }
.doc-list li { margin: .25rem 0; }
.doc code, .lede code, td code, li code, p code {
  font-family: var(--mono); font-size: .84em;
  background: rgba(16,22,29,.85); padding: .05rem .28rem; border-radius: 4px;
}
.doc-rule { border: 0; border-top: 1px solid var(--line); margin: 1.6rem 0; }
.doc-toc { line-height: 1.7; }
.doc pre { margin: .4rem 0 1.1rem; }
.docs-shell {
  display: grid; grid-template-columns: minmax(12rem, 16rem) minmax(0, 1fr);
  gap: 1.6rem; align-items: start; max-width: 1100px; margin: 0 auto;
}
.docs-nav {
  position: sticky; top: 1rem; max-height: calc(100vh - 2rem);
  overflow: auto; padding: .2rem .2rem 1rem 0;
  border-right: 1px solid var(--line); font-size: .78rem;
}
.docs-nav-home {
  display: inline-block; font-family: var(--font-brand); font-weight: 700;
  font-size: .92rem; color: var(--text); text-decoration: none; margin: 0 0 .8rem;
}
.docs-nav-home:hover { color: var(--accent); }
.docs-nav-section { margin: 0 0 .85rem; }
.docs-nav-heading {
  font-size: .58rem; text-transform: uppercase; letter-spacing: .12em;
  color: var(--mute); font-weight: 600; margin: 0 0 .25rem;
}
.docs-nav ul { list-style: none; margin: 0; padding: 0; }
.docs-nav li { margin: 0; }
.docs-nav a {
  display: block; padding: .22rem .35rem .22rem 0; color: var(--dim);
  text-decoration: none; line-height: 1.35;
}
.docs-nav a:hover, .docs-nav a.active { color: var(--accent); }
.docs-article { min-width: 0; }
@media (max-width: 860px) {
  .docs-shell { grid-template-columns: 1fr; }
  .docs-nav {
    position: static; max-height: none; border-right: 0;
    border-bottom: 1px solid var(--line); padding-bottom: .9rem; margin-bottom: .4rem;
  }
}
"""


#: In-app Documentation is the docs library under docs/library/ via
#: hardware.doc_render — do not reintroduce a hardcoded parallel copy.

def _simple_page(title: str, body: str, *, wide: bool = False) -> bytes:
    main_cls = " class='docs-main'" if wide else ""
    wide_css = "main.docs-main { max-width: 1100px; }" if wide else ""
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)} · Franklin</title>
<style>{_PAGE_STYLE}{wide_css}</style>
</head><body><main{main_cls}>
<p class="eyebrow">Franklin{"" if title.startswith("Docs") or title == "Documentation" else
  " &middot; <a href='/reference'>Documentation</a>"}</p>
{body}
</main></body></html>""".encode()


def _fallback_landing_page(profile: str) -> bytes:
    """Chooser used when ``landing.py`` was not copied next to this ``app.py``."""

    demo = profile == "demo"
    install = ""
    if demo:
        install = """<pre>python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev]'
make design-studio</pre>"""
    return _simple_page(
        "Franklin" if not demo else "PhysIDE — run Franklin locally",
        f"""<h1>{"Run Franklin on your machine." if demo else
          "Engineering where the physical world is the final judge."}</h1>
<p>Design Studio is the assembly editor. Optional science modules are listed
from the server so a missing module says so rather than linking to a 500.</p>
{install}
<p><a href="/studio">Design Studio</a></p>
<p><a href="https://dmsinstitute.org/fel/">FEL world model (DMS Institute)</a></p>
<div id="moduleCards"><p>Checking what is installed…</p></div>
<p class="note">landing.py is not next to this Design Studio process. Copy
<code>src/physical_agent/hardware/landing.py</code> onto the host and restart
to restore the full chooser. This page is a fallback, not a second product.</p>
<script>
fetch("/api/modules", {{headers: {{Accept: "application/json"}}}})
  .then((r) => r.json())
  .then((data) => {{
    const host = document.getElementById("moduleCards");
    const modules = (data && data.modules) || [];
    if (!modules.length) {{
      host.innerHTML = "<p>No optional modules registered.</p>";
      return;
    }}
    host.innerHTML = modules.map((m) => {{
      const tag = m.available ? ("v" + m.version) : "not installed";
      const title = (m.title || m.id);
      if (!m.available) {{
        return "<p>" + title + " — " + tag + "</p>";
      }}
      return '<p><a href="/modules/' + m.id + '">' + title + "</a> — " + tag + "</p>";
    }}).join("");
  }})
  .catch(() => {{
    document.getElementById("moduleCards").innerHTML =
      "<p>Could not reach the server.</p>";
  }});
</script>""",
    )


def _hosted_shared_secret() -> str:
    """Optional legacy ``?gate=`` secret (fallback only; see studio_auth)."""

    if not shared_gate_enabled():
        return ""
    value = os.environ.get("FRANKLIN_HOSTED_SHARED_SECRET", "").strip()
    if not value or value.lower() == "unset":
        return ""
    return value


class _Handler(BaseHTTPRequestHandler):
    """HTTP handler. Browser sessions resolve from cookie via ``runtime``."""

    runtime: StudioSessionRegistry
    #: Operator-managed root for samples, shared packages, and workstation files.
    studio_root: Path
    _bound: BrowserStudioSession | None = None
    _set_cookie: str | None = None
    _gate_cookie: str | None = None
    _extra_cookies: list[str] | None = None
    _auth_user: dict[str, Any] | None = None

    def log_message(self, *args: Any) -> None:  # noqa: D102
        return

    def _queue_cookie(self, header: str) -> None:
        if self._extra_cookies is None:
            self._extra_cookies = []
        self._extra_cookies.append(header)

    def _google_auth_ok(self) -> bool:
        """Local / unconfigured / open-auth: open. Else require signed session."""

        if auth_open_enabled():
            return True
        config = load_google_oauth_config()
        if config is None:
            return True
        user = verify_auth_cookie(config, self.headers.get("Cookie"))
        if user is None:
            return False
        self._auth_user = user
        return True

    def _invite_required(self) -> bool:
        return (
            request_hostname(self.headers.get("Host")) not in PHYSIDE_HOSTS
            and invite_code_required()
        )

    def _invite_ok(self) -> bool:
        if not self._invite_required() or not google_oauth_configured():
            return True
        return verify_invite_cookie(self.headers.get("Cookie"), configured_invite_code())

    def _gate_authorized(self) -> bool:
        secret = _hosted_shared_secret()
        if not secret:
            return True
        auth = (self.headers.get("Authorization") or "").strip()
        if auth == f"Bearer {secret}":
            return True
        if (self.headers.get("X-Franklin-Gate") or "").strip() == secret:
            return True
        cookie_header = self.headers.get("Cookie") or ""
        for part in cookie_header.split(";"):
            name, _, value = part.strip().partition("=")
            if name == "franklin_gate" and value == secret:
                return True
        parsed = urlparse(self.path)
        gate_q = (parse_qs(parsed.query).get("gate") or [""])[0]
        if gate_q == secret:
            self._gate_cookie = f"franklin_gate={secret}; Path=/; HttpOnly; SameSite=Lax"
            return True
        return False

    def _reject_gate(self) -> None:
        body = (
            b"PhysIDE hosted gate required. Open with ?gate=TOKEN once "
            b"(legacy fallback). Prefer Google sign-in on physide.org.\n"
        )
        self.send_response(HTTPStatus.UNAUTHORIZED)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if os.environ.get("FRANKLIN_CLAUDE_SOCKET"):
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.send_header("WWW-Authenticate", 'Bearer realm="physide"')
        self.end_headers()
        self.wfile.write(body)

    def _require_studio_access(self, *, html: bool) -> bool:
        """Enforce Google session, then invite code, then optional legacy gate.

        ``FRANKLIN_AUTH_OPEN=1`` skips all hosted gates (temporary MVP open
        access). Google and invite routes remain available.
        """

        route = urlparse(self.path).path.rstrip("/") or "/"
        if request_hostname(self.headers.get("Host")) in PHYSIDE_HOSTS:
            if self.command == "GET" and (
                route.startswith("/static/") or route in {
                    "/api/live-view", "/", "/studio", "/api/meta", "/api/session", "/api/scene",
                    "/api/scene-manifest", "/api/scene-asset", "/api/parameters",
                    "/api/environment/kinds", "/api/electrical", "/api/frames",
                    "/api/fits", "/api/fasteners", "/api/completeness",
                    "/api/report", "/api/joints", "/api/requirements",
                    "/api/validation-summary",
                }
            ):
                return True
            if self.command == "POST" and route in {
                "/api/live-view", "/api/add", "/api/place", "/api/pose", "/api/remove",
                "/api/duplicate", "/api/rename", "/api/reparam", "/api/mate",
                "/api/mate-intent", "/api/unmate", "/api/set-parameter",
                "/api/undo", "/api/redo", "/api/clear", "/api/load-sample",
                "/api/open-library", "/api/verify",
            }:
                return True
        if auth_open_enabled():
            return True
        if not self._google_auth_ok():
            if html:
                self._login_page()
            else:
                self._json(
                    {
                        "ok": False,
                        "error": "authentication_required",
                        "login": "/auth/google/login",
                    },
                    status=401,
                )
            return False
        if not self._invite_ok():
            email = (self._auth_user or {}).get("email") or ""
            if html:
                self._send(invite_page_html(email=email), status=401)
            else:
                self._json(
                    {
                        "ok": False,
                        "error": "invite_required",
                        "invite": "/auth/invite",
                    },
                    status=401,
                )
            return False
        if not self._gate_authorized():
            self._reject_gate()
            return False
        return True

    def _is_neural_field_route(self, route: str) -> bool:
        return route == "/neural-field" or route.startswith("/api/neural-field")

    def _neural_field_email(self) -> str | None:
        """Verified Google email without changing Studio's auth module."""

        if self._auth_user:
            email = str(self._auth_user.get("email") or "").strip()
            return email or None
        if not google_oauth_configured():
            return None
        config = load_google_oauth_config()
        if config is None:
            return None
        user = verify_auth_cookie(config, self.headers.get("Cookie"))
        if user is None:
            return None
        self._auth_user = user
        email = str(user.get("email") or "").strip()
        return email or None

    def _require_neural_field_access(self, *, html: bool) -> bool:
        """Extra operator allowlist. Does not edit studio_auth.py."""

        from .neural_field_env.access import evaluate_neural_field_access, operator_refused_payload

        decision = evaluate_neural_field_access(
            google_oauth_configured=google_oauth_configured(),
            email=self._neural_field_email(),
        )
        if decision.defer_to_studio:
            return self._require_studio_access(html=html)
        if decision.ok:
            return True
        if decision.reason == "authentication_required":
            if html:
                self._login_page()
            else:
                self._json(
                    {
                        "ok": False,
                        "error": "authentication_required",
                        "login": "/auth/google/login",
                    },
                    status=401,
                )
            return False
        from .neural_field_env.page import operator_refused_page

        if html:
            self._send(operator_refused_page(), status=403)
        else:
            self._json(operator_refused_payload(), status=403)
        return False

    def _serve_neural_field(self, route: str, parsed: Any) -> None:
        html = route == "/neural-field"
        if request_hostname(self.headers.get("Host")) in PHYSIDE_HOSTS:
            if html:
                return self._send(b"Not found", "text/plain", status=404)
            return self._json({"error": "not found"}, status=404)
        if not self._require_neural_field_access(html=html):
            return
        from .neural_field_env.environment import handle_get, handle_post
        from .neural_field_env.page import neural_field_page
        from .neural_field_env.types import FieldEnvError

        try:
            if self.command == "GET":
                if route == "/neural-field":
                    return self._send(neural_field_page())
                return self._json(handle_get(route, parse_qs(parsed.query)))
            body = self._body()
            if not isinstance(body, dict):
                body = {}
            return self._json(handle_post(route, body))
        except FieldEnvError as exc:
            return self._json(exc.as_dict(), status=400)
        except Exception as exc:
            return self._json(
                {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                 "physical_validation": False},
                status=500,
            )

    def _login_page(self, *, error: str = "", status: int = 401) -> None:
        name = "Biology Simulator" if is_bio_public_host(self.headers.get("Host")) else "PhysIDE"
        page = login_page_html(
            error=error,
            product_name=name,
            include_neural_field=request_hostname(self.headers.get("Host")) not in PHYSIDE_HOSTS,
        )
        self._send(page, status=status)

    def _oauth_config_for_request(self):
        """Same Google client and invite; callback host is allowlisted."""

        config = load_google_oauth_config()
        if config is None:
            return None
        return replace(
            config,
            redirect_uri=oauth_callback_uri(
                self.headers.get("Host"), config.redirect_uri
            ),
        )

    def _redirect_public_www(self) -> bool:
        apex = www_redirect_apex(self.headers.get("Host"))
        if not apex:
            return False
        self.send_response(HTTPStatus.MOVED_PERMANENTLY)
        self.send_header("Location", self._https_location(apex))
        self.send_header("Cache-Control", "public, max-age=300")
        self.end_headers()
        return True

    def _redirect_public_fel(self) -> bool:
        dest = relocated_public_fel(self.headers.get("Host"), self.path)
        if not dest:
            return False
        self.send_response(HTTPStatus.MOVED_PERMANENTLY)
        self.send_header("Location", dest)
        self.send_header("Cache-Control", "public, max-age=300")
        self.end_headers()
        return True

    def _handle_auth_routes(self, route: str, parsed: Any) -> bool:
        """Serve ``/auth/*``. Returns True when handled."""

        if route == "/auth/logout":
            self._queue_cookie(clear_auth_cookie())
            self._queue_cookie(clear_state_cookie())
            self._queue_cookie(clear_invite_cookie())
            if google_oauth_configured():
                self._login_page(status=200)
                return True
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/")
            for cookie in self._extra_cookies or []:
                self.send_header("Set-Cookie", cookie)
            self._extra_cookies = None
            self.end_headers()
            return True
        if route == "/auth/invite":
            return self._handle_invite_get()
        if route == "/auth/google/login":
            config = self._oauth_config_for_request()
            if config is None:
                self._login_page(
                    error="Google OAuth is not configured on this server.",
                    status=503,
                )
                return True
            url, state_cookie = begin_login(config)
            self._queue_cookie(state_cookie)
            if request_hostname(self.headers.get("Host")) in PHYSIDE_HOSTS:
                hwr_return = parse_qs(parsed.query).get("return") == ["hwr-submission"]
                self._queue_cookie(
                    f"physide_hwr_return=1; Max-Age={600 if hwr_return else 0}; "
                    "Path=/auth/google/callback; Secure; HttpOnly; SameSite=Lax"
                )
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", url)
            for cookie in self._extra_cookies or []:
                self.send_header("Set-Cookie", cookie)
            self._extra_cookies = None
            self.end_headers()
            return True
        if route == "/auth/google/callback":
            config = self._oauth_config_for_request()
            if config is None:
                self._login_page(error="Google OAuth is not configured.", status=503)
                return True
            query = parse_qs(parsed.query)
            err = (query.get("error") or [""])[0]
            if err:
                self._login_page(error=f"Google sign-in failed: {err}")
                return True
            code = (query.get("code") or [""])[0]
            state = (query.get("state") or [""])[0]
            try:
                _user, auth_cookie = finish_login(
                    config,
                    code=code,
                    state=state,
                    cookie_header=self.headers.get("Cookie"),
                )
            except RuntimeError as exc:
                self._login_page(error=str(exc))
                return True
            self._queue_cookie(auth_cookie)
            self._queue_cookie(clear_state_cookie())
            next_path = "/auth/invite" if self._invite_required() else "/"
            # Skip invite page when this browser already unlocked beta.
            if self._invite_required() and verify_invite_cookie(
                self.headers.get("Cookie"), configured_invite_code()
            ):
                next_path = "/"
            if request_hostname(self.headers.get("Host")) in PHYSIDE_HOSTS and any(
                cookie.strip() == "physide_hwr_return=1"
                for cookie in (self.headers.get("Cookie") or "").split(";")
            ):
                next_path = hwr_submissions.ROUTE
                self._queue_cookie(
                    "physide_hwr_return=; Max-Age=0; Path=/auth/google/callback; "
                    "Secure; HttpOnly; SameSite=Lax"
                )
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", next_path)
            for cookie in self._extra_cookies or []:
                self.send_header("Set-Cookie", cookie)
            self._extra_cookies = None
            self.end_headers()
            return True
        return False

    def _handle_invite_get(self) -> bool:
        if not self._invite_required():
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/")
            self.end_headers()
            return True
        if not self._google_auth_ok():
            self._login_page()
            return True
        email = (self._auth_user or {}).get("email") or ""
        if self._invite_ok():
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/")
            self.end_headers()
            return True
        self._send(invite_page_html(email=email), status=200)
        return True

    def _handle_invite_post(self) -> bool:
        """Accept shared beta invite; requires an existing Google session."""

        if not self._invite_required():
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/")
            self.end_headers()
            return True
        if not self._google_auth_ok():
            self._login_page(error="Sign in with Google first.")
            return True
        email = (self._auth_user or {}).get("email") or ""
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length > 0 else b""
        content_type = (self.headers.get("Content-Type") or "").split(";")[0].strip()
        submitted = ""
        if content_type == "application/json":
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError):
                payload = {}
            if isinstance(payload, dict):
                submitted = str(payload.get("code") or "")
        else:
            form = parse_qs(raw.decode("utf-8", errors="replace"))
            submitted = (form.get("code") or [""])[0]
        expected = configured_invite_code()
        if not invite_code_matches(submitted, expected):
            self._send(
                invite_page_html(error="Invite code did not match.", email=email),
                status=401,
            )
            return True
        self._queue_cookie(issue_invite_cookie(expected))
        self.send_response(HTTPStatus.FOUND)
        self.send_header("Location", "/")
        for cookie in self._extra_cookies or []:
            self.send_header("Set-Cookie", cookie)
        self._extra_cookies = None
        self.end_headers()
        return True

    def _studio(self) -> BrowserStudioSession:
        if self._bound is not None:
            return self._bound
        requested = self.runtime.parse_cookie(self.headers.get("Cookie"))
        bound, created = self.runtime.get_or_create(requested)
        self._bound = bound
        secure = bool(self._public_site_host() and self._proxy_scheme() == "https")
        if created or requested != bound.session_id or secure:
            self._set_cookie = self.runtime.set_cookie_header(bound.session_id, secure=secure)
        return bound

    @property
    def session(self) -> EditSession:
        return self._studio().editor

    def _isolated_workspace(self) -> bool:
        from .studio_profile import is_demo_profile

        host = request_hostname(self.headers.get("Host"))
        return is_demo_profile() or host in PUBLIC_HOSTS or host == "drones.physide.org"

    @property
    def workspace(self) -> Path:
        if self._isolated_workspace():
            return self.session_workspace
        return self.studio_root

    def _workspace_file(self, value: str | Path) -> Path:
        if not self._isolated_workspace():
            return Path(value)
        root = self.session_workspace.resolve()
        try:
            path = (root / value).resolve()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise EditorError("Choose a valid file in this Studio session.") from exc
        if not path.is_relative_to(root):
            raise EditorError("Choose a file in this Studio session.")
        return path

    @property
    def session_workspace(self) -> Path:
        return self._studio().workspace

    @property
    def design(self) -> Any:
        return self._studio().design

    @property
    def pending_proposal(self) -> Any:
        return self._studio().pending_proposal

    @pending_proposal.setter
    def pending_proposal(self, value: Any) -> None:
        self._studio().pending_proposal = value

    # -- plumbing ------------------------------------------------------- #

    def _send(self, payload: bytes, kind: str = "text/html", status: int = 200) -> None:
        payload = hwr_reputation.decorate(
            payload, self.headers.get("Host"), kind, urlparse(self.path).path.rstrip("/")
        )
        payload = public_institute_links(payload, self.headers.get("Host"), kind)
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if kind == "text/html" and os.environ.get("FRANKLIN_CLAUDE_SOCKET"):
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        cookie = getattr(self, "_set_cookie", None)
        if cookie:
            self.send_header("Set-Cookie", cookie)
            self._set_cookie = None
        gate_cookie = getattr(self, "_gate_cookie", None)
        if gate_cookie:
            self.send_header("Set-Cookie", gate_cookie)
            self._gate_cookie = None
        for extra in getattr(self, "_extra_cookies", None) or []:
            self.send_header("Set-Cookie", extra)
        self._extra_cookies = None
        self.end_headers()
        self.wfile.write(payload)

    def _send_binary(
        self,
        payload: bytes,
        kind: str = "application/octet-stream",
        status: int = 200,
        *,
        encoding: str | None = None,
        cache_control: str = "no-store",
        etag: str | None = None,
        filename: str | None = None,
    ) -> None:
        """Send a binary asset without JSON/charset overhead.

        With an ``etag``, a matching ``If-None-Match`` gets 304 and no body.
        That is what makes caching safe here: the tag is the content, so a
        client can only reuse bytes the server has confirmed are still current.
        """

        if etag is not None:
            if (self.headers.get("If-None-Match") or "").strip() == etag:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", cache_control)
                self.end_headers()
                return
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", cache_control)
        if etag is not None:
            self.send_header("ETag", etag)
        if encoding:
            self.send_header("Content-Encoding", encoding)
        if filename:
            safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in filename)
            self.send_header(
                "Content-Disposition", f'attachment; filename="{safe}"'
            )
        cookie = getattr(self, "_set_cookie", None)
        if cookie:
            self.send_header("Set-Cookie", cookie)
            self._set_cookie = None
        self.end_headers()
        self.wfile.write(payload)

    def _serve_font(self, route: str) -> None:
        """Serve a bundled OFL face from ``static/fonts`` (offline, no CDN)."""

        name = unquote(route.removeprefix("/static/fonts/").lstrip("/"))
        if not name or "/" in name or "\\" in name or name.startswith("."):
            return self._send(b"not found", "text/plain", 404)
        target = (_FONTS_DIR / name).resolve()
        if not target.is_relative_to(_FONTS_DIR.resolve()) or not target.is_file():
            return self._send(b"not found", "text/plain", 404)
        kind = mimetypes.guess_type(target.name)[0] or "font/ttf"
        payload = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        self.wfile.write(payload)

    def _serve_static(self, route: str) -> None:
        """Serve allowlisted files under ``hardware/static`` (thumbs, library)."""

        rel = unquote(route.removeprefix("/static/").lstrip("/"))
        if not rel or "\\" in rel or any(part.startswith(".") for part in rel.split("/")):
            return self._send(b"not found", "text/plain", 404)
        # Fonts keep the dedicated cache headers path.
        if rel.startswith("fonts/"):
            return self._serve_font("/static/" + rel)
        root = _STATIC_DIR.resolve()
        target = (root / rel).resolve()
        if not target.is_relative_to(root) or not target.is_file():
            return self._send(b"not found", "text/plain", 404)
        kind = mime_for_path(target)
        if kind == "application/octet-stream":
            kind = mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        payload = public_institute_links(target.read_bytes(), self.headers.get("Host"), kind)
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        self.wfile.write(payload)

    def _json(self, payload: Any, status: int = 200) -> None:
        # Browsers' JSON.parse rejects NaN / Infinity; never emit them.
        self._send(
            json.dumps(
                _json_browser_safe(payload),
                default=str,
                allow_nan=False,
            ).encode(),
            "application/json",
            status,
        )

    def _studio_update(self) -> None:
        # Only the installed loopback launcher enables updates.
        parent = os.environ.get("FRANKLIN_STUDIO_UPDATE_PARENT")
        host = self.headers.get("Host")
        if (
            not parent
            or host not in {"127.0.0.1:8788", "localhost:8788"}
            or self.client_address[0] != "127.0.0.1"
            or self.headers.get("Origin") != f"http://{host}"
            or self.headers.get_content_type() != "application/json"
        ):
            return self._json({"ok": False, "error": "Updates require the local Studio launcher."}, 403)
        action = self._body().get("action")
        if action not in {"check", "apply"}:
            return self._json({"ok": False, "error": "Unknown update action."}, 400)
        updater = self.runtime.root / "studio-update.py"
        try:
            run = subprocess.run(
                [sys.executable, str(updater), action],
                cwd=self.runtime.root, capture_output=True, text=True, timeout=120,
            )
            result = json.loads(run.stdout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            return self._json({"ok": False, "error": "Studio could not finish the update check."}, 502)
        self._json(result, 200 if result.get("ok") else 502)
        if result.get("updated"):
            threading.Timer(0.3, os.kill, args=(int(parent), signal.SIGUSR1)).start()

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        return json.loads(self.rfile.read(length) or b"{}")

    def _serve_shop_zip(self, *, prefer_fab_kit: bool = False) -> None:
        """Stream a size-limited shop package."""

        from .shop_package import write_and_zip_shop_package, zip_existing_kit_dir

        bound = self._studio()
        if prefer_fab_kit:
            report = bound.last_fab_report or {}
            kit = report.get("kit_package") or {}
            kit_dir = kit.get("kit_dir")
            if kit_dir:
                zip_path = bound.workspace / "artifacts" / "fab_kit.zip"
                zipped = zip_existing_kit_dir(kit_dir, zip_path)
                if not zipped.get("ok"):
                    return self._json(zipped, 404)
                payload = Path(zipped["path"]).read_bytes()
                return self._send_binary(
                    payload,
                    "application/zip",
                    filename="physide-fab-kit.zip",
                    etag=f'"{zipped.get("sha256")}"',
                )
            return self._json(
                {
                    "ok": False,
                    "error": "no prompt-to-fab-ready kit on this session",
                    "physical_validation": False,
                    "recovery_options": [
                        "run Build from goal first",
                        "or GET /api/shop-package for the live assembly kit",
                    ],
                },
                404,
            )
        if not self.session.assembly.instances:
            return self._json(
                {
                    "ok": False,
                    "error": "design is empty",
                    "physical_validation": False,
                    "recovery_options": ["place parts or Apply a proposal first"],
                },
                400,
            )
        requirements = None
        try:
            from .requirements import check_requirements, get_requirements

            if get_requirements(self.session.assembly):
                requirements = check_requirements(
                    self.session.assembly, fast=True
                ).as_dict()
        except Exception:  # noqa: BLE001 — package still writes without reqs
            requirements = None
        meta = write_and_zip_shop_package(
            self.session.assembly,
            bound.workspace / "artifacts" / "shop_package",
            design_sha256=self.design.design_sha256(),
            requirements=requirements,
        )
        if not meta.get("ok") or not meta.get("path"):
            return self._json(meta, 500)
        payload = Path(meta["path"]).read_bytes()
        return self._send_binary(
            payload,
            "application/zip",
            filename="physide-shop-package.zip",
            etag=f'"{meta.get("sha256")}"',
        )

    # -- optional science modules ---------------------------------------- #

    def _science_route(self, route: str, query: dict[str, list[str]]) -> Any:
        """Franklin Bio and Franklin Nano, read through their public surfaces.

        Every one of these is a read: the modules hold no per-browser state, so
        a GET with query parameters is the whole protocol and two studio tabs
        cannot fight over a condition. Failures come back as ``ok: false`` with
        the reason, because an infeasible LP or an unsatisfiable plan is a
        result the panel should show rather than a server error to swallow.
        """

        try:
            science = _load_science_modules()
        except ImportError as exc:
            return {
                "ok": False,
                "unavailable": True,
                "error": str(exc),
                "modules": [],
            }

        def number(key: str, fallback: float) -> float:
            raw = (query.get(key) or [""])[0]
            try:
                return float(raw)
            except (TypeError, ValueError):
                return fallback

        if route == "/api/modules":
            return {"ok": True, "modules": science.module_statuses()}

        if route == "/api/modules/bio/overview":
            return science.guarded(
                "bio", science.bio_overview, query.get("ko") or []
            )
        if route == "/api/modules/bio/essentiality":
            return science.guarded("bio", science.bio_essentiality)
        if route == "/api/modules/bio/coupled":
            return science.guarded(
                "bio", science.bio_coupled, int(number("genes", 4400))
            )
        if route == "/api/modules/bio/cutaway":
            growth = (query.get("growth") or [""])[0]
            return science.guarded(
                "bio",
                science.bio_cutaway,
                float(growth) if growth else None,
                respiratory_flux=number("respiration", 0.0),
            )
        if route == "/api/modules/bio/tissue-examples":
            return science.guarded("bio", science.bio_tissue_examples)
        if route == "/api/modules/bio/pattern-suit":
            return science.guarded("bio", science.bio_pattern_suit)
        if route == "/api/modules/bio/design-catalogue":
            return science.guarded("bio", science.bio_design_catalogue)
        if route == "/api/modules/bio/design":
            return science.guarded(
                "bio",
                science.bio_design,
                {
                    "preset": (query.get("preset") or ["cell"])[0],
                    "knockouts": query.get("ko") or [],
                    "proteome_genes": int(number("genes", 4400)),
                },
            )
        if route == "/api/modules/bio/assumption-bom":
            return science.guarded(
                "bio",
                science.bio_assumption_bom,
                {
                    "preset": (query.get("preset") or ["cell"])[0],
                    "knockouts": query.get("ko") or [],
                    "proteome_genes": int(number("genes", 4400)),
                },
            )
        if route == "/api/modules/bio/experiment-sheet":
            return science.guarded(
                "bio",
                science.bio_experiment_sheet,
                {
                    "preset": (query.get("preset") or ["cell"])[0],
                    "knockouts": query.get("ko") or [],
                    "proteome_genes": int(number("genes", 4400)),
                },
            )
        if route == "/api/modules/bio/intervention-delta":
            return science.guarded(
                "bio",
                science.bio_intervention_delta,
                query.get("ko") or [],
                proteome_genes=int(number("genes", 4400)),
            )
        if route == "/api/modules/bio/brain-organ":
            return science.guarded("bio", science.bio_brain_organ)

        if route == "/api/modules/nano/ladder":
            return science.guarded("nano", science.nano_ladder)
        if route == "/api/modules/nano/plan":
            observable = (query.get("observable") or ["memory_capacity"])[0]
            return science.guarded(
                "nano",
                science.nano_plan,
                observable,
                tolerance=number("tolerance", 0.1),
                budget_seconds=number("budget", 60.0),
                volume_fraction=number("volume_fraction", 0.02),
                radius_nm=number("radius_nm", 50.0),
            )
        if route == "/api/modules/nano/optical-swarm":
            return science.guarded(
                "nano",
                science.nano_optical_swarm,
                channel_names=query.get("channel") or None,
                nominal_separation_nm=number("separation", 5.0),
                placement_sigma_nm=number("sigma", 2.0),
                required_depth_mm=number("depth", 2.0),
                scaffold=(query.get("scaffold") or ["dna"])[0],
                readout_mode=(query.get("readout") or ["single_particle"])[0],
                ensemble_size=int(number("ensemble", 1)),
            )
        if route == "/api/modules/nano/turbidity":
            return science.guarded(
                "nano",
                science.nano_turbidity,
                diameter_nm=number("diameter", 10.0),
                wavelength_nm=number("wavelength", 640.0),
                path_length_mm=number("path", 10.0),
                max_loss=number("max_loss", 0.1),
            )

        if route == "/api/modules/neuro/spectrum":
            return science.guarded(
                "neuro",
                science.neuro_spectrum,
                duration_s=number("duration", 20.0),
                seed=int(number("seed", 0)),
                target_rate_hz=number("rate", 10.0),
            )
        if route == "/api/modules/neuro/structural":
            # Seven loop delays plus a matched null; tens of seconds.
            return science.guarded(
                "neuro",
                science.neuro_structural,
                duration_s=number("duration", 20.0),
                segment_s=number("segment", 4.0),
            )
        if route == "/api/modules/neuro/localization":
            return science.guarded("neuro", science.neuro_localization)
        if route == "/api/modules/neuro/forward":
            return science.guarded("neuro", science.neuro_forward)
        if route == "/api/modules/neuro/field-examples":
            return science.guarded("neuro", science.neuro_field_examples)
        if route == "/api/modules/neuro/field-geometry":
            mode = (query.get("mode") or ["torus"])[0]
            return science.guarded(
                "neuro",
                science.neuro_field_geometry,
                mode=str(mode),
                grid=int(number("grid", 32)),
                extent_m=number("extent", 0.06),
            )
        if route == "/api/modules/neuro/agent-equations":
            return science.guarded("neuro", science.neuro_agent_equations)
        if route == "/api/modules/neuro/data-kinds":
            return science.guarded("neuro", science.neuro_data_kinds)
        if route == "/api/modules/neuro/brain-schema":
            return science.guarded("neuro", science.neuro_brain_schema)
        if route == "/api/modules/neuro/example-brain":
            return science.guarded("neuro", science.neuro_example_brain)
        if route == "/api/modules/neuro/observation-schema":
            return science.guarded("neuro", science.neuro_observation_schema)
        if route == "/api/modules/neuro/whole-brain":
            return science.guarded(
                "neuro",
                science.neuro_whole_brain,
                geometry=(query.get("geometry") or ["network"])[0],
                duration_s=number("duration", 4.0),
                seed=int(number("seed", 0)),
            )
        if route == "/api/modules/neuro/multimodal-episode":
            return science.guarded(
                "neuro",
                science.neuro_multimodal_episode,
                geometry=(query.get("geometry") or ["network"])[0],
                duration_s=number("duration", 6.0),
                seed=int(number("seed", 0)),
            )
        if route == "/api/modules/neuro/field-ladder":
            return science.guarded("neuro", science.neuro_field_ladder_schema)
        if route == "/api/modules/neuro/field-ladder-run":
            through_raw = (query.get("through") or [""])[0]
            stage_raw = (query.get("stage") or [""])[0]
            through = int(through_raw) if through_raw not in ("", None) else None
            stage = None if stage_raw in ("", None) else stage_raw
            return science.guarded(
                "neuro",
                science.neuro_field_ladder_run,
                stage=stage,
                through=through,
                seed=int(number("seed", 0)),
                n=int(number("n", 10)),
            )
        if route == "/api/modules/neuro/fbfm":
            return science.guarded("neuro", science.neuro_fbfm_schema)
        if route == "/api/modules/neuro/fbfm-experiment0":
            return science.guarded(
                "neuro",
                science.neuro_fbfm_experiment0,
                seed=int(number("seed", 0)),
                n=int(number("n", 8)),
            )
        if route == "/api/modules/neuro/fbfm-run":
            experiment = (query.get("experiment") or ["0"])[0] or "0"
            return science.guarded(
                "neuro",
                science.neuro_fbfm_experiment,
                experiment=experiment,
                seed=int(number("seed", 0)),
                n=int(number("n", 8)),
            )

        if route == "/api/modules/interface/catalogue":
            return science.guarded("interface", science.interface_catalogue)
        if route == "/api/modules/interface/analyze":
            return science.guarded(
                "interface",
                science.interface_analyze,
                (query.get("mechanism") or ["acoustoelectric"])[0],
                mode=(query.get("mode") or ["neural_passive"])[0],
                frequency_hz=number("frequency_hz", 5e5),
                aperture_m=number("aperture_m", 0.05),
                focal_depth_m=number("focal_depth_m", 0.03),
                p_water_pa=number("p_water_pa", 1e6),
                duty_cycle=number("duty_cycle", 0.01),
                effect=(query.get("effect") or [None])[0] or None,
                material=(query.get("material") or [""])[0],
                length_m=number("length_m", 0.01),
                finesse=number("finesse", 1.0),
                optical_power_w=number("optical_power_w", 1e-3),
            )
        if route == "/api/modules/interface/search":
            return science.guarded(
                "interface",
                science.interface_search,
                mechanism=(query.get("mechanism") or ["acoustoelectric"])[0],
            )

        return {"ok": False, "error": f"no science route {route}"}

    def _discover_route(self, route: str, query: dict[str, list[str]]) -> dict[str, Any]:
        from physical_agent.model_discovery.program import run_benchmark, run_suite
        from physical_agent.model_discovery.spec import program_schema

        if route in {"/api/discover", "/api/discover/schema"}:
            if (query.get("schema") or [""])[0] in {"1", "true"} or route.endswith("/schema"):
                return program_schema()
            bench = (query.get("benchmark") or ["oscillator"])[0]
            backend = (query.get("backend") or ["sparse_library"])[0]
            seed = int((query.get("seed") or ["0"])[0] or 0)
            try:
                if bench == "all":
                    return run_suite(backend=backend, seed=seed)
                return run_benchmark(bench, backend=backend, seed=seed)
            except (ValueError, KeyError) as exc:
                return {
                    "ok": False,
                    "error": str(exc),
                    "physical_validation": False,
                }
        return {"ok": False, "error": f"no discover route {route}"}

    def _fel_world_get(self, route: str, query: dict[str, list[str]]) -> dict[str, Any]:
        from fel.world import live_world, snapshot

        if route in ("/api/fel/world", "/api/fel/world/snapshot"):
            return snapshot()
        if route == "/api/fel/world/schema":
            from fel.world import schema

            return {"ok": True, **schema()}
        if route == "/api/fel/world/concept":
            concept_id = (query.get("id") or [""])[0]
            world = live_world()
            concept = world.get(concept_id)
            if concept is None:
                return {"ok": False, "error": f"no concept {concept_id!r}"}
            return {
                "ok": True,
                "concept": concept.as_json(),
                "dependents": world.dependents_of(concept_id),
                "physical_validation": False,
            }
        return {"ok": False, "error": f"no FEL world route {route}"}

    def _fel_world_post(self, route: str, body: dict[str, Any]) -> dict[str, Any]:
        from fel.world import (
            Concept,
            WorldError,
            WorldModel,
            authored_concepts,
            compile_source,
            detect_contradictions,
            hyperbolic_layout,
            live_world,
            propose_from_request,
            save_world,
            set_live_world,
            snapshot,
            upsert_concept,
        )

        try:
            return self._fel_world_post_inner(
                route, body,
                Concept=Concept,
                WorldModel=WorldModel,
                authored_concepts=authored_concepts,
                compile_source=compile_source,
                detect_contradictions=detect_contradictions,
                hyperbolic_layout=hyperbolic_layout,
                live_world=live_world,
                propose_from_request=propose_from_request,
                save_world=save_world,
                set_live_world=set_live_world,
                snapshot=snapshot,
                upsert_concept=upsert_concept,
            )
        except WorldError as exc:
            return {"ok": False, "error": str(exc), "physical_validation": False}

    def _fel_world_post_inner(self, route: str, body: dict[str, Any], **fn: Any) -> dict[str, Any]:
        Concept = fn["Concept"]
        WorldModel = fn["WorldModel"]
        authored_concepts = fn["authored_concepts"]
        compile_source = fn["compile_source"]
        detect_contradictions = fn["detect_contradictions"]
        hyperbolic_layout = fn["hyperbolic_layout"]
        live_world = fn["live_world"]
        propose_from_request = fn["propose_from_request"]
        save_world = fn["save_world"]
        set_live_world = fn["set_live_world"]
        snapshot = fn["snapshot"]
        upsert_concept = fn["upsert_concept"]

        if route == "/api/fel/world/reset":
            return snapshot(live_world(reset=True))
        if route == "/api/fel/world/save":
            path = self.workspace / "designs" / "fel" / "world" / "dms_institute.json"
            result = save_world(live_world(), path)
            return {**snapshot(), **result}
        if route == "/api/fel/world/compile":
            source = str(body.get("source") or "")
            compiled = compile_source(source, name="studio")
            adopted = bool(body.get("adopt", True) and compiled.ok)
            if adopted:
                set_live_world(compiled)
            payload = snapshot()
            payload["adopted"] = adopted
            payload["compile"] = compiled.as_json()
            if not compiled.ok:
                payload["ok"] = False
                payload["error"] = "compile refused"
                payload["diagnostics"] = [d.as_json() for d in compiled.diagnostics]
            return payload
        if route == "/api/fel/world/propose":
            result = propose_from_request(
                str(body.get("request") or ""), world=live_world()
            )
            compiled = None
            if result.get("world"):
                compiled = WorldModel.from_json(result["world"])
                result["layout"] = hyperbolic_layout(compiled)
                if result.get("ok") and body.get("adopt"):
                    set_live_world(compiled)
                    return {**snapshot(), **result}
            return result
        if route == "/api/fel/world/upsert":
            live = live_world()
            if body.get("source"):
                compiled, incoming = authored_concepts(
                    str(body["source"]), name="upsert", base=live
                )
                extra = compiled.diagnostics
            elif body.get("concept"):
                incoming = [Concept.from_json(dict(body["concept"]))]
                extra = []
            else:
                return {"ok": False, "error": "upsert needs source or concept"}
            flagged: list[str] = []
            contradictions = []
            for concept in incoming:
                contradictions.extend(
                    d.as_json() for d in detect_contradictions(live, concept)
                )
                flagged.extend(upsert_concept(live, concept))
            payload = snapshot(live)
            payload["flagged"] = flagged
            payload["contradictions"] = contradictions
            payload["extra_diagnostics"] = [d.as_json() for d in extra]
            return payload
        return {"ok": False, "error": f"no FEL world route {route}"}

    @staticmethod
    def _sculpt_origin_impl(assembly: Any, name: str) -> tuple[float, float, float]:
        """Where the sculpt named ``name`` sits in the world.

        The page holds the mesh in world space so the cursor ray, the brush ring
        and the draw pass all agree; the server works in the body's own frame.
        This is the one number that reconciles them, so every response has to
        carry it — a response that omitted it snapped the mesh back to the
        origin and put every subsequent stroke in the wrong place.
        """

        for item in assembly.instances:
            if item.part.parameters.get("sculpt_tree_sha256") is None:
                continue
            if item.part.id != name:
                continue
            if item.world_transform is None:
                break
            return tuple(float(v) for v in item.world_transform.position_m)
        return (0.0, 0.0, 0.0)

    @staticmethod
    def _mesh_payload_impl(mesh: Any) -> dict[str, Any]:
        """Flat arrays for the viewport. Normals are recomputed in the page from
        the triangles, which keeps this payload about a third smaller — it is
        sent once per frame during a drag, so its size is the interaction."""

        return {
            "vertices": [round(float(v), 7) for row in mesh.vertices for v in row],
            "triangles": [int(i) for row in mesh.triangles for i in row],
        }

    def _sculpt(self, body: dict[str, Any]) -> dict[str, Any]:
        """Apply one sculpt action from the viewport and return the new mesh.

        The deformation runs here rather than in the page, even though a brush
        in JavaScript would avoid the round trip. Two reasons, and the second is
        the one that decided it: the editor must not be able to reach a state
        the Python API would reject, and duplicated geometry maths drifts —
        this same file already had two copies of one environment function whose
        constants had quietly diverged. A brush implemented twice would diverge
        the same way, except the artefact would be a mesh that replays into a
        different shape than the one the user sculpted.

        Actions: ``begin`` starts (or reopens) a sculpt, ``stroke`` appends one,
        ``undo`` drops the last operation, ``subdivide`` refines, ``commit``
        places or refreshes the instance.

        A drag streams with ``preview=true`` carrying every sample so far, and
        lands once with ``preview=false``. It cannot stream *increments*: a
        stroke freezes its vertex normals for its whole length, so splitting one
        drag into two operations produces a different surface from painting it
        in one go. Previewing against a mesh stashed at the start of the drag
        keeps the live feedback identical to what finally gets recorded, and
        costs one stroke per frame instead of a whole replay.
        """

        from .sculpt import (
            SculptError,
            SculptOp,
            SculptTree,
            apply_stroke,
            build_cached,
            build_sculpt_part,
            get_sculpt_bakes,
            get_sculpts,
            save_sculpt,
        )

        assembly = self.session.assembly
        action = str(body.get("action") or "stroke")
        name = str(body.get("name") or "sculpt")
        trees = {item.name: item for item in get_sculpts(assembly)}

        if action == "begin":
            tree = SculptTree(
                name=name,
                base=body.get("base") or {},
                material=body.get("material") or "PLA",
            )
        else:
            if name not in trees:
                raise EditorError(f"no sculpt named {name!r}")
            tree = trees[name]

        if action == "stroke":
            op = body.get("operation") or {}
            try:
                stroke = SculptOp.model_validate(op)
            except Exception as exc:
                raise EditorError(f"{type(exc).__name__}: {exc}") from exc

            if body.get("preview"):
                # Mid-drag. Stash the mesh as it stood before this stroke began,
                # then paint the accumulated samples onto a copy of it. The tree
                # is left alone, so an abandoned drag records nothing.
                stash = getattr(self.session, "_sculpt_preview", None)
                if stash is None or stash[0] != (name, tree.tree_sha256()):
                    base, _, _ = build_cached(
                        tree, get_sculpt_bakes(assembly).get(name)
                    )
                    stash = ((name, tree.tree_sha256()), base)
                    self.session._sculpt_preview = stash
                working = stash[1].copy()
                try:
                    apply_stroke(
                        working, brush=stroke.brush, samples=stroke.samples,
                        radius_m=stroke.radius_m, strength=stroke.strength,
                        direction=stroke.direction, symmetry=stroke.symmetry,
                    )
                except SculptError as exc:
                    raise EditorError(str(exc)) from exc
                return {
                    "ok": True, "sculpt": name, "preview": True,
                    "origin_m": list(self._sculpt_origin_impl(assembly, name)),
                    "operations": len(tree.operations),
                    "triangles": working.triangle_count,
                    "vertices": working.vertex_count,
                    "mesh": self._mesh_payload_impl(working),
                }
            self.session._sculpt_preview = None
            tree.operations.append(stroke)
        elif action == "subdivide":
            tree.operations.append(
                SculptOp(id=f"sub{len(tree.operations)}", kind="subdivide",
                         levels=int(body.get("levels") or 1))
            )
        elif action == "undo":
            if not tree.operations:
                raise EditorError("nothing left to undo on this sculpt")
            tree.operations.pop()

        try:
            mesh, baked, replayed = build_cached(
                tree, get_sculpt_bakes(assembly).get(name)
            )
        except SculptError as exc:
            raise EditorError(str(exc)) from exc
        save_sculpt(assembly, tree, baked)

        instance_id = body.get("instance_id")
        if action in {"begin", "commit"} or body.get("place"):
            part, baked, _ = build_sculpt_part(tree, baked)
            existing = next(
                (item for item in assembly.instances
                 if item.part.parameters.get("sculpt_tree_sha256") is not None
                 and item.part.id == name),
                None,
            )
            if existing is not None:
                existing.part = part
                instance_id = existing.instance_id
            else:
                # Sit the new body on the bed. A base primitive is centred on
                # its own origin, so placing it at z=0 buries half of it under
                # the floor — which reads as a dome rather than a sphere, and
                # puts half the surface where no brush can reach it.
                low, _ = part.solids[0].mesh().bounds()
                position = tuple(body.get("position_m") or (0.0, 0.0, -low[2]))
                instance_id = self.session.add_imported(
                    part,
                    position_m=(float(position[0]), float(position[1]),
                                float(position[2])),
                )
            self.session.revision += 1

        # Where the body sits in the world. The mesh itself is in the sculpt's
        # own frame, so the page has to place it before ray-casting against it —
        # otherwise the brush aims at geometry offset from the geometry on
        # screen, and every stroke lands somewhere the user did not click.
        # Found by what the instance *is*, not by an id the caller happened to
        # send: a plain stroke carries no instance_id, and keying off one
        # returned a zero origin that snapped the mesh back into its local
        # frame the moment a stroke landed.
        origin = self._sculpt_origin_impl(assembly, name)

        return {
            "ok": True,
            "sculpt": name,
            "instance_id": instance_id,
            "origin_m": list(origin),
            "operations": len(tree.operations),
            "replayed": replayed,
            "triangles": mesh.triangle_count,
            "vertices": mesh.vertex_count,
            "tree_sha256": tree.tree_sha256(),
            "mesh_sha256": baked.mesh_sha256,
            "mesh": self._mesh_payload_impl(mesh),
        }

    def _compile_aerial_program(self, body: dict[str, Any]) -> dict[str, Any]:
        """Compile one aerial requirement into the live Studio assembly.

        All analysis completes before the active document is replaced, so a
        malformed requirement cannot destroy the design currently on screen.
        The same grounded sizing, interference, wind, and flight adapters used
        by CLI/MCP are called directly; the UI does not manufacture telemetry.
        """

        from physical_agent.sim.aerial import (
            FlightScenario,
            analytical_wind_tunnel,
            simulate_multirotor_6dof,
        )

        from .aerial import (
            AerialRequirement,
            build_aerial_assembly,
            design_multirotor,
        )
        from .analysis import check_interference

        frame_mass = body.get("frame_mass_kg")
        requirement = AerialRequirement(
            payload_kg=float(body.get("payload_kg", 0.5)),
            endurance_s=float(body.get("endurance_min", 10.0)) * 60.0,
            max_wind_speed_m_s=float(body.get("wind_m_s", 8.0)),
            rotor_count=int(body.get("rotor_count", 4)),
            minimum_thrust_to_weight=float(body.get("minimum_thrust_to_weight", 2.0)),
            target_altitude_m=float(body.get("target_altitude_m", 2.0)),
            frame_mass_kg=(None if frame_mass in (None, "") else float(frame_mass)),
            max_rotor_span_m=body.get("max_rotor_span_m"),
            battery_part_number=body.get("battery_part_number") or None,
            motor_part_number=body.get("motor_part_number") or None,
            esc_part_number=body.get("esc_part_number") or None,
            propeller_part_number=body.get("propeller_part_number") or None,
        )
        seed = int(body.get("seed", 42))
        flight_duration_s = float(body.get("flight_duration_s", 12.0))
        gust_m_s = float(body.get("gust_m_s", 0.8))

        design = design_multirotor(requirement, workspace=self.workspace)
        sizing = design.report
        assembly = build_aerial_assembly(sizing)
        assembly_manifest = assembly.manifest()
        interference = check_interference(assembly)
        tunnel = analytical_wind_tunnel(sizing)
        flight = simulate_multirotor_6dof(
            sizing,
            scenario=FlightScenario(
                duration_s=flight_duration_s,
                target_altitude_m=requirement.target_altitude_m,
                mean_wind_m_s=(requirement.max_wind_speed_m_s, 0.0, 0.0),
                gust_standard_deviation_m_s=gust_m_s,
                seed=seed,
            ),
        )
        interfaces_passed = assembly_manifest["interface_checks"]["passed"]
        passed = bool(
            design.status == "pass"
            and interfaces_passed
            and interference.passed
            and tunnel.passed
            and flight.passed
        )

        exceeded_span = any(
            item.code == "maximum_rotor_tip_span" and not item.passed for item in sizing.findings
        )
        installed = not exceeded_span and interference.passed
        rejection = "rotor_span" if exceeded_span else "interference" if not interference.passed else None

        if installed:
            self.session.assembly = assembly
            self.session.revision += 1
            self.session._reset_history()

        missing = [item.code for item in sizing.findings if item.status == "missing"]
        recoveries = sorted(
            {
                option
                for finding in [
                    *sizing.findings,
                    *interference.findings,
                    *tunnel.findings,
                    *flight.findings,
                ]
                for option in getattr(finding, "recovery", [])
            }
        )
        return {
            "ok": True,
            "status": "pass" if passed else "fail",
            "qualification": sizing.qualification,
            "assembly_installed": installed,
            "assembly_rejection": rejection,
            "design": design.as_dict(),
            "wind_tunnel": tunnel.as_dict(),
            "flight_simulation": flight.as_dict(),
            "assembly": {
                "assembly_id": assembly.id,
                "instance_count": len(assembly.instances),
                "mate_count": len(assembly.mates),
                "estimated_mass_kg": assembly_manifest["estimated_mass_kg"],
                "size_m": assembly_manifest["size_m"],
                "interfaces_passed": interfaces_passed,
                "interference": interference.as_dict(),
                "content_sha256": assembly_manifest["content_sha256"],
            },
            "missing_evidence": missing,
            "build_ready": bool(assembly.parameter_records.get("aerial", {}).get("build_ready")),
            "build_blockers": assembly.parameter_records.get("aerial", {}).get("build_blockers", []),
            "airworthiness_status": "not_assessed",
            "operation": {
                "id": "compile_aerial_physical_program",
                "preconditions": [
                    "positive finite requirement values",
                    "grounded battery, motor, ESC, and propeller records",
                ],
                "effects": [
                    "replace the active Studio assembly with the selected design",
                    "retain sizing findings and evidence status on the assembly",
                ],
                "checks": [
                    "electrical and propulsion sizing",
                    "typed interfaces and assembly interference",
                    "analytical wind sweep",
                    "seeded six-degree-of-freedom flight regression",
                ],
                "failure_modes": [
                    "no grounded combination satisfies a blocking requirement",
                    "assembly interface or interference failure",
                    "wind-thrust capacity failure",
                    "flight acceptance failure",
                ],
                "recovery_options": recoveries,
            },
        }

    # -- GET ------------------------------------------------------------- #

    def _public_site_host(self) -> str:
        host = request_hostname(self.headers.get("Host"))
        return host if host in PHYSIDE_HOSTS or host == "drones.physide.org" else ""

    def _proxy_scheme(self) -> str:
        # The hosted origin listens on loopback. Trust Cloudflare's protocol
        # header only on requests forwarded by that local connector.
        if self.client_address[0] in {"127.0.0.1", "::1"} and self.headers.get(
            "CF-Connecting-IP"
        ):
            return self.headers.get("X-Forwarded-Proto", "").strip().lower()
        return ""

    def _https_location(self, host: str) -> str:
        target = urlsplit(self.path)
        path = url_quote(target.path or "/", safe="/%:@!$&'()*+,;=")
        query = url_quote(target.query, safe="/%?:@!$&'()*+,;=[]")
        return f"https://{host}{path}" + (f"?{query}" if query else "")

    def _public_transport(self) -> bool:
        host = self._public_site_host()
        if not host or self._proxy_scheme() != "http":
            return True
        if self.command not in {"GET", "HEAD"}:
            self._send(b"Use HTTPS for this request.", "text/plain", 403)
            return False
        self.send_response(HTTPStatus.PERMANENT_REDIRECT)
        self.send_header("Location", self._https_location(host))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", "0")
        self.end_headers()
        return False

    def end_headers(self) -> None:
        if self._public_site_host():
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "strict-origin-when-cross-origin")
            self.send_header(
                "Content-Security-Policy", "base-uri 'self'; frame-ancestors 'none'; object-src 'none'"
            )
            if self._proxy_scheme() == "https":
                self.send_header("Strict-Transport-Security", "max-age=604800")
        super().end_headers()

    def do_GET(self) -> None:  # noqa: N802
        if not self._public_transport():
            return
        if self._redirect_public_www():
            return
        if self._redirect_public_fel():
            return
        parsed = urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        if hwr_submissions.handle(self, route):
            return
        host = request_hostname(self.headers.get("Host"))
        if route == "/drones" or (route == "/" and host == "drones.physide.org"):
            return self._send((_STATIC_DIR / "drones" / "index.html").read_bytes())
        if host == "drones.physide.org":
            if route.startswith("/static/drones/"):
                return self._serve_static(route)
            return self._send(b"Not found", "text/plain", 404)
        if host in PHYSIDE_HOSTS or (
            host in {"localhost", "127.0.0.1", "::1"} and route == "/build-quote"
        ):
            site_page = {
                "/": "index.html",
                "/roadmap": "roadmap.html",
                "/setup": "setup.html",
                "/build-quote": "build-quote.html",
            }.get(route)
            if site_page:
                return self._send((_STATIC_DIR / "site" / site_page).read_bytes())
        if hwr_reputation.handle(self, route, _STATIC_DIR):
            return
        if route.startswith("/auth/"):
            if self._handle_auth_routes(route, parsed):
                return
        if route.startswith("/static/"):
            return self._serve_static(route)
        if route == "/fel" or route == "/modules/fel":
            from .fel_page import fel_page

            return self._send(fel_page())
        if route == "/api/fel/world" or route.startswith("/api/fel/world"):
            # Read snapshot is public (the page is). Mutations stay POST + gated.
            if self.command == "GET":
                return self._json(self._fel_world_get(route, parse_qs(parsed.query)))
        if self._is_neural_field_route(route):
            return self._serve_neural_field(route, parsed)
        # `/modules/...` serves a page, so an unauthenticated visitor should
        # meet the login page rather than a JSON 401 they cannot act on.
        wants_html = (
            route == "/"
            or route == "/studio"
            or route == "/discover"
            or route.startswith("/reference")
            or route.startswith("/modules/")
        )
        if not self._require_studio_access(html=wants_html):
            return
        if route == "/api/live-view" and live_view.handle(self, route):
            return
        try:
            # `/` is the chooser; the editor moved to `/studio`. Opening the
            # assembly editor on arrival answered a question the visitor had
            # not been asked, and made the other surfaces invisible.
            if route == "/":
                if is_bio_public_host(self.headers.get("Host")):
                    from .science_pages import bio_page

                    return self._send(
                        bio_page(
                            home_href="https://physide.org",
                            home_label="PhysIDE",
                        )
                    )
                landing = _load_landing()
                from .studio_profile import studio_profile

                profile = studio_profile()
                if landing is not None:
                    return self._send(landing.landing_page(
                        profile, include_neural_field=(
                            request_hostname(self.headers.get("Host")) not in PHYSIDE_HOSTS
                        ),
                    ))
                return self._send(_fallback_landing_page(profile))
            if route == "/studio":
                host = self.headers.get("Host", "").partition(":")[0].lower()
                if host in {"physide.org", "www.physide.org"}:
                    return self._send(HOSTED_EDITOR_HTML.encode())
                page = EDITOR_HTML
                socket = os.environ.get("FRANKLIN_CLAUDE_SOCKET")
                if socket and self.headers.get("Host") in {"127.0.0.1:8788", "localhost:8788"}:
                    assets = ('<link rel="stylesheet" href="/static/claude/xterm.css">'
                              '<script src="/static/claude/xterm.js"></script>'
                              '<script src="/static/claude/fit.js"></script>'
                              f'<script src="/static/claude/claude.js" data-socket="{html.escape(socket, quote=True)}"></script>')
                    page = page.replace("</body>", assets + "</body>")
                return self._send(page.encode())
            if route.startswith("/static/"):
                return self._serve_static(route)
            if route == "/api/meta":
                from .thumbnails import (
                    ensure_thumbs,
                    library_catalogue,
                    thumb_url_for_builder,
                )

                # First Studio load (or a fresh checkout without thumbs) writes
                # PNGs under hardware/static/thumbs/ automatically.
                ensure_thumbs()
                builders = []
                for item in builder_specs():
                    payload = item.model_dump(mode="json")
                    payload["thumb_url"] = thumb_url_for_builder(item.builder)
                    builders.append(payload)
                from .studio_profile import studio_profile

                return self._json(
                    {
                        "builders": builders,
                        "samples": sorted(SAMPLES),
                        "documents": list_document_summaries(self.workspace),
                        "library": library_catalogue(),
                        "studio_profile": studio_profile(),
                    }
                )
            if route == "/api/discover" or route.startswith("/api/discover/"):
                return self._json(self._discover_route(route, parse_qs(parsed.query)))
            if route == "/api/modules" or route.startswith("/api/modules/"):
                # Always 200: an unavailable module or an infeasible solve is a
                # result the panel renders, not a transport failure. The status
                # lives in the payload's `ok`.
                return self._json(self._science_route(route, parse_qs(parsed.query)))
            if route == "/api/custom-parts":
                from .features import get_part_designs

                return self._json(
                    {
                        "ok": True,
                        "designs": [
                            item.as_dict() for item in get_part_designs(self.session.assembly)
                        ],
                    }
                )
            if route == "/api/environment/kinds":
                from .world import (HEIGHTFIELD_KINDS, SURFACES, WORLD_KINDS,
                                    generate_world)

                rows = []
                for kind in WORLD_KINDS:
                    sample = generate_world(kind, seed=0, difficulty=0.5)
                    rows.append({"kind": kind,
                                 "heightfield": kind in HEIGHTFIELD_KINDS,
                                 "notes": sample.notes,
                                 "spawn_m": list(sample.spawn_m)})
                active = next(
                    (item.part.parameters for item in self.session.assembly.instances
                     if getattr(item.part, "category", "") == "environment"), None)
                return self._json({
                    "kinds": rows, "surfaces": SURFACES,
                    "active": {"kind": (active or {}).get("world_kind"),
                               "seed": (active or {}).get("world_seed")},
                })
            if route == "/api/scene":
                return self._json(self.session.scene())
            if route == "/api/scene-manifest":
                return self._json(self.session.scene_manifest())
            if route == "/api/scene-asset":
                from .scene_assets import encode_scene_solids

                instance_id = (parse_qs(parsed.query).get("instance_id") or [""])[0]
                if not instance_id:
                    raise EditorError("scene asset requires instance_id")
                cache_key = (self.session.asset_epoch, self.session.revision,
                             instance_id)
                asset = self.session._scene_asset_cache.get(cache_key)
                if asset is None:
                    asset = encode_scene_solids(self.session.scene_asset(instance_id)["solids"])
                    if len(self.session._scene_asset_cache) >= 128:
                        self.session._scene_asset_cache.clear()
                    self.session._scene_asset_cache[cache_key] = asset
                # `immutable` is a promise that this URL will never mean
                # different bytes, and the URL was (instance_id, revision) with
                # a revision that restarts at zero every server start. The
                # promise was false: a browser holding revision 6 of an
                # instance served that geometry to an unrelated design that
                # reached revision 6, silently, for any part.
                #
                # An ETag makes the key the CONTENT, which is the only thing
                # that can honestly authorise reuse. The cost is one
                # conditional request per asset; the reply is a 304 with no
                # body, against a local server.
                body = gzip.compress(asset, compresslevel=6)
                return self._send_binary(
                    body,
                    encoding="gzip",
                    cache_control="private, max-age=0, must-revalidate",
                    etag='"%s"' % hashlib.sha256(asset).hexdigest()[:32],
                )
            if route == "/api/articulated-structure/schema":
                from .articulated_structure import articulated_structure_schema

                return self._json(
                    {
                        "ok": True,
                        "schema": articulated_structure_schema(),
                        "units": {"length": "m", "angle": "rad", "mass": "kg"},
                        "morphology": "agent_supplied",
                    }
                )
            if route == "/api/articulated-structure":
                from .articulated_structure import inspect_articulated_structure

                return self._json(inspect_articulated_structure(self.session.assembly))
            if route == "/api/actuation-program/schema":
                from .actuation_program import actuation_program_schema

                return self._json(
                    {
                        "ok": True,
                        "schema": actuation_program_schema(),
                        "units": {
                            "length": "m",
                            "angle": "rad",
                            "effort_rotary": "N*m",
                            "effort_linear": "N",
                        },
                        "morphology": "agent_supplied",
                        "technology": "free_label",
                    }
                )
            if route == "/api/actuation-program":
                from .actuation_program import inspect_actuation_program

                return self._json(inspect_actuation_program(self.session.assembly))
            if route == "/api/codesign/schema":
                from .codesign import codesign_schema

                return self._json(
                    {
                        "ok": True,
                        "schema": codesign_schema(),
                        "workflow": [
                            "architecture_intent_to_functional_graph",
                            "requirements_to_structure",
                            "load_grounded_drive_selection",
                            "physical_module_interposition",
                            "installed_mass_rebuild",
                            "tendon_and_tactile_compile",
                            "requirements_packaging_structure_verification",
                            "optional_closed_loop_mujoco_validation",
                        ],
                        "units": {
                            "length": "m",
                            "angle": "rad",
                            "mass": "kg",
                            "force": "N",
                            "moment": "N*m",
                        },
                    }
                )
            if route == "/api/system-specification/schema":
                from .system_specification import system_specification_schema

                return self._json(
                    {
                        "ok": True,
                        **system_specification_schema(),
                        "workflow": [
                            "compile_co_design",
                            "bind_joint_resources",
                            "close_power_and_controls",
                            "map_manufacturing_and_verification",
                            "grade_evidence_and_package",
                        ],
                    }
                )
            if route == "/api/physical-validation/schema":
                from .contact_dynamics import contact_dynamics_schema
                from .gait_mpc import gait_mpc_schema
                from .hil import hil_schema
                from .manufacturing_cad import manufacturing_cad_schema

                return self._json(
                    {
                        "ok": True,
                        "contact_dynamics": contact_dynamics_schema(),
                        "gait_mpc": gait_mpc_schema(),
                        "manufacturing_cad": manufacturing_cad_schema(),
                        "hil": hil_schema(),
                        "physical_validation": False,
                    }
                )
            if route == "/api/fel/world" or route.startswith("/api/fel/world"):
                return self._json(self._fel_world_get(route, parse_qs(parsed.query)))
            if route == "/api/fel/codesign/schema":
                from ..fel.codesign import COMPILER_ID
                from ..fel.model import Design
                from .codesign import codesign_schema

                return self._json(
                    {
                        "ok": True,
                        "fel_schema": Design.model_json_schema(),
                        "compiler": COMPILER_ID,
                        "compiler_specification_schema": codesign_schema(),
                        "workflow": [
                            "FEL_contract_and_assumptions",
                            "Franklin_codesign_compile",
                            "estimated_verifier_evidence_ingestion",
                            "FEL_coverage_and_release_gate",
                        ],
                        "physical_validation": False,
                    }
                )
            if route == "/api/creative/schema":
                from ..creative_connections import creative_schema

                return self._json(creative_schema())
            if route == "/api/creative/corpus":
                from ..creative_corpus import corpus_summary

                return self._json({**corpus_summary(), "physical_validation": False})
            if route == "/api/creative/retrieval/schema":
                from ..creative_retrieval import retrieval_schema

                return self._json(retrieval_schema())
            if route == "/api/creative/roles/schema":
                from ..creative_roles import role_schema

                return self._json(role_schema())
            if route == "/api/creative/baselines/schema":
                from ..creative_baselines import baseline_schema

                return self._json(baseline_schema())
            if route == "/api/creative/graph":
                from ..creative_connections import CreativeGraphStore

                store = CreativeGraphStore(self.workspace)
                return self._json(
                    {
                        "ok": True,
                        "graph": store.snapshot(),
                        "archive_size": len(store.archive),
                        "physical_validation": False,
                    }
                )
            if route == "/api/creative/benchmarks":
                from ..creative_connections import evaluate_creative_benchmarks

                query = parse_qs(parsed.query)
                candidate_count = int(query.get("candidate_count", ["20"])[0])
                run_baselines = query.get("run_baselines", ["false"])[0].lower() in {
                    "1",
                    "true",
                    "yes",
                }
                try:
                    return self._json(
                        evaluate_creative_benchmarks(
                            workspace=self.workspace,
                            candidate_count=candidate_count,
                            run_baselines=run_baselines,
                        )
                    )
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    return self._json(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "error_kind": "creative_benchmark",
                            "physical_validation": False,
                        },
                        400,
                    )
            if route == "/api/codesign":
                record = self.session.assembly.parameter_records.get("codesign")
                return self._json(
                    {
                        "ok": isinstance(record, dict),
                        "compiled": isinstance(record, dict),
                        "codesign": record if isinstance(record, dict) else {},
                    }
                )
            if route == "/api/fel/codesign":
                record = self.session.assembly.parameter_records.get("codesign")
                return self._json(
                    {
                        "ok": isinstance(record, dict),
                        "compiled": isinstance(record, dict),
                        "codesign": record if isinstance(record, dict) else {},
                        "note": (
                            "FEL results are supplied by POST because they are "
                            "caller-owned formal source, not hidden Studio state."
                        ),
                    }
                )
            if route == "/api/report":
                return self._json(self.session.report())
            if route == "/api/sourcing":
                from .partspec import load_pack_manifests
                from .sourcing import bom_completeness, shopping_list, shopping_list_markdown

                report = bom_completeness(self.session.assembly)
                shop = shopping_list(self.session.assembly)
                return self._json(
                    {
                        **report.as_dict(),
                        "shopping_list": shop,
                        "shopping_markdown": shopping_list_markdown(self.session.assembly),
                        "packs": [pack.model_dump(mode="json") for pack in load_pack_manifests()],
                        "note": (
                            "designations to type into distributor search; "
                            "Franklin does not price, check availability, or "
                            "purchase"
                        ),
                    }
                )
            if route == "/api/joints":
                from .motion import describe_axes

                return self._json({"axes": describe_axes(self.session.assembly)})
            if route == "/api/requirements":
                from .requirements import check_requirements, get_requirements

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True, "results": []})
                declared = get_requirements(assembly)
                by_id = {item.id: item for item in declared}
                report = check_requirements(assembly, fast=True)
                payload = report.as_dict()
                # Attach subject so the cockpit can cross-highlight selection.
                enriched = []
                for row in payload.get("results") or []:
                    item = dict(row)
                    req = by_id.get(item.get("id", ""))
                    item["subject"] = req.subject if req is not None else ""
                    enriched.append(item)
                payload["results"] = enriched
                return self._json(
                    {
                        "empty": False,
                        "declared": [item.as_dict() for item in declared],
                        **payload,
                    }
                )
            if route == "/api/validation-summary":
                from .transcript_browser import validation_summary

                return self._json(validation_summary(self.session))
            if route == "/api/design-transcripts":
                from .transcript_browser import list_design_transcripts

                return self._json(
                    {
                        "ok": True,
                        "transcripts": list_design_transcripts(self.workspace),
                    }
                )
            if route.startswith("/api/design-transcripts/"):
                from .transcript_browser import load_design_transcript

                name = unquote(route.removeprefix("/api/design-transcripts/"))
                payload = load_design_transcript(name, workspace=self.workspace)
                status = 200 if payload.get("ok") else 404
                if payload.get("error", "").startswith("transcript name"):
                    status = 400
                return self._json(payload, status)
            if route == "/api/system-graph":
                from .proposal_apply import system_graph

                return self._json(system_graph(self.session.assembly))
            if route == "/api/proposal":
                pending = self.pending_proposal
                if pending is None:
                    return self._json({"ok": True, "pending": False})
                return self._json(
                    {
                        "ok": True,
                        "pending": True,
                        "proposal_id": pending.proposal_id,
                        "transcript_name": pending.transcript_name,
                        "recorded_by": pending.recorded_by,
                        "provenance": pending.provenance,
                        "diff": pending.document_diff.model_dump(mode="json"),
                        "diff_summary": pending.document_diff.summary(),
                        "ghost_roles": {
                            **{i: "removed" for i in pending.document_diff.removed_instances},
                            **{i: "added" for i in pending.document_diff.added_instances},
                            **{
                                str(row["instance_id"]): "changed"
                                for row in pending.document_diff.changed_instances
                            },
                        },
                        "applied_calls": pending.applied_calls,
                        "note": pending.note,
                        "physical_validation": False,
                    }
                )
            if route == "/api/proposal-ghost":
                from .proposal_apply import ghost_scenes

                pending = self.pending_proposal
                if pending is None:
                    return self._json({"ok": False, "error": "no pending proposal"}, 404)
                return self._json(ghost_scenes(pending))
            if route == "/api/design-digests":
                from .proposal_apply import live_digests

                return self._json({"ok": True, **live_digests(self.session, self.workspace)})
            if route == "/api/ai-mode/status":
                from .studio_ai_mode import llm_status
                from .studio_progress import idle_progress

                bound = self._studio()
                progress = bound.ai_progress or idle_progress()
                status = llm_status()
                if status["provider"] == "claude-code":
                    import subprocess

                    try:
                        auth = subprocess.run(
                            ["claude", "auth", "status", "--json"],
                            capture_output=True, text=True, timeout=3,
                        )
                        status["signed_in"] = bool(json.loads(auth.stdout).get("loggedIn"))
                    except (OSError, ValueError, subprocess.TimeoutExpired):
                        status["signed_in"] = None
                return self._json({**status, "progress": progress})
            if route == "/api/ai-mode/progress":
                from .studio_progress import idle_progress

                bound = self._studio()
                progress = bound.ai_progress or idle_progress()
                return self._json({"ok": True, **progress})
            if route == "/api/prompt-to-fab-ready/status":
                from .studio_progress import idle_progress

                bound = self._studio()
                report = bound.last_fab_report
                progress = bound.ai_progress or idle_progress()
                running = progress.get("status") == "running"
                if report is None and not running:
                    return self._json(
                        {
                            "ok": True,
                            "pending_run": False,
                            "running": False,
                            "progress": progress,
                            "physical_validation": False,
                        }
                    )
                payload = {
                    "ok": True,
                    "pending_run": report is not None,
                    "running": running,
                    "progress": progress,
                    "physical_validation": False,
                }
                if report is not None:
                    payload.update(
                        {
                            k: v
                            for k, v in report.items()
                            if k != "_pending"
                        }
                    )
                    payload["physical_validation"] = False
                return self._json(payload)
            if route == "/api/prompt-to-fab-ready/package":
                return self._serve_shop_zip(prefer_fab_kit=True)
            if route == "/api/shop-package":
                return self._serve_shop_zip(prefer_fab_kit=False)
            if route == "/api/device-package/list":
                from .device_package_page import load_package_index, merged_package_index

                return self._json({"ok": True, **merged_package_index(self.session_workspace, self.studio_root)})
            if route == "/api/device-package/detail":
                from .device_package import plain_english_evidence_summary, read_device_package_contents
                from .device_package_page import resolve_local_package, resolve_package_any

                query = parse_qs(parsed.query)
                pkg_id = (query.get("id") or [""])[0].strip() or None
                archive_path, _entry, imp_rep = resolve_package_any(self.session_workspace, self.studio_root, pkg_id)
                if archive_path is None:
                    return self._json({"ok": False, "error": "device package not found"}, 404)
                contents = read_device_package_contents(archive_path)
                manifest = contents.get("manifest")
                return self._json(
                    {
                        "ok": bool(contents.get("ok")),
                        "manifest": manifest.to_payload(include_digest=True) if manifest else None,
                        "validation": contents.get("validation"),
                        "plain_summary": (
                            plain_english_evidence_summary(manifest, import_report=imp_rep)
                            if manifest
                            else None
                        ),
                        "import_report": imp_rep,
                    }
                )
            if route == "/api/device-package/download":
                from .device_package import MEDIA_TYPE, PACKAGE_EXTENSION
                from .device_package_page import resolve_local_package, resolve_package_any

                query = parse_qs(parsed.query)
                pkg_id = (query.get("id") or [""])[0].strip() or None
                archive_path, entry, _ = resolve_package_any(self.session_workspace, self.studio_root, pkg_id)
                if archive_path is None:
                    return self._json({"ok": False, "error": "device package not found"}, 404)
                payload = archive_path.read_bytes()
                dl_name = f"{(entry or {}).get('package_id') or archive_path.stem}{PACKAGE_EXTENSION}"
                if dl_name.endswith(PACKAGE_EXTENSION + PACKAGE_EXTENSION):
                    dl_name = dl_name[: -len(PACKAGE_EXTENSION)]
                self.send_response(200)
                self.send_header("Content-Type", MEDIA_TYPE)
                self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                self.send_header("Content-Length", str(len(payload)))
                if self._set_cookie:
                    self.send_header("Set-Cookie", self._set_cookie)
                self.end_headers()
                self.wfile.write(payload)
                return
            if route == "/api/device-package/scene":
                from .assembly import Assembly
                from .device_package import read_device_package_contents
                from .device_package_page import resolve_local_package, resolve_package_any

                query = parse_qs(parsed.query)
                pkg_id = (query.get("id") or [""])[0].strip() or None
                archive_path, _entry, _ = resolve_package_any(self.session_workspace, self.studio_root, pkg_id)
                if archive_path is None:
                    return self._json({"ok": False, "empty": True, "objects": []})
                contents = read_device_package_contents(archive_path)
                asm_bytes = (contents.get("members") or {}).get("shop-package/assembly.json")
                if not asm_bytes:
                    return self._json({"ok": True, "empty": True, "objects": []})
                asm = Assembly.model_validate(json.loads(asm_bytes.decode("utf-8")))
                return self._json(asm.scene())
            if route == "/api/session":
                bound = self._studio()
                return self._json(
                    {
                        "ok": True,
                        "session_id": bound.session_id,
                        "workspace": str(bound.workspace),
                        "physical_validation": False,
                    }
                )
            if route == "/api/electrical":
                from .electrical import analyse_electrical

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                return self._json({"empty": False, **analyse_electrical(assembly).as_dict()})
            if route == "/api/fits":
                from .fits import analyse_fits

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                return self._json({"empty": False, **analyse_fits(assembly).as_dict()})
            if route == "/api/fasteners":
                from .fasteners import fastener_schedule

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                query = parse_qs(parsed.query)
                return self._json(
                    {
                        "empty": False,
                        **fastener_schedule(
                            assembly,
                            property_class=query.get("grade", ["12.9"])[0],
                            condition=query.get("condition", ["dry"])[0],
                        ),
                    }
                )
            if route == "/api/drill-schedule":
                from .shopfloor import drill_schedule

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                return self._json({"empty": False, **drill_schedule(assembly)})
            if route == "/api/completeness":
                from .completeness import check_completeness

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                return self._json({"empty": False, **check_completeness(assembly)})
            if route == "/api/bearings":
                from .bearings import check_bearings

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                return self._json({"empty": False, **check_bearings(assembly)})
            if route == "/api/mass-provenance":
                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                return self._json({"empty": False, **assembly.mass_report()})
            if route == "/api/frames":
                from .mate_convention import audit_mate_convention, world_frames

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                return self._json(
                    {
                        "empty": False,
                        **world_frames(assembly),
                        "audit": audit_mate_convention(assembly),
                    }
                )
            if route == "/api/thermal":
                from .thermal import check_thermal

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                query = parse_qs(parsed.query)
                return self._json(
                    {
                        "empty": False,
                        **check_thermal(
                            assembly,
                            mounting=query.get(
                                "mounting", ["aluminium_bracket"]
                            )[0],
                            ambient_c=float(query.get("ambient", ["25"])[0]),
                            insulation_class=query.get("class", ["F"])[0],
                        ),
                    }
                )
            if route == "/api/cable-routes":
                from .routing import check_route_clearance, check_routes, get_routes

                assembly = self.session.assembly
                routes = get_routes(assembly) if assembly.instances else []
                if not routes:
                    return self._json({"empty": True, "route_count": 0})
                return self._json(
                    {"empty": False, **check_routes(assembly, routes),
                     "clearance": check_route_clearance(assembly, routes)}
                )
            if route == "/api/parameters":
                from .parameters import get_bindings, get_parameters, resolve

                assembly = self.session.assembly
                parameters = get_parameters(assembly)
                try:
                    resolved = resolve(parameters)
                except Exception as exc:
                    resolved = {}
                    return self._json(
                        {
                            "parameters": [p.as_dict() for p in parameters],
                            "bindings": [b.as_dict() for b in get_bindings(assembly)],
                            "resolved": resolved,
                            "error": str(exc),
                        }
                    )
                return self._json(
                    {
                        "parameters": [item.as_dict() for item in parameters],
                        "bindings": [item.as_dict() for item in get_bindings(assembly)],
                        "resolved": {k: round(v, 9) for k, v in resolved.items()},
                    }
                )
            if route == "/guide":
                return self._send(self._guide_page())
            if route == "/shopping":
                return self._send(self._shopping_page())
            if route == "/fabrication":
                return self._send(self._fabrication_page())
            if route in ("/reference", "/docs"):
                return self._send(self._reference_page())
            if route.startswith("/reference/") or route.startswith("/docs/"):
                slug = route.split("/", 2)[2].strip("/")
                return self._send(self._reference_page(slug=slug or None))
            if route == "/physics":
                return self._send(self._physics_page())
            if route == "/evidence":
                query = parse_qs(parsed.query)
                return self._send(
                    self._evidence_page(
                        query.get("subject", [""])[0],
                        query.get("quantity", [""])[0],
                    )
                )
            if route == "/fel" or route == "/modules/fel":
                from .fel_page import fel_page

                return self._send(fel_page())
            if route == "/modules/bio":
                from .science_pages import bio_page

                return self._send(bio_page())
            if route == "/modules/nano":
                from .science_pages import nano_page

                return self._send(nano_page())
            if route == "/modules/neuro":
                from .science_pages import neuro_page

                return self._send(neuro_page())
            if route == "/modules/interface":
                from .science_pages import interface_page

                return self._send(interface_page())
            if route == "/discover":
                from .science_pages import discover_page

                return self._send(discover_page())
            if route == "/buildability":
                return self._send(self._buildability_page())
            if route == "/connections":
                return self._send(self._connections_page())
            if route == "/package" or route.startswith("/package/"):
                from .device_package_page import (
                    load_package_index,
                    render_device_package_page,
                    render_package_index_page,
                    resolve_local_package,
                    merged_package_index,
                    resolve_package_any,
                )

                query = parse_qs(parsed.query)
                slug = route.split("/", 2)[2].strip("/") if route.startswith("/package/") else ""
                pkg_id = slug or (query.get("id") or [""])[0].strip() or None
                archive_path, _entry, imp_rep = resolve_package_any(self.session_workspace, self.studio_root, pkg_id)
                index = merged_package_index(self.session_workspace, self.studio_root)
                local_pkgs = list(index.get("packages") or [])
                if archive_path is None:
                    return self._send(render_package_index_page(local_pkgs))
                return self._send(
                    render_device_package_page(
                        archive_path,
                        import_report=imp_rep,
                        local_packages=local_pkgs,
                    )
                )
            if route == "/drawing":
                query = parse_qs(parsed.query)
                return self._send(
                    self._drawing_page(
                        query.get("instance", [""])[0],
                        query.get("sheet", ["A3"])[0],
                    )
                )
            if route == "/api/drawing":
                from .drawing import part_drawing

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                query = parse_qs(parsed.query)
                target = (
                    query.get("instance", [""])[0]
                    or assembly.instances[0].instance_id
                )
                payload = part_drawing(
                    assembly, target, sheet=query.get("sheet", ["A3"])[0]
                )
                # The SVG itself goes to /drawing; this is the metadata.
                payload.pop("svg", None)
                return self._json({"empty": False, **payload})
            if route == "/api/tolerances":
                from .gdt import check_tolerances

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                return self._json({"empty": False, **check_tolerances(assembly)})
            if route == "/api/release-detail":
                from .release_detail import check_release_detail

                assembly = self.session.assembly
                if not assembly.instances:
                    return self._json({"empty": True})
                return self._json({"empty": False, **check_release_detail(assembly)})
            if route == "/simulate":
                query = parse_qs(parsed.query)
                push = float(query.get("push", ["0"])[0])
                return self._send(self._simulate_page(push))
        except EditorError as exc:
            return self._json({"error": str(exc)}, 400)
        except Exception as exc:  # pragma: no cover - surfaced to the user
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
        self._json({"error": "not found"}, 404)

    # -- POST ------------------------------------------------------------- #

    @gated("physical_agent.hardware.app._Handler.do_POST")
    def do_POST(self) -> None:  # noqa: N802
        if not self._public_transport():
            return
        if request_hostname(self.headers.get("Host")) == "drones.physide.org":
            return self._json({"error": "not found"}, 404)
        if self._redirect_public_fel():
            return
        parsed = urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        if hwr_submissions.handle(self, route):
            return
        if route == "/auth/invite":
            self._handle_invite_post()
            return
        if self._is_neural_field_route(route):
            return self._serve_neural_field(route, parsed)
        if not self._require_studio_access(html=False):
            return
        if route == "/api/drones/review":
            from .drones_review import handle_review

            return handle_review(self)
        if route == "/api/studio-update":
            return self._studio_update()
        if route in {"/api/ai-mode/chat", "/api/prompt-to-fab-ready"} and (
            os.environ.get("FRANKLIN_CHAT_PROVIDER") == "claude-code"
        ):
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if (
                self.client_address[0] not in {"127.0.0.1", "::1"}
                or request_hostname(host) not in {"localhost", "127.0.0.1", "::1"}
                or (origin is not None and origin != f"http://{host}")
                or self.headers.get_content_type() != "application/json"
            ):
                return self._json({"error": "Claude Code requires a local Studio request."}, 403)
        if route == "/api/live-view" and live_view.handle(self, route):
            return
        try:
            body = self._body()
            if route in {
                "/api/modules/neuro/field",
                "/api/modules/neuro/agent",
                "/api/modules/neuro/ingest",
                "/api/modules/neuro/compile-brain",
                "/api/modules/neuro/project-semantics",
                "/api/modules/bio/tissue",
                "/api/modules/bio/design",
                "/api/modules/bio/assumption-bom",
                "/api/modules/bio/experiment-sheet",
            }:
                try:
                    science = _load_science_modules()
                except ImportError as exc:
                    return self._json(
                        {"ok": False, "unavailable": True, "error": str(exc)},
                        200,
                    )
                if route == "/api/modules/neuro/field":
                    return self._json(
                        science.guarded("neuro", science.neuro_field, body)
                    )
                if route == "/api/modules/neuro/agent":
                    return self._json(
                        science.guarded("neuro", science.neuro_agent, body)
                    )
                if route == "/api/modules/neuro/ingest":
                    return self._json(
                        science.guarded("neuro", science.neuro_ingest, body)
                    )
                if route == "/api/modules/neuro/compile-brain":
                    return self._json(
                        science.guarded("neuro", science.neuro_compile_brain, body)
                    )
                if route == "/api/modules/neuro/project-semantics":
                    return self._json(
                        science.guarded(
                            "neuro", science.neuro_project_semantics, body
                        )
                    )
                if route == "/api/modules/bio/tissue":
                    return self._json(science.guarded("bio", science.bio_tissue, body))
                if route == "/api/modules/bio/assumption-bom":
                    return self._json(
                        science.guarded("bio", science.bio_assumption_bom, body)
                    )
                if route == "/api/modules/bio/experiment-sheet":
                    return self._json(
                        science.guarded("bio", science.bio_experiment_sheet, body)
                    )
                return self._json(science.guarded("bio", science.bio_design, body))
            if route == "/api/add":
                name = self.session.add(
                    body["builder"],
                    body.get("parameters") or {},
                    position_m=tuple(body.get("position_m") or (0.0, 0.0, 0.0)),
                    rotation_deg=tuple(body.get("rotation_deg") or (0.0, 0.0, 0.0)),
                )
                return self._json({"ok": True, "instance_id": name})
            if route == "/api/sculpt":
                return self._json(self._sculpt(body))
            if route == "/api/sculpt-check":
                from .printed import PrintProfile
                from .sculpt import (
                    build_cached,
                    check_sculpt_printability,
                    get_sculpt_bakes,
                    get_sculpts,
                )

                assembly = self.session.assembly
                name = str(body.get("name") or "")
                trees = {item.name: item for item in get_sculpts(assembly)}
                if name not in trees:
                    raise EditorError(f"no sculpt named {name!r}")
                mesh, _, _ = build_cached(
                    trees[name], get_sculpt_bakes(assembly).get(name)
                )
                profile = PrintProfile()
                checks = check_sculpt_printability(mesh, profile)
                return self._json({
                    "ok": all(item.passed for item in checks),
                    "sculpt": name,
                    "profile": profile.name,
                    "checks": [item.model_dump(mode="json") for item in checks],
                    "physical_validation": False,
                })
            if route == "/api/aerial-design":
                try:
                    result = self._compile_aerial_program(body)
                except (TypeError, ValueError) as exc:
                    raise EditorError(str(exc)) from exc
                return self._json(result)
            if route == "/api/articulated-structure":
                from .articulated_structure import compile_articulated_structure

                specification = body.get("specification", body)
                try:
                    assembly, report = compile_articulated_structure(specification)
                except (TypeError, ValueError) as exc:
                    raise EditorError(str(exc)) from exc
                before = (
                    self.session.assembly.collision_mesh().content_sha256
                    if self.session.assembly.instances
                    else None
                )
                self.session.replace_assembly(assembly)
                return self._json(
                    {
                        **report,
                        "scene_sha256_before": before,
                        "scene_changed": before != report["geometry_sha256"],
                        "atomic": True,
                    }
                )
            if route == "/api/actuation-program":
                from .actuation_program import compile_actuation_program

                specification = body.get("specification", body)
                try:
                    assembly, report = compile_actuation_program(
                        self.session.assembly, specification
                    )
                except (TypeError, ValueError) as exc:
                    raise EditorError(str(exc)) from exc
                previous = self.session.assembly.parameter_records.get("actuation_program", {}).get(
                    "compiled_sha256"
                )
                self.session.replace_assembly(assembly)
                return self._json(
                    {
                        **report,
                        "compiled_sha256_before": previous,
                        "actuation_changed": previous != report["compiled_sha256"],
                        "atomic": True,
                    }
                )
            if route == "/api/codesign":
                from .codesign import compile_codesign

                specification = body.get("specification", body)
                try:
                    before = (
                        self.session.assembly.collision_mesh().content_sha256
                        if self.session.assembly.instances
                        else None
                    )
                    assembly, report = compile_codesign(specification)
                    after = assembly.collision_mesh().content_sha256
                except (TypeError, ValueError) as exc:
                    raise EditorError(str(exc)) from exc
                self.session.replace_assembly(assembly)
                return self._json(
                    {
                        **report.as_dict(),
                        "scene_sha256_before": before,
                        "scene_sha256": after,
                        "scene_changed": before != after,
                        "atomic": True,
                    }
                )
            if route == "/api/system-specification":
                from .system_specification import compile_system_specification

                specification = body.get("specification", body)
                try:
                    assembly, report = compile_system_specification(specification)
                except (TypeError, ValueError, KeyError) as exc:
                    raise EditorError(str(exc)) from exc
                apply = bool(body.get("apply", False)) if isinstance(body, dict) else False
                before = (
                    self.session.assembly.collision_mesh().content_sha256
                    if self.session.assembly.instances
                    else None
                )
                after = None
                if apply and assembly is not None:
                    self.session.replace_assembly(assembly)
                    after = assembly.collision_mesh().content_sha256
                return self._json(
                    {
                        "ok": report.compiled,
                        "report": report.as_dict(),
                        "applied": apply and assembly is not None,
                        "scene_sha256_before": before,
                        "scene_sha256": after,
                        "scene_changed": after is not None and before != after,
                        "atomic": True,
                    }
                )
            if route == "/api/system-specification/synthesize":
                from .system_specification import synthesize_system_specifications

                brief = body.get("brief", body)
                try:
                    result = synthesize_system_specifications(brief)
                except (TypeError, ValueError, KeyError) as exc:
                    raise EditorError(str(exc)) from exc
                return self._json(result.as_dict())
            if route == "/api/contact-dynamics":
                try:
                    result = self.session.run_contact_dynamics(body.get("config", body))
                except (TypeError, ValueError, KeyError, RuntimeError) as exc:
                    raise EditorError(str(exc)) from exc
                return self._json(result)
            if route == "/api/gait-mpc":
                try:
                    result = self.session.run_gait_mpc(
                        list(body.get("phases") or []),
                        dict(body.get("config") or {}),
                        validate_rollout=bool(body.get("validate_rollout", True)),
                        speed_factor=float(body.get("speed_factor") or 0.0),
                    )
                except (TypeError, ValueError, KeyError, RuntimeError) as exc:
                    raise EditorError(str(exc)) from exc
                return self._json(result)
            if route == "/api/manufacturing-cad":
                try:
                    result = self.session.generate_manufacturing_cad(
                        dict(body.get("config") or body)
                    )
                except (TypeError, ValueError, KeyError, RuntimeError, OSError) as exc:
                    raise EditorError(str(exc)) from exc
                return self._json(result)
            if route == "/api/hil":
                try:
                    result = self.session.run_hil_session(
                        list(body.get("commands") or []),
                        dict(body.get("config") or {}),
                    )
                except (TypeError, ValueError, KeyError, RuntimeError) as exc:
                    raise EditorError(str(exc)) from exc
                return self._json(result)
            if route == "/api/fel/world" or route.startswith("/api/fel/world"):
                return self._json(self._fel_world_post(route, body))
            if route == "/api/fel/codesign":
                from ..fel.codesign import compile_program
                from ..fel.model import Design

                source = body.get("fel_design", body.get("design", body))
                program_id = str(body.get("program_id", ""))
                try:
                    fel_design = Design.model_validate(source)
                    before = (
                        self.session.assembly.collision_mesh().content_sha256
                        if self.session.assembly.instances
                        else None
                    )
                    assembly, result, _graph = compile_program(fel_design, program_id)
                    after = assembly.collision_mesh().content_sha256
                except (TypeError, ValueError) as exc:
                    raise EditorError(str(exc)) from exc
                self.session.replace_assembly(assembly)
                return self._json(
                    {
                        "ok": bool(result["compiler_passed"]),
                        **result,
                        "fel_design": fel_design.model_dump(mode="json"),
                        "scene_sha256_before": before,
                        "scene_sha256": after,
                        "scene_changed": before != after,
                        "atomic": True,
                    }
                )
            if route == "/api/creative/search":
                from ..creative_connections import creative_search

                problem = body.get("problem", body)
                search = body.get("search")
                try:
                    return self._json(
                        creative_search(problem, search, workspace=self.workspace)
                    )
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    return self._json(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "error_kind": "creative_search",
                            "physical_validation": False,
                        },
                        400,
                    )
            if route == "/api/creative/roles":
                from ..creative_roles import run_role_pipeline

                try:
                    result = run_role_pipeline(
                        body.get("problem", {}),
                        body.get("hypothesis", {}),
                        roles=body.get("roles"),
                    )
                    return self._json(result)
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    return self._json(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "error_kind": "creative_roles",
                            "physical_validation": False,
                        },
                        400,
                    )
            if route == "/api/creative/baselines":
                from ..creative_baselines import run_baseline_suite

                try:
                    result = run_baseline_suite(
                        body.get("problem", body),
                        expected_concepts=body.get("expected_concepts", []),
                        workspace=self.workspace,
                        candidate_count=int(body.get("candidate_count", 20)),
                    )
                    return self._json(result)
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    return self._json(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "error_kind": "creative_baseline",
                            "physical_validation": False,
                        },
                        400,
                    )
            if route == "/api/creative/formalize":
                from ..creative_connections import formalize_hypothesis

                try:
                    return self._json(
                        formalize_hypothesis(
                            body.get("hypothesis", body),
                            body.get("problem"),
                            source_program=body.get("source_program"),
                            workspace=self.workspace,
                        )
                    )
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    return self._json(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "error_kind": "creative_fel",
                            "physical_validation": False,
                        },
                        400,
                    )
            if route == "/api/creative/critique":
                from ..creative_connections import critique_hypothesis

                try:
                    return self._json(
                        critique_hypothesis(
                            body.get("hypothesis", body), workspace=self.workspace
                        )
                    )
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    return self._json(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "error_kind": "creative_critique",
                            "physical_validation": False,
                        },
                        400,
                    )
            if route == "/api/creative/test":
                from ..creative_connections import design_falsification_test

                try:
                    return self._json(
                        design_falsification_test(
                            body.get("hypothesis", body),
                            method=body.get("method", "simulation"),
                        )
                    )
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    return self._json(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "error_kind": "creative_test",
                            "physical_validation": False,
                        },
                        400,
                    )
            if route == "/api/creative/archive":
                from ..creative_connections import archive_candidate

                try:
                    return self._json(
                        archive_candidate(
                            body.get("hypothesis", body),
                            workspace=self.workspace,
                            dimensions=body.get("dimensions"),
                        )
                    )
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    return self._json(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "error_kind": "creative_archive",
                            "physical_validation": False,
                        },
                        400,
                    )
            if route == "/api/creative/ingest-fel":
                from ..creative_connections import CreativeGraphStore
                from ..fel.model import Design

                try:
                    source = body.get("design", body)
                    result = CreativeGraphStore(self.workspace).ingest_fel_design(
                        Design.model_validate(source)
                    )
                    return self._json({**result, "physical_validation": False})
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    return self._json(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "error_kind": "creative_ingest",
                            "physical_validation": False,
                        },
                        400,
                    )
            if route == "/api/creative/reject":
                from ..creative_connections import CreativeGraphStore

                try:
                    evidence = body.get("evidence", [])
                    if not isinstance(evidence, list):
                        raise TypeError("evidence must be a list of identifiers")
                    store = CreativeGraphStore(self.workspace)
                    edge = store.reject_edge(
                        str(body.get("edge_id", "")),
                        reason=str(body.get("reason", "")),
                        evidence=[str(item) for item in evidence],
                    )
                    return self._json(
                        {
                            "ok": True,
                            "edge": edge.model_dump(mode="json"),
                            **store.save(),
                            "physical_validation": False,
                        }
                    )
                except (TypeError, ValueError, OSError, KeyError) as exc:
                    return self._json(
                        {
                            "ok": False,
                            "error": str(exc),
                            "error_type": type(exc).__name__,
                            "error_kind": "creative_graph",
                            "physical_validation": False,
                        },
                        400,
                    )
            if route == "/api/place":
                self.session.place(
                    body["instance_id"],
                    position_m=body.get("position_m"),
                    rotation_deg=body.get("rotation_deg"),
                )
                return self._json({"ok": True})
            if route == "/api/environment":
                # `kind: null` clears it. Expressed as one endpoint rather than
                # a pair so "which world is the scene in?" has exactly one
                # answer and one place that sets it.
                return self._json(self.session.set_environment(
                    body.get("kind"),
                    seed=int(body.get("seed") or 0),
                    difficulty=float(body.get("difficulty", 0.5)),
                    # None, not 8.0: generate_world picks a smaller extent
                    # for heightfield kinds so the sample pitch stays at
                    # foot scale. Passing a default here overrode that and
                    # every world the GUI made came back at 16 m span.
                    extent_m=(float(body["extent_m"])
                              if body.get("extent_m") else None),
                ))
            if route == "/api/verify":
                from .faults import verify

                report = verify(
                    self.session.assembly,
                    include_motion=body.get("include_motion", True),
                    include_sizing=body.get("include_sizing", False),
                )
                return self._json({"ok": True, **report.as_dict()})
            if route == "/api/ai-mode/chat":
                from .studio_ai_mode import propose_from_goal
                from .studio_progress import ProgressTrail

                bound = self._studio()
                with bound.lock:
                    if (bound.ai_progress or {}).get("status") == "running":
                        return self._json(
                            {
                                "ok": False,
                                "error": "another AI operation is already running",
                                "progress": bound.ai_progress,
                                "physical_validation": False,
                                "recovery_options": ["wait for the current Propose / Build / Apply to finish"],
                            },
                            409,
                        )
                    trail = ProgressTrail(
                        "propose",
                        on_update=lambda payload: setattr(bound, "ai_progress", payload),
                    )
                    bound.ai_progress = trail.as_dict()
                goal = body.get("goal") or body.get("message") or body.get("content") or ""
                try:
                    result = propose_from_goal(
                        self.session,
                        str(goal),
                        workspace=self.workspace,
                        seed=int(body.get("seed") or 0),
                        force=bool(body.get("force") or False),
                        include_llm_comment=bool(body.get("include_llm_comment", True)),
                        progress=trail,
                    )
                except Exception as exc:  # noqa: BLE001
                    trail.fail("propose", detail=f"{type(exc).__name__}: {exc}")
                    bound.ai_progress = trail.finish(ok=False, detail=str(exc))
                    raise
                pending = result.pop("_pending", None)
                if result.get("ok") and pending is not None:
                    self.pending_proposal = pending
                bound.ai_progress = result.get("progress") or trail.as_dict()
                status = 200 if result.get("ok") else 400
                return self._json(result, status)
            if route == "/api/prompt-to-fab-ready":
                from .studio_progress import ProgressTrail
                from .studio_prompt_fab import run_studio_prompt_to_fab_ready

                bound = self._studio()
                with bound.lock:
                    if (bound.ai_progress or {}).get("status") == "running":
                        return self._json(
                            {
                                "ok": False,
                                "error": "another AI operation is already running",
                                "progress": bound.ai_progress,
                                "fab_ready": False,
                                "shop_buildable": False,
                                "physical_validation": False,
                                "recovery_options": ["wait for the current Propose / Build / Apply to finish"],
                            },
                            409,
                        )
                    trail = ProgressTrail(
                        "build_from_goal",
                        on_update=lambda payload: setattr(bound, "ai_progress", payload),
                    )
                    bound.ai_progress = trail.as_dict()
                goal = body.get("goal") or body.get("message") or body.get("content") or ""
                # Do not hold bound.lock across the long fab loop so progress
                # polls on other threads can read ai_progress.
                try:
                    result = run_studio_prompt_to_fab_ready(
                        self.session,
                        str(goal),
                        workspace=self.session_workspace,
                        seed=int(body.get("seed") or 0),
                        max_fab_revisions=int(body.get("max_fab_revisions") or 3),
                        max_revisions=int(body.get("max_revisions") or 1),
                        progress=trail,
                    )
                except Exception as exc:  # noqa: BLE001
                    trail.fail("fab_ready_loop", detail=f"{type(exc).__name__}: {exc}")
                    bound.ai_progress = trail.finish(ok=False, detail=str(exc))
                    raise
                pending = result.pop("_pending", None)
                public = {k: v for k, v in result.items() if k != "_pending"}
                with bound.lock:
                    bound.last_fab_report = public
                    bound.ai_progress = public.get("progress") or trail.as_dict()
                    if result.get("ok") and pending is not None:
                        bound.pending_proposal = pending
                status = 200 if result.get("ok") else 400
                return self._json(result, status)
            if route == "/api/proposal-preview":
                from .design_session import DesignTranscript
                from .proposal_apply import preview_transcript_apply
                from .transcript_browser import load_design_transcript

                name = body.get("transcript") or body.get("name")
                if not name:
                    raise EditorError("transcript name required")
                loaded = load_design_transcript(str(name), workspace=self.workspace)
                if not loaded.get("ok"):
                    return self._json(loaded, 404)
                transcript = DesignTranscript.model_validate(
                    {k: v for k, v in loaded.items() if k not in {"ok", "name", "path"}}
                )
                result = preview_transcript_apply(
                    self.session,
                    transcript,
                    workspace=self.workspace,
                    transcript_name=str(name),
                    call_indices=body.get("call_indices"),
                    force=bool(body.get("force") or False),
                )
                pending = result.pop("_pending", None)
                if result.get("ok") and pending is not None:
                    self.pending_proposal = pending
                status = 200 if result.get("ok") else 400
                return self._json(result, status)
            if route == "/api/apply-revise":
                result = self.design.apply_revise(
                    fast=True,
                    record_cycle=True,
                )
                result["physical_validation"] = False
                status = 200 if result.get("ok") or result.get("actions") else 200
                return self._json(result, status)
            if route == "/api/proposal-apply":
                from .proposal_apply import commit_proposal
                from .studio_progress import ProgressTrail

                bound = self._studio()
                pending = self.pending_proposal
                if pending is None:
                    return self._json({"ok": False, "error": "no pending proposal"}, 400)
                if body.get("proposal_id") and body["proposal_id"] != pending.proposal_id:
                    return self._json({"ok": False, "error": "proposal_id mismatch"}, 400)
                with bound.lock:
                    if (bound.ai_progress or {}).get("status") == "running":
                        return self._json(
                            {
                                "ok": False,
                                "error": "another AI operation is already running",
                                "progress": bound.ai_progress,
                                "physical_validation": False,
                            },
                            409,
                        )
                    trail = ProgressTrail(
                        "apply",
                        on_update=lambda payload: setattr(bound, "ai_progress", payload),
                    )
                    bound.ai_progress = trail.as_dict()
                trail.begin("digest_check", "Checking proposal digests…")
                trail.complete("digest_check", detail=f"proposal_id={pending.proposal_id[:10]}…")
                trail.begin("replace_assembly", "Applying replace_assembly…")
                result = commit_proposal(self.session, pending)
                if result.get("ok"):
                    trail.complete("replace_assembly", detail="committed")
                    self.pending_proposal = None
                    trail.begin("done", "Apply finished")
                    trail.complete("done")
                    result["progress"] = trail.finish(ok=True)
                else:
                    trail.fail(
                        "replace_assembly",
                        detail=str(result.get("error") or "apply failed"),
                    )
                    result["progress"] = trail.finish(
                        ok=False, detail=str(result.get("error") or "apply failed")
                    )
                bound.ai_progress = result["progress"]
                result.setdefault("physical_validation", False)
                status = 200 if result.get("ok") else 409
                return self._json(result, status)
            if route == "/api/proposal-reject":
                pending = self.pending_proposal
                if pending is None:
                    return self._json({"ok": True, "pending": False, "rejected": False})
                if body.get("proposal_id") and body["proposal_id"] != pending.proposal_id:
                    return self._json({"ok": False, "error": "proposal_id mismatch"}, 400)
                self.pending_proposal = None
                return self._json(
                    {
                        "ok": True,
                        "pending": False,
                        "rejected": True,
                        "proposal_id": pending.proposal_id,
                    }
                )
            if route == "/api/procedure":
                from .procedure import instruction_stream

                return self._json({"ok": True, **instruction_stream(self.session.assembly)})
            if route == "/api/reparam":
                return self._json(
                    {
                        "ok": True,
                        **self.session.rebuild_instance(
                            body["instance_id"], body.get("parameters") or {}
                        ),
                    }
                )
            if route == "/api/mate":
                # Every argument the session's mate takes is forwarded. It used
                # to pass only offset and roll, which silently dropped `joint`,
                # `limits`, `slide_m` and `role` -- so a mate made through the
                # studio was always fixed, and a driven mechanism could not be
                # expressed through the interface at all. The design layer had
                # supported joints the whole time; nothing could reach them.
                slide = body.get("slide_m") or (0.0, 0.0)
                limits = body.get("limits") or (0.0, 0.0)
                self.session.mate(
                    body["child"],
                    body["child_port"],
                    body["parent"],
                    body["parent_port"],
                    offset_m=float(body.get("offset_m") or 0.0),
                    roll_deg=float(body.get("roll_deg") or 0.0),
                    slide_m=(float(slide[0]), float(slide[1])),
                    joint=str(body.get("joint") or "fixed"),
                    joint_axis=str(body.get("joint_axis") or "z"),
                    limits=(float(limits[0]), float(limits[1])),
                    role=str(body.get("role") or "tree"),
                )
                return self._json({"ok": True})
            if route == "/api/mate-intent":
                from .mating import explain_intents, mate_semantic

                if not body:
                    return self._json({"ok": True, "intents": explain_intents()})
                slide = body.get("slide_m") or (0.0, 0.0)
                limits = body.get("limits") or (0.0, 0.0)
                outcome = mate_semantic(
                    self.session,
                    body["child"],
                    body["parent"],
                    body["intent"],
                    child_port=body.get("child_port"),
                    parent_port=body.get("parent_port"),
                    offset_m=float(body.get("offset_m") or 0.0),
                    roll_deg=float(body.get("roll_deg") or 0.0),
                    slide_m=(float(slide[0]), float(slide[1])),
                    joint=str(body.get("joint") or "fixed"),
                    joint_axis=str(body.get("joint_axis") or "z"),
                    limits=(float(limits[0]), float(limits[1])),
                    revert_on_fault=bool(body.get("revert_on_fault", True)),
                )
                return self._json({"ok": outcome.passed, **outcome.as_dict()})
            if route == "/api/unmate":
                self.session.unmate(body["instance_id"])
                return self._json({"ok": True})
            if route == "/api/remove":
                self.session.remove(body["instance_id"])
                return self._json({"ok": True})
            if route == "/api/duplicate":
                return self._json(
                    {"ok": True, "instance_id": self.session.duplicate(body["instance_id"])}
                )
            if route == "/api/rename":
                self.session.rename(body.get("name", ""))
                return self._json({"ok": True})
            if route == "/api/pose":
                from .motion import set_pose

                value = set_pose(
                    self.session.assembly,
                    body["instance_id"],
                    float(body["value"]),
                )
                self.session.revision += 1
                return self._json({"ok": True, "pose": value})
            if route == "/api/simulate-motion":
                from .articulated import (
                    resolve_drive_targets,
                    simulate_drop,
                    simulate_motion,
                    trajectory_deltas,
                )

                assembly = self.session.assembly
                if not assembly.instances:
                    raise EditorError("add parts before simulating")
                mode = body.get("mode", "drive")
                duration_s = float(body.get("duration_s", 2.0))
                frame_rate = float(body.get("frame_rate", 20.0))
                # Studio wants interactive playback: fewer collision samples,
                # 20 Hz frames, sparse pose deltas, smooth command profile.
                auto_stroked = False
                if mode == "drop":
                    result = simulate_drop(
                        assembly,
                        duration_s=duration_s,
                        frame_rate=frame_rate,
                        samples=int(body.get("samples", 3000)),
                    )
                else:
                    targets, auto_stroked = resolve_drive_targets(
                        assembly,
                        body.get("targets") or {},
                        auto_stroke=bool(body.get("auto_stroke", True)),
                    )
                    result = simulate_motion(
                        assembly,
                        targets,
                        duration_s=duration_s,
                        frame_rate=frame_rate,
                        samples=int(body.get("samples", 3000)),
                        profile=str(body.get("profile") or "smooth"),
                    )
                payload = result.as_dict(include_trajectory=False)
                payload["frames"] = trajectory_deltas(assembly, result.trajectory, sparse=True)
                payload["frame_interval_s"] = result.trajectory.frame_interval_s
                payload["mode"] = mode
                payload["sparse"] = True
                payload["auto_stroked"] = auto_stroked
                return self._json({"ok": True, **payload})
            if route == "/api/set-parameter":
                from .parameters import rebuild

                report = rebuild(
                    self.session.assembly,
                    {str(body["name"]): float(body["value"])},
                )
                if report.errors:
                    return self._json({"ok": False, "error": "; ".join(report.errors)}, 400)
                self.session._touch()
                return self._json({"ok": True, **report.as_dict()})
            if route == "/api/undo":
                self.session.undo()
                return self._json({"ok": True})
            if route == "/api/redo":
                self.session.redo()
                return self._json({"ok": True})
            if route == "/api/clear":
                self.session.clear()
                return self._json({"ok": True})
            if route == "/api/load-sample":
                loaded = EditSession.from_sample(body["name"])
                self.session.assembly = loaded.assembly
                self.session.revision += 1
                self.session._reset_history()
                return self._json({"ok": True})
            if route == "/api/open-library":
                from .thumbnails import LIBRARY_COMPOUNDS, PACKAGED_LIBRARY_DIR

                compound_id = str(body.get("id") or "")
                match = next(
                    (item for item in LIBRARY_COMPOUNDS if item["id"] == compound_id),
                    None,
                )
                if match is None:
                    raise EditorError(
                        f"unknown library compound {compound_id!r}; "
                        f"expected {[item['id'] for item in LIBRARY_COMPOUNDS]}"
                    )
                target = PACKAGED_LIBRARY_DIR / match["document_file"]
                if not target.is_file():
                    raise EditorError(
                        f"library compound {compound_id!r} is not packaged; "
                        "run: python -m physical_agent generate-thumbs"
                    )
                document = load_document(target)
                self.session.assembly = document.assembly
                self.session.revision += 1
                self.session._reset_history()
                return self._json(
                    {
                        "ok": True,
                        "id": compound_id,
                        "name": document.assembly.name,
                        "document_id": document.document_id,
                        "content_sha256": document.content_sha256,
                    }
                )
            if route == "/api/list-documents":
                return self._json(
                    {
                        "ok": True,
                        "documents": list_document_summaries(self.workspace),
                    }
                )
            if route == "/api/load":
                document_id = body.get("document_id") or body.get("name")
                path_value = body.get("path")
                if path_value:
                    target = self._workspace_file(path_value)
                elif document_id:
                    target = self._workspace_file(self.workspace / "designs" / f"{document_id}.json")
                else:
                    raise EditorError("document_id or path is required")
                if not target.is_file():
                    raise EditorError(f"design document not found: {target}")
                document = load_document(target)
                self.session.assembly = document.assembly
                self.session.revision += 1
                self.session._reset_history()
                return self._json(
                    {
                        "ok": True,
                        "document_id": document.document_id,
                        "name": document.assembly.name,
                        "content_sha256": document.content_sha256,
                        "path": str(target),
                    }
                )
            if route == "/api/import-step":
                position = body.get("position_m") or (0.0, 0.0, 0.0)
                rotation = body.get("rotation_deg") or (0.0, 0.0, 0.0)
                instance_id = self.session.import_step(
                    str(self._workspace_file(body["path"])),
                    instance_id=body.get("instance_id"),
                    part_id=body.get("part_id"),
                    position_m=(
                        float(position[0]),
                        float(position[1]),
                        float(position[2]),
                    ),
                    rotation_deg=(
                        float(rotation[0]),
                        float(rotation[1]),
                        float(rotation[2]),
                    ),
                )
                return self._json({"ok": True, "instance_id": instance_id})
            if route == "/api/upload-step":
                import base64
                import hashlib
                import re

                filename = str(body.get("filename") or "upload.step")
                stem = Path(filename).stem
                safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", stem).strip("._") or "upload"
                data_url = body.get("data_url") or ""
                raw_b64 = body.get("content_base64")
                if data_url:
                    marker = "base64,"
                    if marker not in data_url:
                        raise EditorError("upload must be a base64 data URL")
                    payload = base64.b64decode(data_url.split(marker, 1)[1])
                elif raw_b64:
                    payload = base64.b64decode(raw_b64)
                else:
                    raise EditorError("data_url or content_base64 is required")
                if not payload:
                    raise EditorError("Geometry upload is empty")
                target_dir = self.workspace / "artifacts" / "imports"
                target_dir.mkdir(parents=True, exist_ok=True)
                digest = hashlib.sha256(payload).hexdigest()[:12]
                suffix = ".stl" if Path(filename).suffix.lower() == ".stl" else ".step"
                target = target_dir / f"{safe}_{digest}{suffix}"
                target.write_bytes(payload)
                position = body.get("position_m") or (0.0, 0.0, 0.0)
                rotation = body.get("rotation_deg") or (0.0, 0.0, 0.0)
                instance_id = self.session.import_step(
                    str(target),
                    instance_id=body.get("instance_id"),
                    part_id=body.get("part_id") or safe,
                    position_m=(
                        float(position[0]),
                        float(position[1]),
                        float(position[2]),
                    ),
                    rotation_deg=(
                        float(rotation[0]),
                        float(rotation[1]),
                        float(rotation[2]),
                    ),
                )
                part = self.session._instance(instance_id).part
                return self._json(
                    {
                        "ok": True,
                        "instance_id": instance_id,
                        "path": str(target),
                        "source_sha256": part.parameters.get("source_sha256"),
                        "display_triangle_count": (
                            part.display_mesh.triangle_count if part.display_mesh is not None else 0
                        ),
                    }
                )
            if route == "/api/export-step":
                from .cad_export import export_assembly_step

                if not self.session.assembly.instances:
                    raise EditorError("design is empty")
                slug = (
                    "".join(
                        c if c.isalnum() else "_" for c in self.session.assembly.name.lower()
                    ).strip("_")
                    or "untitled"
                )
                target = self.workspace / "artifacts" / "exports" / f"{slug}.step"
                result = export_assembly_step(self.session.assembly, target)
                return self._json(result)
            if route == "/api/export-dxf":
                from .cad_export import export_assembly_dxf

                if not self.session.assembly.instances:
                    raise EditorError("design is empty")
                slug = (
                    "".join(
                        c if c.isalnum() else "_" for c in self.session.assembly.name.lower()
                    ).strip("_")
                    or "untitled"
                )
                target = self.workspace / "artifacts" / "exports" / f"{slug}.dxf"
                result = export_assembly_dxf(self.session.assembly, target)
                return self._json(result)
            if route == "/api/device-package/export":
                import re
                from urllib.parse import quote
                from .device_package import (
                    DEFAULT_PRIVATE_LICENSE,
                    PACKAGE_EXTENSION,
                    export_device_package,
                    read_device_package_contents,
                )
                from .device_package_page import package_store_dir, record_package_in_index

                assembly = self.session.assembly
                if not assembly.instances:
                    raise EditorError("design is empty")
                raw_id = str(body.get("package_id") or assembly.id or assembly.name or "device_package")
                safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_id).strip("._") or "device_package"
                store = package_store_dir(self.session_workspace)
                out_path = store / f"{safe_id}{PACKAGE_EXTENSION}"
                author_name = str(body.get("author_name") or "").strip()
                author = {"name": author_name} if author_name else None
                licenses = {
                    "hardware": str(body.get("license_hardware") or DEFAULT_PRIVATE_LICENSE).strip(),
                    "software": str(body.get("license_software") or DEFAULT_PRIVATE_LICENSE).strip(),
                    "documentation": str(body.get("license_documentation") or DEFAULT_PRIVATE_LICENSE).strip(),
                }
                raw_tags = body.get("tags")
                if isinstance(raw_tags, str):
                    tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
                elif isinstance(raw_tags, list):
                    tags = [str(t).strip() for t in raw_tags if str(t).strip()]
                else:
                    tags = []
                result = export_device_package(
                    assembly,
                    out_path,
                    package_id=safe_id,
                    title=(str(body.get("title") or "").strip() or None),
                    description=(str(body.get("description") or "").strip() or None),
                    version=(str(body.get("version") or "0.1.0").strip() or "0.1.0"),
                    author=author,
                    licenses=licenses,
                    tags=tags,
                    note=(str(body.get("note") or "").strip() or None),
                )
                contents = read_device_package_contents(out_path)
                manifest = contents.get("manifest")
                if manifest is not None:
                    record_package_in_index(
                        self.session_workspace,
                        manifest=manifest,
                        archive_path=out_path,
                        origin="published",
                    )
                pkg_q = quote(str(result["package_id"]))
                return self._json(
                    {
                        **result,
                        "page_url": f"/package?id={pkg_q}",
                        "download_url": f"/api/device-package/download?id={pkg_q}",
                        "visibility": "private",
                    }
                )
            if route == "/api/device-package/import":
                import base64
                import hashlib
                import re
                import shutil
                from urllib.parse import quote
                from .device_package import PACKAGE_EXTENSION, import_device_package
                from .device_package_page import package_store_dir, record_package_in_index

                filename = str(body.get("filename") or "import.fdev.zip")
                stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(filename).stem).strip("._") or "import"
                data_url = body.get("data_url") or ""
                raw_b64 = body.get("content_base64")
                if data_url:
                    marker = "base64,"
                    if marker not in data_url:
                        raise EditorError("upload must be a base64 data URL")
                    payload = base64.b64decode(data_url.split(marker, 1)[1])
                elif raw_b64:
                    payload = base64.b64decode(raw_b64)
                else:
                    raise EditorError("data_url or content_base64 is required")
                if not payload:
                    raise EditorError("device package upload is empty")

                store = package_store_dir(self.session_workspace)
                uploads_dir = store / "uploads"
                uploads_dir.mkdir(parents=True, exist_ok=True)
                digest12 = hashlib.sha256(payload).hexdigest()[:12]
                uploaded_path = uploads_dir / f"{stem}_{digest12}{PACKAGE_EXTENSION}"
                uploaded_path.write_bytes(payload)

                run_checks = True if "run_checks" not in body else bool(body.get("run_checks"))
                imported = import_device_package(uploaded_path, run_checks=run_checks)
                try:
                    if not imported.report.ok or imported.manifest is None or imported.assembly is None:
                        faults = [f.model_dump(mode="json") for f in imported.report.faults]
                        uploaded_path.unlink(missing_ok=True)
                        return self._json(
                            {
                                "ok": False,
                                "error": "; ".join(f["detail"] for f in faults) or "device package validation failed",
                                "faults": faults,
                                "validation": imported.report.validation.as_dict(),
                                "physical_validation": False,
                            },
                            400,
                        )
                    safe_pkg_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", imported.manifest.package_id).strip("._") or "imported"
                    stored_zip = store / f"{safe_pkg_id}{PACKAGE_EXTENSION}"
                    if uploaded_path.resolve() != stored_zip.resolve():
                        shutil.move(str(uploaded_path), str(stored_zip))
                    self.session.assembly = imported.assembly
                    self.session.revision += 1
                    self.session._reset_history()
                    imp_dict = imported.as_dict()
                    record_package_in_index(
                        self.session_workspace,
                        manifest=imported.manifest,
                        archive_path=stored_zip,
                        origin="imported",
                        import_report=imp_dict,
                    )
                    pkg_q = quote(imported.manifest.package_id)
                    return self._json(
                        {
                            "ok": True,
                            "package_id": imported.manifest.package_id,
                            "package_sha256": imported.manifest.package_sha256,
                            "assembly_id": imported.assembly.id,
                            "assembly_name": imported.assembly.name,
                            "instance_count": len(imported.assembly.instances),
                            "page_url": f"/package?id={pkg_q}",
                            "download_url": f"/api/device-package/download?id={pkg_q}",
                            "validation": imp_dict["validation"],
                            "evidence_diff": imp_dict["evidence_diff"],
                            "recomputed_checks": imp_dict["recomputed_checks"],
                            "physical_validation": imported.manifest.evidence.physical_validation,
                        }
                    )
                finally:
                    if imported.extract_dir is not None:
                        shutil.rmtree(imported.extract_dir, ignore_errors=True)
            if route == "/api/device-package/fork":
                import re
                from urllib.parse import quote
                from .device_package import (
                    DEFAULT_PRIVATE_LICENSE,
                    PACKAGE_EXTENSION,
                    fork_device_package,
                    read_device_package_contents,
                )
                from .device_package_page import (
                    package_store_dir,
                    record_package_in_index,
                    resolve_local_package,
                    resolve_package_any,
                )

                source_id = str(body.get("source_package_id") or "").strip() or None
                source_zip, _, _ = resolve_package_any(self.session_workspace, self.studio_root, source_id)
                if source_zip is None:
                    raise EditorError(f"source package not found: {source_id or '(none)'}")
                raw_new_id = str(body.get("new_package_id") or "").strip()
                clean_new_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_new_id).strip("._")
                if not clean_new_id:
                    raise EditorError("new_package_id is required")
                out_zip = package_store_dir(self.session_workspace) / f"{clean_new_id}{PACKAGE_EXTENSION}"
                author_name = str(body.get("author_name") or "").strip()
                author = {"name": author_name} if author_name else None
                licenses = None
                if any(body.get(k) for k in ("license_hardware", "license_software", "license_documentation")):
                    licenses = {
                        "hardware": str(body.get("license_hardware") or DEFAULT_PRIVATE_LICENSE),
                        "software": str(body.get("license_software") or DEFAULT_PRIVATE_LICENSE),
                        "documentation": str(body.get("license_documentation") or DEFAULT_PRIVATE_LICENSE),
                    }
                fork_res = fork_device_package(
                    source_zip,
                    out_zip,
                    new_package_id=clean_new_id,
                    version=str(body.get("version") or "0.1.0"),
                    title=(str(body.get("title") or "").strip() or None),
                    author=author,
                    licenses=licenses,
                    note=str(body.get("note") or "Forked device package"),
                )
                contents = read_device_package_contents(out_zip)
                manifest = contents.get("manifest")
                if manifest is not None:
                    record_package_in_index(
                        self.session_workspace,
                        manifest=manifest,
                        archive_path=out_zip,
                        origin="forked",
                    )
                pkg_q = quote(str(fork_res["package_id"]))
                return self._json(
                    {
                        **fork_res,
                        "page_url": f"/package?id={pkg_q}",
                        "download_url": f"/api/device-package/download?id={pkg_q}",
                    }
                )
            if route == "/api/analyse-printability":
                instance_id = body.get("instance_id") or None
                if isinstance(instance_id, str) and not instance_id.strip():
                    instance_id = None
                stamp = True if "stamp" not in body else bool(body.get("stamp"))
                result = self.design.analyse_printability(
                    instance_id=instance_id,
                    profile=body.get("profile"),
                    stamp=stamp,
                )
                return self._json(result)
            if route == "/api/add-subassembly":
                position = body.get("position_m") or (0.0, 0.0, 0.0)
                rotation = body.get("rotation_deg") or (0.0, 0.0, 0.0)
                instance_id = self.session.add_subassembly(
                    str(self._workspace_file(body["path"])),
                    instance_id=body.get("instance_id"),
                    module_id=body.get("module_id"),
                    position_m=(
                        float(position[0]),
                        float(position[1]),
                        float(position[2]),
                    ),
                    rotation_deg=(
                        float(rotation[0]),
                        float(rotation[1]),
                        float(rotation[2]),
                    ),
                )
                return self._json({"ok": True, "instance_id": instance_id})
            if route == "/api/add-constraint":
                return self._json(
                    self.session.add_constraint(
                        body["kind"],
                        body["a"],
                        b=body.get("b"),
                        value_m=body.get("value_m"),
                        tolerance_m=float(body.get("tolerance_m") or 1e-4),
                        constraint_id=body.get("constraint_id"),
                        solve=bool(body.get("solve", True)),
                    )
                )
            if route == "/api/pad-rectangle":
                from .features import (
                    Feature,
                    PartDesign,
                    build_part_design,
                    save_part_design,
                )
                from .sketch_constraints import constrained_rectangle

                width_m = float(body.get("width_m") or 0.0)
                height_m = float(body.get("height_m") or 0.0)
                depth_m = float(body.get("depth_m") or 0.0)
                if width_m <= 0 or height_m <= 0 or depth_m <= 0:
                    raise EditorError("width_m, height_m and depth_m must be positive")
                part_id = str(body.get("part_id") or "custom_pad")
                sketch = constrained_rectangle(part_id, width_m, height_m)
                design = PartDesign(
                    id=part_id,
                    name=str(body.get("name") or part_id),
                    constrained_sketches=[sketch],
                    features=[
                        Feature(
                            id="pad",
                            kind="pad",
                            sketch=part_id,
                            depth_m=depth_m,
                        )
                    ],
                )
                problems = design.validate_tree()
                if problems:
                    raise EditorError("; ".join(problems))
                part, report = build_part_design(design)
                if part is None:
                    raise EditorError(report.failure or "build failed")
                save_part_design(self.session.assembly, design)
                position = body.get("position_m") or (0.0, 0.0, 0.0)
                instance_id = self.session.add_imported(
                    part,
                    position_m=(
                        float(position[0]),
                        float(position[1]),
                        float(position[2]),
                    ),
                )
                return self._json(
                    {
                        "ok": True,
                        "instance_id": instance_id,
                        "solve": sketch.last_solve,
                        **report.as_dict(),
                        "design": design.as_dict(),
                    }
                )
            if route == "/api/model-custom-part":
                from .features import (
                    PartDesign,
                    build_part_design,
                    save_part_design,
                )

                design = PartDesign.model_validate(
                    {
                        "id": body["part_id"],
                        "name": body.get("name") or body["part_id"],
                        "material": body.get("material") or "6061-T6 aluminium",
                        "sketches": body.get("sketches") or [],
                        "constrained_sketches": body.get("constrained_sketches") or [],
                        "features": body.get("features") or [],
                    }
                )
                problems = design.validate_tree()
                if problems:
                    raise EditorError("; ".join(problems))
                part, report = build_part_design(design)
                if part is None:
                    raise EditorError(report.failure or "build failed")
                save_part_design(self.session.assembly, design)
                instance_id = None
                if body.get("place", True):
                    position = body.get("position_m") or (0.0, 0.0, 0.0)
                    instance_id = self.session.add_imported(
                        part,
                        position_m=(
                            float(position[0]),
                            float(position[1]),
                            float(position[2]),
                        ),
                    )
                return self._json(
                    {
                        "ok": True,
                        "instance_id": instance_id,
                        **report.as_dict(),
                        "design": design.as_dict(),
                    }
                )
            if route == "/api/solve-sketch":
                from .sketch_constraints import ConstrainedSketch, solve_sketch

                sketch = ConstrainedSketch.model_validate(body["sketch"])
                report = solve_sketch(sketch, iterations=int(body.get("iterations") or 48))
                return self._json(
                    {
                        "ok": report.passed,
                        "sketch": sketch.as_dict(),
                        "report": report.as_dict(),
                    }
                )
            if route == "/api/solve-constraints":
                return self._json(
                    {
                        "ok": True,
                        **self.session.solve_all_constraints(
                            iterations=int(body.get("iterations") or 8)
                        ),
                    }
                )
            if route == "/api/list-constraints":
                return self._json({"ok": True, "constraints": self.session.list_constraints()})
            if route == "/api/projects":
                from .project import list_projects

                return self._json({"ok": True, "projects": list_projects(self.workspace)})
            if route == "/api/project-compare":
                from .project import ProjectSession, load_project, project_root

                project_id = body["project_id"]
                workspace = self.workspace
                path = self._workspace_file(project_root(workspace) / f"{project_id}.json")
                before_id, after_id = body["before_id"], body["after_id"]
                for document_id in (before_id, after_id):
                    self._workspace_file(workspace / "designs" / f"{document_id}.json")
                session = ProjectSession(load_project(path), workspace)
                return self._json(session.compare(before_id, after_id))
            if route == "/api/snapshot":
                import base64

                data_url = body.get("data_url") or ""
                marker = "base64,"
                if marker not in data_url:
                    raise EditorError("snapshot must be a base64 data URL")
                payload = base64.b64decode(data_url.split(marker, 1)[1])
                target = self.workspace / "artifacts" / "snapshots"
                target.mkdir(parents=True, exist_ok=True)
                slug = (
                    "".join(
                        c if c.isalnum() else "_" for c in self.session.assembly.name.lower()
                    ).strip("_")
                    or "untitled"
                )
                path = target / f"{slug}.png"
                path.write_bytes(payload)
                return self._json({"ok": True, "path": str(path), "bytes": len(payload)})
            if route == "/api/save":
                name = body.get("name") or self.session.assembly.name
                self.session.rename(name)
                slug = (
                    "".join(
                        character if character.isalnum() else "_" for character in name.lower()
                    ).strip("_")
                    or "untitled"
                )
                document = new_document(
                    self.session.assembly,
                    document_id=slug,
                    author="franklin-studio",
                )
                path = save_document(document, self.workspace)
                return self._json(
                    # The slug is the document's identity and the client needs
                    # it to reopen what it just saved. Returning only the path
                    # left a caller no way to name the design again.
                    {
                        "ok": True,
                        "path": str(path),
                        "document_id": slug,
                        "name": self.session.assembly.name,
                        "sha256": document.content_sha256[:12],
                    }
                )
        except EditorError as exc:
            return self._json({"error": str(exc)}, 400)
        except KeyError as exc:
            return self._json({"error": f"missing field {exc}"}, 400)
        except Exception as exc:  # pragma: no cover - surfaced to the user
            return self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)
        self._json({"error": "not found"}, 404)

    # -- rendered pages ----------------------------------------------------- #

    def _reference_page(self, slug: str | None = None) -> bytes:
        """Serve the docs library under ``docs/library/``.

        ``/reference`` is the index; ``/reference/<slug>`` is one page.
        Markdown in ``docs/library/`` is the source of truth — do not maintain
        a hardcoded parallel copy here.
        """

        from .doc_render import (
            render_library_index,
            render_library_page,
            wrap_docs_shell,
        )

        if not slug:
            body = wrap_docs_shell(
                title="Docs library",
                body=render_library_index(),
                active=None,
                footnote=(
                    "<p class='note'>Source: <code>docs/library/</code> "
                    "(TOC in <code>manifest.md</code>).</p>"
                ),
            )
            return _simple_page("Docs library", body, wide=True)

        try:
            title, article, source_name = render_library_page(slug)
        except FileNotFoundError:
            body = wrap_docs_shell(
                title="Not found",
                body=(
                    "<div class='doc'><h1>Not found</h1>"
                    f"<p class='lede'>No docs page for "
                    f"<code>{html.escape(slug)}</code>. "
                    "<a href='/reference'>Back to the library</a>.</p></div>"
                ),
                active=None,
            )
            return _simple_page("Docs · not found", body, wide=True)

        footnote = (
            f"<p class='note'>Source: <code>{html.escape(source_name)}</code> "
            "under <code>docs/library/</code>.</p>"
        )
        body = wrap_docs_shell(
            title=title,
            body=article,
            active=slug,
            footnote=footnote,
        )
        return _simple_page(f"Docs · {title}", body, wide=True)

    def _guide_page(self) -> bytes:
        assembly = self.session.assembly
        if not assembly.instances:
            return _simple_page("Build guide", "<h1>Build guide</h1><p>The design is empty.</p>")
        text = build_guide_markdown(assembly, plan_build(assembly))
        return _simple_page("Build guide", f"<h1>Build guide</h1><pre>{html.escape(text)}</pre>")

    def _shopping_page(self) -> bytes:
        from .sourcing import shopping_list_markdown

        assembly = self.session.assembly
        if not assembly.instances:
            return _simple_page(
                "Shopping list",
                "<h1>Shopping list</h1><p>The design is empty.</p>",
            )
        text = shopping_list_markdown(assembly)
        return _simple_page(
            "Shopping list",
            f"<h1>Shopping list</h1>"
            f"<p class='lede'>Type these into McMaster, MISUMI, or an "
            f"equivalent search. No prices or checkout.</p>"
            f"<pre>{html.escape(text)}</pre>",
        )

    def _fabrication_page(self) -> bytes:
        from .fabrication import write_fabrication_package

        assembly = self.session.assembly
        if not assembly.instances:
            return _simple_page(
                "Fabrication",
                "<h1>Fabrication</h1><p>The design is empty.</p>",
            )
        result = write_fabrication_package(assembly, self.workspace / "artifacts" / "fabrication")
        from .fabrication import build_fabrication_package

        text = build_fabrication_package(assembly).to_markdown()
        listing = "".join(
            f"<li><code>{html.escape(name)}</code></li>" for name in result["written_files"]
        )
        return _simple_page(
            "Fabrication",
            f"<h1>Fabrication package</h1><pre>{html.escape(text)}</pre>"
            f"<h2>Written to <code>{html.escape(result['output_dir'])}</code></h2>"
            f"<ul>{listing}</ul>",
        )

    def _physics_page(self) -> bytes:
        """Dynamics, manufacture and supply — the checks that block a build.

        Separate from Evidence because these ask a different question. Evidence
        is "how good are the numbers"; this is "what does the machine do, and
        can anybody make it". A design can be impeccably sourced and still
        resonate, still be unmakeable, and still contain a part nobody sells.
        """

        from .dfm import dfm_reviews, fabricated_instances
        from .lifecycle import check_supply
        from .scene_report import describe_scene
        from .vibro_acoustics import LOSS_FACTOR

        assembly = self.session.assembly
        if not assembly.instances:
            return _simple_page("Physics", "<h1>Physics</h1><p>The design is empty.</p>")

        def _pill(ok: bool | None) -> str:
            if ok is None:
                return "<span class='pill'>not run</span>"
            return ("<span class='pill pass'>OK</span>" if ok
                    else "<span class='pill fail'>ATTENTION</span>")

        blocks: list[str] = []

        # -- scene ------------------------------------------------------ #
        scene = describe_scene(assembly)
        rendered = ", ".join(
            f"{count} {html.escape(kind)}"
            for kind, count in sorted(scene.render_summary.items())
        )
        anomalies = "".join(
            f"<tr><td><code>{html.escape(item.code)}</code></td>"
            f"<td>{html.escape(', '.join(item.instances))}</td>"
            f"<td>{html.escape(item.detail)}</td>"
            f"<td class='lim'>{html.escape(item.look_at)}</td></tr>"
            for item in scene.anomalies[:20]
        )
        blocks.append(
            "<h2 id='scene'>What it looks like</h2>"
            f"<p class='note'>{html.escape(scene.narrative().splitlines()[0])}<br>"
            f"Rendered as: {rendered}.</p>"
            + (
                "<table class='ref'><thead><tr><th>Code</th><th>Instances</th>"
                "<th>Detail</th><th>Look at</th></tr></thead>"
                f"<tbody>{anomalies}</tbody></table>"
                if anomalies
                else f"<p class='note'>{_pill(True)} Nothing looks out of place.</p>"
            )
        )

        # -- manufacture ------------------------------------------------ #
        reviews = dfm_reviews(assembly)
        fabricated = fabricated_instances(assembly)
        rows = "".join(
            f"<tr><td>{html.escape(name)}</td>"
            f"<td>{html.escape(str((review or {}).get('process') or ''))}</td>"
            f"<td>{_pill(bool((review or {}).get('passed')))}</td>"
            f"<td class='lim'>{html.escape(', '.join((review or {}).get('codes') or []))}</td>"
            "</tr>"
            for name, review in sorted(reviews.items())
        )
        unreviewed = sorted(set(fabricated) - set(reviews))
        blocks.append(
            "<h2 id='manufacture'>Can it be made</h2>"
            + (
                "<table class='ref'><thead><tr><th>Part</th><th>Process</th>"
                "<th></th><th>Findings</th></tr></thead>"
                f"<tbody>{rows}</tbody></table>"
                if rows
                else "<p class='note'>No part has been screened for a process yet.</p>"
            )
            + (
                "<p class='note'>Fabricated but never screened: "
                + html.escape(", ".join(unreviewed))
                + ". Nobody having looked is not the same as no problem.</p>"
                if unreviewed
                else ""
            )
        )

        # -- supply ----------------------------------------------------- #
        supply = check_supply(assembly)
        blocking = supply.get("blocking") or []
        unchecked = supply.get("unchecked") or []
        blocks.append(
            "<h2 id='supply'>Can it be bought</h2>"
            f"<p class='note'>{_pill(not blocking)} "
            f"{html.escape(str(supply.get('detail') or ''))}</p>"
            + (
                "<p class='note'>Unobtainable: <b>"
                + html.escape(", ".join(blocking))
                + "</b></p>"
                if blocking
                else ""
            )
            + (
                f"<p class='note lim'>{len(unchecked)} part(s) never checked. "
                "Franklin queries no distributor; this holds what somebody "
                "found out.</p>"
                if unchecked
                else ""
            )
        )

        # -- dynamics --------------------------------------------------- #
        damping = "".join(
            f"<tr><td>{html.escape(name)}</td><td>{factor:.3f}</td>"
            f"<td>{1.0 / factor:.0f}</td></tr>"
            for name, factor in sorted(LOSS_FACTOR.items(), key=lambda kv: kv[1])
        )
        blocks.append(
            "<h2 id='dynamics'>Dynamics</h2>"
            "<p class='note'>A frame whose first bending mode lands on a drive "
            "harmonic shakes itself apart while every static check reads fine. "
            "Modal frequencies come from <code>check_modes</code>; how much a "
            "mode amplifies, and therefore how far an excitation must stay "
            "away, comes from its damping.</p>"
            "<table class='ref'><thead><tr><th>Structure</th>"
            "<th>Loss factor</th><th>Q</th></tr></thead>"
            f"<tbody>{damping}</tbody></table>"
            "<p class='note lim'>Undamped modal solves locate resonances only. "
            "Rotor tones are exact from blade passage; sound level is an "
            "estimate with several dB of scatter.</p>"
        )

        return _simple_page(
            "Physics",
            "<h1>Physics and manufacture</h1>"
            "<p class='lede'>What the machine does, and whether anybody can "
            "make and buy it. Evidence asks how good the numbers are; this asks "
            "what they say.</p>"
            "<p class='note'><a href='#scene'>Scene</a> &middot; "
            "<a href='#manufacture'>Manufacture</a> &middot; "
            "<a href='#supply'>Supply</a> &middot; "
            "<a href='#dynamics'>Dynamics</a></p>"
            + "".join(blocks),
            wide=True,
        )

    def _evidence_page(self, subject: str = "", quantity: str = "") -> bytes:
        """What the design's numbers rest on, in one place.

        Three questions that are really one: how good does the evidence need to
        be for the stage this design is at, what has actually been measured
        against what was predicted, and — for any single number — where did it
        come from. Answering them separately meant nobody answered them.
        """

        from .ledger import ledger_summary
        from .maturity import STAGES, evaluate_maturity

        assembly = self.session.assembly
        if not assembly.instances:
            return _simple_page(
                "Evidence", "<h1>Evidence</h1><p>The design is empty.</p>"
            )

        def _pill(passed: bool | None) -> str:
            if passed is None:
                return "<span class='pill'>n/a</span>"
            return (
                "<span class='pill pass'>OK</span>"
                if passed
                else "<span class='pill fail'>ATTENTION</span>"
            )

        blocks: list[str] = []

        # -- maturity ladder ------------------------------------------- #
        rows = []
        for stage in STAGES:
            report = evaluate_maturity(assembly, stage)  # type: ignore[arg-type]
            rows.append(
                f"<tr><td><b>{stage}</b></td>"
                f"<td>{_pill(report.passed)}</td>"
                f"<td>{len(report.satisfied)}</td>"
                f"<td>{len(report.gaps)}</td></tr>"
            )
        current = evaluate_maturity(assembly, "detailed")
        gap_rows = "".join(
            f"<tr><td>{html.escape(item.quantity)}</td>"
            f"<td>{html.escape(item.subject)}</td>"
            f"<td>{html.escape(item.observed)}</td>"
            f"<td>{html.escape(item.required)}</td>"
            f"<td class='lim'>{html.escape(item.because)}</td></tr>"
            for item in current.gaps[:25]
        )
        blocks.append(
            "<h2 id='maturity'>Maturity</h2>"
            "<p class='note'>A stage is a contract on evidence class, not on "
            "correctness. Passing means the numbers are backed.</p>"
            "<table class='ref'><thead><tr><th>Stage</th><th></th>"
            "<th>Satisfied</th><th>Gaps</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
            + (
                "<p class='note'>Gaps at <b>detailed</b>:</p>"
                "<table class='ref'><thead><tr><th>Quantity</th><th>Subject</th>"
                "<th>Has</th><th>Needs</th><th>Why it matters</th></tr></thead>"
                f"<tbody>{gap_rows}</tbody></table>"
                if gap_rows
                else "<p class='note'>Nothing short at <b>detailed</b>.</p>"
            )
        )

        # -- prediction ledger ----------------------------------------- #
        ledger = ledger_summary(assembly)
        reconciliations = ledger.get("reconciliations") or []
        if reconciliations or ledger.get("predictions"):
            recon_rows = "".join(
                f"<tr><td>{html.escape(item['subject'])}</td>"
                f"<td>{html.escape(item['quantity'])}</td>"
                f"<td>{item['expected']:.6g}</td>"
                f"<td>{item['observed']:.6g}</td>"
                f"<td>{item['relative_error']:+.1%}</td>"
                f"<td>{_pill(item['held'])} {html.escape(item['direction'])}</td>"
                "</tr>"
                for item in reconciliations
            )
            suspects = "".join(
                f"<li><b>{html.escape(item['basis'])}</b> — worst "
                f"{item['worst_relative_error']:+.1%} ({html.escape(item['direction'])})"
                + (
                    "; still resting on it: "
                    + html.escape(", ".join(item["unverified_dependents"]))
                    if item["unverified_dependents"]
                    else ""
                )
                + "</li>"
                for item in ledger.get("models_in_question") or []
            )
            reliability = "".join(
                f"<tr><td>{html.escape(item['subject'])}</td>"
                f"<td>{html.escape(item['quantity'])}</td>"
                f"<td>{item['runs']}</td>"
                f"<td>{item['mean']:.6g}</td>"
                f"<td>{item['coefficient_of_variation']:.1%}</td>"
                f"<td>{html.escape(item['verdict'])}</td></tr>"
                for item in ledger.get("reliability") or []
            )
            blocks.append(
                "<h2 id='ledger'>Predictions and measurements</h2>"
                + (
                    "<table class='ref'><thead><tr><th>Subject</th><th>Quantity</th>"
                    "<th>Expected</th><th>Observed</th><th>Error</th><th></th>"
                    "</tr></thead>"
                    f"<tbody>{recon_rows}</tbody></table>"
                    if recon_rows
                    else "<p class='note'>Nothing measured yet.</p>"
                )
                + (
                    "<p class='note'>Models a measurement has contradicted — "
                    "every prediction on the same basis is now suspect:</p>"
                    f"<ul class='note'>{suspects}</ul>"
                    if suspects
                    else ""
                )
                + (
                    "<p class='note'>Repeat spread:</p>"
                    "<table class='ref'><thead><tr><th>Subject</th><th>Quantity</th>"
                    "<th>Runs</th><th>Mean</th><th>CV</th><th></th></tr></thead>"
                    f"<tbody>{reliability}</tbody></table>"
                    if reliability
                    else ""
                )
                + (
                    "<p class='note'>Open predictions: "
                    + html.escape(", ".join(ledger.get("unmet") or []))
                    + "</p>"
                    if ledger.get("unmet")
                    else ""
                )
            )
        else:
            blocks.append(
                "<h2 id='ledger'>Predictions and measurements</h2>"
                "<p class='note'>No predictions recorded. Write down what you "
                "expect a check to report <i>before</i> calling it — a missed "
                "prediction is the most useful signal available.</p>"
            )

        # -- explain one value ----------------------------------------- #
        options = "".join(
            f"<option value='{html.escape(item.instance_id)}'"
            + (" selected" if item.instance_id == subject else "")
            + f">{html.escape(item.instance_id)}</option>"
            for item in assembly.instances
        )
        explained = ""
        if subject:
            from .explain import explain

            tree = explain(assembly, subject, quantity or "mass_kg")
            weakest = tree.weakest()
            explained = (
                f"<pre>{html.escape(tree.render())}</pre>"
                + (
                    "<p class='note'>Weakest link: <b>"
                    f"{html.escape(weakest.quantity)}</b> of "
                    f"{html.escape(weakest.subject)} "
                    f"({html.escape(weakest.evidence)}) — this is what the "
                    "value actually rests on.</p>"
                    if weakest
                    else ""
                )
            )
        blocks.append(
            "<h2 id='explain'>Why is a number what it is</h2>"
            "<form method='get' action='/evidence'>"
            f"<select name='subject'>{options}</select> "
            "<select name='quantity'>"
            "<option value='mass_kg'>mass_kg</option>"
            "<option value='travel'>travel</option>"
            "</select> "
            "<button type='submit'>Explain</button></form>"
            + explained
        )

        return _simple_page(
            "Evidence",
            "<h1>Evidence</h1>"
            "<p class='lede'>What this design's numbers rest on: the standard "
            "for its stage, what has been measured against what was predicted, "
            "and where any single value came from.</p>"
            "<p class='note'><a href='#maturity'>Maturity</a> &middot; "
            "<a href='#ledger'>Predictions</a> &middot; "
            "<a href='#explain'>Explain a value</a></p>"
            + "".join(blocks),
            wide=True,
        )

    def _buildability_page(self) -> bytes:
        """Everything between "it renders" and "a shop can quote it".

        One page because these are one question. A design is buildable when the
        holes are real, the hardware that goes through them is specified, the
        mass is the author's rather than the compiler's guess, every joint has
        the electronics it needs, its bearings carry what is on them, and the
        frames came out the way round the author meant.
        """

        from .bearings import check_bearings
        from .completeness import check_completeness
        from .fasteners import fastener_schedule
        from .mate_convention import audit_mate_convention
        from .release_detail import check_release_detail
        from .shopfloor import drill_schedule

        assembly = self.session.assembly
        if not assembly.instances:
            return _simple_page(
                "Buildability",
                "<h1>Buildability</h1><p>The design is empty.</p>",
            )

        def _cell(value: float | None, unit: str, places: int = 4) -> str:
            """A number, or an em dash when there is not one. Never a zero."""

            if value is None:
                return "&mdash;"
            return f"{value:.{places}f} {unit}"

        def _section(title: str, verdict: bool | None, body: str, note: str = "") -> str:
            pill = (
                "<span class='pill pass'>OK</span>"
                if verdict is True
                else "<span class='pill fail'>ATTENTION</span>"
                if verdict is False
                else "<span class='pill'>n/a</span>"
            )
            lede = f"<p class='note'>{html.escape(note)}</p>" if note else ""
            return f"<h2>{html.escape(title)} {pill}</h2>{lede}{body}"

        sections: list[str] = []

        # -- fasteners ---------------------------------------------------- #
        try:
            fasteners = fastener_schedule(assembly)
        except Exception as exc:  # pragma: no cover - surfaced, never swallowed
            fasteners = {"error": f"{type(exc).__name__}: {exc}"}
        if "error" in fasteners:
            sections.append(
                _section("Fasteners", None, f"<p>{html.escape(fasteners['error'])}</p>")
            )
        elif not fasteners["pattern_count"]:
            sections.append(
                _section(
                    "Fasteners", None,
                    "<p>No hole features in the geometry, so no bolt patterns "
                    "and no hardware. Model holes as <code>cut</code> "
                    "primitives with a <code>designation</code> to get a "
                    "fastener schedule.</p>",
                )
            )
        else:
            rows = "".join(
                f"<tr><td>{item['quantity']}</td>"
                f"<td>{html.escape(item['designation'])}</td>"
                f"<td>{item['nuts']}</td><td>{item['washers']}</td>"
                f"<td>{_cell(item['torque_nm'], 'N&middot;m', 2)}</td></tr>"
                for item in fasteners["order_lines"]
            )
            unspecified = "".join(
                f"<li><code>{html.escape(item['pattern_id'])}</code> through "
                f"{html.escape(', '.join(item['instances']))}: "
                f"{html.escape('; '.join(item['problems']))}</li>"
                for item in fasteners["unspecified"]
            )
            sections.append(
                _section(
                    "Fasteners",
                    not fasteners["unspecified"],
                    "<table><thead><tr><th>Qty</th><th>Fastener</th><th>Nuts</th>"
                    f"<th>Washers</th><th>Torque</th></tr></thead><tbody>{rows}"
                    "</tbody></table>"
                    + (f"<ul>{unspecified}</ul>" if unspecified else ""),
                    f"{fasteners['pattern_count']} bolt pattern(s) derived from "
                    f"modelled holes. Torques computed for class "
                    f"{fasteners['property_class']}, {fasteners['condition']} "
                    "threads — not measured on this joint.",
                )
            )

        # -- drilling ----------------------------------------------------- #
        drilling = drill_schedule(assembly)
        if drilling["hole_count"]:
            rows = "".join(
                f"<tr><td><code>{html.escape(part['instance_id'])}</code></td>"
                f"<td>{operation['quantity']}</td>"
                f"<td>&#8709;{operation['drill_diameter_m'] * 1000:.2f} mm</td>"
                f"<td>{html.escape(operation['tap'] or '—')}</td></tr>"
                for part in drilling["parts"]
                for operation in part["operations"]
            )
            sections.append(
                _section(
                    "Drilling", True,
                    "<table><thead><tr><th>Part</th><th>Qty</th><th>Drill</th>"
                    f"<th>Tap</th></tr></thead><tbody>{rows}</tbody></table>",
                    f"{drilling['hole_count']} hole(s) across "
                    f"{drilling['part_count']} part(s), in each part's own frame. "
                    "A tapping drill is not the thread diameter.",
                )
            )

        # -- mass --------------------------------------------------------- #
        mass = assembly.mass_report()
        rows = "".join(
            f"<tr><td><code>{html.escape(item['instance_id'])}</code></td>"
            f"<td>{_cell(item['mass_kg'], 'kg')}</td>"
            f"<td>{html.escape(item['mass_status'])}</td>"
            f"<td>{_cell(item['geometry_mass_kg'], 'kg')}</td></tr>"
            for item in mass["instances"]
        )
        conflicts = [
            item
            for item in mass["instances"]
            if item["declared_to_geometry_ratio"] is not None
            and abs(item["declared_to_geometry_ratio"] - 1.0) > 0.10
        ]
        sections.append(
            _section(
                "Mass provenance",
                not conflicts and not mass["instances_without_mass"],
                "<table><thead><tr><th>Instance</th><th>Mass used</th>"
                "<th>Source</th><th>Geometry implies</th></tr></thead>"
                f"<tbody>{rows}</tbody></table>",
                f"{mass['total_mass_kg']:.3f} kg total; "
                f"{mass['declared_mass_kg']:.3f} kg of it declared by the author. "
                "A declared mass always wins over volume × density, and the "
                "estimate it displaced is kept beside it.",
            )
        )

        # -- cross-domain completeness ------------------------------------ #
        completeness = check_completeness(assembly)
        if completeness["movable_joint_count"]:
            rows = "".join(
                f"<tr><td><code>{html.escape(joint['joint'])}</code></td>"
                + "".join(
                    "<td>"
                    + (
                        "&#10003;"
                        if next(
                            item
                            for item in joint["resolutions"]
                            if item["requirement"] == name
                        )["resolved"]
                        else "&#10007;"
                    )
                    + "</td>"
                    for name in (
                        "encoder", "driver", "conductor", "bus_address", "homing"
                    )
                )
                + "</tr>"
                for joint in completeness["joints"]
            )
            sections.append(
                _section(
                    "Fully specced?", completeness["ok"],
                    "<table><thead><tr><th>Joint</th><th>Encoder</th>"
                    "<th>Driver</th><th>Conductor</th><th>Bus address</th>"
                    f"<th>Homing</th></tr></thead><tbody>{rows}</tbody></table>",
                    completeness["summary"],
                )
            )

        # -- bearings ----------------------------------------------------- #
        bearings = check_bearings(assembly)
        if bearings["joint_count"]:
            rows = "".join(
                f"<tr><td><code>{html.escape(item['joint'])}</code></td>"
                f"<td>{item['load']['supported_mass_kg']:.2f} kg</td>"
                f"<td>{item['load']['moment_nm']:.2f} N·m</td>"
                f"<td>{html.escape(', '.join(item['fitted']) or '—')}</td>"
                f"<td>{html.escape((item['recommendation'] or {}).get('designation', '—'))}</td>"
                f"</tr>"
                for item in bearings["joints"]
            )
            sections.append(
                _section(
                    "Bearings", bearings["ok"],
                    "<table><thead><tr><th>Joint</th><th>Carries</th>"
                    "<th>Moment</th><th>Fitted</th><th>Recommended</th></tr>"
                    f"</thead><tbody>{rows}</tbody></table>",
                    "Static gravity load resolved at each joint axis. A "
                    "deep-groove ball bearing takes no overturning moment at "
                    "any size, so it is refused rather than derated.",
                )
            )

        # -- frames ------------------------------------------------------- #
        audit = audit_mate_convention(assembly)
        if audit["checked_mate_count"]:
            warnings = "".join(
                f"<li>{html.escape(item['detail'])}</li>" for item in audit["warnings"]
            )
            sections.append(
                _section(
                    "Frame convention",
                    not audit["warnings"] and audit["ok"],
                    f"<ul>{warnings}</ul>"
                    if warnings
                    else "<p>Every child landed on the outward side of the face "
                    "it mates to.</p>",
                    "A mate anti-aligns the two port frames, so a site's +Z must "
                    "point out of its own link. A tree built the other way round "
                    "compiles, validates and simulates while being inside out.",
                )
            )

        # -- detailed release --------------------------------------------- #
        release_detail = check_release_detail(assembly)
        if release_detail["applicable"]:
            rows = "".join(
                f"<tr><td><code>{html.escape(item['instance_id'])}</code></td>"
                f"<td>{html.escape(item.get('revision') or '—')}</td>"
                f"<td>{'&#10003;' if item['passed'] else '&#10007;'}</td>"
                f"<td>{html.escape(', '.join(item['causes']) or '—')}</td></tr>"
                for item in release_detail["entries"]
            )
            sections.append(
                _section(
                    "Detailed release CAD",
                    bool(release_detail["passed"]),
                    "<table><thead><tr><th>Fabricated component</th><th>Revision</th>"
                    "<th>Release evidence</th><th>Open work</th></tr></thead>"
                    f"<tbody>{rows}</tbody></table>",
                    "Requires a current STEP hash, manufacturing-detail drawing, "
                    "mated-interface coverage, tolerances, and structural evidence "
                    "for author-declared load-bearing parts. The Studio SVG is a "
                    "general arrangement and cannot pass this gate.",
                )
            )

        return _simple_page(
            "Buildability",
            f"<h1>Buildability &mdash; {html.escape(assembly.name)}</h1>"
            "<p class='lede'>What stands between this rendering and a shop "
            "quote. Nothing here is physical validation.</p>"
            + "".join(sections),
        )

    def _connections_page(self) -> bytes:
        """Interactive, evidence-aware cross-domain hypothesis workbench."""

        body = r"""
<style>
.creative-grid { display:grid; grid-template-columns:minmax(18rem,25rem) minmax(0,1fr); gap:1rem; }
.creative-card { border:1px solid var(--line); border-radius:10px; padding:.8rem; margin:.6rem 0; background:rgba(16,22,29,.72); }
.creative-card h3 { margin:.1rem 0 .35rem; font-size:.9rem; }
.creative-card p { margin:.35rem 0; color:var(--dim); line-height:1.45; font-size:.82rem; }
.creative-card code { font-family:var(--mono); font-size:.72rem; }
.creative-score { display:flex; flex-wrap:wrap; gap:.3rem; margin:.45rem 0; }
.creative-score span { border:1px solid var(--line); border-radius:999px; padding:.12rem .4rem; color:var(--dim); font:.67rem var(--mono); }
.creative-form label { display:block; margin:.55rem 0 .18rem; color:var(--dim); font-size:.72rem; }
.creative-form input, .creative-form textarea, .creative-form select { width:100%; box-sizing:border-box; color:var(--text); background:#10161d; border:1px solid var(--line); border-radius:6px; padding:.45rem; font:.78rem var(--mono); }
.creative-form textarea { min-height:4.2rem; resize:vertical; }
.creative-form .row { display:grid; grid-template-columns:1fr 1fr; gap:.5rem; }
.creative-actions { display:flex; flex-wrap:wrap; gap:.35rem; margin-top:.7rem; }
.creative-actions button { cursor:pointer; }
.creative-muted { color:var(--mute); font-size:.75rem; }
.creative-error { color:var(--bad); white-space:pre-wrap; }
@media (max-width: 780px) { .creative-grid { grid-template-columns:1fr; } }
</style>
<h1>Creative connections</h1>
<p class="lede">Search distant mechanisms, make the transfer explicit, formalize it in FEL, and design the cheapest test that could falsify it.</p>
<p class="note">Scores are ranking signals. Seed concepts and graph edges are declared or hypothesized until evidence and a passed validation artifact promote them. Nothing on this page is physical validation.</p>
<div class="creative-grid">
  <form id="creativeForm" class="creative-form creative-card">
    <h3>Problem</h3>
    <label for="creativeGoal">Goal</label>
    <textarea id="creativeGoal">Increase robotic fingertip tactile resolution</textarea>
    <label for="creativeRequirements">Requirements (JSON array)</label>
    <textarea id="creativeRequirements">[{"id":"resolution","statement":"resolution <= 1 mm"},{"id":"latency","statement":"latency <= 10 ms"},{"id":"surface","statement":"flexible surface"}]</textarea>
    <label for="creativeConstraints">Constraints (one per line)</label>
    <textarea id="creativeConstraints">low cost
limited wiring
manufacturable</textarea>
    <label for="creativeFailures">Known failures (one per line)</label>
    <textarea id="creativeFailures">dense individual sensor wiring</textarea>
    <label for="creativeDomains">Target domains (comma separated)</label>
    <input id="creativeDomains" value="robotics, sensing">
    <label for="creativeExcluded">Excluded domains (comma separated)</label>
    <input id="creativeExcluded" value="">
    <div class="row">
      <div><label for="creativeDistance">Conceptual distance</label>
        <select id="creativeDistance"><option>near</option><option>medium</option><option selected>high</option><option>extreme</option></select></div>
      <div><label for="creativeCount">Candidates</label><input id="creativeCount" type="number" min="1" max="50" value="12"></div>
    </div>
    <label for="creativeRetrievalBackend">Retrieval backend</label>
    <select id="creativeRetrievalBackend"><option>graph</option><option>embedding</option><option selected>hybrid</option></select>
    <div class="row">
      <div><label for="creativeTestability">Minimum testability</label><input id="creativeTestability" type="number" min="0" max="1" step=".05" value=".6"></div>
      <div><label for="creativeEvidence">Minimum evidence</label><input id="creativeEvidence" type="number" min="0" max="1" step=".05" value="0"></div>
    </div>
    <label for="creativeComplexity">Maximum implementation complexity</label>
    <input id="creativeComplexity" type="number" min="0" max="1" step=".05" value="1">
    <label for="creativeSpeculation">Speculation tolerance</label>
    <input id="creativeSpeculation" type="number" min="0" max="1" step=".05" value=".5">
    <label><input id="creativeShowRejected" type="checkbox"> show rejected graph edges</label>
    <div class="creative-actions"><button class="primary" type="submit">Search connections</button><button type="button" id="creativeGraph">Refresh graph</button></div>
    <p id="creativeStatus" class="creative-muted">Ready.</p>
  </form>
  <section>
    <div class="creative-card"><h3>Graph / archive</h3><p id="creativeGraphSummary" class="creative-muted">Loading…</p></div>
    <div id="creativeGraphEdges" class="creative-card"><h3>Connection paths</h3><p class="creative-muted">Loading…</p></div>
    <div id="creativeResults"><div class="creative-card"><p class="creative-muted">Run a search to generate mechanism-transfer hypotheses.</p></div></div>
  </section>
</div>
<script>
const $ = (id) => document.getElementById(id);
let creativeCandidates = [], creativeProblem = null;
const esc = (value) => { const node = document.createElement("span"); node.textContent = String(value ?? ""); return node.innerHTML; };
async function creativeApi(path, payload, method="POST") {
  const response = await fetch(path, {method, headers: {"Content-Type":"application/json"}, body: method === "GET" ? undefined : JSON.stringify(payload)});
  const data = await response.json(); if (!response.ok || data.ok === false) throw new Error(data.error || `HTTP ${response.status}`); return data;
}
function lines(id) { return $(id).value.split(/\n+/).map((x) => x.trim()).filter(Boolean); }
function readProblem() {
  let requirements; try { requirements = JSON.parse($("creativeRequirements").value || "[]"); }
  catch (error) { throw new Error(`Requirements must be JSON: ${error.message}`); }
  return {id:"studio_connection_problem", goal:$("creativeGoal").value.trim(), requirements, constraints:lines("creativeConstraints"), known_failures:lines("creativeFailures"), target_domains:$("creativeDomains").value.split(",").map((x)=>x.trim()).filter(Boolean), excluded_methods:[], seed:0};
}
function scoreChips(score) { return Object.entries({total:score.total, distance:score.domain_distance, utility:score.estimated_utility, novelty:score.novelty, evidence:score.evidence_strength, testability:score.testability}).map(([key,value]) => `<span>${esc(key)} ${Number(value).toFixed(2)}</span>`).join(""); }
function renderCandidates(data) {
  creativeCandidates = data.candidates || []; $("creativeStatus").textContent = `${creativeCandidates.length} candidates · all provisional`;
  $("creativeResults").innerHTML = creativeCandidates.length ? creativeCandidates.map((item, index) => `<article class="creative-card"><h3>${index + 1}. ${esc(item.remote_concept)}</h3><p><b>Shared structure:</b> ${esc(item.connection_path.shared_structure)}</p><p><b>Transfer:</b> ${esc(item.proposed_transfer)}</p><p><b>Hypothesis:</b> ${esc(item.design_hypothesis)}</p><p><b>Assumptions:</b> ${esc((item.required_assumptions || []).join("; "))}</p><p><b>Minimum test:</b> ${esc(item.minimum_test)}</p><div class="creative-score">${scoreChips(item.score)}</div><div class="creative-actions"><button data-creative-action="formalize" data-creative-index="${index}">Formalize FEL</button><button data-creative-action="critique" data-creative-index="${index}">Critique</button><button data-creative-action="test" data-creative-index="${index}">Test plan</button><button data-creative-action="roles" data-creative-index="${index}">Run roles</button><button data-creative-action="baseline" data-creative-index="${index}">Compare baselines</button><button data-creative-action="archive" data-creative-index="${index}">Archive</button></div><pre id="creativeDetail${index}" hidden></pre></article>`).join("") : `<div class="creative-card"><p>No candidates passed the search filters. Lower the distance/evidence threshold or add concepts.</p></div>`;
}
async function refreshCreativeGraph() {
  try { const data = await creativeApi("/api/creative/graph", null, "GET"); const graph = data.graph || {}; const edges = graph.edges || []; const verified = edges.filter((edge) => edge.status === "verified").length; const rejected = edges.filter((edge) => edge.status === "rejected").length; const rejectedText = $("creativeShowRejected").checked ? `${rejected} rejected shown` : `${rejected} rejected hidden`; $("creativeGraphSummary").textContent = `${(graph.nodes || []).length} nodes · ${edges.length} edges · ${verified} verified · ${rejectedText} · ${data.archive_size || 0} archive cells`; const visibleEdges = $("creativeShowRejected").checked ? edges : edges.filter((edge) => edge.status !== "rejected"); $("creativeGraphEdges").innerHTML = visibleEdges.length ? visibleEdges.map((edge) => `<p><code>${esc(edge.source)} → ${esc(edge.target)}</code><br><span class="creative-muted">${esc(edge.relation)} · ${esc(edge.status)}${edge.note ? ` · ${esc(edge.note)}` : ""}</span></p>`).join("") : `<p class="creative-muted">No graph edges match the current filter.</p>`; }
  catch (error) { $("creativeGraphSummary").innerHTML = `<span class="creative-error">${esc(error.message)}</span>`; }
}
async function runCreativeSearch(event) {
  event.preventDefault(); try { creativeProblem = readProblem(); const search = {distance_level:$("creativeDistance").value, candidate_count:Number($("creativeCount").value), required_testability:Number($("creativeTestability").value), minimum_evidence:Number($("creativeEvidence").value), maximum_implementation_complexity:Number($("creativeComplexity").value), speculation_tolerance:Number($("creativeSpeculation").value), retrieval_backend:$("creativeRetrievalBackend").value, include_curated_corpus:true, excluded_domains:$("creativeExcluded").value.split(",").map((x)=>x.trim()).filter(Boolean), archive_dimensions:["novelty","utility","manufacturability"]}; $("creativeStatus").textContent = "Searching…"; renderCandidates(await creativeApi("/api/creative/search", {problem:creativeProblem, search})); refreshCreativeGraph(); }
  catch (error) { $("creativeStatus").innerHTML = `<span class="creative-error">${esc(error.message)}</span>`; }
}
async function candidateAction(action, index) {
  const hypothesis = creativeCandidates[index]; if (!hypothesis) return; const output = $("creativeDetail" + index); output.hidden = false; output.textContent = "Working…";
  try { let data; if (action === "formalize") data = await creativeApi("/api/creative/formalize", {hypothesis, problem:creativeProblem}); if (action === "critique") data = await creativeApi("/api/creative/critique", {hypothesis}); if (action === "test") data = await creativeApi("/api/creative/test", {hypothesis, method:"simulation"}); if (action === "roles") data = await creativeApi("/api/creative/roles", {problem:creativeProblem, hypothesis}); if (action === "baseline") data = await creativeApi("/api/creative/baselines", {problem:creativeProblem, expected_concepts:[hypothesis.remote_concept], candidate_count:12}); if (action === "archive") data = await creativeApi("/api/creative/archive", {hypothesis, dimensions:["novelty","utility","manufacturability"]}); output.textContent = JSON.stringify(data, null, 2); refreshCreativeGraph(); }
  catch (error) { output.textContent = `Error: ${error.message}`; }
}
$("creativeForm").addEventListener("submit", runCreativeSearch); $("creativeGraph").addEventListener("click", refreshCreativeGraph); $("creativeShowRejected").addEventListener("change", refreshCreativeGraph); $("creativeResults").addEventListener("click", (event) => { const button = event.target.closest("button[data-creative-action]"); if (button) candidateAction(button.dataset.creativeAction, Number(button.dataset.creativeIndex)); }); refreshCreativeGraph();
</script>
"""
        return _simple_page("Creative connections", body, wide=True)

    def _drawing_page(self, instance_id: str, sheet: str) -> bytes:
        """A drawing sheet, with a picker for the other parts that need one."""

        from .drawing import assembly_drawings, part_drawing

        assembly = self.session.assembly
        if not assembly.instances:
            return _simple_page(
                "Drawing", "<h1>Drawing</h1><p>The design is empty.</p>"
            )
        catalogue = assembly_drawings(assembly, sheet=sheet)
        drawable = [item["instance_id"] for item in catalogue["drawings"]]
        if not drawable:
            skipped = "".join(
                f"<li><code>{html.escape(item['instance_id'])}</code> — "
                f"{html.escape(item['reason'])}</li>"
                for item in catalogue["skipped"]
            )
            return _simple_page(
                "Drawing",
                "<h1>Drawing</h1><p>Nothing in this design has to be made — "
                f"every part is ordered by designation.</p><ul>{skipped}</ul>",
            )
        target = instance_id if instance_id in drawable else drawable[0]
        drawing = part_drawing(assembly, target, sheet=sheet)
        links = " &middot; ".join(
            f"<a href='/drawing?instance={html.escape(name)}&sheet={html.escape(sheet)}'>"
            f"{html.escape(name)}</a>"
            if name != target
            else f"<strong>{html.escape(name)}</strong>"
            for name in drawable
        )
        sheets = " &middot; ".join(
            f"<a href='/drawing?instance={html.escape(target)}&sheet={name}'>{name}</a>"
            if name != sheet
            else f"<strong>{name}</strong>"
            for name in ("A4", "A3", "A2")
        )
        return _simple_page(
            "Drawing",
            f"<h1>Drawing &mdash; {html.escape(target)}</h1>"
            f"<p class='lede'>Part: {links}<br>Sheet: {sheets}</p>"
            f"<div style='background:#fff;padding:8px;border-radius:6px;'>"
            f"{drawing['svg']}</div>"
            f"<p class='note'>{html.escape(drawing['scope'])}</p>"
            f"<p class='note'>svg_sha256 "
            f"<code>{drawing['svg_sha256'][:16]}</code></p>",
        )

    def _simulate_page(self, push_n: float) -> bytes:
        from .mjcf import simulate_assembly

        assembly = self.session.assembly
        if not assembly.instances:
            return _simple_page(
                "Physics test",
                "<h1>Physics test</h1><p>Add parts before testing.</p>",
            )
        result = simulate_assembly(assembly, duration_s=2.0, lateral_push_n=push_n)
        report = result.compile_report
        approximated = (
            ", ".join(f"{count} x {kind}" for kind, count in report.approximated.items()) or "none"
        )
        verdict = result.upright and result.settled
        return _simple_page(
            "Physics test",
            f"""<h1>Physics test &mdash; {html.escape(assembly.name)}</h1>
<p class="note">Compiled to MJCF, dropped on a floor under gravity, pushed
sideways. Rigid-body behaviour of the assembled envelope with welded joints:
it tests standing, tipping and sliding, not fastener strength.</p>
<p><span class="pill {"pass" if verdict else "fail"}">
{"PASS" if verdict else "FAIL"}</span>
MuJoCo {html.escape(result.backend_version)}</p>
<dl>
  <dt>Lateral push</dt><dd>{result.lateral_push_n:.0f} N</dd>
  <dt>Upright</dt><dd>{result.upright}</dd>
  <dt>Settled</dt><dd>{result.settled}</dd>
  <dt>Final tilt</dt><dd>{result.tilt_deg:.2f}&deg;</dd>
  <dt>Slid</dt><dd>{result.horizontal_displacement_m * 1000:.1f} mm</dd>
  <dt>Compiled mass</dt><dd>{report.mass_kg:.3f} kg</dd>
  <dt>Geoms</dt><dd>{report.geom_count} ({report.exact_geom_count} exact)</dd>
  <dt>Approximated</dt><dd>{html.escape(approximated)}</dd>
</dl>
<p><a href="/simulate?push=0">0 N</a> &middot;
   <a href="/simulate?push=20">20 N</a> &middot;
   <a href="/simulate?push=60">60 N</a></p>""",
        )


@gated("app.run_studio")
def run_studio(
    workspace: str | Path = ".",
    *,
    port: int = 8788,
    open_browser: bool = True,
    block: bool = True,
    sample: str | None = None,
    document: str | Path | None = None,
    empty: bool = False,
    host: str | None = None,
) -> dict[str, Any]:
    """Serve the interactive design editor.

    Opening order when ``empty`` is false and neither ``document`` nor
    ``sample`` is set: load ``designs/library_linear_axis.json`` from the
    workspace when present, otherwise start blank. Each browser cookie gets an
    isolated ``EditSession`` under ``.studio/<sid>/``.

    ``host`` defaults to ``FRANKLIN_STUDIO_BIND`` or ``127.0.0.1``. Hosted MVP
    uses a reverse proxy in front of the loopback service; do not bind ``0.0.0.0``
    on a public interface. Hosted auth is in-app Google OAuth
    (``GOOGLE_CLIENT_ID`` / ``GOOGLE_CLIENT_SECRET``); local leaves those unset.
    """

    root = Path(workspace).resolve()
    bind_host = (host or os.environ.get("FRANKLIN_STUDIO_BIND") or "127.0.0.1").strip()
    # Persist isometric PNG previews next to the package if a checkout is bare.
    from .thumbnails import ensure_thumbs

    ensure_thumbs(designs_dir=root / "designs" if (root / "designs").is_dir() else None)
    demo_path: Path | None = None
    seed_assembly = None
    if document is not None:
        path = Path(document)
        if not path.is_absolute():
            path = root / path
        loaded = load_document(path)
        seed_assembly = loaded.assembly
        demo_path = path
    elif sample:
        seed_assembly = EditSession.from_sample(sample).assembly
    elif not empty:
        candidate = root / _DEFAULT_DEMO
        if candidate.is_file():
            loaded = load_document(candidate)
            seed_assembly = loaded.assembly
            demo_path = candidate

    def seed_factory(_session_workspace: Path) -> EditSession:
        if seed_assembly is not None:
            return EditSession(seed_assembly.model_copy(deep=True))
        return EditSession()

    registry = StudioSessionRegistry(
        root,
        seed_factory=seed_factory,
        demo_path=demo_path,
        sample=sample,
    )
    bootstrap = registry.create()
    handler = type(
        "Handler",
        (_Handler,),
        {
            "runtime": registry,
            "studio_root": root,
        },
    )
    server = ThreadingHTTPServer((bind_host, port), handler)
    display_host = "127.0.0.1" if bind_host in {"0.0.0.0", "::"} else bind_host
    url = f"http://{display_host}:{server.server_port}/"

    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    if block:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    else:
        threading.Thread(target=server.serve_forever, daemon=True).start()

    return {
        "status": "pass",
        "url": url,
        "host": bind_host,
        "port": server.server_port,
        "workspace": str(root),
        "samples": sorted(SAMPLES),
        "offline": True,
        "document": None if demo_path is None else str(demo_path),
        "sample": sample,
        "server": None if block else server,
        "session": bootstrap.editor,
        "design": bootstrap.design,
        "runtime": registry,
        "bootstrap_session_id": bootstrap.session_id,
        "hosted_gate": bool(_hosted_shared_secret()),
        "google_oauth": google_oauth_configured(),
        "invite_required": invite_code_required(),
        "auth_open": auth_open_enabled(),
    }


__all__ = ["EditSession", "run_studio"]
