"""Public hostnames that share the hosted Studio origin.

PhysIDE stays canonical at ``physide.org``. Franklin Bio is also reachable at
``biologysimulator.org`` on the same process. Unknown hosts do not get a
callback URL invented for them.
"""

from __future__ import annotations

BIO_APEX = "biologysimulator.org"
PHYSIDE_APEX = "physide.org"

BIO_HOSTS = frozenset({BIO_APEX, f"www.{BIO_APEX}"})
PHYSIDE_HOSTS = frozenset({PHYSIDE_APEX, f"www.{PHYSIDE_APEX}"})
PUBLIC_HOSTS = BIO_HOSTS | PHYSIDE_HOSTS
INSTITUTE_FEL_URL = "https://dmsinstitute.org/fel/"


def request_hostname(host_header: str | None) -> str:
    """Return the lowercase hostname from a Host header, without a port."""

    raw = (host_header or "").split(",")[0].strip().lower()
    if not raw:
        return ""
    if raw.startswith("[") and "]" in raw:
        return raw[1 : raw.index("]")]
    return raw.split(":")[0]


def canonical_public_apex(host_header: str | None) -> str | None:
    """Apex for an allowlisted public host; ``None`` when the Host is unknown."""

    name = request_hostname(host_header)
    if name in BIO_HOSTS:
        return BIO_APEX
    if name in PHYSIDE_HOSTS:
        return PHYSIDE_APEX
    return None


def relocated_public_fel(host_header: str | None, path: str) -> str | None:
    """Institute URL when a public PhysIDE/Bio host still serves ``/fel``.

    Local Studio keeps the workstation compiler. The published world model
    lives on dmsinstitute.org, not under PhysIDE.
    """

    if canonical_public_apex(host_header) is None:
        return None
    route = path.split("?", 1)[0].rstrip("/") or "/"
    if route in {"/fel", "/modules/fel"} or route.startswith("/api/fel/world"):
        return INSTITUTE_FEL_URL
    return None


def is_bio_public_host(host_header: str | None) -> bool:
    return request_hostname(host_header) in BIO_HOSTS


def www_redirect_apex(host_header: str | None) -> str | None:
    """Apex to 301 toward when the request is on a public ``www`` host."""

    name = request_hostname(host_header)
    if name == f"www.{BIO_APEX}":
        return BIO_APEX
    return None


def oauth_callback_uri(host_header: str | None, default: str) -> str:
    """Google callback for this Host if it is allowlisted; otherwise ``default``.

    Does not mint callbacks for arbitrary Host headers.
    """

    apex = canonical_public_apex(host_header)
    if apex is None:
        return default
    return f"https://{apex}/auth/google/callback"
