"""Access for the live neural-field environment.

This is a *new* surface. It does not edit Design Studio's Google OAuth
module, e-stop, torque-limit, or collision-stop paths.

On the public demo profile (``FRANKLIN_STUDIO_PROFILE=demo``, physide.org)
the live lab is open — no extra operator allowlist and no Google wall.
``FRANKLIN_NEURAL_FIELD_PUBLIC=1`` does the same on any profile.

Local workstation (Google unset): open, same as the rest of Studio.
Workstation with Google configured, and not public: operator allowlist
(``FRANKLIN_NEURAL_FIELD_ALLOWLIST``, default operator email).

``FRANKLIN_AUTH_OPEN`` is still not this switch. That flag is temporary
open access for PhysIDE chrome.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEFAULT_OPERATOR_EMAIL = "davidsoussana2005@gmail.com"


def _env(name: str) -> str:
    return (os.environ.get(name) or "").strip()


def _truthy(name: str) -> bool:
    return _env(name).lower() in {"1", "true", "yes", "on"}


def neural_field_is_public() -> bool:
    """True when the live UI is on the public site (demo profile or explicit flag)."""

    if _truthy("FRANKLIN_NEURAL_FIELD_PUBLIC"):
        return True
    profile = _env("FRANKLIN_STUDIO_PROFILE").lower()
    return profile in {"demo", "hosted", "public"}


def neural_field_allowlist() -> frozenset[str]:
    raw = _env("FRANKLIN_NEURAL_FIELD_ALLOWLIST")
    if raw:
        return frozenset(part.strip().lower() for part in raw.split(",") if part.strip())
    return frozenset({DEFAULT_OPERATOR_EMAIL})


@dataclass(frozen=True)
class NeuralFieldAccess:
    """Decision for one HTTP request. Never upgrades evidence."""

    ok: bool
    mode: str
    reason: str = ""
    status: int = 200
    login: str = ""
    defer_to_studio: bool = False


def evaluate_neural_field_access(
    *,
    google_oauth_configured: bool,
    email: str | None,
) -> NeuralFieldAccess:
    """Decide whether this request may use the live environment.

    ``email`` is the verified Google identity when one exists. This function
    does not itself talk to Google.
    """

    if neural_field_is_public():
        return NeuralFieldAccess(ok=True, mode="public")
    if not google_oauth_configured:
        return NeuralFieldAccess(ok=True, mode="workstation")
    identity = (email or "").strip().lower()
    if not identity:
        return NeuralFieldAccess(
            ok=False,
            mode="hosted",
            reason="authentication_required",
            status=401,
            login="/auth/google/login",
        )
    if identity not in neural_field_allowlist():
        return NeuralFieldAccess(
            ok=False,
            mode="hosted",
            reason="operator_only",
            status=403,
        )
    return NeuralFieldAccess(ok=True, mode="operator")


def operator_refused_payload() -> dict[str, object]:
    return {
        "ok": False,
        "error": "operator_only",
        "detail": (
            "The live neural-field environment is operator-gated on this "
            "workstation. On the public demo profile it is open. "
            "Set FRANKLIN_NEURAL_FIELD_PUBLIC=1 to publish the live UI."
        ),
        "physical_validation": False,
    }


__all__ = [
    "DEFAULT_OPERATOR_EMAIL",
    "NeuralFieldAccess",
    "evaluate_neural_field_access",
    "neural_field_allowlist",
    "neural_field_is_public",
    "operator_refused_payload",
]
