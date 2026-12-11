"""Opt-in commentary on a bounded set of civilian hobby airframe comparisons."""

from __future__ import annotations

import os
import threading
from typing import Any

from . import studio_ai_mode
from .public_hosts import PHYSIDE_APEX, request_hostname

_REVIEW_SLOT = threading.BoundedSemaphore()
_VARIANTS = {
    "fixed": {"Current design", "More wing area", "Shorter root chord"},
    "hybrid": {
        "Current design", "More wing area", "Shorter root chord", "Wider lift motor track",
    },
    "quad": {"Current design", "Wider frame", "Smaller prop discs"},
}
_METRICS = {
    "wing_area_dm2": (0.0, 100.0),
    "wing_loading_n_m2": (0.0, 4000.0),
    "cruise_drag_n": (0.0, 20000.0),
    "ideal_hover_power_w": (0.0, 20000.0),
    "rotor_gap_mm": (-250.0, 1200.0),
}


def review_summary(body: Any) -> dict[str, Any]:
    """Validate numeric estimates and fixed labels before generating a prompt."""

    if not isinstance(body, dict):
        raise ValueError("Expected an airframe comparison.")
    kind = body.get("airframe")
    rows = body.get("comparisons")
    if not isinstance(kind, str) or kind not in _VARIANTS:
        raise ValueError("Unknown airframe.")
    if not isinstance(rows, list) or not 1 <= len(rows) <= len(_VARIANTS[kind]):
        raise ValueError("Invalid comparison list.")
    normalized = []
    names = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid comparison row.")
        name = row.get("variant")
        if not isinstance(name, str) or name not in _VARIANTS[kind] or name in names:
            raise ValueError("Invalid revision name.")
        names.add(name)
        entry: dict[str, Any] = {"variant": name}
        for metric, (low, high) in _METRICS.items():
            value = row.get(metric)
            if value is None:
                continue
            if type(value) not in {int, float} or not low <= value <= high:
                raise ValueError("Invalid comparison metric.")
            entry[metric] = round(value, 3)
        flags = row.get("geometry_checks_to_review")
        if type(flags) is not int or not 0 <= flags <= 5:
            raise ValueError("Invalid check count.")
        entry["geometry_checks_to_review"] = flags
        normalized.append(entry)
    if normalized[0]["variant"] != "Current design":
        raise ValueError("Missing baseline.")
    return {
        "airframe": kind,
        "comparisons": normalized,
        "model": "Browser estimates from a steady-flight drag polar and ideal hover model.",
        "physical_validation": False,
    }


def handle_review(handler: Any) -> None:
    """Use the existing Studio sign-in and an operator-maintained entitlement list."""

    host = handler.headers.get("Host", "")
    hostname = request_hostname(host)
    local = hostname in {"127.0.0.1", "localhost", "::1"}
    origin = f"{'http' if local else 'https'}://{host}"
    if (
        hostname not in {PHYSIDE_APEX, "localhost", "127.0.0.1", "::1"}
        or handler.headers.get("Origin") != origin
        or handler.headers.get_content_type() != "application/json"
    ):
        return handler._json({"ok": False, "error": "Open the PhysIDE Drones review page."}, 403)
    accounts = {
        email.strip().casefold()
        for email in os.environ.get("FRANKLIN_DRONES_REVIEW_EMAILS", "").split(",")
        if email.strip()
    }
    if not accounts:
        return handler._json({"ok": False, "error": "Online review is available by quote."}, 503)
    if not handler._auth_user:
        handler._google_auth_ok()
    email = str((handler._auth_user or {}).get("email") or "").casefold()
    if not email or email not in accounts:
        return handler._json(
            {"ok": False, "error": "Sign in with your approved review account."}, 403,
        )
    try:
        length = int(handler.headers.get("Content-Length") or 0)
        if not 0 < length <= 4096:
            raise ValueError("Comparison exceeds the request limit.")
        summary = review_summary(handler._body())
    except ValueError as exc:
        return handler._json({"ok": False, "error": str(exc)}, 400)
    if not _REVIEW_SLOT.acquire(blocking=False):
        return handler._json({"ok": False, "error": "A review is running. Try again shortly."}, 429)
    try:
        result = studio_ai_mode._llm_comment(
            "Compare only these provided estimates for a civilian classroom or hobby project. "
            "Point to parameters the user could inspect, explain numerical trade-offs, and name "
            "missing checks. Discuss the named revisions only. Keep the answer concise.",
            summary,
        )
    finally:
        _REVIEW_SLOT.release()
    if result["status"] != "model":
        status = 429 if result["status"] == "rate_limited" else 503
        return handler._json(
            {"ok": False, "error": "AI commentary is currently unavailable."}, status,
        )
    return handler._json({
        "ok": True, "commentary": result["text"][:2500],
        "prompt_sha256": result["prompt_sha256"],
        "response_sha256": result["response_sha256"],
        "physical_validation": False,
    })
