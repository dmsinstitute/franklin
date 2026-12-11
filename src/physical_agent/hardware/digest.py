"""Summaries with handles: return the verdict, keep the evidence retrievable.

``analyse_session`` returned about fifty kilobytes of JSON inline. Every finding
for every pair, every sampled pose, every contributor to every stack — all of it
on every call, whether or not anything was wrong. For an agent that is most of a
context window spent to learn that a design passed, and it made the cheapest
possible action (check whether the last edit broke anything) one of the most
expensive.

The fix is not to throw the evidence away. The discipline that makes Franklin
worth using is that a verdict can be traced to a measurement, and truncating the
measurements would break exactly that. So the evidence is *stored* and the
summary carries a handle to it:

    {"summary": {...}, "detail_handle": "detail-a91f...", "detail_bytes": 51204}

``fetch_detail(handle)`` returns the whole thing, and ``fetch_detail(handle,
path="analysis.interference.findings")`` returns one branch of it. A caller that
only wants to know whether anything is wrong pays for the verdict; a caller
chasing a specific fault pays for that fault.

Summaries follow one rule: **anything that failed is in the summary in full.**
It is the passing detail that is elided, because a list of two hundred things
that are fine is not information. A summary that hid a failure to save space
would be worse than the fifty kilobytes.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any

#: How many detail payloads to keep. Handles are for the conversation that
#: produced them, not for archival — the design document is the archive.
MAX_STORED = 64

_STORE: dict[str, dict[str, Any]] = {}
_ORDER: list[str] = []


def store_detail(payload: Any, *, label: str = "detail") -> dict[str, Any]:
    """Keep a full payload and return a handle plus its size."""

    encoded = json.dumps(payload, sort_keys=True, default=str)
    handle = (
        f"{label}-"
        f"{hashlib.sha256(encoded.encode()).hexdigest()[:16]}"
    )
    if handle not in _STORE:
        _STORE[handle] = {
            "payload": payload,
            "bytes": len(encoded),
            "stored_at": time.time(),
            "label": label,
        }
        _ORDER.append(handle)
        while len(_ORDER) > MAX_STORED:
            _STORE.pop(_ORDER.pop(0), None)
    return {
        "detail_handle": handle,
        "detail_bytes": _STORE[handle]["bytes"],
    }


def fetch_detail(handle: str, path: str = "") -> dict[str, Any]:
    """Return a stored payload, or one dotted branch of it.

    ``path`` walks dicts by key and lists by index: ``"analysis.interference"``,
    ``"analysis.interference.findings.0"``. A path that does not exist reports
    what *is* available at the point it got lost, rather than an empty result
    that reads like "nothing was wrong".
    """

    entry = _STORE.get(handle)
    if entry is None:
        return {
            "ok": False,
            "error": (
                f"no detail stored for {handle!r}. Handles live for the "
                f"{MAX_STORED} most recent summaries in this process; re-run "
                "the check to get a fresh one."
            ),
            "available": list(reversed(_ORDER[-10:])),
        }
    cursor: Any = entry["payload"]
    walked: list[str] = []
    for step in [part for part in path.split(".") if part]:
        if isinstance(cursor, dict) and step in cursor:
            cursor = cursor[step]
        elif isinstance(cursor, list) and step.lstrip("-").isdigit():
            index = int(step)
            if -len(cursor) <= index < len(cursor):
                cursor = cursor[index]
            else:
                return {
                    "ok": False,
                    "error": (
                        f"index {index} is out of range at "
                        f"{'.'.join(walked) or '(root)'}, which has "
                        f"{len(cursor)} entries"
                    ),
                }
        else:
            return {
                "ok": False,
                "error": f"no {step!r} at {'.'.join(walked) or '(root)'}",
                "available_here": (
                    sorted(cursor)[:40]
                    if isinstance(cursor, dict)
                    else f"a list of {len(cursor)}"
                    if isinstance(cursor, list)
                    else type(cursor).__name__
                ),
            }
        walked.append(step)
    return {
        "ok": True,
        "detail_handle": handle,
        "path": ".".join(walked),
        "value": cursor,
    }


def _failures(items: Any, key: str = "passed") -> list[Any]:
    """Entries that did not pass, from a list of finding-shaped dicts."""

    if not isinstance(items, list):
        return []
    return [
        item
        for item in items
        if isinstance(item, dict) and item.get(key) is False
    ]


def summarise_findings(
    items: Any, *, key: str = "passed", limit: int = 20
) -> dict[str, Any]:
    """Count of findings, with every failure kept and the passes dropped."""

    entries = items if isinstance(items, list) else []
    failed = _failures(entries, key)
    return {
        "count": len(entries),
        "passed_count": len(entries) - len(failed),
        "failed_count": len(failed),
        "failed": failed[:limit],
        "failed_truncated": max(0, len(failed) - limit),
    }


def summarise_analysis(report: dict[str, Any]) -> dict[str, Any]:
    """Compress a design-rule report to its verdict plus every failure.

    Interference is the big one: a design with sixty parts produces eighteen
    hundred pair findings, and the ones that matter are the handful that did
    not pass.
    """

    summary: dict[str, Any] = {"passed": report.get("passed")}
    for section in ("interference", "stability", "deflection", "buckling"):
        block = report.get(section)
        if not isinstance(block, dict):
            continue
        entry = {
            key: value
            for key, value in block.items()
            if key != "findings" and not isinstance(value, (list, dict))
        }
        entry.update(summarise_findings(block.get("findings")))
        summary[section] = entry
    for key, value in report.items():
        if key in summary or key in {"interference", "stability", "deflection", "buckling"}:
            continue
        if isinstance(value, (list, dict)):
            continue
        summary[key] = value
    return summary


def summarise_build_plan(plan: dict[str, Any]) -> dict[str, Any]:
    """Step titles and blocked fasteners; not every instance of every step."""

    steps = plan.get("steps") if isinstance(plan.get("steps"), list) else []
    findings = plan.get("access_findings")
    return {
        "passed": plan.get("passed"),
        "step_count": len(steps),
        "steps": [
            {
                "step": item.get("step"),
                "title": item.get("title"),
                "part_count": len(item.get("parts") or []),
                "fastener_count": len(item.get("fasteners") or []),
                "notes": item.get("notes") or [],
            }
            for item in steps
            if isinstance(item, dict)
        ],
        "fastener_access": summarise_findings(findings, key="accessible"),
    }


def summarised(
    payload: dict[str, Any],
    summary: dict[str, Any],
    *,
    label: str = "detail",
) -> dict[str, Any]:
    """Attach a stored-detail handle to a summary.

    The returned dict is what goes over the wire. ``detail_handle`` is how to
    get the rest, and ``detail_bytes`` says what it would have cost to send it
    inline — which is the number that justifies the indirection.
    """

    return {**summary, **store_detail(payload, label=label), "detail_available": True}


__all__ = [
    "MAX_STORED",
    "fetch_detail",
    "store_detail",
    "summarise_analysis",
    "summarise_build_plan",
    "summarise_findings",
    "summarised",
]
