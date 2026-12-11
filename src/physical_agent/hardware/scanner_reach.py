"""ISO 13855 minimum-distance form with assessor-supplied terms. Not a body model.

S = v T + C. Approach speed, stopping time, and intrusion distance are
arguments. This tree does not ship the standard's K or C tables.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

SCHEMA_ID = "franklin.scanner_reach.v1"


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


@gated("physical_agent.hardware.scanner_reach.screen_scanner_reach")
def screen_scanner_reach(
    *,
    approach_speed_m_s: float,
    stopping_time_s: float,
    intrusion_c_m: float,
    scanner_id: str = "",
) -> dict[str, Any]:
    """Minimum separation from approach speed, stop time, and intrusion C."""

    for value, name in (
        (approach_speed_m_s, "approach_speed_m_s"),
        (stopping_time_s, "stopping_time_s"),
        (intrusion_c_m, "intrusion_c_m"),
    ):
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative")
    if approach_speed_m_s == 0.0:
        raise ValueError("approach_speed_m_s must be positive; not substituting 1.6 m/s")
    if stopping_time_s == 0.0:
        raise ValueError("stopping_time_s must be positive; not inventing a stop time")

    distance_m = approach_speed_m_s * stopping_time_s + intrusion_c_m
    report = {
        "ok": True,
        "schema": SCHEMA_ID,
        "scanner_id": scanner_id,
        "approach_speed_m_s": float(approach_speed_m_s),
        "stopping_time_s": float(stopping_time_s),
        "intrusion_c_m": float(intrusion_c_m),
        "minimum_distance_m": float(distance_m),
        "evidence": "computed",
        "fidelity": "estimated",
        "physical_validation": False,
        "citation": {
            "kind": "computed",
            "method": "S = v T + C",
            "assumptions": (
                "ISO 13855 minimum-distance form with v, T, and C supplied by "
                "the assessor; this module does not look up K or C from the "
                "standard; not scanner CAD placement, tactile skin, or a "
                "notified-body safeguarding validation"
            ),
        },
        "note": (
            "Reach screen only. Tactile/proximity skins and measured scanner "
            "placement stay missing."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


__all__ = ["SCHEMA_ID", "screen_scanner_reach"]
