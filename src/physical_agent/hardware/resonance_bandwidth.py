"""Control-bandwidth screen from a supplied first mode. Not a measured plant.

The bound is ``first_mode_hz * bandwidth_fraction``. The fraction is a design
choice the caller must name; this module does not default 0.1, does not inject
the result into firmware or MuJoCo, and does not treat the product as measured
identification.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import re
from typing import Any

from .assembly import Assembly
from .plant_identification import get_plant_identification

SCHEMA_ID = "franklin.resonance_bandwidth.v1"
_SHA = re.compile(r"^[0-9a-fA-F]{64}$")
_MODE_KIND = "first_mode_hz"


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


def _mode_from_plant(assembly: Assembly | None) -> tuple[float | None, str]:
    if assembly is None:
        return None, "missing"
    payload = get_plant_identification(assembly)
    for item in list((payload or {}).get("parameters") or []):
        if item.get("kind") != _MODE_KIND:
            continue
        value = item.get("value")
        if value is None:
            continue
        evidence = str(item.get("evidence") or "missing")
        return float(value), evidence
    return None, "missing"


@gated("physical_agent.hardware.resonance_bandwidth.screen_control_bandwidth")
def screen_control_bandwidth(
    assembly: Assembly | None = None,
    *,
    bandwidth_fraction: float,
    first_mode_hz: float | None = None,
) -> dict[str, Any]:
    """Upper bound on closed-loop bandwidth from a named structural mode."""

    if bandwidth_fraction <= 0.0 or bandwidth_fraction >= 1.0:
        raise ValueError(
            "bandwidth_fraction must be in (0, 1); this screen does not "
            "default a decade-below-mode rule"
        )
    mode_hz = first_mode_hz
    mode_evidence = "declared"
    if mode_hz is None:
        mode_hz, mode_evidence = _mode_from_plant(assembly)
    if mode_hz is None:
        raise ValueError(
            "first_mode_hz is missing: pass it or identify kind first_mode_hz"
        )
    if mode_hz <= 0.0:
        raise ValueError("first_mode_hz must be positive")

    bound_hz = float(mode_hz) * float(bandwidth_fraction)
    report = {
        "ok": True,
        "schema": SCHEMA_ID,
        "first_mode_hz": float(mode_hz),
        "bandwidth_fraction": float(bandwidth_fraction),
        "control_bandwidth_hz": bound_hz,
        "mode_evidence": mode_evidence,
        "in_controller": False,
        "in_sim": False,
        "evidence": "computed",
        "fidelity": "estimated",
        "physical_validation": False,
        "citation": {
            "kind": "computed",
            "method": "f_bw = f_mode * bandwidth_fraction",
            "assumptions": (
                "the caller named the fraction of the first structural mode "
                "that may be used as a closed-loop bandwidth bound; the mode "
                "is not identified from hardware unless plant identification "
                "evidence is measured; not injected into firmware or MuJoCo"
            ),
        },
        "note": (
            "Declared/computed bandwidth screen. Identified hardware modes "
            "and a real-time controller stay missing unless supplied elsewhere."
        ),
    }
    if mode_evidence == "measured" and assembly is not None:
        payload = get_plant_identification(assembly) or {}
        for item in payload.get("parameters") or []:
            if item.get("kind") == _MODE_KIND and _SHA.match(
                str(item.get("measurement_sha256") or "")
            ):
                report["mode_measurement_sha256"] = item["measurement_sha256"]
                break
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


__all__ = ["SCHEMA_ID", "screen_control_bandwidth"]
