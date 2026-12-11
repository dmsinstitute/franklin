"""Engineer-facing trade matrix that preserves solved constraints.

Candidates are compared on mass, envelope, and requirement outcomes. Cost,
schedule, and purchasing stay refused. A row that was already solved on the
baseline is listed so a swap cannot quietly drop it.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

import numpy as np

from .assembly import Assembly

SCHEMA_ID = "franklin.trade_matrix.v1"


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


def _requirement_ids(assembly: Assembly) -> list[str]:
    from .requirements import get_requirements

    return [item.id for item in get_requirements(assembly)]


def _metrics(assembly: Assembly) -> dict[str, Any]:
    placements = assembly.solve()
    origins = [
        placements[item.instance_id].matrix[:3, 3] for item in assembly.instances
    ]
    mesh = assembly.mesh()
    low, high = mesh.bounds()
    masses = [item.part.estimated_mass_kg() for item in assembly.instances]
    known = [float(m) for m in masses if m is not None]
    missing_mass = len(masses) - len(known)
    size = [float(hi - lo) for lo, hi in zip(low, high, strict=True)]
    return {
        "instance_count": len(assembly.instances),
        "scene_sha256": assembly.scene_sha256(),
        "mass_kg": sum(known) if known else None,
        "mass_status": "estimated" if known else "missing",
        "mass_unknown_count": missing_mass,
        "envelope_m": size,
        "centroid_m": [float(v) for v in np.mean(origins, axis=0)] if origins else None,
        "requirement_ids": _requirement_ids(assembly),
    }


@gated("physical_agent.hardware.trade_matrix.compare_trade")
def compare_trade(
    baseline: Assembly,
    challenger: Assembly,
    *,
    solved_constraint_ids: list[str] | None = None,
    title: str = "",
) -> dict[str, Any]:
    """Compare two assemblies. Does not include cost or schedule."""

    base = _metrics(baseline)
    chal = _metrics(challenger)
    solved = list(solved_constraint_ids or [])
    base_req = set(base["requirement_ids"])
    chal_req = set(chal["requirement_ids"])
    dropped = sorted(base_req - chal_req)
    report = {
        "ok": True,
        "schema": SCHEMA_ID,
        "title": title,
        "baseline": base,
        "challenger": chal,
        "delta": {
            "instance_count": chal["instance_count"] - base["instance_count"],
            "mass_kg": (
                None
                if base["mass_kg"] is None or chal["mass_kg"] is None
                else chal["mass_kg"] - base["mass_kg"]
            ),
            "envelope_m": [
                chal["envelope_m"][i] - base["envelope_m"][i] for i in range(3)
            ],
        },
        "solved_constraint_ids": solved,
        "dropped_requirement_ids": dropped,
        "preserved_solved_constraints": not dropped,
        "cost": "refused",
        "schedule": "refused",
        "fidelity": "computed",
        "physical_validation": False,
        "note": (
            "Mass/envelope/requirement-id comparison. Purchasing and schedule "
            "are refused. Requirement *pass* is not inferred here — run "
            "check_requirements on each candidate."
        ),
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


__all__ = ["SCHEMA_ID", "compare_trade"]
