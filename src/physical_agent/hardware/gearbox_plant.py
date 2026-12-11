"""Gearbox plant card from catalogue rows. Backlash is not in MuJoCo.

Accuracy already consumes ``backlash_arcmin``. This hashes the reductions
that exist so a plant claim has something to point at. Lost motion in the
simulator stays missing.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

from .assembly import Assembly

SCHEMA_ID = "franklin.gearbox_plant.v1"


@gated("physical_agent.hardware.gearbox_plant.gearbox_plant_from_design")
def gearbox_plant_from_design(assembly: Assembly) -> dict[str, Any]:
    """List reductions and their declared backlash. Sim dead-band is missing."""

    rows = []
    for item in assembly.instances:
        params = item.part.parameters
        backlash = params.get("backlash_arcmin")
        ratio = params.get("ratio") or params.get("reduction")
        if backlash is None and ratio is None:
            if "gear" not in (item.part.category or "") and "gear" not in item.part.id:
                continue
        rows.append(
            {
                "instance_id": item.instance_id,
                "part_id": item.part.id,
                "ratio": ratio,
                "backlash_arcmin": backlash,
                "backlash_rad": (
                    math.radians(float(backlash) / 60.0) if backlash is not None else None
                ),
                "modelled_in_mujoco": False,
                "torque_ripple": "missing",
                "hysteresis": "missing",
            }
        )
    payload = {
        "ok": True,
        "schema": SCHEMA_ID,
        "reductions": rows,
        "count": len(rows),
        "sim_deadband": "missing",
        "fidelity": "declared",
        "physical_validation": False,
        "note": (
            "Catalogue backlash is available to accuracy.py. MuJoCo still "
            "simulates ideal joints."
        ),
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    return payload


__all__ = ["SCHEMA_ID", "gearbox_plant_from_design"]
