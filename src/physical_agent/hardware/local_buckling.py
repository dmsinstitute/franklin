"""Plate buckling screen for a rectangular plate. Not shell FEA.

Simply-supported uniaxial plate: σ_cr = k π² E / (12 (1-ν²)) (t/b)² with k=4
unless a declared buckling coefficient is supplied. Missing E, ν, t, or b is
a refuse, not a silent steel default.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

SCHEMA_ID = "franklin.local_buckling.v1"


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


@gated("physical_agent.hardware.local_buckling.plate_buckling_stress")
def plate_buckling_stress(
    *,
    youngs_modulus_pa: float,
    poisson_ratio: float,
    thickness_m: float,
    width_m: float,
    k_factor: float = 4.0,
    applied_stress_pa: float | None = None,
) -> dict[str, Any]:
    """Critical uniaxial stress of a simply-supported rectangular plate."""

    if youngs_modulus_pa <= 0.0:
        raise ValueError("Young's modulus must be positive")
    if not 0.0 < poisson_ratio < 0.5:
        raise ValueError("Poisson's ratio must be in (0, 0.5); not substituting 0.3")
    if thickness_m <= 0.0 or width_m <= 0.0:
        raise ValueError("thickness and plate width must be positive")
    if k_factor <= 0.0:
        raise ValueError("buckling coefficient k must be positive")

    denom = 12.0 * (1.0 - poisson_ratio**2)
    sigma_cr = (
        k_factor
        * (math.pi**2)
        * youngs_modulus_pa
        / denom
        * (thickness_m / width_m) ** 2
    )
    ratio = None if applied_stress_pa is None else float(applied_stress_pa) / sigma_cr
    report = {
        "ok": True,
        "schema": SCHEMA_ID,
        "sigma_cr_pa": float(sigma_cr),
        "applied_stress_pa": applied_stress_pa,
        "utilization": ratio,
        "k_factor": float(k_factor),
        "thickness_m": float(thickness_m),
        "width_m": float(width_m),
        "youngs_modulus_pa": float(youngs_modulus_pa),
        "poisson_ratio": float(poisson_ratio),
        "passed": None if ratio is None else ratio < 1.0,
        "evidence": "computed",
        "fidelity": "estimated",
        "physical_validation": False,
        "citation": {
            "kind": "computed",
            "method": "σ_cr = k π² E / (12 (1-ν²)) (t/b)²",
            "assumptions": (
                "simply-supported rectangular plate; uniaxial compression; "
                "elastic; k defaults to 4 if the caller did not name another "
                "edge condition; not local shell FEA"
            ),
        },
        "note": "Closed-form plate screen. Stiffened panels and shells stay missing.",
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


__all__ = ["SCHEMA_ID", "plate_buckling_stress"]
