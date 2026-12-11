"""Magnetoelectric hybrid. Catalogue only in v0 — no material stack."""

from __future__ import annotations

from typing import Any

from franklin_interface.catalogue import ROWS


def describe() -> dict[str, Any]:
    row = next(r for r in ROWS if r.id == "magnetoelectric")
    return row.as_dict()


def evaluate(**_kwargs: Any) -> dict[str, Any]:
    return {
        "mechanism": "magnetoelectric",
        "snr": None,
        "resolution_m": None,
        "depth_m": None,
        "bandwidth_hz": None,
        "safety_ok": None,
        "safety": {"ok": None},
        "missing": ["material_stack", "interface_loss", "conversion_efficiency"],
        "notes": ["device-dependent; no physics model in v0"],
        "physical_validation": False,
    }
