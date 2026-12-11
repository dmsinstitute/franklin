"""Brake-formed unfold of prismatic sheet. Not a K-factor table or CAD SM.

A real unfold needs a measured K-factor, an inner radius, and thickness.
None of those is defaulted. Cylinders, drawn cups, and corner reliefs stay
missing. The blank is estimated developed length, not a CAM toolpath.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any

SCHEMA_ID = "franklin.sheet_metal_unfold.v1"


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


def _bend_allowance_m(
    *,
    angle_rad: float,
    inner_radius_m: float,
    thickness_m: float,
    k_factor: float,
) -> float:
    """Neutral-axis arc length. Assumes circular bend, constant K."""

    return float(angle_rad) * (float(inner_radius_m) + float(k_factor) * float(thickness_m))


@gated("physical_agent.hardware.sheet_metal.unfold_brake_bend")
def unfold_brake_bend(
    *,
    leg_a_inside_m: float,
    leg_b_inside_m: float,
    thickness_m: float,
    k_factor: float,
    inner_radius_m: float,
    angle_deg: float = 90.0,
) -> dict[str, Any]:
    """Developed length of one brake bend. Legs are inside-tangent lengths."""

    if thickness_m <= 0.0:
        raise ValueError("thickness_m must be positive; not substituting a gauge")
    if k_factor <= 0.0 or k_factor >= 1.0:
        raise ValueError("k_factor must be in (0, 1); not substituting 0.44")
    if inner_radius_m < 0.0:
        raise ValueError("inner_radius_m cannot be negative")
    if min(leg_a_inside_m, leg_b_inside_m) <= 0.0:
        raise ValueError("inside legs must be positive")
    if not 0.0 < angle_deg <= 180.0:
        raise ValueError("angle_deg must be in (0, 180]")

    angle_rad = math.radians(float(angle_deg))
    allowance = _bend_allowance_m(
        angle_rad=angle_rad,
        inner_radius_m=inner_radius_m,
        thickness_m=thickness_m,
        k_factor=k_factor,
    )
    developed = float(leg_a_inside_m) + float(leg_b_inside_m) + allowance
    report = {
        "ok": True,
        "schema": SCHEMA_ID,
        "kind": "brake_bend",
        "leg_a_inside_m": float(leg_a_inside_m),
        "leg_b_inside_m": float(leg_b_inside_m),
        "thickness_m": float(thickness_m),
        "k_factor": float(k_factor),
        "inner_radius_m": float(inner_radius_m),
        "angle_deg": float(angle_deg),
        "bend_allowance_m": allowance,
        "developed_length_m": developed,
        "blank_polyline_m": [
            [0.0, 0.0],
            [developed, 0.0],
            [developed, thickness_m],
            [0.0, thickness_m],
        ],
        "bend_line_s_m": float(leg_a_inside_m) + 0.5 * allowance,
        "evidence": "computed",
        "fidelity": "estimated",
        "physical_validation": False,
        "citation": {
            "kind": "computed",
            "method": "BA = θ (R + K t)",
            "assumptions": (
                "circular bend; constant K-factor; inside-tangent legs; "
                "no springback, no grain, no corner relief"
            ),
        },
        "note": "One brake bend. Not a CAD sheet-metal feature tree.",
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


@gated("physical_agent.hardware.sheet_metal.unfold_open_box")
def unfold_open_box(
    *,
    inner_length_m: float,
    inner_width_m: float,
    inner_height_m: float,
    thickness_m: float,
    k_factor: float,
    inner_radius_m: float,
) -> dict[str, Any]:
    """Five-sided open box: bottom plus four walls, four 90° bends."""

    if min(inner_length_m, inner_width_m, inner_height_m) <= 0.0:
        raise ValueError("inner box dimensions must be positive")
    allowance = unfold_brake_bend(
        leg_a_inside_m=inner_length_m,
        leg_b_inside_m=inner_height_m,
        thickness_m=thickness_m,
        k_factor=k_factor,
        inner_radius_m=inner_radius_m,
        angle_deg=90.0,
    )["bend_allowance_m"]
    # Cross blank: bottom centred, walls as rectangles offset by BA/2 each side.
    half_ba = allowance / 2.0
    l, w, h = float(inner_length_m), float(inner_width_m), float(inner_height_m)
    faces = {
        "bottom": {"origin_m": [0.0, 0.0], "size_m": [l, w]},
        "front": {
            "origin_m": [0.0, -h - half_ba],
            "size_m": [l, h],
        },
        "back": {
            "origin_m": [0.0, w + half_ba],
            "size_m": [l, h],
        },
        "left": {
            "origin_m": [-h - half_ba, 0.0],
            "size_m": [h, w],
        },
        "right": {
            "origin_m": [l + half_ba, 0.0],
            "size_m": [h, w],
        },
    }
    xs, ys = [], []
    for face in faces.values():
        ox, oy = face["origin_m"]
        sx, sy = face["size_m"]
        xs.extend([ox, ox + sx])
        ys.extend([oy, oy + sy])
    report = {
        "ok": True,
        "schema": SCHEMA_ID,
        "kind": "open_box",
        "inner_length_m": l,
        "inner_width_m": w,
        "inner_height_m": h,
        "thickness_m": float(thickness_m),
        "k_factor": float(k_factor),
        "inner_radius_m": float(inner_radius_m),
        "bend_allowance_m": allowance,
        "face_count": 5,
        "faces": faces,
        "blank_extents_m": [max(xs) - min(xs), max(ys) - min(ys)],
        "corner_reliefs": "missing",
        "evidence": "computed",
        "fidelity": "estimated",
        "physical_validation": False,
        "citation": {
            "kind": "computed",
            "method": "BA = θ (R + K t) on four 90° walls",
            "assumptions": (
                "open box, no lid; circular bends; constant K; no reliefs, "
                "no hems, no grain direction"
            ),
        },
        "note": "Five-sided unfold. Drawn cups, closed boxes, and reliefs stay missing.",
    }
    report["artifact_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "artifact_sha256"}
    )
    return report


__all__ = ["SCHEMA_ID", "unfold_brake_bend", "unfold_open_box"]
