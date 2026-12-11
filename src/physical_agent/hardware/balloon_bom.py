"""Ballooned exploded BOM as SVG. Not illustrated work instructions.

Numbers follow instance order. Positions come from exploded_transforms.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
from typing import Any

from .assembly import Assembly
from .exploded import exploded_transforms

SCHEMA_ID = "franklin.balloon_bom.v1"
MM = 1000.0


@gated("physical_agent.hardware.balloon_bom.ballooned_explode")
def ballooned_explode(
    assembly: Assembly,
    *,
    factor: float = 1.5,
    sheet_mm: tuple[float, float] = (420.0, 297.0),
) -> dict[str, Any]:
    """Project exploded origins to XY and number them. Estimated."""

    exploded = exploded_transforms(assembly, factor=factor)
    items = []
    xs, ys = [], []
    for index, instance in enumerate(assembly.instances, start=1):
        matrix = exploded["transforms"][instance.instance_id]
        # Transform dump uses position_m
        pos = matrix.get("position_m") or [0.0, 0.0, 0.0]
        x, y = float(pos[0]) * MM, float(pos[1]) * MM
        xs.append(x)
        ys.append(y)
        items.append(
            {
                "balloon": index,
                "instance_id": instance.instance_id,
                "part_id": instance.part.id,
                "name": instance.part.name,
                "qty": 1,
                "xy_mm": [x, y],
            }
        )
    if not xs:
        raise ValueError("empty assembly")
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    margin = 30.0
    usable_w, usable_h = sheet_mm[0] - 2 * margin, sheet_mm[1] - 2 * margin - 40.0
    scale = min(usable_w / span_x, usable_h / span_y)
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_mm[0]}" '
        f'height="{sheet_mm[1]}" viewBox="0 0 {sheet_mm[0]} {sheet_mm[1]}">',
        "<style>text{font-family:sans-serif;font-size:8px} .b{fill:#fff;stroke:#111}"
        " .l{stroke:#111;stroke-width:0.4} .t{font-size:6px;fill:#333}</style>",
        f'<text x="{margin}" y="16">EXPLODED BOM (estimated AABB, not a drawing)</text>',
    ]
    for item in items:
        px = margin + (item["xy_mm"][0] - min_x) * scale
        py = margin + 24 + (max_y - item["xy_mm"][1]) * scale
        item["sheet_xy_mm"] = [px, py]
        body.append(
            f'<line class="l" x1="{px:.2f}" y1="{py:.2f}" '
            f'x2="{px + 14:.2f}" y2="{py - 10:.2f}"/>'
            f'<circle class="b" cx="{px + 18:.2f}" cy="{py - 12:.2f}" r="6"/>'
            f'<text x="{px + 18:.2f}" y="{py - 9:.2f}" text-anchor="middle">'
            f'{item["balloon"]}</text>'
        )
    table_y = sheet_mm[1] - 12 - 8 * min(len(items), 8)
    body.append(f'<text x="{margin}" y="{table_y - 8:.2f}" class="t">BALLOON  QTY  PART</text>')
    for item in items[:12]:
        table_y += 8
        body.append(
            f'<text x="{margin}" y="{table_y:.2f}" class="t">'
            f'{item["balloon"]:>3}   1   {item["name"]} ({item["instance_id"]})</text>'
        )
    body.append("</svg>")
    svg = "\n".join(body)
    digest = hashlib.sha256(svg.encode("utf-8")).hexdigest()
    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "svg": svg,
        "items": items,
        "factor": factor,
        "sha256": digest,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": "Numbered explode preview. Not a released ballooned drawing.",
        "exploded": {
            "centroid_m": exploded["centroid_m"],
            "instance_count": exploded["instance_count"],
        },
    }


__all__ = ["SCHEMA_ID", "ballooned_explode"]
