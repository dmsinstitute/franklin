"""A 2D drawing: three views, dimensions, a hole table, and a title block.

A STEP file is what a machine reads. A drawing is what a person reads, and it is
still the document a quote is written against, an inspector measures to, and an
argument about a wrong part is settled with. Franklin had none — so a design
that was geometrically complete was still not something you could send to a shop
and get a price for.

This produces third-angle orthographic views as SVG: front, top and right,
projected from the part's own collision geometry, with overall dimensions, a
hole table keyed to the holes actually modelled, feature control frames from the
part's tolerance scheme, and a title block that says what it is and what it is
made of.

It is deliberately not a full drafting package. SECTION-A is an AABB cut
through the collision envelope — not hidden-line removal, not a detail or
auxiliary view. Every drawing says so on its face rather than implying otherwise.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
from typing import Any

import numpy as np

from .assembly import Assembly

MM = 1000.0

#: Third-angle: each view is placed on the side the observer looks from.
VIEWS: tuple[tuple[str, int, int, int], ...] = (
    # (name, horizontal axis, vertical axis, view normal)
    ("FRONT", 0, 2, 1),
    ("TOP", 0, 1, 2),
    ("RIGHT", 1, 2, 0),
)

#: Sheet sizes in millimetres, landscape.
SHEETS: dict[str, tuple[float, float]] = {
    "A4": (297.0, 210.0),
    "A3": (420.0, 297.0),
    "A2": (594.0, 420.0),
}


def _hole_features(part: Any) -> list[dict[str, Any]]:
    holes = []
    for port in part.ports:
        if port.kind not in {"clearance_hole", "tapped_hole", "bore"}:
            continue
        diameter = port.parameters.get("diameter_m")
        if diameter is None:
            continue
        matrix = port.transform.matrix
        holes.append(
            {
                "id": port.id,
                "kind": port.kind,
                "designation": port.designation or "",
                "diameter_m": float(diameter),
                "position_m": [float(value) for value in matrix[:3, 3]],
                "axis": [float(value) for value in matrix[:3, 2]],
            }
        )
    return holes


def _dimension(
    x1: float, y1: float, x2: float, y2: float, text: str, offset: float
) -> str:
    """An extension-line dimension with arrows, the way a drawing shows one."""

    horizontal = abs(y2 - y1) < 1e-9
    if horizontal:
        line_y = y1 - offset
        return (
            f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x1:.2f}" y2="{line_y - 2:.2f}" '
            f'class="ext"/>'
            f'<line x1="{x2:.2f}" y1="{y2:.2f}" x2="{x2:.2f}" y2="{line_y - 2:.2f}" '
            f'class="ext"/>'
            f'<line x1="{x1:.2f}" y1="{line_y:.2f}" x2="{x2:.2f}" y2="{line_y:.2f}" '
            f'class="dim" marker-start="url(#arrow)" marker-end="url(#arrow)"/>'
            f'<text x="{(x1 + x2) / 2:.2f}" y="{line_y - 2:.2f}" '
            f'class="dimtext" text-anchor="middle">{text}</text>'
        )
    line_x = x1 - offset
    return (
        f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{line_x - 2:.2f}" y2="{y1:.2f}" '
        f'class="ext"/>'
        f'<line x1="{x2:.2f}" y1="{y2:.2f}" x2="{line_x - 2:.2f}" y2="{y2:.2f}" '
        f'class="ext"/>'
        f'<line x1="{line_x:.2f}" y1="{y1:.2f}" x2="{line_x:.2f}" y2="{y2:.2f}" '
        f'class="dim" marker-start="url(#arrow)" marker-end="url(#arrow)"/>'
        f'<text x="{line_x - 3:.2f}" y="{(y1 + y2) / 2:.2f}" class="dimtext" '
        f'text-anchor="middle" transform="rotate(-90 {line_x - 3:.2f} '
        f'{(y1 + y2) / 2:.2f})">{text}</text>'
    )


@gated("physical_agent.hardware.drawing.part_drawing")
def part_drawing(
    assembly: Assembly,
    instance_id: str,
    *,
    sheet: str = "A3",
    scale: float | None = None,
) -> dict[str, Any]:
    """Three dimensioned orthographic views of one part, as SVG.

    ``scale`` is chosen to fit the sheet when not given, and rounded *down* to a
    preferred ratio — a drawing at 1:2.37 is not a drawing anybody uses.
    """

    if sheet not in SHEETS:
        raise ValueError(f"unknown sheet {sheet!r}; expected {sorted(SHEETS)}")
    instance = assembly.instance(instance_id)
    part = instance.part
    low, high = part.collision_mesh().bounds()
    size_mm = [(high[axis] - low[axis]) * MM for axis in range(3)]
    if min(size_mm) <= 0:
        raise ValueError(f"{instance_id} has no extent to draw")

    sheet_w, sheet_h = SHEETS[sheet]
    margin, gap = 18.0, 22.0
    frame_w, frame_h = sheet_w - 2 * margin, sheet_h - 2 * margin - 34.0

    # Three views laid out: FRONT bottom-left, TOP above it, RIGHT beside it.
    span_x = size_mm[0] + gap + size_mm[1]
    span_y = size_mm[2] + gap + size_mm[1]
    if scale is None:
        fit = min(frame_w / (span_x + 2 * gap), frame_h / (span_y + 2 * gap))
        preferred = (10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01)
        scale = next((item for item in preferred if item <= fit), 0.01)

    def _view_svg(
        name: str, h_axis: int, v_axis: int, normal: int, ox: float, oy: float
    ) -> str:
        width = size_mm[h_axis] * scale
        height = size_mm[v_axis] * scale
        parts = [
            f'<g class="view" data-view="{name}">',
            f'<rect x="{ox:.2f}" y="{oy:.2f}" width="{width:.2f}" '
            f'height="{height:.2f}" class="outline"/>',
            # Centre lines, as every drawing has.
            f'<line x1="{ox + width / 2:.2f}" y1="{oy - 4:.2f}" '
            f'x2="{ox + width / 2:.2f}" y2="{oy + height + 4:.2f}" class="centre"/>',
            f'<line x1="{ox - 4:.2f}" y1="{oy + height / 2:.2f}" '
            f'x2="{ox + width + 4:.2f}" y2="{oy + height / 2:.2f}" class="centre"/>',
        ]
        for hole in _hole_features(part):
            axis = np.asarray(hole["axis"])
            # Show a hole as a circle only on the view it runs into; on the
            # others it would be a pair of hidden lines this drawing does not do.
            if abs(axis[normal]) < 0.9:
                continue
            hx = (hole["position_m"][h_axis] * MM - low[h_axis] * MM) * scale
            # SVG y grows downward; drawings grow upward.
            hy = height - (
                (hole["position_m"][v_axis] * MM - low[v_axis] * MM) * scale
            )
            radius = hole["diameter_m"] * MM / 2.0 * scale
            parts.append(
                f'<circle cx="{ox + hx:.2f}" cy="{oy + hy:.2f}" '
                f'r="{max(radius, 0.4):.2f}" class="hole"/>'
                f'<line x1="{ox + hx - radius - 2:.2f}" y1="{oy + hy:.2f}" '
                f'x2="{ox + hx + radius + 2:.2f}" y2="{oy + hy:.2f}" class="centre"/>'
                f'<line x1="{ox + hx:.2f}" y1="{oy + hy - radius - 2:.2f}" '
                f'x2="{ox + hx:.2f}" y2="{oy + hy + radius + 2:.2f}" class="centre"/>'
            )
        parts.append(
            f'<text x="{ox:.2f}" y="{oy + height + 9:.2f}" class="label">{name}</text>'
        )
        parts.append("</g>")
        return "".join(parts)

    def _section_svg(ox: float, oy: float, width: float, height: float) -> str:
        """AABB section: hatched YZ rectangle. Not B-rep HLR."""

        hatch = []
        step = 3.0
        span = width + height
        offset = 0.0
        while offset < span:
            x1 = ox + min(offset, width)
            y1 = oy + max(0.0, offset - width)
            x2 = ox + max(0.0, offset - height)
            y2 = oy + min(offset, height)
            hatch.append(
                f'<line class="hatch" x1="{x1:.2f}" y1="{y1:.2f}" '
                f'x2="{x2:.2f}" y2="{y2:.2f}"/>'
            )
            offset += step
        return (
            f'<g class="view" data-view="SECTION-A">'
            f'<rect x="{ox:.2f}" y="{oy:.2f}" width="{width:.2f}" '
            f'height="{height:.2f}" class="outline"/>'
            + "".join(hatch)
            + f'<text x="{ox:.2f}" y="{oy + height + 9:.2f}" class="label">'
            "SECTION A-A (AABB)</text></g>"
        )

    front_w, front_h = size_mm[0] * scale, size_mm[2] * scale
    top_h = size_mm[1] * scale
    right_w = size_mm[1] * scale

    front_x, front_y = margin + gap, margin + 20.0 + top_h + gap
    top_x, top_y = front_x, margin + 20.0
    right_x, right_y = front_x + front_w + gap, front_y

    body = [
        _view_svg("TOP", 0, 1, 2, top_x, top_y),
        _view_svg("FRONT", 0, 2, 1, front_x, front_y),
        _view_svg("RIGHT", 1, 2, 0, right_x, right_y),
        _dimension(
            front_x, front_y + front_h, front_x + front_w, front_y + front_h,
            f"{size_mm[0]:.2f}", -10.0,
        ),
        _dimension(
            front_x, front_y, front_x, front_y + front_h,
            f"{size_mm[2]:.2f}", 10.0,
        ),
        _dimension(
            right_x, right_y + front_h, right_x + right_w, right_y + front_h,
            f"{size_mm[1]:.2f}", -10.0,
        ),
        _section_svg(right_x + right_w + gap, front_y, size_mm[1] * scale, front_h),
    ]

    # -- hole table ------------------------------------------------------- #
    holes = _hole_features(part)
    grouped: dict[tuple[str, float], int] = {}
    for hole in holes:
        key = (
            hole["designation"] or hole["kind"].replace("_", " "),
            round(hole["diameter_m"], 6),
        )
        grouped[key] = grouped.get(key, 0) + 1
    table_x, table_y = sheet_w - margin - 96.0, margin + 4.0
    if grouped:
        body.append(
            f'<text x="{table_x:.2f}" y="{table_y:.2f}" class="label">HOLES</text>'
        )
        for index, ((designation, diameter), count) in enumerate(
            sorted(grouped.items(), key=lambda item: -item[0][1])
        ):
            body.append(
                f'<text x="{table_x:.2f}" y="{table_y + 6 + index * 5:.2f}" '
                f'class="table">{count}× ⌀{diameter * MM:.2f} '
                f"{designation}</text>"
            )

    # -- feature control frames ------------------------------------------- #
    from .gdt import get_schemes

    scheme = next(
        (item for item in get_schemes(assembly) if item.part_id == part.id), None
    )
    if scheme is not None:
        gdt_y = table_y + 12 + len(grouped) * 5
        body.append(
            f'<text x="{table_x:.2f}" y="{gdt_y:.2f}" class="label">TOLERANCES</text>'
        )
        for index, frame in enumerate(scheme.frames):
            body.append(
                f'<text x="{table_x:.2f}" y="{gdt_y + 6 + index * 5:.2f}" '
                f'class="table">{frame.feature}: {frame.render()}</text>'
            )
        body.append(
            f'<text x="{table_x:.2f}" y="{gdt_y + 8 + len(scheme.frames) * 5:.2f}" '
            f'class="table">General ±{scheme.general_linear_m * MM:g} mm, '
            f"±{scheme.general_angular_deg:g}°</text>"
        )

    # -- title block ------------------------------------------------------- #
    block_h = 26.0
    block_y = sheet_h - margin - block_h
    mass = part.estimated_mass_kg()
    mass_status = (
        part.parameters.get("mass_status", "declared")
        if part.mass_kg is not None
        else "estimated from geometry and density"
    )
    fields = [
        ("PART", part.name or part.id),
        ("ID", part.id),
        ("MATERIAL", part.material),
        ("MASS", "unknown" if mass is None else f"{mass:.4f} kg ({mass_status})"),
        ("SCALE", f"{scale:g}:1" if scale >= 1 else f"1:{1 / scale:g}"),
        ("UNITS", "millimetres"),
        ("PROJECTION", "third angle"),
        ("SHEET", sheet),
    ]
    body.append(
        f'<rect x="{margin:.2f}" y="{block_y:.2f}" '
        f'width="{sheet_w - 2 * margin:.2f}" height="{block_h:.2f}" class="block"/>'
    )
    for index, (key, value) in enumerate(fields):
        column, row = divmod(index, 4)
        tx = margin + 3 + column * ((sheet_w - 2 * margin) / 2)
        ty = block_y + 6 + row * 5.5
        body.append(
            f'<text x="{tx:.2f}" y="{ty:.2f}" class="field">{key}</text>'
            f'<text x="{tx + 26:.2f}" y="{ty:.2f}" class="value">'
            f"{_escape(str(value))}</text>"
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{sheet_w}mm" \
height="{sheet_h}mm" viewBox="0 0 {sheet_w} {sheet_h}">
<defs>
<marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="5" \
markerHeight="5" orient="auto"><path d="M0,1 L8,4 L0,7 z" fill="#111"/></marker>
</defs>
<style>
  svg {{ background: #fff; font-family: "Helvetica Neue", Arial, sans-serif; }}
  .outline {{ fill: none; stroke: #111; stroke-width: 0.5; }}
  .hole {{ fill: none; stroke: #111; stroke-width: 0.35; }}
  .centre {{ stroke: #7a8189; stroke-width: 0.18; stroke-dasharray: 3 1 0.6 1; }}
  .dim, .ext {{ stroke: #111; stroke-width: 0.18; }}
  .dimtext {{ font-size: 3.2px; fill: #111; }}
  .label {{ font-size: 3.6px; fill: #111; letter-spacing: 0.4px; }}
  .table {{ font-size: 3px; fill: #111; }}
  .block {{ fill: none; stroke: #111; stroke-width: 0.4; }}
  .field {{ font-size: 2.6px; fill: #6a7178; letter-spacing: 0.5px; }}
  .value {{ font-size: 3.2px; fill: #111; }}
  .hatch {{ stroke: #111; stroke-width: 0.15; }}
  .note {{ font-size: 2.6px; fill: #6a7178; }}
</style>
<rect x="{margin / 2:.2f}" y="{margin / 2:.2f}" \
width="{sheet_w - margin:.2f}" height="{sheet_h - margin:.2f}" class="block"/>
{"".join(body)}
<text x="{margin:.2f}" y="{block_y - 3:.2f}" class="note">Dimensioned general \
arrangement from the modelled envelope. SECTION-A is an AABB cut, not \
hidden-line removal or a detail/auxiliary view. Not a released manufacturing drawing.</text>
</svg>
"""
    return {
        "schema": "franklin.drawing.v1",
        "instance_id": instance_id,
        "part_id": part.id,
        "sheet": sheet,
        "scale": scale,
        "size_mm": [round(value, 3) for value in size_mm],
        "hole_count": len(holes),
        "hole_table": [
            {"designation": key[0], "diameter_m": key[1], "quantity": count}
            for key, count in sorted(grouped.items(), key=lambda item: -item[0][1])
        ],
        "has_tolerance_scheme": scheme is not None,
        "svg": svg,
        "svg_sha256": hashlib.sha256(svg.encode()).hexdigest(),
        "scope": (
            "three third-angle views of the part's bounding profile with holes "
            "shown on the view their axis runs into. No sections, no hidden "
            "lines, no auxiliary views."
        ),
        "fidelity": "measured",
        "physical_validation": False,
    }


def _escape(value: str) -> str:
    return (
        value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )


@gated("physical_agent.hardware.drawing.assembly_drawings")
def assembly_drawings(
    assembly: Assembly, *, sheet: str = "A3", fabricated_only: bool = True
) -> dict[str, Any]:
    """A drawing per part that has to be made.

    Bought parts get no drawing on purpose: you do not draw a bearing, you order
    it by designation, and a drawing of one is a document nobody needs and
    somebody will eventually try to make a part from.
    """

    drawings: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for instance in sorted(assembly.instances, key=lambda item: item.instance_id):
        procurement = instance.part.parameters.get("procurement")
        if fabricated_only and procurement not in {"fabricate", None}:
            skipped.append(
                {
                    "instance_id": instance.instance_id,
                    "reason": f"{procurement}: ordered by designation, not drawn",
                }
            )
            continue
        try:
            drawing = part_drawing(assembly, instance.instance_id, sheet=sheet)
        except ValueError as exc:
            skipped.append(
                {"instance_id": instance.instance_id, "reason": str(exc)}
            )
            continue
        drawings.append(drawing)
    return {
        "schema": "franklin.drawing_set.v1",
        "assembly_id": assembly.id,
        "drawing_count": len(drawings),
        "drawings": drawings,
        "skipped": skipped,
        "sheet": sheet,
    }


__all__ = [
    "SHEETS",
    "VIEWS",
    "assembly_drawings",
    "part_drawing",
]
