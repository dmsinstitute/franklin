"""What a shop needs that a solid model does not contain.

A STEP file tells a machinist the shape. It does not tell them which drill, how
deep, in what order, which holes get tapped, or what the blank has to be before
it is bent. Those are the documents a quote is written against, and Franklin
produced none of them — so a design that was geometrically complete still could
not be sent anywhere.

Three outputs, all derived from geometry that now exists rather than typed in:

**Drill schedules.** Every hole in a part, in that part's own coordinates,
grouped by the tool that makes it. A clearance hole names its drill; a tapped
hole names its *tapping* drill and the tap that follows, because those are two
different tools and the tap drill is not the thread size. Ordered largest first,
which is the order that keeps a small drill from wandering into a big one.

**Bend tables.** For sheet parts: bend angle, inside radius, K-factor, and the
bend allowance and deduction computed from them, so the flat blank is the right
size. The formulae are the standard ones (``BA = π/180·A·(R + K·T)``,
``BD = 2·OSSB − BA``), and the K-factor is stated rather than buried, because it
is the number that moves a part out of tolerance.

**Flat patterns.** The developed blank with its holes placed on it, ready for
a waterjet or laser, with the manufacturability rules that actually bite: a
flange too short to hold in a brake, a hole too close to a bend line to survive
it, a bend radius too tight for the alloy.

Nothing here is a CAM post-processor and none of it claims to be. It is the
information a shop asks for on the phone.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .fasteners import THREADS

#: K-factor by ratio of inside bend radius to thickness. The neutral axis moves
#: outward as the bend opens up; below 1:1 the material stretches much more.
K_FACTOR_BY_R_OVER_T: tuple[tuple[float, float], ...] = (
    (0.5, 0.33),
    (1.0, 0.38),
    (2.0, 0.42),
    (3.0, 0.44),
    (float("inf"), 0.46),
)

#: Minimum inside bend radius as a multiple of thickness, by material family.
#: Bending tighter than this cracks the outside fibre; it is the single most
#: common reason a sheet part comes back from a brake unusable.
MIN_BEND_RADIUS_BY_FAMILY: dict[str, float] = {
    "aluminium": 1.0,
    "steel": 0.5,
    "stainless": 0.5,
    "titanium": 2.5,
    "magnesium": 5.0,
    "copper_alloy": 0.5,
    "polymer": 3.0,
    "composite": 8.0,
    "other": 1.5,
}

#: A flange shorter than this cannot be held in a press brake: the die shoulder
#: is under it. Expressed as a multiple of thickness plus the inside radius.
MIN_FLANGE_THICKNESSES = 4.0

#: A hole nearer a bend than this distorts into an oval as the metal moves.
MIN_HOLE_TO_BEND_THICKNESSES = 1.5


def k_factor(inside_radius_m: float, thickness_m: float) -> float:
    """K-factor for a bend, from the radius-to-thickness ratio."""

    if thickness_m <= 0:
        raise ValueError("thickness must be positive")
    ratio = inside_radius_m / thickness_m
    for limit, value in K_FACTOR_BY_R_OVER_T:
        if ratio <= limit:
            return value
    return K_FACTOR_BY_R_OVER_T[-1][1]  # pragma: no cover - inf covers it


def bend_allowance_m(
    angle_deg: float, inside_radius_m: float, thickness_m: float, k: float | None = None
) -> float:
    """Arc length of the neutral axis through the bend."""

    factor = k_factor(inside_radius_m, thickness_m) if k is None else k
    return math.radians(angle_deg) * (inside_radius_m + factor * thickness_m)


def bend_deduction_m(
    angle_deg: float, inside_radius_m: float, thickness_m: float, k: float | None = None
) -> float:
    """How much shorter the blank is than the sum of the outside dimensions."""

    outside_setback = (inside_radius_m + thickness_m) * math.tan(
        math.radians(angle_deg) / 2.0
    )
    return 2.0 * outside_setback - bend_allowance_m(
        angle_deg, inside_radius_m, thickness_m, k
    )


class DrillOperation(BaseModel):
    """One hole size on one part, with the tools that make it."""

    model_config = ConfigDict(extra="forbid")

    #: Nominal thread the hole serves, when it serves one.
    designation: str = ""
    #: ``bore`` is a plain machined hole — a bearing seat, a dowel, a shaft
    #: clearance. It is not a fastener hole and gets no tap, but it is still a
    #: tool and still has to appear on the schedule.
    kind: Literal["clearance_hole", "tapped_hole", "bore"]
    #: The drill that actually goes in the chuck.
    drill_diameter_m: float
    #: The tap that follows, for a tapped hole. Empty for a clearance hole.
    tap: str = ""
    depth_m: float
    through: bool
    quantity: int
    #: Hole centres in the part's own coordinates, ready for a print.
    positions_m: list[list[float]] = Field(default_factory=list)
    note: str = ""


class DrillSchedule(BaseModel):
    """Every hole in one part, grouped by tool and ordered for the machine."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    part_id: str
    material: str
    operations: list[DrillOperation] = Field(default_factory=list)

    @property
    def hole_count(self) -> int:
        return sum(item.quantity for item in self.operations)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["hole_count"] = self.hole_count
        payload["tool_changes"] = len(self.operations)
        return payload


@gated("physical_agent.hardware.shopfloor.drill_schedule")
def drill_schedule(assembly: Assembly) -> dict[str, Any]:
    """A drill schedule per part, from the holes modelled in its geometry.

    Holes are reported in the part's own frame, because that is the frame the
    part is set up in — world coordinates are the wrong answer to "where do I
    put the drill".
    """

    schedules: list[DrillSchedule] = []
    for instance in sorted(assembly.instances, key=lambda item: item.instance_id):
        part = instance.part
        grouped: dict[tuple[str, str, float, str], DrillOperation] = {}
        for port in part.ports:
            if port.kind not in {"clearance_hole", "tapped_hole", "bore"}:
                continue
            diameter = port.parameters.get("diameter_m")
            if diameter is None:
                continue
            designation = port.designation or ""
            thread = THREADS.get(designation)
            if port.kind == "tapped_hole" and thread is not None:
                # The tapping drill is not the thread size. Getting this wrong
                # is how a tap snaps off in a finished part.
                drill = thread.tap_drill_m
                tap = f"{designation} x {thread.pitch_m * 1000:.2f} tap"
                note = (
                    f"tap {designation}; the {drill * 1000:.2f} mm drill is the "
                    "tapping drill, not the thread diameter"
                )
            elif port.kind == "bore":
                # A bore is drilled and then bored or reamed to size; the
                # finishing operation is what holds the fit, and naming it is
                # the difference between a quote and a guess.
                drill = float(diameter)
                tap = ""
                fit = str(port.parameters.get("fit") or "")
                note = (
                    f"bore to {diameter * 1000:.2f}"
                    + (f" {fit}" if fit else " (no fit declared)")
                    + (f" — {port.parameters.get('note')}" if port.parameters.get("note") else "")
                )
            else:
                drill = float(diameter)
                tap = ""
                note = (
                    f"clearance for {designation}" if designation else "clearance hole"
                )
            depth = float(port.parameters.get("depth_m") or 0.0)
            key = (port.kind, designation, round(drill, 6), tap)
            operation = grouped.get(key)
            if operation is None:
                operation = DrillOperation(
                    designation=designation,
                    kind=port.kind,  # type: ignore[arg-type]
                    drill_diameter_m=drill,
                    tap=tap,
                    depth_m=depth,
                    through=depth <= 0.0 or depth >= _part_depth(part),
                    quantity=0,
                    note=note,
                )
                grouped[key] = operation
            operation.quantity += 1
            operation.depth_m = max(operation.depth_m, depth)
            operation.positions_m.append(
                [round(float(value), 6) for value in port.transform.position_m]
            )
        if not grouped:
            continue
        schedules.append(
            DrillSchedule(
                instance_id=instance.instance_id,
                part_id=part.id,
                material=part.material,
                # Largest drill first: a small drill dropped into a large hole
                # walks, and a large drill into a small pilot does not.
                operations=sorted(
                    grouped.values(),
                    key=lambda item: -item.drill_diameter_m,
                ),
            )
        )

    payload: dict[str, Any] = {
        "schema": "franklin.drill_schedule.v1",
        "assembly_id": assembly.id,
        "part_count": len(schedules),
        "hole_count": sum(item.hole_count for item in schedules),
        "parts": [item.as_dict() for item in schedules],
        "scope": (
            "hole locations and tools from the modelled geometry, in each "
            "part's own frame. Not a CAM post: no feeds, speeds, peck cycles, "
            "workholding, or datum scheme."
        ),
        "fidelity": "measured",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


def _part_depth(part: Any) -> float:
    low, high = part.collision_mesh().bounds()
    return float(high[2] - low[2])


class Bend(BaseModel):
    """One bend line on a sheet part."""

    model_config = ConfigDict(extra="forbid")

    id: str
    angle_deg: float
    inside_radius_m: float
    #: Distance from the datum edge to the bend line, along the flat.
    position_m: float
    direction: Literal["up", "down"] = "up"


class BendResult(BaseModel):
    """A bend with its allowance worked out and its rules checked."""

    model_config = ConfigDict(extra="forbid")

    id: str
    angle_deg: float
    inside_radius_m: float
    thickness_m: float
    k_factor: float
    bend_allowance_m: float
    bend_deduction_m: float
    direction: str
    minimum_flange_m: float
    problems: list[str] = Field(default_factory=list)


def bend_table(
    bends: list[Bend] | list[dict[str, Any]],
    *,
    thickness_m: float,
    material: str,
    flange_lengths_m: list[float] | None = None,
) -> dict[str, Any]:
    """Bend allowances and the blank length, with the brake's rules applied.

    ``flange_lengths_m`` are the outside dimensions of each face, in order. The
    flat length is their sum less the bend deductions — which is the whole
    reason this calculation exists, because a blank cut to the sum of the
    outside dimensions comes out too long by several millimetres per bend.
    """

    from .catalogue import resolve_material

    if thickness_m <= 0:
        raise ValueError("sheet thickness must be positive")
    entry = resolve_material(material)
    family = entry.family if entry is not None else "other"
    minimum_ratio = MIN_BEND_RADIUS_BY_FAMILY.get(
        family, MIN_BEND_RADIUS_BY_FAMILY["other"]
    )
    minimum_radius = minimum_ratio * thickness_m
    minimum_flange = MIN_FLANGE_THICKNESSES * thickness_m

    resolved = [
        item if isinstance(item, Bend) else Bend.model_validate(item)
        for item in bends
    ]
    results: list[BendResult] = []
    for bend in resolved:
        factor = k_factor(bend.inside_radius_m, thickness_m)
        problems: list[str] = []
        if bend.inside_radius_m < minimum_radius - 1e-9:
            problems.append(
                f"inside radius {bend.inside_radius_m * 1000:.2f} mm is below "
                f"{minimum_ratio:g}xT = {minimum_radius * 1000:.2f} mm for "
                f"{entry.name if entry else material}; the outside fibre will crack"
            )
        results.append(
            BendResult(
                id=bend.id,
                angle_deg=bend.angle_deg,
                inside_radius_m=bend.inside_radius_m,
                thickness_m=thickness_m,
                k_factor=factor,
                bend_allowance_m=bend_allowance_m(
                    bend.angle_deg, bend.inside_radius_m, thickness_m, factor
                ),
                bend_deduction_m=bend_deduction_m(
                    bend.angle_deg, bend.inside_radius_m, thickness_m, factor
                ),
                direction=bend.direction,
                minimum_flange_m=minimum_flange + bend.inside_radius_m,
                problems=problems,
            )
        )

    flanges = list(flange_lengths_m or [])
    flat_length: float | None = None
    if flanges:
        if len(flanges) != len(results) + 1:
            raise ValueError(
                f"{len(results)} bends make {len(results) + 1} flanges; "
                f"{len(flanges)} flange lengths were given"
            )
        flat_length = sum(flanges) - sum(item.bend_deduction_m for item in results)
        for index, length in enumerate(flanges):
            limit = minimum_flange + max(
                (item.inside_radius_m for item in results), default=0.0
            )
            if length < limit - 1e-9:
                results[min(index, len(results) - 1)].problems.append(
                    f"flange {index + 1} is {length * 1000:.1f} mm; a press brake "
                    f"cannot hold less than {limit * 1000:.1f} mm on this "
                    "thickness and radius"
                )

    payload: dict[str, Any] = {
        "schema": "franklin.bend_table.v1",
        "material": material,
        "resolved_material": entry.name if entry else None,
        "thickness_m": thickness_m,
        "minimum_inside_radius_m": minimum_radius,
        "minimum_flange_m": minimum_flange,
        "bends": [item.model_dump(mode="json") for item in results],
        "flange_lengths_m": flanges,
        "flat_length_m": flat_length,
        "sum_of_flanges_m": sum(flanges) if flanges else None,
        "total_bend_deduction_m": sum(item.bend_deduction_m for item in results),
        "ok": not any(item.problems for item in results),
        "formulae": {
            "bend_allowance": "BA = pi/180 * A * (R + K*T)",
            "bend_deduction": "BD = 2*(R+T)*tan(A/2) - BA",
            "flat_length": "sum(flange outside lengths) - sum(BD)",
        },
        "scope": (
            "air-bend geometry with a K-factor from the radius-to-thickness "
            "ratio. Springback, tooling width, grain direction and coining are "
            "not modelled; the shop's own tables win over these."
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


@gated("physical_agent.hardware.shopfloor.flat_pattern")
def flat_pattern(
    assembly: Assembly,
    instance_id: str,
    *,
    thickness_m: float,
    bends: list[Bend] | list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The developed blank for a sheet part, with its holes placed on it.

    The outline is the part's footprint in its own XY plane, extended along the
    bend direction by each bend's allowance. Holes are carried onto the blank
    and checked against the bend lines: a hole within 1.5 thicknesses of a bend
    distorts into an oval, and finding that out after the brake is expensive.
    """

    instance = assembly.instance(instance_id)
    part = instance.part
    low, high = part.collision_mesh().bounds()
    resolved = [
        item if isinstance(item, Bend) else Bend.model_validate(item)
        for item in (bends or [])
    ]
    table = bend_table(
        resolved, thickness_m=thickness_m, material=part.material
    )

    growth = sum(item["bend_allowance_m"] for item in table["bends"])
    outline = {
        "width_m": round(float(high[0] - low[0]), 6),
        "height_m": round(float(high[1] - low[1]) + growth, 6),
        "origin_m": [round(float(low[0]), 6), round(float(low[1]), 6)],
    }

    holes: list[dict[str, Any]] = []
    problems: list[str] = []
    clearance = MIN_HOLE_TO_BEND_THICKNESSES * thickness_m
    for port in part.ports:
        if port.kind not in {"clearance_hole", "tapped_hole"}:
            continue
        diameter = port.parameters.get("diameter_m")
        if diameter is None:
            continue
        x, y, _z = port.transform.position_m
        entry = {
            "port": port.id,
            "designation": port.designation,
            "diameter_m": float(diameter),
            "x_m": round(float(x), 6),
            "y_m": round(float(y), 6),
        }
        for bend in resolved:
            distance = abs(float(y) - bend.position_m) - float(diameter) / 2.0
            if distance < clearance:
                problem = (
                    f"hole {port.id} is {distance * 1000:.1f} mm from bend "
                    f"{bend.id}; below {clearance * 1000:.1f} mm "
                    f"({MIN_HOLE_TO_BEND_THICKNESSES:g}xT) it will pull oval. "
                    "Move it, or drill it after bending."
                )
                problems.append(problem)
                entry.setdefault("problems", []).append(problem)  # type: ignore[union-attr]
        holes.append(entry)

    payload: dict[str, Any] = {
        "schema": "franklin.flat_pattern.v1",
        "instance_id": instance_id,
        "part_id": part.id,
        "material": part.material,
        "thickness_m": thickness_m,
        "outline": outline,
        "blank_area_m2": round(outline["width_m"] * outline["height_m"], 8),
        "holes": holes,
        "bend_lines": [
            {
                "id": item.id,
                "position_m": item.position_m,
                "angle_deg": item.angle_deg,
                "direction": item.direction,
            }
            for item in resolved
        ],
        "bend_table": table,
        "problems": problems,
        "ok": not problems and table["ok"],
        "scope": (
            "an axis-aligned developed blank from the part's own footprint. It "
            "is not an unfold of a B-rep: a part with non-parallel bends or a "
            "curved flange needs a real unfolder."
        ),
        "fidelity": "estimated",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


def flat_pattern_dxf(pattern: dict[str, Any]) -> str:
    """The blank as a DXF, holes and all, for a waterjet or laser.

    Written as plain DXF entities rather than through a library so the output
    is deterministic and reviewable — a cutter reads LINE and CIRCLE, and this
    file is meant to be diffable in a repository.
    """

    outline = pattern["outline"]
    x0, y0 = outline["origin_m"]
    width, height = outline["width_m"], outline["height_m"]
    # Millimetres: every cutting shop's DXF is in millimetres, and a blank that
    # arrives a thousand times too small is the classic unit mistake.
    scale = 1000.0

    lines: list[str] = ["0", "SECTION", "2", "ENTITIES"]

    def _line(ax: float, ay: float, bx: float, by: float) -> None:
        lines.extend(
            [
                "0", "LINE", "8", "OUTLINE",
                "10", f"{ax * scale:.4f}", "20", f"{ay * scale:.4f}", "30", "0.0",
                "11", f"{bx * scale:.4f}", "21", f"{by * scale:.4f}", "31", "0.0",
            ]
        )

    corners = [
        (x0, y0), (x0 + width, y0), (x0 + width, y0 + height), (x0, y0 + height),
    ]
    for index, start in enumerate(corners):
        end = corners[(index + 1) % len(corners)]
        _line(start[0], start[1], end[0], end[1])

    for hole in pattern["holes"]:
        lines.extend(
            [
                "0", "CIRCLE", "8", "HOLES",
                "10", f"{hole['x_m'] * scale:.4f}",
                "20", f"{hole['y_m'] * scale:.4f}",
                "30", "0.0",
                "40", f"{hole['diameter_m'] / 2.0 * scale:.4f}",
            ]
        )

    # Bend lines go on their own layer. They are information for the brake, not
    # a path for the cutter — a machine that cuts them destroys the part, and
    # every cutting shop drops or ignores a layer it does not recognise.
    for bend in pattern.get("bend_lines", []):
        position = float(bend["position_m"])
        lines.extend(
            [
                "0", "LINE", "8", "BEND",
                "10", f"{x0 * scale:.4f}", "20", f"{position * scale:.4f}",
                "30", "0.0",
                "11", f"{(x0 + width) * scale:.4f}",
                "21", f"{position * scale:.4f}", "31", "0.0",
            ]
        )

    lines.extend(["0", "ENDSEC", "0", "EOF"])
    return "\n".join(lines) + "\n"


__all__ = [
    "K_FACTOR_BY_R_OVER_T",
    "MIN_BEND_RADIUS_BY_FAMILY",
    "MIN_HOLE_TO_BEND_THICKNESSES",
    "Bend",
    "BendResult",
    "DrillOperation",
    "DrillSchedule",
    "bend_allowance_m",
    "bend_deduction_m",
    "bend_table",
    "drill_schedule",
    "flat_pattern",
    "flat_pattern_dxf",
    "k_factor",
]
