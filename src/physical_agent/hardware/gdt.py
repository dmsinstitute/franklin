"""Geometric tolerancing, and the one calculation that makes it worth having.

A dimension without a tolerance is a wish. Franklin could state a fit between a
bore and a shaft — ISO 286 limits on a diameter — and nothing at all about
*where* features are: a four-bolt pattern could be drawn perfectly and made with
every hole a millimetre off, and no part of the model would object.

The centre of this module is the relationship between positional tolerance and
clearance, because that is the one a bolted joint actually turns on:

    T = H − F

The positional tolerance zone diameter available to a hole is the clearance
hole diameter less the fastener diameter. Split it between the two mating parts
and each gets half — the *floating fastener* case, where both parts have
clearance holes and a screw and nut pass through. Where one part is tapped the
screw is fixed in it, so that part gets half the budget and the clearance part
gets the rest: the *fixed fastener* case, ``T = (H − F)/2``.

Get this wrong and the parts do not go together. It is the most common reason a
first article does not assemble, and it is arithmetic — which is exactly the
kind of thing a design tool should be doing rather than leaving to a note on a
drawing.

Maximum material condition is here too, because a positional tolerance quoted
without it throws away real, free tolerance: a hole made larger than its minimum
size can be further out of position by exactly the difference, and a shop that
is not told this scraps parts that would have worked.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: The characteristics Franklin can state, with their ASME Y14.5 symbols.
CHARACTERISTICS: dict[str, dict[str, str]] = {
    "straightness": {"symbol": "—", "kind": "form", "datums": "none"},
    "flatness": {"symbol": "⏥", "kind": "form", "datums": "none"},
    "circularity": {"symbol": "○", "kind": "form", "datums": "none"},
    "cylindricity": {"symbol": "⌭", "kind": "form", "datums": "none"},
    "profile_of_a_line": {"symbol": "⌒", "kind": "profile", "datums": "optional"},
    "profile_of_a_surface": {"symbol": "⌓", "kind": "profile", "datums": "optional"},
    "perpendicularity": {"symbol": "⊥", "kind": "orientation", "datums": "required"},
    "angularity": {"symbol": "∠", "kind": "orientation", "datums": "required"},
    "parallelism": {"symbol": "∥", "kind": "orientation", "datums": "required"},
    "position": {"symbol": "⌖", "kind": "location", "datums": "required"},
    "concentricity": {"symbol": "◎", "kind": "location", "datums": "required"},
    "symmetry": {"symbol": "⌯", "kind": "location", "datums": "required"},
    "circular_runout": {"symbol": "↗", "kind": "runout", "datums": "required"},
    "total_runout": {"symbol": "⌰", "kind": "runout", "datums": "required"},
}

MaterialCondition = Literal["RFS", "MMC", "LMC"]

#: Which characteristics may carry a material-condition modifier. Form controls
#: cannot: flatness of a surface has nothing to do with how much material is on
#: it, and a tool that let you write it would be teaching a mistake.
MODIFIABLE = frozenset(
    {"position", "perpendicularity", "angularity", "parallelism", "symmetry"}
)


class Datum(BaseModel):
    """A reference the part is measured from."""

    model_config = ConfigDict(extra="forbid")

    label: str
    #: Which feature on the part is the datum: a face, a bore, a site id.
    feature: str
    #: ``plane``, ``axis``, or ``point``.
    kind: Literal["plane", "axis", "point"] = "plane"
    note: str = ""


class FeatureControlFrame(BaseModel):
    """One geometric control on one feature: the box on the drawing."""

    model_config = ConfigDict(extra="forbid")

    #: Feature this controls — a port id, a face name, a hole pattern id.
    feature: str
    characteristic: str
    #: Zone size, metres. Diametral for position on a hole.
    tolerance_m: float
    diametral: bool = True
    material_condition: MaterialCondition = "RFS"
    #: Primary, secondary, tertiary datum labels, in order.
    datums: list[str] = Field(default_factory=list)
    note: str = ""

    @gated("physical_agent.hardware.gdt.FeatureControlFrame.validate_frame")
    def validate_frame(self) -> list[str]:
        """Problems that would make this frame meaningless on a drawing."""

        problems: list[str] = []
        entry = CHARACTERISTICS.get(self.characteristic)
        if entry is None:
            return [
                f"unknown characteristic {self.characteristic!r}; known: "
                f"{sorted(CHARACTERISTICS)}"
            ]
        if self.tolerance_m <= 0:
            problems.append("a tolerance zone must have a positive size")
        if entry["datums"] == "required" and not self.datums:
            problems.append(
                f"{self.characteristic} is measured *relative to* something, so "
                "it needs at least a primary datum"
            )
        if entry["datums"] == "none" and self.datums:
            problems.append(
                f"{self.characteristic} is a form control: it is a property of "
                "the feature itself and cannot reference a datum"
            )
        if self.material_condition != "RFS" and self.characteristic not in MODIFIABLE:
            problems.append(
                f"{self.characteristic} cannot take a material-condition "
                f"modifier; {self.material_condition} on it means nothing"
            )
        if len(set(self.datums)) != len(self.datums):
            problems.append("a datum cannot appear twice in one frame")
        return problems

    def render(self) -> str:
        """The feature control frame as it reads on a drawing."""

        entry = CHARACTERISTICS.get(self.characteristic, {"symbol": "?"})
        zone = f"{'⌀' if self.diametral else ''}{self.tolerance_m * 1000:g}"
        modifier = {"MMC": "Ⓜ", "LMC": "Ⓛ", "RFS": ""}[self.material_condition]
        cells = [entry["symbol"], f"{zone}{modifier}", *self.datums]
        return "│" + "│".join(cells) + "│"


class ToleranceScheme(BaseModel):
    """Every datum and control on one part."""

    model_config = ConfigDict(extra="forbid")

    part_id: str
    datums: list[Datum] = Field(default_factory=list)
    frames: list[FeatureControlFrame] = Field(default_factory=list)
    #: General tolerance for anything not otherwise controlled.
    general_linear_m: float = 0.0002
    general_angular_deg: float = 0.5

    @gated("physical_agent.hardware.gdt.ToleranceScheme.validate_scheme")
    def validate_scheme(self) -> list[str]:
        problems: list[str] = []
        labels = {item.label for item in self.datums}
        if len(labels) != len(self.datums):
            problems.append("two datums share a label")
        for frame in self.frames:
            problems.extend(
                f"{frame.feature} {frame.characteristic}: {item}"
                for item in frame.validate_frame()
            )
            missing = [item for item in frame.datums if item not in labels]
            if missing:
                problems.append(
                    f"{frame.feature} {frame.characteristic} references datum(s) "
                    f"{missing} that the part does not define"
                )
        return problems

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["problems"] = self.validate_scheme()
        payload["frames_rendered"] = [
            {"feature": item.feature, "frame": item.render()} for item in self.frames
        ]
        return payload


def positional_tolerance(
    clearance_hole_m: float,
    fastener_m: float,
    *,
    fixed_fastener: bool = False,
) -> dict[str, Any]:
    """How far out of position a bolt hole may be and still assemble.

    ``T = H − F`` for a floating fastener — both parts clearance-drilled, a
    screw and nut through them — shared between the two parts, so each gets
    ``(H − F)/2`` if the budget is split evenly.

    ``T = (H − F)/2`` for a fixed fastener: one part is tapped, so the screw's
    axis is fixed in it and that part cannot use half the clearance to move.

    This is the arithmetic that decides whether a first article goes together,
    and it is the thing most often left as a note saying "typ." on a drawing.
    """

    if clearance_hole_m <= 0 or fastener_m <= 0:
        raise ValueError("hole and fastener diameters must be positive")
    clearance = clearance_hole_m - fastener_m
    if clearance <= 0:
        return {
            "tolerance_m": 0.0,
            "clearance_m": clearance,
            "assemblable": False,
            "detail": (
                f"a {fastener_m * 1000:.2f} mm fastener does not pass a "
                f"{clearance_hole_m * 1000:.2f} mm hole at all, let alone with "
                "position tolerance"
            ),
        }
    total = clearance / 2.0 if fixed_fastener else clearance
    per_part = total if fixed_fastener else total / 2.0
    return {
        "tolerance_m": round(per_part, 8),
        "total_tolerance_m": round(total, 8),
        "clearance_m": round(clearance, 8),
        "case": "fixed_fastener" if fixed_fastener else "floating_fastener",
        "formula": (
            "T = (H - F)/2 per part, one part tapped"
            if fixed_fastener
            else "T = H - F shared, split evenly between two clearance parts"
        ),
        "assemblable": True,
        "detail": (
            f"⌀{per_part * 1000:.3f} positional tolerance at MMC on each part's "
            f"holes, from {clearance * 1000:.3f} mm of clearance between a "
            f"{fastener_m * 1000:.2f} mm fastener and a "
            f"{clearance_hole_m * 1000:.2f} mm hole"
        ),
    }


def bonus_tolerance(
    actual_size_m: float, mmc_size_m: float, *, internal: bool = True
) -> dict[str, Any]:
    """Extra positional tolerance earned by departing from maximum material.

    A hole drilled larger than its smallest permitted size has more room for the
    fastener, so it may be further out of position by exactly that much. A shop
    not told this scraps parts that would have assembled perfectly — which is
    why ``Ⓜ`` on the frame is worth the ink.
    """

    departure = (
        actual_size_m - mmc_size_m if internal else mmc_size_m - actual_size_m
    )
    return {
        "bonus_m": round(max(departure, 0.0), 8),
        "actual_size_m": actual_size_m,
        "mmc_size_m": mmc_size_m,
        "feature": "internal" if internal else "external",
        "detail": (
            f"{max(departure, 0.0) * 1000:.3f} mm of bonus tolerance from making "
            f"the feature {abs(departure) * 1000:.3f} mm away from maximum "
            "material condition"
        )
        if departure > 0
        else "at maximum material condition: no bonus tolerance",
    }


def scheme_for_bolt_pattern(
    part_id: str,
    pattern_id: str,
    clearance_hole_m: float,
    fastener_m: float,
    *,
    fixed_fastener: bool = False,
    datums: list[Datum] | None = None,
) -> ToleranceScheme:
    """A ready-made, arithmetically correct scheme for one bolt pattern.

    The positional tolerance is computed from the clearance rather than picked,
    and it is stated at MMC because that is what makes it achievable.
    """

    position = positional_tolerance(
        clearance_hole_m, fastener_m, fixed_fastener=fixed_fastener
    )
    resolved = datums or [
        Datum(label="A", feature="primary_face", kind="plane",
              note="the face the part seats on"),
        Datum(label="B", feature="primary_edge", kind="plane",
              note="the edge it registers against"),
        Datum(label="C", feature="secondary_edge", kind="plane"),
    ]
    return ToleranceScheme(
        part_id=part_id,
        datums=resolved,
        frames=[
            FeatureControlFrame(
                feature=pattern_id,
                characteristic="position",
                tolerance_m=float(position["tolerance_m"]),
                diametral=True,
                material_condition="MMC",
                datums=[item.label for item in resolved],
                note=str(position["detail"]),
            ),
            FeatureControlFrame(
                feature="primary_face",
                characteristic="flatness",
                tolerance_m=0.0001,
                diametral=False,
                note="the seating face; a bowed one preloads the joint unevenly",
            ),
        ],
    )


def get_schemes(assembly: Any) -> list[ToleranceScheme]:
    raw = assembly.parameter_records.get("tolerance_schemes") or []
    return [ToleranceScheme.model_validate(item) for item in raw]


@gated("gdt.set_schemes")
def set_schemes(assembly: Any, schemes: list[ToleranceScheme]) -> None:
    assembly.parameter_records["tolerance_schemes"] = [
        item.model_dump(mode="json") for item in schemes
    ]


@gated("gdt.check_tolerances")
def check_tolerances(assembly: Any) -> dict[str, Any]:
    """Validate every declared scheme, and say which parts have none."""

    schemes = get_schemes(assembly)
    by_part = {item.part_id: item for item in schemes}
    entries: list[dict[str, Any]] = []
    for scheme in schemes:
        problems = scheme.validate_scheme()
        entries.append(
            {
                "part_id": scheme.part_id,
                "ok": not problems,
                "datum_count": len(scheme.datums),
                "frame_count": len(scheme.frames),
                "problems": problems,
                "frames": [
                    {
                        "feature": item.feature,
                        "characteristic": item.characteristic,
                        "rendered": item.render(),
                    }
                    for item in scheme.frames
                ],
            }
        )

    fabricated = [
        item.instance_id
        for item in assembly.instances
        if item.part.parameters.get("procurement") == "fabricate"
        and item.part.id not in by_part
    ]
    payload: dict[str, Any] = {
        "schema": "franklin.tolerances.v1",
        "assembly_id": assembly.id,
        "ok": bool(entries) and all(item["ok"] for item in entries),
        "scheme_count": len(entries),
        "schemes": entries,
        "fabricated_parts_without_a_scheme": fabricated,
        "scope": (
            "validates that declared feature control frames are well formed and "
            "that positional tolerances follow from the clearance they have. It "
            "does not inspect a part, and it does not verify that a shop can "
            "hold what is asked for."
        ),
        "fidelity": "declared",
        "physical_validation": False,
    }
    payload["artifact_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode()
    ).hexdigest()
    return payload


__all__ = [
    "CHARACTERISTICS",
    "MODIFIABLE",
    "Datum",
    "FeatureControlFrame",
    "ToleranceScheme",
    "bonus_tolerance",
    "check_tolerances",
    "get_schemes",
    "positional_tolerance",
    "scheme_for_bolt_pattern",
    "set_schemes",
]
