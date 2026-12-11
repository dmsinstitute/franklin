"""Tolerances and fits: whether the parts actually go together.

Every dimension in Franklin is nominal, which means an 8 mm shaft in an 8 mm
bore is a perfect zero-clearance fit in the model and an impossible assembly on
the bench. Real parts arrive somewhere inside a tolerance band, and whether two
of them mate — slide, locate, or need a press — is decided by where those bands
sit relative to each other.

This module implements the part of ISO 286 that matters for the fits this
catalogue actually uses: standard IT grades, the deviations for the common
shaft and hole classes, and the resulting clearance range. It also stacks
tolerances along a chain of mates, because four parts at plus or minus a tenth
cannot hold a two-tenth alignment however carefully each one is made.

What this is not: a GD&T engine. There are no datums, no form or position
tolerances, and no statistical stack-up — the worst case is arithmetic, which
is the conservative answer rather than the likely one.
"""

from __future__ import annotations

from ..harness_gate import gated

import bisect
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

#: ISO 286-1 nominal size steps, in millimetres: upper bound of each band.
SIZE_STEPS_MM = [3, 6, 10, 18, 30, 50, 80, 120, 180, 250, 315, 400, 500]

#: ISO 286-1 standard tolerance grades IT5..IT12, in micrometres, indexed by
#: the size band above.
IT_GRADES_UM: dict[int, list[int]] = {
    5: [4, 5, 6, 8, 9, 11, 13, 15, 18, 20, 23, 25, 27],
    6: [6, 8, 9, 11, 13, 16, 19, 22, 25, 29, 32, 36, 40],
    7: [10, 12, 15, 18, 21, 25, 30, 35, 40, 46, 52, 57, 63],
    8: [14, 18, 22, 27, 33, 39, 46, 54, 63, 72, 81, 89, 97],
    9: [25, 30, 36, 43, 52, 62, 74, 87, 100, 115, 130, 140, 155],
    10: [40, 48, 58, 70, 84, 100, 120, 140, 160, 185, 210, 230, 250],
    11: [60, 75, 90, 110, 130, 160, 190, 220, 250, 290, 320, 360, 400],
    12: [100, 120, 150, 180, 210, 250, 300, 350, 400, 460, 520, 570, 630],
}

#: Fundamental deviation for the shaft classes in use, in micrometres, by size
#: band. Negative means the shaft is smaller than nominal.
SHAFT_DEVIATION_UM: dict[str, list[int]] = {
    # e: loose running, f: running, g: sliding, h: location clearance
    "e": [-14, -20, -25, -32, -40, -50, -60, -72, -85, -100, -110, -125, -135],
    "f": [-6, -10, -13, -16, -20, -25, -30, -36, -43, -50, -56, -62, -68],
    "g": [-2, -4, -5, -6, -7, -9, -10, -12, -14, -15, -17, -18, -20],
    "h": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    # k, n, p: transition and interference
    "k": [0, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 4, 5],
    "n": [4, 8, 10, 12, 15, 17, 20, 23, 27, 31, 34, 37, 40],
    "p": [6, 12, 15, 18, 22, 26, 32, 37, 43, 50, 56, 62, 68],
}

#: Hole classes. H is the standard: lower deviation zero, band runs upward.
HOLE_DEVIATION_UM: dict[str, list[int]] = {
    "H": [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
}

FitClass = Literal[
    "H7/g6", "H7/h6", "H7/f7", "H8/f7", "H7/k6", "H7/n6", "H7/p6", "H11/h11"
]

#: What each named fit is for, so a report says something a person can act on.
FIT_INTENT: dict[str, str] = {
    "H7/g6": "sliding: locates closely, moves freely when lubricated",
    "H7/h6": "location clearance: goes together by hand, minimal play",
    "H7/f7": "running: rotates freely, normal lubrication",
    "H8/f7": "running: looser, tolerant of misalignment",
    "H7/k6": "transition: light tap to assemble, may be clearance or grip",
    "H7/n6": "transition to interference: needs a press, locates rigidly",
    "H7/p6": "press fit: permanent without heat, transmits torque",
    "H11/h11": "coarse clearance: sheet-metal and as-printed features",
}


class ToleranceBand(BaseModel):
    """A dimension with its permitted range, in metres."""

    model_config = ConfigDict(extra="forbid")

    nominal_m: float
    lower_m: float
    upper_m: float
    designation: str = ""

    @property
    def span_m(self) -> float:
        return self.upper_m - self.lower_m

    @property
    def minimum_m(self) -> float:
        return self.nominal_m + self.lower_m

    @property
    def maximum_m(self) -> float:
        return self.nominal_m + self.upper_m


class FitResult(BaseModel):
    """The clearance two mating features can actually have."""

    model_config = ConfigDict(extra="forbid")

    child: str
    parent: str
    designation: str
    nominal_m: float
    hole: ToleranceBand
    shaft: ToleranceBand
    minimum_clearance_m: float
    maximum_clearance_m: float
    kind: str
    intent: str = ""
    #: True when a port actually declared this fit, false when ``default_fit``
    #: stood in. Only a declared fit is evidence that the overlap between two
    #: mated parts is intended, which is what stops the interference check from
    #: demanding an air gap between parts that are meant to touch.
    declared: bool = False
    #: The mated ports the fit is between, so it can be traced back.
    child_port: str = ""
    parent_port: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class StackResult(BaseModel):
    """Worst-case accumulation along one chain of mates."""

    model_config = ConfigDict(extra="forbid")

    chain: list[str] = Field(default_factory=list)
    nominal_m: float = 0.0
    worst_case_m: float = 0.0
    contributors: list[dict[str, Any]] = Field(default_factory=list)


class FitReport(BaseModel):
    """Fits and stack-ups across a design."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    passed: bool = True
    fits: list[FitResult] = Field(default_factory=list)
    stacks: list[StackResult] = Field(default_factory=list)
    undimensioned: list[str] = Field(default_factory=list)
    #: Fits the author *did* declare and this module could not evaluate, with
    #: the reason. Lumping these in with ``undimensioned`` told an author who
    #: had specified a fit that they had not, which is the opposite of true.
    unevaluated: list[dict[str, str]] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["fit_count"] = len(self.fits)
        payload["method"] = "worst_case_arithmetic"
        payload["not_included"] = [
            "geometric tolerancing: no datums, form, or position",
            "statistical stack-up; worst case is conservative",
            "temperature, and any fit that depends on it",
        ]
        return payload


def size_band(nominal_m: float) -> int:
    """Index of the ISO 286 size step containing this nominal diameter.

    ``nominal_m`` is metres. The tables in ISO 286-1 stop at 500 mm, so a
    larger diameter is refused rather than clamped to the last row. Clamping
    returned the 400-500 mm tolerance for anything bigger and said nothing: a
    caller who passed millimetres by mistake got a plausible band roughly three
    times too loose, with no way to tell from the result. That is the exact
    shape of error the rest of this module exists to prevent.
    """

    millimetres = abs(nominal_m) * 1000.0
    if millimetres > SIZE_STEPS_MM[-1]:
        raise ValueError(
            f"nominal diameter {millimetres:.4g} mm is outside ISO 286-1, "
            f"which tabulates up to {SIZE_STEPS_MM[-1]} mm "
            f"(nominal_m is metres: {millimetres:.4g} mm was passed as "
            f"{nominal_m:.6g} m)"
        )
    index = bisect.bisect_left(SIZE_STEPS_MM, millimetres)
    return min(index, len(SIZE_STEPS_MM) - 1)


def it_tolerance_m(nominal_m: float, grade: int) -> float:
    """Standard tolerance IT<grade> at this nominal size, in metres."""

    if grade not in IT_GRADES_UM:
        raise ValueError(
            f"unsupported IT grade {grade}; have {sorted(IT_GRADES_UM)}"
        )
    return IT_GRADES_UM[grade][size_band(nominal_m)] / 1e6


def band(nominal_m: float, designation: str) -> ToleranceBand:
    """Tolerance band for a class such as ``H7`` or ``g6``."""

    letter, digits = designation[0], designation[1:]
    if not digits.isdigit():
        raise ValueError(f"malformed tolerance class {designation!r}")
    grade = int(digits)
    tolerance = it_tolerance_m(nominal_m, grade)
    index = size_band(nominal_m)

    if letter.isupper():
        if letter not in HOLE_DEVIATION_UM:
            raise ValueError(
                f"unsupported hole class {letter!r}; have "
                f"{sorted(HOLE_DEVIATION_UM)}"
            )
        lower = HOLE_DEVIATION_UM[letter][index] / 1e6
        return ToleranceBand(
            nominal_m=nominal_m,
            lower_m=lower,
            upper_m=lower + tolerance,
            designation=designation,
        )

    if letter not in SHAFT_DEVIATION_UM:
        raise ValueError(
            f"unsupported shaft class {letter!r}; have "
            f"{sorted(SHAFT_DEVIATION_UM)}"
        )
    deviation = SHAFT_DEVIATION_UM[letter][index] / 1e6
    if letter in {"e", "f", "g", "h"}:
        # Clearance shafts: the deviation is the upper limit.
        return ToleranceBand(
            nominal_m=nominal_m,
            lower_m=deviation - tolerance,
            upper_m=deviation,
            designation=designation,
        )
    # Transition and interference shafts: the deviation is the lower limit.
    return ToleranceBand(
        nominal_m=nominal_m,
        lower_m=deviation,
        upper_m=deviation + tolerance,
        designation=designation,
    )


@gated("fits.evaluate_fit")
def evaluate_fit(nominal_m: float, designation: str) -> dict[str, Any]:
    """Clearance range for a fit such as ``H7/g6`` at a nominal diameter."""

    if "/" not in designation:
        raise ValueError(
            f"a fit needs a hole and a shaft, e.g. 'H7/g6', not {designation!r}"
        )
    hole_class, shaft_class = designation.split("/", 1)
    hole = band(nominal_m, hole_class)
    shaft = band(nominal_m, shaft_class)
    minimum = hole.minimum_m - shaft.maximum_m
    maximum = hole.maximum_m - shaft.minimum_m
    if minimum >= 0:
        kind = "clearance"
    elif maximum <= 0:
        kind = "interference"
    else:
        kind = "transition"
    return {
        "designation": designation,
        "nominal_m": nominal_m,
        "hole": hole,
        "shaft": shaft,
        "minimum_clearance_m": minimum,
        "maximum_clearance_m": maximum,
        "kind": kind,
        "intent": FIT_INTENT.get(designation, ""),
    }


def _port_diameter(port: Any) -> float | None:
    value = port.parameters.get("diameter_m")
    return float(value) if value else None


@gated("fits.analyse_fits")
def analyse_fits(
    assembly: Assembly, *, default_fit: str = "H7/g6"
) -> FitReport:
    """Evaluate every bore/shaft mate in the design.

    A mate declares its fit in the child port's ``fit`` parameter; anything
    that does not gets ``default_fit`` and is listed as undimensioned, because
    an assumed fit is a decision somebody should have made on purpose.
    """

    report = FitReport(assembly_id=assembly.id)
    for mate in assembly.mates:
        try:
            child_port = assembly.instance(mate.child).part.port(mate.child_port)
            parent_port = assembly.instance(mate.parent).part.port(
                mate.parent_port
            )
        except KeyError:
            continue
        declared_fit = child_port.parameters.get("fit") or parent_port.parameters.get(
            "fit"
        )
        kinds = {child_port.kind, parent_port.kind}
        # Bore/shaft mates are evaluated automatically because that is what a
        # fit is normally between. Any *other* mate is evaluated too when a port
        # explicitly names a fit: an author who writes ``fit: "H7/p6"`` on a
        # pressed-in face has said what they mean, and refusing to read it left
        # the interference check with no evidence that the overlap was intended.
        if not kinds & {"bore", "shaft"} and not declared_fit:
            continue

        feature = f"{mate.child}.{mate.child_port}"
        nominal = _port_diameter(child_port) or _port_diameter(parent_port)
        if not nominal:
            if declared_fit:
                report.unevaluated.append(
                    {
                        "feature": feature,
                        "designation": str(declared_fit),
                        "reason": (
                            "the port declares a fit but no diameter_m, and a "
                            "tolerance band is a function of nominal size"
                        ),
                    }
                )
            else:
                report.undimensioned.append(feature)
            continue
        designation = str(declared_fit or default_fit)
        if not declared_fit:
            report.undimensioned.append(feature)
        try:
            evaluated = evaluate_fit(nominal, designation)
        except ValueError as exc:
            if declared_fit:
                report.unevaluated.append(
                    {
                        "feature": feature,
                        "designation": designation,
                        "reason": str(exc),
                    }
                )
            else:
                report.undimensioned.append(feature)
            continue
        report.fits.append(
            FitResult(
                child=mate.child,
                parent=mate.parent,
                child_port=mate.child_port,
                parent_port=mate.parent_port,
                declared=bool(declared_fit),
                **evaluated,
            )
        )

    # A design fails on fits when something that must slide cannot.
    report.passed = all(
        item.minimum_clearance_m >= 0
        for item in report.fits
        if item.kind == "clearance"
    )
    return report


@gated("physical_agent.hardware.fits.stack_up")
def stack_up(
    assembly: Assembly,
    chain: list[str],
    *,
    per_feature_m: float = 0.0001,
) -> StackResult:
    """Worst-case accumulation of tolerance along a chain of mated parts.

    Each hop contributes its own feature tolerance. Where a mate has a
    dimensioned fit the clearance range is used; otherwise ``per_feature_m``
    stands in for a machined feature, which is the honest thing to do when the
    model does not say.
    """

    result = StackResult(chain=list(chain))
    fits = {
        (item.parent, item.child): item for item in analyse_fits(assembly).fits
    }
    placements = assembly.solve()
    for parent, child in zip(chain, chain[1:], strict=False):
        fit = fits.get((parent, child)) or fits.get((child, parent))
        if fit is not None:
            contribution = fit.maximum_clearance_m - fit.minimum_clearance_m
            source = fit.designation
        else:
            contribution = per_feature_m * 2
            source = "assumed machined feature"
        result.worst_case_m += contribution
        result.contributors.append(
            {
                "from": parent,
                "to": child,
                "contribution_m": round(contribution, 9),
                "source": source,
            }
        )
    if len(chain) >= 2:
        start = placements[chain[0]].position_m
        end = placements[chain[-1]].position_m
        result.nominal_m = float(
            sum((a - b) ** 2 for a, b in zip(start, end, strict=True)) ** 0.5
        )
    return result


__all__ = [
    "FIT_INTENT",
    "IT_GRADES_UM",
    "SHAFT_DEVIATION_UM",
    "SIZE_STEPS_MM",
    "FitClass",
    "FitReport",
    "FitResult",
    "StackResult",
    "ToleranceBand",
    "analyse_fits",
    "band",
    "evaluate_fit",
    "it_tolerance_m",
    "size_band",
    "stack_up",
]
