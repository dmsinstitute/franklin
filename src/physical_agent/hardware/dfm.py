"""Can this part actually be made, by the process you intend to make it with?

``printed.py`` checks FFF: wall thickness, overhang, bridge, build volume. That
is one process, and a design that passes it can still be impossible to injection
mould (no draft, so it will not release), impossible to press-brake (bend radius
below the material's minimum, so it cracks), or impossible to machine (a pocket
no cutter can reach at that depth-to-width ratio).

This is the layer between a drawing and a shop. A drawing that dimensions an
unmakeable feature is a drawing somebody will phone you about.

Every rule here is a published rule of thumb with its basis named, and every
one carries the number it used, so a shop that works to different limits can
argue with the table rather than with the verdict. None of them is a substitute
for a quotation: they catch the features that make a process impossible, not
the ones that make it expensive.

The processes covered are the four a shop-scale machine actually meets:

``machining``
    Pocket depth against cutter diameter, internal corner radii, and the fact
    that a square internal corner cannot be milled at all.

``sheet_metal``
    Bend radius against thickness, flange length against bend radius, and hole
    distance from a bend.

``injection_moulding``
    Draft on every face parallel to the pull, wall-thickness uniformity, and
    the ratio that causes sink marks.

``casting``
    Draft, minimum section, and the section-change ratio that causes hot tears.

Fidelity is ``estimated`` throughout: these are geometric screens against
handbook limits, not a manufacturability simulation.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Process = Literal["machining", "sheet_metal", "injection_moulding", "casting", "sls_carbon_pa"]

PROCESSES: tuple[Process, ...] = (
    "machining",
    "sheet_metal",
    "injection_moulding",
    "casting",
    "sls_carbon_pa",
)


class ProcessLimits(BaseModel):
    """The numbers one process works to."""

    model_config = ConfigDict(extra="forbid")

    process: Process
    #: Deepest pocket as a multiple of cutter diameter before chatter and
    #: deflection make it a special operation.
    max_pocket_depth_ratio: float = 0.0
    #: Smallest internal corner radius as a fraction of pocket depth.
    min_internal_radius_ratio: float = 0.0
    #: Minimum bend radius as a multiple of sheet thickness.
    min_bend_radius_ratio: float = 0.0
    #: Shortest flange as a multiple of thickness, measured from the bend.
    min_flange_ratio: float = 0.0
    #: Closest a hole may sit to a bend, as a multiple of thickness.
    min_hole_to_bend_ratio: float = 0.0
    #: Minimum draft per side, degrees.
    min_draft_deg: float = 0.0
    #: Thinnest section the process fills reliably, metres.
    min_wall_m: float = 0.0
    min_hole_m: float = 0.0
    #: Thickest section before sink or shrinkage porosity, metres.
    max_wall_m: float = 0.0
    #: Largest step between adjacent sections, as a ratio.
    max_section_ratio: float = 0.0
    basis: str = ""


#: Published rules of thumb. Numbers are the common shop limits; a shop with
#: better equipment can pass its own table in.
LIMITS: dict[Process, ProcessLimits] = {
    "sls_carbon_pa": ProcessLimits(
        process="sls_carbon_pa", min_wall_m=0.002, min_hole_m=0.0015,
        basis="Generic carbon-filled polyamide wall and open-hole guidance: "
        "https://www.3ds.com/make/solutions/blog/sls-3d-printing-finishing-and-design-guidelines",
    ),
    "machining": ProcessLimits(
        process="machining",
        max_pocket_depth_ratio=4.0,
        min_internal_radius_ratio=0.10,
        basis="end mill deflection and chip evacuation; 4x diameter is the "
        "usual limit before a longer tool or a rougher finish is needed",
    ),
    "sheet_metal": ProcessLimits(
        process="sheet_metal",
        min_bend_radius_ratio=1.0,
        min_flange_ratio=4.0,
        min_hole_to_bend_ratio=2.5,
        basis="press-brake practice for mild steel and aluminium; a bend "
        "tighter than one thickness cracks the outer fibre",
    ),
    "injection_moulding": ProcessLimits(
        process="injection_moulding",
        min_draft_deg=1.0,
        min_wall_m=0.0008,
        max_wall_m=0.004,
        max_section_ratio=1.5,
        basis="draft for release, and a wall band outside which the part "
        "either short-shots or sinks",
    ),
    "casting": ProcessLimits(
        process="casting",
        min_draft_deg=1.5,
        min_wall_m=0.003,
        max_wall_m=0.025,
        max_section_ratio=2.0,
        basis="sand-casting practice; a section step beyond 2:1 tears as the "
        "thin side solidifies first",
    ),
}


class Feature(BaseModel):
    """One geometric feature offered up for a manufacturability opinion.

    Deliberately a declared description rather than something inferred from
    solids: recognising a pocket, a bend or a draft angle from primitives is a
    feature-recognition problem, and guessing wrong would produce confident
    nonsense. An author who says "this is a 20 mm deep pocket, 6 mm wide" gets a
    real answer about it.
    """

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: Literal["pocket", "bend", "hole", "wall", "section_change", "face"]
    #: Metres, degrees, or a ratio depending on ``kind``; each rule states what
    #: it reads.
    depth_m: float = 0.0
    width_m: float = 0.0
    radius_m: float = 0.0
    thickness_m: float = 0.0
    adjacent_thickness_m: float = 0.0
    distance_m: float = 0.0
    draft_deg: float | None = None
    note: str = ""


class DfmFinding(BaseModel):
    """One rule, and whether the feature passed it."""

    model_config = ConfigDict(extra="forbid")

    code: str
    feature_id: str
    passed: bool
    measured: float | None = None
    required: float | None = None
    unit: str = ""
    detail: str = ""
    recovery: list[str] = Field(default_factory=list)

    @property
    def residual(self) -> float | None:
        if self.measured is None or self.required is None:
            return None
        return self.measured - self.required

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["residual"] = self.residual
        return payload


class DfmReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    process: Process
    passed: bool = False
    findings: list[DfmFinding] = Field(default_factory=list)
    limits: ProcessLimits | None = None
    checked: int = 0
    physical_validation: bool = False
    fidelity: str = "estimated_geometric_screen_against_handbook_limits"

    @property
    def failures(self) -> list[DfmFinding]:
        return [item for item in self.findings if not item.passed]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["findings"] = [item.as_dict() for item in self.findings]
        payload["failure_count"] = len(self.failures)
        payload["not_included"] = [
            "cost, lead time, tooling, and whether a shop will take the job",
            "feature recognition: features are declared, not inferred",
            "material-specific limits beyond the process defaults",
        ]
        payload["artifact_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest()
        return payload


def _finding(
    code: str,
    feature: Feature,
    passed: bool,
    *,
    measured: float | None = None,
    required: float | None = None,
    unit: str = "",
    detail: str = "",
    recovery: list[str] | None = None,
) -> DfmFinding:
    return DfmFinding(
        code=code,
        feature_id=feature.id,
        passed=passed,
        measured=measured,
        required=required,
        unit=unit,
        detail=detail,
        recovery=list(recovery or []),
    )


@gated("dfm.check_dfm")
def check_dfm(
    features: list[Feature],
    process: Process,
    limits: ProcessLimits | None = None,
) -> DfmReport:
    """Screen declared features against one process's limits."""

    if process not in LIMITS:
        raise ValueError(f"unknown process {process!r}; expected {list(PROCESSES)}")
    rules = limits or LIMITS[process]
    findings: list[DfmFinding] = []

    if process == "sls_carbon_pa" and not any(feature.kind == "wall" for feature in features):
        raise ValueError("SLS screening requires at least one wall thickness")
    for feature in features:
        if process == "sls_carbon_pa" and feature.kind in {"wall", "hole"}:
            is_wall = feature.kind == "wall"
            measured = feature.thickness_m if is_wall else feature.width_m
            minimum = rules.min_wall_m if is_wall else rules.min_hole_m
            findings.append(_finding(
                "sls_minimum_wall" if is_wall else "sls_minimum_open_hole",
                feature, measured >= minimum > 0,
                measured=measured * 1000, required=minimum * 1000, unit="mm",
                detail=f"{measured * 1000:.2f} mm, minimum {minimum * 1000:.2f} mm",
                recovery=["Increase the feature size or qualify a supplier-specific process limit."],
            ))
        if process == "machining":
            if feature.kind == "pocket" and feature.width_m > 0:
                ratio = feature.depth_m / feature.width_m
                findings.append(
                    _finding(
                        "pocket_depth_ratio",
                        feature,
                        ratio <= rules.max_pocket_depth_ratio,
                        measured=ratio,
                        required=rules.max_pocket_depth_ratio,
                        unit="depth/width",
                        detail=(
                            f"{feature.depth_m * 1000:.1f} mm deep in a "
                            f"{feature.width_m * 1000:.1f} mm pocket is "
                            f"{ratio:.1f}x cutter diameter"
                        ),
                        recovery=[
                            "widen the pocket",
                            "step the depth",
                            "accept a long-reach tool and a slower cycle",
                        ],
                    )
                )
            if feature.kind == "pocket" and feature.depth_m > 0:
                required = rules.min_internal_radius_ratio * feature.depth_m
                findings.append(
                    _finding(
                        "internal_corner_radius",
                        feature,
                        feature.radius_m >= required,
                        measured=feature.radius_m,
                        required=required,
                        unit="m",
                        detail=(
                            "a square internal corner cannot be milled at all; "
                            "a cutter leaves its own radius"
                            if feature.radius_m <= 0
                            else f"corner {feature.radius_m * 1000:.2f} mm"
                        ),
                        recovery=[
                            "add a corner radius at least 10% of pocket depth",
                            "relieve the corner with a drilled hole",
                        ],
                    )
                )

        elif process == "sheet_metal":
            if feature.kind == "bend" and feature.thickness_m > 0:
                required = rules.min_bend_radius_ratio * feature.thickness_m
                findings.append(
                    _finding(
                        "bend_radius",
                        feature,
                        feature.radius_m >= required,
                        measured=feature.radius_m,
                        required=required,
                        unit="m",
                        detail=(
                            f"inside radius {feature.radius_m * 1000:.2f} mm on "
                            f"{feature.thickness_m * 1000:.2f} mm sheet"
                        ),
                        recovery=["open the bend radius", "use a thinner gauge"],
                    )
                )
                if feature.width_m > 0:
                    required = rules.min_flange_ratio * feature.thickness_m
                    findings.append(
                        _finding(
                            "flange_length",
                            feature,
                            feature.width_m >= required,
                            measured=feature.width_m,
                            required=required,
                            unit="m",
                            detail=(
                                f"flange {feature.width_m * 1000:.1f} mm; a "
                                "short flange cannot be gripped by the die"
                            ),
                            recovery=["lengthen the flange", "bend before cutting"],
                        )
                    )
            if feature.kind == "hole" and feature.thickness_m > 0 and feature.distance_m > 0:
                required = rules.min_hole_to_bend_ratio * feature.thickness_m
                findings.append(
                    _finding(
                        "hole_to_bend",
                        feature,
                        feature.distance_m >= required,
                        measured=feature.distance_m,
                        required=required,
                        unit="m",
                        detail=(
                            f"hole {feature.distance_m * 1000:.1f} mm from the "
                            "bend line will distort into an oval"
                        ),
                        recovery=["move the hole", "pierce after bending"],
                    )
                )

        elif process in {"injection_moulding", "casting"}:
            if feature.kind == "face" and feature.draft_deg is not None:
                findings.append(
                    _finding(
                        "draft",
                        feature,
                        feature.draft_deg >= rules.min_draft_deg,
                        measured=feature.draft_deg,
                        required=rules.min_draft_deg,
                        unit="deg",
                        detail=(
                            "a face parallel to the pull will not release"
                            if feature.draft_deg <= 0
                            else f"{feature.draft_deg:.2f} deg of draft"
                        ),
                        recovery=[
                            "add draft to the face",
                            "split the tool so the face is not on the pull",
                        ],
                    )
                )
            if feature.kind == "wall" and feature.thickness_m > 0:
                findings.append(
                    _finding(
                        "wall_thin",
                        feature,
                        feature.thickness_m >= rules.min_wall_m,
                        measured=feature.thickness_m,
                        required=rules.min_wall_m,
                        unit="m",
                        detail=f"{feature.thickness_m * 1000:.2f} mm wall",
                        recovery=["thicken the wall", "add a flow leader"],
                    )
                )
                findings.append(
                    _finding(
                        "wall_thick",
                        feature,
                        feature.thickness_m <= rules.max_wall_m,
                        measured=feature.thickness_m,
                        required=rules.max_wall_m,
                        unit="m",
                        detail=(
                            f"{feature.thickness_m * 1000:.2f} mm will sink or "
                            "hold porosity as it cools"
                        ),
                        recovery=["core out the section", "rib instead of thicken"],
                    )
                )
            if feature.kind == "section_change" and feature.adjacent_thickness_m > 0:
                thin = min(feature.thickness_m, feature.adjacent_thickness_m)
                thick = max(feature.thickness_m, feature.adjacent_thickness_m)
                ratio = thick / thin if thin else float("inf")
                findings.append(
                    _finding(
                        "section_ratio",
                        feature,
                        ratio <= rules.max_section_ratio,
                        measured=ratio,
                        required=rules.max_section_ratio,
                        unit="thick/thin",
                        detail=(
                            f"{thick * 1000:.2f} mm meets {thin * 1000:.2f} mm "
                            f"({ratio:.1f}:1); the thin side freezes first"
                        ),
                        recovery=["blend the transition", "even out the sections"],
                    )
                )

    return DfmReport(
        process=process,
        passed=not [item for item in findings if not item.passed],
        findings=findings,
        limits=rules,
        checked=len(features),
    )


_REVIEW_KEY = "dfm_reviews"


@gated("dfm.record_dfm_review")
def record_dfm_review(assembly: Any, subject: str, report: DfmReport) -> dict[str, Any]:
    """Store a DFM screen against the instance it was run for.

    Kept on the design so a fabrication gate can ask whether the part somebody
    intends to make has actually been screened for the process they intend to
    make it by. Without this the check existed but nothing could ever consult
    it, which is how a tool ends up with a feature nobody runs.
    """

    bag = assembly.parameter_records.setdefault(_REVIEW_KEY, {})
    if isinstance(bag, dict):
        bag[subject] = {
            "process": report.process,
            "passed": report.passed,
            "failure_count": len(report.failures),
            "codes": sorted({item.code for item in report.failures}),
            "checked": report.checked,
        }
    return dict(bag.get(subject, {})) if isinstance(bag, dict) else {}


def dfm_reviews(assembly: Any) -> dict[str, Any]:
    bag = assembly.parameter_records.get(_REVIEW_KEY)
    return dict(bag) if isinstance(bag, dict) else {}


def fabricated_instances(assembly: Any) -> list[str]:
    """Instances the design says somebody will make, rather than buy."""

    out: list[str] = []
    for instance in assembly.instances:
        parameters = instance.part.parameters or {}
        if str(parameters.get("procurement") or "") == "fabricate":
            out.append(instance.instance_id)
    return sorted(out)


__all__ = [
    "dfm_reviews",
    "fabricated_instances",
    "record_dfm_review",
    "LIMITS",
    "PROCESSES",
    "DfmFinding",
    "DfmReport",
    "Feature",
    "Process",
    "ProcessLimits",
    "check_dfm",
]
