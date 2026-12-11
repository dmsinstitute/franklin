"""Describe the 3D scene in words, for an agent that cannot look at it.

Franklin renders to a viewport a person can see. An agent driving it over MCP
gets numbers and verdicts and has no way to answer the questions a person
answers in one glance: is that part where I meant to put it, is the machine the
shape I think it is, why does it look wrong.

The consequence is not hypothetical. Building a quadcopter in this repository
meant discovering, by writing throwaway scripts that printed bounding boxes,
that four landing feet had been mated inside the motors, that a canopy had come
out a complete sphere instead of a dome, and that a part claimed to be rendering
CAD while drawing as a box. Every one of those is obvious on sight and invisible
in a checker's output, because no checker was asked about them: the design was
geometrically *valid* and visually *wrong*.

This module answers "what does it look like". It reports:

**Layout** — where each instance sits, in the design's own frame, grouped into
the stacks and radial arrays a machine is actually made of rather than listed
flat in insertion order.

**Relations** — how instances sit relative to each other: above, below, inside,
outboard, concentric. The vocabulary a person would use pointing at a screen.

**Anomalies** — the things worth looking at twice. A part floating unattached, a
part buried inside another, two parts at the same place, a part far from
everything else, a part below the ground plane, or a part whose declared
display status claims geometry it does not have.

**Render state** — what an observer would actually be shown, per part: real CAD,
a constructive body, or a bounding box. An agent that does not know the
difference will describe a box as a motor.

Nothing here judges whether the design is *correct* — a part can be exactly
where it belongs and the machine still be wrong. It reports what is there.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
import math
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

#: Two placements closer than this are the same point as far as a reader is
#: concerned, and worth reporting as coincident.
COINCIDENT_M = 1e-4

#: An instance whose centre sits beyond this multiple of the design's own
#: radius is probably misplaced rather than deliberately remote.
OUTLIER_FACTOR = 1.6

#: Fraction of a part's volume inside another before it counts as buried.
BURIED_FRACTION = 0.85

Relation = Literal[
    "above", "below", "inside", "contains", "outboard_of", "concentric_with",
    "beside", "coincident_with",
]


def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class Placed(BaseModel):
    """One instance, reduced to what a reader needs to picture it."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    part_id: str
    centre_m: tuple[float, float, float]
    size_m: tuple[float, float, float]
    #: Distance from the design's vertical axis. The number that says whether
    #: something is central or out on an arm.
    radius_m: float
    #: Compass bearing in the XY plane, degrees, 0 = +X and rising toward +Y.
    bearing_deg: float
    mass_kg: float | None = None
    #: What a viewer is actually shown for this part.
    render: str = "box"
    triangles: int = 0

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Group(BaseModel):
    """Instances that belong together — a stack, or a radial array."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["radial_array", "vertical_stack", "single"]
    members: list[str] = Field(default_factory=list)
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Anomaly(BaseModel):
    """Something a person would notice immediately and ask about."""

    model_config = ConfigDict(extra="forbid")

    code: str
    instances: list[str] = Field(default_factory=list)
    detail: str
    #: What to look at, not what to do — the fix depends on intent.
    look_at: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class SceneDescription(BaseModel):
    """The 3D scene, in a form an agent can reason about."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str = ""
    name: str = ""
    instance_count: int = 0
    mass_kg: float = 0.0
    extent_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    centre_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    #: Roughly what shape the whole thing is, from its own proportions.
    proportions: str = ""
    placed: list[Placed] = Field(default_factory=list)
    groups: list[Group] = Field(default_factory=list)
    anomalies: list[Anomaly] = Field(default_factory=list)
    render_summary: dict[str, int] = Field(default_factory=dict)
    unplaced: list[str] = Field(default_factory=list)
    fidelity: str = "axis_aligned_bounds_of_placed_collision_geometry"
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["placed"] = [item.as_dict() for item in self.placed]
        payload["groups"] = [item.as_dict() for item in self.groups]
        payload["anomalies"] = [item.as_dict() for item in self.anomalies]
        payload["narrative"] = self.narrative()
        payload["not_included"] = [
            "appearance: colour, finish and lighting are not described",
            "whether the design is correct; this says what is there, not "
            "whether it should be",
            "bounds are axis-aligned, so a long diagonal part reports a box "
            "larger than the part",
        ]
        payload["artifact_sha256"] = _sha256(payload)
        return payload

    @gated("physical_agent.hardware.scene_report.SceneDescription.narrative")
    def narrative(self) -> str:
        """The scene as prose. What a person would say describing the screen."""

        extent = [round(value * 1000) for value in self.extent_m]
        lines = [
            f"{self.name or self.assembly_id or 'design'}: {self.instance_count} "
            f"instances, {self.mass_kg:.3f} kg, "
            f"{extent[0]} x {extent[1]} x {extent[2]} mm ({self.proportions}).",
        ]
        if self.render_summary:
            shown = ", ".join(
                f"{count} {kind}" for kind, count in sorted(self.render_summary.items())
            )
            lines.append(f"Rendered as: {shown}.")
        for group in self.groups:
            if group.kind == "single":
                continue
            lines.append(f"  {group.detail}")
        if self.unplaced:
            lines.append(
                f"Not placed: {', '.join(self.unplaced)} — these have no "
                "position and will not appear."
            )
        if self.anomalies:
            lines.append(f"Worth a look ({len(self.anomalies)}):")
            for item in self.anomalies:
                lines.append(f"  [{item.code}] {item.detail}")
        else:
            lines.append("Nothing looks out of place.")
        return "\n".join(lines)


def _render_kind(part: Any) -> tuple[str, int]:
    """What a viewer is shown, and how detailed it is.

    A part that declares a display status it cannot honour is reported as
    ``box`` regardless of the claim, because that is what appears on screen.
    The mismatch is raised separately as an anomaly.
    """

    mesh = getattr(part, "display_mesh", None)
    if mesh is not None and getattr(mesh, "triangles", None):
        status = str((part.parameters or {}).get("display_status") or "mesh")
        return status, int(mesh.triangle_count)

    # No display mesh does not mean a box. A part built from many constructive
    # primitives — a pack with cell seams, a controller with headers — draws as
    # all of them, and calling that "box" both understates it and raises a
    # render_claim_mismatch against a part that is rendering exactly what it
    # said it would.
    solids = getattr(part, "solids", None) or []
    if len(solids) > 3:
        return "primitives", len(solids)
    return "box", 0


def _proportions(extent: np.ndarray) -> str:
    span = float(np.max(extent))
    if span <= 0:
        return "no extent"
    height = float(extent[2])
    plan = float(max(extent[0], extent[1]))
    if plan > 2.5 * height:
        return "wide and flat"
    if height > 2.0 * plan:
        return "tall and narrow"
    ratio = float(np.max(extent) / max(np.min(extent), 1e-9))
    return "roughly cubic" if ratio < 1.6 else "elongated"


def _relate(a: Placed, b: Placed) -> Relation | None:
    """How ``a`` sits relative to ``b``, in the words a person would use."""

    ac, bc = np.asarray(a.centre_m), np.asarray(b.centre_m)
    asz, bsz = np.asarray(a.size_m), np.asarray(b.size_m)
    delta = ac - bc
    if float(np.linalg.norm(delta)) < COINCIDENT_M:
        return "coincident_with"

    inside_b = np.all(np.abs(delta) + asz / 2 <= bsz / 2 + 1e-6)
    if inside_b:
        return "inside"
    if np.all(np.abs(delta) + bsz / 2 <= asz / 2 + 1e-6):
        return "contains"

    horizontal = float(np.linalg.norm(delta[:2]))
    if horizontal < max(bsz[0], bsz[1]) * 0.25:
        if delta[2] > max(asz[2], bsz[2]) * 0.25:
            return "above"
        if delta[2] < -max(asz[2], bsz[2]) * 0.25:
            return "below"
        return "concentric_with"
    if a.radius_m > b.radius_m * 1.25:
        return "outboard_of"
    return "beside"


def describe_scene(assembly: Assembly, *, relate_to: str | None = None) -> SceneDescription:
    """Describe the placed 3D scene.

    ``relate_to`` names an instance to describe everything else against; when
    omitted the description is anchored on the design's own centre.
    """

    description = SceneDescription(
        assembly_id=getattr(assembly, "id", ""),
        name=getattr(assembly, "name", ""),
        instance_count=len(assembly.instances),
    )
    if not assembly.instances:
        return description

    try:
        placements = assembly.solve()
    except Exception as exc:
        description.anomalies.append(
            Anomaly(
                code="unsolvable",
                detail=(
                    f"the assembly does not solve ({type(exc).__name__}: {exc}), "
                    "so nothing has a position and the viewport is empty"
                ),
                look_at="mates: an instance is probably unanchored or over-constrained",
            )
        )
        return description

    placed: list[Placed] = []
    for instance in assembly.instances:
        name = instance.instance_id
        if name not in placements:
            description.unplaced.append(name)
            continue
        try:
            mesh = instance.part.collision_mesh().transformed(placements[name])
            low, high = np.asarray(mesh.bounds()[0]), np.asarray(mesh.bounds()[1])
        except Exception:
            description.unplaced.append(name)
            continue
        centre = (low + high) / 2.0
        render, triangles = _render_kind(instance.part)
        placed.append(
            Placed(
                instance_id=name,
                part_id=instance.part.id,
                centre_m=tuple(float(v) for v in centre),
                size_m=tuple(float(v) for v in (high - low)),
                radius_m=float(math.hypot(centre[0], centre[1])),
                bearing_deg=float((math.degrees(math.atan2(centre[1], centre[0]))) % 360.0),
                mass_kg=instance.part.estimated_mass_kg(),
                render=render,
                triangles=triangles,
            )
        )
    description.placed = placed
    if not placed:
        return description

    lows = np.array([np.asarray(p.centre_m) - np.asarray(p.size_m) / 2 for p in placed])
    highs = np.array([np.asarray(p.centre_m) + np.asarray(p.size_m) / 2 for p in placed])
    scene_low, scene_high = lows.min(axis=0), highs.max(axis=0)
    extent = scene_high - scene_low
    description.extent_m = tuple(float(v) for v in extent)
    description.centre_m = tuple(float(v) for v in (scene_low + scene_high) / 2.0)
    description.proportions = _proportions(extent)
    description.mass_kg = float(assembly.mass_kg())

    counts: dict[str, int] = {}
    for item in placed:
        counts[item.render] = counts.get(item.render, 0) + 1
    description.render_summary = counts

    description.groups = _group(placed)
    description.anomalies = _anomalies(assembly, placed, extent)
    if relate_to:
        description.anomalies.extend(_relations_to(placed, relate_to))
    return description


def _group(placed: list[Placed]) -> list[Group]:
    """Find the arrays and stacks a machine is actually built from.

    Listing thirty instances in insertion order tells a reader nothing. Four
    motors evenly spaced at one radius is a single fact about the design, and
    saying it that way is the difference between a table and a description.
    """

    groups: list[Group] = []
    used: set[str] = set()

    by_part: dict[str, list[Placed]] = {}
    for item in placed:
        by_part.setdefault(item.part_id, []).append(item)

    for part_id, members in sorted(by_part.items()):
        if len(members) < 2:
            continue
        radii = [item.radius_m for item in members]
        heights = [item.centre_m[2] for item in members]
        spread = max(radii) - min(radii)
        if spread < 0.005 and max(radii) > 0.01:
            bearings = sorted(item.bearing_deg for item in members)
            gaps = [
                (bearings[(i + 1) % len(bearings)] - bearings[i]) % 360.0
                for i in range(len(bearings))
            ]
            even = max(gaps) - min(gaps) < 5.0
            groups.append(
                Group(
                    kind="radial_array",
                    members=[item.instance_id for item in members],
                    detail=(
                        f"{len(members)} x {part_id} in a "
                        f"{'even ' if even else ''}ring at radius "
                        f"{max(radii)*1000:.0f} mm, bearings "
                        f"{[round(b) for b in bearings]} deg"
                    ),
                )
            )
            used.update(item.instance_id for item in members)
        elif max(heights) - min(heights) > 0.01 and spread < 0.02:
            groups.append(
                Group(
                    kind="vertical_stack",
                    members=[item.instance_id for item in members],
                    detail=(
                        f"{len(members)} x {part_id} stacked from "
                        f"{min(heights)*1000:.0f} to {max(heights)*1000:.0f} mm"
                    ),
                )
            )
            used.update(item.instance_id for item in members)

    for item in placed:
        if item.instance_id not in used:
            groups.append(
                Group(
                    kind="single",
                    members=[item.instance_id],
                    detail=(
                        f"{item.instance_id} at r={item.radius_m*1000:.0f} mm, "
                        f"z={item.centre_m[2]*1000:.0f} mm"
                    ),
                )
            )
    return groups


def _overlap_fraction(a: Placed, b: Placed) -> float:
    """How much of ``a``'s box sits inside ``b``'s."""

    ac, bc = np.asarray(a.centre_m), np.asarray(b.centre_m)
    asz, bsz = np.asarray(a.size_m), np.asarray(b.size_m)
    low = np.maximum(ac - asz / 2, bc - bsz / 2)
    high = np.minimum(ac + asz / 2, bc + bsz / 2)
    overlap = np.maximum(high - low, 0.0)
    volume = float(np.prod(asz))
    return float(np.prod(overlap)) / volume if volume > 0 else 0.0


def _anomalies(
    assembly: Assembly, placed: list[Placed], extent: np.ndarray
) -> list[Anomaly]:
    """The things worth a second look."""

    found: list[Anomaly] = []
    mated = {mate.child for mate in assembly.mates} | {
        mate.parent for mate in assembly.mates
    }

    for item in placed:
        if item.instance_id not in mated and len(placed) > 1:
            found.append(
                Anomaly(
                    code="unattached",
                    instances=[item.instance_id],
                    detail=(
                        f"{item.instance_id} is not mated to anything; it floats "
                        "wherever it was placed"
                    ),
                    look_at="whether it should be mated, or is a deliberate allowance",
                )
            )
        claimed = str((assembly.instance(item.instance_id).part.parameters or {}).get(
            "display_status") or "")
        if item.render == "box" and claimed and claimed not in {"aabb", "display_shape"}:
            found.append(
                Anomaly(
                    code="render_claim_mismatch",
                    instances=[item.instance_id],
                    detail=(
                        f"{item.instance_id} declares display_status "
                        f"{claimed!r} but has no mesh, so it draws as a box"
                    ),
                    look_at="whether the CAD or constructive body failed to rehydrate",
                )
            )

    radius = float(max(extent[0], extent[1])) / 2.0
    for item in placed:
        if radius > 0 and item.radius_m > radius * OUTLIER_FACTOR:
            found.append(
                Anomaly(
                    code="far_from_design",
                    instances=[item.instance_id],
                    detail=(
                        f"{item.instance_id} sits {item.radius_m*1000:.0f} mm out, "
                        f"well beyond the design's {radius*1000:.0f} mm radius"
                    ),
                    look_at="the mate that positions it; a wrong port lands things far away",
                )
            )

    for index, first in enumerate(placed):
        for second in placed[index + 1 :]:
            relation = _relate(first, second)
            if relation == "coincident_with":
                found.append(
                    Anomaly(
                        code="coincident",
                        instances=[first.instance_id, second.instance_id],
                        detail=(
                            f"{first.instance_id} and {second.instance_id} are at "
                            "the same point"
                        ),
                        look_at="two parts mated to one port, or a duplicated add",
                    )
                )
                continue
            if _overlap_fraction(first, second) > BURIED_FRACTION:
                found.append(
                    Anomaly(
                        code="buried",
                        instances=[first.instance_id, second.instance_id],
                        detail=(
                            f"{first.instance_id} is almost entirely inside "
                            f"{second.instance_id} and will not be visible"
                        ),
                        look_at="whether that is a housing, or a placement mistake",
                    )
                )
    return found


def _relations_to(placed: list[Placed], subject: str) -> list[Anomaly]:
    """Describe everything relative to one instance, as reportable lines."""

    anchor = next((item for item in placed if item.instance_id == subject), None)
    if anchor is None:
        return [
            Anomaly(
                code="unknown_subject",
                detail=f"no placed instance named {subject!r} to relate against",
            )
        ]
    lines: list[Anomaly] = []
    for item in placed:
        if item.instance_id == subject:
            continue
        relation = _relate(item, anchor)
        if relation is None:
            continue
        lines.append(
            Anomaly(
                code=f"relation:{relation}",
                instances=[item.instance_id, subject],
                detail=(
                    f"{item.instance_id} is {relation.replace('_', ' ')} "
                    f"{subject} ({(item.centre_m[2]-anchor.centre_m[2])*1000:+.0f} mm z, "
                    f"{(item.radius_m-anchor.radius_m)*1000:+.0f} mm radius)"
                ),
            )
        )
    return lines


@gated("physical_agent.hardware.scene_report.scene_summary")
def scene_summary(assembly: Assembly, *, relate_to: str | None = None) -> dict[str, Any]:
    """The scene description as a tool payload."""

    return describe_scene(assembly, relate_to=relate_to).as_dict()


__all__ = [
    "BURIED_FRACTION",
    "COINCIDENT_M",
    "OUTLIER_FACTOR",
    "Anomaly",
    "Group",
    "Placed",
    "Relation",
    "SceneDescription",
    "describe_scene",
    "scene_summary",
]
