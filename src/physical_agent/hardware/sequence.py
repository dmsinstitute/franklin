"""Build order, fastener access, and a printable assembly guide.

A parts list says what to buy. It does not say what order to put it together in,
or whether you can physically get a driver onto a screw once its neighbours are
in place — which is the failure the original printer-axis benchmark was built
around, and which the hardware layer had no equivalent of.

Build order comes from the mate graph: anchored parts first, then whatever
attaches to them, with fasteners deferred to the end of the step that needs
them. Access is checked by sweeping a driver cylinder down each fastener's axis
against everything already installed at that point in the sequence — so a
fastener that is reachable on its own but buried by step 6 is reported as buried
by step 6.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .massprops import _inside
from .solids import Solid, Transform

#: Radius of a hex driver plus knuckle clearance, by fastener size.
DRIVER_RADIUS_M: dict[str, float] = {
    # Precision drivers for small screws (M2/M2.5 previously fell back to the M5 value).
    "M2": 0.007,
    "M2.5": 0.008,
    "M3": 0.009,
    "M4": 0.010,
    "M5": 0.011,
    "M6": 0.013,
    "M8": 0.016,
}

#: How far back from the head a driver needs to sit.
DEFAULT_DRIVER_REACH_M = 0.045


class AccessFinding(BaseModel):
    """Whether a driver can reach one fastener at its point in the sequence."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    size: str
    step: int
    accessible: bool
    blocked_by: list[str] = Field(default_factory=list)
    driver_radius_m: float
    reach_m: float
    detail: str


class BuildStep(BaseModel):
    """One stage of assembly."""

    model_config = ConfigDict(extra="forbid")

    step: int
    title: str
    instances: list[str] = Field(default_factory=list)
    parts: list[str] = Field(default_factory=list)
    fasteners: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class BuildPlan(BaseModel):
    """A full build sequence with its access findings."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    name: str
    passed: bool
    steps: list[BuildStep] = Field(default_factory=list)
    access_findings: list[AccessFinding] = Field(default_factory=list)

    @property
    def blocked(self) -> list[AccessFinding]:
        return [item for item in self.access_findings if not item.accessible]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["blocked_count"] = len(self.blocked)
        payload["scope_note"] = (
            "Access is a straight-line driver sweep along the fastener axis "
            "against parts installed by that step. It does not model hand "
            "clearance, tool length, or angled drivers."
        )
        return payload


def _placed(assembly: Assembly) -> dict[str, list[Solid]]:
    placements = assembly.solve()
    return {
        instance.instance_id: [
            solid.model_copy(
                update={
                    "transform": placements[
                        instance.instance_id
                    ].compose(solid.transform)
                }
            )
            for solid in instance.part.solids
        ]
        for instance in assembly.instances
    }


@gated("sequence.build_order")
def build_order(assembly: Assembly) -> list[list[str]]:
    """Group instances into dependency waves from the mate graph."""

    dependencies = {item.instance_id: set() for item in assembly.instances}
    for mate in assembly.tree_mates():
        dependencies[mate.child].add(mate.parent)
    for name, prerequisites in assembly.parameter_records.get("build_after", {}).items():
        if name not in dependencies:
            raise ValueError(f"Unknown build step instance: {name}")
        for prerequisite in prerequisites:
            if prerequisite not in dependencies:
                raise ValueError(f"Unknown build prerequisite for {name}: {prerequisite}")
            dependencies[name].add(prerequisite)
    remaining = set(dependencies)
    waves: list[list[str]] = []
    placed: set[str] = set()

    while remaining:
        wave = sorted(
            name
            for name in remaining
            if dependencies[name] <= placed
        )
        if not wave:
            raise ValueError(f"Cyclic build prerequisites: {', '.join(sorted(remaining))}")
        waves.append(wave)
        placed |= set(wave)
        remaining -= set(wave)
    return waves


@gated("sequence.check_fastener_access")
def check_fastener_access(
    assembly: Assembly,
    *,
    reach_m: float = DEFAULT_DRIVER_REACH_M,
    samples: int = 900,
    seed: int = 20260726,
) -> list[AccessFinding]:
    """Sweep a driver down each fastener's axis against installed parts."""

    placed = _placed(assembly)
    placements = assembly.solve()
    waves = build_order(assembly)
    step_of = {
        name: index for index, wave in enumerate(waves, start=1) for name in wave
    }
    parents = {mate.child: mate.parent for mate in assembly.tree_mates()}
    generator = np.random.default_rng(seed)

    findings: list[AccessFinding] = []
    for instance in assembly.instances:
        if instance.part.category != "fastener":
            continue
        size = str(instance.part.parameters.get("size", "M5"))
        radius = DRIVER_RADIUS_M.get(size, 0.011)

        try:
            head = instance.part.port("head")
        except KeyError:
            continue
        world: Transform = placements[instance.instance_id].compose(head.transform)
        matrix = world.matrix
        origin = matrix[:3, 3]
        axis = matrix[:3, 2]  # port +Z points out of the head

        # Sample a cylinder of driver swept space from the head outward.
        heights = generator.random(samples) * reach_m
        angles = generator.random(samples) * 2 * np.pi
        radii = np.sqrt(generator.random(samples)) * radius
        # Build an orthonormal basis around the axis.
        helper = np.array([1.0, 0.0, 0.0])
        if abs(float(np.dot(helper, axis))) > 0.9:
            helper = np.array([0.0, 1.0, 0.0])
        side = np.cross(axis, helper)
        side = side / np.linalg.norm(side)
        up = np.cross(axis, side)
        points = (
            origin
            + axis * heights[:, None]
            + side * (radii * np.cos(angles))[:, None]
            + up * (radii * np.sin(angles))[:, None]
        )

        # Everything installed by the time this fastener goes in, except the
        # fastener itself and the part it is being driven into.
        my_step = step_of.get(instance.instance_id, len(waves))
        exempt = {instance.instance_id, parents.get(instance.instance_id, "")}
        blockers: list[str] = []
        for other in assembly.instances:
            name = other.instance_id
            if name in exempt or step_of.get(name, 1) > my_step:
                continue
            hit = np.zeros(len(points), dtype=bool)
            for solid in placed[name]:
                hit |= _inside(solid, points)
            if hit.sum() > samples * 0.02:
                blockers.append(name)

        findings.append(
            AccessFinding(
                instance_id=instance.instance_id,
                size=size,
                step=my_step,
                accessible=not blockers,
                blocked_by=sorted(blockers),
                driver_radius_m=radius,
                reach_m=reach_m,
                detail=(
                    "driver path is clear"
                    if not blockers
                    else "driver path is obstructed by "
                    + ", ".join(sorted(blockers))
                ),
            )
        )
    return findings


@gated("sequence.plan_build")
def plan_build(assembly: Assembly, **kwargs: Any) -> BuildPlan:
    """Produce the ordered build sequence with access checked at each step."""

    waves = build_order(assembly)
    findings = check_fastener_access(assembly, **kwargs)
    by_instance = {item.instance_id for item in assembly.instances}
    lookup = {
        item.instance_id: item.part for item in assembly.instances
    }

    steps: list[BuildStep] = []
    for index, wave in enumerate(waves, start=1):
        fasteners = [
            name
            for name in wave
            if name in by_instance and lookup[name].category == "fastener"
        ]
        structural = [name for name in wave if name not in fasteners]
        titles = sorted({lookup[name].name for name in structural}) or sorted(
            {lookup[name].name for name in fasteners}
        )
        notes = []
        blocked_here = [
            item for item in findings
            if item.step == index and not item.accessible
        ]
        for item in blocked_here:
            notes.append(
                f"{item.instance_id}: {item.detail}. Fit it before the "
                "obstructing part."
            )
        steps.append(
            BuildStep(
                step=index,
                title=(
                    f"Install {titles[0]}"
                    + (f" and {len(titles) - 1} more" if len(titles) > 1 else "")
                ),
                instances=wave,
                parts=sorted({lookup[name].name for name in structural}),
                fasteners=sorted({lookup[name].name for name in fasteners}),
                notes=notes,
            )
        )

    return BuildPlan(
        assembly_id=assembly.id,
        name=assembly.name,
        passed=all(item.accessible for item in findings),
        steps=steps,
        access_findings=findings,
    )


@gated("sequence.build_guide_markdown")
def build_guide_markdown(assembly: Assembly, plan: BuildPlan | None = None) -> str:
    """Render a human build guide from the verified sequence."""

    from .sourcing import resolve_order_text, shopping_list

    resolved = plan or plan_build(assembly)
    rollup = assembly.rollup()
    lines = [
        f"# {assembly.name} — build guide",
        "",
        assembly.description or "",
        "",
        "## Parts",
        "",
        "| Qty | Part | Type this | Standard |",
        "| ---: | --- | --- | --- |",
    ]
    for item in rollup:
        type_this, _source = resolve_order_text(item)
        lines.append(
            f"| {item['quantity']} | {item['name']} | "
            f"`{type_this}` | {item['standard']} |"
        )
    shop = shopping_list(assembly)
    if shop["order"]:
        lines += [
            "",
            "## Shopping list (type into distributor search)",
            "",
            "| Qty | Type this | Examples |",
            "| ---: | --- | --- |",
        ]
        for item in shop["order"]:
            examples = (
                "; ".join(item["examples"][:2]) if item["examples"] else "—"
            )
            lines.append(
                f"| {item['quantity']} | `{item['type_this']}` | {examples} |"
            )
        if shop["fabricate"]:
            lines += ["", "Fabricate (export geometry):"]
            for item in shop["fabricate"]:
                lines.append(
                    f"- {item['quantity']}× `{item['part_id']}` — {item['how']}"
                )
        if shop["unresolved"]:
            lines += ["", "Unresolved:"]
            for item in shop["unresolved"]:
                lines.append(
                    f"- {item['quantity']}× `{item['part_id']}` — {item['detail']}"
                )
    # Hardware derived from the holes actually modelled in the geometry. Before
    # this the guide told you which parts to stack and nothing about what held
    # them together, because no fastener instance existed to report.
    from .fasteners import fastener_schedule

    schedule = fastener_schedule(assembly)
    if schedule["pattern_count"]:
        lines += [
            "",
            "## Hardware",
            "",
            "| Qty | Fastener | Nuts | Washers | Torque |",
            "| ---: | --- | ---: | ---: | --- |",
        ]
        for item in schedule["order_lines"]:
            torque = (
                f"{item['torque_nm']:g} N·m ({item['torque_status']})"
                if item["torque_nm"] is not None
                else "**missing**"
            )
            lines.append(
                f"| {item['quantity']} | {item['designation']} | "
                f"{item['nuts']} | {item['washers']} | {torque} |"
            )
        if schedule["unspecified"]:
            lines += ["", "Patterns with no fastener selected:"]
            for item in schedule["unspecified"]:
                joined = ", ".join(item["instances"])
                reason = "; ".join(item["problems"]) or "no reason recorded"
                lines.append(f"- `{item['pattern_id']}` through {joined}: {reason}")
        lines += [
            "",
            "Torques are computed from thread geometry and grade "
            f"({schedule['property_class']}, {schedule['condition']} threads), "
            "not measured on this joint.",
        ]

    lines += ["", "## Sequence", ""]
    # A bolt pattern can only be made up once *every* part it passes through is
    # in place, so it belongs to the step that fits the last of them — not to
    # each of them, which would have the same screw driven several times.
    pending = [
        (set(pattern["instances"]), selection)
        for pattern, selection in zip(
            schedule["patterns"], schedule["selections"], strict=True
        )
        if selection["specified"]
    ]
    fitted: set[str] = set()

    for step in resolved.steps:
        lines.append(f"### Step {step.step}. {step.title}")
        lines.append("")
        for part in step.parts:
            lines.append(f"- Fit **{part}**")
        for fastener in step.fasteners:
            lines.append(f"- Fasten with **{fastener}**")

        fitted.update(step.instances)
        ready: dict[str, int] = {}
        torques: dict[str, float | None] = {}
        remaining: list[tuple[set[str], dict[str, Any]]] = []
        for members, selection in pending:
            if members <= fitted:
                designation = selection["designation"]
                ready[designation] = ready.get(designation, 0) + 1
                torques[designation] = selection["torque_nm"]
            else:
                remaining.append((members, selection))
        pending = remaining

        for designation, count in sorted(ready.items()):
            torque_nm = torques[designation]
            torque = (
                f", torque to {torque_nm:g} N·m"
                if torque_nm is not None
                else ", torque **missing**"
            )
            lines.append(f"- Fit {count}× **{designation}**{torque}")
        for note in step.notes:
            lines.append(f"- ⚠ {note}")
        lines.append("")

    blocked = resolved.blocked
    lines += ["## Fastener access", ""]
    if not blocked:
        lines.append(
            f"All {len(resolved.access_findings)} fasteners are reachable at "
            "their point in the sequence."
        )
    else:
        lines.append(f"{len(blocked)} fastener(s) cannot be reached:")
        lines.append("")
        for item in blocked:
            lines.append(
                f"- `{item.instance_id}` at step {item.step}: {item.detail}"
            )
    lines += [
        "",
        "---",
        "",
        "Geometry and access checks only. Fastener sizes and torques are "
        "computed from the modelled holes and the chosen grade — not measured "
        "on this joint, and only for holes that exist in the geometry. "
        "Adhesives and structural adequacy are not specified. Nothing here has "
        "been built. Shopping lines are designations only — no prices or "
        "checkout.",
        "",
    ]
    return "\n".join(lines)


__all__ = [
    "DEFAULT_DRIVER_REACH_M",
    "DRIVER_RADIUS_M",
    "AccessFinding",
    "BuildPlan",
    "BuildStep",
    "build_guide_markdown",
    "build_order",
    "check_fastener_access",
    "plan_build",
]
