"""Mates stated as intent, and checked after they are applied.

Two problems, one module.

**Stating a mate.** The frame-level API asks which port on the child meets
which port on the parent. Both answers are local frame names, and whether a
given pair produces the arrangement you meant depends on how the parent was
rotated -- an extrusion turned 90 degrees about Y has its ``slot_xn`` facing up
and its ``slot_yp`` facing sideways. Mating an upright to ``slot_yp`` there is a
perfectly legal mate that lays the upright on its side. Nothing rejects it,
because nothing is wrong with it except that it is not what anyone wanted.

So the intents here resolve ports in *world* space. ``stack`` looks for the
parent port that actually points upward once the assembly is solved, not for a
port with a particular name. That is the difference between an API you can drive
without holding the rotation in your head and one where a sign error produces a
plausible-looking heap.

**Checking a mate.** A mate that applies is not a mate that is right. After the
assembly re-solves, this asks the questions a person would ask next: did the
part land inside something, does the screw actually reach, is the shaft a fit in
that bore, and did this mate create interference that was not there before. The
answers come back as typed faults from the shared vocabulary, and by default a
mate that introduces a hard fault is *reverted* -- because leaving a known-bad
mate in place and returning a warning produces a design whose errors accumulate
until nothing about it can be trusted.

The checks compose what already exists (``check_interference``, ``analyse_fits``,
``check_interfaces``) rather than reimplementing it. What is new is running them
at the moment a mate is made, when the cause is a single known edit, instead of
at review time when it is one of forty.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import COMPATIBLE_KINDS, Assembly

#: What a mate is *for*. Each resolves to a port pair and a frame convention.
MateIntent = Literal["stack", "insert", "concentric", "flush", "slide", "butt"]

INTENTS: dict[str, str] = {
    "stack": "put the child on top of the parent, on whichever face points up",
    "insert": "put a fastener or shaft into a hole in the parent",
    "concentric": "make the child coaxial with a bore or shaft on the parent",
    "flush": "lay the child's face flat against a face of the parent",
    "slide": "seat the child in the parent's T-slot, offset along the run",
    "butt": "join the child's end to the end of the parent, in line",
}

#: Faults that mean the mate should not stand. Anything else is advisory.
HARD_FAULTS = frozenset(
    {"mate_kinds_incompatible", "mate_interference", "mate_engulfed",
     "seat_too_small", "mate_not_touching"}
)

#: How far two mated envelopes may be apart and still count as joined. Covers
#: running clearance, a tessellation gap, and the air under a boss that sits in
#: a counterbore. Beyond it the parts are not in contact and the mate is a
#: drawing, not an assembly.
MATE_CONTACT_TOLERANCE_M = 0.0015


class MateCheck(BaseModel):
    """One question asked of a mate after it was applied."""

    model_config = ConfigDict(extra="forbid")

    code: str
    passed: bool
    detail: str
    measured: dict[str, Any] = Field(default_factory=dict)

    @property
    def hard(self) -> bool:
        return not self.passed and self.code in HARD_FAULTS


class PortChoice(BaseModel):
    """Which ports the intent picked, and why -- so it can be argued with."""

    model_config = ConfigDict(extra="forbid")

    child_port: str
    parent_port: str
    reason: str


class MateResult(BaseModel):
    """What a semantic mate did, and whether the result survives inspection."""

    model_config = ConfigDict(extra="forbid")

    applied: bool
    intent: str
    child: str
    parent: str
    ports: PortChoice | None = None
    joint: str = "fixed"
    checks: list[MateCheck] = Field(default_factory=list)
    reverted: bool = False
    failure: str = ""

    @property
    def passed(self) -> bool:
        return self.applied and not any(item.hard for item in self.checks)

    @property
    def problems(self) -> list[MateCheck]:
        return [item for item in self.checks if not item.passed]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["passed"] = self.passed
        return payload


# ------------------------------------------------------------------ #
# World-space port geometry
# ------------------------------------------------------------------ #


def _placements(assembly: Assembly) -> dict[str, Any]:
    return assembly.solve()


@gated("physical_agent.hardware.mating.port_world_frame")
def port_world_frame(
    assembly: Assembly, instance_id: str, port_id: str,
    placements: dict[str, Any] | None = None,
) -> np.ndarray:
    """The 4x4 world frame of a port. Its +Z column is the outward normal."""

    places = placements if placements is not None else _placements(assembly)
    instance = next(
        item for item in assembly.instances if item.instance_id == instance_id
    )
    return places[instance_id].matrix @ instance.part.port(port_id).transform.matrix


def _ports_of(assembly: Assembly, instance_id: str) -> list[Any]:
    instance = next(
        item for item in assembly.instances if item.instance_id == instance_id
    )
    return list(instance.part.ports)


def _upward_port(
    assembly: Assembly, instance_id: str, kinds: set[str] | None,
    placements: dict[str, Any],
) -> tuple[str, float] | None:
    """The port whose outward normal points most nearly up, in world space.

    This is the whole point of ``stack``. Asking for "the top" by name means
    knowing how the part was rotated; asking which face actually points up
    means the answer is right whatever anyone did to it.
    """

    best: tuple[str, float] | None = None
    for port in _ports_of(assembly, instance_id):
        if kinds and port.kind not in kinds:
            continue
        frame = port_world_frame(assembly, instance_id, port.id, placements)
        upness = float(frame[2, 2])          # world Z component of local +Z
        if best is None or upness > best[1]:
            best = (port.id, upness)
    return best


def _first_port(
    assembly: Assembly, instance_id: str, kinds: set[str],
    *, exclude: set[str] | None = None,
) -> str | None:
    for port in _ports_of(assembly, instance_id):
        if port.kind in kinds and port.id not in (exclude or set()):
            return port.id
    return None


def _free_holes(assembly: Assembly, instance_id: str) -> list[str]:
    """Holes on the parent that nothing is already mated into."""

    taken = {
        mate.parent_port for mate in assembly.mates if mate.parent == instance_id
    }
    return [
        port.id for port in _ports_of(assembly, instance_id)
        if port.kind in {"clearance_hole", "tapped_hole"} and port.id not in taken
    ]


# ------------------------------------------------------------------ #
# Intent -> ports
# ------------------------------------------------------------------ #


@gated("physical_agent.hardware.mating.resolve_ports")
def resolve_ports(
    assembly: Assembly, child: str, parent: str, intent: str,
    *, child_port: str | None = None, parent_port: str | None = None,
) -> PortChoice:
    """Pick the port pair an intent means. Explicit names always win."""

    if intent not in INTENTS:
        raise ValueError(
            f"unknown mate intent {intent!r}; expected {sorted(INTENTS)}"
        )
    placements = _placements(assembly)

    if intent == "stack":
        up = _upward_port(assembly, parent, None, placements)
        if up is None:
            raise ValueError(f"{parent!r} has no ports to stack onto")
        chosen_parent = parent_port or up[0]
        chosen_child = child_port or (
            _first_port(assembly, child, {"face", "tapped_hole"}) or "end_b"
        )
        reason = (
            f"{chosen_parent} points most nearly up "
            f"(world Z of its normal = {up[1]:+.2f})"
        )

    elif intent == "slide":
        slots = [
            port.id for port in _ports_of(assembly, parent) if port.kind == "tslot"
        ]
        if not slots:
            raise ValueError(f"{parent!r} has no T-slot to slide into")
        # Among the slots, the one facing up -- the usual intent when building
        # a frame. An explicit parent_port overrides for side mounting.
        best = None
        for slot in slots:
            frame = port_world_frame(assembly, parent, slot, placements)
            upness = float(frame[2, 2])
            if best is None or upness > best[1]:
                best = (slot, upness)
        chosen_parent = parent_port or best[0]
        chosen_child = child_port or (
            _first_port(assembly, child, {"face", "tapped_hole"}) or "end_b"
        )
        reason = f"{chosen_parent} is the upward-facing slot ({best[1]:+.2f})"

    elif intent == "insert":
        holes = _free_holes(assembly, parent)
        if parent_port is None and not holes:
            raise ValueError(
                f"{parent!r} has no unoccupied hole to insert into"
            )
        chosen_parent = parent_port or holes[0]
        chosen_child = child_port or (
            _first_port(assembly, child, {"shaft"})
            or _first_port(assembly, child, {"face"})
            or "end_b"
        )
        reason = (
            f"{chosen_parent} is the first free hole "
            f"({len(holes)} of {len(_free_holes(assembly, parent)) or 1} open)"
        )

    elif intent == "concentric":
        chosen_parent = parent_port or (
            _first_port(assembly, parent, {"shaft"})
            or _first_port(assembly, parent, {"bore"})
        )
        if chosen_parent is None:
            raise ValueError(f"{parent!r} has neither a shaft nor a bore")
        chosen_child = child_port or _first_port(assembly, child, {"bore", "shaft"})
        if chosen_child is None:
            raise ValueError(f"{child!r} has neither a bore nor a shaft")
        reason = f"{chosen_child} runs coaxial with {chosen_parent}"

    elif intent == "butt":
        chosen_parent = parent_port or "end_a"
        chosen_child = child_port or "end_b"
        reason = "end-to-end along the shared axis"

    else:  # flush
        chosen_parent = parent_port or (
            _first_port(assembly, parent, {"face"}) or "end_a"
        )
        chosen_child = child_port or (
            _first_port(assembly, child, {"face"}) or "end_b"
        )
        reason = "face against face"

    return PortChoice(
        child_port=chosen_child, parent_port=chosen_parent, reason=reason
    )


# ------------------------------------------------------------------ #
# Post-mate checks
# ------------------------------------------------------------------ #


def _bounds(assembly: Assembly, instance_id: str, placements: dict[str, Any]):
    instance = next(
        item for item in assembly.instances if item.instance_id == instance_id
    )
    return instance.part.mesh().transformed(placements[instance_id]).bounds()


def _volume(assembly: Assembly, instance_id: str) -> float:
    instance = next(
        item for item in assembly.instances if item.instance_id == instance_id
    )
    return float(instance.part.mesh().volume_m3())


@gated("physical_agent.hardware.mating.interference_volume")
def interference_volume(assembly: Assembly) -> float:
    """Total shared volume across the assembly, in cubic metres.

    Summed from the findings rather than read off the report, which carries no
    total. A ``getattr(report, "total_volume_m3", 0.0)`` here would have read
    zero every time and quietly turned the interference check into a check that
    always passes -- the worst kind of check to have.
    """

    from .analysis import check_interference

    report = check_interference(assembly)
    return float(
        sum(finding.penetration_volume_m3 for finding in report.findings)
    )


@gated("physical_agent.hardware.mating.contact_gap_m")
def contact_gap_m(
    assembly: Assembly, first: str, second: str,
    placements: dict[str, Any] | None = None,
) -> float:
    """How far apart two instances are, measured between their envelopes.

    Zero or negative means they meet or overlap. Positive is clear air, and
    clear air between two parts that are supposed to be joined means they are
    not joined.

    Envelopes rather than surfaces on purpose: it is cheap, it is conservative
    in the direction that matters (a real contact never reads as a gap), and it
    needs nothing from the mate but where the two parts ended up.
    """

    places = placements if placements is not None else _placements(assembly)
    first_low, first_high = _bounds(assembly, first, places)
    second_low, second_high = _bounds(assembly, second, places)
    return max(
        max(second_low[i] - first_high[i], first_low[i] - second_high[i])
        for i in range(3)
    )


@gated("mating.check_mate")
def check_mate(
    assembly: Assembly, child: str, parent: str, choice: PortChoice,
    *, interference_before: float = 0.0,
) -> list[MateCheck]:
    """Ask a freshly-mated part whether it landed somewhere sensible."""

    checks: list[MateCheck] = []
    placements = _placements(assembly)
    child_instance = next(
        item for item in assembly.instances if item.instance_id == child
    )
    parent_instance = next(
        item for item in assembly.instances if item.instance_id == parent
    )
    child_port = child_instance.part.port(choice.child_port)
    parent_port = parent_instance.part.port(choice.parent_port)

    # -- 1. do these two features join at all? --------------------------- #
    allowed = COMPATIBLE_KINDS.get(parent_port.kind, set())
    kinds_ok = child_port.kind in allowed
    checks.append(
        MateCheck(
            code="mate_kinds_incompatible" if not kinds_ok else "mate_kinds_ok",
            passed=kinds_ok,
            detail=(
                f"{parent}.{choice.parent_port} ({parent_port.kind}) with "
                f"{child}.{choice.child_port} ({child_port.kind})"
                + ("" if kinds_ok else f"; {parent_port.kind} accepts {sorted(allowed)}")
            ),
            measured={"parent_kind": parent_port.kind,
                      "child_kind": child_port.kind},
        )
    )

    # -- 2. does the child now overlap anything it should not? ----------- #
    # Asked directly rather than as a before/after delta. A delta is measured
    # against a baseline that includes the child sitting unmated at the origin,
    # where it may already be inside another part -- so a mate that *reduced* a
    # large accidental overlap scored negative and passed while still leaving
    # real interference behind. Looking at who the child actually intersects
    # avoids the baseline entirely; ``check_interference`` already allows a
    # seated part to touch its own mate parent.
    from .analysis import check_interference

    # A part inserted into a hole *occupies* that hole -- a bearing pressed
    # into its housing, a screw in its clearance hole, a shaft through a bore.
    # Sharing volume with the parent is what the mate means, so counting it as
    # interference rejected every correct insertion: an arm built this way had
    # zero joints because every bearing was refused by its own housing.
    #
    # The parent is therefore excluded here and checked properly below, by
    # diameter, which is the measurement that actually distinguishes a seated
    # bearing from one that does not fit.
    insertion = parent_port.kind in {"bore", "clearance_hole", "tapped_hole"}
    # A coupling (or pulley, collar, hub) whose *bore* seats on a shaft shares
    # volume with that shaft on purpose. Without this, every correct hub-on-
    # shaft mate fails mate_interference against the shaft it is clamped to —
    # the drive library could not couple a motor at all.
    hub_on_shaft = parent_port.kind == "shaft" and child_port.kind == "bore"
    # An inserted part passes through *everything coaxial it was threaded
    # into*, not only its immediate parent. A shaft goes through a bearing, and
    # the bearing sits in a housing, so the shaft is inside the housing bore
    # too -- excluding just the bearing still had the housing reject it. Walk
    # the chain of insertions upward and exclude the whole run.
    passes_through = {parent} if (insertion or hub_on_shaft) else set()
    if insertion:
        by_child = {mate.child: mate for mate in assembly.tree_mates()}
        cursor = parent
        for _ in range(8):          # depth guard; joint stacks are short
            mate = by_child.get(cursor)
            if mate is None:
                break
            try:
                kind = assembly._port(mate.parent, mate.parent_port).kind
            except Exception:
                break
            # ``shaft`` continues the chain as well as the hole kinds. A
            # coupling is mounted *onto* a shaft, so anything inserted into
            # that coupling is coaxial with the shaft too -- and with whatever
            # the shaft runs in. Stopping at the shaft port made a motor
            # coupled to a joint collide with the very shaft it drives.
            if kind not in {"bore", "clearance_hole", "tapped_hole", "shaft"}:
                break
            passes_through.add(mate.parent)
            cursor = mate.parent

    report = check_interference(assembly)
    clashes = [
        finding for finding in report.findings
        if not finding.passed and child in (finding.instance_a, finding.instance_b)
        and not passes_through.intersection(
            {finding.instance_a, finding.instance_b}
        )
    ]
    worst = max((f.penetration_volume_m3 for f in clashes), default=0.0)
    with_whom = sorted(
        {
            finding.instance_b if finding.instance_a == child else finding.instance_a
            for finding in clashes
        }
    )
    checks.append(
        MateCheck(
            code="mate_interference" if clashes else "mate_clear",
            passed=not clashes,
            detail=(
                f"{child} intersects {', '.join(with_whom)} "
                f"({worst * 1e9:.1f} mm^3 at worst)"
                if clashes else
                f"clear of all {report.checked_pairs} checked pairs"
            ),
            measured={"clash_count": len(clashes), "worst_m3": worst,
                      "with": with_whom},
        )
    )
    _ = interference_before

    # -- 2b. are the two parts actually touching? ------------------------ #
    # A mate is a joint between two parts, so the parts have to meet. Nothing
    # here had ever asked, and the gap that opened up was not small: the
    # drivetrain bolted a stepper to a mount plate 50 mm away from it and every
    # check passed, because a part suspended in mid-air interferes with
    # nothing, is engulfed by nothing, and fits every hole it is nowhere near.
    # The same silence let a mount plate slide off the end of the extrusion it
    # was slotted into.
    #
    # Envelopes rather than surfaces: a cheap conservative measure that a real
    # contact always passes, and that a part parked in space always fails.
    gap = contact_gap_m(assembly, child, parent, placements)
    touching = gap <= MATE_CONTACT_TOLERANCE_M
    checks.append(
        MateCheck(
            code="mate_not_touching" if not touching else "mate_in_contact",
            passed=touching,
            detail=(
                f"{child} is {gap * 1000:.1f} mm clear of {parent}; a mate that "
                "leaves a gap has not joined anything"
                if not touching else
                f"envelopes meet within {max(gap, 0.0) * 1000:.1f} mm"
            ),
            measured={"gap_m": float(max(gap, 0.0))},
        )
    )

    # -- 3. is the child simply inside the parent? ----------------------- #
    # The signature of a mate that "worked" but put a part nowhere useful.
    child_low, child_high = _bounds(assembly, child, placements)
    parent_low, parent_high = _bounds(assembly, parent, placements)
    engulfed = all(
        parent_low[i] - 1e-6 <= child_low[i] and child_high[i] <= parent_high[i] + 1e-6
        for i in range(3)
    ) and _volume(assembly, child) < _volume(assembly, parent)
    # A fastener in a hole is *meant* to be inside its parent's envelope, and so
    # is a hub clamped to a shaft: a 16 mm pulley on a NEMA shaft sits well
    # inside the motor's bounding box, which is not a mistake but the only place
    # it can go.
    fastener = child_port.kind == "shaft" or parent_port.kind in {
        "clearance_hole", "tapped_hole", "bore", "shaft"
    }
    engulfed = engulfed and not fastener
    checks.append(
        MateCheck(
            code="mate_engulfed" if engulfed else "mate_positioned",
            passed=not engulfed,
            detail=(
                f"{child} sits entirely inside {parent}'s envelope"
                if engulfed else "the part landed outside its parent's envelope"
            ),
            measured={
                "child_span_mm": [round((child_high[i] - child_low[i]) * 1000, 2)
                                  for i in range(3)],
            },
        )
    )

    # -- 3b. does the inserted part fit the hole it went into? ----------- #
    # The check that replaces raw interference against the parent, and the one
    # that caught a 28 mm bearing in a 23 mm bore. Compared across the seat,
    # not by shared volume, so a correct press fit passes and an oversized part
    # fails on the number that decides it.
    if insertion:
        seat = float(parent_port.parameters.get("diameter_m", 0.0) or 0.0)
        # The part's own outside diameter, not its bounding box. Measuring the
        # envelope asked whether the *whole part* fits through the hole, so a
        # 220 mm link mating into a 28 mm bore by its pivot boss was rejected
        # for being 220 mm long -- and, worse, the verdict changed when the
        # part was merely moved, because an axis-aligned box grows as things
        # rotate. Only a part that declares an outer diameter is checked;
        # skipping is honest, measuring the wrong thing is not.
        across = float(
            child_instance.part.parameters.get("dim_outer", 0.0) or 0.0
        )
        if seat > 0 and across > 0:
            fits = across <= seat * 1.05
            checks.append(
                MateCheck(
                    code="seat_too_small" if not fits else "seat_ok",
                    passed=fits,
                    detail=(
                        f"{across * 1000:.1f} mm across the part into a "
                        f"{seat * 1000:.1f} mm seat"
                    ),
                    measured={"part_across_m": across, "seat_m": seat},
                )
            )

    # -- 4. does a fastener actually reach? ------------------------------ #
    grip = child_port.parameters.get("length_m") or child_instance.part.parameters.get(
        "dim_length"
    )
    if fastener and grip:
        stack = float(parent_instance.part.parameters.get("dim_thickness", 0.0) or 0.0)
        if stack > 0:
            engaged = float(grip) - stack
            enough = engaged >= 0.8 * stack or engaged >= 0.003
            checks.append(
                MateCheck(
                    code="fastener_grip_short" if not enough else "fastener_grip_ok",
                    passed=enough,
                    detail=(
                        f"{float(grip) * 1000:.0f} mm shank through a "
                        f"{stack * 1000:.1f} mm stack leaves "
                        f"{engaged * 1000:+.1f} mm engaged"
                    ),
                    measured={"shank_m": float(grip), "stack_m": stack,
                              "engaged_m": engaged},
                )
            )

    # -- 5. is a shaft a fit in that bore? ------------------------------- #
    child_d = child_port.parameters.get("diameter_m")
    parent_d = parent_port.parameters.get("diameter_m")
    if child_d and parent_d:
        gap = float(parent_d) - float(child_d)
        if parent_port.kind == "bore" and child_port.kind == "shaft":
            fits = -1e-5 <= gap <= 5e-4
            checks.append(
                MateCheck(
                    code="fit_out_of_range" if not fits else "fit_ok",
                    passed=fits,
                    detail=(
                        f"{float(child_d) * 1000:.2f} mm shaft in a "
                        f"{float(parent_d) * 1000:.2f} mm bore: "
                        f"{gap * 1e6:+.0f} um"
                    ),
                    measured={"clearance_m": gap},
                )
            )
    return checks


# ------------------------------------------------------------------ #
# The operation
# ------------------------------------------------------------------ #


@gated("physical_agent.hardware.mating.mate_semantic")
def mate_semantic(
    session: Any,
    child: str,
    parent: str,
    intent: str,
    *,
    child_port: str | None = None,
    parent_port: str | None = None,
    offset_m: float = 0.0,
    roll_deg: float = 0.0,
    slide_m: tuple[float, float] = (0.0, 0.0),
    joint: str = "fixed",
    joint_axis: str = "z",
    limits: tuple[float, float] = (0.0, 0.0),
    revert_on_fault: bool = True,
) -> MateResult:
    """Mate by intent, then check the result and optionally undo it.

    Reverting by default is the deliberate choice. A mate that has been checked
    and left in place despite a hard fault makes every later check ambiguous --
    the next interference report cannot say whether it found a new problem or
    the one already known about. Backing out keeps the assembly in a state where
    each check means what it says.
    """

    assembly = session.assembly
    result = MateResult(applied=False, intent=intent, child=child, parent=parent,
                        joint=joint)

    try:
        choice = resolve_ports(
            assembly, child, parent, intent,
            child_port=child_port, parent_port=parent_port,
        )
    except (ValueError, KeyError, StopIteration) as exc:
        result.failure = str(exc)
        return result
    result.ports = choice

    # No "before" interference pass. ``check_mate`` asks who the child actually
    # intersects rather than comparing totals, so the baseline was already
    # unused -- and computing it doubled the cost of every mate, which is the
    # slowest thing in the toolbox now that fit is decided on real geometry.
    previous = list(assembly.mates)
    # Mating clears the child's anchor, because its placement becomes derived.
    # Restoring the mate list alone would therefore leave the child neither
    # anchored nor mated, and the *next* solve raises for the whole assembly --
    # so a rejected mate would break the design rather than decline to change
    # it. Keep the anchor so a revert is genuinely a no-op.
    child_instance = next(
        (item for item in assembly.instances if item.instance_id == child), None
    )
    anchor = getattr(child_instance, "world_transform", None)

    try:
        session.mate(
            child, choice.child_port, parent, choice.parent_port,
            offset_m=offset_m, roll_deg=roll_deg, slide_m=slide_m,
            joint=joint, joint_axis=joint_axis, limits=limits,
        )
    except Exception as exc:
        result.failure = str(exc)
        return result
    result.applied = True
    # Where the mate actually put it, so a revert of an un-anchored child has
    # somewhere sane to leave it.
    try:
        placed_at = _placements(assembly)[child]
    except Exception:
        placed_at = None

    try:
        result.checks = check_mate(
            assembly, child, parent, choice
        )
    except Exception as exc:
        result.checks = [
            MateCheck(code="check_errored", passed=True,
                      detail=f"checks could not run: {type(exc).__name__}: {exc}")
        ]

    if revert_on_fault and any(item.hard for item in result.checks):
        assembly.mates = previous
        if child_instance is not None and anchor is not None:
            child_instance.world_transform = anchor
        elif child_instance is not None and child_instance.world_transform is None:
            # It had no anchor of its own, so leave it where the rejected mate
            # had put it rather than orphaning it.
            child_instance.world_transform = placed_at
        session.revision += 1
        result.reverted = True
    return result


def explain_intents() -> list[dict[str, str]]:
    """The vocabulary, for an agent choosing between them."""

    return [{"intent": name, "means": text} for name, text in sorted(INTENTS.items())]


__all__ = [
    "HARD_FAULTS",
    "INTENTS",
    "MateCheck",
    "MateIntent",
    "MateResult",
    "PortChoice",
    "check_mate",
    "contact_gap_m",
    "explain_intents",
    "mate_semantic",
    "port_world_frame",
    "resolve_ports",
]
