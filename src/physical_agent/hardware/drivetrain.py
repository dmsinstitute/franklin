"""Getting torque from a motor into a joint, and saying whether it is enough.

Sizing a joint tells you it needs 1.96 N.m. That is only half an answer: the
largest NEMA frame in the catalogue holds 1.9 N.m, so the honest conclusion is
"not direct-drive", and the next question is what reduction closes the gap.
Until something actually mounts a motor and multiplies its torque, that
question has no answer inside the toolbox and the design stops at a number.

So a drive here is one operation that ends in a verdict. It mounts the motor,
couples it to the joint -- straight through, or through a belt reduction -- and
reports the torque that arrives at the joint alongside the torque the joint
needs. ``DriveBuild.drives()`` is the whole point: a boolean backed by two
numbers you can check by hand.

Two things are deliberately not smoothed over.

**The achieved ratio is not the requested one.** Pulleys come in whole teeth,
so asking for 3.5:1 gets whatever the available sizes actually make. The build
reports what it got, not what was asked for, because a design sized on a ratio
it does not have is a design that fails on the bench.

**Holding torque is not continuous torque.** A stepper's holding figure is what
it resists at standstill with rated current; it falls off with speed and it is
not a thermal rating. Sizing a joint to exactly its holding torque leaves no
margin for acceleration, friction, or a warm motor. ``margin`` is reported so
that being 2% inside the limit is visibly different from being 2x inside it.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .catalogue import BEARINGS, NEMA_FRAMES
from .joints import RUNNING_CLEARANCE_M

#: GT2 pulley sizes the dimension tables carry, so a drive built from them
#: produces BOM lines that resolve.
AVAILABLE_PULLEY_TEETH = (16, 20, 30, 36, 60)

#: Toothed belt drives lose a little to bending and tooth engagement. Not a
#: measurement -- a conventional allowance, stated so it is visible.
BELT_EFFICIENCY = 0.95

#: What a stepper's holding torque should be derated by before it is treated
#: as usable. Holding torque is a standstill figure at rated current.
USABLE_FRACTION = 0.70

#: Flexible coupling body length (catalogue helical D19 L25 class).
COUPLING_LENGTH_M = 0.025


class DriveBuild(BaseModel):
    """A motor connected to a joint, and whether it can actually turn it."""

    model_config = ConfigDict(extra="forbid")

    name: str
    joint: str
    frame: str
    motor: str = ""
    mount: str = ""
    coupling: str = ""
    #: What was asked for.
    requested_ratio: float = 1.0
    #: What the available pulley sizes actually produce.
    ratio: float = 1.0
    input_teeth: int = 0
    output_teeth: int = 0
    holding_nm: float = 0.0
    #: Torque arriving at the joint, after reduction and losses, derated.
    output_nm: float = 0.0
    required_nm: float = 0.0
    instances: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    #: Measured belt geometry when a reduction was fitted: centre distance the
    #: structure produced, cut length, tooth count, wrap angles.
    belt: dict[str, Any] = Field(default_factory=dict)

    @property
    def built(self) -> bool:
        return not self.problems

    @property
    def margin(self) -> float:
        """Output over requirement. Below 1.0 the joint cannot be held."""

        if self.required_nm <= 0:
            return float("inf")
        return self.output_nm / self.required_nm

    def drives(self, required_nm: float | None = None) -> bool:
        need = self.required_nm if required_nm is None else required_nm
        return need > 0 and self.output_nm >= need

    def verdict(self) -> str:
        if not self.built:
            return f"not built: {'; '.join(self.problems)}"
        if self.required_nm <= 0:
            return (
                f"{self.frame} through {self.ratio:.2f}:1 delivers "
                f"{self.output_nm:.2f} N.m; no requirement given to check it against"
            )
        verb = "holds" if self.drives() else "CANNOT HOLD"
        return (
            f"{self.frame} ({self.holding_nm:.2f} N.m holding) through "
            f"{self.ratio:.2f}:1 delivers {self.output_nm:.2f} N.m usable; "
            f"joint needs {self.required_nm:.2f} N.m -- {verb} "
            f"({self.margin:.2f}x margin)"
        )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["built"] = self.built
        payload["margin"] = (
            None if self.margin == float("inf") else self.margin
        )
        payload["drives"] = self.drives() if self.required_nm > 0 else None
        payload["verdict"] = self.verdict()
        return payload


def _why(result: Any) -> str:
    """Why a mate did not stand, in one phrase.

    Written once rather than inlined at each call site: the same three-way
    conditional appeared four times, and a mate that was never attempted reads
    differently from one that was rejected.
    """

    if result is None:
        return "no attempt"
    if getattr(result, "problems", None):
        return str(result.problems[0].code)
    return str(getattr(result, "failure", "") or "rejected")


def choose_reduction(requested: float) -> tuple[int, int, float]:
    """The closest ratio the stocked pulley sizes can actually make.

    Returns input teeth, output teeth, and the achieved ratio -- which is what
    the drive is sized on. Reporting the requested figure instead is how a
    design ends up assuming a reduction it does not have.
    """

    if requested <= 1.0:
        return (0, 0, 1.0)
    best: tuple[int, int, float] | None = None
    for small in AVAILABLE_PULLEY_TEETH:
        for large in AVAILABLE_PULLEY_TEETH:
            if large <= small:
                continue
            achieved = large / small
            error = abs(achieved - requested)
            if best is None or error < abs(best[2] - requested):
                best = (small, large, achieved)
    return best or (0, 0, 1.0)


def choose_reduction_at_least(
    minimum: float, *, limit: float = 8.0
) -> tuple[int, int, float] | None:
    """The smallest stocked ratio that meets or exceeds ``minimum``.

    Sizing rounds *up*. A reduction that lands just under the requirement is
    not a near miss, it is a joint that sags.
    """

    candidates = [
        (small, large, large / small)
        for small in AVAILABLE_PULLEY_TEETH
        for large in AVAILABLE_PULLEY_TEETH
        if large > small and minimum <= large / small <= limit
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[2])


def usable_torque(frame: str, ratio: float = 1.0, *, belt: bool = False) -> float:
    """Torque a frame can actually be relied on for at a joint.

    Derated from holding torque, then multiplied by the reduction and, for a
    belt, by its efficiency.
    """

    if frame not in NEMA_FRAMES:
        raise ValueError(
            f"unknown motor frame {frame!r}; expected {sorted(NEMA_FRAMES)}"
        )
    holding = float(NEMA_FRAMES[frame]["holding_nm"])
    efficiency = BELT_EFFICIENCY if belt and ratio > 1.0 else 1.0
    return holding * USABLE_FRACTION * ratio * efficiency


def size_drive(required_nm: float, *, ratio_limit: float = 8.0) -> dict[str, Any]:
    """The smallest frame and reduction that will hold a given torque.

    Answers the question the arm ended on: it needs 1.96 N.m and no frame
    delivers that directly, so what does?
    """

    options: list[dict[str, Any]] = []
    for frame in sorted(NEMA_FRAMES, key=lambda f: NEMA_FRAMES[f]["holding_nm"]):
        direct = usable_torque(frame)
        if direct >= required_nm:
            options.append({"frame": frame, "ratio": 1.0, "output_nm": direct,
                            "reduction": "direct"})
            continue
        # The smallest ratio that is *enough*, not the one nearest the
        # arithmetic figure. Picking the nearest chose 1.50:1 where 1.60 was
        # wanted and reported "nothing suffices" for an arm a NEMA23 drives
        # comfortably at 1.67:1 -- a sizing routine that rounds toward failure.
        need = required_nm / max(direct * BELT_EFFICIENCY, 1e-9)
        pick = choose_reduction_at_least(need, limit=ratio_limit)
        if pick is None:
            continue
        small, large, achieved = pick
        output = usable_torque(frame, achieved, belt=True)
        if output >= required_nm:
            options.append({
                "frame": frame, "ratio": achieved, "output_nm": output,
                "reduction": f"GT2 {small}T -> {large}T",
            })
    return {
        "required_nm": required_nm,
        "options": options,
        "recommended": options[0] if options else None,
        "note": (
            "holding torque derated to "
            f"{USABLE_FRACTION:.0%}; not a continuous or thermal rating"
        ),
    }


def _slide_candidates(
    requested: float, *, limit: float | None = None
) -> list[float]:
    """Positions along a slot to try, the asked-for one first.

    Stepping out alternately in both directions keeps the plate as near to
    where it was wanted as the geometry allows, instead of marching off one
    end of the extrusion.

    ``limit`` is how far the child can travel and still be on the run. Without
    it the search would find the far end of the column, where a plate hanging
    off the top touches by a few millimetres of its edge, clears everything,
    and passes -- a mount bolted to nothing much.
    """

    out = [requested]
    for step in (0.045, 0.090, 0.135, 0.180):
        out.extend((requested + step, requested - step))
    if limit is None:
        return out
    return [value for value in out if abs(value) <= limit] or [
        max(-limit, min(limit, requested))
    ]


def _slot_reach(session: Any, parent: str, child: str) -> float:
    """How far along its run a child may slide and still sit on the parent."""

    try:
        assembly = session.assembly
        places = assembly.solve()
        parent_part = next(
            item.part for item in assembly.instances if item.instance_id == parent
        )
        child_part = next(
            item.part for item in assembly.instances if item.instance_id == child
        )
        low, high = parent_part.mesh().transformed(places[parent]).bounds()
        run = float(np.max(np.asarray(high) - np.asarray(low)))
        child_low, child_high = child_part.mesh().bounds()
        footprint = float(np.max(np.asarray(child_high) - np.asarray(child_low)))
    except (KeyError, StopIteration, ValueError):
        return float("inf")
    return max(0.0, (run - footprint) / 2.0)


def _across_half_m(session: Any, parent: str) -> float:
    """Half the parent's smallest cross-section, which is what a shaft must miss."""

    try:
        assembly = session.assembly
        places = assembly.solve()
        part = next(
            item.part for item in assembly.instances if item.instance_id == parent
        )
        low, high = part.mesh().transformed(places[parent]).bounds()
        span = np.asarray(high) - np.asarray(low)
    except (KeyError, StopIteration, ValueError):
        return 0.0
    return float(np.min(span)) / 2.0


def _lateral_candidates(
    frame: str, requested: float, across_half_m: float = 0.0
) -> list[float]:
    """Positions across a slot to try, nearest a workable one first.

    A NEMA shaft leaves the plate perpendicular to the face it is bolted to, so
    on a section narrower than the motor the only way for the shaft to be in
    air is for the motor to hang past the edge. How far past is arithmetic, not
    a search: half the section plus half the frame. Searching for it from zero
    meant trying every position along the slot at an offset that could never
    work, which is dozens of mate checks to learn something measurable.

    There is not much room to play with either: the plate has to stay on the
    section while the motor hangs off it, and for a NEMA23 on a 2020 those two
    demands leave about 6 mm between them. A drive built at the near end of that
    window clears by 2 mm, which the simulator reports as touching -- correctly,
    since it is far too tight for a bolt head. Wider section or a longer plate
    is the fix, and that is the designer's call.
    """

    half = float(NEMA_FRAMES.get(frame, {}).get("frame", 0.042)) / 2.0
    clear = across_half_m + half
    out: list[float] = []
    if abs(requested) >= clear:
        out.append(requested)
    # Just past clear, then further out. The window is narrow at the far end
    # too: push the plate out much beyond this and it stops overlapping the
    # section it is bolted to.
    for extra in (0.002, 0.006, 0.012, 0.030):
        step = clear + extra
        out.extend((requested + step, requested - step))
    if requested not in out:
        out.append(requested)
    return out


def _standoff_candidates(
    session: Any, motor: str, *, base: float | None = None
) -> list[float]:
    """Places to try parking a coaxial motor, nearest sensible first.

    Two fixed offsets were not enough. Where a direct-drive motor can go
    depends on what is already around the joint -- the housing it drives
    through, the column the housing is bolted to, and the link that swings off
    it -- and none of that is known when a constant is written. On a bare joint
    a 60 mm standoff cleared everything; add the arm and the same offset put
    the motor through the link.

    So the magnitude comes from the motor's own body, which is the part that
    has to fit, and both directions are tried at increasing distance. The
    caller keeps the first that passes its checks, so "far enough out" is
    discovered rather than assumed.
    """

    instance = next(
        (item for item in session.assembly.instances
         if item.instance_id == motor), None
    )
    body = 0.05
    if instance is not None:
        low, high = instance.part.mesh().bounds()
        body = max(high[i] - low[i] for i in range(3))

    base = base if base is not None else body * 0.85 + COUPLING_LENGTH_M / 2.0
    candidates: list[float] = []
    for scale in (1.0, 1.25, 1.6, 2.0, 2.6):
        candidates.extend((base * scale, -base * scale))
    return candidates


def _shaft_diameter(session: Any, instance_id: str) -> float:
    """The diameter of a joint's output shaft, from its own port."""

    instance = next(
        item for item in session.assembly.instances
        if item.instance_id == instance_id
    )
    for port in instance.part.ports:
        if port.kind == "shaft" and port.parameters.get("diameter_m"):
            return float(port.parameters["diameter_m"])
    return 0.008


#: Extra axial air beyond the geometric stack. It was 15 mm, to keep the
#: coupling away from a housing whose envelope proxy was a solid block; now
#: that fit is measured on the modelled geometry, the stack is the stack and
#: only running clearance is left.
COUPLING_CLEARANCE_EXTRA_M = 0.0

#: Pull the motor body back from a coupling so the frame clears the joint
#: housing it is driving. Tried both signs at mate time.
MOTOR_COUPLING_STANDOFF_M = 0.060

#: Stations along a NEMA shaft to try seating the driving pulley, from the port
#: outward. A NEMA23 shaft is 21 mm long, so these are the only offsets that
#: are on it at all. The previous value was 50 mm -- chosen when a pulley near
#: the motor body read as engulfed by its bounding box, which put the pulley
#: 30 mm past the end of the shaft it was supposed to be clamped to.
_PULLEY_ON_MOTOR_OFFSETS_M = (0.0, 0.004, -0.004, 0.008, -0.008)

#: How far the motor shaft sits into the coupling bore. A coupling grips most
#: of the shaft it is clamped to, so these are the only offsets where the two
#: parts are in contact at all.
_COUPLING_INSERTION_OFFSETS_M = (0.0, 0.005, -0.005, 0.010, -0.010)


class MountBuild(BaseModel):
    """A NEMA motor bolted to structure through a mount plate."""

    model_config = ConfigDict(extra="forbid")

    name: str
    frame: str
    parent: str
    mount: str = ""
    motor: str = ""
    #: Where along the slot the plate actually landed, which is not always
    #: where it was asked for.
    slide_m: float = 0.0
    #: How far across the slot the plate had to move for the motor to clear
    #: the structure behind it. Zero means it sat centred.
    lateral_m: float = 0.0
    instances: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)

    @property
    def built(self) -> bool:
        return not self.problems

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["built"] = self.built
        return payload


@gated("drivetrain.add_motor_mount")
def add_motor_mount(
    session: Any,
    parent: str,
    *,
    frame: str = "NEMA17",
    name: str | None = None,
    parent_port: str | None = None,
    profile: str = "2020",
    slide_m: tuple[float, float] = (0.0, 0.0),
) -> MountBuild:
    """Bolt a stepper to structure through a NEMA mount plate.

    The plate carries the bolt pattern the motor actually uses; a NEMA frame
    does not mate to a T-slot. Standoff clears boss and shaft through the plate
    into the extrusion behind it.
    """

    from .mating import mate_semantic

    label = name or f"{frame.lower()}_mount"
    build = MountBuild(name=label, frame=frame, parent=parent)
    if frame not in NEMA_FRAMES:
        build.problems.append(f"unknown motor frame {frame!r}")
        return build

    plate = session.add(
        "motor_mount_plate",
        {"frame": frame, "profile": profile},
        instance_id=f"{label}_plate",
    )
    build.mount = plate
    build.instances.append(plate)
    # Slide along the run until the plate finds room. Two motors on one column
    # both defaulted to the middle and the second landed on the first, which
    # made "put a drive on each joint" a task of computing free offsets by
    # hand -- the exact hand-stacking the joint abstraction exists to remove.
    # The requested position is tried first and kept when it is clear, so an
    # explicit placement still wins; the search only rescues a collision.
    motor = session.add(
        "stepper_motor",
        {"frame": frame},
        instance_id=f"{label}_motor",
    )
    build.motor = motor
    build.instances.append(motor)

    # Plate position and motor position are one problem, not two. A motor bolts
    # *flat* to its plate -- boss in the pilot, shaft through the clearance bore
    # -- so the only freedom left is where the plate sits, and the shaft has to
    # come out somewhere that is not inside the structure. Hence the pair of
    # searches: along the slot for room beside another mount, across it for the
    # motor to overhang the section.
    #
    # What this replaced was a search over how far to hold the motor *off* the
    # plate, which found 50 mm and called it mounted. The mate said "flush" and
    # the motor hung in mid-air, because a bolted-down motor drove its shaft
    # into the extrusion and the interference check -- correctly -- refused.
    seated = None
    bolted = None
    reach = _slot_reach(session, parent, plate)
    across_half = _across_half_m(session, parent)
    for lateral in _lateral_candidates(frame, slide_m[1], across_half):
        for shift in _slide_candidates(slide_m[0], limit=reach):
            seated = mate_semantic(
                session, plate, parent, "slide",
                parent_port=parent_port, slide_m=(shift, lateral),
            )
            if not seated.passed:
                continue
            bolted = mate_semantic(
                session, motor, plate, "flush",
                child_port="mount", parent_port="motor_face",
                offset_m=0.0,
            )
            if bolted.passed:
                build.slide_m = shift
                build.lateral_m = lateral
                return build
            # The plate is fine but the motor cannot live there; take the plate
            # back off before trying the next position.
            session.unmate(plate)
    if seated is None or not seated.passed:
        build.problems.append(f"mount plate onto {parent}: {_why(seated)}")
    else:
        build.problems.append(
            f"motor onto mount plate: {_why(bolted)}; no position along or across "
            f"{parent} put the {frame} shaft clear of the structure"
        )
    _withdraw(session, build)
    return build


def _withdraw(session: Any, build: Any) -> None:
    """Take back the parts a failed build put in the assembly.

    A build that gives up leaves its plate and motor sitting wherever the last
    attempt left them -- unmated, and so at the origin or worse. They are then
    real instances: they appear in the BOM, they collide with the machine, and
    the next check reports faults belonging to a subassembly that was refused.
    """

    for instance_id in reversed(list(getattr(build, "instances", []))):
        try:
            session.remove(instance_id)
        except (KeyError, ValueError):
            continue
    build.instances.clear()


#: How far the two pulley planes may miss each other before the belt is
#: reported as misaligned. A toothed belt tolerates a little; past this it
#: walks off the flange. Reported rather than corrected, because the fix is to
#: move the mount, which is the designer's decision.
BELT_ALIGNMENT_TOLERANCE_M = 0.0015

#: How closely the fitted loop must land on the driven pulley for the placement
#: to be believed. This is a check on the arithmetic above, not on the design.
BELT_PLACEMENT_TOLERANCE_M = 0.0005


class BeltFit(BaseModel):
    """Where a belt went, or why it could not go anywhere."""

    model_config = ConfigDict(extra="forbid")

    instance: str = ""
    path: dict[str, Any] = Field(default_factory=dict)
    problem: str = ""


def _fit_belt(
    session: Any,
    *,
    label: str,
    motor: str,
    input_pulley: str,
    output_pulley: str,
    small_teeth: int,
    large_teeth: int,
    pulley_offset_m: float,
) -> BeltFit:
    """Wrap a belt on the two pulleys wherever the structure put them.

    The centre distance is measured, not chosen: the motor mount, the joint,
    and the slot the plate landed in decide it between them. Everything the
    belt needs -- its cut length, its wrap angles, whether the two pulleys are
    even coplanar -- follows from that measurement.

    The alternative, and what this replaced, was adding a straight length of
    belt stock to the assembly and never mating it: a bar of rubber standing at
    the world origin, through whatever happened to be there, with a length from
    a tooth-count rule of thumb. It passed every check because nothing checks a
    part that is not attached to anything.
    """

    from .belt_path import BeltPathError, belt_path
    from .mating import mate_semantic, port_world_frame

    assembly = session.assembly
    try:
        places = assembly.solve()
        shaft_frame = port_world_frame(assembly, motor, "shaft", places)
    except (KeyError, ValueError, StopIteration) as exc:
        return BeltFit(problem=f"belt: cannot locate the pulleys ({exc})")

    centre_in = np.asarray(places[input_pulley].matrix)[:3, 3]
    centre_out = np.asarray(places[output_pulley].matrix)[:3, 3]
    axis_in = np.asarray(places[input_pulley].matrix)[:3, 2]
    axis_out = np.asarray(places[output_pulley].matrix)[:3, 2]

    if abs(float(np.dot(axis_in, axis_out))) < 0.999:
        angle = math.degrees(math.acos(min(1.0, abs(float(np.dot(axis_in, axis_out))))))
        return BeltFit(
            problem=(
                f"belt: the pulley shafts are {angle:.1f} deg out of parallel, "
                "so no belt runs between them"
            )
        )

    separation = centre_out - centre_in
    across = float(np.dot(separation, axis_in))
    in_plane = separation - across * axis_in
    centre_distance = float(np.linalg.norm(in_plane))
    if abs(across) > BELT_ALIGNMENT_TOLERANCE_M:
        return BeltFit(
            problem=(
                f"belt: the pulley planes are {abs(across) * 1000:.1f} mm apart "
                f"along the shaft (tolerance {BELT_ALIGNMENT_TOLERANCE_M * 1000:.1f} "
                "mm); the belt would run off the flange"
            )
        )

    try:
        path = belt_path(small_teeth, large_teeth, centre_distance)
    except BeltPathError as exc:
        return BeltFit(problem=f"belt: {exc}")

    belt = session.add(
        "timing_belt_loop",
        {
            "small_teeth": small_teeth,
            "large_teeth": large_teeth,
            "centre_distance_m": centre_distance,
            "width_m": 0.006,
        },
        instance_id=f"{label}_belt",
    )

    # The loop is modelled with the driven pulley along its own +X, so the mate
    # has to roll it until that +X points down the line between the two shafts.
    # ``mate`` composes parent_port . flip(roll) . child_port^-1, and this
    # part's port is the identity, so the roll is read straight off the
    # separation expressed in the shaft port's own axes.
    towards = in_plane / centre_distance
    local = np.asarray(shaft_frame)[:3, :3].T @ towards
    roll_deg = math.degrees(math.atan2(float(local[1]), float(local[0])))

    fitted = mate_semantic(
        session, belt, motor, "concentric",
        child_port="bore", parent_port="shaft",
        offset_m=pulley_offset_m, roll_deg=roll_deg,
    )
    if not fitted.passed:
        session.remove(belt)
        return BeltFit(problem=f"belt onto the driving shaft: {_why(fitted)}")

    # Where the loop's far end actually landed. The roll above is arithmetic on
    # a transform convention; this is the measurement that says it was right.
    placed = np.asarray(session.assembly.solve()[belt].matrix)
    far_end = placed @ np.array([centre_distance, 0.0, 0.0, 1.0])
    miss = float(np.linalg.norm(far_end[:3] - centre_out))
    if miss > BELT_PLACEMENT_TOLERANCE_M:
        session.remove(belt)
        return BeltFit(
            problem=(
                f"belt: the fitted loop misses the driven pulley by "
                f"{miss * 1000:.1f} mm"
            )
        )

    return BeltFit(instance=belt, path={**path.as_dict(), "misalignment_m": abs(across)})


def _hub_offsets_m(session: Any, designation: str, hub: str) -> list[float]:
    """Places along a joint shaft to try seating a pulley, nearest face first.

    Measured from the hub's own width rather than reused from the coupling: the
    coupling offset is a 25 mm body's reach, and borrowing it parked a 7.5 mm
    pulley past the end of the shaft, touching nothing at all.

    The ladder outward is for the shaft that is already occupied. A driven
    joint usually carries its link on the same proud section, so the first
    station is taken and the pulley stacks beyond it -- which is how the parts
    go on in the workshop, and the order does not have to be known in advance
    because each station is checked.
    """

    spec = BEARINGS[designation]
    housing_half = (float(spec["width"]) + 0.004) / 2.0
    instance = next(
        (item for item in session.assembly.instances if item.instance_id == hub),
        None,
    )
    face = 0.0075
    if instance is not None:
        low, high = instance.part.mesh().bounds()
        face = float(min(high[i] - low[i] for i in range(3)))

    base = housing_half + RUNNING_CLEARANCE_M + face / 2.0
    step = face / 2.0 + RUNNING_CLEARANCE_M + 0.006
    out: list[float] = []
    for index in range(4):
        station = base + index * step
        out.extend((station, -station))
    return out


def _aligned_hub_offsets_m(
    session: Any, joint: Any, hub: str, motor: str, fallback: list[float]
) -> list[float]:
    """Stations for the driven pulley, the one that lines up with the motor first.

    A belt runs in one plane. The driving pulley's plane is fixed by where the
    motor bolted, and the driven pulley can slide along its shaft, so the plane
    to aim for is known before the pulley is placed -- and aiming at it beats
    taking the first station that happens to clear, which left the two pulleys
    28 mm apart on an arm whose parts all fitted.
    """

    from .mating import port_world_frame

    try:
        assembly = session.assembly
        places = assembly.solve()
        shaft_frame = np.asarray(port_world_frame(assembly, motor, "shaft", places))
        seat = np.asarray(port_world_frame(assembly, joint.rotating, "shaft", places))
    except (KeyError, ValueError, StopIteration):
        return fallback

    axis = seat[:3, 2] / max(float(np.linalg.norm(seat[:3, 2])), 1e-12)
    wanted = float(np.dot(shaft_frame[:3, 3] - seat[:3, 3], axis))
    # Both signs, because which way the mate reads the offset depends on how
    # the joint was oriented, and only the measurement afterwards can tell.
    return [wanted, -wanted, *fallback]


def _coupling_offset_m(designation: str) -> float:
    """Axial offset that parks a coupling clear of the joint housing.

    Same idea as ``attach_to_joint``: concentric at zero lands inside the
    bearing stack. Magnitude from the bearing width; sign is tried both ways.
    """

    spec = BEARINGS[designation]
    housing_half = (float(spec["width"]) + 0.004) / 2.0
    return (
        housing_half
        + RUNNING_CLEARANCE_M
        + COUPLING_LENGTH_M / 2.0
        + COUPLING_CLEARANCE_EXTRA_M
    )


@gated("drivetrain.add_motor_drive")
def add_motor_drive(
    session: Any,
    joint: Any,
    **options: Any,
) -> DriveBuild:
    """Mount a motor to a joint, and leave nothing behind if it cannot be done.

    See ``_build_motor_drive`` for the work. The wrapper exists for the last
    line: a drive that fails part way through has already put a plate, a motor
    and maybe a pulley into the assembly, and those parts stay in the BOM and
    in the way of everything else unless they are taken back out.
    """

    build = _build_motor_drive(session, joint, **options)
    if not build.built:
        _withdraw(session, build)
    return build


def _build_motor_drive(
    session: Any,
    joint: Any,
    *,
    frame: str = "NEMA17",
    ratio: float = 1.0,
    required_nm: float = 0.0,
    name: str | None = None,
    mount_on: str | None = None,
    mount_port: str | None = None,
    profile: str = "2020",
) -> DriveBuild:
    """Mount a motor to a joint and report whether it can turn it.

    ``ratio`` of 1 couples the motor straight to the joint shaft. Above 1 it
    fits a GT2 pair, and the achieved ratio comes back on the result because
    whole teeth rarely give the number that was asked for.

    When ``mount_on`` is set, a NEMA mount plate is slid onto that structure
    first and the motor bolts to the plate (with shaft clearance). Direct-drive
    still couples motor shaft to joint shaft; the plate is what keeps the motor
    from being a free-floating mass on the coupling alone.
    """

    from .mating import mate_semantic
    from .robotics import Drive, add_drive

    label = name or f"{getattr(joint, 'name', 'joint')}_drive"
    small, large, achieved = choose_reduction(ratio)
    build = DriveBuild(
        name=label, joint=getattr(joint, "rotating", ""), frame=frame,
        requested_ratio=ratio, ratio=achieved,
        input_teeth=small, output_teeth=large,
        holding_nm=float(NEMA_FRAMES.get(frame, {}).get("holding_nm", 0.0)),
        required_nm=required_nm,
    )
    if frame not in NEMA_FRAMES:
        build.problems.append(f"unknown motor frame {frame!r}")
        return build
    if not getattr(joint, "rotating", ""):
        build.problems.append("the joint has no output shaft to drive")
        return build
    if not getattr(joint, "built", True):
        build.problems.append(
            "the joint did not build: "
            + "; ".join(getattr(joint, "problems", []) or ["unknown"])
        )
        return build

    build.output_nm = usable_torque(frame, achieved, belt=achieved > 1.0)

    if mount_on is not None and achieved <= 1.0:
        build.problems.append(
            "direct drive needs the motor coaxial with the joint shaft; "
            "omit mount_on for a coupling drive, or request ratio>1 for a "
            "belt reduction from a structure-mounted motor"
        )
        return build

    if achieved > 1.0 and mount_on is None:
        build.problems.append(
            "belt reduction requires mount_on so the motor sits on structure; "
            "the pulleys are not coaxial with a free-floating motor"
        )
        return build

    if mount_on is not None:
        mounted = add_motor_mount(
            session,
            mount_on,
            frame=frame,
            name=f"{label}_mount",
            parent_port=mount_port,
            profile=profile,
        )
        if not mounted.built:
            build.problems.extend(mounted.problems)
            return build
        build.mount = mounted.mount
        build.motor = mounted.motor
        build.instances.extend(mounted.instances)
        motor = mounted.motor
    else:
        motor = session.add(
            "stepper_motor",
            {"frame": frame},
            instance_id=f"{label}_motor",
        )
        build.motor = motor
        build.instances.append(motor)

    if achieved <= 1.0:
        # Direct drive: a flexible coupling spans motor shaft to joint shaft.
        shaft_d = float(NEMA_FRAMES[frame]["shaft_d"])
        joint_shaft_d = _shaft_diameter(session, joint.rotating)
        coupling = session.add(
            "flexible_coupling",
            {"bore_a_m": shaft_d, "bore_b_m": joint_shaft_d},
            instance_id=f"{label}_coupling",
        )
        build.coupling = coupling
        build.instances.append(coupling)
        # Stations outward, for the same reason the pulley has them: a driven
        # joint usually already carries its link on the proud end of the shaft,
        # and the coupling goes on beyond it.
        offset = _coupling_offset_m(getattr(joint, "designation", "6001-2RS"))
        step = COUPLING_LENGTH_M / 2.0 + RUNNING_CLEARANCE_M + 0.006
        joined = None
        for signed in [
            value
            for index in range(3)
            for value in (offset + index * step, -(offset + index * step))
        ]:
            joined = mate_semantic(
                session, coupling, joint.rotating, "concentric",
                child_port="bore_b", offset_m=signed,
            )
            if joined.passed:
                break
        if joined is None or not joined.passed:
            build.problems.append(
                "coupling onto joint shaft: "
                f"{_why(joined)}"
            )
            return build

        # The motor's shaft goes *into* the other bore of the coupling, so the
        # motor ends up right against it. It used to be stood off by most of a
        # motor body -- 80 mm of nothing between a shaft and the bore that is
        # supposed to be clamped round it -- which cleared the joint housing by
        # not being connected to anything.
        hung = None
        for signed in _COUPLING_INSERTION_OFFSETS_M:
            hung = mate_semantic(
                session, motor, coupling, "concentric",
                child_port="shaft", parent_port="bore_a",
                offset_m=signed,
            )
            if hung.passed:
                break
        if hung is None or not hung.passed:
            build.problems.append(
                "motor onto coupling: "
                f"{_why(hung)}"
            )
            return build
    else:
        # Belt reduction: large pulley on the joint, small on the motor.
        output_pulley = session.add(
            f"spec:pulley_gt2_{large}t",
            {},
            instance_id=f"{label}_pulley_out",
        )
        build.instances.append(output_pulley)
        fitted = None
        stations = _aligned_hub_offsets_m(
            session, joint, output_pulley, motor,
            _hub_offsets_m(
                session, getattr(joint, "designation", "6001-2RS"), output_pulley
            ),
        )
        for signed in stations:
            fitted = mate_semantic(
                session, output_pulley, joint.rotating, "concentric",
                offset_m=signed,
            )
            if fitted.passed:
                break
        if fitted is None or not fitted.passed:
            build.problems.append(
                "output pulley onto joint shaft: "
                f"{_why(fitted)}"
            )
            return build

        input_pulley = session.add(
            f"spec:pulley_gt2_{small}t",
            {},
            instance_id=f"{label}_pulley_in",
        )
        build.instances.append(input_pulley)
        on_motor = None
        pulley_offset_m = 0.0
        for signed in _PULLEY_ON_MOTOR_OFFSETS_M:
            on_motor = mate_semantic(
                session, input_pulley, motor, "concentric",
                parent_port="shaft", offset_m=signed,
            )
            if on_motor.passed:
                pulley_offset_m = signed
                break
        if on_motor is None or not on_motor.passed:
            build.problems.append(
                "input pulley onto motor shaft: "
                f"{_why(on_motor)}"
            )
            return build

        fitted_belt = _fit_belt(
            session,
            label=label,
            motor=motor,
            input_pulley=input_pulley,
            output_pulley=output_pulley,
            small_teeth=small,
            large_teeth=large,
            pulley_offset_m=pulley_offset_m,
        )
        if fitted_belt.problem:
            build.problems.append(fitted_belt.problem)
            return build
        build.instances.append(fitted_belt.instance)
        build.belt = fitted_belt.path

    # Record the drive so size_actuators / simulate see the same graph.
    add_drive(
        session.assembly,
        Drive(
            joint=joint.rotating,
            motor=motor,
            transmission="direct" if achieved <= 1.0 else "belt",
            ratio=achieved,
            efficiency=1.0 if achieved <= 1.0 else BELT_EFFICIENCY,
        ),
    )
    return build


__all__ = [
    "AVAILABLE_PULLEY_TEETH",
    "BELT_EFFICIENCY",
    "USABLE_FRACTION",
    "DriveBuild",
    "MountBuild",
    "add_motor_drive",
    "add_motor_mount",
    "choose_reduction",
    "size_drive",
    "usable_torque",
]
