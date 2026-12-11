"""Revolute joints as one operation, instead of a stack-up solved by hand.

A revolute joint is not a mate. It is a bearing pressed into a housing bore, a
shaft running in that bearing, and the axial arrangement that keeps the two
apart -- four or five parts whose dimensions all follow from one choice of
bearing. Building that by placing each piece and guessing offsets is how the
first arm attempted here ended up with six links, zero joints, and a checker
correctly refusing every near miss.

Everything here derives from the bearing designation. Its outside diameter is
the housing bore, because that is a press fit. Its bore is the shaft diameter,
because that is what runs in it. Its width sets the axial stack. Nothing is a
free parameter that someone has to get right, which is the point: the
dimensions were never the hard part, the *arrangement* was.

``add_revolute_joint`` returns the two things a caller needs and nothing else:
the instance that stays still, and the instance that turns. Whatever comes next
mates to the turning one. That makes an arm a chain of joints rather than a
pile of parts at computed coordinates.

Axis orientation is the caller's decision and matters more than it looks. A
joint whose axis is vertical carries no gravity torque at all -- correct
physics, and the reason a SCARA's motors size on inertia rather than weight. An
arm that lifts needs a horizontal axis somewhere, and only then does sizing a
motor mean anything.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .catalogue import BEARINGS, CatalogPart

#: Radial wall left around a bearing seat. Enough to press against without the
#: housing becoming the heaviest part of the arm.
HOUSING_WALL_M = 0.008

#: How far the shaft stands proud of the housing on the output side, for
#: whatever clamps to it. Enough to clear the housing and still leave shaft
#: under the hub -- a shaft that only just reaches the housing face has nothing
#: for the next link to grip.
SHAFT_PROUD_M = 0.026

#: How much shaft is left behind the bearing, for a circlip or a shoulder. The
#: shaft used to be symmetric about the bearing, which put 24 mm of steel out
#: the back of the housing and straight into whatever the housing was bolted
#: to. Nothing noticed while a mount could float in mid-air.
SHAFT_BACK_M = 0.004

#: How far the shaft's back end stops short of the back of the housing. Flush
#: with it means flush with whatever the housing is bolted to, and a turning
#: shaft resting on the column it is mounted to is a brake, not a joint. The
#: simulator saw the contact even where the volume overlap was zero.
SHAFT_RECESS_M = 0.001

#: Air between the housing face and whatever turns next to it.
RUNNING_CLEARANCE_M = 0.0015


def _slide_candidates(requested: float) -> list[float]:
    """Positions along a slot to try for a housing, nearest the request first."""

    out = [requested]
    for step in (0.040, 0.080, 0.120):
        out.extend((requested + step, requested - step))
    return out


class JointBuild(BaseModel):
    """What a joint added to an assembly, and the two ends it presents."""

    model_config = ConfigDict(extra="forbid")

    name: str
    #: The part bolted to the structure. Does not move.
    fixed: str
    #: The part that turns. Everything downstream mates to this.
    rotating: str
    bearing: str
    designation: str
    axis: str = "z"
    limits: tuple[float, float] = (0.0, 0.0)
    #: Where along the run the housing actually landed, which is not always
    #: where it was asked for.
    slide_m: float = 0.0
    instances: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)

    @property
    def built(self) -> bool:
        return not self.problems


def bearing_housing(
    designation: str = "6001-2RS", *, part_id: str | None = None,
    mounting_holes: bool = True,
) -> CatalogPart:
    """A block with a seat bored for one bearing.

    The bore *is* the bearing's outside diameter. Sizing it by hand is how a
    link with a 12 mm bore ended up being asked to hold a 28 mm bearing.
    """

    if designation not in BEARINGS:
        raise ValueError(
            f"unknown bearing {designation!r}; expected {sorted(BEARINGS)}"
        )
    spec = BEARINGS[designation]
    outer = float(spec["outer"])
    width = float(spec["width"])
    across = outer + 2.0 * HOUSING_WALL_M
    # Deep enough to take the bearing with a shoulder behind it.
    thickness = width + 0.004

    holes: list[list[float]] = []
    if mounting_holes:
        pitch = across / 2.0 - 0.004
        holes = [
            [-pitch, -pitch, 0.0034], [pitch, -pitch, 0.0034],
            [pitch, pitch, 0.0034], [-pitch, pitch, 0.0034],
        ]

    from .partspec import PartSpec, build_spec

    row = PartSpec(
        id=part_id or f"housing_{designation.split('-')[0]}",
        name=f"Bearing housing for {designation}",
        designation=f"{designation} housing",
        standard=(
            f"bearing housing, {outer * 1000:.0f} mm seat, "
            f"{thickness * 1000:.0f} mm thick"
        ),
        archetype="bored_plate",
        category="structure",
        material="6061-T6 aluminium",
        procurement="fabricate",
        dimensions={
            "width": across, "depth": across, "thickness": thickness,
            "corner": across * 0.12, "bore": outer,
            "holes": holes, "hole_diameter": 0.0034,
        },
    )
    return build_spec(row)


def _housing_thickness_m(designation: str) -> float:
    """Depth of the housing block, which is the bearing plus its shoulder."""

    return float(BEARINGS[designation]["width"]) + 0.004


def _shaft_span_m(designation: str, proud_m: float = SHAFT_PROUD_M) -> float:
    """Length of a joint shaft: retained behind, proud of the housing ahead."""

    return _housing_thickness_m(designation) + proud_m + SHAFT_BACK_M


def shaft_seat_offset_m(
    designation: str, proud_m: float = SHAFT_PROUD_M
) -> float:
    """How far the shaft sits forward of the bearing centre.

    Mating the shaft concentric at zero centres it on the bearing, which for a
    shaft longer than the housing means it comes out the back. Seating it
    forward by this much puts its back end level with the back of the housing,
    which is the face that is bolted to something.
    """

    return (
        _shaft_span_m(designation, proud_m) / 2.0
        - _housing_thickness_m(designation) / 2.0
        + SHAFT_RECESS_M
    )


def joint_shaft(
    designation: str = "6001-2RS", *, length_m: float | None = None,
    part_id: str | None = None,
) -> CatalogPart:
    """A shaft that runs in one bearing. Diameter is the bearing's bore."""

    if designation not in BEARINGS:
        raise ValueError(
            f"unknown bearing {designation!r}; expected {sorted(BEARINGS)}"
        )
    spec = BEARINGS[designation]
    bore = float(spec["bore"])
    span = length_m or _shaft_span_m(designation)

    from .partspec import PartSpec, build_spec

    row = PartSpec(
        id=part_id or f"shaft_{designation.split('-')[0]}",
        name=f"Joint shaft, {bore * 1000:.0f} mm x {span * 1000:.0f} mm",
        designation=f"{bore * 1000:.0f}h6",
        standard=(
            f"ground shaft, {bore * 1000:.0f} mm h6, {span * 1000:.0f} mm"
        ),
        archetype="stepped_shaft",
        category="linear_motion",
        material="bearing steel",
        procurement="standard",
        order_as=(
            f"ground linear shaft, {bore * 1000:.0f} mm h6, "
            f"{span * 1000:.0f} mm"
        ),
        dimensions={"steps": [{"diameter": bore, "length": span}],
                    "chamfer": 0.0004},
    )
    return build_spec(row)


@gated("joints.add_revolute_joint")
def add_revolute_joint(
    session: Any,
    *,
    name: str,
    parent: str,
    parent_port: str | None = None,
    designation: str = "6001-2RS",
    limits: tuple[float, float] = (-3.0, 3.0),
    intent: str = "stack",
    housing_offset_m: float = 0.0,
    roll_deg: float = 0.0,
    shaft_proud_m: float = SHAFT_PROUD_M,
    slide_m: float = 0.0,
) -> JointBuild:
    """Add a working revolute joint to a session and report both its ends.

    The housing goes onto ``parent``; the bearing seats in the housing; the
    shaft runs in the bearing and carries the joint's degree of freedom. Each
    step is a checked semantic mate, so a joint that cannot be assembled says
    which step failed rather than leaving a heap behind.
    """

    from .mating import mate_semantic

    build = JointBuild(
        name=name, fixed="", rotating="", bearing="",
        designation=designation, limits=limits,
    )

    housing = session.add_imported(
        bearing_housing(designation, part_id=f"{name}_housing"),
        id_stem=f"{name}_housing",
    )
    build.fixed = housing
    build.instances.append(housing)

    # Slide along the run until the housing finds room, asked-for position
    # first. Two joints on one column both landed in the middle of it and the
    # second was refused by the first -- so building a two-axis machine meant
    # working out free offsets by hand, which is the arithmetic this module
    # exists to remove.
    seated = None
    for shift in _slide_candidates(slide_m):
        seated = mate_semantic(
            session, housing, parent, intent,
            parent_port=parent_port, offset_m=housing_offset_m,
            roll_deg=roll_deg, slide_m=(shift, 0.0),
        )
        if seated.passed:
            build.slide_m = shift
            break
    if seated is None or not seated.passed:
        build.problems.append(
            f"housing onto {parent}: "
            f"{seated.problems[0].code if seated.problems else seated.failure}"
        )
        return build

    bearing = session.add(f"spec:bearing_{designation.replace('-', '_').lower()}", {})
    build.bearing = bearing
    build.instances.append(bearing)
    pressed = mate_semantic(session, bearing, housing, "concentric")
    if not pressed.passed:
        build.problems.append(
            f"bearing into housing: "
            f"{pressed.problems[0].code if pressed.problems else pressed.failure}"
        )
        return build

    # A joint that will carry a coupling needs more shaft than one that only
    # carries a link: the link is 10 mm thick and a coupling is 25 mm long, and
    # both live on the proud end. The caller knows which it is building.
    shaft = session.add_imported(
        joint_shaft(
            designation,
            length_m=_shaft_span_m(designation, shaft_proud_m),
            part_id=f"{name}_shaft",
        ),
        id_stem=f"{name}_shaft",
    )
    build.rotating = shaft
    build.instances.append(shaft)
    # The degree of freedom lives here: the shaft turns in the bearing that the
    # housing holds. Everything downstream hangs off the shaft.
    #
    # Which way along the bearing axis is "out" depends on how the housing was
    # oriented by the mate that placed it, so both are tried and the geometry
    # decides: the wrong one drives the shaft back through the mounting face.
    seat = shaft_seat_offset_m(designation, shaft_proud_m)
    turning = None
    for signed in (seat, -seat):
        turning = mate_semantic(
            session, shaft, bearing, "concentric", offset_m=signed,
            joint="revolute", joint_axis="z", limits=limits,
        )
        if turning.passed:
            break
    if turning is None or not turning.passed:
        build.problems.append(
            f"shaft in bearing: "
            f"{turning.problems[0].code if turning and turning.problems else ''}"
        )
    return build


@gated("physical_agent.hardware.joints.attach_to_joint")
def attach_to_joint(
    session: Any,
    build: JointBuild,
    child: str,
    *,
    child_port: str = "pivot_a",
    extra_offset_m: float = 0.0,
) -> Any:
    """Mate something onto a joint's output shaft, clear of its housing.

    The offset is the whole reason this exists. A link mated straight onto the
    shaft lands at the shaft's centre -- which is *inside* the bearing and the
    housing -- so the check refuses it, correctly, and the caller is left
    guessing millimetres. The joint already knows its own stack height, so it
    can work out where the next part goes: past the housing face, past the
    running clearance, then half the child's own thickness.

    That is the difference between a joint abstraction and a naming
    convention.
    """

    from .mating import mate_semantic

    spec = BEARINGS[build.designation]
    housing_half = (float(spec["width"]) + 0.004) / 2.0

    instance = next(
        item for item in session.assembly.instances
        if item.instance_id == child
    )
    low, high = instance.part.mesh().bounds()
    # Thinnest axis is the child's thickness: a link is long and wide and thin,
    # and it is the thin direction that stacks along the shaft.
    child_half = min(high[i] - low[i] for i in range(3)) / 2.0

    offset = housing_half + RUNNING_CLEARANCE_M + child_half + extra_offset_m

    # Which way along the shaft is "outboard" depends on how the housing came
    # to be oriented, and that follows from the mate that placed it -- a
    # housing seated by ``flush`` can face opposite one seated by ``slide``.
    # The magnitude is known; only the sign is not, so try the other one rather
    # than make the caller discover it from an interference report. A failed
    # attempt reverts cleanly, so this costs nothing but a check.
    for signed in (offset, -offset):
        result = mate_semantic(
            session, child, build.rotating, "concentric",
            child_port=child_port, offset_m=signed,
        )
        if result.passed:
            return result
    return result


__all__ = [
    "HOUSING_WALL_M",
    "SHAFT_PROUD_M",
    "JointBuild",
    "RUNNING_CLEARANCE_M",
    "add_revolute_joint",
    "attach_to_joint",
    "bearing_housing",
    "joint_shaft",
]
