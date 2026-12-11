"""Sample assemblies: a desk and a chair, built from catalogue parts.

These exist to prove the catalogue and the mate solver generalise past robot
parts. A desk is a frame of T-slot extrusion, printed gussets, a panel top, and
levelling feet; a chair adds a back. Both are made of exactly the same parts a
gantry is made of, joined by the same mates and checked by the same interface
rules — which is the point of a physical IDE.

Dimensions follow ordinary furniture practice: a 720 mm desk height and a 450 mm
seat height. Nothing here is load-analysed. A frame that resolves geometrically
is not a frame that holds a person, and no structural claim is made.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path

from .assembly import Assembly
from .catalogue import (
    LINEAR_GUIDES,
    NEMA_FRAMES,
    build,
    panel,
    tslot_extrusion,
)
from .printed import build_printed, corner_gusset, foot_pad
from .solids import Transform

HALF_PI = math.pi / 2

#: Outside dimension of the 2020 profile the samples are built from.
PROFILE_SIZE_M = 0.020

#: Common furniture heights, in metres.
DESK_HEIGHT_M = 0.720
SEAT_HEIGHT_M = 0.450


def _leg(
    assembly: Assembly, name: str, length_m: float, position: tuple[float, float, float]
) -> None:
    """Add a vertical extrusion leg anchored in world coordinates."""

    assembly.add(
        name,
        tslot_extrusion(length_m, part_id=f"extrusion_2020_{int(round(length_m * 1000))}mm"),
        world_transform=Transform(position_m=position),
    )


def desk(
    width_m: float = 1.200,
    depth_m: float = 0.600,
    height_m: float = DESK_HEIGHT_M,
) -> Assembly:
    """A four-leg T-slot desk with a panel top and printed feet."""

    top_thickness = 0.018
    foot_height = 0.018
    leg_length = height_m - top_thickness - foot_height
    inset = 0.060
    half_w = width_m / 2 - inset
    half_d = depth_m / 2 - inset

    assembly = Assembly(
        id="sample_desk",
        name=f"Desk {width_m * 1000:.0f} x {depth_m * 1000:.0f} x {height_m * 1000:.0f} mm",
        description=(
            "T-slot frame, plywood top, printed gussets and feet. Geometry only; not load-analysed."
        ),
    )

    corners = [
        ("front_left", -half_w, -half_d),
        ("front_right", half_w, -half_d),
        ("back_left", -half_w, half_d),
        ("back_right", half_w, half_d),
    ]
    for name, x, y in corners:
        _leg(
            assembly,
            f"leg_{name}",
            leg_length,
            (x, y, foot_height + leg_length / 2),
        )
        assembly.add(f"foot_{name}", foot_pad().part)
        assembly.mate(f"foot_{name}", "top", f"leg_{name}", "end_a", roll_rad=0.0)

    # Perimeter rails tie the legs together just under the top.
    rail_z = foot_height + leg_length - 0.050
    clear = PROFILE_SIZE_M  # rails stop at the leg faces, not their centres
    for name, length, position, rotation in [
        ("rail_front", 2 * half_w - clear, (0.0, -half_d, rail_z), (0.0, HALF_PI, 0.0)),
        ("rail_back", 2 * half_w - clear, (0.0, half_d, rail_z), (0.0, HALF_PI, 0.0)),
        ("rail_left", 2 * half_d - clear, (-half_w, 0.0, rail_z), (HALF_PI, 0.0, 0.0)),
        ("rail_right", 2 * half_d - clear, (half_w, 0.0, rail_z), (HALF_PI, 0.0, 0.0)),
    ]:
        assembly.add(
            name,
            tslot_extrusion(length, part_id=f"extrusion_2020_{int(round(length * 1000))}mm"),
            world_transform=Transform(position_m=position, rotation_euler_xyz_rad=rotation),
        )

    # Printed gussets at each leg-to-rail joint. The slide is derived from
    # where the rail actually is, not a tuned constant: every slot port's
    # local +X runs along the extrusion toward the part's +Z on all four
    # faces, so one expression works for every corner.
    gusset_part = corner_gusset().part
    gusset_arm = gusset_part.port("face_a").transform.position_m[0]
    gusset_leg = gusset_part.parameters["leg_m"]
    leg_centre_z = foot_height + leg_length / 2
    # Tuck the gusset under the rail rather than through it.
    gusset_top_z = rail_z - PROFILE_SIZE_M / 2
    gusset_slide = (gusset_top_z - gusset_leg) - leg_centre_z + gusset_arm
    for index, (name, _, _) in enumerate(corners):
        assembly.add(f"gusset_{name}", corner_gusset().part)
        assembly.mate(
            f"gusset_{name}",
            "face_a",
            f"leg_{name}",
            "slot_xp" if index % 2 == 0 else "slot_xn",
            offset_m=0.0,
            slide_m=(gusset_slide, 0.0),
        )

    assembly.add(
        "top",
        panel(width_m, depth_m, top_thickness, part_id="panel_desk_top"),
        world_transform=Transform(position_m=(0.0, 0.0, height_m - top_thickness / 2)),
    )

    # Fasteners: two per gusset leg.
    for name, _, _ in corners:
        for index in range(2):
            assembly.add(
                f"screw_{name}_{index}", build("socket_head_screw", size="M5", length_m=0.012)
            )
            assembly.mate(
                f"screw_{name}_{index}",
                "thread",
                f"gusset_{name}",
                "face_b",
                slide_m=(0.0, 0.008 * (1 if index else -1)),
            )
    return assembly


def chair(
    width_m: float = 0.420,
    depth_m: float = 0.420,
    seat_height_m: float = SEAT_HEIGHT_M,
    back_height_m: float = 0.400,
) -> Assembly:
    """A four-leg T-slot chair with a seat panel and a back rest."""

    seat_thickness = 0.015
    foot_height = 0.018
    leg_length = seat_height_m - seat_thickness - foot_height
    inset = 0.045
    half_w = width_m / 2 - inset
    half_d = depth_m / 2 - inset

    assembly = Assembly(
        id="sample_chair",
        name=f"Chair {width_m * 1000:.0f} x {depth_m * 1000:.0f}, seat "
        f"{seat_height_m * 1000:.0f} mm",
        description=(
            "T-slot frame, plywood seat and back, printed feet. Geometry only; "
            "not load-analysed and not rated to carry a person."
        ),
    )

    corners = [
        ("front_left", -half_w, -half_d),
        ("front_right", half_w, -half_d),
        ("back_left", -half_w, half_d),
        ("back_right", half_w, half_d),
    ]
    for name, x, y in corners:
        # The rear legs continue upward to carry the back rest.
        length = leg_length + back_height_m if name.startswith("back") else leg_length
        _leg(assembly, f"leg_{name}", length, (x, y, foot_height + length / 2))
        assembly.add(f"foot_{name}", foot_pad(diameter_m=0.030).part)
        assembly.mate(f"foot_{name}", "top", f"leg_{name}", "end_a")

    rail_z = foot_height + leg_length - 0.040
    clear = PROFILE_SIZE_M
    for name, length, position, rotation in [
        ("rail_front", 2 * half_w - clear, (0.0, -half_d, rail_z), (0.0, HALF_PI, 0.0)),
        ("rail_back", 2 * half_w - clear, (0.0, half_d, rail_z), (0.0, HALF_PI, 0.0)),
        ("rail_left", 2 * half_d - clear, (-half_w, 0.0, rail_z), (HALF_PI, 0.0, 0.0)),
        ("rail_right", 2 * half_d - clear, (half_w, 0.0, rail_z), (HALF_PI, 0.0, 0.0)),
    ]:
        assembly.add(
            name,
            tslot_extrusion(length, part_id=f"extrusion_2020_{int(round(length * 1000))}mm"),
            world_transform=Transform(position_m=position, rotation_euler_xyz_rad=rotation),
        )

    # Seat and back fit *between* the legs. Without boolean geometry a panel
    # cannot be notched around a leg, so it is sized to clear them instead.
    seat_w = 2 * half_w - PROFILE_SIZE_M
    seat_d = 2 * half_d - PROFILE_SIZE_M
    assembly.add(
        "seat",
        panel(seat_w, seat_d, seat_thickness, part_id="panel_chair_seat"),
        world_transform=Transform(position_m=(0.0, 0.0, seat_height_m - seat_thickness / 2)),
    )
    back_thickness = 0.012
    assembly.add(
        "back",
        panel(
            seat_w,
            back_height_m * 0.55,
            back_thickness,
            part_id="panel_chair_back",
        ),
        world_transform=Transform(
            position_m=(
                0.0,
                # Against the front face of the rear legs, not through them.
                half_d - PROFILE_SIZE_M / 2 - back_thickness / 2,
                # Top of the back panel meets the top of the rear legs.
                foot_height + leg_length + back_height_m * 0.725,
            ),
            rotation_euler_xyz_rad=(HALF_PI, 0.0, 0.0),
        ),
    )

    for name, _, _ in corners:
        assembly.add(f"screw_{name}", build("socket_head_screw", size="M5", length_m=0.010))
        assembly.mate(f"screw_{name}", "thread", f"leg_{name}", "end_b")
    return assembly


def bench_gantry() -> Assembly:
    """A small gantry frame, showing the same parts serving a machine."""

    span = 0.500
    height = 0.400
    assembly = Assembly(
        id="sample_gantry_frame",
        name="Gantry frame with linear rail and motor",
        description=(
            "The structural frame of the simulated block-move gantry, built "
            "from the same catalogue as the furniture."
        ),
    )
    # Each upright stands on a cross-foot rather than a single pad: two feet
    # in a line have no base width in Y, which the stability rule correctly
    # rejected before this was added.
    base_span = 0.260
    foot_height = 0.018
    for name, x in (("left", -span / 2), ("right", span / 2)):
        assembly.add(
            f"crossfoot_{name}",
            tslot_extrusion(base_span, part_id="extrusion_2020_260mm"),
            world_transform=Transform(
                position_m=(x, 0.0, foot_height + PROFILE_SIZE_M / 2),
                rotation_euler_xyz_rad=(HALF_PI, 0.0, 0.0),
            ),
        )
        assembly.add(
            f"upright_{name}",
            tslot_extrusion(height, part_id="extrusion_2020_400mm"),
            world_transform=Transform(
                position_m=(x, 0.0, foot_height + PROFILE_SIZE_M + height / 2)
            ),
        )
        for side, sign in (("front", -1), ("back", 1)):
            pad = f"foot_{name}_{side}"
            assembly.add(pad, foot_pad().part)
            assembly.mate(
                pad,
                "top",
                f"crossfoot_{name}",
                "slot_yn",
                slide_m=(sign * (base_span / 2 - 0.030), 0.0),
            )

    # The bridge sits *on top of* the uprights rather than through them.
    bridge_z = foot_height + PROFILE_SIZE_M + height + PROFILE_SIZE_M / 2
    assembly.add(
        "bridge",
        tslot_extrusion(span, part_id="extrusion_2020_500mm"),
        world_transform=Transform(
            position_m=(0.0, 0.0, bridge_z),
            rotation_euler_xyz_rad=(0.0, HALF_PI, 0.0),
        ),
    )
    # The rail sits on top of the bridge; the carriage rides on the rail.
    rail_height = LINEAR_GUIDES["MGN12"]["rail_h"]
    assembly.add(
        "rail",
        build("linear_rail", length_m=span * 0.86, series="MGN12"),
        world_transform=Transform(
            position_m=(0.0, 0.0, bridge_z + PROFILE_SIZE_M / 2 + rail_height / 2)
        ),
    )
    assembly.add("carriage", build("linear_carriage", series="MGN12"))
    assembly.mate("carriage", "top", "rail", "running", offset_m=0.0)

    # The motor stands clear of the upright it is bolted beside.
    motor_frame = NEMA_FRAMES["NEMA17"]["frame"]
    motor_x = span / 2 + PROFILE_SIZE_M / 2 + motor_frame / 2 + 0.014
    assembly.add(
        "motor",
        build("stepper_motor", frame="NEMA17"),
        world_transform=Transform(
            position_m=(motor_x, 0.0, bridge_z),
            # Shaft points outward (+X) so the pulley is not driven into the
            # bridge it is meant to sit beside.
            rotation_euler_xyz_rad=(0.0, HALF_PI, 0.0),
        ),
    )
    assembly.add("pulley", build("gt2_pulley", teeth=20, bore_m=0.005))
    assembly.mate("pulley", "bore", "motor", "shaft")

    # The motor hangs outboard of the right upright, so the base is extended
    # under it. Without this the centre of mass leaves the support polygon and
    # the stability rule rejects the design.
    outrigger_length = 0.150
    outrigger_x = span / 2 + PROFILE_SIZE_M / 2 + outrigger_length / 2 + 0.002
    assembly.add(
        "outrigger",
        tslot_extrusion(outrigger_length, part_id="extrusion_2020_150mm"),
        world_transform=Transform(
            position_m=(outrigger_x, 0.0, foot_height + PROFILE_SIZE_M / 2),
            rotation_euler_xyz_rad=(0.0, HALF_PI, 0.0),
        ),
    )
    assembly.add("foot_outrigger", foot_pad().part)
    assembly.mate(
        "foot_outrigger",
        "top",
        "outrigger",
        "slot_yn",
        slide_m=(outrigger_length / 2 - 0.028, 0.0),
    )
    return assembly


#: Signed offset along the carriage's mounting axis that puts the ball nut's
#: bore on the screw centreline. Negative because the saddle face stands the
#: nut proud of the carriage rather than hanging it below. Held honest by the
#: interference requirement on the sample.
NUT_SADDLE_OFFSET_M = -0.017


def linear_axis(
    travel_m: float = 0.30,
    rail_series: str = "MGN15",
    *,
    wired: bool = True,
    parametric: bool = True,
) -> Assembly:
    """A driven linear axis: the smallest thing that is actually a machine.

    Deliberately exercises every layer at once — a real prismatic joint, an
    electrical harness, and driven dimensions — so there is one design in the
    repository where motion, power and parameters can all be checked rather
    than described.
    """

    from . import electrical as _electrical
    from . import parameters as _parameters
    from .requirements import Requirement, set_requirements

    rail_length = travel_m + 0.14
    beam_length = rail_length + 0.06
    assembly = Assembly(
        id="sample_linear_axis",
        name=f"Linear axis, {travel_m * 1000:.0f} mm travel",
        description=(
            "Extrusion beam, profiled rail and carriage on a prismatic joint, "
            "ball screw driven by a NEMA 17 through a flexible coupling, "
            "wired to a driver and a supply."
        ),
        # An axis bolts to a bench; it is not furniture and does not stand.
        free_standing=False,
    )

    beam = build("tslot_extrusion", length_m=beam_length, profile="2020")
    beam.parameters["builder"] = "tslot_extrusion"
    assembly.add(
        "beam",
        beam,
        world_transform=Transform(
            position_m=(0.0, 0.0, 0.010), rotation_euler_xyz_rad=(0.0, math.pi / 2, 0.0)
        ),
    )

    # The beam's top face is at z = 0.020; the rail sits on it, and the screw
    # runs alongside rather than through it. These numbers are not guesses —
    # the interference and motion-clearance requirements below fail if they
    # are wrong, which is how they were arrived at.
    rail_z = 0.020 + 0.005
    screw_y = -0.055
    screw_z = 0.026

    rail = build("linear_rail", length_m=rail_length, series=rail_series)
    rail.parameters["builder"] = "linear_rail"
    assembly.add("rail", rail, world_transform=Transform(position_m=(0.0, 0.0, rail_z)))

    assembly.add("carriage", build("linear_carriage", series=rail_series))
    # The one moving joint: the carriage travels the length of the rail.
    assembly.mate(
        "carriage",
        "top",
        "rail",
        "running",
        joint="prismatic",
        joint_axis="x",
        limits=(-travel_m / 2.0, travel_m / 2.0),
        pose=-travel_m / 2.0,
    )

    # The ball nut hangs off the carriage, so it follows the joint: moving the
    # axis moves the nut with it, which is what a driven axis does.
    assembly.add("nut", build("ball_screw_nut", designation="SFU1204"))
    assembly.mate(
        "nut",
        "saddle",
        "carriage",
        "top",
        slide_m=(0.0, -screw_y),
        offset_m=NUT_SADDLE_OFFSET_M,
    )

    assembly.add(
        "motor",
        build("stepper_motor", frame="NEMA17"),
        world_transform=Transform(
            position_m=(-(rail_length / 2 + 0.075), screw_y, screw_z),
            rotation_euler_xyz_rad=(0.0, math.pi / 2, 0.0),
        ),
    )
    assembly.add(
        "coupling",
        build("flexible_coupling", bore_a_m=0.005, bore_b_m=0.012),
        world_transform=Transform(
            position_m=(-(rail_length / 2 - 0.002), screw_y, screw_z),
            rotation_euler_xyz_rad=(0.0, math.pi / 2, 0.0),
        ),
    )
    screw = build("ball_screw", length_m=rail_length - 0.02, designation="SFU1204")
    screw.parameters["builder"] = "ball_screw"
    assembly.add(
        "screw",
        screw,
        world_transform=Transform(
            position_m=(0.0, screw_y, screw_z),
            rotation_euler_xyz_rad=(0.0, math.pi / 2, 0.0),
        ),
    )
    # The nut runs on the screw while bolted to the carriage: a closed loop
    # the mate tree cannot hold, so the contact is declared instead.
    assembly.allow_contact("nut", "screw")
    # A coupling grips the shafts it joins; that is its function.
    assembly.allow_contact("coupling", "screw")
    assembly.allow_contact("coupling", "motor")

    assembly.add(
        "endstop",
        build("limit_switch"),
        world_transform=Transform(position_m=(-(rail_length / 2 - 0.012), 0.022, 0.023)),
    )

    if wired:
        assembly.add(
            "psu",
            build("power_supply", voltage_v=24.0, watts=350.0),
            world_transform=Transform(position_m=(-0.020, 0.185, 0.016)),
        )
        assembly.add(
            "driver",
            build("stepper_driver", current_a=2.0),
            world_transform=Transform(position_m=(0.0, 0.100, 0.002)),
        )
        assembly.add(
            "controller",
            build("controller_board", board="raspberry_pi_b"),
            world_transform=Transform(position_m=(0.135, 0.100, 0.002)),
        )
        _electrical.connect(
            assembly,
            "dc24",
            ["psu.dc_out", "driver.power"],
            kind="power",
            nominal_voltage_v=24.0,
        )
        _electrical.connect(
            assembly,
            "dc5",
            ["psu.dc_out", "controller.power"],
            kind="power",
            nominal_voltage_v=5.0,
        )
        _electrical.connect(
            assembly,
            "phases",
            ["driver.motor", "motor.leads"],
            kind="power",
        )
        _electrical.connect(
            assembly,
            "step_dir",
            ["controller.gpio", "driver.step_dir"],
            kind="signal",
        )

    if parametric:
        _parameters.set_parameters(
            assembly,
            [
                _parameters.Parameter(
                    name="travel",
                    value=travel_m,
                    minimum=0.05,
                    maximum=1.2,
                    note="carriage stroke",
                ),
                _parameters.Parameter(name="rail_length", expression="travel + 0.14"),
                _parameters.Parameter(name="beam_length", expression="rail_length + 0.06"),
                _parameters.Parameter(name="screw_length", expression="rail_length - 0.02"),
            ],
        )
        _parameters.set_bindings(
            assembly,
            [
                _parameters.Binding(
                    instance_id="beam",
                    target="parameter:length_m",
                    expression="beam_length",
                ),
                _parameters.Binding(
                    instance_id="rail",
                    target="parameter:length_m",
                    expression="rail_length",
                ),
                _parameters.Binding(
                    instance_id="screw",
                    target="parameter:length_m",
                    expression="screw_length",
                ),
            ],
        )

    from .robotics import Drive, set_drives

    set_drives(
        assembly,
        [
            Drive(
                joint="carriage",
                motor="motor",
                transmission="ball_screw",
                lead_m=0.004,
                efficiency=0.90,
                coulomb_friction=8.0,
                viscous_friction=15.0,
                acceleration=4.0,
                duty_cycle=0.6,
                speed_derating=0.45,
            )
        ],
    )

    set_requirements(
        assembly,
        [
            Requirement(
                id="travel",
                kind="joint_travel_min",
                value=travel_m * 0.98,
                subject="carriage",
                note="the axis must actually stroke",
            ),
            Requirement(
                id="carriage-reach",
                kind="reach_span_min_m",
                value=travel_m * 0.98,
                subject="carriage",
            ),
            Requirement(
                id="no-fouling",
                kind="motion_clearance",
                note="nothing may collide anywhere in the travel",
            ),
            Requirement(id="static-clearance", kind="no_interference"),
            Requirement(id="mass", kind="mass_max_kg", value=6.0),
            Requirement(
                id="power",
                kind="power_budget",
                value=0.8,
                note="leave 20% supply headroom",
            ),
            Requirement(id="wiring", kind="every_actuator_driven"),
        ],
    )
    return assembly


def robot_arm(
    upper_arm_m: float = 0.220,
    forearm_m: float = 0.180,
    column_m: float = 0.250,
) -> Assembly:
    """A three-axis arm: yaw at the base, pitch at shoulder and elbow.

    The point of this sample is that it is a *serial chain*. A gantry is three
    independent axes and forgives a weak solver; an arm couples every joint to
    every coordinate, which is what inverse kinematics is actually for and what
    a grid search cannot do.

    Revolute mates turn about the shared port normal, so the geometry follows
    from which faces are joined: end-to-end gives yaw about the column, and
    side-to-side gives pitch about a horizontal axis.
    """

    from .requirements import Requirement, set_requirements
    from .robotics import Drive, set_drives

    assembly = Assembly(
        id="sample_robot_arm",
        name=f"Robot arm, {(upper_arm_m + forearm_m) * 1000:.0f} mm reach",
        description=(
            "Three-axis arm in T-slot: base yaw, shoulder pitch, elbow pitch, "
            "with a vacuum cup as the tool. Bolts to a bench."
        ),
        # A 400 mm reach on a 30 mm column tips over, and no base plate small
        # enough to be part of the arm changes that. Real arms of this
        # proportion are bolted down, so that is what this one claims.
        free_standing=False,
    )

    assembly.add(
        "column",
        build("tslot_extrusion", length_m=column_m, profile="3030"),
        world_transform=Transform(position_m=(0.0, 0.0, column_m / 2)),
    )

    # Base yaw: end to end, so the axis is the column's own centreline.
    assembly.add("turret", build("tslot_extrusion", length_m=0.090, profile="3030"))
    assembly.mate(
        "turret",
        "end_a",
        "column",
        "end_b",
        joint="revolute",
        limits=(-2.6, 2.6),
    )

    # Shoulder pitch: side to side, so the axis is horizontal and the arm
    # swings in a vertical plane.
    assembly.add("upper_arm", build("tslot_extrusion", length_m=upper_arm_m))
    assembly.mate(
        "upper_arm",
        "slot_yn",
        "turret",
        "slot_yp",
        slide_m=(0.030, 0.0),
        offset_m=0.0,
        joint="revolute",
        limits=(-1.4, 1.4),
        pose=0.6,
    )

    assembly.add("forearm", build("tslot_extrusion", length_m=forearm_m))
    assembly.mate(
        "forearm",
        "slot_yn",
        "upper_arm",
        "slot_yp",
        slide_m=(upper_arm_m / 2 - 0.020, 0.0),
        joint="revolute",
        limits=(-2.4, 2.4),
        pose=-1.1,
    )

    # End effector is a small fabricated plate (export STEP/STL), not an
    # envelope-only vacuum cup without a grounded SKU.
    assembly.add(
        "tool",
        build(
            "panel",
            width_m=0.040,
            depth_m=0.040,
            thickness_m=0.004,
            material="6061-T6 aluminium",
            part_id="tool_plate",
        ),
    )
    assembly.mate("tool", "bottom", "forearm", "end_b")

    # All three motors sit on the column and drive through reductions. A
    # NEMA 17 is 42 mm square and the turret is 90 mm long, so hanging the
    # shoulder motor off the joint it drives does not fit — the interference
    # check found that immediately. Base-mounting is also what a real arm does,
    # because a motor carried at the elbow is inertia the shoulder has to lift.
    # A NEMA bolt pattern does not go into a T-slot — the interface checker
    # says so — so each motor sits on a printed mount plate that does.
    for name, face, frame, slide in (
        ("motor_base", "slot_xn", "NEMA23", -0.100),
        ("motor_shoulder", "slot_yp", "NEMA17", -0.020),
        ("motor_elbow", "slot_yn", "NEMA17", 0.000),
    ):
        plate = f"mount_{name.split('_', 1)[1]}"
        assembly.add(plate, build_printed("motor_mount_plate", frame=frame).part)
        assembly.mate(plate, "back", "column", face, slide_m=(slide, 0.0))
        assembly.add(name, build("stepper_motor", frame=frame))
        # Stand the motor off the plate so its shaft and boss clear rather
        # than passing through the plate into the column behind it.
        assembly.mate(name, "mount", plate, "motor_face", offset_m=0.030)

    set_drives(
        assembly,
        [
            # Belt-and-gear reductions from base-mounted motors, with the
            # friction, acceleration and derating a real drive has. Leaving
            # those at zero sizes a machine that never starts or stops.
            Drive(
                joint="turret",
                motor="motor_base",
                transmission="direct",
                ratio=20.0,
                efficiency=0.7,
                coulomb_friction=0.30,
                viscous_friction=0.05,
                acceleration=6.0,
                duty_cycle=0.4,
                speed_derating=0.5,
            ),
            Drive(
                joint="upper_arm",
                motor="motor_shoulder",
                transmission="direct",
                ratio=50.0,
                efficiency=0.65,
                coulomb_friction=0.40,
                viscous_friction=0.08,
                acceleration=8.0,
                duty_cycle=0.4,
                speed_derating=0.5,
            ),
            Drive(
                joint="forearm",
                motor="motor_elbow",
                transmission="direct",
                ratio=50.0,
                efficiency=0.65,
                coulomb_friction=0.25,
                viscous_friction=0.05,
                acceleration=10.0,
                duty_cycle=0.4,
                speed_derating=0.5,
            ),
        ],
    )

    set_requirements(
        assembly,
        [
            Requirement(id="static-clearance", kind="no_interference"),
            Requirement(
                id="shoulder-torque",
                kind="actuator_margin_min",
                value=1.5,
                subject="upper_arm",
                note="the shoulder carries the whole arm at full extension",
            ),
            Requirement(id="mass", kind="mass_max_kg", value=8.0),
        ],
    )
    return assembly


def four_bar(
    ground_m: float = 0.120,
    crank_m: float = 0.040,
    coupler_m: float = 0.100,
    rocker_m: float = 0.080,
    *,
    crank_pose_rad: float = 0.35,
    thickness_m: float = 0.008,
) -> Assembly:
    """A planar four-bar: spanning tree plus one closure revolute.

    Ground, crank, coupler, and rocker are ``linkage_bar`` parts. Three tree
    revolutes place the chain; the rocker-to-ground attachment is
    ``role="closure"`` and must be closed by ``solve_closures``. Lengths are
    Grashof-crank-rocker by default (shortest link can fully rotate).
    """

    from .catalogue import linkage_bar

    assembly = Assembly(
        id="sample_four_bar",
        name=(
            f"Four-bar {ground_m * 1000:.0f}/{crank_m * 1000:.0f}/"
            f"{coupler_m * 1000:.0f}/{rocker_m * 1000:.0f} mm"
        ),
        description=(
            "Planar four-bar linkage. Mate graph is a spanning tree; the "
            "ground–rocker joint is a closure mate solved by loop_closure. "
            "Bolts to a frame through the ground link."
        ),
        # A linkage is a mechanism, not a structure: it is carried by whatever
        # it drives. Lying on a floor its centre of mass sits outside the
        # footprint of four thin bars, and the tipping rule is right to say so.
        free_standing=False,
    )
    assembly.add(
        "ground",
        linkage_bar(ground_m, part_id=f"ground_{int(ground_m * 1000)}"),
        world_transform=Transform(),
    )
    assembly.add("crank", linkage_bar(crank_m, part_id=f"crank_{int(crank_m * 1000)}"))
    assembly.add("coupler", linkage_bar(coupler_m, part_id=f"coupler_{int(coupler_m * 1000)}"))
    assembly.add("rocker", linkage_bar(rocker_m, part_id=f"rocker_{int(rocker_m * 1000)}"))

    # Links stack along the pivot axis rather than sharing a plane. Four
    # coplanar bars pinned at common pivots are the same solid twice over, and
    # the interference rule says so — correctly, it is not a modelling
    # artefact. A real four-bar stacks them, so ground and coupler run in one
    # pair of planes and crank and rocker in another.
    stack = thickness_m
    assembly.mate(
        "crank",
        "pivot_a",
        "ground",
        "pivot_a",
        joint="revolute",
        limits=(-math.pi, math.pi),
        pose=crank_pose_rad,
        offset_m=stack,
    )
    assembly.mate(
        "coupler",
        "pivot_a",
        "crank",
        "pivot_b",
        joint="revolute",
        limits=(-math.pi, math.pi),
        pose=0.4,
        offset_m=-stack,
    )
    assembly.mate(
        "rocker",
        "pivot_a",
        "coupler",
        "pivot_b",
        joint="revolute",
        limits=(-math.pi, math.pi),
        pose=-0.6,
        offset_m=-stack,
    )
    assembly.mate(
        "rocker",
        "pivot_b",
        "ground",
        "pivot_b",
        joint="revolute",
        limits=(-math.pi, math.pi),
        role="closure",
        offset_m=stack,
    )
    return assembly


def four_bar_inconsistent() -> Assembly:
    """Known-failure fixture: links cannot span the ground pivot distance."""

    return four_bar(
        ground_m=0.200,
        crank_m=0.040,
        coupler_m=0.080,
        rocker_m=0.030,
        crank_pose_rad=0.0,
    )


def indoor_hover_quadcopter() -> Assembly:
    """The saved four-rotor hover simulation reference."""
    from .document import load_document

    path = Path(__file__).with_name("static") / "library" / "indoor_hover_quadcopter_reference.json"
    return load_document(path).assembly


def compact_hover_wiring_draft() -> Assembly:
    """A compact hover reference with provisional motor cable paths."""
    from .document import load_document

    path = Path(__file__).with_name("static") / "library" / "compact_hover_wiring_draft.json"
    return load_document(path).assembly


def compact_quadcopter_canopy() -> Assembly:
    """Compact quadcopter with a modeled center-stack cover and draft lead geometry."""
    from .document import load_document

    path = Path(__file__).with_name("static") / "library" / "compact_quadcopter_canopy_and_harness.json"
    return load_document(path).assembly


SAMPLES: dict[str, Callable[[], Assembly]] = {
    "compact-quadcopter-canopy": compact_quadcopter_canopy,
    "compact-hover-wiring-draft": compact_hover_wiring_draft,
    "indoor-hover-quadcopter": indoor_hover_quadcopter,
    "desk": desk,
    "chair": chair,
    "gantry-frame": bench_gantry,
    "linear-axis": linear_axis,
    "robot-arm": robot_arm,
    "four-bar": four_bar,
}


def build_sample(name: str) -> Assembly:
    if name not in SAMPLES:
        raise ValueError(f"unknown sample {name!r}; expected {sorted(SAMPLES)}")
    return SAMPLES[name]()


__all__ = [
    "DESK_HEIGHT_M",
    "SAMPLES",
    "SEAT_HEIGHT_M",
    "bench_gantry",
    "build_sample",
    "chair",
    "desk",
    "four_bar",
    "four_bar_inconsistent",
    "linear_axis",
    "robot_arm",
]
