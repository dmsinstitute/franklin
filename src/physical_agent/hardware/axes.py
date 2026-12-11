"""Linear axis as one library compound.

Hand-building a rail + carriage + screw + motor stack has been done twice in
samples and shopping-list fixtures. Agents should not rediscover the mate
order. ``add_linear_axis`` places a screw-driven axis and reports BOM
completeness so a "finished" axis cannot quietly carry missing lines.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .sourcing import BomCompleteness, bom_completeness


class AxisBuild(BaseModel):
    """What ``add_linear_axis`` placed, and whether its BOM is honest."""

    model_config = ConfigDict(extra="forbid")

    name: str
    travel_m: float
    beam: str = ""
    rail: str = ""
    carriage: str = ""
    screw: str = ""
    nut: str = ""
    motor: str = ""
    coupling: str = ""
    instances: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    bom_complete: bool = False
    bom_summary: str = ""
    missing_part_ids: list[str] = Field(default_factory=list)

    @property
    def built(self) -> bool:
        return not self.problems and self.bom_complete

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["built"] = self.built
        return payload


def _stamp_standard(session: Any, instance_id: str, *, designation: str, order_as: str) -> None:
    """Mark a catalogue instance as orderable by published designation.

    Catalogue builders for ball screws historically omitted ``procurement``,
    which made every screw-driven sample BOM report those lines as missing
    even though SFU1204 fully specifies the part.
    """

    instance = session.assembly.instance(instance_id)
    instance.part.parameters["procurement"] = "standard"
    instance.part.parameters["designation"] = designation
    instance.part.parameters["order_as"] = order_as


@gated("axes.add_linear_axis")
def add_linear_axis(
    session: Any,
    *,
    travel_m: float = 0.30,
    rail_series: str = "MGN12",
    name: str = "axis",
    wired: bool = False,
) -> AxisBuild:
    """Add a screw-driven linear axis into an edit session.

    Default is unwired: driver/PSU stay product-select and would make the BOM
    incomplete. Pass ``wired=True`` only when you accept missing electrical
    lines or have grounded them.
    """

    from .robotics import Drive, add_drive

    build = AxisBuild(name=name, travel_m=travel_m)
    if travel_m <= 0.05 or travel_m > 0.60:
        build.problems.append(
            f"travel_m={travel_m} out of supported range (0.05, 0.60]"
        )
        return build

    rail_length = travel_m + 0.14
    beam_length = rail_length + 0.06
    rail_z = 0.020 + 0.005
    screw_y = -0.055
    screw_z = 0.026
    half = rail_length / 2.0
    # Same offset the linear-axis sample uses so the nut clears the carriage.
    nut_saddle_offset_m = -0.017

    try:
        beam = session.add(
            "tslot_extrusion",
            {"profile": "2020", "length_m": beam_length},
            instance_id=f"{name}_beam",
            position_m=(0.0, 0.0, 0.010),
            rotation_deg=(0.0, 90.0, 0.0),
        )
        build.beam = beam
        build.instances.append(beam)

        rail = session.add(
            "linear_rail",
            {"series": rail_series, "length_m": rail_length},
            instance_id=f"{name}_rail",
            position_m=(0.0, 0.0, rail_z),
        )
        build.rail = rail
        build.instances.append(rail)
        _stamp_standard(
            session,
            rail,
            designation=rail_series,
            order_as=f"{rail_series} profiled rail, {rail_length * 1000:.0f} mm",
        )

        carriage = session.add(
            "linear_carriage",
            {"series": rail_series},
            instance_id=f"{name}_carriage",
        )
        build.carriage = carriage
        build.instances.append(carriage)
        _stamp_standard(
            session,
            carriage,
            designation=f"{rail_series}H",
            order_as=f"{rail_series}H long-body carriage",
        )
        session.mate(
            carriage, "top", rail, "running",
            joint="prismatic",
            joint_axis="x",
            limits=(-travel_m / 2.0, travel_m / 2.0),
        )
        # Set pose after mate via assembly joint state if supported.
        for mate in session.assembly.mates:
            if mate.child == carriage:
                mate.pose = -travel_m / 2.0

        screw = session.add(
            "ball_screw",
            {"length_m": rail_length - 0.02, "designation": "SFU1204"},
            instance_id=f"{name}_screw",
            position_m=(0.0, screw_y, screw_z),
            rotation_deg=(0.0, 90.0, 0.0),
        )
        build.screw = screw
        build.instances.append(screw)
        _stamp_standard(
            session,
            screw,
            designation="SFU1204",
            order_as=(
                f"SFU1204 rolled ball screw, 12 mm x 4 mm lead, "
                f"{(rail_length - 0.02) * 1000:.0f} mm"
            ),
        )

        nut = session.add(
            "ball_screw_nut",
            {"designation": "SFU1204"},
            instance_id=f"{name}_nut",
        )
        build.nut = nut
        build.instances.append(nut)
        _stamp_standard(
            session,
            nut,
            designation="SFU1204",
            order_as="SFU1204 single ball nut, 42 mm flange",
        )
        session.mate(
            nut, "saddle", carriage, "top",
            slide_m=(0.0, -screw_y),
            offset_m=nut_saddle_offset_m,
        )
        session.assembly.allow_contact(nut, screw)

        motor = session.add(
            "stepper_motor",
            {"frame": "NEMA17"},
            instance_id=f"{name}_motor",
            position_m=(-(half + 0.075), screw_y, screw_z),
            rotation_deg=(0.0, 90.0, 0.0),
        )
        build.motor = motor
        build.instances.append(motor)

        coupling = session.add(
            "flexible_coupling",
            {"bore_a_m": 0.005, "bore_b_m": 0.012},
            instance_id=f"{name}_coupling",
            position_m=(-(half - 0.002), screw_y, screw_z),
            rotation_deg=(0.0, 90.0, 0.0),
        )
        build.coupling = coupling
        build.instances.append(coupling)

        # Mate the drive train: coupling onto the screw end, motor onto the
        # coupling. Free-float poses above are only a starting guess; concentric
        # mates are what make this a mechanism rather than three parked parts.
        from .drivetrain import MOTOR_COUPLING_STANDOFF_M
        from .mating import mate_semantic

        screw_length = rail_length - 0.02
        # Park the coupling at a screw end — offset 0 would bury it mid-shaft.
        end_offsets = (
            screw_length / 2.0 - 0.012,
            -(screw_length / 2.0 - 0.012),
            screw_length / 2.0,
            -(screw_length / 2.0),
        )
        joined = None
        for signed in end_offsets:
            joined = mate_semantic(
                session,
                coupling,
                screw,
                "concentric",
                child_port="bore_b",
                parent_port="shaft",
                offset_m=signed,
            )
            if joined.passed:
                break
        if joined is None or not joined.passed:
            build.problems.append(
                "coupling onto screw: "
                + (joined.failure if joined and joined.failure else
                   "; ".join(c.detail for c in (joined.checks if joined else [])
                             if not c.passed) or "failed")
            )
            return build

        hung = None
        for signed in (
            MOTOR_COUPLING_STANDOFF_M,
            -MOTOR_COUPLING_STANDOFF_M,
            MOTOR_COUPLING_STANDOFF_M + 0.02,
            -(MOTOR_COUPLING_STANDOFF_M + 0.02),
        ):
            hung = mate_semantic(
                session,
                motor,
                coupling,
                "concentric",
                child_port="shaft",
                parent_port="bore_a",
                offset_m=signed,
            )
            if hung.passed:
                break
        if hung is None or not hung.passed:
            build.problems.append(
                "motor onto coupling: "
                + (hung.failure if hung and hung.failure else
                   "; ".join(c.detail for c in (hung.checks if hung else [])
                             if not c.passed) or "failed")
            )
            return build

        session.assembly.allow_contact(coupling, screw)
        session.assembly.allow_contact(coupling, motor)

        if wired:
            psu = session.add(
                "power_supply",
                {"voltage_v": 24.0, "watts": 350.0},
                instance_id=f"{name}_psu",
                position_m=(0.15, 0.12, 0.03),
            )
            driver = session.add(
                "stepper_driver",
                {"current_a": 2.0},
                instance_id=f"{name}_driver",
                position_m=(0.05, 0.12, 0.03),
            )
            build.instances.extend([psu, driver])

        add_drive(
            session.assembly,
            Drive(
                joint=carriage,
                motor=motor,
                transmission="ball_screw",
                lead_m=0.004,
                ratio=1.0,
                efficiency=0.9,
            ),
        )
        session.assembly.name = f"Linear axis, {travel_m * 1000:.0f} mm travel"
        session.assembly.free_standing = False
        session.assembly.solve()
        session._touch()

    except Exception as exc:  # noqa: BLE001 - surface as compound problems
        build.problems.append(str(exc))
        return build

    report: BomCompleteness = bom_completeness(session.assembly)
    build.bom_complete = report.complete
    build.bom_summary = report.summary()
    build.missing_part_ids = [
        line.part_id for line in report.lines if line.resolution == "missing"
    ]
    if not report.complete:
        build.problems.append(f"BOM incomplete: {report.summary()}")
    return build


__all__ = ["AxisBuild", "add_linear_axis"]
