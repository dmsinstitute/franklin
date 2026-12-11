"""The seam between a drivetrain you can buy and an actuation program you can simulate.

Two representations of "what turns this joint" grew up separately.
``drivetrain`` places physical parts -- a motor, a pulley pair, a coupling --
and sizes them against measured gravity torque. ``actuation_program`` compiles
joint parameters for the simulator: reflected inertia, efficiency, effort
limits, series stiffness. Both are right, and neither knew the other existed.

Left alone that becomes the worst kind of defect: a design whose rendered,
purchasable drivetrain says one thing and whose simulated actuation says
another, with nothing comparing them. The disagreement would not surface until
somebody built the machine.

So this module makes the physical drivetrain the *evidence* for the program
rather than a parallel account of it. ``RotaryActuatorSpec`` already has the
hook -- ``source_instance`` points at a placed catalogue part, and
``capability_status`` records where its numbers came from. A drive that
actually mounted a NEMA23 emits an actuator citing that instance; a drive that
failed to mount emits nothing at all.

That last point is the fix this module exists for. ``DriveBuild`` reports
``output_nm`` and a "holds" verdict from arithmetic alone, so a drive whose
motor never attached still returned a torque figure. A number describing a
motor that is not there is worse than no number, and the honest translation of
it is ``capability_status="missing"`` -- or, better, refusing to emit a binding
and saying why.

**On the torque figures.** A stepper's holding torque is a standstill number at
rated current. It is not a continuous rating and it falls off with speed. So
``rated_torque_nm`` is the derated figure and ``peak_torque_nm`` is the raw
holding value -- never the other way round, which would let a design size
itself on a torque the motor cannot sustain.
"""

from __future__ import annotations

from ..harness_gate import gated

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .actuation_program import (
    ActuationProgramSpec,
    JointActuationSpec,
    RotaryActuatorSpec,
    TransmissionStageSpec,
)

#: Where a catalogue frame's holding torque comes from: a published figure for
#: the frame size, not a measurement of the specific motor and not a
#: manufacturer datasheet for a chosen part number.
CATALOGUE_EVIDENCE = "estimated"


class BindingReport(BaseModel):
    """What translated, and what refused to."""

    model_config = ConfigDict(extra="forbid")

    program: ActuationProgramSpec | None = None
    bound: list[str] = Field(default_factory=list)
    #: Drives that produced no binding, and the reason. These are the ones
    #: whose torque figures must not be believed.
    refused: list[dict[str, str]] = Field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.program is not None and not self.refused

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "bound": list(self.bound),
            "refused": list(self.refused),
            "complete": self.complete,
        }
        if self.program is not None:
            payload["program"] = self.program.model_dump(mode="json")
        return payload


def _slug(text: str) -> str:
    keep = [c if (c.isalnum() or c == "_") else "_" for c in text]
    slug = "".join(keep).strip("_") or "x"
    return slug if slug[0].isalpha() or slug[0] == "_" else f"d_{slug}"


def actuator_from_drive(drive: Any) -> RotaryActuatorSpec | None:
    """The effort source a drive represents, or nothing if it has none.

    Returns ``None`` rather than an actuator with invented numbers when the
    drive did not mount. ``DriveBuild`` will happily report ``output_nm`` for a
    motor that failed to attach; that figure is arithmetic, not evidence, and
    it stops here.
    """

    if not getattr(drive, "built", False):
        return None
    motor = getattr(drive, "motor", "") or ""
    holding = float(getattr(drive, "holding_nm", 0.0) or 0.0)
    if not motor or holding <= 0:
        return None

    from .drivetrain import USABLE_FRACTION

    return RotaryActuatorSpec(
        id=_slug(f"act_{drive.name}"),
        name=f"{drive.frame} stepper",
        source_instance=motor,
        # Derated first: the continuous figure is what a joint may be sized on.
        rated_torque_nm=holding * USABLE_FRACTION,
        peak_torque_nm=holding,
        capability_status=CATALOGUE_EVIDENCE,
        metadata={
            "frame": drive.frame,
            "derating": (
                f"rated is holding torque x {USABLE_FRACTION:.2f}; holding is a "
                "standstill figure at rated current, not a continuous rating"
            ),
        },
    )


def stages_from_drive(drive: Any) -> list[TransmissionStageSpec]:
    """The reduction between motor and joint, if there is one.

    A direct-coupled drive has no ratio stage. Emitting a 1:1 stage would be
    harmless arithmetic and misleading provenance -- there is no belt to have
    an efficiency, so there is nothing to declare.
    """

    ratio = float(getattr(drive, "ratio", 1.0) or 1.0)
    if ratio <= 1.0:
        return []

    from .drivetrain import BELT_EFFICIENCY

    return [
        TransmissionStageSpec(
            id=_slug(f"stage_{drive.name}"),
            kind="rotary_ratio",
            # Free-text technology label: the compiler gives it no behaviour,
            # which is the point -- naming it a belt does not invoke a belt.
            technology="GT2 toothed belt",
            domain="rotary",
            ratio=ratio,
            efficiency=BELT_EFFICIENCY,
            capability_status=CATALOGUE_EVIDENCE,
            metadata={
                "input_teeth": str(getattr(drive, "input_teeth", 0)),
                "output_teeth": str(getattr(drive, "output_teeth", 0)),
                "requested_ratio": f"{getattr(drive, 'requested_ratio', ratio):.4f}",
                "note": (
                    "achieved ratio from whole tooth counts; it is not the "
                    "requested figure"
                ),
            },
        )
    ]


def program_from_drives(
    drives: list[Any],
    *,
    program_id: str = "drivetrain",
    name: str = "Drivetrain-derived actuation",
    coverage_required: bool = False,
) -> BindingReport:
    """Translate placed drivetrains into an actuation program.

    Only drives that actually mounted contribute. A drive that failed is listed
    in ``refused`` with its reason, so a caller can see that the machine has an
    unactuated joint instead of finding a plausible torque number attached to
    nothing.
    """

    report = BindingReport()
    actuators: list[RotaryActuatorSpec] = []
    stages: list[TransmissionStageSpec] = []
    bindings: list[JointActuationSpec] = []

    for drive in drives:
        label = str(getattr(drive, "name", "drive"))
        joint = str(getattr(drive, "joint", "") or "")
        actuator = actuator_from_drive(drive)
        if actuator is None:
            problems = list(getattr(drive, "problems", []) or [])
            report.refused.append({
                "drive": label,
                "joint": joint,
                "reason": "; ".join(problems) or "no mounted motor with a torque figure",
            })
            continue
        if not joint:
            report.refused.append({
                "drive": label, "joint": "",
                "reason": "the drive names no joint to bind to",
            })
            continue

        drive_stages = stages_from_drive(drive)
        actuators.append(actuator)
        stages.extend(drive_stages)
        bindings.append(
            JointActuationSpec(
                id=_slug(f"bind_{label}"),
                joint=joint,
                actuator=actuator.id,
                stages=[item.id for item in drive_stages],
                # What the drivetrain says arrives at the joint. Declaring it
                # keeps the simulated limit and the sized limit the same
                # number rather than two that drift.
                joint_effort_limit=float(getattr(drive, "output_nm", 0.0)) or None,
                metadata={"source": "drivetrain", "drive": label},
            )
        )
        report.bound.append(label)

    if actuators and bindings:
        report.program = ActuationProgramSpec(
            id=_slug(program_id),
            name=name,
            coverage_required=coverage_required,
            actuators=actuators,
            stages=stages,
            bindings=bindings,
        )
    return report


@gated("drive_binding.compile_drives")
def compile_drives(
    assembly: Any, drives: list[Any], *, coverage_required: bool = False
) -> tuple[Any, dict[str, Any]]:
    """Translate drives and compile them onto an assembly in one step.

    Raises when nothing translated: an assembly with no bindings is not an
    actuated machine, and compiling an empty program would report success for
    a design that cannot move.
    """

    from .actuation_program import compile_actuation_program

    report = program_from_drives(drives, coverage_required=coverage_required)
    if report.program is None:
        raise ValueError(
            "no drive produced a binding; "
            + "; ".join(f"{item['drive']}: {item['reason']}" for item in report.refused)
        )
    compiled, detail = compile_actuation_program(assembly, report.program)
    detail = {**detail, "binding": report.as_dict()}
    return compiled, detail


__all__ = [
    "CATALOGUE_EVIDENCE",
    "BindingReport",
    "actuator_from_drive",
    "compile_drives",
    "program_from_drives",
    "stages_from_drive",
]
