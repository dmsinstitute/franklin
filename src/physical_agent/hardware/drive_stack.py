"""Morphology-neutral rotary actuator + transmission compound.

Places catalogue parts and binds them into an actuation program. Technology
labels (``hobby_servo``, ``strain_wave``) are free evidence strings — never
morphology presets.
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
from .drive_binding import CATALOGUE_EVIDENCE, BindingReport, _slug

#: Published stall for a common standard-size servo (HS-645MG class), N·m.
#: Converted from 9.6 kg·cm at 6 V; status remains estimated / catalogue.
_STANDARD_SERVO_PEAK_NM = 9.6 * 0.0980665

#: Fallback parameters, per builder, used only when the caller supplies none.
#: These are *defaults for a specific builder*, never a default forced onto
#: whatever builder the caller named — passing ``frame='standard'`` to
#: ``brushless_motor``, which has no ``frame``, raised a bare ``TypeError``
#: straight out to the agent.
_BUILDER_DEFAULTS: dict[str, dict[str, Any]] = {
    "hobby_servo": {"frame": "standard"},
    "stepper_motor": {"frame": "NEMA17"},
    "strain_wave_gearset": {"size": "size-17", "ratio": 100},
    "planetary_gearbox": {"ratio": 10},
}


#: Torque keys a catalogue actuator may publish, best evidence first, paired
#: with the multiplier that turns each into an intermittent *rated* figure.
#: A stall or holding number is not a duty rating: 0.70 is the same derate the
#: hobby-servo path has always applied, kept explicit so it can be argued with.
_TORQUE_KEYS: tuple[tuple[str, float, str], ...] = (
    ("rated_torque_nm", 1.00, "manufacturer rated torque"),
    ("continuous_torque_nm", 1.00, "manufacturer continuous torque"),
    ("peak_torque_nm", 0.70, "declared peak torque, derated 0.70"),
    ("stall_torque_nm", 0.70, "declared stall torque, derated 0.70"),
    ("holding_nm", 0.70, "catalogue holding torque, derated 0.70"),
    ("holding_torque_nm", 0.70, "catalogue holding torque, derated 0.70"),
)


def actuator_torque_evidence(
    builder: str, part: Any
) -> tuple[float, float, str, str]:
    """Peak and intermittent-rated torque for a placed actuator, and its source.

    This used to be an ``if builder == "hobby_servo"`` and nothing else, so
    every other actuator in the catalogue — steppers with published holding
    torque, gearmotors, frameless rotors — arrived with ``capability_status =
    missing`` no matter what its datasheet said. Now the placed part is asked
    what it declares, in a fixed order of preference, and the answer names
    which field it came from.

    Returns ``(peak_nm, rated_nm, status, note)``. ``status`` is ``missing``
    when the actuator declares nothing; nothing is invented to fill the gap.
    """

    parameters = getattr(part, "parameters", {}) or {}
    for key, derate, description in _TORQUE_KEYS:
        raw = parameters.get(key)
        if raw is None:
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            continue
        if value <= 0.0:
            continue
        return value, value * derate, CATALOGUE_EVIDENCE, f"{key}: {description}"

    if builder == "hobby_servo":
        # HS-645MG-class datasheets publish stall, not continuous duty. The
        # figure is a published class value rather than a per-part reading, so
        # it stays catalogue evidence.
        return (
            _STANDARD_SERVO_PEAK_NM,
            _STANDARD_SERVO_PEAK_NM * 0.70,
            CATALOGUE_EVIDENCE,
            "published HS-645MG-class stall, derated 0.70",
        )
    return 0.0, 0.0, "missing", "no torque field on the placed catalogue part"


#: Port ids that name an actuator's rotating output, in order of preference.
_OUTPUT_PORT_IDS = ("output", "output_shaft", "shaft", "rotor", "spline")


def actuator_output_port(part: Any) -> str | None:
    """The port a reduction's input mates to, or ``None`` if there is not one.

    Hardcoding ``"output"`` made the whole drive-stack path servo-only: a
    stepper calls the same feature ``shaft``, an outrunner calls it ``shaft``
    too, and both failed to mate with a message about a missing port rather
    than about anything the author had done.
    """

    ports = {port.id: port for port in getattr(part, "ports", [])}
    for candidate in _OUTPUT_PORT_IDS:
        if candidate in ports:
            return candidate
    return next(
        (port.id for port in getattr(part, "ports", []) if port.kind == "shaft"),
        None,
    )


def default_builder_parameters(
    builder: str, supplied: dict[str, Any] | None
) -> dict[str, Any]:
    """Parameters to build ``builder`` with, keeping only ones it accepts.

    A caller's own parameters are passed through untouched — if they are wrong
    the builder should say so. Only the fallback set is filtered, so a default
    that suits one actuator never becomes a ``TypeError`` on another.
    """

    if supplied:
        return dict(supplied)
    from .parameters import builder_arguments

    accepted = builder_arguments(builder)
    fallback = _BUILDER_DEFAULTS.get(builder, {})
    if not accepted:
        return dict(fallback)
    return {key: value for key, value in fallback.items() if key in accepted}


class DriveStackBuild(BaseModel):
    """Result of placing an actuator and optional reduction on a joint."""

    model_config = ConfigDict(extra="forbid")

    name: str
    joint: str
    actuator: str = ""
    gearset: str = ""
    actuator_builder: str = ""
    gearset_builder: str = ""
    ratio: float = 1.0
    peak_torque_nm: float = 0.0
    rated_torque_nm: float = 0.0
    continuous_torque_nm: float | None = None
    continuous_torque_status: str = "missing"
    #: Where continuous evidence applies: motor shaft or joint/output after
    #: reduction. Strain-wave manufacturer continuous is joint_output.
    continuous_reference: str = "motor"
    output_nm: float = 0.0
    instances: list[str] = Field(default_factory=list)
    problems: list[str] = Field(default_factory=list)
    capability_status: str = "missing"
    mounted: bool = False
    #: Which catalogue field the torque figures came from, so a number can be
    #: traced back to the datasheet line it stands for.
    torque_evidence_source: str = ""
    #: The actuator port the reduction was driven through. Not every actuator
    #: calls it ``output``.
    actuator_output_port: str = ""
    #: Why continuous evidence is missing, when the parts nearly supply it.
    #: Deliberately not a ``problem``: a problem refuses the binding, and an
    #: unrated stack is buildable — it just cannot be certified for continuous
    #: duty. The fabrication evidence gate is what should block on this.
    continuous_note: str = ""

    @property
    def built(self) -> bool:
        return self.mounted and not self.problems

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["built"] = self.built
        payload["fidelity"] = "estimated"
        payload["physical_validation"] = False
        payload["thermal_gap"] = {
            "stall_class_peak_nm": self.peak_torque_nm,
            "intermittent_rated_nm": self.rated_torque_nm,
            "continuous_torque_nm": self.continuous_torque_nm,
            "continuous_torque_status": self.continuous_torque_status,
            "continuous_reference": self.continuous_reference,
            "continuous_note": self.continuous_note,
            "note": (
                "hobby_servo intermittent rated is 0.70 x stall-class peak; "
                "it is not a continuous thermal rating. Continuous may come "
                "from manufacturer actuator evidence (motor) or manufacturer "
                "transmission continuous at the joint output (joint_output)."
            ),
        }
        return payload


@gated("drive_stack.add_rotary_drive_stack")
def add_rotary_drive_stack(
    editor: Any,
    joint_child: str,
    *,
    actuator_builder: str = "hobby_servo",
    actuator_params: dict[str, Any] | None = None,
    gearset_builder: str = "strain_wave_gearset",
    gearset_params: dict[str, Any] | None = None,
    mount: bool = True,
    parent_port: str | None = None,
    name: str | None = None,
    mount_offset_m: float = 0.0,
    mount_slide_m: tuple[float, float] = (0.0, 0.0),
) -> DriveStackBuild:
    """Place an actuator and reduction aimed at ``joint_child``.

    When ``mount`` is false the parts are still instantiated for inspection but
    are not mated — ``capability_status`` stays ``missing`` and ``built`` is
    false. That is the known-failure for an unmounted stack.

    ``mount_offset_m`` / ``mount_slide_m`` shift the gearset on the joint port
    so the stack can clear neighbouring links (packaging recovery).
    """

    label = name or f"{joint_child}_drive"
    actuator_params = dict(actuator_params or {})
    gearset_params = dict(gearset_params or {})
    build = DriveStackBuild(
        name=label,
        joint=joint_child,
        actuator_builder=actuator_builder,
        gearset_builder=gearset_builder,
        capability_status="missing",
    )

    try:
        joint_instance = editor.assembly.instance(joint_child)
    except Exception:
        build.problems.append(f"unknown joint child {joint_child!r}")
        return build

    mate = next(
        (item for item in editor.assembly.mates if item.child == joint_child),
        None,
    )
    if mate is None or mate.joint == "fixed":
        build.problems.append(f"{joint_child!r} is not a movable joint child")
        return build

    # A mounted stack is one edit or no edit.  Catalogue placement and mating
    # happen on a scratch assembly so a failed second part, incompatible port,
    # or mate cannot leave loose actuator geometry in the live design (or in
    # its undo history). ``mount=False`` deliberately retains the old
    # inspection behavior and places the unmounted parts in the live design.
    live_editor = editor
    if mount:
        from .editor import EditSession

        editor = EditSession(live_editor.assembly.model_copy(deep=True))

    try:
        gear_id = editor.add(
            gearset_builder,
            default_builder_parameters(gearset_builder, gearset_params),
            instance_id=f"{label}_gearset",
            position_m=(0.05, 0.0, 0.15),
        )
        act_id = editor.add(
            actuator_builder,
            default_builder_parameters(actuator_builder, actuator_params),
            instance_id=f"{label}_actuator",
            position_m=(0.08, 0.0, 0.18),
        )
    except Exception as exc:
        build.problems.append(
            f"catalogue place failed: {exc}. Check that the parameters suit "
            f"{actuator_builder!r} / {gearset_builder!r}; pass actuator_params "
            "or gearset_params to override the defaults."
        )
        if mount:
            from .joint_packaging import record_drive_stack

            record_drive_stack(live_editor.assembly, build)
        return build

    build.gearset = gear_id
    build.actuator = act_id
    build.instances = [gear_id, act_id]

    gear_part = editor.assembly.instance(gear_id).part
    ratio = float(gear_part.parameters.get("ratio") or 1.0)
    gear_rated = float(gear_part.parameters.get("rated_torque_nm") or 0.0)
    efficiency = float(gear_part.parameters.get("efficiency") or 0.8)
    build.ratio = ratio

    act_part = editor.assembly.instance(act_id).part
    peak, rated, torque_status, torque_note = actuator_torque_evidence(
        actuator_builder, act_part
    )
    build.torque_evidence_source = torque_note
    build.continuous_torque_nm = None
    build.continuous_torque_status = "missing"
    if torque_status == "missing":
        build.problems.append(
            f"actuator builder {actuator_builder!r} has no declared torque "
            f"table ({torque_note}); capability stays missing until evidence "
            "is supplied. Pass actuator_params carrying a rated or stall "
            "torque, or use a builder whose catalogue entry declares one."
        )

    # Continuous evidence comes from the placed catalogue part when the
    # manufacturer published it.
    #
    # A gearset rating alone is *not* enough, and used to be taken as such. A
    # stack's sustainable torque is limited by the motor and the reduction
    # together, so a 12 N·m strain-wave rating on top of a servo with no
    # published continuous figure says what the gearbox will survive and
    # nothing about what the pair can hold. Stamping that as ``manufacturer``
    # satisfied the fabrication evidence gate on half the evidence — the half
    # that is never the binding one, since gearsets are specified to outlive
    # the motors driving them.
    part_continuous = act_part.parameters.get("continuous_torque_nm")
    part_status = str(act_part.parameters.get("continuous_torque_status") or "missing")
    gear_continuous = gear_part.parameters.get("continuous_torque_nm")
    gear_status = str(gear_part.parameters.get("continuous_torque_status") or "missing")

    if part_continuous is not None and part_status != "missing":
        # The gearset can still be the binding limit at the joint: take the
        # lower of the two, referenced to whichever one it came from.
        motor_at_joint = float(part_continuous) * ratio * efficiency
        if (
            gear_continuous is not None
            and gear_status != "missing"
            and float(gear_continuous) < motor_at_joint
        ):
            build.continuous_torque_nm = float(gear_continuous)
            build.continuous_torque_status = gear_status
            build.continuous_reference = "joint_output"
        else:
            build.continuous_torque_nm = float(part_continuous)
            build.continuous_torque_status = part_status
            build.continuous_reference = "motor"
    else:
        build.continuous_torque_nm = None
        build.continuous_torque_status = "missing"
        build.continuous_reference = "motor"
        if gear_continuous is not None and gear_status != "missing":
            build.continuous_note = (
                f"the {gearset_builder!r} reduction publishes "
                f"{float(gear_continuous):.3g} N.m continuous at the joint, but "
                f"actuator {actuator_builder!r} publishes no continuous torque, "
                "so the stack's sustainable torque is unknown: the reduction "
                "rating is a ceiling the pair may never reach. Supply the "
                "motor's continuous rating, or measure the stack."
            )

    build.peak_torque_nm = peak
    build.rated_torque_nm = rated
    build.output_nm = rated * ratio * efficiency if rated > 0 else 0.0
    if gear_rated > 0 and build.output_nm > 0:
        build.output_nm = min(build.output_nm, gear_rated)

    if not mount:
        build.problems.append(
            "stack not mounted: mount=False leaves actuator/gearset unmated "
            "(capability_status=missing)"
        )
        build.capability_status = "missing"
        from .joint_packaging import record_drive_stack

        record_drive_stack(live_editor.assembly, build)
        return build

    ports = {port.id for port in joint_instance.part.ports}
    attach = parent_port
    if attach is None:
        # The articulated-structure compiler already gave the joint a named,
        # oriented child frame.  Use that physical interface first.  Legacy
        # catalogue links retain their conventional end/slot fallbacks.
        candidates = (
            mate.child_port,
            "end_b",
            "end_a",
            "slot_xp",
            "slot_yp",
        )
        for candidate in candidates:
            if candidate in ports:
                attach = candidate
                break
    if attach is None:
        attach = next(
            (
                port.id
                for port in joint_instance.part.ports
                if port.kind in {"face", "bolt_pattern"}
            ),
            None,
        )
    if attach is None:
        build.problems.append(f"{joint_child!r} has no usable mount port for the gearset")
        build.capability_status = "missing"
        from .joint_packaging import record_drive_stack

        record_drive_stack(live_editor.assembly, build)
        return build

    output_port = actuator_output_port(editor.assembly.instance(act_id).part)
    if output_port is None:
        available = [
            item.id for item in editor.assembly.instance(act_id).part.ports
        ]
        build.problems.append(
            f"actuator {actuator_builder!r} exposes no rotating output port to "
            f"drive the reduction through; it has {available}"
        )
        build.capability_status = "missing"
        from .joint_packaging import record_drive_stack

        record_drive_stack(live_editor.assembly, build)
        return build
    build.actuator_output_port = output_port

    try:
        editor.mate(
            gear_id,
            "circular_spline",
            joint_child,
            attach,
            joint="fixed",
            offset_m=float(mount_offset_m),
            slide_m=(float(mount_slide_m[0]), float(mount_slide_m[1])),
        )
        editor.mate(
            act_id,
            output_port,
            gear_id,
            "input_bore",
            joint="fixed",
        )
    except Exception as exc:
        build.problems.append(f"mate failed: {exc}")
        build.capability_status = "missing"
        from .joint_packaging import record_drive_stack

        record_drive_stack(editor.assembly, build)
        return build

    build.mounted = True
    if torque_status == "missing" or rated <= 0:
        build.capability_status = "missing"
        if "no declared torque" not in " ".join(build.problems):
            build.problems.append("mounted but actuator torque evidence is missing")
    else:
        build.capability_status = torque_status

    from .joint_packaging import record_drive_stack

    if mount:
        # ``EditSession`` historically edits the exact Assembly object passed
        # to it.  Several API callers intentionally keep that object as their
        # project handle.  ``replace_assembly`` gives us one undoable commit,
        # but it swaps object identity; copy the validated replacement back
        # into the prior object so those handles observe the successful
        # transaction too.  Failed transactions never reach this block.
        prior_assembly = live_editor.assembly
        live_editor.replace_assembly(editor.assembly)
        committed = live_editor.assembly
        for field_name in type(prior_assembly).model_fields:
            setattr(
                prior_assembly,
                field_name,
                getattr(committed, field_name),
            )
        live_editor.assembly = prior_assembly
        editor = live_editor
    record_drive_stack(editor.assembly, build)
    return build


@gated("physical_agent.hardware.drive_stack.bind_rotary_drive_stack")
def bind_rotary_drive_stack(build: DriveStackBuild) -> BindingReport:
    """Translate a mounted stack into an actuation program, or refuse."""

    report = BindingReport()
    if not build.built or build.capability_status == "missing":
        report.refused.append(
            {
                "joint": build.joint,
                "reason": (
                    "; ".join(build.problems)
                    or "drive stack not mounted or torque evidence missing"
                ),
            }
        )
        return report

    actuator = RotaryActuatorSpec(
        id=_slug(f"act_{build.name}"),
        name=f"{build.actuator_builder} actuator",
        source_instance=build.actuator,
        rated_torque_nm=build.rated_torque_nm,
        peak_torque_nm=build.peak_torque_nm,
        continuous_torque_nm=build.continuous_torque_nm,
        continuous_torque_status=build.continuous_torque_status,  # type: ignore[arg-type]
        continuous_reference=build.continuous_reference,  # type: ignore[arg-type]
        capability_status=build.capability_status,  # type: ignore[arg-type]
        metadata={
            "builder": build.actuator_builder,
            "continuous_reference": build.continuous_reference,
            "continuous_source": (
                "gearset" if build.continuous_reference == "joint_output" else "actuator"
            ),
            "note": (
                "rated is 0.70 x catalogue stall-class peak for hobby_servo; "
                "not a continuous thermal rating"
            ),
            "thermal_gap": (
                "continuous may be manufacturer actuator (motor) or "
                "manufacturer transmission continuous at joint_output"
            ),
        },
    )
    stages: list[TransmissionStageSpec] = []
    if build.ratio > 1.0 + 1e-9:
        gear_part_ratio = build.ratio
        stages.append(
            TransmissionStageSpec(
                id=_slug(f"stage_{build.name}"),
                kind="rotary_ratio",
                technology="strain_wave",
                domain="rotary",
                ratio=gear_part_ratio,
                efficiency=0.8,
                capability_status=CATALOGUE_EVIDENCE,
                metadata={
                    "source_instance": build.gearset,
                    "builder": build.gearset_builder,
                },
            )
        )
    binding = JointActuationSpec(
        id=_slug(f"bind_{build.name}"),
        joint=build.joint,
        actuator=actuator.id,
        stages=[stage.id for stage in stages],
    )
    report.program = ActuationProgramSpec(
        id=f"stack_{build.name}",
        name=f"Drive stack for {build.joint}",
        actuators=[actuator],
        stages=stages,
        bindings=[binding],
        coverage_required=False,
    )
    report.bound.append(build.joint)
    return report


__all__ = [
    "DriveStackBuild",
    "add_rotary_drive_stack",
    "bind_rotary_drive_stack",
]
