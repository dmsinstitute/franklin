"""Requirements a design is contracted to meet, checked from geometry.

Until now every analysis in Franklin produced a number that someone read once
and then forgot. ``analyse()`` will tell you a desk deflects 2.8 mm; nothing
recorded that 2.8 mm was ever acceptable, and nothing noticed when a later edit
made it 9 mm.

A requirement is the missing half: a stated target, stored with the design,
evaluated by the same verifiers that already exist, and answered pass or fail
with the measured value beside it. That is what turns "here is a report" into
"this design is still correct", and it is the only way an agent editing a design
can tell whether it helped.

Nothing here accepts an opinion. Every kind resolves to a measurement taken from
geometry or from the simulator, and a requirement whose measurement cannot be
taken fails as ``unevaluated`` rather than passing by default.
"""

from __future__ import annotations

from ..harness_gate import gated

import math
from collections.abc import Callable
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

RequirementKind = Literal[
    "mass_max_kg",
    "envelope_max_m",
    "no_interference",
    "stability_margin_min_m",
    "tipping_angle_min_deg",
    "deflection_max_m",
    "first_mode_min_hz",
    "deflection_ratio_min",
    "fastener_access",
    "joint_travel_min",
    "reach_span_min_m",
    "motion_clearance",
    "stands_with_payload_kg",
    "survives_push_n",
    "joint_tracks_to",
    "power_budget",
    "every_actuator_driven",
    "fit_clearance_min_m",
    "actuator_margin_min",
    "continuous_margin_min",
    "places_at",
    "dof_count_min",
    "grasp_dof_min",
    "fingertip_force_min_n",
    "floating_base_holds",
    "zmp_margin_min_m",
    "link_length_min_m",
    "link_length_max_m",
    "com_height_max_m",
    "footprint_max_m",
    "support_cycle_holds",
    "harness_rom_ok",
    "joint_service_ok",
]

Comparator = Literal["<=", ">=", "==", "bool"]


class Requirement(BaseModel):
    """One stated acceptance criterion."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: RequirementKind
    #: The target value. Ignored by boolean kinds such as ``no_interference``.
    value: float | None = None
    #: Which instance, axis, or port the requirement is about, when it needs one.
    subject: str = ""
    #: A world point, for requirements about where a machine can put something.
    target_m: list[float] | None = None
    note: str = ""
    enabled: bool = True

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RequirementResult(BaseModel):
    """The verdict, with the measurement that produced it."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: RequirementKind
    passed: bool
    evaluated: bool = True
    measured: float | None = None
    target: float | None = None
    unit: str = ""
    comparator: Comparator = "bool"
    detail: str = ""
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class RequirementReport(BaseModel):
    """Every requirement, and whether the design still meets it."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    passed: bool
    total: int
    passed_count: int
    failed_count: int
    unevaluated_count: int
    results: list[RequirementResult] = Field(default_factory=list)

    @property
    def failures(self) -> list[RequirementResult]:
        return [item for item in self.results if not item.passed]

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["physical_validation"] = False
        payload["scope_note"] = (
            "Checked against the model, not against a built article. Every "
            "measurement inherits the approximations of the check that "
            "produced it."
        )
        return payload

    def to_markdown(self) -> str:
        lines = [
            f"# Requirements — {self.assembly_id}",
            "",
            f"{self.passed_count} passed, {self.failed_count} failed, "
            f"{self.unevaluated_count} could not be evaluated.",
            "",
            "| | Requirement | Measured | Target | |",
            "| --- | --- | ---: | ---: | --- |",
        ]
        for item in self.results:
            mark = "PASS" if item.passed else ("n/a" if not item.evaluated else "FAIL")
            measured = "—" if item.measured is None else f"{item.measured:.4g} {item.unit}"
            target = (
                "—" if item.target is None else f"{item.comparator} {item.target:.4g} {item.unit}"
            )
            lines.append(f"| {mark} | {item.id} | {measured} | {target} | {item.detail} |")
        lines += ["", "Checked against the model, not a built article.", ""]
        return "\n".join(lines)


#: kind -> evaluator. A context dict is passed so expensive analyses (a build
#: plan, a motion sweep, a simulation) are computed at most once per report.
CHECKS: dict[str, Callable[..., RequirementResult]] = {}


def check(kind: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def register(function: Callable[..., Any]) -> Callable[..., Any]:
        CHECKS[kind] = function
        return function

    return register


def _result(
    requirement: Requirement,
    *,
    passed: bool,
    measured: float | None = None,
    unit: str = "",
    comparator: Comparator = "bool",
    detail: str = "",
) -> RequirementResult:
    return RequirementResult(
        id=requirement.id,
        kind=requirement.kind,
        passed=passed,
        measured=measured,
        target=requirement.value,
        unit=unit,
        comparator=comparator,
        detail=detail,
        note=requirement.note,
    )


def _unevaluated(requirement: Requirement, reason: str) -> RequirementResult:
    return RequirementResult(
        id=requirement.id,
        kind=requirement.kind,
        passed=False,
        evaluated=False,
        target=requirement.value,
        detail=reason,
        note=requirement.note,
    )


class _Context:
    """Lazily computed shared analyses, so ten requirements cost one sweep."""

    def __init__(self, assembly: Assembly, *, fast: bool) -> None:
        self.assembly = assembly
        self.fast = fast
        self._cache: dict[str, Any] = {}

    def get(self, key: str, factory: Callable[[], Any]) -> Any:
        if key not in self._cache:
            self._cache[key] = factory()
        return self._cache[key]

    @property
    def rules(self) -> dict[str, Any]:
        from .analysis import analyse

        return self.get("rules", lambda: analyse(self.assembly))

    @property
    def build_plan(self) -> Any:
        from .sequence import plan_build

        return self.get("plan", lambda: plan_build(self.assembly))

    @property
    def motion(self) -> Any:
        from .motion import check_motion_clearance

        return self.get(
            "motion",
            lambda: check_motion_clearance(self.assembly, samples=5 if self.fast else 9),
        )

    @property
    def axes(self) -> Any:
        from .motion import motion_axes

        return self.get("axes", lambda: motion_axes(self.assembly))

    @property
    def electrical(self) -> Any:
        from .electrical import analyse_electrical

        return self.get("electrical", lambda: analyse_electrical(self.assembly))

    @property
    def fits(self) -> Any:
        from .fits import analyse_fits

        return self.get("fits", lambda: analyse_fits(self.assembly))

    @property
    def sizing(self) -> Any:
        from .robotics import size_drives

        return self.get(
            "sizing",
            lambda: size_drives(
                self.assembly,
                duration_s=2.0 if self.fast else 3.0,
                samples=2000 if self.fast else 6000,
            ),
        )


# --------------------------------------------------------------- geometry --- #


@check("mass_max_kg")
def _mass(requirement: Requirement, context: _Context) -> RequirementResult:
    measured = context.rules["stability"]["mass_kg"]
    return _result(
        requirement,
        passed=measured <= (requirement.value or 0.0),
        measured=measured,
        unit="kg",
        comparator="<=",
        detail="estimated from display solids",
    )


@check("envelope_max_m")
def _envelope(requirement: Requirement, context: _Context) -> RequirementResult:
    low, high = context.assembly.mesh().bounds()
    measured = max(high[index] - low[index] for index in range(3))
    return _result(
        requirement,
        passed=measured <= (requirement.value or 0.0),
        measured=measured,
        unit="m",
        comparator="<=",
        detail="largest of the three envelope dimensions",
    )


@check("no_interference")
def _interference(requirement: Requirement, context: _Context) -> RequirementResult:
    findings = context.rules["interference"]
    failing = [
        f"{item['instance_a']}/{item['instance_b']}"
        for item in findings["findings"]
        if not item["passed"]
    ]
    return _result(
        requirement,
        passed=findings["passed"],
        measured=float(len(failing)),
        unit="pairs",
        comparator="==",
        detail=", ".join(failing[:4]) or f"{findings['checked_pairs']} pairs clear",
    )


@check("stability_margin_min_m")
def _stability(requirement: Requirement, context: _Context) -> RequirementResult:
    measured = context.rules["stability"]["margin_m"]
    return _result(
        requirement,
        passed=measured >= (requirement.value or 0.0),
        measured=measured,
        unit="m",
        comparator=">=",
        detail=context.rules["stability"]["detail"],
    )


@check("tipping_angle_min_deg")
def _tipping(requirement: Requirement, context: _Context) -> RequirementResult:
    measured = context.rules["stability"]["tipping_angle_deg"]
    return _result(
        requirement,
        passed=measured >= (requirement.value or 0.0),
        measured=measured,
        unit="deg",
        comparator=">=",
        detail="angle of tilt before the centre of mass leaves the support",
    )


@check("deflection_max_m")
def _deflection(requirement: Requirement, context: _Context) -> RequirementResult:
    findings = context.rules["deflection"]["findings"]
    if not findings:
        return _unevaluated(requirement, "no spanning members to check")
    measured = max(item["deflection_m"] for item in findings)
    worst = max(findings, key=lambda item: item["deflection_m"])
    return _result(
        requirement,
        passed=measured <= (requirement.value or 0.0),
        measured=measured,
        unit="m",
        comparator="<=",
        detail=f"worst member {worst.get('instance_id', '?')}",
    )


@check("first_mode_min_hz")
def _first_mode(requirement: Requirement, context: _Context) -> RequirementResult:
    """The frame's lowest natural frequency must clear the drives that excite it.

    Static stiffness says nothing about this: a frame can pass every deflection
    and stress check and still sit on a drive harmonic, where it shakes itself
    apart. The number belongs in requirements rather than in a separate report
    because it is a contract on the design, not an observation about it.

    Franklin has no extractor from an assembly to a frame idealisation — which
    members carry load and what restrains them is a modelling judgement — so
    this reads a modal result the author attached rather than inventing one.
    Unevaluated when none is present, never assumed adequate.
    """

    from .evidence import evidence_for_kind

    records = [
        item
        for item in evidence_for_kind(context.assembly, "modal")
        if item.value is not None
    ]
    if not records:
        return _unevaluated(
            requirement,
            "no modal evidence attached; run check_modes on the frame and "
            "attach the first mode with attach_evidence(kind='modal')",
        )
    record = min(records, key=lambda item: item.value or 0.0)
    measured = float(record.value or 0.0)
    return _result(
        requirement,
        passed=measured >= (requirement.value or 0.0),
        measured=measured,
        unit="Hz",
        comparator=">=",
        detail=(
            f"lowest attached mode from {record.source or 'unnamed solve'} "
            f"({record.status})"
        ),
    )


@check("deflection_ratio_min")
def _deflection_ratio(requirement: Requirement, context: _Context) -> RequirementResult:
    findings = context.rules["deflection"]["findings"]
    if not findings:
        return _unevaluated(requirement, "no spanning members to check")
    ratios = [
        item["span_m"] / item["deflection_m"]
        for item in findings
        if item.get("deflection_m", 0) > 0
    ]
    if not ratios:
        return _unevaluated(requirement, "no member deflects measurably")
    measured = min(ratios)
    return _result(
        requirement,
        passed=measured >= (requirement.value or 0.0),
        measured=measured,
        unit="L/x",
        comparator=">=",
        detail="span divided by deflection; L/360 is the usual floor limit",
    )


@check("fastener_access")
def _access(requirement: Requirement, context: _Context) -> RequirementResult:
    plan = context.build_plan
    blocked = [item.instance_id for item in plan.blocked]
    return _result(
        requirement,
        passed=plan.passed,
        measured=float(len(blocked)),
        unit="blocked",
        comparator="==",
        detail=", ".join(blocked[:4]) or "every fastener reachable at its step",
    )


# ----------------------------------------------------------------- motion --- #


@check("joint_travel_min")
def _travel(requirement: Requirement, context: _Context) -> RequirementResult:
    axes = {axis.instance_id: axis for axis in context.axes}
    if not axes:
        return _unevaluated(requirement, "the design declares no joints")
    if requirement.subject:
        identity = context.assembly.parameter_records.get("joint_identity_map")
        identity = identity if isinstance(identity, dict) else {}
        compiled_subject = str(identity.get(requirement.subject, requirement.subject))
        axis = axes.get(compiled_subject)
        if axis is None:
            return _unevaluated(requirement, f"{requirement.subject!r} is not a joint")
        candidates = [axis]
    else:
        candidates = list(axes.values())
    measured = min(item.travel for item in candidates)
    worst = min(candidates, key=lambda item: item.travel)
    return _result(
        requirement,
        passed=measured >= (requirement.value or 0.0),
        measured=measured,
        unit="m" if worst.kind == "prismatic" else "rad",
        comparator=">=",
        detail=f"least travel is {worst.instance_id} ({worst.kind})",
    )


@check("reach_span_min_m")
def _reach(requirement: Requirement, context: _Context) -> RequirementResult:
    from .motion import reach

    if not requirement.subject:
        return _unevaluated(requirement, "needs a subject instance to measure")
    try:
        measured = reach(context.assembly, requirement.subject, samples=5 if context.fast else 9)[
            "span_m"
        ]
    except (KeyError, ValueError) as exc:
        return _unevaluated(requirement, str(exc))
    return _result(
        requirement,
        passed=measured >= (requirement.value or 0.0),
        measured=measured,
        unit="m",
        comparator=">=",
        detail=f"diagonal of the volume {requirement.subject} can reach",
    )


@check("motion_clearance")
def _motion_clearance(requirement: Requirement, context: _Context) -> RequirementResult:
    report = context.motion
    if not report.axes:
        return _unevaluated(requirement, "the design declares no joints")
    blocked = [item.first_collision for item in report.blocked if item.first_collision]
    return _result(
        requirement,
        passed=report.passed,
        measured=float(len(report.blocked)),
        unit="poses",
        comparator="==",
        detail=(", ".join(blocked[:3]) or f"{report.poses_checked} configurations clear"),
    )


@check("joint_tracks_to")
def _tracks(requirement: Requirement, context: _Context) -> RequirementResult:
    from .articulated import simulate_motion

    if not requirement.subject:
        return _unevaluated(requirement, "needs a subject joint to command")
    axes = {axis.instance_id: axis for axis in context.axes}
    if requirement.subject not in axes:
        return _unevaluated(requirement, f"{requirement.subject!r} is not a joint")
    target = requirement.value
    if target is None:
        return _unevaluated(requirement, "needs a commanded value")
    simulation = simulate_motion(
        context.assembly,
        {requirement.subject: target},
        duration_s=2.0,
        samples=3000 if context.fast else 8000,
    )
    measured = simulation.reached.get(requirement.subject)
    error = simulation.tracking_error.get(requirement.subject, math.inf)
    return _result(
        requirement,
        passed=simulation.tracked,
        measured=measured,
        unit=axes[requirement.subject].unit,
        comparator="==",
        detail=(
            f"simulated in MuJoCo; error {error * 1000:.3f} mm/mrad, "
            f"{simulation.self_collisions} contacts"
        ),
    )


# ------------------------------------------------------------- simulation --- #


@check("stands_with_payload_kg")
def _payload(requirement: Requirement, context: _Context) -> RequirementResult:
    from .mjcf import simulate_assembly

    payload = requirement.value or 0.0
    simulation = context.get(
        f"payload_{payload}",
        lambda: simulate_assembly(
            context.assembly,
            duration_s=1.5 if context.fast else 2.0,
            payload_kg=payload,
            samples=8000 if context.fast else 40000,
        ),
    )
    return _result(
        requirement,
        passed=simulation.upright and simulation.settled,
        measured=simulation.tilt_deg,
        unit="deg tilt",
        comparator="<=",
        detail=(f"{payload:g} kg on top; MuJoCo {simulation.backend_version}, welded joints"),
    )


@check("survives_push_n")
def _push(requirement: Requirement, context: _Context) -> RequirementResult:
    from .mjcf import simulate_assembly

    push = requirement.value or 0.0
    simulation = context.get(
        f"push_{push}",
        lambda: simulate_assembly(
            context.assembly,
            duration_s=1.5 if context.fast else 2.0,
            lateral_push_n=push,
            samples=8000 if context.fast else 40000,
        ),
    )
    return _result(
        requirement,
        passed=simulation.upright,
        measured=simulation.tilt_deg,
        unit="deg tilt",
        comparator="<=",
        detail=f"{push:g} N lateral for 35% of the run",
    )


@check("dof_count_min")
def _dof_count(requirement: Requirement, context: _Context) -> RequirementResult:
    measured = float(len(context.axes))
    return _result(
        requirement,
        passed=measured >= (requirement.value or 0.0),
        measured=measured,
        unit="joints",
        comparator=">=",
        detail="movable joints in the mate tree",
    )


@check("grasp_dof_min")
def _grasp_dof(requirement: Requirement, context: _Context) -> RequirementResult:
    """Count finger/digit joints; unevaluated when no grasp branch exists."""

    tokens = ("finger", "digit", "thumb")
    axes = list(context.axes)
    if requirement.subject:
        identity = context.assembly.parameter_records.get("joint_identity_map")
        identity = identity if isinstance(identity, dict) else {}
        subject = str(identity.get(requirement.subject, requirement.subject))
        candidates = [
            axis
            for axis in axes
            if axis.instance_id == subject
            or subject in axis.instance_id
            or any(token in axis.instance_id.lower() for token in tokens)
        ]
    else:
        candidates = [
            axis
            for axis in axes
            if any(token in axis.instance_id.lower() for token in tokens)
        ]
    if not candidates:
        return _unevaluated(
            requirement,
            "missing grasp DoF: no finger/digit joints in the mate tree",
        )
    measured = float(len(candidates))
    return _result(
        requirement,
        passed=measured >= (requirement.value or 0.0),
        measured=measured,
        unit="joints",
        comparator=">=",
        detail=f"{len(candidates)} finger/digit joints",
    )


@check("fingertip_force_min_n")
def _fingertip_force(requirement: Requirement, context: _Context) -> RequirementResult:
    """Fingertip force stays missing until tactile/actuator evidence exists."""

    record = context.assembly.parameter_records.get("end_effector_program")
    if not isinstance(record, dict):
        return _unevaluated(
            requirement,
            "missing fingertip force evidence until actuator/thermal/tactile "
            "evidence exists (end_effector_program absent)",
        )
    screens = record.get("grasp_screens") or []
    forces: list[float] = []
    for screen in screens:
        if not isinstance(screen, dict):
            continue
        for key in ("minimum_normal_force_n", "measured_normal_force_n", "force_n"):
            value = screen.get(key)
            if isinstance(value, (int, float)):
                forces.append(float(value))
        for patch in screen.get("patches") or []:
            if not isinstance(patch, dict):
                continue
            for key in ("maximum_normal_force_n", "measured_normal_force_n", "force_n"):
                value = patch.get(key)
                if isinstance(value, (int, float)):
                    forces.append(float(value))
    evidence = record.get("fingertip_force_evidence")
    if isinstance(evidence, dict):
        status = str(evidence.get("status") or "")
        value = evidence.get("force_n")
        if status in {"measured", "declared"} and isinstance(value, (int, float)):
            forces.append(float(value))
            measured = float(value)
            return _result(
                requirement,
                passed=measured >= (requirement.value or 0.0),
                measured=measured,
                unit="N",
                comparator=">=",
                detail=f"end_effector fingertip_force_evidence status={status}",
            )
    if not forces:
        return _unevaluated(
            requirement,
            "missing fingertip force evidence until actuator/thermal/tactile "
            "evidence exists",
        )
    measured = max(forces)
    return _result(
        requirement,
        passed=measured >= (requirement.value or 0.0),
        measured=measured,
        unit="N",
        comparator=">=",
        detail="from end_effector_program grasp screen / patch forces",
    )


@check("floating_base_holds")
def _floating_base_holds(requirement: Requirement, context: _Context) -> RequirementResult:
    if not context.assembly.free_standing:
        return _unevaluated(
            requirement,
            "assembly is bolted (free_standing=False); floating-base hold not applicable",
        )
    from .articulated import simulate_motion
    from .motion_balance import judge_motion_balance

    duration = 0.8 if context.fast else 1.5
    samples = 2000 if context.fast else 6000

    def _run() -> Any:
        return simulate_motion(
            context.assembly,
            {},
            duration_s=duration,
            frame_rate=20.0,
            float_base=True,
            profile="hold",
            samples=samples,
        )

    simulation = context.get(f"float_hold_{duration}_{samples}", _run)
    balance = judge_motion_balance(simulation)
    measured = float(balance.get("max_tilt_deg") or 0.0)
    return _result(
        requirement,
        passed=bool(balance.get("held")),
        measured=measured,
        unit="deg tilt",
        comparator="<=",
        detail=(
            f"floating-base hold; margin="
            f"{balance.get('min_support_margin_m')}; "
            f"ground_frames={balance.get('ground_contact_frames')}; "
            f"estimated ZMP/CoP proxy"
        ),
    )


@check("zmp_margin_min_m")
def _zmp_margin(requirement: Requirement, context: _Context) -> RequirementResult:
    if not context.assembly.free_standing:
        return _unevaluated(
            requirement,
            "assembly is bolted (free_standing=False); ZMP margin not applicable",
        )
    from .articulated import simulate_motion
    from .motion_balance import judge_motion_balance

    duration = 0.8 if context.fast else 1.5
    samples = 2000 if context.fast else 6000

    def _run() -> Any:
        return simulate_motion(
            context.assembly,
            {},
            duration_s=duration,
            frame_rate=20.0,
            float_base=True,
            profile="hold",
            samples=samples,
        )

    simulation = context.get(f"float_hold_{duration}_{samples}", _run)
    balance = judge_motion_balance(simulation)
    measured = balance.get("min_support_margin_m")
    if measured is None:
        return _unevaluated(requirement, "no finite support margin from ground contacts")
    target = requirement.value or 0.0
    return _result(
        requirement,
        passed=float(measured) >= target,
        measured=float(measured),
        unit="m",
        comparator=">=",
        detail=(
            "min CoM/CoP margin over foot–floor contact hull during floating-base hold (estimated)"
        ),
    )


def _instance_longest_edge_m(assembly: Assembly, instance_id: str) -> float | None:
    try:
        placements = assembly.solve()
        inst = assembly.instance(instance_id)
    except Exception:
        return None
    pose = placements.get(instance_id)
    if pose is None:
        return None
    mesh = inst.part.mesh().transformed(pose)
    if not mesh.vertices:
        return None
    low, high = mesh.bounds()
    extents = [abs(high[i] - low[i]) for i in range(3)]
    return float(max(extents))


@check("link_length_min_m")
def _link_length_min(requirement: Requirement, context: _Context) -> RequirementResult:
    if not requirement.subject:
        return _unevaluated(requirement, "subject instance_id required")
    measured = _instance_longest_edge_m(context.assembly, requirement.subject)
    if measured is None:
        return _unevaluated(requirement, f"no mesh for {requirement.subject}")
    target = requirement.value or 0.0
    return _result(
        requirement,
        passed=measured + 1e-9 >= target,
        measured=measured,
        unit="m",
        comparator=">=",
        detail=f"longest AABB edge of {requirement.subject}",
    )


@check("link_length_max_m")
def _link_length_max(requirement: Requirement, context: _Context) -> RequirementResult:
    if not requirement.subject:
        return _unevaluated(requirement, "subject instance_id required")
    measured = _instance_longest_edge_m(context.assembly, requirement.subject)
    if measured is None:
        return _unevaluated(requirement, f"no mesh for {requirement.subject}")
    target = requirement.value if requirement.value is not None else measured
    return _result(
        requirement,
        passed=measured <= target + 1e-9,
        measured=measured,
        unit="m",
        comparator="<=",
        detail=f"longest AABB edge of {requirement.subject}",
    )


@check("com_height_max_m")
def _com_height_max(requirement: Requirement, context: _Context) -> RequirementResult:
    from .mechanics import balance, build_chain

    try:
        bal = balance(build_chain(context.assembly, samples=2000))
    except Exception as exc:
        return _unevaluated(requirement, str(exc))
    measured = bal.get("centre_height_m")
    if measured is None:
        return _unevaluated(requirement, "no CoM height from balance")
    target = requirement.value if requirement.value is not None else float(measured)
    return _result(
        requirement,
        passed=float(measured) <= target + 1e-9,
        measured=float(measured),
        unit="m",
        comparator="<=",
        detail="CoM height above support plane (estimated)",
    )


@check("footprint_max_m")
def _footprint_max(requirement: Requirement, context: _Context) -> RequirementResult:
    from .mechanics import balance, build_chain

    try:
        bal = balance(build_chain(context.assembly, samples=2000))
    except Exception as exc:
        return _unevaluated(requirement, str(exc))
    polygon = bal.get("support_polygon_m") or []
    if len(polygon) < 2:
        return _unevaluated(requirement, "no support polygon")
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]
    measured = max(max(xs) - min(xs), max(ys) - min(ys))
    target = requirement.value if requirement.value is not None else measured
    return _result(
        requirement,
        passed=measured <= target + 1e-9,
        measured=measured,
        unit="m",
        comparator="<=",
        detail="max XY extent of support polygon (estimated)",
    )


def _stamped_ok(
    requirement: Requirement,
    context: _Context,
    key: str,
    runner: Any,
) -> RequirementResult:
    raw = context.assembly.parameter_records.get(key)
    if not isinstance(raw, dict) or not raw.get("content_sha256"):
        raw = runner()
    if not isinstance(raw, dict):
        return _unevaluated(requirement, f"{key} unavailable")
    if raw.get("applicable") is False and not raw.get("ok"):
        return _unevaluated(
            requirement, "; ".join(raw.get("causes") or [f"{key} not applicable"])
        )
    return _result(
        requirement,
        passed=bool(raw.get("ok")),
        measured=1.0 if raw.get("ok") else 0.0,
        unit="pass",
        comparator="==",
        detail=f"{key} ok={raw.get('ok')} causes={raw.get('causes') or []}",
    )


@check("support_cycle_holds")
def _support_cycle_holds(
    requirement: Requirement, context: _Context
) -> RequirementResult:
    from .mechanism_duty import check_support_cycle

    return _stamped_ok(
        requirement, context, "support_cycle", lambda: check_support_cycle(context.assembly)
    )


@check("harness_rom_ok")
def _harness_rom_ok(requirement: Requirement, context: _Context) -> RequirementResult:
    from .mechanism_duty import check_harness_through_motion

    return _stamped_ok(
        requirement,
        context,
        "harness_motion",
        lambda: check_harness_through_motion(context.assembly),
    )


@check("joint_service_ok")
def _joint_service_ok(requirement: Requirement, context: _Context) -> RequirementResult:
    from .mechanism_duty import check_joint_service

    return _stamped_ok(
        requirement, context, "joint_service", lambda: check_joint_service(context.assembly)
    )


# ------------------------------------------------------------- electrical --- #


@check("power_budget")
def _power(requirement: Requirement, context: _Context) -> RequirementResult:
    report = context.electrical
    if report.supply_capacity_a <= 0:
        return _unevaluated(requirement, "no supply declared")
    measured = report.demand_a / report.supply_capacity_a
    return _result(
        requirement,
        passed=measured <= (requirement.value or 1.0),
        measured=measured,
        unit="fraction of supply",
        comparator="<=",
        detail=f"{report.demand_a:.2f} A demanded of {report.supply_capacity_a:.2f} A",
    )


@check("every_actuator_driven")
def _driven(requirement: Requirement, context: _Context) -> RequirementResult:
    report = context.electrical
    undriven = [item.instance_id for item in report.findings if not item.passed]
    return _result(
        requirement,
        passed=not undriven,
        measured=float(len(undriven)),
        unit="unconnected",
        comparator="==",
        detail=", ".join(undriven[:4]) or "every actuator has a driver and a supply",
    )


# ----------------------------------------------------------------- fits ----- #


@check("fit_clearance_min_m")
def _fit(requirement: Requirement, context: _Context) -> RequirementResult:
    report = context.fits
    if not report.fits:
        return _unevaluated(requirement, "no dimensioned fits in this design")
    measured = min(item.minimum_clearance_m for item in report.fits)
    worst = min(report.fits, key=lambda item: item.minimum_clearance_m)
    return _result(
        requirement,
        passed=measured >= (requirement.value or 0.0),
        measured=measured,
        unit="m",
        comparator=">=",
        detail=f"tightest is {worst.child}/{worst.parent} ({worst.designation})",
    )


# ------------------------------------------------------------ robotics ----- #


@check("actuator_margin_min")
def _drive_margin(requirement: Requirement, context: _Context) -> RequirementResult:
    report = context.sizing
    if not report.drives:
        return _unevaluated(
            requirement,
            "no drives declared; say which motor turns which joint",
        )
    candidates = [
        item
        for item in report.drives
        if not requirement.subject or item.joint == requirement.subject
    ]
    if not candidates:
        return _unevaluated(requirement, f"no drive on {requirement.subject!r}")
    worst = min(candidates, key=lambda item: item.margin)
    return _result(
        requirement,
        passed=worst.passed and worst.margin >= (requirement.value or 0.0),
        measured=worst.margin,
        unit="x rated",
        comparator=">=",
        detail=(
            f"{worst.joint} needs {worst.required_torque_nm:.3f} N·m of "
            f"{worst.rated_torque_nm:.3f} ({worst.bound})"
        ),
    )


@check("continuous_margin_min")
def _continuous_margin(requirement: Requirement, context: _Context) -> RequirementResult:
    report = context.sizing
    if not report.drives:
        return _unevaluated(
            requirement,
            "no drives declared; continuous margin needs sized drives",
        )
    candidates = [
        item
        for item in report.drives
        if not requirement.subject or item.joint == requirement.subject
    ]
    if not candidates:
        return _unevaluated(requirement, f"no drive on {requirement.subject!r}")
    missing = [
        item
        for item in candidates
        if item.continuous_torque_status == "missing" or item.continuous_margin is None
    ]
    if missing:
        names = ", ".join(item.joint for item in missing)
        return _unevaluated(
            requirement,
            f"continuous torque evidence missing for {names}",
        )
    worst = min(candidates, key=lambda item: float(item.continuous_margin or 0.0))
    target = requirement.value or 0.0
    return _result(
        requirement,
        passed=bool(worst.continuous_passed) and float(worst.continuous_margin or 0.0) >= target,
        measured=worst.continuous_margin,
        unit="x continuous",
        comparator=">=",
        detail=(
            f"{worst.joint} RMS {worst.rms_required_torque_nm:.3f} N·m vs "
            f"continuous {worst.continuous_torque_nm:.3f} N·m"
        ),
    )


@check("places_at")
def _places_at(requirement: Requirement, context: _Context) -> RequirementResult:
    from .robotics import run_placement_task

    if not requirement.subject or not requirement.target_m:
        return _unevaluated(requirement, "needs a subject instance and a target_m point")
    tolerance = requirement.value or 0.002
    attempt = run_placement_task(
        context.assembly,
        requirement.subject,
        tuple(requirement.target_m),
        tolerance_m=tolerance,
        duration_s=2.0 if context.fast else 2.5,
        samples=2000 if context.fast else 6000,
    )
    return _result(
        requirement,
        passed=attempt.passed,
        measured=attempt.residual_m,
        unit="m from target",
        comparator="<=",
        detail=attempt.failure
        or (f"simulated in MuJoCo; settled at {[round(v, 4) for v in attempt.achieved_m]}"),
    )


# ------------------------------------------------------------------ API ----- #


def get_requirements(assembly: Assembly) -> list[Requirement]:
    return [Requirement.model_validate(item) for item in assembly.requirement_records]


@gated("requirements.set_requirements")
def set_requirements(assembly: Assembly, requirements: list[Requirement]) -> None:
    assembly.requirement_records = [item.as_dict() for item in requirements]


@gated("requirements.add_requirement")
def add_requirement(assembly: Assembly, requirement: Requirement) -> None:
    existing = [item for item in get_requirements(assembly) if item.id != requirement.id]
    set_requirements(assembly, [*existing, requirement])


@gated("requirements.remove_requirement")
def remove_requirement(assembly: Assembly, requirement_id: str) -> None:
    set_requirements(
        assembly,
        [item for item in get_requirements(assembly) if item.id != requirement_id],
    )


@gated("requirements.check_requirements")
def check_requirements(
    assembly: Assembly,
    requirements: list[Requirement] | None = None,
    *,
    fast: bool = False,
) -> RequirementReport:
    """Evaluate every requirement against the current design."""

    items = get_requirements(assembly) if requirements is None else list(requirements)
    context = _Context(assembly, fast=fast)
    results: list[RequirementResult] = []
    for requirement in items:
        if not requirement.enabled:
            continue
        evaluator = CHECKS.get(requirement.kind)
        if evaluator is None:  # pragma: no cover - kinds are a closed set
            results.append(_unevaluated(requirement, "no evaluator for this kind"))
            continue
        try:
            results.append(evaluator(requirement, context))
        except Exception as exc:  # a check that blows up must not pass
            results.append(_unevaluated(requirement, f"{type(exc).__name__}: {exc}"))

    passed_count = sum(1 for item in results if item.passed)
    unevaluated = sum(1 for item in results if not item.evaluated)
    return RequirementReport(
        assembly_id=assembly.id,
        passed=all(item.passed for item in results),
        total=len(results),
        passed_count=passed_count,
        failed_count=len(results) - passed_count,
        unevaluated_count=unevaluated,
        results=results,
    )


__all__ = [
    "CHECKS",
    "Requirement",
    "RequirementKind",
    "RequirementReport",
    "RequirementResult",
    "add_requirement",
    "check_requirements",
    "get_requirements",
    "remove_requirement",
    "set_requirements",
]
