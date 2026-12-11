"""Assembly traveler, work instructions, and bring-up tests (Part 7).

Turns the build sequence into a hashed shop traveler:

* work instructions with torque (declared only), adhesives (``missing``
  unless specified), and inspection steps
* bring-up procedures derived from the live design: continuity, joint ROM,
  free-base hold, limit-switch trip
* sequence integrity — skipped mates / fasteners missing from the traveler
  fail; sensor tests with ``calibration=missing`` are ``unevaluated``, never
  a silent pass

Does not invent torque tables, adhesive cure schedules, or sensor calibration.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .sequence import BuildPlan, plan_build

EvidenceStatus = Literal["declared", "estimated", "missing"]
TestStatus = Literal["pass", "fail", "unevaluated", "not_applicable"]


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class TorqueSpec(BaseModel):
    """Declared install torque for one fastener instance."""

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    torque_nm: float | None = None
    status: EvidenceStatus = "missing"
    source: str = ""
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class AdhesiveSpec(BaseModel):
    """Adhesive callout — never invented."""

    model_config = ConfigDict(extra="forbid")

    step: int | None = None
    subject: str = ""
    product: str = ""
    status: EvidenceStatus = "missing"
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class WorkInstruction(BaseModel):
    """One traveler step with shop-facing fields."""

    model_config = ConfigDict(extra="forbid")

    step: int
    title: str
    instances: list[str] = Field(default_factory=list)
    parts: list[str] = Field(default_factory=list)
    fasteners: list[str] = Field(default_factory=list)
    torque: list[TorqueSpec] = Field(default_factory=list)
    adhesives: list[AdhesiveSpec] = Field(default_factory=list)
    inspections: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class BringUpTest(BaseModel):
    """One bring-up / deployment check derived from the design."""

    model_config = ConfigDict(extra="forbid")

    id: str
    kind: str
    status: TestStatus = "unevaluated"
    subject: str = ""
    detail: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)
    recovery_options: list[str] = Field(default_factory=list)

    @property
    def passed(self) -> bool:
        return self.status == "pass"

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["passed"] = self.passed
        return payload


class TravelerFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    passed: bool
    subject: str = ""
    detail: str = ""
    recovery_options: list[str] = Field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class AssemblyTravelerPackage(BaseModel):
    """Hashed assembly traveler + bring-up suite."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.assembly_traveler.v1"
    assembly_id: str = ""
    passed: bool = False
    applicable: bool = True
    work_instructions: list[WorkInstruction] = Field(default_factory=list)
    bring_up_tests: list[BringUpTest] = Field(default_factory=list)
    bringup_requirements: list[dict[str, Any]] = Field(default_factory=list)
    findings: list[TravelerFinding] = Field(default_factory=list)
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    fidelity: str = "estimated"
    physical_validation: bool = False
    artifact_sha256: str = ""
    not_included: list[str] = Field(
        default_factory=lambda: [
            "invented torque tables / lubricant schedules",
            "adhesive cure chemistry",
            "calibrated sensor pass without evidence",
            "human time estimates as verified claims",
        ]
    )
    note: str = (
        "Traveler and bring-up tests are process artifacts from the verified "
        "mate/build sequence. Sensor checks stay unevaluated while calibration "
        "is missing."
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload

    def to_markdown(self) -> str:
        lines = [
            f"# Assembly traveler — {self.assembly_id}",
            "",
            self.note,
            "",
            "## Work instructions",
            "",
        ]
        for step in self.work_instructions:
            lines.append(f"### Step {step.step}. {step.title}")
            lines.append("")
            for part in step.parts:
                lines.append(f"- Fit **{part}**")
            for fastener in step.fasteners:
                lines.append(f"- Fasten with **{fastener}**")
            for torque in step.torque:
                if torque.status == "declared" and torque.torque_nm is not None:
                    lines.append(
                        f"- Torque `{torque.instance_id}` to "
                        f"**{torque.torque_nm:g} N·m** ({torque.source or 'declared'})"
                    )
                else:
                    lines.append(
                        f"- Torque `{torque.instance_id}`: **missing** "
                        "(do not invent a value)"
                    )
            for adhesive in step.adhesives:
                if adhesive.status == "declared" and adhesive.product:
                    lines.append(f"- Adhesive: **{adhesive.product}**")
                else:
                    lines.append("- Adhesive: **missing** (none specified)")
            for inspection in step.inspections:
                lines.append(f"- Inspect: {inspection}")
            for note in step.notes:
                lines.append(f"- Note: {note}")
            lines.append("")
        lines += ["## Bring-up tests", ""]
        for test in self.bring_up_tests:
            mark = {
                "pass": "PASS",
                "fail": "FAIL",
                "unevaluated": "n/a",
                "not_applicable": "n/a",
            }.get(test.status, test.status)
            lines.append(
                f"- [{mark}] `{test.id}` ({test.kind}) — {test.detail}"
            )
        lines += ["", f"artifact_sha256: `{self.artifact_sha256}`", ""]
        return "\n".join(lines)


def _is_bolt_pattern(assembly: Assembly, identifier: str) -> bool:
    """Whether ``identifier`` names a bolt pattern derived from the geometry."""

    from .fasteners import get_fastener_schedule

    schedule = get_fastener_schedule(assembly)
    if schedule is None:
        from .fasteners import fastener_schedule

        try:
            schedule = fastener_schedule(assembly)
        except (ValueError, KeyError):
            return False
    return any(
        item.get("id") == identifier for item in schedule.get("patterns", [])
    )


@gated("assembly_traveler.set_fastener_torque")
def set_fastener_torque(
    assembly: Assembly,
    instance_id: str,
    torque_nm: float,
    *,
    source: str = "declared",
    note: str = "",
) -> TorqueSpec:
    """Declare install torque for one fastener or bolt pattern.

    ``instance_id`` is either a placed fastener instance or a bolt-pattern id
    from :func:`physical_agent.hardware.fasteners.fastener_schedule` — the
    pattern being the real joint, since a four-bolt flange gets one torque and
    not four. Binding to a pattern is what makes this callable at all on a
    design whose fasteners are derived from hole features rather than placed by
    hand: there was no instance id to name.
    """

    if torque_nm <= 0 or not isinstance(torque_nm, (int, float)):
        raise ValueError("torque_nm must be a positive number")
    if not _is_bolt_pattern(assembly, instance_id):
        try:
            instance = assembly.instance(instance_id)
        except KeyError as exc:
            raise KeyError(
                f"unknown instance or bolt pattern {instance_id!r}; call "
                "fastener_schedule to list the patterns derived from the "
                "design's holes"
            ) from exc
        if instance.part.category != "fastener":
            raise ValueError(f"{instance_id!r} is not a fastener")
    spec = TorqueSpec(
        instance_id=instance_id,
        torque_nm=float(torque_nm),
        status="declared",
        source=source,
        note=note,
    )
    raw = assembly.parameter_records.get("fastener_torque")
    records: dict[str, Any] = dict(raw) if isinstance(raw, dict) else {}
    records[instance_id] = spec.as_dict()
    assembly.parameter_records["fastener_torque"] = records
    return spec


@gated("assembly_traveler.set_adhesive")
def set_adhesive(
    assembly: Assembly,
    *,
    subject: str,
    product: str,
    step: int | None = None,
    note: str = "",
) -> AdhesiveSpec:
    """Declare an adhesive callout on the traveler."""

    if not product.strip():
        raise ValueError("adhesive product must be non-empty when declared")
    spec = AdhesiveSpec(
        step=step,
        subject=subject,
        product=product.strip(),
        status="declared",
        note=note,
    )
    raw = assembly.parameter_records.get("adhesives")
    items: list[dict[str, Any]] = list(raw) if isinstance(raw, list) else []
    items.append(spec.as_dict())
    assembly.parameter_records["adhesives"] = items
    return spec


def get_fastener_torques(assembly: Assembly) -> dict[str, TorqueSpec]:
    found: dict[str, TorqueSpec] = {}
    raw = assembly.parameter_records.get("fastener_torque")
    if isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, dict):
                found[str(key)] = TorqueSpec.model_validate(
                    {**value, "instance_id": value.get("instance_id") or key}
                )
    for instance in assembly.instances:
        if instance.part.category != "fastener":
            continue
        params = instance.part.parameters or {}
        if "install_torque_nm" in params and params["install_torque_nm"] is not None:
            found[instance.instance_id] = TorqueSpec(
                instance_id=instance.instance_id,
                torque_nm=float(params["install_torque_nm"]),
                status="declared",
                source="part.parameters.install_torque_nm",
            )
        elif instance.instance_id not in found:
            found[instance.instance_id] = TorqueSpec(
                instance_id=instance.instance_id,
                status="missing",
            )
    return found


def get_adhesives(assembly: Assembly) -> list[AdhesiveSpec]:
    raw = assembly.parameter_records.get("adhesives")
    if not isinstance(raw, list):
        return []
    return [
        AdhesiveSpec.model_validate(item) for item in raw if isinstance(item, dict)
    ]


def _sequence_findings(
    assembly: Assembly, plan: BuildPlan
) -> list[TravelerFinding]:
    findings: list[TravelerFinding] = []
    sequenced = {name for step in plan.steps for name in step.instances}
    mated_children = {mate.child for mate in assembly.mates}

    for instance in assembly.instances:
        iid = instance.instance_id
        if iid not in sequenced:
            findings.append(
                TravelerFinding(
                    code="skipped_instance",
                    passed=False,
                    subject=iid,
                    detail=f"instance {iid!r} is not in the build sequence",
                    recovery_options=[
                        "ensure every placed instance appears in plan_build waves"
                    ],
                )
            )
        if instance.part.category == "fastener" and iid not in mated_children:
            findings.append(
                TravelerFinding(
                    code="missing_fastener_in_sequence",
                    passed=False,
                    subject=iid,
                    detail=(
                        f"fastener {iid!r} is placed but not mated into the "
                        "assembly graph — traveler cannot schedule install"
                    ),
                    recovery_options=[
                        "mate the fastener to its clearance hole before claiming "
                        "the traveler is complete"
                    ],
                )
            )

    for mate in assembly.mates:
        if mate.child not in sequenced or mate.parent not in sequenced:
            findings.append(
                TravelerFinding(
                    code="skipped_mate",
                    passed=False,
                    subject=f"{mate.parent}->{mate.child}",
                    detail=(
                        f"mate {mate.parent!r}→{mate.child!r} references an "
                        "instance missing from the traveler sequence"
                    ),
                    recovery_options=[
                        "include both mate endpoints in the build sequence"
                    ],
                )
            )

    skips = assembly.parameter_records.get("traveler_skips")
    if isinstance(skips, list):
        for item in skips:
            subject = str(item)
            findings.append(
                TravelerFinding(
                    code="skipped_mate" if "->" in subject else "skipped_instance",
                    passed=False,
                    subject=subject,
                    detail=f"declared traveler_skips entry {subject!r}",
                    recovery_options=["remove traveler_skips or restore the step"],
                )
            )

    if not findings:
        findings.append(
            TravelerFinding(
                code="sequence_complete",
                passed=True,
                detail=(
                    f"{len(plan.steps)} step(s), {len(sequenced)} instance(s), "
                    f"{len(assembly.mates)} mate(s) covered"
                ),
            )
        )
    return findings


def _work_instructions(
    assembly: Assembly, plan: BuildPlan
) -> list[WorkInstruction]:
    torques = get_fastener_torques(assembly)
    adhesives = get_adhesives(assembly)
    lookup = {item.instance_id: item for item in assembly.instances}
    instructions: list[WorkInstruction] = []
    for step in plan.steps:
        fastener_ids = [
            name
            for name in step.instances
            if name in lookup and lookup[name].part.category == "fastener"
        ]
        step_torques = [
            torques.get(
                name,
                TorqueSpec(instance_id=name, status="missing"),
            )
            for name in fastener_ids
        ]
        step_adhesives = [
            item
            for item in adhesives
            if item.step == step.step
            or (item.step is None and item.subject in step.instances)
        ]
        if not step_adhesives and any(
            lookup[name].part.category != "fastener" for name in step.instances
        ):
            step_adhesives = [
                AdhesiveSpec(
                    step=step.step,
                    subject=step.instances[0] if step.instances else "",
                    status="missing",
                    note="no adhesive declared for this step",
                )
            ]
        inspections = [
            f"Confirm fit of {name}" for name in step.instances[:3]
        ]
        if fastener_ids:
            inspections.append(
                "Confirm fastener seating"
                + (
                    " and declared torque"
                    if any(t.status == "declared" for t in step_torques)
                    else " (torque evidence missing)"
                )
            )
        instructions.append(
            WorkInstruction(
                step=step.step,
                title=step.title,
                instances=list(step.instances),
                parts=list(step.parts),
                fasteners=list(step.fasteners),
                torque=step_torques,
                adhesives=step_adhesives,
                inspections=inspections,
                notes=list(step.notes),
            )
        )
    return instructions


def _bring_up_tests(assembly: Assembly) -> list[BringUpTest]:
    tests: list[BringUpTest] = []

    try:
        from .electrical import analyse_electrical, electrical_spec

        roles = [
            item.instance_id
            for item in assembly.instances
            if electrical_spec(item.part)
        ]
        if roles:
            report = analyse_electrical(assembly)
            tests.append(
                BringUpTest(
                    id="bringup_continuity",
                    kind="continuity",
                    status="pass" if report.passed else "fail",
                    detail=(
                        "electrical nets continuous / budgeted"
                        if report.passed
                        else f"electrical findings: {len(report.findings)}"
                    ),
                    evidence={
                        "unconnected": list(report.unconnected),
                        "demand_a": report.demand_a,
                    },
                    recovery_options=(
                        []
                        if report.passed
                        else ["connect every electrical role; fix overload/drop"]
                    ),
                )
            )
        else:
            tests.append(
                BringUpTest(
                    id="bringup_continuity",
                    kind="continuity",
                    status="not_applicable",
                    detail="no electrical roles declared",
                )
            )
    except Exception as exc:  # pragma: no cover - defensive
        tests.append(
            BringUpTest(
                id="bringup_continuity",
                kind="continuity",
                status="unevaluated",
                detail=f"continuity check error: {exc}",
            )
        )

    joints = [mate for mate in assembly.mates if mate.joint != "fixed"]
    if not joints:
        tests.append(
            BringUpTest(
                id="bringup_joint_rom",
                kind="joint_rom",
                status="not_applicable",
                detail="no movable joints declared",
            )
        )
    else:
        incomplete = [
            mate.child
            for mate in joints
            if mate.limits is None
            or len(mate.limits) < 2
            or mate.limits[0] is None
            or mate.limits[1] is None
        ]
        if incomplete:
            tests.append(
                BringUpTest(
                    id="bringup_joint_rom",
                    kind="joint_rom",
                    status="fail",
                    subject=",".join(incomplete),
                    detail=f"joints missing declared limits: {incomplete}",
                    recovery_options=["declare joint limits on each movable mate"],
                )
            )
        else:
            span = sum(
                float(mate.limits[1]) - float(mate.limits[0]) for mate in joints
            )
            tests.append(
                BringUpTest(
                    id="bringup_joint_rom",
                    kind="joint_rom",
                    status="pass",
                    detail=(
                        f"{len(joints)} joint(s) with declared ROM; "
                        f"total span {span:.4g}"
                    ),
                    evidence={"joint_count": len(joints), "total_span": span},
                )
            )

    if not getattr(assembly, "free_standing", False):
        tests.append(
            BringUpTest(
                id="bringup_free_base_hold",
                kind="free_base_hold",
                status="not_applicable",
                detail="assembly is not free_standing",
            )
        )
    else:
        hold = assembly.parameter_records.get("free_base_hold")
        if isinstance(hold, dict) and hold.get("passed") is True:
            tests.append(
                BringUpTest(
                    id="bringup_free_base_hold",
                    kind="free_base_hold",
                    status="pass",
                    detail="prior free_base_hold record passed",
                    evidence={
                        "artifact": hold.get("artifact_sha256") or hold.get("source")
                    },
                )
            )
        elif isinstance(hold, dict) and hold.get("passed") is False:
            tests.append(
                BringUpTest(
                    id="bringup_free_base_hold",
                    kind="free_base_hold",
                    status="fail",
                    detail="prior free_base_hold record failed",
                    recovery_options=["re-run hold_configuration / judge_free_base"],
                )
            )
        else:
            tests.append(
                BringUpTest(
                    id="bringup_free_base_hold",
                    kind="free_base_hold",
                    status="unevaluated",
                    detail=(
                        "no free_base_hold evidence recorded; run "
                        "hold_configuration before claiming bring-up pass"
                    ),
                    recovery_options=[
                        "call hold_configuration then judge_free_base, or stamp "
                        "parameter_records['free_base_hold']"
                    ],
                )
            )

    from .sensing import observe_assembly_state

    observe = observe_assembly_state(assembly)
    limits = observe.get("limit_switches") or []
    if not limits:
        tests.append(
            BringUpTest(
                id="bringup_limit_switch_trip",
                kind="limit_switch_trip",
                status="not_applicable",
                detail="no limit_switch sensors declared",
            )
        )
    else:
        for reading in limits:
            calibration = str(reading.get("calibration") or "missing")
            instance_id = str(reading.get("instance_id") or "limit")
            if calibration == "missing":
                tests.append(
                    BringUpTest(
                        id=f"bringup_limit_switch_trip:{instance_id}",
                        kind="limit_switch_trip",
                        status="unevaluated",
                        subject=instance_id,
                        detail=(
                            "limit-switch trip cannot run: sensor calibration "
                            "is missing"
                        ),
                        evidence=dict(reading),
                        recovery_options=[
                            "supply calibrated trip evidence before claiming "
                            "bring-up pass for this switch"
                        ],
                    )
                )
            elif reading.get("tripped") is True:
                tests.append(
                    BringUpTest(
                        id=f"bringup_limit_switch_trip:{instance_id}",
                        kind="limit_switch_trip",
                        status="pass",
                        subject=instance_id,
                        detail=(
                            "limit switch trip observed under declared calibration"
                        ),
                        evidence=dict(reading),
                    )
                )
            else:
                tests.append(
                    BringUpTest(
                        id=f"bringup_limit_switch_trip:{instance_id}",
                        kind="limit_switch_trip",
                        status="fail",
                        subject=instance_id,
                        detail="limit switch did not trip at declared pose",
                        evidence=dict(reading),
                        recovery_options=["adjust trip_pose or joint command"],
                    )
                )

    return tests


@gated("physical_agent.hardware.assembly_traveler.bringup_checklist")
def bringup_checklist(assembly: Assembly) -> list[dict[str, Any]]:
    """Morphology-neutral bring-up requirements derived from the design."""

    from .electrical import electrical_spec
    from .requirements import Requirement

    items: list[Requirement] = []
    if any(electrical_spec(item.part) for item in assembly.instances):
        items.append(
            Requirement(
                id="bringup_continuity",
                kind="power_budget",
                note="bring-up continuity / power budget",
            )
        )
    joints = [mate for mate in assembly.mates if mate.joint != "fixed"]
    for mate in joints:
        if mate.limits and mate.limits[0] is not None and mate.limits[1] is not None:
            span = float(mate.limits[1]) - float(mate.limits[0])
            items.append(
                Requirement(
                    id=f"bringup_rom_{mate.child}",
                    kind="joint_travel_min",
                    value=span * 0.99,
                    subject=mate.child,
                    note="bring-up joint ROM",
                )
            )
    if getattr(assembly, "free_standing", False):
        items.append(
            Requirement(
                id="bringup_floating_base_holds",
                kind="floating_base_holds",
                note="bring-up free-base hold",
            )
        )
    items.append(
        Requirement(
            id="bringup_fastener_access",
            kind="fastener_access",
            note="bring-up fastener access from traveler sequence",
        )
    )
    return [item.as_dict() for item in items]


@gated("physical_agent.hardware.assembly_traveler.seed_bringup_requirements")
def seed_bringup_requirements(
    assembly: Assembly, *, replace: bool = False
) -> list[dict[str, Any]]:
    """Attach bring-up checklist kinds onto the assembly requirements."""

    from .requirements import Requirement, get_requirements, set_requirements

    checklist = bringup_checklist(assembly)
    if replace:
        set_requirements(
            assembly, [Requirement.model_validate(item) for item in checklist]
        )
        return checklist
    existing = {item.id: item for item in get_requirements(assembly)}
    for item in checklist:
        existing[item["id"]] = Requirement.model_validate(item)
    set_requirements(assembly, list(existing.values()))
    return checklist


@gated("assembly_traveler.build_assembly_traveler")
def build_assembly_traveler(
    assembly: Assembly,
    *,
    require_bringup_pass: bool = False,
) -> AssemblyTravelerPackage:
    """Build the hashed traveler + bring-up package for an assembly."""

    if not assembly.instances:
        package = AssemblyTravelerPackage(
            assembly_id=getattr(assembly, "id", "") or "",
            passed=True,
            applicable=False,
            findings=[
                TravelerFinding(
                    code="traveler_vacuous",
                    passed=True,
                    detail="no instances; traveler vacuous",
                )
            ],
        )
        hashed = package.as_dict()
        package.artifact_sha256 = hashed["artifact_sha256"]
        return package

    plan = plan_build(assembly)
    findings = _sequence_findings(assembly, plan)
    instructions = _work_instructions(assembly, plan)
    tests = _bring_up_tests(assembly)
    checklist = bringup_checklist(assembly)

    for item in plan.access_findings:
        if not item.accessible:
            findings.append(
                TravelerFinding(
                    code="fastener_buried",
                    passed=False,
                    subject=item.instance_id,
                    detail=item.detail,
                    recovery_options=[
                        "reorder the build so the fastener is reachable"
                    ],
                )
            )

    sequence_failing = [item for item in findings if not item.passed]
    bringup_blocking = [
        test
        for test in tests
        if test.status in {"fail", "unevaluated"} and require_bringup_pass
    ]
    causes = [
        f"{item.code}:{item.subject or 'traveler'}" for item in sequence_failing
    ]
    recovery = list(
        dict.fromkeys(
            opt for item in sequence_failing for opt in item.recovery_options
        )
    )
    if require_bringup_pass:
        for test in bringup_blocking:
            causes.append(f"bringup_{test.status}:{test.id}")
            recovery.extend(test.recovery_options)
            findings.append(
                TravelerFinding(
                    code=f"bringup_{test.status}",
                    passed=False,
                    subject=test.id,
                    detail=test.detail,
                    recovery_options=list(test.recovery_options),
                )
            )

    package = AssemblyTravelerPackage(
        assembly_id=getattr(assembly, "id", "") or "",
        passed=not sequence_failing and not bringup_blocking,
        applicable=True,
        work_instructions=instructions,
        bring_up_tests=tests,
        bringup_requirements=checklist,
        findings=findings,
        causes=list(dict.fromkeys(causes)),
        recovery_options=list(dict.fromkeys(recovery)),
    )
    hashed = package.as_dict()
    package.artifact_sha256 = hashed["artifact_sha256"]
    assembly.parameter_records["assembly_traveler"] = {
        "artifact_sha256": package.artifact_sha256,
        "passed": package.passed,
        "step_count": len(instructions),
        "bringup_count": len(tests),
        "causes": package.causes,
    }
    return package


@gated("assembly_traveler.write_traveler_package")
def write_traveler_package(
    assembly: Assembly,
    output_dir: str | Path,
    *,
    require_bringup_pass: bool = False,
) -> dict[str, Any]:
    """Write traveler.md / traveler.json under ``output_dir``."""

    package = build_assembly_traveler(
        assembly, require_bringup_pass=require_bringup_pass
    )
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    markdown_path = root / "traveler.md"
    manifest_path = root / "traveler.json"
    payload = package.as_dict()
    markdown_path.write_text(package.to_markdown(), encoding="utf-8")
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return {
        "output_dir": str(root.resolve()),
        "written_files": ["traveler.md", "traveler.json"],
        "package": payload,
    }


__all__ = [
    "AdhesiveSpec",
    "AssemblyTravelerPackage",
    "BringUpTest",
    "TorqueSpec",
    "TravelerFinding",
    "WorkInstruction",
    "bringup_checklist",
    "build_assembly_traveler",
    "get_adhesives",
    "get_fastener_torques",
    "seed_bringup_requirements",
    "set_adhesive",
    "set_fastener_torque",
    "write_traveler_package",
]
