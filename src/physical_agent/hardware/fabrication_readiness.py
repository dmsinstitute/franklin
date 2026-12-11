"""Fabrication readiness contract — gates, not slogans.

``build_ready`` (shop kit) means BOM lines resolve to buy or make.
``fab_ready`` means every Part-0 gate passes with hashed evidence. Kit
completeness alone never implies fabrication readiness, locomotion, or
physical validation.

Gates (morphology-neutral):

* ``kit_complete`` — every BOM line is ``designation`` or ``fabricate``
* ``interfaces_closed`` — declared electrical roles are wired; clearance-hole
  ports on non-fastener parts are mated (or explicitly allowed)
* ``exports_present`` — fabricate-class instances have recorded export hashes;
  display-only / non-boolean holes are ``geometry_process_gap``
* ``evidence_status`` — placed drives do not leave continuous torque ``missing``
  when the contract requires continuous evidence (default: require it)
* ``process_complete`` — a ``fab_process`` record with steps is present; declared
  printability failures block the gate
* ``packaging_closed`` — every movable tree joint has a drive stack that passes
  joint-module packaging (mount, envelope, cable exit, fastener access);
  vacuous only when there are no movable joints
* ``harness_closed`` — connectors/pin maps/loom cut list; overload and gender
  mismatch always fail; AWG/pin maps required when electrical roles or drive
  stacks exist (unless the contract softens them)
* ``structural_closed`` — load-bearing frames need deflection/buckling/(shear)
  pass, attached hashed FEA, or an explicit hashed waiver — never silent
* ``power_closed`` — machine-scale rails / duty / PSU budget; peak overload and
  mixed-voltage-without-converter always fail; continuous duty auto-required
  for free-standing assemblies with drives or drive stacks
* ``traveler_closed`` — assembly traveler + bring-up package; skipped mates /
  unmated fasteners always fail; bring-up pass auto-required for free-standing
  assemblies that also have movable joints or drives (furniture stays soft)
* ``release_detail_closed`` — opt-in detailed-CAD release: revisioned STEP,
  manufacturing-detail drawing, mated-interface coverage, tolerances, and
  structural evidence for author-declared load-bearing parts

Locomotion, WBC, and validated plant ID are out of scope for these gates.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly
from .sourcing import bom_completeness

GateId = Literal[
    "kit_complete",
    "interfaces_closed",
    "exports_present",
    "evidence_status",
    "process_complete",
    "packaging_closed",
    "harness_closed",
    "structural_closed",
    "power_closed",
    "traveler_closed",
    "supply_closed",
    "dfm_closed",
    "release_detail_closed",
]

DEFAULT_GATES: tuple[GateId, ...] = (
    "kit_complete",
    "interfaces_closed",
    "exports_present",
    "evidence_status",
    "process_complete",
    "packaging_closed",
    "harness_closed",
    "structural_closed",
    "power_closed",
    "traveler_closed",
    "supply_closed",
    "dfm_closed",
)

#: Shop-buildable kit: buy/make BOM + exports + fab process + packaging.
#: Does not require harness/power/traveler/structural release or physical_validation.
SHOP_BUILDABLE_GATES: tuple[GateId, ...] = (
    "kit_complete",
    "interfaces_closed",
    "exports_present",
    "process_complete",
    "packaging_closed",
    "supply_closed",
    "dfm_closed",
)


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class FabReadyContract(BaseModel):
    """Which gates must pass for ``fab_ready``."""

    model_config = ConfigDict(extra="forbid")

    gates: list[GateId] = Field(default_factory=lambda: list(DEFAULT_GATES))
    #: Gates this design may pass with nothing to check. A table genuinely has
    #: no movable joints and a bracket genuinely has no power rails, so vacuity
    #: is sometimes the truth — but it has to be claimed, not inherited. Listing
    #: a gate here is a statement on the record that it is inapplicable to this
    #: machine; leaving it off means `fab_ready` will not rest on it.
    accepted_vacuous_gates: list[GateId] = Field(default_factory=list)
    #: When true, any drive with ``continuous_torque_status=missing`` fails
    #: ``evidence_status``. When false, that gap is reported but does not fail.
    require_continuous_evidence: bool = True
    #: Clearance-hole ports listed here (``instance.port``) are waived.
    allowed_open_holes: list[str] = Field(default_factory=list)
    #: When false, electrical role wiring is reported but does not fail
    #: ``interfaces_closed`` (shop kits can close mechanical mates first).
    require_electrical_interfaces: bool = True
    #: When false, separated mates (mesh gap > contact tolerance) are reported
    #: in evidence but do not fail ``interfaces_closed``. Joint modules often
    #: declare intentional stand-offs; full fab_ready still requires contact or
    #: an explicit spacer part.
    require_mate_contact: bool = True
    #: When true, power nets without declared AWG fail ``harness_closed``.
    require_power_awg: bool = False
    #: When true, connector instances without declared pin maps fail
    #: ``harness_closed``.
    require_pin_maps: bool = False
    #: When true (default), load-bearing assemblies must pass structural
    #: honesty or carry a hashed waiver. When false, failures are reported
    #: only.
    require_structural: bool = True
    #: When true, missing duty schedule / continuous capacity / drive
    #: continuous torque fails ``power_closed``. Peak PSU overload always fails.
    require_continuous_duty: bool = False
    #: When true, missing ``inrush_a`` on loads fails ``power_closed``.
    require_inrush: bool = False
    #: When true, bring-up tests that are ``fail`` or ``unevaluated`` (e.g.
    #: sensor calibration missing) fail ``traveler_closed``. Sequence gaps
    #: always fail. Free-standing assemblies also require bring-up pass
    #: (scoped auto-hardening) even when this flag is left false — unless
    #: ``auto_free_standing_bringup`` is set false after an explicit hold
    #: attempt (kit fab_close records tip/balance failure without inventing pass).
    require_bringup_pass: bool = False
    #: When false, free-standing multi-DoF kits do not auto-harden bring-up.
    #: Use only after recording free_base_hold evidence (pass or fail).
    auto_free_standing_bringup: bool = True
    #: Movable joint children listed here are waived from packaging coverage
    #: (explicit only — never a silent default).
    allowed_unpackaged_joints: list[str] = Field(default_factory=list)
    #: When true (default), fabricated parts with no DFM review fail
    #: ``dfm_closed``. Vacuous "passed" with never-screened parts is not a
    #: process screen.
    require_dfm_reviews: bool = True
    #: When true (default), placed instances never checked for supply risk fail
    #: ``supply_closed``. An unchecked part is not an available one.
    require_supply_checks: bool = True

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def shop_buildable_contract() -> FabReadyContract:
    """Contract for a shop kit: mechanical interfaces, exports, process.

    Electrical nets, harness, power architecture, traveler, and structural FEA
    remain open under full ``fab_ready`` — they are not silently waived here;
    they are simply outside the shop-kit gate set.

    Supply/DFM reviews stay soft here: shop-buildable means buy/make BOM and
    geometric process records, not a completed obsolescence or DFM audit.
    Full ``fab_ready`` still requires those reviews by default.

    Because those two checks are deliberately switched off, this contract also
    *claims their vacuity on the record*. Turning a requirement off is a
    statement that the gate may not have run, and a shop kit accepting an
    unaudited supply chain should say so rather than leave it implicit in a
    boolean. Without the claim the gates go vacuous and block ``fab_ready``,
    which is the correct default for everything that has not made this choice
    explicitly.
    """

    return FabReadyContract(
        gates=list(SHOP_BUILDABLE_GATES),
        require_continuous_evidence=False,
        require_electrical_interfaces=False,
        require_mate_contact=False,
        require_structural=False,
        require_continuous_duty=False,
        require_bringup_pass=False,
        require_dfm_reviews=False,
        require_supply_checks=False,
        accepted_vacuous_gates=["supply_closed", "dfm_closed"],
    )


class GateResult(BaseModel):
    """One named readiness gate."""

    model_config = ConfigDict(extra="forbid")

    id: GateId
    passed: bool
    evaluated: bool = True
    #: Passed because there was nothing to check, not because something was
    #: verified. Recorded as a field rather than an evidence note because a
    #: caller has to be able to see it: an agent designing a folding-arm
    #: quadcopter got `fab_ready=True` while `packaging_closed` read "no movable
    #: joints; packaging vacuous" and `structural_closed` read "no load-bearing
    #: scope" — on a 2.3 kg airframe with hinges in the requirements. Two of the
    #: twelve gates had nothing to check, and the summary said the machine was
    #: ready to build.
    #:
    #: Do not set this by hand in new gates. Report ``examined`` instead and let
    #: vacuity be derived — see below.
    vacuous: bool = False
    #: How many subjects the gate actually inspected: drives checked, joints
    #: packaged, parts screened, exports hashed.
    #:
    #: This exists because the hand-set ``vacuous`` flag does not scale. It was
    #: added after the folding-arm quadcopter incident and applied to the two
    #: gates that failed that day; seven of the twelve never set it at all, so
    #: `evidence_status` could report "no drives or drive stacks declared",
    #: pass, and never be flagged — on a quadcopter, whose motors *are* its
    #: drives. The bug was not in those runners. It was that vacuity was
    #: opt-in, so every new gate is one forgetful author away from handing out
    #: a free tick.
    #:
    #: Reporting a count makes it opt-out: a gate that examined nothing is
    #: vacuous whether or not its author thought about it.
    examined: int | None = None
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    detail: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _derive_vacuity(self) -> "GateResult":
        """A gate must say what it looked at, or say it is exempt.

        Enforced rather than documented. A new gate that reports neither
        ``examined`` nor an explicit ``vacuous`` cannot be constructed, so the
        failure mode that produced this field cannot recur by omission.
        """

        if self.examined is None and not self.vacuous and self.passed:
            raise ValueError(
                f"gate {self.id!r} passed without reporting how many subjects "
                "it examined. Set examined=<count> so vacuity can be derived, "
                "or vacuous=True if it genuinely had nothing to check. A gate "
                "that cannot say what it inspected cannot be trusted to have "
                "inspected anything"
            )
        if self.examined is not None and self.examined < 0:
            raise ValueError(f"gate {self.id!r} reports a negative examined count")
        if self.passed and self.examined == 0:
            object.__setattr__(self, "vacuous", True)
        return self

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class FabricationReadinessReport(BaseModel):
    """Hashed fab-ready verdict for an assembly or subsystem."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.fabrication_readiness.v1"
    assembly_id: str = ""
    subsystem: str = ""
    fab_ready: bool = False
    #: Gates that passed because there was nothing to check. Not failures, but
    #: not evidence either — `fab_ready` does not rest on them.
    vacuous_gates: list[str] = Field(default_factory=list)
    #: Kit / shopping completeness only — never promoted to fab_ready.
    build_ready: bool = False
    gates: list[GateResult] = Field(default_factory=list)
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    contract: FabReadyContract = Field(default_factory=FabReadyContract)
    fidelity: str = "estimated"
    physical_validation: bool = False
    artifact_sha256: str = ""
    note: str = (
        "fab_ready is fabrication/process completeness for a subsystem. "
        "It is not locomotion qualification, walking, WBC, or physical "
        "validation of the plant."
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload


def get_fab_ready_contract(assembly: Assembly) -> FabReadyContract:
    record = assembly.parameter_records.get("fab_ready_contract")
    if isinstance(record, dict):
        return FabReadyContract.model_validate(record)
    return FabReadyContract()


@gated("fabrication_readiness.set_fab_ready_contract")
def set_fab_ready_contract(assembly: Assembly, contract: FabReadyContract) -> None:
    assembly.parameter_records["fab_ready_contract"] = contract.as_dict()


def _kit_complete(assembly: Assembly) -> GateResult:
    completeness = bom_completeness(assembly)
    missing = [item.part_id for item in completeness.missing]
    passed = completeness.complete and len(completeness.lines) > 0
    causes = [f"bom_line_missing:{part_id}" for part_id in missing]
    if len(completeness.lines) == 0:
        causes.append("bom_empty")
    return GateResult(
        id="kit_complete",
        passed=passed,
        # BOM lines are what this gate is about; zero lines is an empty kit.
        examined=len(completeness.lines),
        causes=causes,
        recovery_options=(
            ["resolve every BOM line to a designation or fabricate path"] if causes else []
        ),
        detail=completeness.summary(),
        evidence={
            "counts": completeness.counts,
            "missing": missing,
            "line_count": len(completeness.lines),
        },
    )


def _mated_ports(assembly: Assembly) -> set[str]:
    used: set[str] = set()
    for mate in assembly.mates:
        used.add(f"{mate.parent}.{mate.parent_port}")
        used.add(f"{mate.child}.{mate.child_port}")
    return used


def _is_harness_bag_part(instance: Any) -> bool:
    """Connectors/drivers/PSU/spacers may sit in the kit bag without a tree mate."""

    from .electrical import electrical_spec

    category = str(getattr(getattr(instance, "part", None), "category", "") or "")
    builder = str(
        (getattr(getattr(instance, "part", None), "parameters", {}) or {}).get("builder")
        or ""
    )
    role = str(electrical_spec(getattr(instance, "part", None)).get("role") or "")
    return (
        category == "electrical"
        or builder
        in {
            "electrical_connector",
            "power_supply",
            "stepper_driver",
            "battery_pack",
            "declared_mate_spacer",
        }
        or role in {"driver", "source", "controller"}
    )


def _interfaces_closed(assembly: Assembly, contract: FabReadyContract) -> GateResult:
    causes: list[str] = []
    recovery: list[str] = []
    evidence: dict[str, Any] = {}
    allowed = set(contract.allowed_open_holes)

    mated = _mated_ports(assembly)
    open_holes: list[str] = []
    for instance in assembly.instances:
        category = str(getattr(instance.part, "category", "") or "")
        if category == "fastener" or _is_harness_bag_part(instance):
            continue
        for port in instance.part.ports:
            if port.kind != "clearance_hole":
                continue
            ref = f"{instance.instance_id}.{port.id}"
            if ref in allowed or ref in mated:
                continue
            open_holes.append(ref)
            causes.append(f"unmated_fastener_hole:{ref}")
    if open_holes:
        recovery.append(
            "mate each clearance hole to a fastener or list it on "
            "fab_ready_contract.allowed_open_holes"
        )
    evidence["open_clearance_holes"] = open_holes

    # A part in no mate at all is held in place by the document and nothing
    # else. It still appears on the BOM, still collides with the machine, and
    # still gets built -- the drivetrain used to leave a failed mount's plate
    # and motor sitting like this, and it placed the timing belt this way on
    # purpose. Two instances are enough to expect a connection between them.
    # Harness-bag electrical parts are exempt: nets/connectors close them.
    if len(assembly.instances) > 1:
        attached = {mate.child for mate in assembly.mates} | {
            mate.parent for mate in assembly.mates
        }
        loose = sorted(
            instance.instance_id
            for instance in assembly.instances
            if instance.instance_id not in attached and not _is_harness_bag_part(instance)
        )
        evidence["unattached_instances"] = loose
        evidence["harness_bag_unattached"] = sorted(
            instance.instance_id
            for instance in assembly.instances
            if instance.instance_id not in attached and _is_harness_bag_part(instance)
        )
        for instance_id in loose:
            causes.append(f"instance_not_mated:{instance_id}")
        if loose:
            recovery.append("mate every placed instance to the assembly, or remove it")

    # And a mate whose parts do not meet is a drawing of an assembly. Measured
    # here as well as at mate time, because a later edit can pull two parts
    # apart without either mate being touched. A tagged fabricate spacer that
    # touches both endpoints counts as bridging the stand-off (revolute joints
    # keep their kinematic mate; the spacer is sibling geometry).
    from .electrical import electrical_spec
    from .mating import MATE_CONTACT_TOLERANCE_M, contact_gap_m

    try:
        from .fab_close import mate_bridged_by_spacer
    except Exception:  # pragma: no cover - defensive import cycle guard
        mate_bridged_by_spacer = None  # type: ignore[assignment]

    try:
        placements = assembly.solve()
    except Exception:
        placements = None
    separated: list[dict[str, Any]] = []
    bridged: list[dict[str, Any]] = []
    if placements is not None:
        for mate in assembly.mates:
            child_id = str(getattr(mate, "child", "") or "")
            if child_id.startswith("spacer_"):
                continue
            try:
                child_inst = assembly.instance(mate.child)
            except Exception:
                child_inst = None
            child_cat = str(getattr(getattr(child_inst, "part", None), "category", "") or "")
            child_builder = str(
                (getattr(getattr(child_inst, "part", None), "parameters", {}) or {}).get(
                    "builder"
                )
                or ""
            )
            child_role = ""
            if child_inst is not None:
                child_role = str(electrical_spec(child_inst.part).get("role") or "")
            # Harness scaffolding seats connectors/drivers/PSU on the chassis;
            # AABB contact is not the fabrication claim for those parts.
            if (
                child_cat == "electrical"
                or child_builder
                in {
                    "electrical_connector",
                    "power_supply",
                    "stepper_driver",
                    "battery_pack",
                    "declared_mate_spacer",
                }
                or child_role in {"driver", "source", "controller"}
            ):
                continue
            try:
                gap = contact_gap_m(assembly, mate.child, mate.parent, placements)
            except Exception:
                continue
            if gap <= MATE_CONTACT_TOLERANCE_M:
                continue
            if mate_bridged_by_spacer is not None and mate_bridged_by_spacer(
                assembly, mate, placements
            ):
                bridged.append(
                    {
                        "child": mate.child,
                        "parent": mate.parent,
                        "gap_mm": round(gap * 1000, 2),
                    }
                )
                continue
            separated.append(
                {
                    "child": mate.child,
                    "parent": mate.parent,
                    "gap_mm": round(gap * 1000, 2),
                }
            )
            if contract.require_mate_contact:
                causes.append(f"mate_not_touching:{mate.child}->{mate.parent}")
    evidence["separated_mates"] = separated
    evidence["bridged_mates"] = bridged
    if separated and contract.require_mate_contact:
        recovery.append(
            "close the gap on each mate: change the offset, add the spacer or "
            "standoff that is really there, or move the mount"
        )
    elif separated:
        evidence["mate_contact_deferred"] = (
            "separated mates reported but not required by this fab contract "
            "(shop kit accepts declared joint stand-offs; fab_ready still needs "
            "contact or spacer geometry)"
        )
    elif bridged:
        evidence["mate_contact_bridged"] = (
            "separated mate AABBs bridged by tagged declared_mate_spacer geometry"
        )

    try:
        from .electrical import analyse_electrical, electrical_spec

        roles = {
            instance.instance_id: electrical_spec(instance.part)
            for instance in assembly.instances
            if electrical_spec(instance.part)
        }
        evidence["electrical_role_count"] = len(roles)
        evidence["electrical_required"] = bool(contract.require_electrical_interfaces)
        if roles:
            report = analyse_electrical(assembly)
            evidence["electrical_passed"] = report.passed
            evidence["electrical_unconnected"] = list(report.unconnected)
            if contract.require_electrical_interfaces:
                for instance_id in report.unconnected:
                    causes.append(f"electrical_unconnected:{instance_id}")
                for finding in report.findings:
                    if finding.passed or finding.code == "wire_gauge_missing":
                        continue
                    causes.append(f"electrical_{finding.code}:{finding.instance_id}")
                if (
                    any(
                        not finding.passed and finding.code != "wire_gauge_missing"
                        for finding in report.findings
                    )
                    or report.unconnected
                ):
                    recovery.append(
                        "connect every declared electrical role on a power/signal net "
                        "that reaches a supply (and driver when required)"
                    )
            else:
                evidence["electrical_deferred"] = (
                    "electrical roles present but not required by this fab contract "
                    "(shop kit closes mechanical mates first)"
                )
    except Exception as exc:  # pragma: no cover - defensive
        causes.append("electrical_analyse_unavailable")
        evidence["electrical_error"] = str(exc)
        recovery.append("fix electrical analysis so interface closure can run")

    causes = list(dict.fromkeys(causes))
    return GateResult(
        id="interfaces_closed",
        passed=not causes,
        # Mates plus declared electrical roles are the interfaces in question.
        examined=len(getattr(assembly, "mates", ()) or ())
        + len(evidence.get("electrical_roles") or ()),
        causes=causes,
        recovery_options=list(dict.fromkeys(recovery)),
        detail=("interfaces closed" if not causes else f"{len(causes)} open interface issue(s)"),
        evidence=evidence,
    )


def _fabricate_instances(assembly: Assembly) -> list[str]:
    from .sourcing import FABRICATED_CATEGORIES, FABRICATED_SOURCES

    found: list[str] = []
    for instance in assembly.instances:
        part = instance.part
        category = str(getattr(part, "category", "") or "")
        params = getattr(part, "parameters", {}) or {}
        builder = str(params.get("builder") or "")
        procurement = str(params.get("procurement") or "")
        if (
            category in FABRICATED_CATEGORIES
            or builder in FABRICATED_SOURCES
            or procurement == "fabricate"
        ):
            found.append(instance.instance_id)
    return found


def _exports_present(assembly: Assembly) -> GateResult:
    fabricate_ids = _fabricate_instances(assembly)
    exports = assembly.parameter_records.get("exports")
    export_map: dict[str, Any] = {}
    if isinstance(exports, dict):
        export_map = exports
    elif isinstance(exports, list):
        for item in exports:
            if isinstance(item, dict) and item.get("instance_id"):
                export_map[str(item["instance_id"])] = item

    missing: list[str] = []
    for instance_id in fabricate_ids:
        record = export_map.get(instance_id)
        if not isinstance(record, dict):
            missing.append(instance_id)
            continue
        has_hash = bool(
            record.get("stl_sha256") or record.get("step_sha256") or record.get("content_sha256")
        )
        if not has_hash:
            missing.append(instance_id)

    from .fab_records import geometry_process_gaps

    gaps = geometry_process_gaps(assembly)
    causes = [f"unexported_fabricate:{instance_id}" for instance_id in missing]
    for gap in gaps:
        causes.append(f"geometry_process_gap:{gap['instance_id']}")
    recovery: list[str] = []
    if missing:
        recovery.append(
            "export STEP/STL for each fabricate instance (parts mode or "
            "write_fabrication_package) so stl_sha256/step_sha256 is recorded"
        )
    if gaps:
        recovery.append(
            "use feature/machined B-rep with boolean holes, or remove hole ports "
            "that are only display insets (geometry_process_gap)"
        )

    return GateResult(
        id="exports_present",
        passed=not causes,
        # Nothing to fabricate means nothing to export: vacuous, not clean.
        examined=len(fabricate_ids),
        causes=list(dict.fromkeys(causes)),
        recovery_options=list(dict.fromkeys(recovery)),
        detail=(
            "no fabricate instances"
            if not fabricate_ids
            else (
                "all fabricate instances have export hashes and no geometry gaps"
                if not causes
                else (f"{len(missing)} missing export(s), {len(gaps)} geometry_process_gap(s)")
            )
        ),
        evidence={
            "fabricate_instances": fabricate_ids,
            "missing_exports": missing,
            "export_keys": sorted(export_map),
            "geometry_process_gaps": gaps,
        },
    )


def _evidence_status(assembly: Assembly, contract: FabReadyContract) -> GateResult:
    from .evidence import continuous_subjects_covered, get_qualification_profile
    from .joint_packaging import list_drive_stacks
    from .robotics import get_drives

    drives = get_drives(assembly)
    stacks = list_drive_stacks(assembly)
    ledger_covered = continuous_subjects_covered(assembly)
    missing_continuous = [
        item.joint
        for item in drives
        if (
            (item.continuous_torque_status == "missing" or item.continuous_torque_nm is None)
            and item.joint not in ledger_covered
        )
    ]
    causes: list[str] = []
    recovery: list[str] = []
    require = contract.require_continuous_evidence
    free_multi = bool(getattr(assembly, "free_standing", False) and (drives or stacks))
    # Continuous evidence stays under the contract flag (default True). Free-
    # standing multi-drive hardens power continuous-duty separately. Stacks
    # without drives still fail when continuous evidence is required.
    hard = bool(require)

    if hard and missing_continuous:
        for joint in missing_continuous:
            causes.append(f"continuous_torque_missing:{joint}")
        recovery.append(
            "supply manufacturer continuous_torque_nm on each drive, or "
            "attach_evidence kind=continuous_torque with content_sha256 "
            "(holding/stall is not continuous evidence)"
        )

    # Stacks without compiled drives (or with missing continuous on the stack
    # thermal_gap) must not vacuously pass evidence_status.
    if hard and stacks:
        drive_joints = {item.joint for item in drives}
        for stack in stacks:
            name = str(stack.get("name") or "stack")
            joint = str(stack.get("joint") or "")
            thermal = stack.get("thermal_gap") if isinstance(stack.get("thermal_gap"), dict) else {}
            stack_status = str(
                thermal.get("continuous_torque_status")
                or stack.get("continuous_torque_status")
                or "missing"
            )
            stack_nm = thermal.get("continuous_torque_nm")
            if stack_nm is None:
                stack_nm = stack.get("continuous_torque_nm")
            if joint and joint not in drive_joints and joint not in ledger_covered:
                causes.append(f"drive_ir_missing_for_stack:{name}")
                recovery.append(
                    "compile/bind drives for each declared drive stack before "
                    "claiming continuous evidence"
                )
            stack_covered = bool(joint and joint in ledger_covered)
            if (stack_status == "missing" or stack_nm is None) and not stack_covered:
                causes.append(f"continuous_torque_missing:{joint or name}")
                recovery.append(
                    "stamp manufacturer continuous_torque_nm on the actuator "
                    "or attach_evidence continuous_torque "
                    "(do not promote stall/holding to continuous)"
                )

    causes = list(dict.fromkeys(causes))
    recovery = list(dict.fromkeys(recovery))
    profile = get_qualification_profile(assembly)
    return GateResult(
        id="evidence_status",
        passed=not causes,
        # `examined` counts subjects the gate actually formed a judgement
        # about, not subjects that merely exist.
        #
        # Two ways this gate could pass without verifying anything, and both
        # were live. A quadcopter with no declared drives has no motors to
        # check — caught by the count being zero. Worse, a design whose
        # contract sets require_continuous_evidence=False has drives that are
        # inspected and then waved through: the old detail string read
        # "continuous evidence present" while every drive carried
        # continuous_torque_status="missing". That is `missing` promoting
        # itself to verified, which the evidence vocabulary forbids outright.
        #
        # So a drive only counts as examined when it actually carries
        # continuous evidence. Switch the requirement off and the gate goes
        # vacuous rather than clean, which is the truthful outcome: the check
        # did not run.
        examined=(
            len([item for item in drives if item.joint not in missing_continuous])
            + len(stacks)
        ),
        causes=causes,
        recovery_options=recovery,
        detail=(
            "no drives or drive stacks declared"
            if not drives and not stacks
            else (
                (
                    "continuous evidence present"
                    if not missing_continuous
                    else (
                        f"{len(missing_continuous)} drive(s) have no continuous "
                        "evidence; require_continuous_evidence=false so this was "
                        "reported, not verified"
                    )
                )
                if not causes
                else (
                    f"{len(causes)} continuous-evidence issue(s)"
                    + (" (required)" if hard else " (reported only)")
                )
            )
        ),
        evidence={
            "drive_count": len(drives),
            "stack_count": len(stacks),
            "missing_continuous_joints": missing_continuous,
            "ledger_covered_joints": sorted(ledger_covered),
            "qualification_profile": None if profile is None else profile.id,
            "require_continuous_evidence": require,
            "free_standing_multi_drive": free_multi,
            "effective_hard_continuous": hard,
        },
    )


def _process_complete(assembly: Assembly) -> GateResult:
    from .fab_records import printability_failures

    record = assembly.parameter_records.get("fab_process")
    if not isinstance(record, dict):
        return GateResult(
            id="process_complete",
            passed=False,
            causes=["fab_process_missing"],
            recovery_options=[
                "add parameter_records['fab_process'] with a non-empty steps list "
                "(or run write_fabrication_package to seed cut/print/hole steps)"
            ],
            detail="no fab_process record",
            evidence={},
        )
    steps = record.get("steps")
    if not isinstance(steps, list) or len(steps) == 0:
        return GateResult(
            id="process_complete",
            passed=False,
            causes=["fab_process_steps_empty"],
            recovery_options=["declare ordered assembly/fab steps under fab_process"],
            detail="fab_process present but steps empty",
            evidence={"keys": sorted(record)},
        )

    print_fails = printability_failures(assembly)
    causes = [f"printability_failed:{item['instance_id']}:{item['check']}" for item in print_fails]
    recovery: list[str] = []
    if print_fails:
        recovery.append(
            "adjust printed geometry or declared wall/overhang/bridge so "
            "check_printability passes before claiming fab_process complete"
        )
    status = str(record.get("status") or "declared")
    return GateResult(
        id="process_complete",
        passed=not causes,
        # Process steps are the subjects; a record with no steps has
        # already failed above, so this counts the declared steps.
        examined=len(steps),
        causes=causes,
        recovery_options=recovery,
        detail=(
            f"fab_process with {len(steps)} step(s) ({status})"
            if not causes
            else (f"fab_process present but {len(print_fails)} printability failure(s)")
        ),
        evidence={
            "step_count": len(steps),
            "status": status,
            "process_sha256": record.get("content_sha256")
            or _sha256({"steps": steps, "status": status}),
            "printability_failures": print_fails,
            "ops": sorted(
                {str(step.get("op")) for step in steps if isinstance(step, dict) and step.get("op")}
            ),
        },
    )


def _packaging_closed(assembly: Assembly, contract: FabReadyContract) -> GateResult:
    from .joint_packaging import (
        evaluate_joint_packaging,
        list_drive_stacks,
        list_movable_joints,
        packaged_joint_ids,
        routed_joint_ids,
    )

    movable = list_movable_joints(assembly)
    stacks = list_drive_stacks(assembly)
    if not movable:
        return GateResult(
            id="packaging_closed",
            passed=True,
            detail="no movable joints; packaging vacuous",
            evidence={"movable_joint_count": 0, "stack_count": 0, "vacuous": True},
            vacuous=True,
        )

    allowed = set(contract.allowed_unpackaged_joints)
    stack_covered = packaged_joint_ids(stacks)
    routed_covered = routed_joint_ids(assembly)
    # Prismatic joints with a robotics Drive IR are covered without a rotary
    # stack — linear axes declare actuation that way. Revolute still need a
    # mounted stack (drive alone is not packaging).
    from .robotics import get_drives

    driven = {item.joint for item in get_drives(assembly) if item.joint}
    prismatic_driven = {
        item["child"]
        for item in movable
        if item.get("joint") == "prismatic" and item["child"] in driven
    }
    covered = stack_covered | routed_covered | prismatic_driven
    unpackaged = [
        item["child"]
        for item in movable
        if item["child"] not in covered and item["child"] not in allowed
    ]
    causes: list[str] = []
    recovery: list[str] = []
    for child in unpackaged:
        causes.append(f"unpackaged_movable_joint:{child}")
    if unpackaged:
        recovery.append(
            "add_rotary_drive_stack / add_joint_module for each movable joint, "
            "or list the child on fab_ready_contract.allowed_unpackaged_joints"
        )

    packaging_causes: list[str] = []
    packaging_recovery: list[str] = []
    artifact = ""
    if stacks:
        report = evaluate_joint_packaging(assembly, stacks=stacks)
        packaging_causes = list(report.causes)
        packaging_recovery = list(report.recovery_options)
        artifact = report.artifact_sha256
        causes.extend(packaging_causes)
        recovery.extend(packaging_recovery)

    causes = list(dict.fromkeys(causes))
    recovery = list(dict.fromkeys(recovery))
    return GateResult(
        id="packaging_closed",
        passed=not causes,
        # Movable joints and drive stacks are what packaging is about.
        examined=len(movable) + len(stacks),
        causes=causes,
        recovery_options=recovery,
        detail=(
            f"{len(movable)} movable joint(s), {len(stacks)} stack(s) packaged"
            if not causes
            else f"{len(causes)} packaging failure(s) across "
            f"{len(movable)} movable joint(s) / {len(stacks)} stack(s)"
        ),
        evidence={
            "movable_joint_count": len(movable),
            "stack_count": len(stacks),
            "stack_covered_joints": sorted(stack_covered),
            "routed_tendon_joints": sorted(routed_covered),
            "prismatic_driven_joints": sorted(prismatic_driven),
            "unpackaged_joints": unpackaged,
            "allowed_unpackaged_joints": sorted(allowed),
            "artifact_sha256": artifact,
            "causes": causes,
        },
    )


def _harness_closed(assembly: Assembly, contract: FabReadyContract) -> GateResult:
    from .electrical import electrical_spec, get_nets
    from .harness import build_harness_package, list_connectors
    from .joint_packaging import list_drive_stacks

    roles = any(electrical_spec(item.part) for item in assembly.instances)
    connectors = list_connectors(assembly)
    nets = get_nets(assembly)
    stacks = list_drive_stacks(assembly)
    actuator_scope = bool(roles or stacks)
    if not roles and not connectors and not nets and not stacks:
        return GateResult(
            id="harness_closed",
            passed=True,
            detail=("no electrical roles, nets, connectors, or drive stacks; harness vacuous"),
            evidence={"vacuous": True},
            vacuous=True,
        )
    require_awg = bool(contract.require_power_awg or actuator_scope)
    require_pins = bool(contract.require_pin_maps or actuator_scope)
    package = build_harness_package(
        assembly,
        require_power_awg=require_awg,
        require_pin_maps=require_pins,
    )
    causes = list(package.causes)
    recovery = list(package.recovery_options)
    if actuator_scope and not connectors:
        causes.append("connectors_missing_for_loads")
        recovery.append(
            "place electrical_connector instances and set_pin_map for each "
            "load/actuator harness endpoint"
        )
    causes = list(dict.fromkeys(causes))
    recovery = list(dict.fromkeys(recovery))
    return GateResult(
        id="harness_closed",
        passed=not causes and package.passed,
        # Cuts and connectors are the harness; a package with neither has
        # wired nothing.
        examined=len(package.cut_list) + len(package.connectors),
        causes=causes,
        recovery_options=recovery,
        detail=(
            f"harness package with {len(package.cut_list)} cut(s)"
            if not causes and package.passed
            else f"{len(causes)} harness issue(s)"
        ),
        evidence={
            "artifact_sha256": package.artifact_sha256,
            "cut_count": len(package.cut_list),
            "connector_count": len(package.connectors),
            "require_power_awg": require_awg,
            "require_pin_maps": require_pins,
            "actuator_scope": actuator_scope,
            "stack_count": len(stacks),
            "causes": causes,
            "vacuous": False,
        },
    )


def _structural_closed(assembly: Assembly, contract: FabReadyContract) -> GateResult:
    from .structural import evaluate_structural_honesty

    report = evaluate_structural_honesty(assembly)
    if not report.applicable:
        return GateResult(
            id="structural_closed",
            passed=True,
            detail="no load-bearing scope; structural gate vacuous",
            vacuous=True,
            evidence={"applicable": False, "capability_status": report.capability_status},
        )
    if not contract.require_structural:
        return GateResult(
            id="structural_closed",
            passed=True,
            # require_structural=false means the gate passes whatever the
            # findings say, so it has judged nothing. Counting the
            # findings here would dress a disabled check as a performed
            # one — the same error as reporting missing torque evidence
            # as "present".
            examined=len(report.findings) if report.passed else 0,
            detail=(
                "structural findings reported only "
                f"(require_structural=false); analytic passed={report.passed}"
            ),
            causes=[],
            recovery_options=[],
            evidence={
                "artifact_sha256": report.artifact_sha256,
                "passed_analytic": report.passed,
                "causes_reported": list(report.causes),
                "require_structural": False,
            },
        )
    return GateResult(
        id="structural_closed",
        passed=report.passed,
        # Findings are deflection/buckling/shear checks performed. A
        # load-bearing frame that produced none has been asserted sound,
        # not shown to be.
        examined=len(report.findings),
        causes=list(report.causes),
        recovery_options=list(report.recovery_options),
        detail=(
            f"structural honesty {report.capability_status}"
            if report.passed
            else f"{len(report.causes)} structural issue(s)"
        ),
        evidence={
            "artifact_sha256": report.artifact_sha256,
            "capability_status": report.capability_status,
            "applied_load_kg": report.applied_load_kg,
            "load_status": report.load_status,
            "causes": list(report.causes),
            "require_structural": True,
        },
    )


def _power_closed(assembly: Assembly, contract: FabReadyContract) -> GateResult:
    from .joint_packaging import list_drive_stacks
    from .power_architecture import evaluate_power_architecture
    from .robotics import get_drives

    stacks = list_drive_stacks(assembly)
    drives = get_drives(assembly)
    free_multi = bool(getattr(assembly, "free_standing", False) and (drives or stacks))
    require_duty = bool(contract.require_continuous_duty or free_multi)
    report = evaluate_power_architecture(
        assembly,
        require_continuous_duty=require_duty,
        require_inrush=contract.require_inrush,
    )
    if not report.applicable:
        return GateResult(
            id="power_closed",
            passed=True,
            detail="no electrical roles; power architecture vacuous",
            evidence={"applicable": False, "vacuous": True},
            vacuous=True,
        )
    return GateResult(
        id="power_closed",
        passed=report.passed,
        # Rails are the power architecture. No rails, nothing checked.
        examined=len(report.rails),
        causes=list(report.causes),
        recovery_options=list(report.recovery_options),
        detail=(
            f"power architecture with {len(report.rails)} rail(s)"
            if report.passed
            else f"{len(report.causes)} power issue(s)"
        ),
        evidence={
            "artifact_sha256": report.artifact_sha256,
            "rail_count": len(report.rails),
            "require_continuous_duty": require_duty,
            "require_inrush": contract.require_inrush,
            "free_standing_multi_drive": free_multi,
            "causes": list(report.causes),
        },
    )


def _traveler_closed(assembly: Assembly, contract: FabReadyContract) -> GateResult:
    from .assembly_traveler import build_assembly_traveler
    from .joint_packaging import list_drive_stacks, list_movable_joints
    from .robotics import get_drives

    free_standing = bool(getattr(assembly, "free_standing", False))
    machine_scope = bool(
        list_movable_joints(assembly) or list_drive_stacks(assembly) or get_drives(assembly)
    )
    # Furniture can be free_standing without joints; only multi-DoF /
    # driven free-standing machines auto-require bring-up — unless the
    # contract opts out after an explicit free_base_hold attempt.
    require_bringup = bool(
        contract.require_bringup_pass
        or (
            free_standing
            and machine_scope
            and bool(getattr(contract, "auto_free_standing_bringup", True))
        )
    )
    package = build_assembly_traveler(assembly, require_bringup_pass=require_bringup)
    if not package.applicable:
        return GateResult(
            id="traveler_closed",
            passed=True,
            detail="no instances; traveler vacuous",
            evidence={"applicable": False, "vacuous": True},
            vacuous=True,
        )
    return GateResult(
        id="traveler_closed",
        passed=package.passed,
        # Work instructions plus bring-up tests are the traveler.
        examined=len(package.work_instructions) + len(package.bring_up_tests),
        causes=list(package.causes),
        recovery_options=list(package.recovery_options),
        detail=(
            f"traveler with {len(package.work_instructions)} step(s), "
            f"{len(package.bring_up_tests)} bring-up test(s)"
            if package.passed
            else f"{len(package.causes)} traveler issue(s)"
        ),
        evidence={
            "artifact_sha256": package.artifact_sha256,
            "step_count": len(package.work_instructions),
            "bringup_count": len(package.bring_up_tests),
            "require_bringup_pass": require_bringup,
            "free_standing": free_standing,
            "machine_scope": machine_scope,
            "causes": list(package.causes),
        },
    )


def _dfm_closed(assembly: Assembly, contract: FabReadyContract) -> GateResult:
    """A part somebody will make has to be makeable by the process intended.

    Failed reviews always block. Unreviewed fabricated parts block when
    ``require_dfm_reviews`` is true (default for full fab_ready): nobody having
    looked is not a process screen that passed.
    """

    from .dfm import dfm_reviews, fabricated_instances

    reviews = dfm_reviews(assembly)
    fabricated = fabricated_instances(assembly)
    failed = sorted(
        name
        for name, review in reviews.items()
        if isinstance(review, dict) and not review.get("passed", True)
    )
    unreviewed = sorted(set(fabricated) - set(reviews))
    causes = []
    for name in failed:
        codes = ", ".join((reviews[name] or {}).get("codes") or []) or "unspecified"
        causes.append(f"unmakeable:{name}:{codes}")
    require_reviews = bool(contract.require_dfm_reviews)
    if require_reviews:
        for name in unreviewed:
            causes.append(f"dfm_never_screened:{name}")
    passed = not failed and (not require_reviews or not unreviewed)
    return GateResult(
        id="dfm_closed",
        passed=passed,
        # Reviewed parts only. Nobody having looked is not a screen that
        # passed, and require_dfm_reviews=false must not convert "never
        # screened" into "screened and fine".
        examined=len(set(fabricated) & set(reviews)),
        causes=causes,
        detail=(
            f"{len(failed)} fabricated part(s) fail their process screen; "
            f"{len(unreviewed)} of {len(fabricated)} never screened"
            + (
                ""
                if require_reviews
                else " (require_dfm_reviews=false; unreviewed do not fail)"
            )
        ),
        evidence={
            "failed": failed,
            "unreviewed": unreviewed,
            "fabricated_count": len(fabricated),
            "require_dfm_reviews": require_reviews,
        },
        recovery_options=[
            "change the feature the screen named, or the process",
            "re-run check_dfm for the part after editing",
            "attach a DFM review before claiming fab_ready",
        ]
        if causes
        else [],
    )


def _supply_closed(assembly: Assembly, contract: FabReadyContract) -> GateResult:
    """A part nobody can buy is not a fabricable design.

    Obsolescence is invisible to every geometric check, and the failure arrives
    as a purchase order that cannot be filled — after the drawings are done.
    Unchecked parts fail when ``require_supply_checks`` is true (default for
    full fab_ready): an unchecked part is not an available one.
    """

    from .lifecycle import check_supply

    report = check_supply(assembly)
    blocking = list(report.get("blocking") or [])
    unchecked = list(report.get("unchecked") or [])
    require_checks = bool(contract.require_supply_checks)
    causes = [f"unobtainable:{name}" for name in blocking]
    if require_checks:
        for name in unchecked:
            causes.append(f"supply_never_checked:{name}")
    passed = not blocking and (not require_checks or not unchecked)
    detail = str(report.get("detail") or "")
    if not require_checks and unchecked:
        detail = f"{detail} (require_supply_checks=false; unchecked do not fail)"
    return GateResult(
        id="supply_closed",
        passed=passed,
        # Only parts actually checked count. The harness doctrine states
        # this outright: "0 obsolete, N never checked" is not a pass, it
        # is the check reporting that it did not run. Setting
        # require_supply_checks=false stops unchecked parts failing the
        # gate; it must not also let them count as evidence, or the gate
        # passes clean on a design nobody sourced.
        examined=len(report.get("records") or {}),
        causes=causes,
        detail=detail,
        evidence={
            "blocking": blocking,
            "unchecked": unchecked,
            "unchecked_count": len(unchecked),
            "checked_count": len(report.get("records") or {}),
            "require_supply_checks": require_checks,
        },
        recovery_options=[
            "record a second source with set_supply_status",
            "replace the part and re-verify what its geometry fed",
            "check supply status before claiming fab_ready",
        ]
        if causes
        else [],
    )


def _release_detail_closed(assembly: Assembly, contract: FabReadyContract) -> GateResult:
    """Strict release CAD gate; intentionally opt-in, never inferred from STL."""

    from .release_detail import check_release_detail

    report = check_release_detail(assembly)
    if not report["applicable"]:
        return GateResult(
            id="release_detail_closed",
            passed=True,
            detail="no fabricated components; detailed-release gate vacuous",
            evidence={"applicable": False, "vacuous": True},
            vacuous=True,
        )
    return GateResult(
        id="release_detail_closed",
        passed=bool(report["passed"]),
        # Fabricated components are the population that needs a
        # revisioned release; zero means the gate reviewed nothing.
        examined=len(report["fabricated_instances"]),
        causes=list(report["causes"]),
        recovery_options=list(report["recovery_options"]),
        detail=(
            "all fabricated components carry current detailed release evidence"
            if report["passed"]
            else f"{len(report['causes'])} detailed-release issue(s)"
        ),
        evidence={
            "artifact_sha256": report["artifact_sha256"],
            "fabricated_instances": list(report["fabricated_instances"]),
            "entry_count": len(report["entries"]),
            "fidelity": report["fidelity"],
        },
    )


_GATE_RUNNERS = {
    "kit_complete": lambda assembly, contract: _kit_complete(assembly),
    "interfaces_closed": _interfaces_closed,
    "exports_present": lambda assembly, contract: _exports_present(assembly),
    "evidence_status": _evidence_status,
    "process_complete": lambda assembly, contract: _process_complete(assembly),
    "packaging_closed": _packaging_closed,
    "harness_closed": _harness_closed,
    "structural_closed": _structural_closed,
    "power_closed": _power_closed,
    "traveler_closed": _traveler_closed,
    "supply_closed": _supply_closed,
    "dfm_closed": _dfm_closed,
    "release_detail_closed": _release_detail_closed,
}


@gated("fabrication_readiness.evaluate_fabrication_readiness")
def evaluate_fabrication_readiness(
    assembly: Assembly,
    *,
    contract: FabReadyContract | None = None,
    subsystem: str = "",
) -> FabricationReadinessReport:
    """Run Part-0 fab-ready gates; hash the report."""

    contract = contract or get_fab_ready_contract(assembly)
    gates: list[GateResult] = []
    for gate_id in contract.gates:
        runner = _GATE_RUNNERS[gate_id]
        gates.append(runner(assembly, contract))

    kit = next((item for item in gates if item.id == "kit_complete"), None)
    build_ready = bool(kit.passed) if kit is not None else False
    failing = [item for item in gates if item.evaluated and not item.passed]

    # A gate that passed because there was nothing to check has not verified
    # anything, and `fab_ready` must not rest on it. Passing vacuously is
    # sometimes correct — a table really has no movable joints — so this does
    # not fail the gate. It records the gate as unproven and requires the
    # designer to say so out loud, via the contract's
    # `accepted_vacuous_gates`, rather than getting the tick for free.
    #
    # Measured: an agent designing a folding-arm quadcopter was handed
    # `fab_ready=True` on a machine whose `packaging_closed` said "no movable
    # joints" and whose `structural_closed` said "no load-bearing scope" — a
    # 2.3 kg airframe with hinges in its requirements. Two of twelve gates had
    # checked nothing and the summary called it ready to build.
    accepted = set(getattr(contract, "accepted_vacuous_gates", ()) or ())
    vacuous = [item for item in gates
               if item.vacuous and item.passed and item.id not in accepted]
    causes = [cause for item in failing for cause in item.causes]
    causes += [f"vacuous_gate:{item.id}" for item in vacuous]
    recovery = [option for item in failing for option in item.recovery_options]
    if vacuous:
        recovery.append(
            "a gate that passed with nothing to check has proven nothing: give "
            "it something to check, or list it in "
            "fab_ready_contract.accepted_vacuous_gates to state on the record "
            "that it is genuinely inapplicable")
    report = FabricationReadinessReport(
        assembly_id=getattr(assembly, "id", "") or "",
        subsystem=subsystem,
        fab_ready=not failing and not vacuous,
        build_ready=build_ready,
        gates=gates,
        vacuous_gates=[item.id for item in vacuous],
        causes=list(dict.fromkeys(causes)),
        recovery_options=list(dict.fromkeys(recovery)),
        contract=contract,
    )
    hashed = report.as_dict()
    report.artifact_sha256 = hashed["artifact_sha256"]
    return report


__all__ = [
    "DEFAULT_GATES",
    "SHOP_BUILDABLE_GATES",
    "FabReadyContract",
    "FabricationReadinessReport",
    "GateResult",
    "evaluate_fabrication_readiness",
    "get_fab_ready_contract",
    "set_fab_ready_contract",
    "shop_buildable_contract",
]
