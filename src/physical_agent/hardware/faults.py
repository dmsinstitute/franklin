"""Typed faults: one schema every checker speaks.

Franklin had plenty of verification and no common language for its results.
``analyse`` returned nested dicts of findings, ``check_requirements`` returned
comparator rows, ``size_drives`` returned per-drive margins, ``run_mission``
returned diagnoses I invented in that module. Four shapes, four vocabularies,
and an agent had to learn each one to find out what was wrong.

A compiler does not do this. It emits one record per problem, with a stable
code, the place it happened, and what it measured against what it wanted. That
is what makes an error actionable without reading prose, and what makes "did my
fix work?" a diff rather than an interpretation.

Three rules hold this together, and each has a test:

* **The vocabulary is closed.** ``FAULT_CODES`` is the whole set. A checker
  cannot invent a code, because emitting an unregistered one raises.
* **A check that could not run is not a pass.** Skipped checks are listed with
  the reason. A report with no faults and three skipped checks is not clean.
* **The report is fingerprinted.** The same design yields the same digest, so a
  replay that drifts is visible rather than merely suspected.

``measured`` and ``required`` are carried separately and numerically wherever
the concept exists, so a caller can shape on the residual instead of a pass
bit — the difference between "too short" and "0.08 m too short".
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

Severity = Literal["error", "warning"]

#: The whole vocabulary. ``unit`` is what ``measured`` and ``required`` are in;
#: an empty unit means the code carries a count or nothing numeric at all.
FAULT_CODES: dict[str, dict[str, str]] = {
    # -- assembly integrity ------------------------------------------------- #
    "mate_open": {
        "unit": "", "means": "an instance is neither anchored nor mated to anything",
    },
    "mate_port_missing": {
        "unit": "", "means": "a mate names a port the part does not have",
    },
    "interference_static": {
        "unit": "m^3", "means": "parts share volume in the rest configuration",
    },
    # -- motion -------------------------------------------------------------- #
    "collision_at_pose": {
        "unit": "", "means": "parts touch somewhere in the range of motion",
    },
    "travel_short": {
        "unit": "m", "means": "a joint's travel is less than required",
    },
    "unreachable": {
        "unit": "m", "means": "a target lies outside the workspace",
    },
    "path_blocked": {
        "unit": "", "means": "the endpoints are clear and the route between is not",
    },
    "pose_inaccurate": {
        "unit": "m", "means": "the tool settled outside the stated tolerance",
    },
    # -- statics ------------------------------------------------------------- #
    "unstable": {
        "unit": "m", "means": "the centre of mass lies outside the support polygon",
    },
    "deflection_excess": {
        "unit": "m", "means": "a member deflects more than its limit allows",
    },
    "buckling_risk": {
        "unit": "", "means": "a vertical member's compressive load exceeds "
                             "its Euler capacity after the safety factor",
    },
    "mass_exceeded": {
        "unit": "kg", "means": "the design weighs more than its budget",
    },
    # -- actuation ----------------------------------------------------------- #
    "drive_undersized": {
        "unit": "N.m", "means": "a drive needs more torque than its motor gives",
    },
    "drive_stalled": {
        "unit": "m", "means": "a joint could not follow its command, so its "
                              "measured demand is only a lower bound",
    },
    "drive_undeclared": {
        "unit": "", "means": "a joint has no drive declared, so it is unactuated",
    },
    # -- contracts ----------------------------------------------------------- #
    "requirement_unmet": {
        "unit": "", "means": "a declared requirement measured outside its target",
    },
    "requirement_unevaluated": {
        "unit": "", "means": "a requirement could not be measured, so it is "
                             "neither passed nor failed",
    },
    # -- assembly procedure --------------------------------------------------- #
    #
    # These are about *building* the machine rather than the machine itself, and
    # a final-state check cannot produce them: in the finished assembly every
    # part is exactly where it belongs and nothing overlaps.
    "approach_blocked": {
        "unit": "m^3", "means": "a part cannot travel to its seat past what is "
                                "already fitted, though it fits once there",
    },
    "fastener_blocked": {
        "unit": "", "means": "no driver clearance to the fastener head at the "
                             "point in the build where it is fitted",
    },
    "precondition_unmet": {
        "unit": "", "means": "an operation was ordered before something it "
                             "depends on was in place",
    },
    # -- authored plans ------------------------------------------------------- #
    #
    # For plans written by an agent rather than derived from the design. The
    # design may be sound and the plan still impossible, which is a different
    # thing to report and a different thing to fix.
    "reach_fail": {
        "unit": "m", "means": "the machine cannot get its tool to a point the "
                              "plan asks for",
    },
    "plan_inconsistent": {
        "unit": "", "means": "the plan contradicts itself — grasping while "
                             "already holding, releasing nothing, naming a "
                             "part that is not in the design",
    },
    # -- manufacture and wiring ---------------------------------------------- #
    "wall_too_thin": {
        "unit": "m", "means": "a printed wall is below the process minimum",
    },
    "load_unpowered": {
        "unit": "", "means": "an electrical load does not reach a supply",
    },
    "supply_exceeded": {
        "unit": "A", "means": "demand on a supply is more than it provides",
    },
    "fit_out_of_range": {
        "unit": "m", "means": "a fit's clearance falls outside its allowed band",
    },
    # -- frame conventions ---------------------------------------------------- #
    #
    # A mate anti-aligns the two port frames, which is undiscoverable from the
    # schema text. A tree authored with every site normal pointing the same way
    # compiles, validates and simulates while being inside out, so the only
    # thing that catches it is measuring which side of the mating face the
    # child's geometry actually landed on.
    "geometry_behind_mate_face": {
        "unit": "", "means": "a child's geometry sits behind the face it mates "
                             "to, which usually means its site normal points "
                             "into its own material",
    },
    "mate_convention_violated": {
        "unit": "", "means": "two mated site normals did not come out "
                             "antiparallel; the compiler's own frame invariant "
                             "no longer holds",
    },
    # -- mass evidence -------------------------------------------------------- #
    "mass_declaration_conflict": {
        "unit": "", "means": "a declared mass disagrees with what the part's "
                             "geometry and material density imply",
    },
    "mass_unknown": {
        "unit": "", "means": "a part has neither a declared mass nor a density "
                             "for its material, so it cannot be weighed",
    },
    # -- fasteners ------------------------------------------------------------ #
    "fastener_unspecified": {
        "unit": "", "means": "a hole pattern has no fastener selected, so the "
                             "joint cannot be bought or built",
    },
    "fastener_grip_wrong": {
        "unit": "m", "means": "a fastener's length does not suit the stack it "
                              "passes through",
    },
    "fastener_torque_missing": {
        "unit": "", "means": "a fastener is placed but has no tightening "
                             "torque, so the build procedure cannot specify it",
    },
    "fastener_preload_exceeded": {
        "unit": "N.m", "means": "the specified torque exceeds what the "
                                "fastener's grade can carry",
    },
    # -- cross-domain completeness -------------------------------------------- #
    "joint_encoder_missing": {
        "unit": "", "means": "a movable joint has no position feedback",
    },
    "joint_driver_missing": {
        "unit": "", "means": "an actuator has no driver able to command it",
    },
    "joint_conductor_unrated": {
        "unit": "A", "means": "a joint's power conductor has no ampacity, or "
                              "less than the actuator draws",
    },
    "joint_bus_address_missing": {
        "unit": "", "means": "a bus device has no address, or shares one",
    },
    "joint_homing_missing": {
        "unit": "", "means": "a joint has no homing procedure, so its absolute "
                             "position is undefined at power-on",
    },
    # -- bearings -------------------------------------------------------------- #
    "bearing_undersized": {
        "unit": "N", "means": "a bearing's dynamic or static rating is below "
                              "the load measured at its joint",
    },
    "bearing_missing": {
        "unit": "", "means": "a revolute joint has no bearing carrying it",
    },
}


class Fault(BaseModel):
    """One problem, in the form every checker reports it."""

    model_config = ConfigDict(extra="forbid")

    code: str
    severity: Severity = "error"
    #: Which instances this is about. Empty only for whole-design faults.
    instances: list[str] = Field(default_factory=list)
    measured: float | None = None
    required: float | None = None
    unit: str = ""
    #: How measured relates to required for a pass: "<=", ">=", "==", or "".
    comparator: str = ""
    #: The configuration it was observed at, when it depends on one.
    pose: dict[str, float] = Field(default_factory=dict)
    #: Which checker produced it, so a fault can be re-run in isolation.
    source: str = ""
    detail: str = ""

    def model_post_init(self, _context: Any) -> None:
        if self.code not in FAULT_CODES:
            raise ValueError(
                f"unknown fault code {self.code!r}. The vocabulary is closed so "
                f"consumers can rely on it; register it in FAULT_CODES first. "
                f"Known: {sorted(FAULT_CODES)}"
            )

    @property
    def residual(self) -> float | None:
        """How far the wrong side of the requirement this is, or None.

        Positive means it fails by that much. This is the shaped signal: a
        caller optimising a design descends this rather than a pass bit.
        """

        if self.measured is None or self.required is None:
            return None
        if self.comparator == "<=":
            return max(self.measured - self.required, 0.0)
        if self.comparator == ">=":
            return max(self.required - self.measured, 0.0)
        if self.comparator == "==":
            return abs(self.measured - self.required)
        return None

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["means"] = FAULT_CODES[self.code]["means"]
        payload["residual"] = self.residual
        return payload


class SkippedCheck(BaseModel):
    """A check that did not run, and why. Not the same as a check that passed."""

    model_config = ConfigDict(extra="forbid")

    check: str
    reason: str
    #: True when the check was asked for and *failed*, as opposed to not being
    #: requested. The distinction decides the verdict: a verifier that crashed
    #: has not shown a design to be sound, and anything scoring designs on this
    #: report would otherwise be rewarded for breaking the verifier.
    errored: bool = False


class FaultReport(BaseModel):
    """Everything wrong with a design, in one shape."""

    model_config = ConfigDict(extra="forbid")

    assembly_id: str
    passed: bool = False
    faults: list[Fault] = Field(default_factory=list)
    checks_run: list[str] = Field(default_factory=list)
    skipped: list[SkippedCheck] = Field(default_factory=list)

    @property
    def complete(self) -> bool:
        """True when every check actually ran.

        A clean report with skipped checks is not a clean design; it is an
        unfinished inspection, and the two must not read the same.
        """

        return not self.skipped

    @property
    def errored_checks(self) -> list[SkippedCheck]:
        return [item for item in self.skipped if item.errored]

    def by_code(self) -> dict[str, int]:
        tally: dict[str, int] = {}
        for fault in self.faults:
            tally[fault.code] = tally.get(fault.code, 0) + 1
        return tally

    @property
    def fingerprint(self) -> str:
        """Digest of the fault set, for checking that a replay reproduced it.

        Measured values are rounded before hashing: a Monte Carlo mass estimate
        wobbles in its last digits between runs, and a fingerprint that changed
        for that reason would report drift on every rerun and be ignored.
        """

        payload = sorted(
            (
                fault.code,
                tuple(sorted(fault.instances)),
                None if fault.measured is None else round(fault.measured, 6),
                None if fault.required is None else round(fault.required, 6),
            )
            for fault in self.faults
        )
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()[:16]

    def as_dict(self) -> dict[str, Any]:
        return {
            "assembly_id": self.assembly_id,
            "passed": self.passed,
            "complete": self.complete,
            "fault_count": len(self.faults),
            "by_code": self.by_code(),
            "faults": [fault.as_dict() for fault in self.faults],
            "checks_run": self.checks_run,
            "skipped": [item.model_dump(mode="json") for item in self.skipped],
            "errored_checks": [item.check for item in self.errored_checks],
            "fingerprint": self.fingerprint,
        }


# -- adapters ---------------------------------------------------------------- #
#
# Each takes a checker's own report and yields faults. They live here rather
# than in the checkers so the taxonomy stays in one file and cannot drift a
# module at a time.


def faults_from_analysis(report: dict[str, Any]) -> list[Fault]:
    faults: list[Fault] = []

    interference = report.get("interference") or {}
    for finding in interference.get("findings", []):
        if finding.get("passed", True):
            continue
        faults.append(
            Fault(
                code="interference_static",
                instances=[finding["instance_a"], finding["instance_b"]],
                measured=float(finding.get("penetration_volume_m3") or 0.0),
                required=float(interference.get("tolerance_m3") or 0.0),
                unit="m^3", comparator="<=", source="analyse.interference",
                detail=finding.get("detail", ""),
            )
        )

    stability = report.get("stability") or {}
    if stability.get("applicable", False) and not stability.get("passed", True):
        faults.append(
            Fault(
                code="unstable",
                measured=float(stability.get("margin_m") or 0.0),
                required=0.0, unit="m", comparator=">=",
                source="analyse.stability",
                detail=stability.get("detail", ""),
            )
        )

    deflection = report.get("deflection") or {}
    for finding in deflection.get("findings", []):
        if finding.get("passed", True):
            continue
        faults.append(
            Fault(
                code="deflection_excess",
                instances=[finding[key] for key in ("instance_id", "instance")
                           if finding.get(key)],
                measured=_number(finding, "deflection_m", "deflection"),
                required=_number(finding, "limit_m", "allowed_m"),
                unit="m", comparator="<=", source="analyse.deflection",
                detail=str(finding.get("detail", "")),
            )
        )

    buckling = report.get("buckling") or {}
    for finding in buckling.get("findings", []):
        if finding.get("passed", True):
            continue
        faults.append(
            Fault(
                code="buckling_risk",
                instances=[finding[key] for key in ("instance_id", "instance")
                           if finding.get(key)],
                measured=_number(finding, "applied_load_n", "applied_n"),
                required=_number(finding, "capacity_n", "allowed_n"),
                unit="N", comparator="<=", source="analyse.buckling",
                detail=(
                    f"utilization {float(finding.get('utilization') or 0):.2f} "
                    f"of Euler capacity after safety factor "
                    f"{finding.get('safety_factor', '')}"
                ),
            )
        )
    return faults


def faults_from_requirements(report: dict[str, Any]) -> list[Fault]:
    faults: list[Fault] = []
    for row in report.get("results", []):
        if not row.get("evaluated", False):
            faults.append(
                Fault(
                    code="requirement_unevaluated", severity="warning",
                    source="check_requirements",
                    detail=f"{row.get('id')}: {row.get('detail', '')}",
                )
            )
            continue
        if row.get("passed", True):
            continue
        faults.append(
            Fault(
                code="requirement_unmet",
                instances=[row["subject"]] if row.get("subject") else [],
                measured=_as_float(row.get("measured")),
                required=_as_float(row.get("target")),
                unit=str(row.get("unit") or ""),
                comparator=str(row.get("comparator") or ""),
                source="check_requirements",
                detail=f"{row.get('id')} ({row.get('kind')}): "
                       f"{row.get('detail', '')}",
            )
        )
    return faults


def faults_from_sizing(report: Any) -> list[Fault]:
    payload = report if isinstance(report, dict) else report.model_dump(mode="json")
    faults: list[Fault] = []
    for name in payload.get("undeclared_joints", []):
        faults.append(
            Fault(
                code="drive_undeclared", severity="warning", instances=[name],
                source="size_drives",
                detail=f"{name} is a joint with no drive declared",
            )
        )
    for drive in payload.get("drives", []):
        if not drive.get("tracked", True):
            faults.append(
                Fault(
                    code="drive_stalled", severity="warning",
                    instances=[drive.get("joint", "")],
                    measured=_as_float(drive.get("tracking_error")),
                    unit="m", source="size_drives",
                    detail=drive.get("detail", ""),
                )
            )
        if drive.get("passed", True):
            continue
        faults.append(
            Fault(
                code="drive_undersized",
                instances=[drive.get("joint", ""), drive.get("motor", "")],
                measured=_as_float(drive.get("required_torque_nm")),
                required=_as_float(drive.get("available_torque_nm")),
                unit="N.m", comparator="<=", source="size_drives",
                detail=drive.get("detail", ""),
            )
        )
    return faults


def faults_from_motion(report: Any) -> list[Fault]:
    payload = report if isinstance(report, dict) else report.model_dump(mode="json")
    faults: list[Fault] = []
    for blocked in payload.get("blocked", []):
        pair = str(blocked.get("first_collision") or "")
        faults.append(
            Fault(
                code="collision_at_pose",
                instances=[part.strip() for part in pair.split("/") if part.strip()],
                measured=float(blocked.get("contact_count") or 0),
                required=0.0, comparator="<=",
                pose={k: float(v) for k, v in (blocked.get("pose") or {}).items()},
                source="check_motion_clearance",
                detail=f"contact between {pair} at this pose" if pair else "",
            )
        )
    return faults


def faults_from_mission(report: Any) -> list[Fault]:
    """Mission diagnoses, restated in the shared vocabulary."""

    payload = report if isinstance(report, dict) else report.as_dict()
    mapping = {
        "unreachable": "unreachable",
        "path_blocked": "path_blocked",
        "contact": "collision_at_pose",
        "inaccurate": "pose_inaccurate",
    }
    faults: list[Fault] = []
    for row in payload.get("results", []):
        diagnosis = row.get("diagnosis") or {}
        code = mapping.get(str(diagnosis.get("kind")))
        if code is None:
            continue
        pair = str(diagnosis.get("pair") or "")
        measured = diagnosis.get("shortfall_m")
        if measured is None:
            measured = diagnosis.get("residual_m")
        faults.append(
            Fault(
                code=code,
                instances=[part for part in pair.split("/") if part],
                measured=_as_float(measured),
                required=_as_float(diagnosis.get("tolerance_m")) or (
                    0.0 if code == "unreachable" else None
                ),
                unit="m" if measured is not None else "",
                comparator="<=" if measured is not None else "",
                source="run_mission",
                detail=f"{row.get('id')}: {diagnosis.get('reason', '')}",
            )
        )
    return faults


def faults_from_mate_convention(report: dict[str, Any]) -> list[Fault]:
    """Frame-convention warnings, plus a hard fault if the invariant broke."""

    faults: list[Fault] = []
    for item in report.get("invariant_failures", []):
        faults.append(
            Fault(
                code="mate_convention_violated",
                severity="error",
                instances=[
                    str(item.get("parent", "")).split(".")[0],
                    str(item.get("child", "")).split(".")[0],
                ],
                measured=_as_float(item.get("site_normal_dot")),
                required=-1.0,
                comparator="==",
                source="verify.mate_convention",
                detail=str(item.get("detail", "")),
            )
        )
    for item in report.get("warnings", []):
        measured = (item.get("measured") or {}).get("behind_fraction")
        required = (item.get("required") or {}).get("behind_fraction", "")
        faults.append(
            Fault(
                code="geometry_behind_mate_face",
                # A warning, not an error: overhung and wrap-around geometry are
                # real designs. The author decides; the verifier measures.
                severity="warning",
                instances=list(item.get("instances", [])),
                measured=_as_float(measured),
                required=_as_float(str(required).lstrip("<>= ")),
                comparator="<=",
                source="verify.mate_convention",
                detail=str(item.get("detail", "")),
            )
        )
    return faults


def faults_from_mass_evidence(report: dict[str, Any]) -> list[Fault]:
    """Parts whose mass is unknown, or whose declaration fights the geometry."""

    from .massprops import DECLARED_MASS_TOLERANCE

    faults: list[Fault] = []
    for item in report.get("instances", []):
        if item.get("mass_kg") is None:
            faults.append(
                Fault(
                    code="mass_unknown",
                    instances=[str(item["instance_id"])],
                    source="verify.mass",
                    detail=(
                        f"{item['instance_id']} is {item.get('material')!r}, which "
                        "has no density in the material table, and declares no "
                        "mass_kg. Declare mass_kg with a mass_status, or name a "
                        "material Franklin knows."
                    ),
                )
            )
            continue
        ratio = item.get("declared_to_geometry_ratio")
        if ratio is None or item.get("declared_mass_kg") is None:
            continue
        if abs(float(ratio) - 1.0) <= DECLARED_MASS_TOLERANCE:
            continue
        faults.append(
            Fault(
                code="mass_declaration_conflict",
                # The declaration is used regardless; this says the drawing and
                # the declaration describe different objects.
                severity="warning",
                instances=[str(item["instance_id"])],
                measured=abs(float(ratio) - 1.0),
                required=DECLARED_MASS_TOLERANCE,
                comparator="<=",
                source="verify.mass",
                detail=(
                    f"{item['instance_id']} declares "
                    f"{item['declared_mass_kg']:.4g} kg; its geometry and "
                    f"{item.get('material')} density imply "
                    f"{item.get('geometry_mass_kg', 0.0):.4g} kg. The declaration "
                    "is what gets used — check whether the model is missing "
                    "material or the declaration is stale."
                ),
            )
        )
    return faults


#: Which fault code each cross-domain requirement raises when unresolved.
_COMPLETENESS_CODES = {
    "encoder": "joint_encoder_missing",
    "driver": "joint_driver_missing",
    "conductor": "joint_conductor_unrated",
    "bus_address": "joint_bus_address_missing",
    "homing": "joint_homing_missing",
}


def faults_from_completeness(report: dict[str, Any]) -> list[Fault]:
    """Movable joints that do not resolve all five cross-domain requirements."""

    faults: list[Fault] = []
    for entry in report.get("joints", []):
        for resolution in entry.get("resolutions", []):
            if resolution.get("resolved"):
                continue
            code = _COMPLETENESS_CODES.get(resolution["requirement"])
            if code is None:  # pragma: no cover - the map covers the vocabulary
                continue
            detail = resolution.get("detail", "")
            remedy = resolution.get("remedy", "")
            faults.append(
                Fault(
                    code=code,
                    instances=[entry["joint"]],
                    measured=_as_float(resolution.get("measured")),
                    required=_as_float(resolution.get("required")),
                    unit=str(resolution.get("unit") or ""),
                    comparator=">=" if resolution.get("required") else "",
                    source="verify.completeness",
                    detail=f"{detail}. {remedy}" if remedy else detail,
                )
            )
    return faults


def faults_from_bearings(report: dict[str, Any]) -> list[Fault]:
    """Joints whose bearing cannot carry the load measured at it."""

    faults: list[Fault] = []
    for entry in report.get("joints", []):
        load = entry.get("load") or {}
        if entry.get("adequate") is False:
            recommendation = entry.get("recommendation") or {}
            faults.append(
                Fault(
                    code="bearing_undersized",
                    instances=[entry["joint"]],
                    measured=_as_float(load.get("radial_force_n")),
                    unit="N",
                    comparator="<=",
                    source="verify.bearings",
                    detail=(
                        f"{entry['detail']}. "
                        + (
                            f"{recommendation['designation']} would carry it."
                            if recommendation
                            else entry.get("recommendation_detail", "")
                        )
                    ),
                )
            )
        elif not entry.get("fitted"):
            faults.append(
                Fault(
                    code="bearing_missing",
                    # A joint with no bearing may be carried by a gearbox output
                    # that has its own, so this is a prompt rather than a
                    # verdict on the design.
                    severity="warning",
                    instances=[entry["joint"]],
                    measured=_as_float(load.get("moment_nm")),
                    unit="N.m",
                    source="verify.bearings",
                    detail=(
                        f"{entry['joint']} carries "
                        f"{load.get('supported_mass_kg', 0):.2f} kg at "
                        f"{load.get('moment_arm_m', 0) * 1000:.0f} mm with no "
                        f"bearing fitted. {entry.get('recommendation_detail', '')}"
                    ),
                )
            )
    return faults


def faults_from_fasteners(report: dict[str, Any]) -> list[Fault]:
    """Bolt patterns the design cannot be built with as drawn."""

    faults: list[Fault] = []
    patterns = {item["id"]: item for item in report.get("patterns", [])}
    for item in report.get("selections", []):
        if item.get("specified"):
            if item.get("torque_nm") is None:
                faults.append(
                    Fault(
                        code="fastener_torque_missing",
                        severity="warning",
                        instances=list(
                            patterns.get(item["pattern_id"], {}).get("instances", [])
                        ),
                        source="verify.fasteners",
                        detail=(
                            f"{item['pattern_id']} has a fastener but no torque; "
                            "the build procedure cannot specify how tight"
                        ),
                    )
                )
            continue
        pattern = patterns.get(item["pattern_id"], {})
        problems = item.get("problems") or ["no fastener could be selected"]
        # A grip/length problem is a dimension fault; anything else is that the
        # pattern was never specified well enough to buy hardware for.
        grip_problem = any(
            "mm of" in text or "thick" in text or "series stops" in text
            for text in problems
        )
        faults.append(
            Fault(
                code="fastener_grip_wrong" if grip_problem else "fastener_unspecified",
                instances=list(pattern.get("instances", [])),
                measured=_as_float(pattern.get("grip_m")),
                unit="m",
                source="verify.fasteners",
                detail=f"{item['pattern_id']}: " + "; ".join(problems),
            )
        )
    return faults


def _as_float(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if result == result and abs(result) != float("inf") else None


def _number(source: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key in source:
            value = _as_float(source[key])
            if value is not None:
                return value
    return None


# -- the one call ------------------------------------------------------------- #


@gated("faults.verify")
def verify(
    assembly: Assembly,
    *,
    include_motion: bool = True,
    include_sizing: bool = False,
    include_completeness: bool = False,
    motion_samples: int = 5,
) -> FaultReport:
    """Run the checkers and return everything wrong, in one vocabulary.

    Geometry and contract checks always run. Range-of-motion sweeps run by
    default because rest-pose clearance is a known false-negative for travel
    fouls — skip only with ``include_motion=False`` (recorded as incomplete).
    Actuator sizing still compiles and steps an engine, so it stays opt-in.

    ``include_completeness`` adds the cross-domain rule: every movable joint
    must resolve an encoder, a driver, a rated conductor, a bus address and a
    homing procedure. It is opt-in because it is a much stronger claim than
    geometric soundness — a layout that is mechanically correct and has no
    electronics yet is a legitimate intermediate state, not a broken design.
    """

    report = FaultReport(assembly_id=assembly.id)

    # Assembly integrity: an instance that is neither anchored nor mated has no
    # place in the world, and a mate naming a missing port cannot be solved.
    anchored = {
        item.instance_id for item in assembly.instances
        if item.world_transform is not None
    }
    mated = {mate.child for mate in assembly.mates}
    for instance in assembly.instances:
        if instance.instance_id in anchored or instance.instance_id in mated:
            continue
        report.faults.append(
            Fault(
                code="mate_open", instances=[instance.instance_id],
                source="verify.integrity",
                detail=f"{instance.instance_id} is neither anchored nor mated",
            )
        )
    for mate in assembly.mates:
        for owner, port in ((mate.child, mate.child_port),
                            (mate.parent, mate.parent_port)):
            try:
                assembly.instance(owner).part.port(port)
            except (KeyError, ValueError):
                report.faults.append(
                    Fault(
                        code="mate_port_missing", instances=[owner],
                        source="verify.integrity",
                        detail=f"{owner} has no port {port!r}",
                    )
                )
    report.checks_run.append("integrity")

    # Frame conventions. A mate anti-aligns the two port frames, so a site
    # normal pointing into its own material builds the subtree backwards — and
    # every other check passes on the result. This is the only one that looks.
    from .mate_convention import audit_mate_convention

    try:
        report.faults.extend(
            faults_from_mate_convention(audit_mate_convention(assembly))
        )
        report.checks_run.append("mate_convention")
    except Exception as exc:
        report.skipped.append(
            SkippedCheck(
                check="mate_convention", reason=f"{type(exc).__name__}: {exc}",
                errored=True,
            )
        )

    try:
        report.faults.extend(faults_from_mass_evidence(assembly.mass_report()))
        report.checks_run.append("mass_evidence")
    except Exception as exc:
        report.skipped.append(
            SkippedCheck(
                check="mass_evidence", reason=f"{type(exc).__name__}: {exc}",
                errored=True,
            )
        )

    from .fasteners import fastener_schedule

    try:
        report.faults.extend(faults_from_fasteners(fastener_schedule(assembly)))
        report.checks_run.append("fasteners")
    except Exception as exc:
        report.skipped.append(
            SkippedCheck(
                check="fasteners", reason=f"{type(exc).__name__}: {exc}",
                errored=True,
            )
        )

    from .analysis import analyse

    try:
        report.faults.extend(faults_from_analysis(analyse(assembly)))
        report.checks_run.append("analyse")
    except Exception as exc:
        report.skipped.append(
            SkippedCheck(
                check="analyse", reason=f"{type(exc).__name__}: {exc}",
                errored=True,
            )
        )

    from .requirements import check_requirements

    try:
        requirements = check_requirements(assembly)
        report.faults.extend(
            faults_from_requirements(
                requirements if isinstance(requirements, dict)
                else requirements.model_dump(mode="json")
            )
        )
        report.checks_run.append("requirements")
    except Exception as exc:
        report.skipped.append(
            SkippedCheck(
                check="requirements", reason=f"{type(exc).__name__}: {exc}",
                errored=True,
            )
        )

    if include_motion:
        from .motion import check_motion_clearance

        try:
            report.faults.extend(
                faults_from_motion(
                    check_motion_clearance(assembly, samples=motion_samples)
                )
            )
            report.checks_run.append("motion")
        except Exception as exc:
            report.skipped.append(
                SkippedCheck(
                    check="motion", reason=f"{type(exc).__name__}: {exc}",
                    errored=True,
                )
            )
    else:
        report.skipped.append(
            SkippedCheck(check="motion", reason="not requested (include_motion)")
        )

    if include_sizing:
        from .robotics import size_drives

        try:
            report.faults.extend(faults_from_sizing(size_drives(assembly)))
            report.checks_run.append("sizing")
        except Exception as exc:
            report.skipped.append(
                SkippedCheck(
                    check="sizing", reason=f"{type(exc).__name__}: {exc}",
                    errored=True,
                )
            )
    else:
        report.skipped.append(
            SkippedCheck(check="sizing", reason="not requested (include_sizing)")
        )

    if include_completeness:
        from .bearings import check_bearings
        from .completeness import check_completeness

        try:
            report.faults.extend(
                faults_from_completeness(check_completeness(assembly))
            )
            report.checks_run.append("completeness")
        except Exception as exc:
            report.skipped.append(
                SkippedCheck(
                    check="completeness", reason=f"{type(exc).__name__}: {exc}",
                    errored=True,
                )
            )
        try:
            report.faults.extend(faults_from_bearings(check_bearings(assembly)))
            report.checks_run.append("bearings")
        except Exception as exc:
            report.skipped.append(
                SkippedCheck(
                    check="bearings", reason=f"{type(exc).__name__}: {exc}",
                    errored=True,
                )
            )
    else:
        report.skipped.append(
            SkippedCheck(
                check="completeness",
                reason="not requested (include_completeness)",
            )
        )

    # A check that was requested and blew up has not cleared anything. Passing
    # here would mean a design could be declared sound by breaking the verifier,
    # which is the one failure mode a scored loop must not have.
    report.passed = (
        not any(fault.severity == "error" for fault in report.faults)
        and not report.errored_checks
    )
    return report


def diff_faults(before: FaultReport, after: FaultReport) -> dict[str, Any]:
    """What an edit fixed, broke, and left alone.

    The question after a change is not "does it pass" but "did my fix work" —
    and a fix that clears one fault while introducing another is the case a
    pass bit hides completely.
    """

    def key(fault: Fault) -> tuple[str, tuple[str, ...]]:
        return (fault.code, tuple(sorted(fault.instances)))

    old = {key(fault): fault for fault in before.faults}
    new = {key(fault): fault for fault in after.faults}

    improved: list[dict[str, Any]] = []
    for shared in sorted(set(old) & set(new)):
        was, now = old[shared].residual, new[shared].residual
        if was is None or now is None or was == now:
            continue
        improved.append(
            {
                "code": shared[0], "instances": list(shared[1]),
                "residual_before": was, "residual_after": now,
                "closed_by": was - now,
            }
        )

    return {
        "fixed": [
            {"code": k[0], "instances": list(k[1])}
            for k in sorted(set(old) - set(new))
        ],
        "introduced": [
            {"code": k[0], "instances": list(k[1])}
            for k in sorted(set(new) - set(old))
        ],
        "unchanged": sorted({k[0] for k in set(old) & set(new)}),
        "moved": improved,
        "passed_before": before.passed,
        "passed_after": after.passed,
        "fingerprint_before": before.fingerprint,
        "fingerprint_after": after.fingerprint,
    }


__all__ = [
    "FAULT_CODES",
    "Fault",
    "FaultReport",
    "SkippedCheck",
    "diff_faults",
    "faults_from_analysis",
    "faults_from_mission",
    "faults_from_motion",
    "faults_from_requirements",
    "faults_from_sizing",
    "verify",
]
