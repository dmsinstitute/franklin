"""Joint-module packaging & fits — Part 3 of the fab-ready program.

A movable tree joint is not fabrication-ready because it turns in the drawing.
It is ready when something actually drives it and that drive *fits*: the
actuator and its reduction are mounted (not left floating for inspection), they
do not occupy the same space as the link they turn, their cabling has somewhere
to exit, and a driver can still reach the fasteners that hold the stack
together. This module answers those questions for every declared drive stack
and for nested ``joint_module`` subassemblies, and it hashes the verdict.

Morphology-neutral by construction: a joint is a joint. Technology labels
(``hobby_servo``, ``strain_wave_gearset``) are free evidence strings, and there
are no body-plan presets here — a joint module is a bearing plus an optional
drive, placed on whatever parent port it is given.

Public surface:

* :func:`list_drive_stacks`, :func:`record_drive_stack` — the drive-stack
  ledger kept on ``assembly.parameter_records['drive_stacks']``.
* :func:`list_movable_joints`, :func:`packaged_joint_ids` — coverage inputs for
  the ``packaging_closed`` fab-ready gate.
* :func:`evaluate_stack_packaging`, :func:`evaluate_joint_packaging` — the
  per-stack checks and the hashed report (``franklin.joint_packaging.v1``).
* :func:`add_joint_module`, :func:`assembly_modules` — nested joint modules.
* :func:`package_all_movable_joints` — one call that packages every unpackaged
  revolute joint and (optionally) compiles them into a single actuation
  program.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly

#: Shared volume between a stack part and a link, beyond which the two are
#: judged to occupy the same space. A mounted gearset seated in its own bore is
#: mated (and skipped); anything unmated overlapping by more than this is a
#: collision, not a fit.
INTERFERENCE_TOLERANCE_M3 = 1e-6

#: How far above a fastener head a driver needs clear space, and how wide, for
#: the tool to reach it. Estimated envelope, not a specific driver SKU.
FASTENER_ACCESS_LENGTH_M = 0.060
FASTENER_ACCESS_START_M = -0.005
FASTENER_ACCESS_RADIUS_M = 0.020

#: Tree-joint kinds that must be packaged before a machine is fab-ready.
MOVABLE_JOINT_KINDS = frozenset({"revolute", "prismatic", "continuous"})


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ------------------------------------------------------------------ #
# Reports
# ------------------------------------------------------------------ #


class PackagingFinding(BaseModel):
    """One observation about a drive stack's packaging."""

    model_config = ConfigDict(extra="forbid")

    code: str
    passed: bool
    #: Which drive stack this finding belongs to.
    stack: str = ""
    detail: str = ""
    #: The failure cause emitted when ``passed`` is false. Kept explicit so the
    #: aggregate report can speak the vocabulary the gates expect
    #: (``unmounted_stack:``, ``stack_interference:``, ...).
    cause: str = ""
    recovery_options: list[str] = Field(default_factory=list)
    measured: dict[str, Any] = Field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class JointModuleBuild(BaseModel):
    """Result of packaging a nested joint module onto a parent."""

    model_config = ConfigDict(extra="forbid")

    name: str
    parent: str = ""
    parent_port: str = ""
    #: Instance id of the placed nested module, or empty when nothing was built.
    module_instance: str = ""
    bearing: str = ""
    designation: str = ""
    drive: dict[str, Any] | None = None
    mounted: bool = False
    problems: list[str] = Field(default_factory=list)

    @property
    def built(self) -> bool:
        return bool(self.module_instance) and not self.problems

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["built"] = self.built
        payload["fidelity"] = "estimated"
        payload["physical_validation"] = False
        return payload


class JointPackagingReport(BaseModel):
    """Hashed packaging verdict for every declared drive stack."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.joint_packaging.v1"
    assembly_id: str = ""
    passed: bool = True
    stack_count: int = 0
    findings: list[PackagingFinding] = Field(default_factory=list)
    causes: list[str] = Field(default_factory=list)
    recovery_options: list[str] = Field(default_factory=list)
    fidelity: str = "estimated"
    physical_validation: bool = False
    artifact_sha256: str = ""

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload


# ------------------------------------------------------------------ #
# Drive-stack ledger
# ------------------------------------------------------------------ #


@gated("joint_packaging.record_drive_stack")
def record_drive_stack(assembly: Assembly, build: Any) -> dict[str, Any]:
    """Record (or replace) a drive stack on the assembly, keyed by name.

    ``build`` may be a ``DriveStackBuild`` or an already-serialised dict. The
    ledger lives on ``assembly.parameter_records['drive_stacks']`` so a saved
    document carries its own packaging inputs.
    """

    record = build.as_dict() if hasattr(build, "as_dict") else dict(build)
    name = str(record.get("name") or "stack")
    stacks = assembly.parameter_records.get("drive_stacks")
    if not isinstance(stacks, list):
        stacks = []
    stacks = [
        item for item in stacks if not (isinstance(item, dict) and str(item.get("name")) == name)
    ]
    stacks.append(record)
    assembly.parameter_records["drive_stacks"] = stacks
    return record


def list_drive_stacks(assembly: Assembly) -> list[dict[str, Any]]:
    """Every drive stack declared on the assembly, in insertion order."""

    stacks = assembly.parameter_records.get("drive_stacks")
    if not isinstance(stacks, list):
        return []
    return [item for item in stacks if isinstance(item, dict)]


def list_movable_joints(assembly: Assembly) -> list[dict[str, Any]]:
    """The movable tree joints a machine must package to be fab-ready."""

    joints: list[dict[str, Any]] = []
    for mate in assembly.tree_mates():
        if mate.joint not in MOVABLE_JOINT_KINDS:
            continue
        joints.append(
            {
                "child": mate.child,
                "parent": mate.parent,
                "joint": mate.joint,
                "joint_axis": mate.joint_axis,
                "limits": list(mate.limits),
            }
        )
    return joints


def packaged_joint_ids(stacks: list[dict[str, Any]]) -> set[str]:
    """Joint children covered by a *mounted* drive stack.

    An unmounted stack does not package its joint — the parts are placed for
    inspection but nothing drives the joint yet, and that surfaces separately as
    an ``unmounted_stack`` finding.
    """

    covered: set[str] = set()
    for stack in stacks:
        if not isinstance(stack, dict):
            continue
        joint = str(stack.get("joint") or "")
        if joint and stack.get("mounted"):
            covered.add(joint)
    return covered


@gated("physical_agent.hardware.joint_packaging.routed_joint_ids")
def routed_joint_ids(assembly: Assembly) -> set[str]:
    """Movable joints covered by compiled physical remote-actuation routes.

    This is deliberately narrower than "has an actuation binding": a tendon
    joint counts only when the end-effector compiler placed its motor and
    retained a non-missing physical route status.
    """

    record = assembly.parameter_records.get("end_effector_program")
    if not isinstance(record, dict):
        return set()
    report = record.get("report")
    if not isinstance(report, dict):
        return set()
    existing = {item.instance_id for item in assembly.instances}
    covered: set[str] = set()
    for item in report.get("routed_joint_coverage") or []:
        if not isinstance(item, dict) or not item.get("packaged"):
            continue
        if str(item.get("motor_instance") or "") not in existing:
            continue
        joint = str(item.get("compiled_joint") or "")
        if joint:
            covered.add(joint)
    return covered


@gated("physical_agent.hardware.joint_packaging.assembly_modules")
def assembly_modules(assembly: Assembly) -> list[dict[str, Any]]:
    """Nested ``joint_module`` (subassembly) instances in the assembly."""

    modules: list[dict[str, Any]] = []
    for instance in assembly.instances:
        nested = getattr(instance, "nested_assembly", None)
        if nested is None:
            continue
        params = getattr(instance.part, "parameters", {}) or {}
        modules.append(
            {
                "instance_id": instance.instance_id,
                "module_id": params.get("module_id") or instance.part.id,
                "instance_count": len(nested.instances),
                "mate_count": len(nested.mates),
            }
        )
    return modules


# ------------------------------------------------------------------ #
# Geometry helpers
# ------------------------------------------------------------------ #


def _mated_pairs(assembly: Assembly) -> set[frozenset[str]]:
    """Instance pairs joined by a mate (any role)."""

    return {frozenset({mate.child, mate.parent}) for mate in assembly.mates}


def _local_aabbs(part: Any) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """Explicit collision boxes stored on a part, in local coordinates.

    Prefers ``convex_boxes`` / ``solid_aabbs`` when present so a part that
    declares its own collision proxy is not re-derived from display geometry.
    Returns ``None`` when no such proxy is declared.
    """

    params = getattr(part, "parameters", {}) or {}
    boxes = params.get("convex_boxes")
    if boxes is None:
        boxes = params.get("solid_aabbs")
    if not boxes:
        return None
    result: list[tuple[np.ndarray, np.ndarray]] = []
    for box in boxes:
        try:
            low = np.asarray(box[0], dtype=float).reshape(3)
            high = np.asarray(box[1], dtype=float).reshape(3)
        except Exception:
            continue
        result.append((np.minimum(low, high), np.maximum(low, high)))
    return result or None


def _instance_bounds(
    assembly: Assembly,
    instance_id: str,
    placements: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray] | None:
    """World-space AABB of an instance, preferring a declared collision proxy."""

    try:
        instance = assembly.instance(instance_id)
    except KeyError:
        return None
    placement = placements.get(instance_id)
    if placement is None:
        return None

    local = _local_aabbs(instance.part)
    if local is not None:
        matrix = np.asarray(placement.matrix)
        low = np.full(3, np.inf)
        high = np.full(3, -np.inf)
        for box_low, box_high in local:
            corners = np.array(
                [
                    [x, y, z]
                    for x in (box_low[0], box_high[0])
                    for y in (box_low[1], box_high[1])
                    for z in (box_low[2], box_high[2])
                ]
            )
            world = corners @ matrix[:3, :3].T + matrix[:3, 3]
            low = np.minimum(low, world.min(axis=0))
            high = np.maximum(high, world.max(axis=0))
        if np.all(np.isfinite(low)):
            return low, high

    mesh = instance.part.collision_mesh().transformed(placement)
    if not mesh.vertices:
        return None
    points, _ = mesh.as_arrays()
    if not len(points):
        return None
    return points.min(axis=0), points.max(axis=0)


def _instance_bound_boxes(
    assembly: Assembly,
    instance_id: str,
    placements: dict[str, Any],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """World AABBs per collision primitive, preserving structural cavities.

    A whole-part AABB fills the open centre of a tube and the cavity of a
    four-wall member. Per-primitive boxes remain conservative without erasing
    clearance that constructive geometry deliberately provides.
    """

    try:
        instance = assembly.instance(instance_id)
    except KeyError:
        return []
    placement = placements.get(instance_id)
    if placement is None:
        return []
    local = _local_aabbs(instance.part)
    if local is not None:
        matrix = np.asarray(placement.matrix)
        result: list[tuple[np.ndarray, np.ndarray]] = []
        for box_low, box_high in local:
            corners = np.array(
                [
                    [x, y, z]
                    for x in (box_low[0], box_high[0])
                    for y in (box_low[1], box_high[1])
                    for z in (box_low[2], box_high[2])
                ]
            )
            world = corners @ matrix[:3, :3].T + matrix[:3, 3]
            result.append((world.min(axis=0), world.max(axis=0)))
        return result

    result = []
    for solid in instance.part.solids:
        # A cut primitive is the absence of material, and it is routinely
        # modelled longer than the stock it passes through. Treating one as a
        # collision box turned every drilled hole into an obstruction.
        if solid.subtractive:
            continue
        if (
            solid.shape == "tube"
            and solid.radius_m is not None
            and solid.inner_radius_m is not None
            and solid.height_m is not None
        ):
            outer = float(solid.radius_m)
            inner = float(solid.inner_radius_m)
            half_height = float(solid.height_m) / 2.0
            # Four bars are a conservative proxy for annular material while
            # retaining the bore. A single tube AABB fills that bore and
            # falsely rejects a concentric shaft, motor, or reducer.
            local_boxes = [
                ((-outer, inner, -half_height), (outer, outer, half_height)),
                ((-outer, -outer, -half_height), (outer, -inner, half_height)),
                ((-outer, -inner, -half_height), (-inner, inner, half_height)),
                ((inner, -inner, -half_height), (outer, inner, half_height)),
            ]
            matrix = np.asarray(placement.matrix) @ np.asarray(solid.transform.matrix)
            for box_low, box_high in local_boxes:
                corners = np.array(
                    [
                        [x, y, z]
                        for x in (box_low[0], box_high[0])
                        for y in (box_low[1], box_high[1])
                        for z in (box_low[2], box_high[2])
                    ]
                )
                world = corners @ matrix[:3, :3].T + matrix[:3, 3]
                result.append((world.min(axis=0), world.max(axis=0)))
            continue
        mesh = solid.mesh().transformed(placement)
        if not mesh.vertices:
            continue
        points, _ = mesh.as_arrays()
        if len(points):
            result.append((points.min(axis=0), points.max(axis=0)))
    if result:
        return result
    box = _instance_bounds(assembly, instance_id, placements)
    return [] if box is None else [box]


def _aabb_overlap_volume_m3(
    a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]
) -> float:
    """Shared volume of two axis-aligned boxes (0 when they do not overlap)."""

    low = np.maximum(a[0], b[0])
    high = np.minimum(a[1], b[1])
    span = high - low
    if np.any(span <= 0):
        return 0.0
    return float(np.prod(span))


def _aabb_separation_m(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> float:
    """Gap between two axis-aligned boxes (0 when they overlap or touch)."""

    gap = np.maximum(np.maximum(b[0] - a[1], a[0] - b[1]), 0.0)
    return float(np.linalg.norm(gap))


# ------------------------------------------------------------------ #
# Per-stack packaging checks
# ------------------------------------------------------------------ #


def _as_stack_dict(stack: Any) -> dict[str, Any]:
    if isinstance(stack, dict):
        return stack
    if hasattr(stack, "as_dict"):
        return stack.as_dict()
    return dict(stack)


def _fastener_blocked(
    assembly: Assembly,
    fastener_id: str,
    placements: dict[str, Any],
    exclude: set[str],
) -> str | None:
    """Instance blocking driver access to a fastener head, or ``None``.

    The access envelope is a box rising from just under the head straight out
    along world +Z (the way a socket-head screw is driven once its head faces
    up). Any non-fastener instance outside the stack that reaches into that
    envelope is what a driver would hit first.
    """

    place = placements.get(fastener_id)
    if place is None:
        return None
    x, y, z = (float(value) for value in place.position_m)
    access = (
        np.array(
            [
                x - FASTENER_ACCESS_RADIUS_M,
                y - FASTENER_ACCESS_RADIUS_M,
                z + FASTENER_ACCESS_START_M,
            ]
        ),
        np.array(
            [
                x + FASTENER_ACCESS_RADIUS_M,
                y + FASTENER_ACCESS_RADIUS_M,
                z + FASTENER_ACCESS_LENGTH_M,
            ]
        ),
    )
    for instance in assembly.instances:
        oid = instance.instance_id
        if oid == fastener_id or oid in exclude:
            continue
        if str(getattr(instance.part, "category", "") or "") == "fastener":
            continue
        box = _instance_bounds(assembly, oid, placements)
        if box is None:
            continue
        if _aabb_overlap_volume_m3(access, box) > 0.0:
            return oid
    return None


@gated("joint_packaging.evaluate_stack_packaging")
def evaluate_stack_packaging(assembly: Assembly, stack: Any) -> list[PackagingFinding]:
    """Check one drive stack for mount, interference, and fastener access."""

    record = _as_stack_dict(stack)
    name = str(record.get("name") or "stack")
    mounted = bool(record.get("mounted"))
    stack_instances = {str(item) for item in (record.get("instances") or [])}

    findings: list[PackagingFinding] = [
        PackagingFinding(
            code="stack_mounted",
            passed=mounted,
            stack=name,
            cause=f"unmounted_stack:{name}",
            detail=(
                f"{name} is mounted to its joint"
                if mounted
                else f"{name} is not mated to its joint (mount=False leaves it "
                "placed for inspection only)"
            ),
            recovery_options=(
                []
                if mounted
                else [
                    "mount the drive stack (add_rotary_drive_stack mount=True) "
                    "so the actuator and reduction actually attach to the joint"
                ]
            ),
        )
    ]
    if not mounted:
        return findings

    try:
        placements = assembly.solve()
    except Exception as exc:  # pragma: no cover - defensive
        findings.append(
            PackagingFinding(
                code="stack_unsolvable",
                passed=False,
                stack=name,
                cause=f"stack_unsolvable:{name}",
                detail=f"could not solve placements for packaging: {exc}",
                recovery_options=["fix the mate graph so the design solves before checking fits"],
            )
        )
        return findings

    present = [
        item
        for item in stack_instances
        if item in {inst.instance_id for inst in assembly.instances}
    ]
    mated = _mated_pairs(assembly)

    seen_pairs: set[frozenset[str]] = set()
    for sid in present:
        stack_boxes = _instance_bound_boxes(assembly, sid, placements)
        if not stack_boxes:
            continue
        for other in assembly.instances:
            oid = other.instance_id
            if oid in stack_instances or oid == sid:
                continue
            pair = frozenset({sid, oid})
            if pair in mated or pair in seen_pairs:
                continue
            if assembly.contact_is_allowed(sid, oid):
                continue
            other_boxes = _instance_bound_boxes(assembly, oid, placements)
            if not other_boxes:
                continue
            volume = sum(
                _aabb_overlap_volume_m3(stack_box, other_box)
                for stack_box in stack_boxes
                for other_box in other_boxes
            )
            if volume > INTERFERENCE_TOLERANCE_M3:
                seen_pairs.add(pair)
                findings.append(
                    PackagingFinding(
                        code="stack_interference",
                        passed=False,
                        stack=name,
                        cause=f"stack_interference:{name}",
                        detail=(
                            f"{name}: {sid} occupies the same space as {oid} "
                            f"({volume * 1e9:.0f} mm^3 of overlap)"
                        ),
                        recovery_options=[
                            "move the drive stack off the link it drives, or "
                            "shorten/reposition the reduction so it clears",
                        ],
                        measured={
                            "stack_instance": sid,
                            "link": oid,
                            "overlap_volume_m3": volume,
                        },
                    )
                )

    for mate in assembly.mates:
        pair = {mate.child, mate.parent}
        if not (pair & stack_instances):
            continue
        for fid in (mate.child, mate.parent):
            try:
                inst = assembly.instance(fid)
            except KeyError:
                continue
            if str(getattr(inst.part, "category", "") or "") != "fastener":
                continue
            target = mate.parent if fid == mate.child else mate.child
            if target not in stack_instances:
                continue
            blocker = _fastener_blocked(assembly, fid, placements, stack_instances)
            if blocker is not None:
                findings.append(
                    PackagingFinding(
                        code="fastener_inaccessible",
                        passed=False,
                        stack=name,
                        cause=f"fastener_inaccessible:{fid}",
                        detail=(
                            f"a driver cannot reach {fid} on {name}: "
                            f"{blocker} blocks the head access"
                        ),
                        recovery_options=[
                            "relocate the blocking part or the fastener so a "
                            "driver reaches the head",
                            "use a captive or lower-profile fastener, or an "
                            "access hole through the obstruction",
                        ],
                        measured={"fastener": fid, "blocker": blocker},
                    )
                )
    return findings


@gated("joint_packaging.evaluate_joint_packaging")
def evaluate_joint_packaging(
    assembly: Assembly,
    *,
    stacks: list[dict[str, Any]] | None = None,
) -> JointPackagingReport:
    """Evaluate packaging for every declared drive stack; hash the report."""

    ledger = list(stacks) if stacks is not None else list_drive_stacks(assembly)
    findings: list[PackagingFinding] = []
    for stack in ledger:
        findings.extend(evaluate_stack_packaging(assembly, stack))

    causes: list[str] = []
    recovery: list[str] = []
    for finding in findings:
        if finding.passed:
            continue
        causes.append(finding.cause or f"{finding.code}:{finding.stack}")
        recovery.extend(finding.recovery_options)

    report = JointPackagingReport(
        assembly_id=getattr(assembly, "id", "") or "",
        passed=all(finding.passed for finding in findings),
        stack_count=len(ledger),
        findings=findings,
        causes=list(dict.fromkeys(causes)),
        recovery_options=list(dict.fromkeys(recovery)),
    )
    report.artifact_sha256 = report.as_dict()["artifact_sha256"]
    return report


# ------------------------------------------------------------------ #
# Nested joint modules
# ------------------------------------------------------------------ #


@gated("joint_packaging.add_joint_module")
def add_joint_module(
    editor: Any,
    *,
    name: str = "joint_module",
    parent: str | None = None,
    parent_port: str = "end_b",
    designation: str = "6001-2RS",
    limits: tuple[float, float] = (-1.2, 1.2),
    mount_drive: bool = True,
    actuator_builder: str = "hobby_servo",
    actuator_params: dict[str, Any] | None = None,
    gearset_builder: str = "strain_wave_gearset",
    gearset_params: dict[str, Any] | None = None,
) -> JointModuleBuild:
    """Package a nested joint module (bearing + optional drive) onto ``parent``.

    The module is a real editable subassembly: a bearing at its root, an
    optional actuator + reduction mated into it, promoted to a placeable part
    and attached to the host at ``parent_port``. It is morphology-neutral — a
    ``joint_module`` is a bearing and a drive, nothing about a body plan.

    ``actuator_params`` / ``gearset_params`` reach the builders unchanged. When
    they are omitted the fallback is chosen *for the named builder* rather than
    forced on it: this function used to hardcode ``frame='standard'``, so
    asking for a ``brushless_motor`` — which has no frame — produced a bare
    ``TypeError`` instead of a drive.
    """

    from .editor import make_part
    from .subassembly import (
        promote_assembly,
        rebase_nested_to_local,
        refresh_envelope_from_nested,
    )

    build = JointModuleBuild(
        name=name,
        parent=parent or "",
        parent_port=parent_port,
        designation=designation,
    )

    inner = Assembly(
        id=f"{name}_module",
        name=f"Joint module {name}",
        description="Bearing joint module with optional drive.",
        free_standing=False,
    )
    from .solids import Transform

    try:
        bearing_part = make_part("ball_bearing", {"designation": designation})
    except Exception as exc:
        build.problems.append(f"bearing build failed: {exc}")
        return build

    bearing_id = f"{name}_bearing"
    inner.add(bearing_id, bearing_part, world_transform=Transform())
    build.bearing = bearing_id

    drive_summary: dict[str, Any] | None = None
    if mount_drive:
        from .drive_stack import default_builder_parameters

        try:
            gear = make_part(
                gearset_builder,
                default_builder_parameters(gearset_builder, gearset_params),
            )
            act = make_part(
                actuator_builder,
                default_builder_parameters(actuator_builder, actuator_params),
            )
            gear_id = f"{name}_gearset"
            act_id = f"{name}_actuator"
            inner.add(gear_id, gear)
            inner.mate(gear_id, "output_flange", bearing_id, "bore", joint="fixed")
            inner.add(act_id, act)
            inner.mate(act_id, "output", gear_id, "input_bore", joint="fixed")
            drive_summary = {
                "actuator": act_id,
                "gearset": gear_id,
                "actuator_builder": actuator_builder,
                "gearset_builder": gearset_builder,
                "actuator_params": dict(actuator_params or {}),
                "gearset_params": dict(gearset_params or {}),
            }
        except Exception as exc:
            # A module without a drive is still a module; note the gap.
            build.problems.append(
                f"drive mount skipped: {type(exc).__name__}: {exc}. Pass "
                f"actuator_params suited to {actuator_builder!r} if the "
                "defaults do not fit it."
            )
            drive_summary = None
    build.drive = drive_summary

    try:
        inner.solve()
        module_part, _manifest = promote_assembly(
            inner, module_id=f"{name}_module", name=f"Joint module {name}"
        )
    except Exception as exc:
        build.problems.append(f"module promotion failed: {exc}")
        return build

    try:
        instance_id = editor.add_imported(module_part, instance_id=name)
    except Exception as exc:
        build.problems.append(f"module placement failed: {exc}")
        return build
    build.module_instance = instance_id

    live_instance = editor.assembly.instance(instance_id)
    live_instance.nested_assembly = rebase_nested_to_local(inner)
    try:
        refresh_envelope_from_nested(live_instance)
    except Exception:
        pass

    if parent:
        try:
            editor.mate(
                instance_id,
                "envelope_bottom",
                parent,
                parent_port,
                joint="fixed",
            )
            build.mounted = True
        except Exception as exc:
            build.problems.append(f"module mate failed: {exc}")

    # Persist the nested payload in the editor's history snapshot so a later
    # enter_subassembly sees it even after an undo/redo round-trip.
    try:
        editor._history[editor._cursor] = editor.assembly.model_copy(deep=True)
    except Exception:
        pass

    return build


# ------------------------------------------------------------------ #
# Package every movable joint at once
# ------------------------------------------------------------------ #

#: (slide_x_m, slide_y_m, offset_m) candidates to clear stack vs neighbours.
_CLEARANCE_CANDIDATES: tuple[tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),
    (0.08, 0.0, -0.02),
    (-0.08, 0.0, -0.02),
    (0.0, 0.08, -0.02),
    (0.0, -0.08, -0.02),
    (0.10, 0.0, -0.03),
    (0.12, 0.12, -0.04),
    (-0.12, -0.12, -0.04),
    (0.15, 0.15, -0.06),
    (-0.15, -0.15, -0.06),
    (0.0, 0.0, -0.05),
    (0.18, 0.0, -0.06),
)


@gated("physical_agent.hardware.joint_packaging.remount_drive_stack")
def remount_drive_stack(
    editor: Any,
    build: Any,
    *,
    mount_offset_m: float = 0.0,
    mount_slide_m: tuple[float, float] = (0.0, 0.0),
) -> bool:
    """Shift an existing gearset/housing mount without tearing the actuator free.

    Supports two topologies:

    * ``add_rotary_drive_stack`` packaging — gearset mated to the joint child.
    * ``drive_module`` / codesign — reducer housing fixed to a parent link, with
      the revolute carrier as a child of the housing.

    Updates the mount mate's offset/slide in place and re-solves.
    """

    gear_id = getattr(build, "gearset", None) or getattr(build, "housing", None) or ""
    joint_child = getattr(build, "joint", None) or ""
    if not gear_id:
        return False
    gear_mate = next(
        (
            item
            for item in editor.assembly.mates
            if item.child == gear_id and joint_child and item.parent == joint_child
        ),
        None,
    )
    if gear_mate is None:
        # Drive-module: housing is fixed onto a structural parent.
        gear_mate = next(
            (
                item
                for item in editor.assembly.mates
                if item.child == gear_id and item.joint == "fixed"
            ),
            None,
        )
    if gear_mate is None:
        return False
    prior_offset = float(gear_mate.offset_m)
    prior_slide = (float(gear_mate.slide_m[0]), float(gear_mate.slide_m[1]))
    gear_mate.offset_m = float(mount_offset_m)
    gear_mate.slide_m = (float(mount_slide_m[0]), float(mount_slide_m[1]))
    try:
        editor.assembly.solve()
    except Exception:
        gear_mate.offset_m = prior_offset
        gear_mate.slide_m = prior_slide
        try:
            editor.assembly.solve()
        except Exception:
            pass
        return False
    build.mounted = True
    record_drive_stack(editor.assembly, build)
    return True


@gated("physical_agent.hardware.joint_packaging.clear_stack_interference")
def clear_stack_interference(
    editor: Any,
    build: Any,
    *,
    candidates: tuple[tuple[float, float, float], ...] | None = None,
) -> dict[str, Any]:
    """Search mount slide/offset until the stack clears neighbouring links."""

    trials = candidates or _CLEARANCE_CANDIDATES
    attempts: list[dict[str, Any]] = []
    for slide_x, slide_y, offset in trials:
        if not remount_drive_stack(
            editor,
            build,
            mount_offset_m=offset,
            mount_slide_m=(slide_x, slide_y),
        ):
            attempts.append(
                {
                    "slide_m": [slide_x, slide_y],
                    "offset_m": offset,
                    "ok": False,
                    "reason": "remount_failed",
                }
            )
            continue
        findings = evaluate_stack_packaging(editor.assembly, build)
        interferences = [
            item for item in findings if item.code == "stack_interference" and not item.passed
        ]
        attempts.append(
            {
                "slide_m": [slide_x, slide_y],
                "offset_m": offset,
                "ok": not interferences,
                "interference_count": len(interferences),
            }
        )
        if not interferences:
            return {
                "cleared": True,
                "slide_m": [slide_x, slide_y],
                "offset_m": offset,
                "attempts": attempts,
            }
    # Restore the zero-shift mount so a failed search does not leave a random
    # mid-grid pose as the committed packaging state.
    remount_drive_stack(editor, build, mount_offset_m=0.0, mount_slide_m=(0.0, 0.0))
    return {"cleared": False, "attempts": attempts}


@gated("physical_agent.hardware.joint_packaging.package_all_movable_joints")
def package_all_movable_joints(
    editor: Any,
    *,
    mount: bool = True,
    actuator_builder: str = "hobby_servo",
    actuator_params: dict[str, Any] | None = None,
    gearset_builder: str = "strain_wave_gearset",
    gearset_params: dict[str, Any] | None = None,
    compile_program: bool = True,
    skip_packaged: bool = True,
    clear_interference: bool = True,
) -> dict[str, Any]:
    """Package every unpackaged revolute joint and compile them in one pass.

    When ``clear_interference`` is set, search mount slide/offset until each
    stack clears neighbouring links. Continuous evidence uses manufacturer
    gearset continuous at joint_output when the actuator has none — hobby
    continuous is never invented.

    ``actuator_params`` / ``gearset_params`` reach every stack this places, so
    packaging a whole robot with a named motor variant is one call rather than
    one call per joint followed by a rebuild.
    """

    from .drive_stack import add_rotary_drive_stack, bind_rotary_drive_stack
    from .fabrication_readiness import get_fab_ready_contract

    assembly = editor.assembly
    contract = get_fab_ready_contract(assembly)
    allowed = set(contract.allowed_unpackaged_joints)

    movable = list_movable_joints(assembly)
    already = packaged_joint_ids(list_drive_stacks(assembly)) if skip_packaged else set()

    packaged: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    builds: list[Any] = []

    for item in movable:
        child = item["child"]
        joint_kind = item["joint"]
        if child in allowed:
            skipped.append({"joint": child, "reason": "allowed_unpackaged"})
            continue
        if skip_packaged and child in already:
            skipped.append({"joint": child, "reason": "already_packaged"})
            continue
        if joint_kind not in {"revolute", "continuous"}:
            skipped.append(
                {
                    "joint": child,
                    "reason": f"not_rotary:{joint_kind}",
                    "detail": (f"a rotary drive stack does not drive a {joint_kind} joint"),
                }
            )
            continue
        build = add_rotary_drive_stack(
            editor,
            child,
            mount=mount,
            actuator_builder=actuator_builder,
            actuator_params=actuator_params,
            gearset_builder=gearset_builder,
            gearset_params=gearset_params,
            name=f"{child}_drive",
        )
        clearance: dict[str, Any] | None = None
        if mount and clear_interference and build.mounted:
            clearance = clear_stack_interference(editor, build)
        builds.append(build)
        entry = {
            "joint": child,
            "stack": build.name,
            "mounted": build.mounted,
            "built": build.built,
            "capability_status": build.capability_status,
            "problems": list(build.problems),
            "continuous_reference": getattr(build, "continuous_reference", "motor"),
            "continuous_torque_status": getattr(build, "continuous_torque_status", "missing"),
        }
        if clearance is not None:
            entry["clearance"] = clearance
            if not clearance.get("cleared"):
                entry["problems"] = [
                    *entry["problems"],
                    "stack packaging interference not cleared by mount slide/offset search",
                ]
        packaged.append(entry)

    compile_info: dict[str, Any] = {"attempted": False}
    if compile_program and builds:
        compile_info = _compile_packaged_stacks(editor, builds, bind_rotary_drive_stack)

    report = {
        "schema": "franklin.package_all_movable_joints.v1",
        "assembly_id": getattr(editor.assembly, "id", "") or "",
        "movable_joint_count": len(movable),
        "actuator_builder": actuator_builder,
        "actuator_params": dict(actuator_params or {}),
        "gearset_builder": gearset_builder,
        "gearset_params": dict(gearset_params or {}),
        "packaged": packaged,
        "skipped": skipped,
        "compile": compile_info,
        "clear_interference": clear_interference,
        "fidelity": "estimated",
        "physical_validation": False,
    }
    body = {k: v for k, v in report.items()}
    report["artifact_sha256"] = _sha256(body)
    editor.assembly.parameter_records["package_all_movable_joints"] = report
    return report


def _compile_packaged_stacks(
    editor: Any,
    builds: list[Any],
    bind_rotary_drive_stack: Any,
) -> dict[str, Any]:
    """Bind mounted stacks into one program, compile it, replace the assembly."""

    from .actuation_program import ActuationProgramSpec, compile_actuation_program

    bound: list[str] = []
    refused: list[dict[str, str]] = []
    actuators: list[Any] = []
    stages: list[Any] = []
    bindings: list[Any] = []

    for build in builds:
        try:
            report = bind_rotary_drive_stack(build)
        except Exception as exc:
            refused.append({"joint": build.joint, "reason": str(exc)})
            continue
        if report.program is None:
            for item in report.refused:
                refused.append(
                    {
                        "joint": str(item.get("joint") or build.joint),
                        "reason": str(item.get("reason") or "no binding"),
                    }
                )
            continue
        program = report.program
        actuators.extend(program.actuators)
        stages.extend(program.stages)
        bindings.extend(program.bindings)
        bound.extend(report.bound)

    if not actuators or not bindings:
        return {
            "attempted": True,
            "ok": False,
            "bound": bound,
            "refused": refused,
            "detail": "no drive stack produced a binding to compile",
        }

    try:
        merged = ActuationProgramSpec(
            id="package_all_movable_joints",
            name="Packaged drive stacks",
            coverage_required=False,
            actuators=actuators,
            stages=stages,
            bindings=bindings,
        )
        compiled, detail = compile_actuation_program(editor.assembly, merged)
        editor.replace_assembly(compiled)
    except Exception as exc:
        return {
            "attempted": True,
            "ok": False,
            "bound": bound,
            "refused": refused,
            "detail": f"actuation compile failed: {exc}",
        }

    return {
        "attempted": True,
        "ok": True,
        "bound": bound,
        "refused": refused,
        "program_id": merged.id,
        "compiled_sha256": (detail.get("compiled_sha256") if isinstance(detail, dict) else None),
    }


__all__ = [
    "PackagingFinding",
    "JointModuleBuild",
    "JointPackagingReport",
    "list_drive_stacks",
    "list_movable_joints",
    "packaged_joint_ids",
    "routed_joint_ids",
    "record_drive_stack",
    "assembly_modules",
    "evaluate_stack_packaging",
    "evaluate_joint_packaging",
    "add_joint_module",
    "package_all_movable_joints",
    "remount_drive_stack",
    "clear_stack_interference",
]
