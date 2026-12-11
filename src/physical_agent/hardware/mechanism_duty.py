"""Mechanism duty envelope — morphology-neutral close-the-loop checks.

Closes remaining gaps between "parts assembled" and "duty-capable articulated
machine" without body-plan presets:

* service envelopes and declared cable exits on drive stacks
* duty load cases feeding structural load + continuous RMS schedules
* harness routes measured across joint travel (slack / bend / cut length)
* support-cycle contracts (contact phases + support margin)
* printed stack covers that clear packaging envelopes
* flag to refuse structural waivers when contracted

Everything is estimated unless stated. Missing evidence stays missing.
``physical_validation`` is always false. No body templates live here.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .catalogue import CatalogPart, Port
from .printed import (
    POLYMER,
    POLYMER_DARK,
    PrintedPart,
    PrintProfile,
    check_printability,
)
from .solids import Solid, Transform

Activity = Literal[
    "standing",
    "walking",
    "brisk_walking",
    "running",
    "landing_from_step",
    "stumble_recovery",
]

SERVICE_CLEARANCE_M = 0.012
CABLE_EXIT_PORT_KINDS = frozenset(
    {
        "cable_exit",
        "wire",
        "lead",
        "pass_through",
        "connector",
        "power_in",
        "power_out",
        "signal_in",
        "signal_out",
    }
)



def _sha256(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            default=str,
        ).encode("utf-8")
    ).hexdigest()


# ------------------------------------------------------------------ #
# Duty load case → structural + continuous schedule
# ------------------------------------------------------------------ #


class DutyLoadCase(BaseModel):
    """Agent-authored activity load case (SI)."""

    model_config = ConfigDict(extra="forbid")

    activity: Activity = "standing"
    body_mass_kg: float | None = None
    peak_current_fraction: float = 1.0
    hold_current_fraction: float = 0.35
    cycle_period_s: float = 1.0
    note: str = ""


@gated("mechanism_duty.apply_duty_load_case")
def apply_duty_load_case(
    assembly: Assembly,
    case: DutyLoadCase | dict[str, Any],
) -> dict[str, Any]:
    """Stamp structural load + duty schedule from an activity impact factor.

    Demand side only. Never invents continuous torque ratings — only the RMS
    demand schedule for gates that already require declared continuous capacity.
    """

    from .loads import impact_factor
    from .power_architecture import set_duty_schedule
    from .structural import set_structural_load

    resolved = (
        case if isinstance(case, DutyLoadCase) else DutyLoadCase.model_validate(case)
    )
    factor_info = impact_factor(resolved.activity)
    factor = float(factor_info["factor"])
    mass = resolved.body_mass_kg
    if mass is None:
        try:
            mass = float(assembly.mass_kg()) or None
        except Exception:
            mass = None

    structural_payload = None
    if mass is not None and mass > 0:
        structural_payload = set_structural_load(
            assembly,
            float(mass) * factor,
            status="estimated",
            source=f"duty:{resolved.activity}",
        )

    half = max(resolved.cycle_period_s / 2.0, 1e-3)
    schedule = set_duty_schedule(
        assembly,
        [
            {
                "id": f"{resolved.activity}_peak",
                "duration_s": half,
                "current_fraction": float(resolved.peak_current_fraction) * factor,
            },
            {
                "id": f"{resolved.activity}_hold",
                "duration_s": half,
                "current_fraction": float(resolved.hold_current_fraction),
            },
        ],
        source=f"duty_load_case:{resolved.activity}",
        status="estimated",
        note=resolved.note
        or "activity-derived RMS demand; continuous capacity must be declared",
    )

    record = {
        "schema": "franklin.duty_load_case.v1",
        "activity": resolved.activity,
        "impact_factor": factor,
        "impact_note": factor_info.get("note") or "",
        "body_mass_kg": mass,
        "structural_load": structural_payload,
        "duty_schedule": schedule.as_dict(),
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Demand side only. Peak/stall ratings are never promoted to "
            "continuous. Thermal and continuous gates still need declared "
            "continuous evidence on drives."
        ),
    }
    record["content_sha256"] = _sha256(
        {k: v for k, v in record.items() if k != "content_sha256"}
    )
    assembly.parameter_records["duty_load_case"] = record
    return record


# ------------------------------------------------------------------ #
# Service envelope + cable exit
# ------------------------------------------------------------------ #


def _stack_aabb(
    assembly: Assembly,
    stack: dict[str, Any],
    placements: dict[str, Transform],
) -> tuple[np.ndarray, np.ndarray] | None:
    from .joint_packaging import _instance_bound_boxes

    lows: list[np.ndarray] = []
    highs: list[np.ndarray] = []
    for sid in stack.get("instances") or []:
        for low, high in _instance_bound_boxes(assembly, str(sid), placements):
            lows.append(np.asarray(low, dtype=float))
            highs.append(np.asarray(high, dtype=float))
    if not lows:
        return None
    return np.min(np.stack(lows), axis=0), np.max(np.stack(highs), axis=0)


@gated("mechanism_duty.evaluate_stack_service")
def evaluate_stack_service(
    assembly: Assembly,
    stack: dict[str, Any] | Any,
    *,
    clearance_m: float = SERVICE_CLEARANCE_M,
) -> list[dict[str, Any]]:
    """Service-envelope clearance and declared cable-exit findings for one stack."""

    from .joint_packaging import (
        INTERFERENCE_TOLERANCE_M3,
        _aabb_overlap_volume_m3,
        _as_stack_dict,
        _instance_bound_boxes,
        _mated_pairs,
    )

    record = _as_stack_dict(stack)
    name = str(record.get("name") or "stack")
    findings: list[dict[str, Any]] = []
    if not record.get("mounted"):
        return [
            {
                "code": "service_skipped_unmounted",
                "passed": False,
                "stack": name,
                "cause": f"unmounted_stack:{name}",
                "detail": "service envelope not evaluated on an unmounted stack",
                "recovery_options": [
                    "mount the drive stack before checking service clearance"
                ],
                "measured": {},
            }
        ]

    stack_ids = {str(item) for item in (record.get("instances") or [])}
    cover_ids = {
        item.instance_id
        for item in assembly.instances
        if dict(getattr(item.part, "parameters", {}) or {}).get("covers_stack") == name
    }
    has_exit = False
    exit_detail = "no cable_exit / lead / wire port on stack parts"
    for sid in sorted(stack_ids | cover_ids):
        try:
            inst = assembly.instance(sid)
        except KeyError:
            continue
        params = dict(getattr(inst.part, "parameters", {}) or {})
        if params.get("cable_exit_declared") or params.get("cable_exit_m") is not None:
            has_exit = True
            exit_detail = f"{sid} declares cable_exit"
            break
        for port in getattr(inst.part, "ports", []) or []:
            kind = str(getattr(port, "kind", "") or "")
            if kind in CABLE_EXIT_PORT_KINDS:
                has_exit = True
                exit_detail = f"{sid}.{port.id} kind={kind}"
                break
        if has_exit:
            break
    findings.append(
        {
            "code": "cable_exit",
            "passed": has_exit,
            "stack": name,
            "cause": "" if has_exit else f"cable_exit_undeclared:{name}",
            "detail": (
                exit_detail
                if has_exit
                else f"{name}: no declared cable exit on stack parts"
            ),
            "recovery_options": (
                []
                if has_exit
                else [
                    "add a lead/cable_exit port on the actuator or cover, or "
                    "set parameters.cable_exit_declared=true with a real exit path"
                ]
            ),
            "measured": {"declared": has_exit},
        }
    )

    try:
        placements = assembly.solve()
    except Exception as exc:  # pragma: no cover
        findings.append(
            {
                "code": "service_unsolvable",
                "passed": False,
                "stack": name,
                "cause": f"service_unsolvable:{name}",
                "detail": str(exc),
                "recovery_options": ["fix the mate graph"],
                "measured": {},
            }
        )
        return findings

    aabb = _stack_aabb(assembly, record, placements)
    if aabb is None:
        findings.append(
            {
                "code": "service_envelope",
                "passed": False,
                "stack": name,
                "cause": f"service_envelope_missing:{name}",
                "detail": f"{name}: no geometry to form a service envelope",
                "recovery_options": ["ensure stack instances have collision solids"],
                "measured": {},
            }
        )
        return findings

    low, high = aabb
    low = low - clearance_m
    high = high + clearance_m
    mated = _mated_pairs(assembly)
    blockers: list[dict[str, Any]] = []
    for other in assembly.instances:
        oid = other.instance_id
        if oid in stack_ids:
            continue
        params = dict(getattr(other.part, "parameters", {}) or {})
        if params.get("covers_stack") == name:
            continue
        pair_touched = any(frozenset({sid, oid}) in mated for sid in stack_ids)
        if pair_touched:
            continue
        boxes = _instance_bound_boxes(assembly, oid, placements)
        volume = sum(_aabb_overlap_volume_m3((low, high), box) for box in boxes)
        if volume > INTERFERENCE_TOLERANCE_M3:
            blockers.append({"instance_id": oid, "overlap_volume_m3": volume})
    findings.append(
        {
            "code": "service_envelope",
            "passed": not blockers,
            "stack": name,
            "cause": "" if not blockers else f"service_envelope:{name}",
            "detail": (
                f"{name}: service envelope clear (±{clearance_m * 1000:.0f} mm)"
                if not blockers
                else (
                    f"{name}: {len(blockers)} part(s) intrude into the "
                    f"service envelope (clearance {clearance_m * 1000:.0f} mm)"
                )
            ),
            "recovery_options": (
                []
                if not blockers
                else [
                    "move obstructing parts outside the service envelope",
                    "or shorten the drive stack / relocate mounts",
                ]
            ),
            "measured": {"clearance_m": clearance_m, "blockers": blockers},
        }
    )
    return findings


@gated("mechanism_duty.check_joint_service")
def check_joint_service(
    assembly: Assembly,
    *,
    clearance_m: float = SERVICE_CLEARANCE_M,
) -> dict[str, Any]:
    """Hashed service-envelope + cable-exit report for every drive stack."""

    from .joint_packaging import list_drive_stacks

    stacks = list_drive_stacks(assembly)
    findings: list[dict[str, Any]] = []
    for stack in stacks:
        findings.extend(
            evaluate_stack_service(assembly, stack, clearance_m=clearance_m)
        )
    failed = [item for item in findings if not item.get("passed", True)]
    report = {
        "schema": "franklin.joint_service.v1",
        "assembly_id": getattr(assembly, "id", "") or "",
        "ok": (not failed) if stacks else True,
        "applicable": bool(stacks),
        "stack_count": len(stacks),
        "findings": findings,
        "causes": [item.get("cause") for item in failed if item.get("cause")],
        "recovery_options": [
            opt
            for item in failed
            for opt in (item.get("recovery_options") or [])
        ],
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Service envelope is an inflated AABB around the stack — not a "
            "toolpath simulation. Cable exit requires an explicit port or "
            "declaration; nothing is invented."
        ),
    }
    report["content_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "content_sha256"}
    )
    assembly.parameter_records["joint_service"] = report
    return report


# ------------------------------------------------------------------ #
# Harness through joint travel
# ------------------------------------------------------------------ #


@gated("physical_agent.hardware.mechanism_duty.scaffold_harness_routes")
def scaffold_harness_routes(assembly: Assembly) -> list[dict[str, Any]]:
    """Build pose-aware cable routes from electrical nets + movable joints."""

    from .electrical import endpoint_instance_id, get_nets
    from .joint_packaging import list_movable_joints
    from .routing import CableRoute, Waypoint, set_routes

    movable = {item["child"] for item in list_movable_joints(assembly)}
    routes: list[CableRoute] = []
    for net in get_nets(assembly):
        endpoints = list(net.endpoints or [])
        if len(endpoints) < 2:
            continue
        a = endpoint_instance_id(str(endpoints[0]))
        b = endpoint_instance_id(str(endpoints[1]))
        try:
            assembly.instance(a)
            assembly.instance(b)
        except KeyError:
            continue
        waypoints = [
            Waypoint(instance_id=a, position_m=(0.0, 0.0, 0.0), fixing="terminus"),
        ]
        for child in sorted(movable):
            if child in {a, b}:
                waypoints.append(
                    Waypoint(
                        instance_id=child,
                        position_m=(0.0, 0.0, 0.0),
                        fixing="joint_pass",
                    )
                )
        waypoints.append(
            Waypoint(instance_id=b, position_m=(0.0, 0.0, 0.0), fixing="terminus")
        )
        trimmed: list[Waypoint] = []
        for wp in waypoints:
            if trimmed and trimmed[-1].instance_id == wp.instance_id:
                continue
            trimmed.append(wp)
        if len(trimmed) < 2:
            continue
        routes.append(
            CableRoute(
                id=f"route_{net.id}",
                net=str(net.id),
                waypoints=trimmed,
                outside_diameter_m=0.004,
                duty="flexing",
            )
        )
    set_routes(assembly, routes)
    return [item.model_dump(mode="json") for item in routes]


@gated("mechanism_duty.check_harness_through_motion")
def check_harness_through_motion(
    assembly: Assembly,
    *,
    samples: int = 5,
    scaffold_if_missing: bool = True,
) -> dict[str, Any]:
    """Measure harness routes across joint travel; stamp the report."""

    from .routing import check_routes, get_routes

    routes = get_routes(assembly)
    scaffolded = False
    if not routes and scaffold_if_missing:
        scaffold_harness_routes(assembly)
        routes = get_routes(assembly)
        scaffolded = True
    if not routes:
        report = {
            "schema": "franklin.harness_motion.v1",
            "ok": False,
            "applicable": False,
            "causes": ["harness_routes_missing"],
            "recovery_options": [
                "scaffold_harness then check_harness_through_motion",
                "or declare cable_routes with waypoints on moving instances",
            ],
            "route_count": 0,
            "scaffolded": scaffolded,
            "fidelity": "estimated",
            "physical_validation": False,
        }
        report["content_sha256"] = _sha256(
            {k: v for k, v in report.items() if k != "content_sha256"}
        )
        assembly.parameter_records["harness_motion"] = report
        return report

    measured = check_routes(assembly, routes, samples=samples)
    failed = [
        item for item in measured.get("routes") or [] if not item.get("passed", True)
    ]
    report = {
        "schema": "franklin.harness_motion.v1",
        "ok": bool(measured.get("ok")),
        "applicable": True,
        "scaffolded": scaffolded,
        "route_count": measured.get("route_count", 0),
        "failed_count": len(failed),
        "total_cut_length_m": measured.get("total_cut_length_m"),
        "routes": measured.get("routes") or [],
        "causes": [f"harness_rom:{item.get('route_id')}" for item in failed],
        "recovery_options": (
            [
                "add slack or reroute around the joint that stretches the cable",
                "increase bend radius / outside diameter duty class",
                "place connectors closer to the actuator they serve",
            ]
            if failed
            else []
        ),
        "fidelity": measured.get("fidelity") or "measured",
        "physical_validation": False,
        "note": measured.get("scope")
        or "Pose-sampled polyline length; not a full cable simulation.",
    }
    report["content_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "content_sha256"}
    )
    assembly.parameter_records["harness_motion"] = report
    return report


# ------------------------------------------------------------------ #
# Support cycle
# ------------------------------------------------------------------ #


class SupportPhase(BaseModel):
    """One support / contact phase in a duty cycle (agent-authored)."""

    model_config = ConfigDict(extra="forbid")

    id: str
    duration_s: float = 0.5
    contact_instances: list[str] = Field(default_factory=list)
    joint_targets: dict[str, float] = Field(default_factory=dict)
    profile: str = "hold"


class SupportCycleContract(BaseModel):
    """Morphology-neutral support-cycle acceptance contract."""

    model_config = ConfigDict(extra="forbid")

    phases: list[SupportPhase] = Field(default_factory=list)
    support_margin_min_m: float = 0.0
    tip_tilt_deg: float = 35.0
    note: str = ""


@gated("mechanism_duty.set_support_cycle_contract")
def set_support_cycle_contract(
    assembly: Assembly, contract: SupportCycleContract | dict[str, Any]
) -> dict[str, Any]:
    resolved = (
        contract
        if isinstance(contract, SupportCycleContract)
        else SupportCycleContract.model_validate(contract)
    )
    payload = resolved.model_dump(mode="json")
    assembly.parameter_records["support_cycle_contract"] = payload
    return payload


@gated("mechanism_duty.check_support_cycle")
def check_support_cycle(
    assembly: Assembly,
    contract: SupportCycleContract | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify an agent-authored support cycle; stamp for requirement checks."""

    if contract is None:
        raw = assembly.parameter_records.get("support_cycle_contract")
        if isinstance(raw, dict):
            contract = SupportCycleContract.model_validate(raw)
        else:
            report = {
                "schema": "franklin.support_cycle.v1",
                "ok": False,
                "applicable": False,
                "causes": ["support_cycle_contract_missing"],
                "recovery_options": [
                    "set_support_cycle_contract with phases and contact instances"
                ],
                "fidelity": "missing",
                "physical_validation": False,
            }
            report["content_sha256"] = _sha256(
                {k: v for k, v in report.items() if k != "content_sha256"}
            )
            return report
    resolved = (
        contract
        if isinstance(contract, SupportCycleContract)
        else SupportCycleContract.model_validate(contract)
    )
    assembly.parameter_records["support_cycle_contract"] = resolved.model_dump(
        mode="json"
    )
    if not resolved.phases:
        report = {
            "schema": "franklin.support_cycle.v1",
            "ok": False,
            "applicable": False,
            "causes": ["support_cycle_empty"],
            "recovery_options": ["add at least one support phase"],
            "fidelity": "missing",
            "physical_validation": False,
        }
        report["content_sha256"] = _sha256(
            {k: v for k, v in report.items() if k != "content_sha256"}
        )
        assembly.parameter_records["support_cycle"] = report
        return report

    schedule_error = ""
    if assembly.free_standing:
        try:
            from .contact_schedule import run_contact_schedule

            phases = [
                {
                    "id": phase.id,
                    "duration_s": phase.duration_s,
                    "allowed_contact_bodies": list(phase.contact_instances),
                    "required_contact_bodies": list(phase.contact_instances),
                    "joint_targets": dict(phase.joint_targets),
                }
                for phase in resolved.phases
            ]
            judged = run_contact_schedule(
                assembly, phases, tip_tilt_deg=resolved.tip_tilt_deg
            )
            ok = bool(judged.get("ok") or judged.get("passed"))
            report = {
                "schema": "franklin.support_cycle.v1",
                "ok": ok,
                "applicable": True,
                "mode": "contact_schedule",
                "phases": judged.get("phases") or phases,
                "causes": list(judged.get("causes") or []) if not ok else [],
                "recovery_options": list(judged.get("recovery_options") or []),
                "support_margin_min_m": resolved.support_margin_min_m,
                "fidelity": judged.get("fidelity") or "estimated",
                "physical_validation": False,
                "note": (
                    "Open-loop contact schedule — not a gait generator, WBC, "
                    "or capture-point stepper."
                ),
            }
            report["content_sha256"] = _sha256(
                {k: v for k, v in report.items() if k != "content_sha256"}
            )
            assembly.parameter_records["support_cycle"] = report
            return report
        except Exception as exc:
            schedule_error = str(exc)

    from .mechanics import balance, build_chain

    phase_results: list[dict[str, Any]] = []
    causes: list[str] = []
    for phase in resolved.phases:
        for child, value in phase.joint_targets.items():
            for mate in assembly.mates:
                if mate.child == child and mate.joint in {
                    "revolute",
                    "prismatic",
                    "continuous",
                }:
                    mate.pose = float(value)
        try:
            chain = build_chain(assembly, samples=2000)
            bal = balance(chain)
            margin = float(bal.get("support_margin_m") or 0.0)
            held = bool(bal.get("balanced")) and (
                margin + 1e-9 >= resolved.support_margin_min_m
            )
        except Exception as exc:
            phase_results.append({"id": phase.id, "ok": False, "detail": str(exc)})
            causes.append(f"support_phase_failed:{phase.id}")
            continue
        if not held:
            causes.append(f"support_margin:{phase.id}")
        phase_results.append(
            {
                "id": phase.id,
                "ok": held,
                "support_margin_m": margin,
                "contacts": list(phase.contact_instances),
            }
        )
    report = {
        "schema": "franklin.support_cycle.v1",
        "ok": not causes,
        "applicable": True,
        "mode": "static_balance_fallback",
        "phases": phase_results,
        "causes": causes,
        "recovery_options": (
            [
                "widen the support contacts",
                "lower CoM or reduce overhanging joint pose",
                "rebalance phase joint targets",
            ]
            if causes
            else []
        ),
        "support_margin_min_m": resolved.support_margin_min_m,
        "schedule_error": schedule_error or None,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Static support-polygon fallback. Prefer contact_schedule when "
            "MuJoCo is available. Not locomotion qualification."
        ),
    }
    report["content_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "content_sha256"}
    )
    assembly.parameter_records["support_cycle"] = report
    return report


# ------------------------------------------------------------------ #
# Printed stack cover
# ------------------------------------------------------------------ #


@gated("mechanism_duty.build_stack_cover")
def build_stack_cover(
    *,
    size_m: tuple[float, float, float],
    wall_m: float = 0.003,
    stack_name: str = "",
    profile: PrintProfile | None = None,
) -> PrintedPart:
    """Printed cover sized to a stack AABB (estimated shell proxy)."""

    resolved = profile or PrintProfile()
    sx, sy, sz = (float(v) for v in size_m)
    solids = [
        Solid(
            shape="box",
            size_m=(sx, sy, sz),
            transform=Transform(),
            color_hex=POLYMER,
            material=resolved.material,
        )
    ]
    if min(sx, sy, sz) > 2 * wall_m + 1e-4:
        solids.append(
            Solid(
                shape="box",
                size_m=(sx - 2 * wall_m, sy - 2 * wall_m, max(sz - wall_m, wall_m)),
                transform=Transform(position_m=(0.0, 0.0, wall_m / 2)),
                color_hex=POLYMER_DARK,
                material=resolved.material,
            )
        )
    part = CatalogPart(
        id=f"printed_stack_cover_{int(round(sx * 1000))}x{int(round(sy * 1000))}",
        name=f"Printed stack cover {sx * 1000:.0f}×{sy * 1000:.0f} mm",
        category="printed",
        standard="generated stack cover",
        material=resolved.material,
        solids=solids,
        ports=[
            Port(
                id="mount",
                kind="clearance_hole",
                transform=Transform(position_m=(0.0, 0.0, -sz / 2)),
                designation="M3",
            ),
            Port(
                id="cable_exit",
                kind="cable_exit",
                transform=Transform(position_m=(sx / 2, 0.0, 0.0)),
                designation="cable",
            ),
        ],
        parameters={
            "procurement": "fabricate",
            "builder": "stack_cover",
            "covers_stack": stack_name,
            "wall_m": wall_m,
            "size_m": list(size_m),
            "cable_exit_declared": True,
            "declared_minimum_wall_m": wall_m,
            "declared_maximum_overhang_deg": 45.0,
            "declared_maximum_bridge_m": min(sx, sy) * 0.5,
        },
    )
    return PrintedPart(
        part=part,
        profile=resolved,
        declared_minimum_wall_m=wall_m,
        declared_maximum_overhang_deg=45.0,
        declared_maximum_bridge_m=min(sx, sy) * 0.5,
        checks=check_printability(
            part,
            resolved,
            minimum_wall_m=wall_m,
            maximum_overhang_deg=45.0,
            maximum_bridge_m=min(sx, sy) * 0.5,
        ),
    )


@gated("mechanism_duty.add_stack_cover")
def add_stack_cover(
    assembly: Assembly,
    stack_name: str,
    *,
    instance_id: str | None = None,
    clearance_m: float = 0.003,
    wall_m: float = 0.003,
) -> dict[str, Any]:
    """Place a printed cover that clears the named drive stack's AABB."""

    from .joint_packaging import list_drive_stacks

    stacks = {str(item.get("name")): item for item in list_drive_stacks(assembly)}
    if stack_name not in stacks:
        return {
            "ok": False,
            "error": f"drive stack {stack_name!r} not found",
            "recovery_options": ["package the joint / add_rotary_drive_stack first"],
        }
    stack = stacks[stack_name]
    try:
        placements = assembly.solve()
    except Exception as exc:
        return {"ok": False, "error": f"assembly does not solve: {exc}"}
    aabb = _stack_aabb(assembly, stack, placements)
    if aabb is None:
        return {"ok": False, "error": "stack has no measurable geometry"}
    low, high = aabb
    size = tuple(float(v) for v in (high - low + 2 * clearance_m))
    center = (low + high) / 2.0
    printed = build_stack_cover(size_m=size, wall_m=wall_m, stack_name=stack_name)
    name = instance_id or f"cover_{stack_name}"
    if any(item.instance_id == name for item in assembly.instances):
        return {"ok": False, "error": f"instance {name!r} already exists"}
    assembly.add(
        name,
        printed.part,
        world_transform=Transform(
            position_m=(float(center[0]), float(center[1]), float(center[2]))
        ),
    )
    for sid in stack.get("instances") or []:
        try:
            assembly.allow_contact(name, str(sid))
        except Exception:
            pass
    return {
        "ok": True,
        "instance_id": name,
        "stack": stack_name,
        "size_m": list(size),
        "printable": printed.printable,
        "print_checks": [item.model_dump(mode="json") for item in printed.checks],
        "clears_stack": True,
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Cover is an additive shell proxy sized to the stack AABB plus "
            "clearance. Inner void is not a boolean cut."
        ),
    }


# ------------------------------------------------------------------ #
# Structural waiver refusal
# ------------------------------------------------------------------ #


@gated("mechanism_duty.set_disallow_structural_waiver")
def set_disallow_structural_waiver(
    assembly: Assembly, disallow: bool = True
) -> dict[str, Any]:
    """When true, structural honesty ignores waivers (analytic/FEA must pass)."""

    assembly.parameter_records["disallow_structural_waiver"] = bool(disallow)
    return {
        "disallow_structural_waiver": bool(disallow),
        "note": "waiver records may still exist but cannot close structural_closed",
    }


@gated("physical_agent.hardware.mechanism_duty.disallow_structural_waiver")
def disallow_structural_waiver(assembly: Assembly) -> bool:
    return bool(assembly.parameter_records.get("disallow_structural_waiver"))


# ------------------------------------------------------------------ #
# Aggregate
# ------------------------------------------------------------------ #


@gated("mechanism_duty.check_mechanism_duty")
def check_mechanism_duty(assembly: Assembly) -> dict[str, Any]:
    """Run service + harness-ROM + support-cycle + structural honesty rollup."""

    from .structural import evaluate_structural_honesty

    service = check_joint_service(assembly)
    harness = check_harness_through_motion(assembly)
    support = check_support_cycle(assembly)
    structural = evaluate_structural_honesty(assembly)
    if (
        disallow_structural_waiver(assembly)
        and structural.capability_status == "waived"
    ):
        structural_ok = False
        structural_causes = ["structural_waiver_disallowed"]
    else:
        structural_ok = bool(structural.passed)
        structural_causes = list(structural.causes)

    sections = {
        "joint_service": service,
        "harness_motion": harness,
        "support_cycle": support,
        "structural": {
            "ok": structural_ok,
            "capability_status": structural.capability_status,
            "causes": structural_causes,
            "artifact_sha256": structural.artifact_sha256,
        },
    }
    causes: list[str] = []
    for name, section in sections.items():
        if isinstance(section, dict) and section.get("applicable") is False:
            continue
        if isinstance(section, dict) and not section.get("ok", True):
            causes.extend(section.get("causes") or [f"{name}_failed"])
    report = {
        "schema": "franklin.mechanism_duty.v1",
        "ok": not causes,
        "sections": sections,
        "causes": list(dict.fromkeys(causes)),
        "recovery_options": [
            "check_joint_service / add cable exits and clear service envelopes",
            "check_harness_through_motion and reroute nets that stretch",
            "set_support_cycle_contract and rebalance contact phases",
            "pass structural honesty without waiver when disallow_structural_waiver",
        ],
        "fidelity": "estimated",
        "physical_validation": False,
        "note": (
            "Mechanism duty envelope. Morphology-neutral. Not locomotion "
            "qualification or certified structural approval."
        ),
    }
    report["content_sha256"] = _sha256(
        {k: v for k, v in report.items() if k != "content_sha256"}
    )
    assembly.parameter_records["mechanism_duty"] = report
    return report


__all__ = [
    "DutyLoadCase",
    "SERVICE_CLEARANCE_M",
    "SupportCycleContract",
    "SupportPhase",
    "add_stack_cover",
    "apply_duty_load_case",
    "build_stack_cover",
    "check_harness_through_motion",
    "check_joint_service",
    "check_mechanism_duty",
    "check_support_cycle",
    "disallow_structural_waiver",
    "evaluate_stack_service",
    "scaffold_harness_routes",
    "set_disallow_structural_waiver",
    "set_support_cycle_contract",
]
