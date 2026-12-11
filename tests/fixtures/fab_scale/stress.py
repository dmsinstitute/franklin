"""Fab-scale stress metrics: DoF, gates, hold, packaging, harness, BOM."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from physical_agent.hardware.sourcing import bom_completeness, shopping_list


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class FabScaleMetrics(BaseModel):
    """Hashed metrics for a humanoid-scale fab stress run (test fixture)."""

    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.fab_scale_stress.v1"
    assembly_id: str = ""
    dof_count: int = 0
    link_count: int = 0
    limb_count: int = 0
    bom_line_count: int = 0
    bom_complete: bool = False
    harness_length_m: float | None = None
    packaging_passed: bool | None = None
    packaging_collision_count: int = 0
    hold_judge: dict[str, Any] = Field(default_factory=dict)
    fab_ready: bool = False
    fab_ready_by_gate: dict[str, bool] = Field(default_factory=dict)
    causes: list[str] = Field(default_factory=list)
    locomotion_claim: bool = False
    physical_validation: bool = False
    fidelity: str = "estimated"
    artifact_sha256: str = ""
    note: str = (
        "Humanoid-scale means DoF/limb-count stress class for fab gates. "
        "This is not a walk claim and not physical validation."
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        body = {k: v for k, v in payload.items() if k != "artifact_sha256"}
        payload["artifact_sha256"] = _sha256(body)
        return payload


def run_fab_scale_stress(
    assembly: Assembly,
    *,
    contract: FabReadyContract | None = None,
    run_hold: bool = False,
) -> FabScaleMetrics:
    """Collect fab-scale stress metrics for a free-standing multi-limb fixture."""

    structure = assembly.parameter_records.get("articulated_structure") or {}
    fixture = assembly.parameter_records.get("fab_scale_fixture") or {}
    dof = int(
        structure.get("degree_of_freedom_count")
        or sum(1 for mate in assembly.mates if mate.joint != "fixed")
    )
    link_count = int(structure.get("link_count") or len(assembly.instances))
    limb_count = int(fixture.get("limb_count") or 0)

    completeness = bom_completeness(assembly)
    shop = shopping_list(assembly)
    bom_lines = len(completeness.lines) or len(shop.get("order") or []) + len(
        shop.get("fabricate") or []
    )

    packaging_passed: bool | None = None
    collision_count = 0
    try:
        from physical_agent.hardware.joint_packaging import (
            evaluate_joint_packaging,
            list_drive_stacks,
        )

        stacks = list_drive_stacks(assembly)
        if stacks:
            packaging = evaluate_joint_packaging(assembly, stacks=stacks)
            packaging_passed = packaging.passed
            collision_count = sum(
                1
                for finding in packaging.findings
                if (not finding.passed)
                and ("interfer" in finding.code or "envelope" in finding.code)
            )
            from physical_agent.hardware.joint_packaging import (
                list_movable_joints,
                packaged_joint_ids,
            )

            movable = list_movable_joints(assembly)
            covered = packaged_joint_ids(stacks)
            if any(item["child"] not in covered for item in movable):
                packaging_passed = False
        else:
            from physical_agent.hardware.joint_packaging import list_movable_joints

            packaging_passed = len(list_movable_joints(assembly)) == 0
    except Exception:
        packaging_passed = None

    hold_judge: dict[str, Any] = {
        "status": "skipped",
        "detail": "hold not requested",
    }
    hold_error: str | None = None
    if run_hold:
        if not assembly.free_standing:
            hold_judge = {
                "status": "not_applicable",
                "detail": "assembly is not free_standing",
            }
        else:
            try:
                from physical_agent.hardware.articulated import simulate_free_base_hold

                payload = simulate_free_base_hold(assembly, duration_s=0.3)
                balance = payload.get("motion_balance") or {}
                hold_judge = {
                    "status": "pass" if payload.get("passed") else "fail",
                    "passed": bool(payload.get("passed")),
                    "motion_balance": {
                        k: balance.get(k)
                        for k in (
                            "balanced",
                            "support_margin_m",
                            "tipped",
                            "fidelity",
                        )
                        if k in balance
                    },
                }
                assembly.parameter_records["free_base_hold"] = {
                    "passed": bool(payload.get("passed")),
                    "source": "fab_scale_stress",
                }
            except Exception as exc:
                hold_error = str(exc)
                hold_judge = {
                    "status": "unevaluated",
                    "detail": f"hold simulator unavailable: {exc}",
                    "passed": False,
                }

    harness_length: float | None = None
    try:
        from physical_agent.hardware.electrical import analyse_electrical
        from physical_agent.hardware.electrical import electrical_spec

        if any(electrical_spec(item.part) for item in assembly.instances):
            electrical = analyse_electrical(assembly)
            harness_length = float(electrical.harness_length_m)
    except Exception as exc:
        hold_error = hold_error or str(exc)
        harness_length = None

    gate_contract = contract or FabReadyContract(
        gates=[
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
        ],
        require_continuous_evidence=True,
        require_continuous_duty=False,
        require_bringup_pass=False,
    )
    readiness = evaluate_fabrication_readiness(assembly, contract=gate_contract)
    by_gate = {gate.id: gate.passed for gate in readiness.gates}

    metrics = FabScaleMetrics(
        assembly_id=getattr(assembly, "id", "") or "",
        dof_count=dof,
        link_count=link_count,
        limb_count=limb_count,
        bom_line_count=bom_lines,
        bom_complete=bool(completeness.complete),
        harness_length_m=harness_length,
        packaging_passed=packaging_passed,
        packaging_collision_count=collision_count,
        hold_judge=hold_judge,
        fab_ready=bool(readiness.fab_ready),
        fab_ready_by_gate=by_gate,
        causes=list(readiness.causes),
        locomotion_claim=False,
        physical_validation=False,
    )
    hashed = metrics.as_dict()
    metrics.artifact_sha256 = hashed["artifact_sha256"]
    assembly.parameter_records["fab_scale_stress"] = {
        "artifact_sha256": metrics.artifact_sha256,
        "dof_count": metrics.dof_count,
        "fab_ready": metrics.fab_ready,
        "causes": metrics.causes,
        "hold_error": hold_error,
    }
    return metrics
