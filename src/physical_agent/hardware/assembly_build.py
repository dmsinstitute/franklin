"""Shop build package for any assembly (morphology-neutral).

Mirrors the aerial package pattern without domain-specific avionics or
airworthiness language.

* ``build_ready`` — BOM lines resolve (kit / shopping completeness). Optional
  balance and requirements may still gate the shop package as before.
* ``fab_ready`` — Part-0 fabrication readiness gates all pass. Kit completeness
  alone never implies ``fab_ready``, locomotion, or physical validation.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from pathlib import Path
from typing import Any

from .fabrication_readiness import (
    FabReadyContract,
    evaluate_fabrication_readiness,
)
from .sourcing import bom_completeness, shopping_list, shopping_list_markdown


def _sha256(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _role_for_part(part: Any) -> str:
    category = str(getattr(part, "category", "") or "").lower()
    builder = str((getattr(part, "parameters", {}) or {}).get("builder") or "").lower()
    if category in {"actuation", "motor"} or "servo" in builder or "stepper" in builder:
        return "actuator"
    if category in {"transmission"} or "gear" in builder or "strain_wave" in builder:
        return "transmission"
    if category in {"fastener", "hardware"} or "bolt" in builder or "nut" in builder:
        return "fastener"
    if category in {"electronics", "controller"} or "board" in builder:
        return "electronics"
    return "structure"


def _fastener_bom_lines(assembly: Any) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """ISO designation order lines from ``fastener_schedule`` — no vendor SKUs."""

    from .fasteners import fastener_schedule

    try:
        schedule = fastener_schedule(assembly)
    except Exception:  # noqa: BLE001 — empty schedule is honest
        return [], None
    lines: list[dict[str, Any]] = []
    for order in schedule.get("order_lines") or []:
        designation = str(order.get("designation") or "").strip()
        if not designation:
            continue
        lines.append(
            {
                "part_id": designation,
                "name": designation,
                "quantity": int(order.get("quantity") or 0),
                "role": "fastener",
                "resolution": "order",
                "detail": (
                    "ISO / metric designation from fastener_schedule; "
                    "not a McMaster or MISUMI SKU"
                ),
                "order_as": designation,
                "alternates": [],
                "lead_time_status": "unknown",
                "lead_time_days": None,
                "evidence": {
                    "thread": order.get("thread"),
                    "property_class": order.get("property_class"),
                    "length_m": order.get("length_m"),
                    "head_style": order.get("head_style"),
                    "nuts": order.get("nuts"),
                    "washers": order.get("washers"),
                    "torque_nm": order.get("torque_nm"),
                    "torque_status": order.get("torque_status"),
                },
                "examples": [],
            }
        )
    return lines, schedule


def assembly_bill_of_materials(
    assembly: Any,
    *,
    balance: dict[str, Any] | None = None,
    requirements_passed: bool | None = None,
    readiness: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """BOM lines with role and obtainability resolution."""

    completeness = bom_completeness(assembly)
    by_part = {instance.part.id: instance.part for instance in assembly.instances}
    lines: list[dict[str, Any]] = []
    critical_missing = 0
    for item in completeness.lines:
        part = by_part.get(item.part_id)
        role = _role_for_part(part) if part is not None else "structure"
        resolution = item.resolution
        if resolution == "missing" and role in {"actuator", "transmission"}:
            critical_missing += 1
        lines.append(
            {
                "part_id": item.part_id,
                "name": getattr(part, "name", item.part_id) if part else item.part_id,
                "quantity": item.quantity,
                "role": role,
                "resolution": resolution,
                "detail": item.detail,
                "order_as": item.order_as,
                "alternates": list(item.alternates),
                "lead_time_status": item.lead_time_status,
                "lead_time_days": item.lead_time_days,
                "evidence": dict(item.evidence),
                "examples": list(item.examples),
            }
        )

    fastener_lines, schedule = _fastener_bom_lines(assembly)
    lines.extend(fastener_lines)

    shop = shopping_list(assembly)
    balance_ok = True if balance is None else bool(balance.get("held") or balance.get("passed"))
    req_ok = True if requirements_passed is None else bool(requirements_passed)
    kit_complete = critical_missing == 0 and all(
        line["resolution"] in {"designation", "fabricate", "order"} for line in lines
    )
    build_ready = bool(kit_complete and balance_ok and req_ok)
    if readiness is None:
        readiness = evaluate_fabrication_readiness(assembly).as_dict()
    fab_ready = bool(readiness.get("fab_ready"))
    fasteners_note = None
    if schedule is not None and fastener_lines:
        fasteners_note = (
            f"{len(fastener_lines)} ISO fastener designation(s) merged from "
            "fastener_schedule into the BOM (order resolution); not vendor SKUs"
        )
    payload = {
        "schema": "franklin.assembly.bom.v1",
        "assembly_id": getattr(assembly, "id", ""),
        "fidelity": "estimated",
        "physical_validation": False,
        "build_ready": build_ready,
        "fab_ready": fab_ready,
        "kit_complete": kit_complete,
        "critical_missing_actuation_lines": critical_missing,
        "lines": lines,
        "shopping_list": shop,
        "fastener_schedule_sha256": (schedule or {}).get("artifact_sha256"),
        "fasteners_note": fasteners_note,
        "balance_held": None if balance is None else balance_ok,
        "requirements_passed": requirements_passed,
        "fabrication_readiness_sha256": readiness.get("artifact_sha256"),
        "disclaimer": (
            "build_ready is shop kit completeness only. fab_ready requires "
            "Part-0 fabrication gates (interfaces, exports, evidence, process). "
            "Neither is locomotion qualification or physical validation. "
            "Fastener lines are ISO designations from the schedule, not invented "
            "vendor SKUs. Missing evidence stays missing."
        ),
    }
    payload["artifact_sha256"] = _sha256(
        {k: v for k, v in payload.items() if k != "artifact_sha256"}
    )
    return payload


@gated("assembly_build.write_assembly_build_package")
def write_assembly_build_package(
    assembly: Any,
    output_dir: Path | str,
    *,
    balance: dict[str, Any] | None = None,
    sizing: dict[str, Any] | None = None,
    requirements: dict[str, Any] | None = None,
    contract: FabReadyContract | None = None,
) -> dict[str, Any]:
    """Write BOM, shopping list, readiness, optional reports, and a hashed manifest."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    readiness_report = evaluate_fabrication_readiness(assembly, contract=contract)
    readiness = readiness_report.as_dict()
    req_passed = None if requirements is None else bool(requirements.get("passed"))
    bom = assembly_bill_of_materials(
        assembly,
        balance=balance,
        requirements_passed=req_passed,
        readiness=readiness,
    )
    files: dict[str, bytes] = {
        "bill_of_materials.json": (
            json.dumps(bom, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        ).encode("utf-8"),
        "fabrication_readiness.json": (
            json.dumps(readiness, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
        ).encode("utf-8"),
        "shopping_list.md": (shopping_list_markdown(assembly) + "\n").encode("utf-8"),
        "assembly.json": (
            json.dumps(
                assembly.model_dump(mode="json"),
                indent=2,
                sort_keys=True,
                ensure_ascii=True,
                default=str,
            )
            + "\n"
        ).encode("utf-8"),
        "README.md": (
            "# Assembly build package\n\n"
            f"Assembly: **{getattr(assembly, 'id', '')}**\n\n"
            f"Build-ready (kit): **{bom['build_ready']}**\n\n"
            f"Fab-ready (Part-0 gates): **{bom['fab_ready']}**\n\n"
            "## ORDER vs FABRICATE\n\n"
            "- **ORDER**: catalogue designations and ISO fastener lines "
            "(no prices or checkout).\n"
            "- **FABRICATE / PRINT**: custom / printed geometry from compile "
            "output.\n\n"
            f"{bom.get('fasteners_note') or 'No fastener schedule lines merged.'}\n\n"
            f"{bom['disclaimer']}\n"
        ).encode(),
    }
    if balance is not None:
        files["balance_report.json"] = (
            json.dumps(balance, indent=2, sort_keys=True, ensure_ascii=True, default=str)
            + "\n"
        ).encode("utf-8")
    if sizing is not None:
        files["sizing_report.json"] = (
            json.dumps(sizing, indent=2, sort_keys=True, ensure_ascii=True, default=str)
            + "\n"
        ).encode("utf-8")
    if requirements is not None:
        files["requirements_report.json"] = (
            json.dumps(
                requirements, indent=2, sort_keys=True, ensure_ascii=True, default=str
            )
            + "\n"
        ).encode("utf-8")

    written: list[str] = []
    hashes: dict[str, str] = {}
    for name, content in sorted(files.items()):
        path = output_dir / name
        path.write_bytes(content)
        written.append(str(path))
        hashes[name] = hashlib.sha256(content).hexdigest()
    manifest = {
        "schema": "franklin.assembly.build_package.v1",
        "assembly_id": getattr(assembly, "id", ""),
        "files": hashes,
        "build_ready": bom["build_ready"],
        "fab_ready": bom["fab_ready"],
        "fabrication_readiness_sha256": readiness.get("artifact_sha256"),
        "physical_validation": False,
        "artifact_sha256": _sha256(hashes),
        "note": (
            "fab_ready is not locomotion. build_ready is kit completeness only."
        ),
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    written.append(str(manifest_path))
    return {
        "output_dir": str(output_dir.resolve()),
        "written_files": written,
        "manifest": manifest,
        "bom": bom,
        "fabrication_readiness": readiness,
    }


__all__ = [
    "assembly_bill_of_materials",
    "write_assembly_build_package",
]
