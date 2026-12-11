"""Record fab exports and process recipes on the assembly (Part 2).

Part 0 gates read ``parameter_records['exports']`` and ``fab_process``.
These helpers write those records from STL/STEP export results and from
``write_fabrication_package`` — without inventing hashes or process steps.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any

from .assembly import Assembly
from .sourcing import FABRICATED_CATEGORIES, FABRICATED_SOURCES


def _exports_map(assembly: Assembly) -> dict[str, Any]:
    raw = assembly.parameter_records.get("exports")
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, list):
        out: dict[str, Any] = {}
        for item in raw:
            if isinstance(item, dict) and item.get("instance_id"):
                out[str(item["instance_id"])] = item
        return out
    return {}


@gated("fab_records.record_instance_export")
def record_instance_export(
    assembly: Assembly,
    instance_id: str,
    *,
    stl_sha256: str | None = None,
    step_sha256: str | None = None,
    content_sha256: str | None = None,
    path: str | None = None,
    process: dict[str, Any] | None = None,
    source: str = "export",
) -> dict[str, Any]:
    """Merge one instance export record; return the stored entry."""

    if not any((stl_sha256, step_sha256, content_sha256)):
        raise ValueError("record_instance_export needs at least one content hash")
    exports = _exports_map(assembly)
    entry = dict(exports.get(instance_id) or {})
    if stl_sha256:
        entry["stl_sha256"] = stl_sha256
    if step_sha256:
        entry["step_sha256"] = step_sha256
    if content_sha256:
        entry["content_sha256"] = content_sha256
    if path:
        entry["path"] = path
    if process:
        entry["process"] = dict(process)
    entry["source"] = source
    entry["instance_id"] = instance_id
    exports[instance_id] = entry
    assembly.parameter_records["exports"] = exports
    return entry


@gated("fab_records.record_exports_from_stl_result")
def record_exports_from_stl_result(
    assembly: Assembly, result: dict[str, Any]
) -> list[str]:
    """Record per-instance hashes from ``export_assembly_stl`` (parts mode)."""

    if not result.get("ok"):
        return []
    recorded: list[str] = []
    mode = str(result.get("mode") or "assembly")
    if mode == "parts":
        for entry in result.get("parts") or result.get("files") or []:
            if not isinstance(entry, dict):
                continue
            instance_id = entry.get("instance_id")
            digest = entry.get("sha256")
            if not instance_id or not digest:
                continue
            category = str(entry.get("category") or "")
            process = None
            if category in {"printed", "custom"}:
                process = {
                    "kind": "fff_print",
                    "status": "declared",
                    "material": entry.get("material"),
                }
            record_instance_export(
                assembly,
                str(instance_id),
                stl_sha256=str(digest),
                path=entry.get("file") or result.get("path"),
                process=process,
                source="stl_parts_export",
            )
            recorded.append(str(instance_id))
        # Some exporters nest under files without instance_id — also scan
        # part_entries-style lists under "part_entries".
        for entry in result.get("part_entries") or []:
            if not isinstance(entry, dict):
                continue
            instance_id = entry.get("instance_id")
            digest = entry.get("sha256")
            if not instance_id or not digest:
                continue
            if instance_id in recorded:
                continue
            record_instance_export(
                assembly,
                str(instance_id),
                stl_sha256=str(digest),
                path=entry.get("file"),
                process=(
                    {"kind": "fff_print", "status": "declared"}
                    if entry.get("category") in {"printed", "custom"}
                    else None
                ),
                source="stl_parts_export",
            )
            recorded.append(str(instance_id))
        return recorded

    # Assembly-mode STL: one compound mesh hash — attach to every fabricate
    # instance with an explicit compound note (not a silent per-part claim).
    digest = result.get("sha256")
    if not digest:
        return []
    for instance_id in _fabricate_instance_ids(assembly):
        record_instance_export(
            assembly,
            instance_id,
            stl_sha256=str(digest),
            path=result.get("path"),
            process={"kind": "compound_stl", "status": "estimated"},
            source="stl_assembly_export",
        )
        recorded.append(instance_id)
    return recorded


@gated("fab_records.record_exports_from_step_result")
def record_exports_from_step_result(
    assembly: Assembly, result: dict[str, Any]
) -> list[str]:
    """Record compound STEP hash on every fabricate instance."""

    if not result.get("ok"):
        return []
    digest = result.get("sha256")
    if not digest:
        return []
    recorded: list[str] = []
    for instance_id in _fabricate_instance_ids(assembly):
        record_instance_export(
            assembly,
            instance_id,
            step_sha256=str(digest),
            path=result.get("path"),
            process={"kind": "compound_step", "status": "estimated"},
            source="step_assembly_export",
        )
        recorded.append(instance_id)
    return recorded


def _fabricate_instance_ids(assembly: Assembly) -> list[str]:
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


@gated("physical_agent.hardware.fab_records.geometry_process_gaps")
def geometry_process_gaps(assembly: Assembly) -> list[dict[str, Any]]:
    """Fabricate parts whose geometry is not honest for cut/print process.

    Display-only / additive holes without boolean evidence are flagged
    ``geometry_process_gap`` rather than treated as printable cuts.
    """

    gaps: list[dict[str, Any]] = []
    for instance in assembly.instances:
        part = instance.part
        category = str(getattr(part, "category", "") or "")
        params = dict(getattr(part, "parameters", {}) or {})
        builder = str(params.get("builder") or "")
        procurement = str(params.get("procurement") or "")
        fabricate = (
            category in FABRICATED_CATEGORIES
            or builder in FABRICATED_SOURCES
            or procurement == "fabricate"
        )
        if not fabricate:
            continue
        hole_ports = [
            port
            for port in part.ports
            if port.kind in {"clearance_hole", "tapped_hole"}
        ]
        boolean_holes = params.get("boolean_holes")
        display_status = str(params.get("display_status") or "")
        collision_note = str(params.get("collision_note") or "")

        if hole_ports and boolean_holes is False:
            gaps.append(
                {
                    "instance_id": instance.instance_id,
                    "code": "geometry_process_gap",
                    "detail": (
                        "clearance/tapped holes are ports/display only; "
                        "no boolean cut evidence (boolean_holes=False)"
                    ),
                }
            )
        elif hole_ports and "holes are ports/display only" in collision_note:
            gaps.append(
                {
                    "instance_id": instance.instance_id,
                    "code": "geometry_process_gap",
                    "detail": collision_note,
                }
            )
        elif (
            category in {"printed", "custom"}
            and display_status == "additive"
            and hole_ports
            and boolean_holes is not True
        ):
            gaps.append(
                {
                    "instance_id": instance.instance_id,
                    "code": "geometry_process_gap",
                    "detail": (
                        "additive solids with hole ports but no boolean_holes=True"
                    ),
                }
            )
    return gaps


@gated("physical_agent.hardware.fab_records.seed_fab_process_from_package")
def seed_fab_process_from_package(
    assembly: Assembly,
    package: dict[str, Any] | Any,
    *,
    replace: bool = False,
) -> dict[str, Any]:
    """Build ``fab_process.steps`` from a fabrication package (cut/print/holes)."""

    if hasattr(package, "as_dict"):
        payload = package.as_dict()
    else:
        payload = dict(package)

    existing = assembly.parameter_records.get("fab_process")
    if isinstance(existing, dict) and existing.get("steps") and not replace:
        return existing

    steps: list[dict[str, Any]] = []
    for item in payload.get("cut_list") or []:
        steps.append(
            {
                "op": "cut_stock",
                "profile": item.get("profile"),
                "length_m": item.get("length_m"),
                "quantity": item.get("quantity"),
                "instances": list(item.get("instances") or []),
            }
        )
    for item in payload.get("printed_parts") or []:
        steps.append(
            {
                "op": "fff_print",
                "part_id": item.get("part_id"),
                "quantity": item.get("quantity"),
                "instances": list(item.get("instances") or []),
                "stl_sha256": item.get("sha256"),
            }
        )
    for item in payload.get("imported_parts") or []:
        steps.append(
            {
                "op": "import_cad",
                "part_id": item.get("part_id"),
                "quantity": item.get("quantity"),
                "stl_sha256": item.get("stl_sha256"),
                "step_sha256": item.get("step_sha256"),
            }
        )
    holes = payload.get("holes") or []
    if holes:
        steps.append(
            {
                "op": "drill_holes",
                "hole_count": len(holes),
                "note": "hole schedule from clearance/tapped ports",
            }
        )
    for item in payload.get("purchased_parts") or []:
        steps.append(
            {
                "op": "procure",
                "part_id": item.get("part_id"),
                "quantity": item.get("quantity"),
            }
        )

    if not steps:
        steps = [
            {
                "op": "inspect",
                "note": "empty fabrication package; no cut/print/hole ops derived",
            }
        ]

    record = {
        "status": "declared",
        "source": "fabrication_package",
        "steps": steps,
        "content_sha256": hashlib.sha256(
            json.dumps(steps, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    assembly.parameter_records["fab_process"] = record
    return record


@gated("physical_agent.hardware.fab_records.printability_failures")
def printability_failures(assembly: Assembly) -> list[dict[str, Any]]:
    """Failing printability checks for printed fabricate instances.

    Only evaluates when wall / overhang / bridge are already declared on the
    part — never invents process limits.
    """

    from .printed import PrintProfile, check_printability
    from .sourcing import FABRICATED_CATEGORIES, FABRICATED_SOURCES

    failures: list[dict[str, Any]] = []
    profile = PrintProfile()
    for instance in assembly.instances:
        part = instance.part
        category = str(getattr(part, "category", "") or "")
        params = dict(getattr(part, "parameters", {}) or {})
        builder = str(params.get("builder") or "")
        procurement = str(params.get("procurement") or "")
        fabricate = (
            category in FABRICATED_CATEGORIES
            or builder in FABRICATED_SOURCES
            or procurement == "fabricate"
        )
        if not fabricate or category not in {"printed", "custom"}:
            continue

        stored = params.get("printability")
        if isinstance(stored, dict) and stored.get("checks"):
            for check in stored["checks"]:
                if isinstance(check, dict) and not check.get("passed", True):
                    failures.append(
                        {
                            "instance_id": instance.instance_id,
                            "check": check.get("name") or "printability",
                            "detail": check.get("detail") or "stored printability failed",
                        }
                    )
            continue

        wall = params.get("declared_minimum_wall_m")
        if wall is None:
            wall = params.get("thickness_m", params.get("wall_m"))
        overhang = params.get("declared_maximum_overhang_deg")
        bridge = params.get("declared_maximum_bridge_m")
        if wall is None or overhang is None or bridge is None:
            continue

        for check in check_printability(
            part,
            profile,
            minimum_wall_m=float(wall),
            maximum_overhang_deg=float(overhang),
            maximum_bridge_m=float(bridge),
        ):
            if not check.passed:
                failures.append(
                    {
                        "instance_id": instance.instance_id,
                        "check": check.name,
                        "detail": check.detail,
                    }
                )
    return failures


@gated("fab_records.apply_fabrication_package_records")
def apply_fabrication_package_records(
    assembly: Assembly,
    package: dict[str, Any] | Any,
    *,
    seed_process: bool = True,
) -> dict[str, Any]:
    """Record printed/imported STL hashes onto fabricate instances + fab_process."""

    if hasattr(package, "as_dict"):
        payload = package.as_dict()
    else:
        payload = dict(package)

    recorded: list[str] = []
    for item in payload.get("printed_parts") or []:
        digest = item.get("sha256")
        if not digest:
            continue
        process = {
            "kind": "fff_print",
            "status": "declared",
            "material": item.get("material"),
            "file": item.get("file"),
        }
        for instance_id in item.get("instances") or []:
            record_instance_export(
                assembly,
                str(instance_id),
                stl_sha256=str(digest),
                path=item.get("file"),
                process=process,
                source="fabrication_package",
            )
            recorded.append(str(instance_id))

    # Imported parts are keyed by part_id; map to instances.
    imported_by_part = {
        item.get("part_id"): item for item in (payload.get("imported_parts") or [])
    }
    for instance in assembly.instances:
        item = imported_by_part.get(instance.part.id)
        if not item:
            continue
        record_instance_export(
            assembly,
            instance.instance_id,
            stl_sha256=item.get("stl_sha256"),
            step_sha256=item.get("step_sha256"),
            path=item.get("stl_file") or item.get("step_file"),
            process={"kind": "imported_cad", "status": "declared"},
            source="fabrication_package",
        )
        recorded.append(instance.instance_id)

    process = None
    if seed_process:
        process = seed_fab_process_from_package(assembly, payload, replace=False)

    return {
        "recorded_instances": sorted(set(recorded)),
        "fab_process": process or assembly.parameter_records.get("fab_process"),
        "geometry_process_gaps": geometry_process_gaps(assembly),
        "printability_failures": printability_failures(assembly),
    }


__all__ = [
    "apply_fabrication_package_records",
    "geometry_process_gaps",
    "printability_failures",
    "record_exports_from_step_result",
    "record_exports_from_stl_result",
    "record_instance_export",
    "seed_fab_process_from_package",
]
