"""Part-level manufacturing CAD release package generation.

The existing assembly STEP and drawing paths are useful handoffs but do not
give an agent a per-part release package.  This adapter creates one record per
fabricated instance, exports a real B-rep when CadQuery is available, writes a
dimensioned drawing and process/inspection manifest, and keeps any missing
detail as a blocking status.  It is morphology-neutral and applies equally to
frames, housings, brackets, airframes, tooling, and mechanisms.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .assembly import Assembly
from .cad_export import export_instance_step
from .drawing import part_drawing
from .release_detail import ReleaseDetailRecord
from .sourcing import FABRICATED_CATEGORIES, FABRICATED_SOURCES


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class ManufacturingCADConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    output_dir: str = "runs/manufacturing_cad"
    revision: str = "A"
    sheet: str = "A3"
    process_by_part: dict[str, str] = Field(default_factory=dict)
    tolerance_by_part: dict[str, str] = Field(default_factory=dict)
    inspection_by_part: dict[str, list[str]] = Field(default_factory=dict)
    structural_evidence_by_part: dict[str, str] = Field(default_factory=dict)
    require_structural_evidence: bool = False
    export_step: bool = True
    attach_release_records: bool = False


class ManufacturingPartArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    instance_id: str
    part_id: str
    revision: str
    model_status: str = "missing"
    model_path: str = ""
    model_sha256: str = ""
    drawing_status: str = "missing"
    drawing_path: str = ""
    drawing_sha256: str = ""
    drawing_kind: str = "manufacturing_detail_candidate"
    interface_refs: list[str] = Field(default_factory=list)
    process: str = ""
    tolerance_scheme: str = ""
    inspection_requirements: list[str] = Field(default_factory=list)
    structural_evidence_sha256: str = ""
    status: str = "missing"
    recovery_options: list[str] = Field(default_factory=list)


class ManufacturingCADResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = "franklin.manufacturing_cad.v1"
    assembly_id: str
    output_dir: str
    revision: str
    backend: str = "cadquery"
    status: str = "blocked"
    fidelity: str = "parametric_detailed_cad_candidate"
    parts: list[ManufacturingPartArtifact] = Field(default_factory=list)
    release_records: list[dict[str, Any]] = Field(default_factory=list)
    inspection_plan: list[dict[str, Any]] = Field(default_factory=list)
    process_plan: list[dict[str, Any]] = Field(default_factory=list)
    passed: bool = False
    physical_validation: bool = False
    artifact_sha256: str = ""
    not_included: list[str] = Field(
        default_factory=lambda: [
            "machine capability certification",
            "inspection measurements on manufactured parts",
            "automatic tolerance stack validation",
            "structural qualification without attached evidence",
        ]
    )

    def as_dict(self) -> dict[str, Any]:
        payload = self.model_dump(mode="json")
        payload["schema"] = payload.pop("schema_id")
        payload["artifact_sha256"] = _hash(
            {key: value for key, value in payload.items() if key != "artifact_sha256"}
        )
        return payload


def _fabricated(assembly: Assembly, instance: Any) -> bool:
    part = instance.part
    params = getattr(part, "parameters", {}) or {}
    return bool(
        getattr(part, "category", "") in FABRICATED_CATEGORIES
        or params.get("builder") in FABRICATED_SOURCES
        or params.get("procurement") == "fabricate"
    )


def _interfaces(assembly: Assembly, instance_id: str) -> list[str]:
    refs: set[str] = set()
    for mate in assembly.mates:
        if mate.parent == instance_id:
            refs.add(f"{instance_id}.{mate.parent_port}")
        if mate.child == instance_id:
            refs.add(f"{instance_id}.{mate.child_port}")
    return sorted(refs)


@gated("manufacturing_cad.generate_manufacturing_cad_package")
def generate_manufacturing_cad_package(
    assembly: Assembly,
    config: ManufacturingCADConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate part-level STEP/drawing/process/inspection artifacts."""

    resolved = (
        config
        if isinstance(config, ManufacturingCADConfig)
        else ManufacturingCADConfig.model_validate(config or {})
    )
    destination = Path(resolved.output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    parts: list[ManufacturingPartArtifact] = []
    release_records: list[dict[str, Any]] = []
    inspection_plan: list[dict[str, Any]] = []
    process_plan: list[dict[str, Any]] = []
    for instance in sorted(assembly.instances, key=lambda item: item.instance_id):
        if not _fabricated(assembly, instance):
            continue
        instance_dir = destination / "parts" / instance.instance_id
        instance_dir.mkdir(parents=True, exist_ok=True)
        interfaces = _interfaces(assembly, instance.instance_id)
        process = resolved.process_by_part.get(instance.instance_id, "")
        tolerance = resolved.tolerance_by_part.get(
            instance.part.id, resolved.tolerance_by_part.get(instance.instance_id, "")
        )
        inspection = list(resolved.inspection_by_part.get(instance.instance_id, []))
        structural = resolved.structural_evidence_by_part.get(instance.instance_id, "")
        model_status, model_path, model_hash = "missing", "", ""
        recovery: list[str] = []
        if resolved.export_step:
            try:
                exported = export_instance_step(
                    assembly, instance.instance_id, instance_dir / "model.step"
                )
                model_status, model_path, model_hash = (
                    "generated",
                    exported["path"],
                    exported["sha256"],
                )
            except Exception as exc:
                recovery.append(f"STEP export unavailable: {exc}")
        try:
            drawing = part_drawing(assembly, instance.instance_id, sheet=resolved.sheet)
            drawing_svg = drawing["svg"].replace(
                "Not a released manufacturing drawing.",
                "Parametric manufacturing-detail candidate; inspect before release.",
            )
            drawing_path = instance_dir / "drawing.svg"
            drawing_path.write_text(drawing_svg)
            drawing_status = "generated_candidate"
            drawing_hash = hashlib.sha256(drawing_svg.encode()).hexdigest()
        except Exception as exc:
            drawing_path, drawing_hash, drawing_status = Path(""), "", "missing"
            recovery.append(f"drawing generation unavailable: {exc}")
        if not interfaces:
            recovery.append("attach or define the part interfaces")
        if not tolerance:
            recovery.append("attach a tolerance scheme")
        if not process:
            recovery.append("define the manufacturing process")
        if not inspection:
            recovery.append("define inspection characteristics")
        if resolved.require_structural_evidence and not structural:
            recovery.append("attach structural evidence for the load-bearing part")
        status = "generated" if not recovery and model_status == "generated" else "missing"
        artifact = ManufacturingPartArtifact(
            instance_id=instance.instance_id,
            part_id=instance.part.id,
            revision=resolved.revision,
            model_status=model_status,
            model_path=model_path,
            model_sha256=model_hash,
            drawing_status=drawing_status,
            drawing_path=str(drawing_path.resolve()) if drawing_hash else "",
            drawing_sha256=drawing_hash,
            interface_refs=interfaces,
            process=process,
            tolerance_scheme=tolerance,
            inspection_requirements=inspection,
            structural_evidence_sha256=structural,
            status=status,
            recovery_options=list(dict.fromkeys(recovery)),
        )
        parts.append(artifact)
        release_records.append(
            ReleaseDetailRecord(
                instance_id=instance.instance_id,
                revision=resolved.revision,
                status="released" if status == "generated" else "missing",
                model_sha256=model_hash or None,
                drawing_sha256=drawing_hash or None,
                drawing_kind="manufacturing_detail" if status == "generated" else "missing",
                interface_refs=interfaces,
                part_class="load_bearing"
                if resolved.require_structural_evidence
                else "non_load_bearing",
                structural_evidence_sha256=structural or None,
            ).model_dump(mode="json")
        )
        process_plan.append(
            {"instance_id": instance.instance_id, "process": process, "revision": resolved.revision}
        )
        inspection_plan.append({"instance_id": instance.instance_id, "characteristics": inspection})

    passed = bool(parts) and all(item.status == "generated" for item in parts)
    result = ManufacturingCADResult(
        assembly_id=assembly.id,
        output_dir=str(destination.resolve()),
        revision=resolved.revision,
        status="generated" if passed else "blocked",
        parts=parts,
        release_records=release_records,
        inspection_plan=inspection_plan,
        process_plan=process_plan,
        passed=passed,
    )
    manifest_path = destination / "manufacturing_cad_manifest.json"
    manifest_path.write_text(json.dumps(result.as_dict(), indent=2, sort_keys=True) + "\n")
    payload = result.as_dict()
    payload["manifest_path"] = str(manifest_path.resolve())
    if resolved.attach_release_records and release_records:
        assembly.parameter_records["release_detail_records"] = release_records
    return payload


def manufacturing_cad_schema() -> dict[str, Any]:
    return {
        "config": ManufacturingCADConfig.model_json_schema(),
        "result": ManufacturingCADResult.model_json_schema(),
        "physical_validation": False,
        "fidelity": "parametric_detailed_cad_candidate",
    }


__all__ = [
    "ManufacturingCADConfig",
    "ManufacturingCADResult",
    "ManufacturingPartArtifact",
    "generate_manufacturing_cad_package",
    "manufacturing_cad_schema",
]
