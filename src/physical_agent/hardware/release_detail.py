"""Detailed-CAD release evidence for fabricated components.

Franklin can already produce a useful model envelope, a STEP/STL export, and a
general-arrangement SVG.  None of those, alone, is a manufacturing release.  A
released custom component has a revision-controlled detailed model and drawing,
explicitly covers the interfaces it must mate to, carries an applicable
tolerance scheme, and records the structural evidence for a part that carries
load.

This module does not generate missing detail from an envelope.  It makes the
missing work visible and provides a strict, hashable gate when that detail is
supplied from a real CAD/drawing workflow.
"""

from __future__ import annotations

from ..harness_gate import gated

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .assembly import Assembly
from .sourcing import FABRICATED_CATEGORIES, FABRICATED_SOURCES


def _hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


class ReleaseDetailRecord(BaseModel):
    """Release evidence for one fabricated assembly instance.

    ``drawing_kind`` has an intentionally narrow pass value.  Franklin's SVG
    generator identifies its output as a general arrangement, therefore it
    cannot accidentally satisfy a manufacturing-detail release record.
    """

    model_config = ConfigDict(extra="forbid")

    instance_id: str
    revision: str
    status: Literal["released", "missing"] = "missing"
    model_sha256: str | None = None
    drawing_sha256: str | None = None
    drawing_kind: Literal["manufacturing_detail", "general_arrangement", "missing"] = (
        "missing"
    )
    interface_refs: list[str] = Field(default_factory=list)
    part_class: Literal["load_bearing", "non_load_bearing"] = "non_load_bearing"
    structural_evidence_sha256: str | None = None
    note: str = ""

    @model_validator(mode="after")
    def _valid_record(self) -> ReleaseDetailRecord:
        if not self.instance_id.strip() or not self.revision.strip():
            raise ValueError("release detail needs instance_id and revision")
        if len(set(self.interface_refs)) != len(self.interface_refs):
            raise ValueError("release detail repeats an interface reference")
        if self.status == "released":
            if not self.model_sha256 or not self.drawing_sha256:
                raise ValueError("released detail needs model_sha256 and drawing_sha256")
            if self.drawing_kind != "manufacturing_detail":
                raise ValueError("released detail needs a manufacturing-detail drawing")
            if self.part_class == "load_bearing" and not self.structural_evidence_sha256:
                raise ValueError(
                    "released load-bearing detail needs structural_evidence_sha256"
                )
        return self


def get_release_detail_records(assembly: Assembly) -> list[ReleaseDetailRecord]:
    raw = assembly.parameter_records.get("release_detail_records") or []
    if not isinstance(raw, list):
        raise ValueError("release_detail_records must be a list")
    return [ReleaseDetailRecord.model_validate(item) for item in raw]


@gated("release_detail.set_release_detail_records")
def set_release_detail_records(
    assembly: Assembly,
    records: list[ReleaseDetailRecord] | list[dict[str, Any]],
) -> None:
    """Attach author-supplied release evidence without claiming it was generated."""

    resolved = [
        item if isinstance(item, ReleaseDetailRecord) else ReleaseDetailRecord.model_validate(item)
        for item in records
    ]
    duplicates = [
        item for item in {entry.instance_id for entry in resolved}
        if sum(entry.instance_id == item for entry in resolved) > 1
    ]
    if duplicates:
        raise ValueError(f"duplicate release detail instance ids {sorted(duplicates)}")
    assembly.parameter_records["release_detail_records"] = [
        item.model_dump(mode="json") for item in resolved
    ]


def _fabricated_instances(assembly: Assembly) -> list[str]:
    ids: list[str] = []
    for instance in assembly.instances:
        part = instance.part
        parameters = getattr(part, "parameters", {}) or {}
        if (
            str(getattr(part, "category", "") or "") in FABRICATED_CATEGORIES
            or str(parameters.get("builder") or "") in FABRICATED_SOURCES
            or str(parameters.get("procurement") or "") == "fabricate"
        ):
            ids.append(instance.instance_id)
    return sorted(ids)


def _mated_interfaces(assembly: Assembly, instance_id: str) -> list[str]:
    refs: set[str] = set()
    for mate in assembly.mates:
        if mate.parent == instance_id:
            refs.add(f"{instance_id}.{mate.parent_port}")
        if mate.child == instance_id:
            refs.add(f"{instance_id}.{mate.child_port}")
    return sorted(refs)


def _step_exports(assembly: Assembly) -> dict[str, str]:
    raw = assembly.parameter_records.get("exports") or {}
    entries: dict[str, Any] = {}
    if isinstance(raw, dict):
        entries = raw
    elif isinstance(raw, list):
        entries = {
            str(item["instance_id"]): item
            for item in raw
            if isinstance(item, dict) and item.get("instance_id")
        }
    return {
        instance_id: str(record["step_sha256"])
        for instance_id, record in entries.items()
        if isinstance(record, dict) and record.get("step_sha256")
    }


@gated("release_detail.check_release_detail")
def check_release_detail(assembly: Assembly) -> dict[str, Any]:
    """Evaluate detailed-release evidence without upgrading any physical claim."""

    from .gdt import check_tolerances, get_schemes

    fabricated = _fabricated_instances(assembly)
    records = {item.instance_id: item for item in get_release_detail_records(assembly)}
    step_exports = _step_exports(assembly)
    tolerance_report = check_tolerances(assembly)
    schemes = {item.part_id: item for item in get_schemes(assembly)}
    entries: list[dict[str, Any]] = []

    for instance_id in fabricated:
        instance = assembly.instance(instance_id)
        required_interfaces = _mated_interfaces(assembly, instance_id)
        record = records.get(instance_id)
        causes: list[str] = []
        recovery: list[str] = []
        if record is None:
            causes.append("release_detail_missing")
            recovery.append("attach a revisioned detailed-CAD release record")
            entries.append(
                {
                    "instance_id": instance_id,
                    "part_id": instance.part.id,
                    "passed": False,
                    "required_interfaces": required_interfaces,
                    "causes": causes,
                    "recovery_options": recovery,
                }
            )
            continue
        if record.status != "released":
            causes.append("release_detail_not_released")
        expected_step = step_exports.get(instance_id)
        if not expected_step:
            causes.append("release_step_export_missing")
            recovery.append("export the released detailed model as STEP")
        elif record.model_sha256 != expected_step:
            causes.append("release_model_hash_not_current_step")
            recovery.append("re-export STEP or update the release record after review")
        if record.drawing_kind != "manufacturing_detail":
            causes.append("manufacturing_detail_drawing_missing")
            recovery.append("attach a revisioned manufacturing-detail drawing")
        uncovered = sorted(set(required_interfaces) - set(record.interface_refs))
        if uncovered:
            causes.extend(f"release_interface_uncovered:{item}" for item in uncovered)
            recovery.append("cover every mated port on the released drawing/model")
        scheme = schemes.get(instance.part.id)
        if scheme is None:
            causes.append("tolerance_scheme_missing")
            recovery.append("attach a valid tolerance scheme for the fabricated part")
        elif scheme.validate_scheme():
            causes.append("tolerance_scheme_invalid")
            recovery.append("repair the declared tolerance scheme")
        if record.part_class == "load_bearing" and not record.structural_evidence_sha256:
            causes.append("release_structural_evidence_missing")
            recovery.append("attach the applicable analytic/FEA structural evidence hash")
        geometry_status = str(instance.part.parameters.get("geometry_status") or "")
        if geometry_status in {"constructive_shell", "envelope", "missing"}:
            causes.append(f"release_geometry_not_detailed:{geometry_status}")
            recovery.append("replace the envelope with release-detail B-rep geometry")
        entries.append(
            {
                "instance_id": instance_id,
                "part_id": instance.part.id,
                "revision": record.revision,
                "part_class": record.part_class,
                "required_interfaces": required_interfaces,
                "covered_interfaces": list(record.interface_refs),
                "expected_step_sha256": expected_step,
                "recorded_model_sha256": record.model_sha256,
                "tolerance_scheme_present": scheme is not None,
                "geometry_status": geometry_status or "unknown",
                "passed": not causes,
                "causes": list(dict.fromkeys(causes)),
                "recovery_options": list(dict.fromkeys(recovery)),
            }
        )

    causes = [cause for item in entries for cause in item["causes"]]
    payload = {
        "schema": "franklin.release_detail.v1",
        "assembly_id": assembly.id,
        "applicable": bool(fabricated),
        "passed": bool(fabricated) and not causes,
        "fabricated_instances": fabricated,
        "entries": entries,
        "tolerance_report_sha256": tolerance_report.get("artifact_sha256"),
        "causes": list(dict.fromkeys(causes)),
        "recovery_options": list(
            dict.fromkeys(option for item in entries for option in item["recovery_options"])
        ),
        "fidelity": "declared_release_detail_evidence",
        "physical_validation": False,
        "not_included": [
            "automatic conversion of envelope geometry to release CAD",
            "inspection of the physical manufactured part",
            "shop capability or tolerance-process validation",
        ],
    }
    payload["artifact_sha256"] = _hash(payload)
    return payload


__all__ = [
    "ReleaseDetailRecord",
    "check_release_detail",
    "get_release_detail_records",
    "set_release_detail_records",
]
