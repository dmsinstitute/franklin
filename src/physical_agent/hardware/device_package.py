"""Whole-device sharing container (`.fdev.zip`, spec v0.1).

Extends Franklin's existing shop build package (`franklin.assembly.build_package.v1`)
without replacing it or stripping geometry/meshes:

- Content-addressed ZIP (`device-manifest.json` + SHA-256 of every member + canonical `package_sha256`)
- Explicit `present` / `partial` / `missing` status across all 9 engineering sections
- WireViz-compatible YAML derived deterministically from `harness.json`
- ORDER vs FABRICATE/PRINT vs MISSING BOM split without invented vendor SKUs
- Separate SPDX licenses for hardware, software, and documentation (private-by-default)
- Open Know-How (`okh.yaml`) manifest generation plus explicit unmapped-fields list
- Non-destructive `import` that reruns deterministic checks and reports differences
  without overwriting recorded evidence or upgrading any evidence class
- Forking with `parent_package_sha256` and preserved evidence lineage
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import shutil
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..harness_gate import gated

SCHEMA_ID = "franklin.device_package.v0.1"
SPEC_VERSION = "0.1"
PACKAGE_EXTENSION = ".fdev.zip"
MEDIA_TYPE = "application/vnd.franklin.device+zip"
GALLERY_SCHEMA_VERSION = "0.1-reserved"
EVIDENCE_SCHEMA_ID = "franklin.device_package.evidence.v0.1"
FIRMWARE_MANIFEST_SCHEMA_ID = "franklin.device_package.firmware.v0.1"

DEFAULT_PRIVATE_LICENSE = "LicenseRef-Franklin-Private"

CANONICAL_SECTIONS: tuple[str, ...] = (
    "geometry",
    "electronics",
    "harness",
    "firmware",
    "bom",
    "fastener_schedule",
    "assembly_traveler",
    "requirements",
    "verification_evidence",
)

SectionStatus = Literal["present", "partial", "missing"]
EvidenceClass = Literal[
    "missing",
    "estimated",
    "declared",
    "computed",
    "measured",
    "manufacturer",
    "external_fea",
    "physical_validation",
]

EVIDENCE_RANK: dict[str, int] = {
    "missing": 0,
    "estimated": 1,
    "declared": 2,
    "computed": 3,
    "measured": 4,
    "manufacturer": 4,
    "external_fea": 5,
    "physical_validation": 6,
}

#: Evidence classes that must be backed by a hashed artifact inside the package.
ARTIFACT_BACKED_CLASSES: frozenset[str] = frozenset(
    {"measured", "manufacturer", "external_fea", "physical_validation"}
)

#: Unmappable FDP fields relative to Open Know-How (OKH v1.0).
OKH_UNMAPPABLE_FIELDS: tuple[str, ...] = (
    "package_sha256",
    "files.<path>.sha256",
    "evidence.build_ready",
    "evidence.fab_ready",
    "evidence.physical_validation",
    "evidence.claims.<id>.evidence_class",
    "sections.<name>.status=missing",
    "bom.order_vs_fabricate_split_without_skus",
    "import_non_upgrade_invariant",
    "provenance.fork_lineage_evidence_history",
    "shop-package/assembly.json",
)

#: Curated SPDX IDs commonly used for open hardware, code, and documentation, plus
#: valid SPDX simple/expression syntax and custom `LicenseRef-*` tokens.
_KNOWN_SPDX_IDS: frozenset[str] = frozenset(
    {
        "CERN-OHL-S-2.0",
        "CERN-OHL-P-2.0",
        "CERN-OHL-W-2.0",
        "CERN-OHL-1.2",
        "CERN-OHL-1.1",
        "TAPR-OHL-1.0",
        "OSHWA-1.0",
        "solderpad-hardware-2.0",
        "SHL-0.51",
        "SHL-2.0",
        "SHL-2.1",
        "CC-BY-4.0",
        "CC-BY-SA-4.0",
        "CC0-1.0",
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "ISC",
        "MPL-2.0",
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "LGPL-2.1-only",
        "LGPL-3.0-only",
        "AGPL-3.0-only",
        "Unlicense",
        DEFAULT_PRIVATE_LICENSE,
    }
)
_SPDX_TOKEN_RE = re.compile(r"^(?:LicenseRef-[A-Za-z0-9.-]+|[A-Za-z0-9][A-Za-z0-9.+-]*)$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ZIP_FIXED_TIME = (1980, 1, 1, 0, 0, 0)

_AUX_REPORT_FILENAMES: tuple[str, ...] = (
    "cad-report.json",
    "flight-screen.json",
    "gimbal-sweep.json",
    "gimbal-envelope.json",
    "bom_cost_breakdown.json",
)

_PACKAGE_EXTRA_MIMES: dict[str, str] = {
    ".json": "application/json",
    ".md": "text/markdown",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".step": "model/step",
    ".stp": "model/step",
    ".stl": "model/stl",
    ".3mf": "model/3mf",
    ".dxf": "image/vnd.dxf",
    ".pdf": "application/pdf",
    ".param": "text/plain",
    ".cfg": "text/plain",
    ".txt": "text/plain",
    ".py": "text/x-python",
    ".c": "text/x-c",
    ".h": "text/x-c",
    ".cpp": "text/x-c++",
    ".hpp": "text/x-c++",
    ".kicad_pcb": "application/x-kicad-pcb",
    ".kicad_sch": "application/x-kicad-schematic",
    ".kicad_pro": "application/json",
    ".gbr": "application/vnd.gerber",
    ".drl": "application/x-excellon",
    ".xml": "application/xml",
    ".bin": "application/octet-stream",
    ".hex": "application/octet-stream",
    ".apj": "application/json",
    ".uf2": "application/octet-stream",
    ".zip": MEDIA_TYPE,
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(
            payload,
            sort_keys=True,
            indent=2,
            ensure_ascii=True,
            default=str,
        )
        + "\n"
    ).encode("utf-8")


def _canonical_digest(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _media_type_for_archive_path(rel_path: str) -> str:
    suffix = Path(rel_path).suffix.lower()
    if suffix in _PACKAGE_EXTRA_MIMES:
        return _PACKAGE_EXTRA_MIMES[suffix]
    guessed, _ = mimetypes.guess_type(rel_path)
    return guessed or "application/octet-stream"


def _sanitize_slug(value: str, fallback: str = "device_package") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._")
    return cleaned or fallback


def is_valid_spdx_expression(value: str) -> bool:
    """Validate simple SPDX license identifiers, LicenseRef-*, and AND/OR/WITH expressions."""

    text = value.strip()
    if not text:
        return False
    if text in _KNOWN_SPDX_IDS:
        return True
    stripped = text.replace("(", " ").replace(")", " ")
    tokens = [tok for tok in stripped.split() if tok]
    if not tokens:
        return False
    operators = {"AND", "OR", "WITH"}
    expect_id = True
    for tok in tokens:
        if expect_id:
            if tok in operators or not _SPDX_TOKEN_RE.match(tok):
                return False
            expect_id = False
        else:
            if tok not in operators:
                return False
            expect_id = True
    return not expect_id


def _is_safe_archive_path(name: str) -> bool:
    if not name or "\\" in name or "\x00" in name:
        return False
    if name.startswith("/") or name.endswith("/"):
        return False
    posix = PurePosixPath(name)
    if posix.is_absolute():
        return False
    parts = posix.parts
    if not parts or any(part in {"", ".", ".."} for part in parts):
        return False
    return True


def _write_deterministic_zip(output_path: Path, members: dict[str, bytes]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for rel_path in sorted(members):
            if not _is_safe_archive_path(rel_path):
                raise ValueError(f"unsafe archive member path: {rel_path!r}")
            info = zipfile.ZipInfo(rel_path, date_time=_ZIP_FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, members[rel_path])


# ---------------------------------------------------------------------------
# Pydantic Models (strict schema)
# ---------------------------------------------------------------------------


class PackageFileEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sha256: str
    bytes: int = Field(ge=0)
    section: str
    role: str
    media_type: str

    @model_validator(mode="after")
    def _check_sha(self) -> PackageFileEntry:
        if not _SHA256_RE.match(self.sha256):
            raise ValueError(f"invalid sha256 digest: {self.sha256!r}")
        return self


class SectionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: SectionStatus
    files: list[str] = Field(default_factory=list)
    present_items: list[str] = Field(default_factory=list)
    missing_items: list[str] = Field(default_factory=list)
    detail: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    subject: str
    claim: str
    value: Any = None
    unit: str = ""
    status: Literal["pass", "fail", "unevaluated", "missing"]
    evidence_class: EvidenceClass
    source_file: str | None = None
    source_sha256: str | None = None
    note: str = ""


class EvidenceSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    build_ready: bool = False
    fab_ready: bool = False
    physical_validation: bool = False
    readiness_sha256: str | None = None
    shop_manifest_sha256: str | None = None
    claims: list[EvidenceClaim] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    not_included: list[str] = Field(default_factory=list)


class LicenseSet(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hardware: str = DEFAULT_PRIVATE_LICENSE
    software: str = DEFAULT_PRIVATE_LICENSE
    documentation: str = DEFAULT_PRIVATE_LICENSE

    @model_validator(mode="after")
    def _validate_spdx(self) -> LicenseSet:
        for field_name in ("hardware", "software", "documentation"):
            val = getattr(self, field_name)
            if not is_valid_spdx_expression(val):
                raise ValueError(
                    f"invalid SPDX license for {field_name}: {val!r}"
                )
        return self


class AuthorInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "missing"
    handle: str | None = None
    email: str | None = None
    organization: str | None = None
    url: str | None = None


class ForkAncestor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    package_id: str
    version: str
    package_sha256: str
    author: AuthorInfo
    note: str = ""
    evidence_snapshot: dict[str, Any] = Field(default_factory=dict)


class ChangelogEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    author: str
    summary: str
    parent_package_sha256: str | None = None


class ProvenanceInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    author: AuthorInfo = Field(default_factory=AuthorInfo)
    licenses: LicenseSet = Field(default_factory=LicenseSet)
    parent_package_sha256: str | None = None
    fork_lineage: list[ForkAncestor] = Field(default_factory=list)
    changelog: list[ChangelogEntry] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_parent(self) -> ProvenanceInfo:
        if self.parent_package_sha256 is not None:
            if not _SHA256_RE.match(self.parent_package_sha256):
                raise ValueError("parent_package_sha256 must be a 64-char hex SHA-256")
            if not self.fork_lineage:
                raise ValueError("forked package must preserve parent in fork_lineage")
        return self


class DistributionInfo(BaseModel):
    """Local-only now; fields align cleanly with a future gallery or registry layer."""

    model_config = ConfigDict(extra="forbid")

    visibility: Literal["private"] = "private"
    registry_uri: str | None = None
    canonical_url: str | None = None
    tags: list[str] = Field(default_factory=list)
    summary_image: str | None = None
    gallery_schema_version: str = GALLERY_SCHEMA_VERSION


class BomSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complete: bool = False
    order_count: int = 0
    fabricate_print_count: int = 0
    missing_count: int = 0
    order_lines: list[dict[str, Any]] = Field(default_factory=list)
    fabricate_print_lines: list[dict[str, Any]] = Field(default_factory=list)
    missing_lines: list[dict[str, Any]] = Field(default_factory=list)
    sourcing_status: Literal["unsourced"] = "unsourced"
    lead_time_status: Literal["missing"] = "missing"
    note: str = (
        "Catalogue designations and ISO standards only; zero invented SKUs, "
        "prices, or vendor stock claims."
    )


class DevicePackageManifest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    schema_id: str = Field(default=SCHEMA_ID, alias="schema")
    spec_version: str = SPEC_VERSION
    package_id: str
    title: str
    description: str = ""
    version: str = "0.1.0"
    assembly_id: str
    package_sha256: str = ""
    files: dict[str, PackageFileEntry] = Field(default_factory=dict)
    sections: dict[str, SectionRecord] = Field(default_factory=dict)
    bom: BomSummary = Field(default_factory=BomSummary)
    evidence: EvidenceSummary = Field(default_factory=EvidenceSummary)
    provenance: ProvenanceInfo = Field(default_factory=ProvenanceInfo)
    distribution: DistributionInfo = Field(default_factory=DistributionInfo)
    okh_unmapped_fields: list[str] = Field(default_factory=lambda: list(OKH_UNMAPPABLE_FIELDS))

    def to_payload(self, *, include_digest: bool = True) -> dict[str, Any]:
        data = self.model_dump(mode="json", by_alias=True)
        if not include_digest:
            data.pop("package_sha256", None)
        return data

    def compute_digest(self) -> str:
        return _canonical_digest(self.to_payload(include_digest=False))

    def finalized(self) -> DevicePackageManifest:
        digest = self.compute_digest()
        return self.model_copy(update={"package_sha256": digest})


class PackageFault(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: str
    severity: Literal["error", "warning"] = "error"
    path: str = ""
    detail: str
    recovery_options: list[str] = Field(default_factory=list)


class ValidationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = Field(default="franklin.device_package.validation.v0.1", alias="schema")
    ok: bool
    package_id: str = ""
    package_sha256: str = ""
    faults: list[PackageFault] = Field(default_factory=list)
    warnings: list[PackageFault] = Field(default_factory=list)
    sections: dict[str, str] = Field(default_factory=dict)
    evidence_summary: dict[str, Any] = Field(default_factory=dict)
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True)


class CheckDiff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_id: str
    field: str
    recorded: Any = None
    recomputed: Any = None
    status: Literal["match", "differ", "missing_recorded", "not_recomputed"]
    detail: str = ""


class ImportReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_id: str = Field(default="franklin.device_package.import.v0.1", alias="schema")
    ok: bool
    package_id: str = ""
    package_sha256: str = ""
    assembly_id: str = ""
    assembly_name: str = ""
    instance_count: int = 0
    extract_dir: str | None = None
    validation: ValidationReport
    faults: list[PackageFault] = Field(default_factory=list)
    recorded_evidence: dict[str, Any] = Field(default_factory=dict)
    recomputed_checks: dict[str, Any] = Field(default_factory=dict)
    evidence_diff: list[CheckDiff] = Field(default_factory=list)
    evidence_upgraded: bool = False
    physical_validation: bool = False

    def as_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", by_alias=True)


class ImportedDevicePackage:
    """In-memory handle returned by ``import_device_package``."""

    def __init__(
        self,
        *,
        report: ImportReport,
        manifest: DevicePackageManifest | None,
        assembly: Any | None,
        extract_dir: Path | None,
        source_path: Path,
    ) -> None:
        self.report = report
        self.manifest = manifest
        self.assembly = assembly
        self.extract_dir = extract_dir
        self.source_path = source_path

    def as_dict(self) -> dict[str, Any]:
        return self.report.as_dict()


# ---------------------------------------------------------------------------
# WireViz YAML & OKH v1.0 Conversions
# ---------------------------------------------------------------------------


def _endpoint_instance(endpoint: str) -> str:
    return endpoint.split(".", 1)[0].strip() if endpoint else "unknown"


def _endpoint_pin_index(
    endpoint: str,
    net: str,
    pin_maps_by_inst: dict[str, list[dict[str, Any]]],
    next_fallback_pin: dict[str, int],
) -> int:
    inst = _endpoint_instance(endpoint)
    pins = pin_maps_by_inst.get(inst) or []
    for item in pins:
        if net and item.get("net") == net and str(item.get("pin", "")).isdigit():
            return int(str(item["pin"]))
    port_hint = endpoint.split(".", 1)[1].strip().lower() if "." in endpoint else ""
    for item in pins:
        sig = str(item.get("signal") or "").lower()
        if port_hint and sig and port_hint in sig and str(item.get("pin", "")).isdigit():
            return int(str(item["pin"]))
    idx = next_fallback_pin.get(inst, 1)
    next_fallback_pin[inst] = idx + 1
    return idx


def harness_to_wireviz_yaml(harness_payload: dict[str, Any]) -> str:
    """Convert a `franklin.harness_package.v1` JSON object into WireViz-compatible YAML."""

    pin_maps_raw = list(harness_payload.get("pin_maps") or [])
    pin_maps_by_inst: dict[str, list[dict[str, Any]]] = {
        str(pm.get("connector_instance") or ""): list(pm.get("pins") or [])
        for pm in pin_maps_raw
        if isinstance(pm, dict) and pm.get("connector_instance")
    }

    connectors: dict[str, Any] = {}
    for conn in list(harness_payload.get("connectors") or []):
        if not isinstance(conn, dict):
            continue
        inst_id = str(conn.get("instance_id") or "").strip()
        if not inst_id:
            continue
        pins = pin_maps_by_inst.get(inst_id) or []
        pincount = int(conn.get("pin_count") or len(pins) or 1)
        pinlabels: list[str] = []
        if pins:
            ordered = sorted(
                pins,
                key=lambda item: (
                    int(item["pin"]) if str(item.get("pin", "")).isdigit() else 9999,
                    str(item.get("pin", "")),
                ),
            )
            pinlabels = [
                str(item.get("signal") if item.get("signal") not in (None, "") else "missing")
                for item in ordered
            ]
        entry: dict[str, Any] = {
            "type": str(conn.get("series") or "connector"),
            "subtype": str(conn.get("gender") or "plug"),
            "pincount": max(pincount, len(pinlabels), 1),
        }
        if pinlabels:
            entry["pinlabels"] = pinlabels
        if conn.get("part_id"):
            entry["mpn"] = str(conn["part_id"])
        connectors[inst_id] = entry

    cables: dict[str, Any] = {}
    connections: list[list[dict[str, list[int]]]] = []
    next_fallback_pin: dict[str, int] = {}

    for idx, cut in enumerate(list(harness_payload.get("cut_list") or []), start=1):
        if not isinstance(cut, dict):
            continue
        label = _sanitize_slug(str(cut.get("label") or f"W{idx:03d}"), f"W{idx:03d}")
        from_ep = str(cut.get("from_endpoint") or "unknown")
        to_ep = str(cut.get("to_endpoint") or "unknown")
        net = str(cut.get("net") or "")
        from_inst = _endpoint_instance(from_ep)
        to_inst = _endpoint_instance(to_ep)
        for inst_id, ep in ((from_inst, from_ep), (to_inst, to_ep)):
            if inst_id not in connectors:
                connectors[inst_id] = {
                    "style": "simple",
                    "type": "endpoint",
                    "pincount": 1,
                    "pinlabels": [ep],
                }
        cable_entry: dict[str, Any] = {
            "wirecount": 1,
            "length": round(float(cut.get("cut_length_m") or 0.0), 4),
            "category": "bundle",
        }
        if cut.get("awg") is not None:
            cable_entry["gauge"] = f"{cut['awg']} AWG"
        notes_parts = [f"net={net or 'missing'}", f"kind={cut.get('kind') or 'unknown'}"]
        if cut.get("loom"):
            notes_parts.append(f"loom={cut['loom']}")
        if cut.get("branch_current_a") is not None:
            notes_parts.append(f"current_a={cut['branch_current_a']}")
        if cut.get("voltage_drop_v") is not None:
            notes_parts.append(f"vdrop_v={cut['voltage_drop_v']}")
        if cut.get("awg") is None:
            notes_parts.append("gauge=missing")
        cable_entry["notes"] = " ".join(notes_parts)
        cables[label] = cable_entry

        from_pin = _endpoint_pin_index(from_ep, net, pin_maps_by_inst, next_fallback_pin)
        to_pin = _endpoint_pin_index(to_ep, net, pin_maps_by_inst, next_fallback_pin)
        if from_inst in connectors and from_pin > int(connectors[from_inst]["pincount"]):
            connectors[from_inst]["pincount"] = from_pin
        if to_inst in connectors and to_pin > int(connectors[to_inst]["pincount"]):
            connectors[to_inst]["pincount"] = to_pin
        connections.append(
            [
                {from_inst: [from_pin]},
                {label: [1]},
                {to_inst: [to_pin]},
            ]
        )

    doc = {
        "metadata": {
            "title": str(harness_payload.get("assembly_id") or "franklin_harness"),
            "source_schema": str(harness_payload.get("schema") or "franklin.harness_package.v1"),
            "artifact_sha256": str(harness_payload.get("artifact_sha256") or ""),
            "physical_validation": bool(harness_payload.get("physical_validation", False)),
        },
        "connectors": connectors,
        "cables": cables,
        "connections": connections,
    }
    banner = (
        "# WireViz-compatible harness derived deterministically from harness/harness.json.\n"
        "# EMC/SI and hardware crimp/continuity bench verification remain open (physical_validation: false).\n"
    )
    return banner + yaml.safe_dump(doc, sort_keys=False, default_flow_style=False)


def build_okh_manifest(manifest: DevicePackageManifest) -> dict[str, Any]:
    """Map FDP v0.1 metadata into an IoPA Open Know-How (OKH v1.0) manifest dict."""

    geom_section = manifest.sections.get("geometry")
    has_geom = geom_section is not None and geom_section.status in {"present", "partial"}
    stage = "prototype" if (has_geom and (manifest.bom.order_count + manifest.bom.fabricate_print_count) > 0) else "concept"

    author = manifest.provenance.author
    licensor: dict[str, Any] = {"name": author.name or "missing"}
    if author.organization:
        licensor["affiliation"] = author.organization
    if author.email:
        licensor["email"] = author.email

    design_files: list[dict[str, str]] = [
        {"title": "Franklin Assembly IR", "path": "shop-package/assembly.json"},
        {"title": "Franklin Device Manifest", "path": "device-manifest.json"},
    ]
    for path in sorted(manifest.files):
        if path.startswith("geometry/step/") and path.lower().endswith((".step", ".stp")):
            design_files.append({"title": Path(path).stem, "path": path})

    manufacturing_files: list[dict[str, str]] = []
    schematics: list[dict[str, str]] = []
    making_instructions: list[dict[str, str]] = []
    software: list[dict[str, str]] = []

    for path in sorted(manifest.files):
        lower = path.lower()
        if path.startswith(("geometry/print/", "geometry/dxf/", "electronics/fab/")) and not lower.endswith("_manifest.json"):
            manufacturing_files.append({"title": Path(path).stem, "path": path})
        elif path.startswith(("electronics/kicad/", "electronics/schematic/")):
            schematics.append({"title": Path(path).stem, "path": path})
        elif path in {"manufacturing/traveler.md", "shop-package/README.md", "harness/harness.md"}:
            making_instructions.append({"title": Path(path).name, "path": path})
        elif path.startswith("firmware/") and path != "firmware/firmware_manifest.json":
            software.append({"title": Path(path).name, "path": path})

    if "harness/harness.wireviz.yaml" in manifest.files:
        schematics.append({"title": "Wiring Harness (WireViz YAML)", "path": "harness/harness.wireviz.yaml"})

    standards: set[str] = set()
    for line in manifest.bom.order_lines:
        if line.get("source") == "standard" and line.get("order_as"):
            standards.add(str(line["order_as"]))
        ev = line.get("evidence") or {}
        if isinstance(ev, dict) and ev.get("thread"):
            standards.add(f"ISO 261/273/898-1 {ev['thread']}")

    okh: dict[str, Any] = {
        "okh-manifest-version": "1.0.0",
        "manifest-language": "en",
        "title": manifest.title,
        "description": manifest.description or manifest.title,
        "version": manifest.version,
        "development-stage": stage,
        "license": {
            "hardware": manifest.provenance.licenses.hardware,
            "software": manifest.provenance.licenses.software,
            "documentation": manifest.provenance.licenses.documentation,
        },
        "licensor": licensor,
        "manifest-author": dict(licensor),
        "keywords": list(manifest.distribution.tags) or ["franklin", "whole-device"],
        "bom": "shop-package/bill_of_materials.json",
        "design-files": design_files,
        "manufacturing-files": manufacturing_files,
        "making-instructions": making_instructions,
        "standards-used": [{"standard-title": s} for s in sorted(standards)],
    }
    if manifest.distribution.canonical_url:
        okh["project-link"] = manifest.distribution.canonical_url
    if schematics:
        okh["schematics"] = schematics
    if software:
        okh["software"] = software
    if manifest.provenance.parent_package_sha256:
        parent_ref: dict[str, Any] = {
            "name": (
                manifest.provenance.fork_lineage[-1].package_id
                if manifest.provenance.fork_lineage
                else "parent"
            ),
            "package-sha256": manifest.provenance.parent_package_sha256,
        }
        okh["derivative-of"] = parent_ref
    return okh


def render_okh_yaml(manifest: DevicePackageManifest) -> str:
    payload = build_okh_manifest(manifest)
    banner = (
        "# Open Know-How (OKH v1.0) projection of device-manifest.json.\n"
        "# Epistemic fields (package_sha256, evidence_class, fab_ready, physical_validation,\n"
        "# missing-section declarations, non-upgrade invariant) have no native OKH equivalent\n"
        "# and remain authoritative in device-manifest.json.\n"
    )
    return banner + yaml.safe_dump(payload, sort_keys=False, default_flow_style=False)


# ---------------------------------------------------------------------------
# Internal Helpers: Discovery, Evidence Building, BOM Splitting, Firmware Headers
# ---------------------------------------------------------------------------


def _parse_firmware_param_headers(text: str) -> dict[str, str]:
    target_board = ""
    firmware_family = ""
    for line in text.splitlines()[:40]:
        stripped = line.strip()
        if not stripped.startswith("#"):
            if stripped and not stripped.startswith(";"):
                break
            continue
        body = stripped.lstrip("#").strip()
        lower = body.lower()
        if lower.startswith("target board:") and not target_board:
            target_board = body.split(":", 1)[1].strip()
        elif lower.startswith("firmware:") and not firmware_family:
            firmware_family = body.split(":", 1)[1].strip()
    return {
        "target_board": target_board or "missing",
        "firmware_family": firmware_family or "missing",
    }


def _compute_bom_summary(
    assembly: Any,
    bom_payload: dict[str, Any] | None,
) -> BomSummary:
    if bom_payload and isinstance(bom_payload.get("lines"), list):
        order_lines: list[dict[str, Any]] = []
        fabricate_lines: list[dict[str, Any]] = []
        missing_lines: list[dict[str, Any]] = []
        for raw in bom_payload["lines"]:
            if not isinstance(raw, dict):
                continue
            res = str(raw.get("resolution") or "missing")
            entry = {
                "part_id": str(raw.get("part_id") or ""),
                "name": str(raw.get("name") or raw.get("part_id") or ""),
                "quantity": int(raw.get("quantity") or 0),
                "role": str(raw.get("role") or "structure"),
                "resolution": res,
                "order_as": str(raw.get("order_as") or ""),
                "detail": str(raw.get("detail") or ""),
                "examples": list(raw.get("examples") or []),
                "alternates": list(raw.get("alternates") or []),
                "evidence": dict(raw.get("evidence") or {}),
                "lead_time_status": "missing",
                "sourcing_status": "unsourced",
            }
            if res in {"designation", "order"}:
                order_lines.append(entry)
            elif res == "fabricate":
                fabricate_lines.append(entry)
            else:
                missing_lines.append(entry)
        return BomSummary(
            complete=bool(bom_payload.get("kit_complete")) and len(missing_lines) == 0,
            order_count=len(order_lines),
            fabricate_print_count=len(fabricate_lines),
            missing_count=len(missing_lines),
            order_lines=order_lines,
            fabricate_print_lines=fabricate_lines,
            missing_lines=missing_lines,
        )

    from .sourcing import shopping_list

    shop = shopping_list(assembly)
    order_lines = [
        {**dict(item), "resolution": "designation", "sourcing_status": "unsourced", "lead_time_status": "missing"}
        for item in list(shop.get("order") or [])
    ]
    fabricate_lines = [
        {**dict(item), "resolution": "fabricate", "sourcing_status": "unsourced", "lead_time_status": "missing"}
        for item in list(shop.get("fabricate") or [])
    ]
    missing_lines = [
        {**dict(item), "resolution": "missing", "sourcing_status": "unsourced", "lead_time_status": "missing"}
        for item in list(shop.get("unresolved") or [])
    ]
    return BomSummary(
        complete=bool(shop.get("complete")) and len(missing_lines) == 0,
        order_count=len(order_lines),
        fabricate_print_count=len(fabricate_lines),
        missing_count=len(missing_lines),
        order_lines=order_lines,
        fabricate_print_lines=fabricate_lines,
        missing_lines=missing_lines,
    )


def _select_rotor_disks(assembly: Any) -> list[Any]:
    """Identify true spinning propeller/rotor disks without false-matching guards/mounts."""

    from .rotor_clearance import rotor_disks

    all_disks = rotor_disks(
        assembly,
        categories=("propeller", "rotor"),
        name_hints=("propeller", "rotor", "prop_"),
    )
    skip_tokens = ("guard", "mount", "bracket", "screw", "bolt", "nut", "spacer", "collar", "clip")
    filtered = []
    for disk in all_disks:
        inst = assembly.instance(disk.instance_id)
        ident = f"{disk.instance_id} {getattr(inst.part, 'id', '')}".lower()
        proxy = str((getattr(inst.part, "parameters", None) or {}).get("collision_proxy") or "")
        if proxy == "propeller_swept_disk":
            filtered.append(disk)
            continue
        if any(tok in ident for tok in skip_tokens):
            continue
        filtered.append(disk)
    return filtered


def _infer_claims_and_evidence(
    *,
    members: dict[str, bytes],
    sections: dict[str, SectionRecord],
    bom: BomSummary,
    shop_manifest: dict[str, Any],
    readiness: dict[str, Any],
    req_report: dict[str, Any] | None,
) -> EvidenceSummary:
    """Build honest per-claim evidence records anchored to archived file hashes."""

    def _file_sha(path: str) -> str | None:
        raw = members.get(path)
        return _sha256_bytes(raw) if raw is not None else None

    def _parse_json(path: str) -> dict[str, Any] | None:
        raw = members.get(path)
        if raw is None:
            return None
        try:
            loaded = json.loads(raw.decode("utf-8"))
            return loaded if isinstance(loaded, dict) else None
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

    build_ready = bool(shop_manifest.get("build_ready")) and bom.missing_count == 0
    fab_ready = bool(readiness.get("fab_ready")) and bool(shop_manifest.get("fab_ready", readiness.get("fab_ready")))
    phys_val = bool(readiness.get("physical_validation", False)) and bool(
        shop_manifest.get("physical_validation", False)
    )

    claims: list[EvidenceClaim] = []
    cad_report_path = "evidence/reports/cad-report.json"
    cad_report = _parse_json(cad_report_path)
    cad_sha = _file_sha(cad_report_path)

    if cad_report and isinstance(cad_report.get("checks"), dict) and cad_sha:
        checks = cad_report["checks"]
        if "static_fit_passed" in checks:
            passed = bool(checks["static_fit_passed"])
            claims.append(
                EvidenceClaim(
                    id="static_interference",
                    subject="assembly",
                    claim=f"static fit interference across {checks.get('static_fit_checked_pairs', '?')} pairs",
                    value=checks.get("static_fit_checked_pairs"),
                    unit="pairs",
                    status="pass" if passed else "fail",
                    evidence_class="measured",
                    source_file=cad_report_path,
                    source_sha256=cad_sha,
                    note="Geometry point-containment sampling reported in cad-report.json.",
                )
            )
        if "bends_passed" in checks:
            passed = bool(checks["bends_passed"])
            claims.append(
                EvidenceClaim(
                    id="cable_route_bends",
                    subject="harness",
                    claim=f"wire bend-radius screen across {checks.get('route_count', 0)} routed cables",
                    value=checks.get("route_count"),
                    unit="routes",
                    status="pass" if passed else "fail",
                    evidence_class="measured",
                    source_file=cad_report_path,
                    source_sha256=cad_sha,
                    note="Arc-corner polyline check at declared bend radii.",
                )
            )
        if "rotor_clearance_passed" in checks:
            passed = bool(checks["rotor_clearance_passed"])
            claims.append(
                EvidenceClaim(
                    id="rotor_clearance",
                    subject="propulsion",
                    claim="swept rotor disk tip clearance",
                    value=passed,
                    unit="bool",
                    status="pass" if passed else "fail",
                    evidence_class="computed",
                    source_file=cad_report_path,
                    source_sha256=cad_sha,
                    note="2D/3D swept disk margin calculation without blade aeroelastic flex.",
                )
            )

    bom_path = "shop-package/bill_of_materials.json"
    bom_sha = _file_sha(bom_path)
    claims.append(
        EvidenceClaim(
            id="bom_completeness",
            subject="bom",
            claim=(
                f"BOM resolution: {bom.order_count} ORDER, "
                f"{bom.fabricate_print_count} FABRICATE/PRINT, {bom.missing_count} MISSING"
            ),
            value={"order": bom.order_count, "fabricate": bom.fabricate_print_count, "missing": bom.missing_count},
            unit="lines",
            status="pass" if bom.missing_count == 0 else "fail",
            evidence_class="computed",
            source_file=bom_path if bom_sha else None,
            source_sha256=bom_sha,
            note="Standard designations and fabricatable geometry only; unsourced.",
        )
    )

    fr_path = "shop-package/fabrication_readiness.json"
    fr_sha = _file_sha(fr_path)
    claims.append(
        EvidenceClaim(
            id="fabrication_readiness",
            subject="assembly",
            claim="Part-0 fabrication readiness gates",
            value=fab_ready,
            unit="bool",
            status="pass" if fab_ready else "fail",
            evidence_class="computed",
            source_file=fr_path if fr_sha else None,
            source_sha256=fr_sha,
            note="; ".join(readiness.get("causes") or []) or "All contracted gates evaluated.",
        )
    )

    if req_report is not None:
        req_path = "shop-package/requirements_report.json"
        req_sha = _file_sha(req_path)
        req_ok = bool(req_report.get("passed"))
        claims.append(
            EvidenceClaim(
                id="requirements_report",
                subject="requirements",
                claim="design requirements verification",
                value=req_ok,
                unit="bool",
                status="pass" if req_ok else "fail",
                evidence_class="declared" if "source" in req_report and "results" not in req_report else "computed",
                source_file=req_path if req_sha else None,
                source_sha256=req_sha,
                note=str(req_report.get("source") or req_report.get("note") or ""),
            )
        )

    flight_path = "evidence/reports/flight-screen.json"
    flight_report = _parse_json(flight_path)
    flight_sha = _file_sha(flight_path)
    if flight_report and flight_sha:
        sim_6dof = flight_report.get("flight_6dof")
        sim_passed = bool(sim_6dof.get("passed")) if isinstance(sim_6dof, dict) else False
        claims.append(
            EvidenceClaim(
                id="analytical_flight_screen",
                subject="flight_mechanics",
                claim="analytical sizing, wind sweep, and rigid-body 6-DoF flight screen",
                value=sim_passed,
                unit="bool",
                status="pass" if sim_passed else "unevaluated",
                evidence_class="estimated",
                source_file=flight_path,
                source_sha256=flight_sha,
                note=str(flight_report.get("simulation_qualification") or "Simulation only; not physical validation."),
            )
        )

    gimbal_path = "evidence/reports/gimbal-sweep.json"
    gimbal_report = _parse_json(gimbal_path)
    gimbal_sha = _file_sha(gimbal_path)
    if gimbal_report and gimbal_sha:
        claims.append(
            EvidenceClaim(
                id="gimbal_travel_sweep",
                subject="payload_gimbal",
                claim=f"{gimbal_report.get('sample_count', '?')}-pose gimbal clearance and MIPI slack screen",
                value=len(gimbal_report.get("camera_contacts_all_153") or []),
                unit="camera_contacts",
                status="pass" if not gimbal_report.get("camera_contacts_all_153") else "fail",
                evidence_class="measured",
                source_file=gimbal_path,
                source_sha256=gimbal_sha,
                note="Rigid polyline chord sweep; physical curved MIPI loop dressing requires bench check.",
            )
        )

    fw_manifest_path = "firmware/firmware_manifest.json"
    fw_manifest = _parse_json(fw_manifest_path)
    fw_sha = _file_sha(fw_manifest_path)
    if fw_manifest and fw_sha and sections.get("firmware") and sections["firmware"].status != "missing":
        claims.append(
            EvidenceClaim(
                id="firmware_configuration",
                subject="firmware",
                claim=f"starter parameter/artifact declaration for {fw_manifest.get('target_board', 'unknown')}",
                value=fw_manifest.get("target_board"),
                unit="target_board",
                status="unevaluated",
                evidence_class="declared",
                source_file=fw_manifest_path,
                source_sha256=fw_sha,
                note="Unflown starter config/hashes; not flashed or HIL-tested.",
            )
        )

    # First-class missing physical validation record (never upgraded automatically).
    claims.append(
        EvidenceClaim(
            id="physical_validation",
            subject="hardware",
            claim="physical build, bench bring-up, HIL, and operational field validation",
            value=phys_val,
            unit="bool",
            status="missing" if not phys_val else "pass",
            evidence_class="physical_validation" if phys_val else "missing",
            source_file=None,
            source_sha256=None,
            note="Physical hardware test and HIL telemetry have not been executed.",
        )
    )

    missing_evidence: list[str] = []
    for sec_name in CANONICAL_SECTIONS:
        sec = sections.get(sec_name)
        if sec is None:
            continue
        for item in sec.missing_items:
            tag = f"{sec_name}:{item}"
            if tag not in missing_evidence:
                missing_evidence.append(tag)
    if not phys_val and "verification_evidence:physical_validation" not in missing_evidence:
        missing_evidence.append("verification_evidence:physical_validation")

    not_included = [
        "physical_validation / real hardware flight or bench test",
        "vendor purchasing, prices, stock, or checkout SKUs",
        "certified structural FEA / fatigue / thermal chamber testing",
        "EMC/SI compliance and regulatory airworthiness/UL listing",
    ]
    return EvidenceSummary(
        build_ready=build_ready,
        fab_ready=fab_ready,
        physical_validation=phys_val,
        readiness_sha256=readiness.get("artifact_sha256"),
        shop_manifest_sha256=shop_manifest.get("artifact_sha256"),
        claims=claims,
        missing_evidence=missing_evidence,
        not_included=not_included,
    )


def _discover_role(section: str, rel_path: str) -> str:
    lower = rel_path.lower()
    if section == "shop_package":
        return "shop_package"
    if section == "geometry":
        if lower.endswith((".step", ".stp")):
            return "cad_step"
        if lower.endswith((".3mf", ".stl")):
            return "print_mesh"
        if lower.endswith(".dxf"):
            return "cut_dxf"
        return "geometry_manifest"
    if section == "electronics":
        if rel_path.startswith("electronics/kicad/"):
            return "kicad_source"
        if rel_path.startswith("electronics/fab/"):
            return "pcb_fabrication"
        if rel_path.startswith("electronics/schematic/"):
            return "schematic_pdf"
        return "electronics"
    if section == "harness":
        if rel_path.endswith(".wireviz.yaml"):
            return "harness_wireviz"
        if rel_path.endswith(".json"):
            return "harness_json"
        return "harness_doc"
    if section == "firmware":
        if rel_path.startswith("firmware/config/"):
            return "firmware_config"
        if rel_path.startswith("firmware/bin/"):
            return "firmware_binary"
        if rel_path.startswith("firmware/source/"):
            return "firmware_source"
        return "firmware_manifest"
    if section == "manufacturing":
        if "fastener_schedule" in lower:
            return "fastener_schedule"
        return "assembly_traveler"
    if section == "verification_evidence":
        return "verification_report"
    if section == "metadata":
        return "okh_manifest"
    return section


def _infer_section_for_path(rel_path: str) -> str:
    if rel_path.startswith("shop-package/"):
        return "shop_package"
    if rel_path.startswith("geometry/"):
        return "geometry"
    if rel_path.startswith("electronics/"):
        return "electronics"
    if rel_path.startswith("harness/"):
        return "harness"
    if rel_path.startswith("firmware/"):
        return "firmware"
    if rel_path == "manufacturing/fastener_schedule.json":
        return "fastener_schedule"
    if rel_path.startswith("manufacturing/"):
        return "assembly_traveler"
    if rel_path.startswith("evidence/"):
        return "verification_evidence"
    return "metadata"


def _build_sections_map(
    members: dict[str, bytes],
    *,
    bom: BomSummary,
    evidence_summary_stub: dict[str, Any],
    has_requirements: bool,
    req_passed: bool | None,
    harness_payload: dict[str, Any] | None,
    fw_manifest: dict[str, Any] | None,
) -> dict[str, SectionRecord]:
    """Assemble explicit `present` / `partial` / `missing` records for all 9 sections."""

    all_paths = sorted(members)

    # 1. Geometry
    geom_files = [p for p in all_paths if p.startswith("geometry/")]
    step_files = [p for p in geom_files if p.lower().endswith((".step", ".stp"))]
    stl_files = [p for p in geom_files if p.lower().endswith(".stl")]
    threemf_files = [p for p in geom_files if p.lower().endswith(".3mf")]
    dxf_files = [p for p in geom_files if p.lower().endswith(".dxf")]
    geom_present: list[str] = []
    geom_missing: list[str] = []
    for fmt_name, found in (
        ("step", bool(step_files)),
        ("3mf", bool(threemf_files)),
        ("stl", bool(stl_files)),
        ("dxf", bool(dxf_files)),
    ):
        (geom_present if found else geom_missing).append(fmt_name)
    if not (step_files or stl_files or threemf_files or dxf_files):
        geom_status: SectionStatus = "missing"
        geom_detail = "No STEP, 3MF/STL, or DXF geometry exports present."
    elif geom_missing:
        geom_status = "partial"
        geom_detail = (
            f"Exported {len(step_files)} STEP, {len(stl_files)} STL, "
            f"{len(threemf_files)} 3MF, {len(dxf_files)} DXF files; "
            f"missing: {', '.join(geom_missing)}."
        )
    else:
        geom_status = "present"
        geom_detail = (
            f"All geometry formats present ({len(step_files)} STEP, "
            f"{len(threemf_files)} 3MF, {len(stl_files)} STL, {len(dxf_files)} DXF)."
        )

    # 2. Electronics
    elec_files = [p for p in all_paths if p.startswith("electronics/")]
    kicad_files = [p for p in elec_files if p.startswith("electronics/kicad/")]
    pcb_fab_files = [p for p in elec_files if p.startswith("electronics/fab/")]
    sch_files = [p for p in elec_files if p.startswith("electronics/schematic/")]
    elec_present: list[str] = []
    elec_missing: list[str] = []
    for label, group in (
        ("kicad_sources", kicad_files),
        ("gerber_or_ipc2581", pcb_fab_files),
        ("schematic_pdf", sch_files),
    ):
        (elec_present if group else elec_missing).append(label)
    if not elec_files:
        elec_status: SectionStatus = "missing"
        elec_detail = (
            "No custom PCB CAD, Gerber/IPC-2581 fabrication outputs, or schematic PDFs "
            "are included (COTS electronics modules remain listed in BOM / harness)."
        )
    elif elec_missing:
        elec_status = "partial"
        elec_detail = f"Partial electronics deliverables present; missing: {', '.join(elec_missing)}."
    else:
        elec_status = "present"
        elec_detail = "KiCad sources, Gerber/IPC-2581 outputs, and schematic PDF present."

    # 3. Harness
    harness_files = [p for p in all_paths if p.startswith("harness/")]
    has_hjson = "harness/harness.json" in members
    has_wireviz = "harness/harness.wireviz.yaml" in members
    harness_present: list[str] = []
    harness_missing: list[str] = []
    if has_hjson:
        harness_present.append("harness.json")
    else:
        harness_missing.append("harness.json")
    if has_wireviz:
        harness_present.append("harness.wireviz.yaml")
    else:
        harness_missing.append("harness.wireviz.yaml")
    if "harness/harness.md" in members:
        harness_present.append("harness.md")
    if not harness_files:
        harness_status: SectionStatus = "missing"
        harness_detail = "No wiring harness definition included."
    elif harness_missing:
        harness_status = "partial"
        harness_detail = f"Harness partially present; missing: {', '.join(harness_missing)}."
    else:
        harness_status = "present"
        harness_detail = (
            f"{len((harness_payload or {}).get('connectors') or [])} connectors, "
            f"{len((harness_payload or {}).get('cut_list') or [])} wire cuts, "
            "plus WireViz-compatible YAML."
        )

    # 4. Firmware / Config
    fw_files = [p for p in all_paths if p.startswith("firmware/")]
    fw_cfg = [p for p in fw_files if p.startswith("firmware/config/")]
    fw_src = [p for p in fw_files if p.startswith("firmware/source/")]
    fw_bin = [p for p in fw_files if p.startswith("firmware/bin/")]
    fw_meta = fw_manifest or {}
    has_bound_art = bool(fw_meta.get("bound_artifacts"))
    fw_present: list[str] = []
    fw_missing: list[str] = []
    if fw_cfg:
        fw_present.append("parameter_config")
    else:
        fw_missing.append("parameter_config")
    if fw_bin:
        fw_present.append("compiled_binary")
    else:
        fw_missing.append("compiled_binary")
    if fw_src:
        fw_present.append("source")
    else:
        fw_missing.append("source")
    if has_bound_art:
        fw_present.append("firmware_artifact_hashes")
    if not (fw_cfg or fw_bin or fw_src or has_bound_art):
        fw_status: SectionStatus = "missing"
        fw_detail = "No firmware source, binaries, or starter parameter configuration present."
    elif fw_missing:
        fw_status = "partial"
        fw_detail = (
            f"Target board {fw_meta.get('target_board', 'missing')}; "
            f"present: {', '.join(fw_present)}; missing: {', '.join(fw_missing)}."
        )
    else:
        fw_status = "present"
        fw_detail = f"Firmware source, binaries, and configuration present for {fw_meta.get('target_board', 'target')}."

    # 5. BOM
    bom_files = [p for p in ("shop-package/bill_of_materials.json", "shop-package/shopping_list.md") if p in members]
    if not bom_files:
        bom_status: SectionStatus = "missing"
        bom_detail = "No bill of materials present."
    elif bom.missing_count > 0:
        bom_status = "partial"
        bom_detail = (
            f"{bom.order_count} ORDER, {bom.fabricate_print_count} FABRICATE/PRINT, "
            f"{bom.missing_count} MISSING."
        )
    else:
        bom_status = "present"
        bom_detail = (
            f"{bom.order_count} ORDER lines, {bom.fabricate_print_count} FABRICATE/PRINT lines, "
            "0 missing (unsourced catalogue designations only)."
        )

    # 6. Fastener Schedule
    fast_files = ["manufacturing/fastener_schedule.json"] if "manufacturing/fastener_schedule.json" in members else []
    fast_payload = json.loads(members[fast_files[0]].decode("utf-8")) if fast_files else {}
    fast_count = int(fast_payload.get("pattern_count") or 0) if isinstance(fast_payload, dict) else 0
    if not fast_files:
        fast_status: SectionStatus = "missing"
        fast_present: list[str] = []
        fast_missing = ["fastener_schedule.json"]
        fast_detail = "No fastener schedule included."
    elif fast_count == 0:
        fast_status = "partial"
        fast_present = ["fastener_schedule.json"]
        fast_missing = ["modeled_hole_bolt_patterns"]
        fast_detail = (
            "Fastener schedule artifact present with 0 derived hole-cut patterns "
            "(hardware installed in BOM without modeled cut-through bolt patterns)."
        )
    else:
        fast_status = "present"
        fast_present = ["fastener_schedule.json", f"{fast_count}_bolt_patterns"]
        fast_missing = []
        fast_detail = f"{fast_count} fastener pattern(s) derived from modeled holes."

    # 7. Assembly Traveler
    trav_files = [p for p in ("manufacturing/traveler.json", "manufacturing/traveler.md") if p in members]
    if "manufacturing/traveler.json" not in members:
        trav_status: SectionStatus = "missing"
        trav_present: list[str] = []
        trav_missing = ["traveler.json"]
        trav_detail = "No assembly traveler included."
    else:
        trav_payload = json.loads(members["manufacturing/traveler.json"].decode("utf-8"))
        steps = len(trav_payload.get("work_instructions") or []) if isinstance(trav_payload, dict) else 0
        tests = len(trav_payload.get("bring_up_tests") or []) if isinstance(trav_payload, dict) else 0
        trav_present = [Path(p).name for p in trav_files]
        trav_missing = ["bench_bringup_execution"]
        trav_status = "present"
        trav_detail = f"{steps} work-instruction step(s) and {tests} bring-up check template(s)."

    # 8. Requirements Report
    req_files = ["shop-package/requirements_report.json"] if "shop-package/requirements_report.json" in members else []
    if not req_files or not has_requirements:
        req_status: SectionStatus = "missing"
        req_present: list[str] = []
        req_missing = ["requirements_report.json"]
        req_detail = "No requirements report included."
    else:
        req_status = "present" if req_passed else "partial"
        req_present = ["requirements_report.json"]
        req_missing = [] if req_passed else ["requirements_pass_closure"]
        req_detail = f"Requirements report present (passed={req_passed})."

    # 9. Verification Evidence
    ev_files = [p for p in all_paths if p.startswith("evidence/")]
    ev_reports = [p for p in ev_files if p.startswith("evidence/reports/")]
    ev_present = [Path(p).name for p in ev_reports]
    if "shop-package/fabrication_readiness.json" in members:
        ev_present.append("fabrication_readiness.json")
    ev_missing = ["physical_validation"]
    if not ev_reports and "shop-package/fabrication_readiness.json" not in members:
        ev_status: SectionStatus = "missing"
        ev_detail = "No verification reports or fabrication readiness evidence included."
    else:
        ev_status = "partial"
        ev_detail = (
            f"{len(ev_reports)} verification report(s) + fabrication_readiness.json; "
            f"physical_validation={evidence_summary_stub.get('physical_validation', False)}."
        )

    return {
        "geometry": SectionRecord(
            status=geom_status,
            files=geom_files,
            present_items=geom_present,
            missing_items=geom_missing,
            detail=geom_detail,
            metadata={
                "step_count": len(step_files),
                "3mf_count": len(threemf_files),
                "stl_count": len(stl_files),
                "dxf_count": len(dxf_files),
                "formats": {
                    "step": bool(step_files),
                    "3mf": bool(threemf_files),
                    "stl": bool(stl_files),
                    "dxf": bool(dxf_files),
                },
            },
        ),
        "electronics": SectionRecord(
            status=elec_status,
            files=elec_files,
            present_items=elec_present,
            missing_items=elec_missing,
            detail=elec_detail,
            metadata={
                "kicad_count": len(kicad_files),
                "pcb_fab_count": len(pcb_fab_files),
                "schematic_pdf_count": len(sch_files),
            },
        ),
        "harness": SectionRecord(
            status=harness_status,
            files=harness_files,
            present_items=harness_present,
            missing_items=harness_missing,
            detail=harness_detail,
            metadata={
                "connector_count": len((harness_payload or {}).get("connectors") or []),
                "cut_count": len((harness_payload or {}).get("cut_list") or []),
                "pin_map_count": len((harness_payload or {}).get("pin_maps") or []),
                "passed": (harness_payload or {}).get("passed"),
            },
        ),
        "firmware": SectionRecord(
            status=fw_status,
            files=fw_files,
            present_items=fw_present,
            missing_items=fw_missing,
            detail=fw_detail,
            metadata={
                "target_board": fw_meta.get("target_board", "missing"),
                "firmware_family": fw_meta.get("firmware_family", "missing"),
                "config_count": len(fw_cfg),
                "binary_count": len(fw_bin),
                "source_count": len(fw_src),
            },
        ),
        "bom": SectionRecord(
            status=bom_status,
            files=bom_files,
            present_items=(["bill_of_materials.json", "shopping_list.md"] if len(bom_files) == 2 else [Path(p).name for p in bom_files]),
            missing_items=(["missing_bom_designations"] if bom.missing_count > 0 else []),
            detail=bom_detail,
            metadata={
                "order_count": bom.order_count,
                "fabricate_print_count": bom.fabricate_print_count,
                "missing_count": bom.missing_count,
            },
        ),
        "fastener_schedule": SectionRecord(
            status=fast_status,
            files=fast_files,
            present_items=fast_present,
            missing_items=fast_missing,
            detail=fast_detail,
            metadata={"pattern_count": fast_count},
        ),
        "assembly_traveler": SectionRecord(
            status=trav_status,
            files=trav_files,
            present_items=trav_present,
            missing_items=trav_missing,
            detail=trav_detail,
        ),
        "requirements": SectionRecord(
            status=req_status,
            files=req_files,
            present_items=req_present,
            missing_items=req_missing,
            detail=req_detail,
            metadata={"passed": req_passed},
        ),
        "verification_evidence": SectionRecord(
            status=ev_status,
            files=ev_files,
            present_items=ev_present,
            missing_items=ev_missing,
            detail=ev_detail,
            metadata={
                "report_count": len(ev_reports),
                "physical_validation": False,
            },
        ),
    }


def _collect_from_shop_or_design_dir(source_dir: Path) -> tuple[dict[str, bytes], Any]:
    """Discover existing shop-package & companion artifacts without hand edits."""

    from .assembly import Assembly

    shop_dir = (
        source_dir / "verified-shop-package"
        if (source_dir / "verified-shop-package" / "assembly.json").is_file()
        else source_dir
    )
    if not (shop_dir / "assembly.json").is_file():
        raise FileNotFoundError(
            f"expected assembly.json inside {source_dir} or {source_dir / 'verified-shop-package'}"
        )

    asm_bytes = (shop_dir / "assembly.json").read_bytes()
    assembly = Assembly.model_validate(json.loads(asm_bytes.decode("utf-8")))

    members: dict[str, bytes] = {}

    # 1. Preserve shop-package/* core files verbatim if manifest.json exists, or generate
    core_shop_files = (
        "manifest.json",
        "assembly.json",
        "bill_of_materials.json",
        "fabrication_readiness.json",
        "shopping_list.md",
        "README.md",
        "requirements_report.json",
        "balance_report.json",
        "sizing_report.json",
    )
    for fname in core_shop_files:
        fpath = shop_dir / fname
        if fpath.is_file():
            members[f"shop-package/{fname}"] = fpath.read_bytes()

    if "shop-package/manifest.json" not in members or "shop-package/bill_of_materials.json" not in members:
        from .assembly_build import write_assembly_build_package
        from .requirements import check_requirements, get_requirements

        with tempfile.TemporaryDirectory() as tmpdir:
            req_payload = (
                check_requirements(assembly, fast=True).as_dict()
                if get_requirements(assembly)
                else None
            )
            write_assembly_build_package(assembly, tmpdir, requirements=req_payload)
            for generated in sorted(Path(tmpdir).iterdir()):
                if generated.is_file() and f"shop-package/{generated.name}" not in members:
                    members[f"shop-package/{generated.name}"] = generated.read_bytes()

    # 2. Geometry subdirs (step/, parts/, dxf/ OR geometry/*)
    for src_sub, dst_sub in (
        ("step", "geometry/step"),
        ("parts", "geometry/print"),
        ("dxf", "geometry/dxf"),
    ):
        cand_dirs = [shop_dir / src_sub]
        if shop_dir.parent != shop_dir:
            cand_dirs.append(shop_dir.parent / src_sub)
        for d in cand_dirs:
            if d.is_dir():
                for item in sorted(d.rglob("*")):
                    if item.is_file() and "__pycache__" not in item.parts:
                        rel = item.relative_to(d).as_posix()
                        members.setdefault(f"{dst_sub}/{rel}", item.read_bytes())
                break

    if (shop_dir / "geometry").is_dir():
        for item in sorted((shop_dir / "geometry").rglob("*")):
            if item.is_file():
                rel = item.relative_to(shop_dir / "geometry").as_posix()
                members.setdefault(f"geometry/{rel}", item.read_bytes())

    # 3. Electronics (if any)
    for base_candidate in (shop_dir, shop_dir.parent):
        elec_dir = base_candidate / "electronics"
        if elec_dir.is_dir():
            for item in sorted(elec_dir.rglob("*")):
                if item.is_file():
                    rel = item.relative_to(elec_dir).as_posix()
                    lower = item.name.lower()
                    if any(rel.startswith(p) for p in ("kicad/", "fab/", "schematic/")):
                        dst = f"electronics/{rel}"
                    elif lower.endswith((".kicad_pro", ".kicad_sch", ".kicad_pcb")):
                        dst = f"electronics/kicad/{rel}"
                    elif lower.endswith((".gbr", ".drl", ".xml")):
                        dst = f"electronics/fab/{rel}"
                    elif lower.endswith(".pdf"):
                        dst = f"electronics/schematic/{rel}"
                    else:
                        dst = f"electronics/kicad/{rel}"
                    members.setdefault(dst, item.read_bytes())

    # 4. Harness (harness.json + harness.md + deterministic WireViz YAML)
    for base_candidate in (shop_dir, shop_dir / "harness", shop_dir.parent):
        hjson = base_candidate / "harness.json"
        if hjson.is_file() and "harness/harness.json" not in members:
            raw_h = hjson.read_bytes()
            members["harness/harness.json"] = raw_h
            hmd = base_candidate / "harness.md"
            if hmd.is_file():
                members["harness/harness.md"] = hmd.read_bytes()
            wv = base_candidate / "harness.wireviz.yaml"
            if wv.is_file():
                members["harness/harness.wireviz.yaml"] = wv.read_bytes()
            else:
                parsed_h = json.loads(raw_h.decode("utf-8"))
                members["harness/harness.wireviz.yaml"] = harness_to_wireviz_yaml(parsed_h).encode("utf-8")

    # 5. Firmware / Parameter config files
    cfg_found: list[str] = []
    bin_found: list[str] = []
    src_found: list[str] = []
    target_board = "missing"
    firmware_family = "missing"
    for base_candidate in (shop_dir, shop_dir.parent):
        if not base_candidate.is_dir():
            continue
        for item in sorted(base_candidate.iterdir()):
            if not item.is_file():
                continue
            if item.suffix.lower() in {".param", ".cfg"}:
                dst = f"firmware/config/{item.name}"
                if dst not in members:
                    raw = item.read_bytes()
                    members[dst] = raw
                    cfg_found.append(dst)
                    hdr = _parse_firmware_param_headers(raw.decode("utf-8", errors="replace"))
                    if target_board == "missing" and hdr["target_board"] != "missing":
                        target_board = hdr["target_board"]
                    if firmware_family == "missing" and hdr["firmware_family"] != "missing":
                        firmware_family = hdr["firmware_family"]
        fw_dir = base_candidate / "firmware"
        if fw_dir.is_dir():
            for item in sorted(fw_dir.rglob("*")):
                if not item.is_file() or item.name == "firmware_manifest.json":
                    continue
                rel = item.relative_to(fw_dir).as_posix()
                if rel.startswith("bin/") or item.suffix.lower() in {".bin", ".hex", ".apj", ".uf2"}:
                    dst = f"firmware/bin/{item.name}" if not rel.startswith("bin/") else f"firmware/{rel}"
                    if dst not in members:
                        members[dst] = item.read_bytes()
                        bin_found.append(dst)
                elif rel.startswith("source/") or item.suffix.lower() in {".c", ".h", ".cpp", ".hpp", ".py"}:
                    dst = f"firmware/source/{rel}" if not rel.startswith("source/") else f"firmware/{rel}"
                    if dst not in members:
                        members[dst] = item.read_bytes()
                        src_found.append(dst)
                else:
                    dst = f"firmware/config/{item.name}" if not rel.startswith("config/") else f"firmware/{rel}"
                    if dst not in members:
                        raw = item.read_bytes()
                        members[dst] = raw
                        cfg_found.append(dst)

    bound_fw = dict(assembly.parameter_records.get("firmware_artifacts") or {})
    if cfg_found or bin_found or src_found or bound_fw:
        fw_manifest = {
            "schema": FIRMWARE_MANIFEST_SCHEMA_ID,
            "assembly_id": assembly.id,
            "target_board": target_board,
            "firmware_family": firmware_family,
            "config_files": sorted(cfg_found),
            "binary_files": sorted(bin_found),
            "source_files": sorted(src_found),
            "bound_artifacts": bound_fw,
            "flashed": False,
            "physical_validation": False,
        }
        members["firmware/firmware_manifest.json"] = _canonical_json_bytes(fw_manifest)

    # 6. Fastener schedule & assembly traveler
    for fname in ("fastener_schedule.json", "traveler.json", "traveler.md"):
        for base_candidate in (shop_dir, shop_dir / "manufacturing", shop_dir.parent):
            fpath = base_candidate / fname
            if fpath.is_file() and f"manufacturing/{fname}" not in members:
                members[f"manufacturing/{fname}"] = fpath.read_bytes()
                break

    # 7. Auxiliary analytical / verification JSON reports
    for fname in _AUX_REPORT_FILENAMES:
        for base_candidate in (shop_dir, shop_dir.parent):
            fpath = base_candidate / fname
            if fpath.is_file() and f"evidence/reports/{fname}" not in members:
                members[f"evidence/reports/{fname}"] = fpath.read_bytes()
                break

    # 8. Human build documentation: a docs/ folder next to the shop package (build guide, BOM notes)
    for base_candidate in (shop_dir, shop_dir.parent):
        docs_dir = base_candidate / "docs"
        if docs_dir.is_dir():
            for item in sorted(docs_dir.rglob("*")):
                if item.is_file() and item.suffix.lower() in {".md", ".txt", ".pdf", ".png", ".jpg", ".json"}:
                    members.setdefault(f"docs/{item.relative_to(docs_dir).as_posix()}", item.read_bytes())
            break

    return members, assembly


def _collect_from_assembly(
    assembly: Any,
    *,
    extra_files: dict[str, bytes] | None = None,
) -> tuple[dict[str, bytes], Any]:
    """Build device package members directly from a live Assembly object."""

    from .assembly_build import write_assembly_build_package
    from .fasteners import fastener_schedule
    from .harness import build_harness_package
    from .requirements import check_requirements, get_requirements

    members: dict[str, bytes] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        req_payload = (
            check_requirements(assembly, fast=True).as_dict()
            if get_requirements(assembly)
            else None
        )
        write_assembly_build_package(assembly, tmpdir, requirements=req_payload)
        for item in sorted(Path(tmpdir).iterdir()):
            if item.is_file():
                members[f"shop-package/{item.name}"] = item.read_bytes()

    # Optional fastener schedule (present if hole-derived fasteners exist;
    # or explicitly omitted if there are zero fastener patterns and none stored)
    stored_fasteners = assembly.parameter_records.get("fastener_schedule")
    if isinstance(stored_fasteners, dict) and stored_fasteners:
        members["manufacturing/fastener_schedule.json"] = _canonical_json_bytes(stored_fasteners)
    else:
        try:
            f_sched = fastener_schedule(assembly)
            if int(f_sched.get("pattern_count") or 0) > 0:
                members["manufacturing/fastener_schedule.json"] = _canonical_json_bytes(f_sched)
        except Exception:
            pass

    # Harness when connectors or electrical nets exist
    stored_harness = assembly.parameter_records.get("harness_package")
    if isinstance(stored_harness, dict) and (
        stored_harness.get("connectors") or stored_harness.get("cut_list")
    ):
        members["harness/harness.json"] = _canonical_json_bytes(stored_harness)
        members["harness/harness.wireviz.yaml"] = harness_to_wireviz_yaml(stored_harness).encode("utf-8")
    elif getattr(assembly, "parameter_records", {}).get("nets") or any(
        "connector" in str((getattr(i.part, "parameters", None) or {}).get("builder") or "")
        for i in getattr(assembly, "instances", [])
    ):
        h_pkg = build_harness_package(assembly)
        h_dict = h_pkg.as_dict()
        if h_dict.get("connectors") or h_dict.get("cut_list"):
            members["harness/harness.json"] = _canonical_json_bytes(h_dict)
            members["harness/harness.md"] = (h_pkg.to_markdown() + "\n").encode("utf-8")
            members["harness/harness.wireviz.yaml"] = harness_to_wireviz_yaml(h_dict).encode("utf-8")

    # Bound firmware records if present on live assembly
    bound_fw = dict(assembly.parameter_records.get("firmware_artifacts") or {})
    if bound_fw:
        first_meta = next(iter(bound_fw.values()), {})
        fw_manifest = {
            "schema": FIRMWARE_MANIFEST_SCHEMA_ID,
            "assembly_id": assembly.id,
            "target_board": str(first_meta.get("target") or "missing") if isinstance(first_meta, dict) else "missing",
            "firmware_family": "missing",
            "config_files": [],
            "binary_files": [],
            "source_files": [],
            "bound_artifacts": bound_fw,
            "flashed": False,
            "physical_validation": False,
        }
        members["firmware/firmware_manifest.json"] = _canonical_json_bytes(fw_manifest)

    if extra_files:
        for rel_path, content in sorted(extra_files.items()):
            norm = rel_path.lstrip("/")
            if not _is_safe_archive_path(norm):
                raise ValueError(f"unsafe extra archive path: {rel_path!r}")
            members[norm] = content

    return members, assembly


# ---------------------------------------------------------------------------
# Public Core API: export, validate, import, fork, inspect
# ---------------------------------------------------------------------------


def _build_manifest_and_finalize(
    *,
    members: dict[str, bytes],
    assembly: Any,
    package_id: str | None,
    title: str | None,
    description: str | None,
    version: str,
    author: AuthorInfo | dict[str, Any] | None,
    licenses: LicenseSet | dict[str, str] | None,
    tags: list[str] | None,
    note: str | None,
) -> tuple[DevicePackageManifest, dict[str, bytes]]:
    traveler_json = "manufacturing/traveler.json"
    traveler_md = "manufacturing/traveler.md"
    if assembly.instances and (traveler_json not in members or traveler_md not in members):
        from .assembly_traveler import build_assembly_traveler

        traveler = build_assembly_traveler(assembly)
        members.setdefault(traveler_json, _canonical_json_bytes(traveler.as_dict()))
        members.setdefault(traveler_md, (traveler.to_markdown() + "\n").encode("utf-8"))

    shop_manifest = json.loads(members["shop-package/manifest.json"].decode("utf-8"))
    readiness = json.loads(members["shop-package/fabrication_readiness.json"].decode("utf-8"))
    bom_payload = json.loads(members["shop-package/bill_of_materials.json"].decode("utf-8"))
    req_report = (
        json.loads(members["shop-package/requirements_report.json"].decode("utf-8"))
        if "shop-package/requirements_report.json" in members
        else None
    )
    harness_payload = (
        json.loads(members["harness/harness.json"].decode("utf-8"))
        if "harness/harness.json" in members
        else None
    )
    fw_manifest = (
        json.loads(members["firmware/firmware_manifest.json"].decode("utf-8"))
        if "firmware/firmware_manifest.json" in members
        else None
    )

    bom = _compute_bom_summary(assembly, bom_payload)
    evidence_stub = {
        "physical_validation": bool(readiness.get("physical_validation", False)),
    }
    sections = _build_sections_map(
        members,
        bom=bom,
        evidence_summary_stub=evidence_stub,
        has_requirements=req_report is not None,
        req_passed=(bool(req_report.get("passed")) if isinstance(req_report, dict) else None),
        harness_payload=harness_payload,
        fw_manifest=fw_manifest,
    )
    evidence = _infer_claims_and_evidence(
        members=members,
        sections=sections,
        bom=bom,
        shop_manifest=shop_manifest,
        readiness=readiness,
        req_report=req_report,
    )
    members["evidence/verification_evidence.json"] = _canonical_json_bytes(
        {
            "schema": EVIDENCE_SCHEMA_ID,
            "assembly_id": getattr(assembly, "id", ""),
            "build_ready": evidence.build_ready,
            "fab_ready": evidence.fab_ready,
            "physical_validation": evidence.physical_validation,
            "readiness_sha256": evidence.readiness_sha256,
            "shop_manifest_sha256": evidence.shop_manifest_sha256,
            "claims": [c.model_dump(mode="json") for c in evidence.claims],
            "missing_evidence": list(evidence.missing_evidence),
            "not_included": list(evidence.not_included),
        }
    )

    # Recompute sections now that evidence/verification_evidence.json is populated.
    sections = _build_sections_map(
        members,
        bom=bom,
        evidence_summary_stub=evidence.model_dump(mode="json"),
        has_requirements=req_report is not None,
        req_passed=(bool(req_report.get("passed")) if isinstance(req_report, dict) else None),
        harness_payload=harness_payload,
        fw_manifest=fw_manifest,
    )

    pkg_id = _sanitize_slug(package_id or getattr(assembly, "id", "") or "device_package")
    author_obj = (
        author
        if isinstance(author, AuthorInfo)
        else AuthorInfo.model_validate(author or {})
    )
    lic_obj = (
        licenses
        if isinstance(licenses, LicenseSet)
        else LicenseSet.model_validate(licenses or {})
    )
    changelog_entry = ChangelogEntry(
        version=version,
        author=author_obj.name,
        summary=note or "Initial whole-device package export.",
    )
    provenance = ProvenanceInfo(
        author=author_obj,
        licenses=lic_obj,
        parent_package_sha256=None,
        fork_lineage=[],
        changelog=[changelog_entry],
    )
    distribution = DistributionInfo(
        visibility="private",
        tags=list(tags or []),
    )

    manifest = DevicePackageManifest(
        package_id=pkg_id,
        title=title or getattr(assembly, "name", "") or pkg_id,
        description=description or getattr(assembly, "name", "") or "",
        version=version,
        assembly_id=getattr(assembly, "id", ""),
        files={},
        sections=sections,
        bom=bom,
        evidence=evidence,
        provenance=provenance,
        distribution=distribution,
    )
    members["okh.yaml"] = render_okh_yaml(manifest).encode("utf-8")

    # Populate file hashes over every archive member except device-manifest.json itself.
    manifest.files = {
        rel_path: PackageFileEntry(
            sha256=_sha256_bytes(members[rel_path]),
            bytes=len(members[rel_path]),
            section=_infer_section_for_path(rel_path),
            role=_discover_role(_infer_section_for_path(rel_path), rel_path),
            media_type=_media_type_for_archive_path(rel_path),
        )
        for rel_path in sorted(members)
    }
    final_manifest = manifest.finalized()
    members["device-manifest.json"] = _canonical_json_bytes(final_manifest.to_payload(include_digest=True))
    return final_manifest, members


@gated("physical_agent.hardware.device_package.export_device_package")
def export_device_package(
    source: str | Path | ImportedDevicePackage | Any,
    output_path: str | Path,
    *,
    package_id: str | None = None,
    title: str | None = None,
    description: str | None = None,
    version: str = "0.1.0",
    author: AuthorInfo | dict[str, Any] | None = None,
    licenses: LicenseSet | dict[str, str] | None = None,
    tags: list[str] | None = None,
    note: str | None = None,
    extra_files: dict[str, bytes] | None = None,
) -> dict[str, Any]:
    """Export a Franklin design, shop-package directory, or imported package to `.fdev.zip`."""

    from .assembly import Assembly
    from .document import load_document

    out_path = Path(output_path)

    # Case A: Re-export from an already extracted / imported `.fdev.zip` cleanly
    # so `export -> validate -> import -> re-export` produces an identical digest.
    extracted_root: Path | None = None
    if isinstance(source, ImportedDevicePackage):
        extracted_root = source.extract_dir
    elif isinstance(source, (str, Path)):
        src_path = Path(source)
        if src_path.is_dir() and (src_path / "device-manifest.json").is_file():
            extracted_root = src_path

    if extracted_root is not None and (extracted_root / "device-manifest.json").is_file():
        existing_manifest = DevicePackageManifest.model_validate(
            json.loads((extracted_root / "device-manifest.json").read_text(encoding="utf-8"))
        )
        overrides_present = any(
            v is not None for v in (package_id, title, description, author, licenses, tags, note, extra_files)
        ) or (version != "0.1.0" and version != existing_manifest.version)
        members: dict[str, bytes] = {
            item.relative_to(extracted_root).as_posix(): item.read_bytes()
            for item in sorted(extracted_root.rglob("*"))
            if item.is_file()
        }
        if not overrides_present and not isinstance(source, Assembly):
            _write_deterministic_zip(out_path, members)
            raw_zip = out_path.read_bytes()
            return {
                "ok": True,
                "schema": SCHEMA_ID,
                "package_id": existing_manifest.package_id,
                "title": existing_manifest.title,
                "version": existing_manifest.version,
                "assembly_id": existing_manifest.assembly_id,
                "package_sha256": existing_manifest.package_sha256,
                "archive_path": str(out_path.resolve()),
                "archive_sha256": _sha256_bytes(raw_zip),
                "archive_bytes": len(raw_zip),
                "file_count": len(existing_manifest.files),
                "sections": {k: v.status for k, v in existing_manifest.sections.items()},
                "build_ready": existing_manifest.evidence.build_ready,
                "fab_ready": existing_manifest.evidence.fab_ready,
                "physical_validation": existing_manifest.evidence.physical_validation,
                "licenses": existing_manifest.provenance.licenses.model_dump(mode="json"),
            }
        # If explicit metadata overrides were supplied on top of extracted dir,
        # rebuild manifest cleanly while keeping existing artifact payloads verbatim.
        assembly = Assembly.model_validate(json.loads(members["shop-package/assembly.json"].decode("utf-8")))
        payload_members = {k: v for k, v in members.items() if k not in {"device-manifest.json", "okh.yaml"}}
        if extra_files:
            payload_members.update(extra_files)
        final_manifest, built_members = _build_manifest_and_finalize(
            members=payload_members,
            assembly=assembly,
            package_id=package_id or existing_manifest.package_id,
            title=title or existing_manifest.title,
            description=description if description is not None else existing_manifest.description,
            version=version,
            author=author or existing_manifest.provenance.author,
            licenses=licenses or existing_manifest.provenance.licenses,
            tags=tags if tags is not None else existing_manifest.distribution.tags,
            note=note,
        )
        _write_deterministic_zip(out_path, built_members)
        raw_zip = out_path.read_bytes()
        return {
            "ok": True,
            "schema": SCHEMA_ID,
            "package_id": final_manifest.package_id,
            "title": final_manifest.title,
            "version": final_manifest.version,
            "assembly_id": final_manifest.assembly_id,
            "package_sha256": final_manifest.package_sha256,
            "archive_path": str(out_path.resolve()),
            "archive_sha256": _sha256_bytes(raw_zip),
            "archive_bytes": len(raw_zip),
            "file_count": len(final_manifest.files),
            "sections": {k: v.status for k, v in final_manifest.sections.items()},
            "build_ready": final_manifest.evidence.build_ready,
            "fab_ready": final_manifest.evidence.fab_ready,
            "physical_validation": final_manifest.evidence.physical_validation,
            "licenses": final_manifest.provenance.licenses.model_dump(mode="json"),
        }

    # Case B: Design directory or verified-shop-package/
    if isinstance(source, (str, Path)):
        src_path = Path(source)
        if src_path.is_dir():
            members, assembly = _collect_from_shop_or_design_dir(src_path)
            if extra_files:
                for rel_path, content in extra_files.items():
                    members[rel_path.lstrip("/")] = content
        elif src_path.is_file():
            raw_json = json.loads(src_path.read_text(encoding="utf-8"))
            if "assembly" in raw_json and "document_id" in raw_json:
                doc = load_document(src_path)
                assembly = doc.assembly
            else:
                assembly = Assembly.model_validate(raw_json)
            members, assembly = _collect_from_assembly(assembly, extra_files=extra_files)
        else:
            raise FileNotFoundError(f"source does not exist: {src_path}")
    elif hasattr(source, "assembly") and hasattr(source, "document_id"):
        members, assembly = _collect_from_assembly(source.assembly, extra_files=extra_files)
    else:
        members, assembly = _collect_from_assembly(source, extra_files=extra_files)

    final_manifest, built_members = _build_manifest_and_finalize(
        members=members,
        assembly=assembly,
        package_id=package_id,
        title=title,
        description=description,
        version=version,
        author=author,
        licenses=licenses,
        tags=tags,
        note=note,
    )
    _write_deterministic_zip(out_path, built_members)
    raw_zip = out_path.read_bytes()
    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "package_id": final_manifest.package_id,
        "title": final_manifest.title,
        "version": final_manifest.version,
        "assembly_id": final_manifest.assembly_id,
        "package_sha256": final_manifest.package_sha256,
        "archive_path": str(out_path.resolve()),
        "archive_sha256": _sha256_bytes(raw_zip),
        "archive_bytes": len(raw_zip),
        "file_count": len(final_manifest.files),
        "sections": {k: v.status for k, v in final_manifest.sections.items()},
        "build_ready": final_manifest.evidence.build_ready,
        "fab_ready": final_manifest.evidence.fab_ready,
        "physical_validation": final_manifest.evidence.physical_validation,
        "licenses": final_manifest.provenance.licenses.model_dump(mode="json"),
    }


def _read_and_validate_archive(
    package_path: str | Path,
) -> tuple[ValidationReport, DevicePackageManifest | None, dict[str, bytes]]:
    path = Path(package_path)
    faults: list[PackageFault] = []
    warnings: list[PackageFault] = []
    members: dict[str, bytes] = {}

    if not path.is_file():
        faults.append(
            PackageFault(
                code="invalid_zip",
                path=str(path),
                detail=f"package file does not exist: {path.name}",
                recovery_options=["check package path", "re-export package"],
            )
        )
        return ValidationReport(ok=False, faults=faults), None, members

    try:
        with zipfile.ZipFile(path, "r") as archive:
            seen_names: set[str] = set()
            for info in archive.infolist():
                if info.is_dir():
                    continue
                is_symlink = ((info.external_attr >> 16) & 0o170000) == 0o120000
                if is_symlink or not _is_safe_archive_path(info.filename):
                    faults.append(
                        PackageFault(
                            code="unsafe_archive_path",
                            path=info.filename,
                            detail=f"unsafe or symlink archive member: {info.filename!r}",
                            recovery_options=["re-export with sanitized relative paths"],
                        )
                    )
                    continue
                if info.filename in seen_names:
                    faults.append(
                        PackageFault(
                            code="unsafe_archive_path",
                            path=info.filename,
                            detail=f"duplicate archive member path: {info.filename!r}",
                            recovery_options=["re-export deterministic package"],
                        )
                    )
                    continue
                seen_names.add(info.filename)
                members[info.filename] = archive.read(info.filename)
    except zipfile.BadZipFile as exc:
        faults.append(
            PackageFault(
                code="invalid_zip",
                path=path.name,
                detail=f"corrupt or non-zip package: {exc}",
                recovery_options=["re-export package"],
            )
        )
        return ValidationReport(ok=False, faults=faults), None, members

    if "device-manifest.json" not in members:
        faults.append(
            PackageFault(
                code="missing_manifest",
                path="device-manifest.json",
                detail="top-level device-manifest.json is missing",
                recovery_options=["export package using `pa device-package export`"],
            )
        )
        return ValidationReport(ok=False, faults=faults), None, members

    try:
        raw_manifest = json.loads(members["device-manifest.json"].decode("utf-8"))
    except Exception as exc:
        faults.append(
            PackageFault(
                code="invalid_manifest_schema",
                path="device-manifest.json",
                detail=f"manifest JSON decode failed: {exc}",
                recovery_options=["check JSON encoding of device-manifest.json"],
            )
        )
        return ValidationReport(ok=False, faults=faults), None, members

    if isinstance(raw_manifest, dict):
        raw_prov = raw_manifest.get("provenance")
        if isinstance(raw_prov, dict) and isinstance(raw_prov.get("licenses"), dict):
            raw_lic = raw_prov["licenses"]
            for lic_field in ("hardware", "software", "documentation"):
                lic_val = raw_lic.get(lic_field)
                if not isinstance(lic_val, str) or not is_valid_spdx_expression(lic_val):
                    faults.append(
                        PackageFault(
                            code="invalid_spdx_license",
                            path=f"device-manifest.json#provenance.licenses.{lic_field}",
                            detail=f"invalid SPDX license expression for {lic_field}: {lic_val!r}",
                            recovery_options=[
                                f"use valid SPDX id (e.g. CERN-OHL-S-2.0, Apache-2.0, CC-BY-SA-4.0, or {DEFAULT_PRIVATE_LICENSE})"
                            ],
                        )
                    )
            if any(f.code == "invalid_spdx_license" for f in faults):
                return ValidationReport(
                    ok=False,
                    package_id=str(raw_manifest.get("package_id") or ""),
                    package_sha256=str(raw_manifest.get("package_sha256") or ""),
                    faults=faults,
                ), None, members

    try:
        manifest = DevicePackageManifest.model_validate(raw_manifest)
    except Exception as exc:
        faults.append(
            PackageFault(
                code="invalid_manifest_schema",
                path="device-manifest.json",
                detail=f"manifest schema validation failed: {exc}",
                recovery_options=["check schema version and manifest fields"],
            )
        )
        return ValidationReport(ok=False, faults=faults), None, members

    # Required shop-package anchor
    for req_shop in ("shop-package/manifest.json", "shop-package/assembly.json", "shop-package/bill_of_materials.json"):
        if req_shop not in members or req_shop not in manifest.files:
            faults.append(
                PackageFault(
                    code="missing_manifest" if req_shop not in members else "missing_referenced_file",
                    path=req_shop,
                    detail=f"required shop-package member missing: {req_shop}",
                    recovery_options=["preserve shop-package directory inside .fdev.zip"],
                )
            )

    # Every file declared in manifest.files must exist and match SHA-256 + length
    for rel_path, entry in manifest.files.items():
        if rel_path not in members:
            faults.append(
                PackageFault(
                    code="missing_referenced_file",
                    path=rel_path,
                    detail=f"manifest references missing archive member: {rel_path}",
                    recovery_options=["re-export package cleanly"],
                )
            )
            continue
        raw = members[rel_path]
        if len(raw) != entry.bytes:
            faults.append(
                PackageFault(
                    code="hash_mismatch",
                    path=rel_path,
                    detail=f"byte length mismatch for {rel_path}: recorded {entry.bytes}, actual {len(raw)}",
                    recovery_options=["do not edit archive files manually; re-export package"],
                )
            )
            continue
        actual_sha = _sha256_bytes(raw)
        if actual_sha != entry.sha256:
            faults.append(
                PackageFault(
                    code="hash_mismatch",
                    path=rel_path,
                    detail=f"SHA-256 mismatch for {rel_path}: recorded {entry.sha256}, actual {actual_sha}",
                    recovery_options=["reject tampered package or re-export from source"],
                )
            )

    # No unlisted members (other than device-manifest.json)
    for rel_path in sorted(members):
        if rel_path == "device-manifest.json":
            continue
        if rel_path not in manifest.files:
            faults.append(
                PackageFault(
                    code="unlisted_archive_file",
                    path=rel_path,
                    detail=f"unlisted archive file present without manifest digest: {rel_path}",
                    recovery_options=["remove extra file or re-export package"],
                )
            )

    # Canonical package digest check
    expected_pkg_sha = manifest.compute_digest()
    if manifest.package_sha256 != expected_pkg_sha:
        faults.append(
            PackageFault(
                code="package_digest_mismatch",
                path="device-manifest.json",
                detail=(
                    f"package_sha256 mismatch: recorded {manifest.package_sha256}, "
                    f"computed {expected_pkg_sha}"
                ),
                recovery_options=["reject tampered manifest or recompute via export/fork"],
            )
        )

    # Required section declarations
    for sec in CANONICAL_SECTIONS:
        if sec not in manifest.sections:
            faults.append(
                PackageFault(
                    code="missing_section_undeclared",
                    path=f"device-manifest.json#sections.{sec}",
                    detail=f"section {sec!r} must be explicitly declared (present, partial, or missing)",
                    recovery_options=["declare all 9 canonical sections explicitly"],
                )
            )
        else:
            for sfile in manifest.sections[sec].files:
                if sfile not in manifest.files:
                    faults.append(
                        PackageFault(
                            code="missing_referenced_file",
                            path=sfile,
                            detail=f"section {sec!r} lists file not in manifest.files: {sfile}",
                        )
                    )

    # Check OKH mapping
    if "okh.yaml" not in members or "okh.yaml" not in manifest.files:
        faults.append(
            PackageFault(
                code="okh_mapping_mismatch",
                path="okh.yaml",
                detail="okh.yaml is missing from archive or manifest.files",
            )
        )
    else:
        try:
            okh_doc = yaml.safe_load(members["okh.yaml"].decode("utf-8"))
            if not isinstance(okh_doc, dict):
                raise ValueError("okh.yaml must be a mapping")
            if okh_doc.get("title") != manifest.title or okh_doc.get("version") != manifest.version:
                faults.append(
                    PackageFault(
                        code="okh_mapping_mismatch",
                        path="okh.yaml",
                        detail="okh.yaml title/version does not match device-manifest.json",
                    )
                )
            okh_lic = okh_doc.get("license") or {}
            if (
                not isinstance(okh_lic, dict)
                or okh_lic.get("hardware") != manifest.provenance.licenses.hardware
                or okh_lic.get("software") != manifest.provenance.licenses.software
                or okh_lic.get("documentation") != manifest.provenance.licenses.documentation
            ):
                faults.append(
                    PackageFault(
                        code="okh_mapping_mismatch",
                        path="okh.yaml",
                        detail="okh.yaml license map disagrees with provenance.licenses",
                    )
                )
        except Exception as exc:
            faults.append(
                PackageFault(
                    code="okh_mapping_mismatch",
                    path="okh.yaml",
                    detail=f"failed to parse okh.yaml: {exc}",
                )
            )

    # Honesty & evidence invariants
    shop_manifest_raw = members.get("shop-package/manifest.json")
    fr_raw = members.get("shop-package/fabrication_readiness.json")
    shop_manifest = json.loads(shop_manifest_raw.decode("utf-8")) if shop_manifest_raw else {}
    fr_payload = json.loads(fr_raw.decode("utf-8")) if fr_raw else {}

    if manifest.evidence.fab_ready and not bool(fr_payload.get("fab_ready", False)):
        faults.append(
            PackageFault(
                code="evidence_contradiction",
                path="device-manifest.json#evidence.fab_ready",
                detail="manifest claims fab_ready=true while fabrication_readiness.json reports fab_ready=false",
                recovery_options=["set manifest.evidence.fab_ready=false"],
            )
        )
    if manifest.evidence.build_ready and (
        not bool(shop_manifest.get("build_ready", False)) or manifest.bom.missing_count > 0
    ):
        faults.append(
            PackageFault(
                code="evidence_contradiction",
                path="device-manifest.json#evidence.build_ready",
                detail="manifest claims build_ready=true while shop manifest or BOM missing lines disagree",
                recovery_options=["set manifest.evidence.build_ready=false"],
            )
        )
    if manifest.evidence.physical_validation:
        # Must not contradict readiness and must have an artifact-backed physical_validation claim
        has_pv_claim = any(
            c.evidence_class == "physical_validation"
            and c.source_file
            and c.source_file in manifest.files
            and c.source_sha256 == manifest.files[c.source_file].sha256
            for c in manifest.evidence.claims
        )
        if not bool(fr_payload.get("physical_validation", False)) or not has_pv_claim:
            faults.append(
                PackageFault(
                    code="physical_validation_unbacked",
                    path="device-manifest.json#evidence.physical_validation",
                    detail="physical_validation=true is not backed by verified hardware/HIL evidence",
                    recovery_options=["set physical_validation=false until hardware tests close"],
                )
            )

    for claim in manifest.evidence.claims:
        if claim.evidence_class in ARTIFACT_BACKED_CLASSES:
            if not claim.source_file or claim.source_file not in manifest.files:
                faults.append(
                    PackageFault(
                        code="unsupported_evidence_claim",
                        path=f"evidence.claims.{claim.id}",
                        detail=(
                            f"claim {claim.id!r} with evidence_class={claim.evidence_class!r} "
                            "lacks a referenced source_file in manifest.files"
                        ),
                        recovery_options=["downgrade evidence_class to estimated/declared or attach hashed source report"],
                    )
                )
            elif not claim.source_sha256 or claim.source_sha256 != manifest.files[claim.source_file].sha256:
                faults.append(
                    PackageFault(
                        code="unsupported_evidence_claim",
                        path=claim.source_file,
                        detail=f"claim {claim.id!r} source_sha256 does not match manifest.files[{claim.source_file!r}]",
                    )
                )

    section_statuses = {k: v.status for k, v in manifest.sections.items()}
    if any(st == "missing" for st in section_statuses.values()):
        missing_names = [k for k, st in sorted(section_statuses.items()) if st == "missing"]
        warnings.append(
            PackageFault(
                code="missing_sections_declared",
                severity="warning",
                path="device-manifest.json#sections",
                detail=f"Package explicitly declares missing section(s): {', '.join(missing_names)}",
            )
        )

    report = ValidationReport(
        ok=len(faults) == 0,
        package_id=manifest.package_id,
        package_sha256=manifest.package_sha256,
        faults=faults,
        warnings=warnings,
        sections=section_statuses,
        evidence_summary={
            "build_ready": manifest.evidence.build_ready,
            "fab_ready": manifest.evidence.fab_ready,
            "physical_validation": manifest.evidence.physical_validation,
            "claim_count": len(manifest.evidence.claims),
            "missing_evidence_count": len(manifest.evidence.missing_evidence),
        },
        physical_validation=manifest.evidence.physical_validation,
    )
    return report, manifest, members


@gated("physical_agent.hardware.device_package.validate_device_package")
def validate_device_package(package_path: str | Path) -> dict[str, Any]:
    """Validate zip structure, SHA-256 hashes, schema, OKH, and evidence invariants."""

    report, _manifest, _members = _read_and_validate_archive(package_path)
    return report.as_dict()


def enforce_no_evidence_upgrade(
    recorded_claims: list[EvidenceClaim] | dict[str, str],
    candidate_claims: list[EvidenceClaim] | list[dict[str, Any]] | dict[str, str],
    *,
    recorded_physical_validation: bool = False,
    candidate_physical_validation: bool = False,
) -> list[PackageFault]:
    """Return typed `evidence_upgrade_forbidden` faults if any candidate upgrades recorded evidence."""

    faults: list[PackageFault] = []
    if not recorded_physical_validation and candidate_physical_validation:
        faults.append(
            PackageFault(
                code="evidence_upgrade_forbidden",
                path="evidence.physical_validation",
                detail="import cannot upgrade physical_validation from false to true",
                recovery_options=["keep physical_validation=false; record bench evidence as a separate artifact"],
            )
        )

    recorded_map: dict[str, str] = (
        {k: str(v) for k, v in recorded_claims.items()}
        if isinstance(recorded_claims, dict)
        else {c.id: c.evidence_class for c in recorded_claims}
    )

    if isinstance(candidate_claims, dict):
        items = [{"id": k, "evidence_class": v} for k, v in candidate_claims.items()]
    else:
        items = [
            c.model_dump(mode="json") if isinstance(c, EvidenceClaim) else dict(c)
            for c in candidate_claims
        ]

    for item in items:
        cid = str(item.get("id") or "")
        if item.get("physical_validation") is True and not recorded_physical_validation:
            faults.append(
                PackageFault(
                    code="evidence_upgrade_forbidden",
                    path=f"evidence.claims.{cid}",
                    detail=f"import cannot upgrade claim {cid!r} to physical_validation=true",
                )
            )
        new_cls = str(item.get("evidence_class") or "")
        if cid in recorded_map and new_cls:
            old_cls = recorded_map[cid]
            old_rank = EVIDENCE_RANK.get(old_cls, -1)
            new_rank = EVIDENCE_RANK.get(new_cls, 999)
            if new_rank > old_rank:
                faults.append(
                    PackageFault(
                        code="evidence_upgrade_forbidden",
                        path=f"evidence.claims.{cid}",
                        detail=(
                            f"import cannot upgrade claim {cid!r} evidence_class "
                            f"from {old_cls!r} to {new_cls!r}"
                        ),
                        recovery_options=["preserve recorded evidence_class unchanged on import"],
                    )
                )
    return faults


def _compute_import_checks_and_diff(
    *,
    assembly: Any,
    manifest: DevicePackageManifest,
    members: dict[str, bytes],
    interference_samples: int,
    interference_seed: int,
) -> tuple[dict[str, Any], list[CheckDiff]]:
    """Run deterministic Franklin checks and compare against recorded package evidence."""

    from .analysis import check_interference
    from .fabrication_readiness import evaluate_fabrication_readiness
    from .rotor_clearance import check_rotor_clearance
    from . import routing
    from .sourcing import bom_completeness

    # Parse recorded evidence baselines (read-only)
    cad_report: dict[str, Any] = {}
    if "evidence/reports/cad-report.json" in members:
        try:
            cad_report = json.loads(members["evidence/reports/cad-report.json"].decode("utf-8"))
        except Exception:
            cad_report = {}
    recorded_checks = cad_report.get("checks") if isinstance(cad_report.get("checks"), dict) else {}
    fr_recorded = json.loads(members["shop-package/fabrication_readiness.json"].decode("utf-8"))

    # 1. Static interference check
    interf = check_interference(assembly, samples=interference_samples, seed=interference_seed)
    interf_failed = sum(1 for item in interf.findings if not item.passed)
    interf_summary = {
        "passed": bool(interf.passed),
        "checked_pairs": int(interf.checked_pairs),
        "failed_count": interf_failed,
        "samples": interference_samples,
        "seed": interference_seed,
        "evidence_class": "measured",
        "physical_validation": False,
    }

    # 2. Cable routes & bends + 3. Route clearance
    routes = routing.get_routes(assembly)
    if routes:
        bends = routing.check_routes(assembly, routes)
        routes_summary = {
            "status": "checked",
            "ok": bool(bends.get("ok")),
            "route_count": int(bends.get("route_count") or len(routes)),
            "failed_count": int(bends.get("failed_count") or 0),
            "total_cut_length_m": float(bends.get("total_cut_length_m") or 0.0),
            "evidence_class": "measured",
            "physical_validation": False,
        }
        raw_clr = routing.check_route_clearance(assembly, routes)
        conflicts = []
        for r, row in zip(routes, raw_clr["routes"], strict=True):
            allowed = {r.waypoints[0].instance_id, r.waypoints[-1].instance_id}
            hits = sorted(set(row["interfering_instances"]) - allowed)
            if hits:
                conflicts.append({"route_id": r.id, "interfering_instances": hits})
        route_clearance_summary = {
            "status": "checked",
            "passed": len(conflicts) == 0,
            "route_count": len(routes),
            "conflict_count": len(conflicts),
            "conflicts": conflicts,
            "physical_validation": False,
        }
    else:
        routes_summary = {
            "status": "missing",
            "ok": None,
            "route_count": 0,
            "failed_count": 0,
            "total_cut_length_m": 0.0,
            "evidence_class": "missing",
            "physical_validation": False,
        }
        route_clearance_summary = {
            "status": "missing",
            "passed": None,
            "route_count": 0,
            "conflict_count": 0,
            "conflicts": [],
            "physical_validation": False,
        }

    # 3b. Swept rotor clearance (applicable when rotors exist)
    disks = _select_rotor_disks(assembly)
    if disks:
        rotor = check_rotor_clearance(assembly, disks=disks)
        rotor_summary = {
            "status": "checked",
            "passed": bool(rotor.passed),
            "rotor_count": len(disks),
            "intersecting_count": len(rotor.intersecting),
            "stacked_count": len(rotor.stacked),
            "verdict": rotor.verdict,
            "evidence_class": "computed",
            "physical_validation": False,
        }
    else:
        rotor_summary = {
            "status": "not_applicable",
            "passed": None,
            "rotor_count": 0,
            "intersecting_count": 0,
            "stacked_count": 0,
            "verdict": "no rotors in assembly",
            "evidence_class": "missing",
            "physical_validation": False,
        }

    # 4. BOM completeness
    bom_rep = bom_completeness(assembly)
    bom_counts = dict(bom_rep.counts)
    bom_summary = {
        "complete": bool(bom_rep.complete),
        "line_count": len(bom_rep.lines),
        "order_count": int(bom_counts.get("designation", 0)),
        "fabricate_count": int(bom_counts.get("fabricate", 0)),
        "missing_count": int(bom_counts.get("missing", 0)),
        "evidence_class": "computed",
        "physical_validation": False,
    }

    # 5. Fabrication readiness
    fr_recomputed = evaluate_fabrication_readiness(assembly).as_dict()
    fab_summary = {
        "build_ready": bool(fr_recomputed.get("build_ready")),
        "fab_ready": bool(fr_recomputed.get("fab_ready")),
        "physical_validation": bool(fr_recomputed.get("physical_validation")),
        "causes": list(fr_recomputed.get("causes") or []),
        "evidence_class": "computed",
    }

    recomputed = {
        "interference": interf_summary,
        "cable_routes": routes_summary,
        "route_clearance": route_clearance_summary,
        "rotor_clearance": rotor_summary,
        "bom_completeness": bom_summary,
        "fabrication_readiness": fab_summary,
    }

    diffs: list[CheckDiff] = []

    def _compare(check_id: str, field: str, recorded: Any, recomputed_val: Any, note: str = "") -> None:
        if recorded is None:
            status: Literal["match", "differ", "missing_recorded", "not_recomputed"] = "missing_recorded"
            detail = note or f"no recorded baseline for {check_id}.{field}"
        elif recomputed_val is None:
            status = "not_recomputed"
            detail = note or f"{check_id}.{field} was not applicable on recompute"
        elif recorded == recomputed_val:
            status = "match"
            detail = note or "recomputed value matches recorded evidence"
        else:
            status = "differ"
            detail = note or f"recorded={recorded!r} vs recomputed={recomputed_val!r}"
        diffs.append(
            CheckDiff(
                check_id=check_id,
                field=field,
                recorded=recorded,
                recomputed=recomputed_val,
                status=status,
                detail=detail,
            )
        )

    _compare("interference", "passed", recorded_checks.get("static_fit_passed"), interf_summary["passed"])
    if "static_fit_checked_pairs" in recorded_checks:
        _compare(
            "interference",
            "checked_pairs",
            recorded_checks.get("static_fit_checked_pairs"),
            interf_summary["checked_pairs"],
        )
    if routes:
        _compare("cable_routes", "ok", recorded_checks.get("bends_passed"), routes_summary["ok"])
        _compare("cable_routes", "route_count", recorded_checks.get("route_count"), routes_summary["route_count"])
        rec_part_conflicts = recorded_checks.get("part_conflicts")
        rec_clear = (len(rec_part_conflicts) == 0) if isinstance(rec_part_conflicts, list) else None
        _compare("route_clearance", "passed", rec_clear, route_clearance_summary["passed"])
    if disks:
        _compare("rotor_clearance", "passed", recorded_checks.get("rotor_clearance_passed"), rotor_summary["passed"])

    _compare(
        "bom_completeness",
        "complete",
        manifest.bom.missing_count == 0,
        bom_summary["complete"],
    )
    _compare(
        "fabrication_readiness",
        "fab_ready",
        manifest.evidence.fab_ready,
        fab_summary["fab_ready"],
    )
    _compare(
        "fabrication_readiness",
        "causes",
        list(fr_recorded.get("causes") or []),
        fab_summary["causes"],
    )
    _compare(
        "evidence",
        "physical_validation",
        manifest.evidence.physical_validation,
        fab_summary["physical_validation"],
    )

    return recomputed, diffs


@gated("physical_agent.hardware.device_package.import_device_package")
def import_device_package(
    package_path: str | Path,
    *,
    extract_dir: str | Path | None = None,
    run_checks: bool = True,
    evidence_overrides: list[dict[str, Any]] | dict[str, Any] | None = None,
    interference_samples: int = 10000,
    interference_seed: int = 20261217,
) -> ImportedDevicePackage:
    """Validate, extract, load Assembly, rerun deterministic checks, and diff vs recorded evidence.

    Never overwrites recorded evidence and never upgrades any evidence class.
    """

    from .assembly import Assembly

    src_path = Path(package_path)
    validation, manifest, members = _read_and_validate_archive(src_path)
    if not validation.ok or manifest is None:
        report = ImportReport(
            ok=False,
            package_id=validation.package_id,
            package_sha256=validation.package_sha256,
            validation=validation,
            faults=list(validation.faults),
            physical_validation=False,
        )
        return ImportedDevicePackage(
            report=report,
            manifest=manifest,
            assembly=None,
            extract_dir=None,
            source_path=src_path,
        )

    # Guard against any attempted evidence-class or physical_validation upgrade
    if evidence_overrides is not None:
        if isinstance(evidence_overrides, dict):
            cand_claims = evidence_overrides.get("claims") or evidence_overrides
            cand_pv = bool(evidence_overrides.get("physical_validation", False))
        else:
            cand_claims = evidence_overrides
            cand_pv = any(
                isinstance(item, dict) and item.get("physical_validation") is True
                for item in evidence_overrides
            )
        upgrade_faults = enforce_no_evidence_upgrade(
            manifest.evidence.claims,
            cand_claims,
            recorded_physical_validation=manifest.evidence.physical_validation,
            candidate_physical_validation=cand_pv,
        )
        if upgrade_faults:
            report = ImportReport(
                ok=False,
                package_id=manifest.package_id,
                package_sha256=manifest.package_sha256,
                assembly_id=manifest.assembly_id,
                validation=validation,
                faults=upgrade_faults,
                recorded_evidence=manifest.evidence.model_dump(mode="json"),
                evidence_upgraded=False,
                physical_validation=manifest.evidence.physical_validation,
            )
            return ImportedDevicePackage(
                report=report,
                manifest=manifest,
                assembly=None,
                extract_dir=None,
                source_path=src_path,
            )

    # Extract cleanly without writing sidecars inside extract_dir so round-trip re-export stays identical
    target_dir = (
        Path(extract_dir)
        if extract_dir is not None
        else Path(tempfile.mkdtemp(prefix=f"fdev_import_{manifest.package_id}_"))
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    for rel_path in sorted(members):
        dest = (target_dir / rel_path).resolve()
        if not dest.is_relative_to(target_dir.resolve()):
            raise ValueError(f"unsafe extraction target: {rel_path!r}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(members[rel_path])

    assembly = Assembly.model_validate(
        json.loads(members["shop-package/assembly.json"].decode("utf-8"))
    )
    # Display meshes are not serialised; without this every modelled part is
    # rechecked as its collision proxy and the diff reports phantom interference.
    from .document import rehydrate_assembly_geometry

    rehydrate_assembly_geometry(assembly, target_dir / "shop-package")

    recomputed: dict[str, Any] = {}
    diffs: list[CheckDiff] = []
    if run_checks:
        recomputed, diffs = _compute_import_checks_and_diff(
            assembly=assembly,
            manifest=manifest,
            members=members,
            interference_samples=interference_samples,
            interference_seed=interference_seed,
        )

    report = ImportReport(
        ok=True,
        package_id=manifest.package_id,
        package_sha256=manifest.package_sha256,
        assembly_id=assembly.id,
        assembly_name=assembly.name,
        instance_count=len(assembly.instances),
        extract_dir=str(target_dir.resolve()),
        validation=validation,
        faults=[],
        recorded_evidence=manifest.evidence.model_dump(mode="json"),
        recomputed_checks=recomputed,
        evidence_diff=diffs,
        evidence_upgraded=False,
        physical_validation=manifest.evidence.physical_validation,
    )
    return ImportedDevicePackage(
        report=report,
        manifest=manifest,
        assembly=assembly,
        extract_dir=target_dir,
        source_path=src_path,
    )


@gated("physical_agent.hardware.device_package.fork_device_package")
def fork_device_package(
    source_path: str | Path,
    output_path: str | Path,
    *,
    new_package_id: str,
    version: str = "0.1.0",
    title: str | None = None,
    description: str | None = None,
    author: AuthorInfo | dict[str, Any] | None = None,
    licenses: LicenseSet | dict[str, str] | None = None,
    note: str = "Forked device package",
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Fork a valid `.fdev.zip` with new identity, parent digest, and preserved evidence history."""

    clean_id = _sanitize_slug(new_package_id, "")
    if not clean_id:
        raise ValueError("new_package_id is required and cannot be empty")

    validation, parent_manifest, raw_members = _read_and_validate_archive(source_path)
    if not validation.ok or parent_manifest is None:
        fault_summary = "; ".join(f"{f.code}: {f.detail}" for f in validation.faults)
        raise ValueError(f"cannot fork invalid package ({fault_summary})")

    if clean_id == parent_manifest.package_id and version == parent_manifest.version:
        raise ValueError("fork must have a new package_id or new version")

    author_obj = (
        author
        if isinstance(author, AuthorInfo)
        else AuthorInfo.model_validate(author or {})
    )
    lic_obj = (
        licenses
        if isinstance(licenses, LicenseSet)
        else LicenseSet.model_validate(licenses or parent_manifest.provenance.licenses)
    )

    evidence_snapshot = {
        "build_ready": parent_manifest.evidence.build_ready,
        "fab_ready": parent_manifest.evidence.fab_ready,
        "physical_validation": parent_manifest.evidence.physical_validation,
        "readiness_sha256": parent_manifest.evidence.readiness_sha256,
        "claims": {
            c.id: {
                "status": c.status,
                "evidence_class": c.evidence_class,
                "source_file": c.source_file,
                "source_sha256": c.source_sha256,
            }
            for c in parent_manifest.evidence.claims
        },
    }
    ancestor = ForkAncestor(
        package_id=parent_manifest.package_id,
        version=parent_manifest.version,
        package_sha256=parent_manifest.package_sha256,
        author=parent_manifest.provenance.author,
        note=note,
        evidence_snapshot=evidence_snapshot,
    )
    changelog_entry = ChangelogEntry(
        version=version,
        author=author_obj.name,
        summary=note,
        parent_package_sha256=parent_manifest.package_sha256,
    )
    new_provenance = ProvenanceInfo(
        author=author_obj,
        licenses=lic_obj,
        parent_package_sha256=parent_manifest.package_sha256,
        fork_lineage=[*parent_manifest.provenance.fork_lineage, ancestor],
        changelog=[*parent_manifest.provenance.changelog, changelog_entry],
    )
    new_dist = parent_manifest.distribution.model_copy(
        update={
            "visibility": "private",
            "canonical_url": None,
            "registry_uri": None,
            "tags": list(tags) if tags is not None else list(parent_manifest.distribution.tags),
        }
    )

    fork_manifest = parent_manifest.model_copy(
        update={
            "package_id": clean_id,
            "version": version,
            "title": title or f"{parent_manifest.title} (Fork)",
            "description": description if description is not None else parent_manifest.description,
            "provenance": new_provenance,
            "distribution": new_dist,
            "package_sha256": "",
        }
    )

    fork_members = dict(raw_members)
    fork_members["okh.yaml"] = render_okh_yaml(fork_manifest).encode("utf-8")
    okh_entry = fork_members["okh.yaml"]
    updated_files = dict(fork_manifest.files)
    updated_files["okh.yaml"] = PackageFileEntry(
        sha256=_sha256_bytes(okh_entry),
        bytes=len(okh_entry),
        section="metadata",
        role="okh_manifest",
        media_type="application/yaml",
    )
    fork_manifest.files = {k: updated_files[k] for k in sorted(updated_files)}
    final_manifest = fork_manifest.finalized()
    fork_members["device-manifest.json"] = _canonical_json_bytes(
        final_manifest.to_payload(include_digest=True)
    )

    out_path = Path(output_path)
    _write_deterministic_zip(out_path, fork_members)
    raw_zip = out_path.read_bytes()
    return {
        "ok": True,
        "schema": SCHEMA_ID,
        "package_id": final_manifest.package_id,
        "title": final_manifest.title,
        "version": final_manifest.version,
        "parent_package_sha256": final_manifest.provenance.parent_package_sha256,
        "package_sha256": final_manifest.package_sha256,
        "fork_lineage_depth": len(final_manifest.provenance.fork_lineage),
        "archive_path": str(out_path.resolve()),
        "archive_sha256": _sha256_bytes(raw_zip),
        "archive_bytes": len(raw_zip),
        "build_ready": final_manifest.evidence.build_ready,
        "fab_ready": final_manifest.evidence.fab_ready,
        "physical_validation": final_manifest.evidence.physical_validation,
        "licenses": final_manifest.provenance.licenses.model_dump(mode="json"),
    }


def read_device_package_contents(package_path: str | Path) -> dict[str, Any]:
    """Read manifest, validation, OKH YAML, WireViz YAML, and assembly for inspection / Studio UI."""

    validation, manifest, members = _read_and_validate_archive(package_path)
    if manifest is None:
        return {"ok": False, "validation": validation.as_dict(), "manifest": None, "members": {}}
    text_previews: dict[str, str] = {}
    for rel_path in sorted(members):
        if rel_path.endswith((".yaml", ".yml", ".param", ".md", ".json")) and len(members[rel_path]) <= 512_000:
            text_previews[rel_path] = members[rel_path].decode("utf-8", errors="replace")
    return {
        "ok": validation.ok,
        "validation": validation.as_dict(),
        "manifest": manifest,
        "members": members,
        "text_previews": text_previews,
    }


def plain_english_evidence_summary(
    manifest: DevicePackageManifest,
    *,
    import_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Turn machine readiness & per-claim classes into plain human sentences."""

    ev = manifest.evidence
    missing_sections = [
        name for name, rec in sorted(manifest.sections.items()) if rec.status == "missing"
    ]
    partial_sections = [
        name for name, rec in sorted(manifest.sections.items()) if rec.status == "partial"
    ]

    if ev.physical_validation:
        headline = "Physically validated device package."
    elif ev.fab_ready:
        headline = "Manufacturing package complete in simulation; physical build & test not yet done."
    elif ev.build_ready:
        headline = (
            "Parts kit is specified, but fabrication gates remain incomplete and "
            "the machine has not been physically built or flown."
        )
    else:
        headline = (
            "Engineering package exported with open requirements or fabrication gates; "
            "no physical validation has occurred."
        )

    bullets = [
        (
            f"Kit completeness (build_ready): {'Yes' if ev.build_ready else 'No'} — "
            f"{manifest.bom.order_count} parts to order by designation, "
            f"{manifest.bom.fabricate_print_count} to fabricate/print, "
            f"{manifest.bom.missing_count} missing."
        ),
        (
            f"Fabrication gates (fab_ready): {'Yes' if ev.fab_ready else 'No'} — "
            + (
                "all contracted Part-0 gates passed."
                if ev.fab_ready
                else "some contracted Part-0 gates are open or vacuous (see fabrication_readiness)."
            )
        ),
        (
            "Physical validation: No — all software checks, fits, and simulations remain "
            "pre-hardware evidence until bench bring-up and real tests are attached."
            if not ev.physical_validation
            else "Physical validation: Yes (hardware evidence attached)."
        ),
    ]
    if missing_sections:
        bullets.append(f"Missing sections (declared explicitly): {', '.join(missing_sections)}.")
    if partial_sections:
        bullets.append(f"Partial sections (see missing_items): {', '.join(partial_sections)}.")

    claim_rows = [
        {
            "id": c.id,
            "claim": c.claim,
            "status": c.status,
            "evidence_class": c.evidence_class,
            "plain_class": {
                "missing": "Not supplied / unverified",
                "estimated": "Analytical or simulation estimate (not measured)",
                "declared": "Author declaration / spec (not measured)",
                "computed": "Calculated deterministically from CAD / standards",
                "measured": "Measured from geometry sampling / trace replay",
                "manufacturer": "From manufacturer datasheet record",
                "external_fea": "External FEA report",
                "physical_validation": "Measured on physical hardware",
            }.get(c.evidence_class, c.evidence_class),
            "note": c.note,
            "source_file": c.source_file or "none",
        }
        for c in ev.claims
    ]

    diff_summary: list[dict[str, Any]] = []
    if import_report and isinstance(import_report.get("evidence_diff"), list):
        diff_summary = [dict(d) for d in import_report["evidence_diff"]]

    return {
        "headline": headline,
        "bullets": bullets,
        "claims": claim_rows,
        "missing_sections": missing_sections,
        "partial_sections": partial_sections,
        "evidence_diff": diff_summary,
        "physical_validation": ev.physical_validation,
    }


__all__ = [
    "CANONICAL_SECTIONS",
    "DEFAULT_PRIVATE_LICENSE",
    "EVIDENCE_RANK",
    "GALLERY_SCHEMA_VERSION",
    "MEDIA_TYPE",
    "OKH_UNMAPPABLE_FIELDS",
    "PACKAGE_EXTENSION",
    "SCHEMA_ID",
    "SPEC_VERSION",
    "AuthorInfo",
    "BomSummary",
    "ChangelogEntry",
    "CheckDiff",
    "DevicePackageManifest",
    "DistributionInfo",
    "EvidenceClaim",
    "EvidenceSummary",
    "ForkAncestor",
    "ImportReport",
    "ImportedDevicePackage",
    "LicenseSet",
    "PackageFault",
    "PackageFileEntry",
    "ProvenanceInfo",
    "SectionRecord",
    "ValidationReport",
    "build_okh_manifest",
    "enforce_no_evidence_upgrade",
    "export_device_package",
    "fork_device_package",
    "harness_to_wireviz_yaml",
    "import_device_package",
    "is_valid_spdx_expression",
    "plain_english_evidence_summary",
    "read_device_package_contents",
    "render_okh_yaml",
    "validate_device_package",
]
