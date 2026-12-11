# Franklin Device Package Specification (v0.1)

**Schema identifier:** `franklin.device_package.v0.1`  
**Spec version:** `0.1`  
**Container name:** Franklin Device Package (FDP)  
**File extension:** `.fdev.zip`  
**Media type:** `application/vnd.franklin.device+zip` (fallback: `application/zip`)  
**Status:** Draft v0.1 — local-only by default (no public gallery or remote hosting yet)

---

## 1. Purpose and Relationship to Existing Shop Packages

A Franklin Device Package (`.fdev.zip`) bundles one complete buildable machine — mechanical geometry, electronics design & fabrication outputs, wiring harness + WireViz netlist, firmware & starter configuration, split ORDER / FABRICATE / MISSING bill of materials, fastener schedule, assembly traveler, requirements, and machine-checkable verification evidence — into a single content-addressed zip archive.

FDP **extends, and never replaces**, Franklin's existing shop build package (`franklin.assembly.build_package.v1`, produced by `write_assembly_build_package` in `src/physical_agent/hardware/assembly_build.py`):

- The existing shop package files (`manifest.json`, `assembly.json`, `bill_of_materials.json`, `fabrication_readiness.json`, `shopping_list.md`, `README.md`, and optional `requirements_report.json`, `balance_report.json`, `sizing_report.json`) are preserved verbatim under `shop-package/`.
- Franklin's hosted shop-package exporter (`hardware/shop_package.py`) continues to enforce its 512 KiB per-file / 8 MiB archive caps for `/api/shop-package` and skips `.stl`/`.step` assets into `SKIPPED.txt`. By contrast, `.fdev.zip` is **unstripped**: it retains full STEP, STL/3MF, DXF, electronics, harness, firmware, and verification artifacts.
- Every section is optional to populate, **mandatory to declare**: absent disciplines appear explicitly with `status: "missing"`, never omitted silently.

---

## 2. Container Name, Extension, and Justification

- **Name:** *Franklin Device Package (FDP)*
- **Extension:** `.fdev.zip`

**Why `.fdev.zip` instead of a bespoke opaque extension (`.fpkg`, `.fdp`) or bare `.zip`:**

1. **Zero-tooling inspection:** Any OS file manager, unzip utility, CI runner, or browser can inspect a `.fdev.zip` without special file associations.
2. **Typed recognition:** The `.fdev` double-extension distinguishes a whole-device verified package from generic archives and from stripped shop-kit zips (`*-shop-package.zip`).
3. **No collision:** `.fdp` conflicts with Adobe LiveCycle / FlashDevelop project files, and `.fpkg` conflicts with FreeBSD / Fuchsia package conventions.

---

## 3. Deterministic ZIP Rules and Content Addressing

To guarantee deterministic round-trips (`export → validate → import → re-export` produces an identical digest), compliant `.fdev.zip` writers MUST obey:

1. **POSIX-normalized relative paths:** Forward slashes (`/`) only; no leading `/`, no `.` or `..` segments, no backslashes (`\`), no symlinks, no duplicate paths, no directory-only entries required.
2. **Sorted archive order:** All members written in strict lexicographical UTF-8 path order (`sorted(members.keys())`).
3. **Fixed zip metadata:** Every `ZipInfo` entry MUST use:
   - `compress_type = zipfile.ZIP_DEFLATED`
   - `date_time = (1980, 1, 1, 0, 0, 0)`
   - `external_attr = 0o100644 << 16`
4. **Canonical JSON:** Manifests written with `sort_keys=True`, `indent=2`, `ensure_ascii=True`, and trailing `\n`.
5. **Canonical package digest (`package_sha256`):**
   - `manifest.files` maps **every** archive member path (except `device-manifest.json` itself) to its lowercase 64-hex `sha256`, byte count (`bytes`), `section`, `role`, and `media_type`.
   - `package_sha256` is the lowercase 64-hex SHA-256 digest of the canonical compact UTF-8 JSON encoding (`json.dumps(payload_without_package_sha256, sort_keys=True, separators=(",", ":"), ensure_ascii=True)`) of `device-manifest.json` with `package_sha256` omitted.
   - Because `files` commits to every member's exact bytes (including `okh.yaml`, `shop-package/*`, and `evidence/*`), `package_sha256` cryptographically commits to the entire device package.

---

## 4. Archive Directory Layout and Section Contracts

```text
<package_id>.fdev.zip
├── device-manifest.json              # Canonical franklin.device_package.v0.1 manifest
├── okh.yaml                          # Generated Open Know-How (OKH v1.0) manifest
├── shop-package/                     # Preserved franklin.assembly.build_package.v1
│   ├── manifest.json
│   ├── assembly.json
│   ├── bill_of_materials.json
│   ├── fabrication_readiness.json
│   ├── shopping_list.md
│   ├── README.md
│   ├── requirements_report.json      # Optional
│   ├── balance_report.json           # Optional
│   └── sizing_report.json            # Optional
├── geometry/
│   ├── step/                         # CAD B-rep parts & assemblies (*.step, *.stp, *_manifest.json)
│   ├── print/                        # Printable meshes (*.3mf, *.stl, *_manifest.json)
│   └── dxf/                          # 2D cut profiles (*.dxf, *_manifest.json)
├── electronics/
│   ├── kicad/                        # *.kicad_pro, *.kicad_sch, *.kicad_pcb, libraries
│   ├── fab/                          # Gerber / Excellon / IPC-2581 fabrication outputs
│   └── schematic/                    # Schematic & assembly PDFs (*.pdf)
├── harness/
│   ├── harness.json                  # franklin.harness_package.v1
│   ├── harness.md                    # Human-readable cut list & pinout
│   └── harness.wireviz.yaml          # WireViz-compatible harness definition
├── firmware/
│   ├── firmware_manifest.json        # Target board, firmware family, image/config hashes
│   ├── config/                       # Starter / tuned parameter files (*.param, *.cfg, *.json)
│   ├── source/                       # Firmware source trees / patches (optional)
│   └── bin/                          # Compiled images (*.bin, *.hex, *.apj, *.uf2) (optional)
├── manufacturing/
│   ├── fastener_schedule.json        # franklin.fastener_schedule.v1
│   ├── traveler.json                 # franklin.assembly_traveler.v1
│   └── traveler.md                   # Shop traveler work instructions & bring-up checks
└── evidence/
    ├── verification_evidence.json    # Consolidated evidence index & per-claim table
    └── reports/                      # Deterministic/analytical reports (*.json)
```

### Section Presence Rules (`sections`)

`device-manifest.json` MUST contain entries for all 9 canonical section keys:

1. `geometry`
2. `electronics`
3. `harness`
4. `firmware`
5. `bom`
6. `fastener_schedule`
7. `assembly_traveler`
8. `requirements`
9. `verification_evidence`

Each `SectionRecord` MUST declare:
- `status`: `"present" | "partial" | "missing"`
- `files`: sorted list of archive member paths belonging to this section
- `present_items`: concrete artifacts/capabilities included (e.g. `["step", "stl", "dxf"]` or `["parameter_config"]`)
- `missing_items`: concrete expected items that are absent (e.g. `["3mf"]`, `["kicad_sources", "gerber_or_ipc2581", "schematic_pdf"]`, `["compiled_binary", "source"]`, `["physical_validation"]`)
- `detail`: plain-English explanation of what is included and what is absent
- `metadata`: structured section-specific metadata (e.g. `target_board`, `firmware_family`, `connector_count`, `cut_count`, `step_count`, `stl_count`, `dxf_count`)

Honest status assignment:
- `status: "missing"` whenever no artifacts for that section exist (never fabricate empty placeholders just to turn a section green).
- `status: "partial"` whenever a multi-subartifact section has some deliverables and explicit missing pieces (for instance, `.param` firmware configuration + target board present while compiled `.bin`/source are absent; or `STEP` + `STL` + `DXF` present without `3MF`; or analytical simulation evidence present while `physical_validation` is open).
- `status: "present"` when the section's deliverables are populated (and for `bom`, whenever `bill_of_materials.json` exists and zero lines are unresolved `missing`).

---

## 5. Sub-Section Details

### 5.1 Geometry (`geometry/`)
- **STEP** (`geometry/step/`): authoritative B-rep geometry for CNC/waterjet/machining and master CAD interchange.
- **Print** (`geometry/print/`): `.3mf` (preferred for print orientation/material metadata) and/or `.stl` meshes, plus optional `mesh_manifest.json`.
- **DXF** (`geometry/dxf/`): 2D flat-pattern cut profiles for carbon plate / sheet stock.
- Subformat availability MUST be reported explicitly in `sections.geometry.metadata.formats` (`{"step": bool, "3mf": bool, "stl": bool, "dxf": bool}`).

### 5.2 Electronics (`electronics/`)
- **KiCad sources** (`electronics/kicad/`): `.kicad_pro`, `.kicad_sch`, `.kicad_pcb`, custom footprints/symbols.
- **Fabrication outputs** (`electronics/fab/`): Gerber + Excellon drill bundles or IPC-2581 XML.
- **Schematic PDF** (`electronics/schematic/`): human-readable schematic / BOM overlay PDFs.
- For designs composed solely of commercial off-the-shelf (COTS) avionics modules without a custom PCB layout, `sections.electronics.status` MUST be `"missing"` (not invented) with `missing_items: ["kicad_sources", "gerber_or_ipc2581", "schematic_pdf"]`, while the COTS avionics boards remain listed in the ORDER BOM and electrical nets in `harness/`.

### 5.3 Harness (`harness/`)
- Carries Franklin's existing `harness.json` (`franklin.harness_package.v1`, including `connectors`, `pin_maps`, `cut_list`, `looms`, `findings`, `passed`, `physical_validation: false`) and optional `harness.md`.
- Generates a deterministic **WireViz-compatible YAML** file (`harness/harness.wireviz.yaml`) containing `connectors`, `cables`, and `connections` derived solely from `harness.json` (`connectors`, `pin_maps`, `cut_list`):
  - Wire gauges stay exact (`gauge: <AWG>`, `gauge_unit: AWG`) when declared/sized, or are omitted / noted missing rather than guessed.
  - Unpinned / `"missing"` pin signals remain `"missing"` in `pinlabels`.
  - Lengths record cut length in metres from `cut_list`.

### 5.4 Firmware and Configuration (`firmware/`)
- `firmware/firmware_manifest.json` records:
  - `target_board` (extracted from `# Target Board:` comments in `.param` files or `firmware_artifacts` records; `"missing"` if unknown)
  - `firmware_family` (e.g. `ArduCopter >= 4.6.0`, extracted from `# Firmware:` headers)
  - `config_files`, `source_files`, `binary_files`
  - `bound_artifacts` (from `assembly.parameter_records.get("firmware_artifacts")`)
  - `flashed: false`, `physical_validation: false`
- Supports source files (`firmware/source/`), binaries (`firmware/bin/`), and parameter/config files (`firmware/config/`). If only starter `.param` files exist (no compiled firmware binary or source tree), `sections.firmware.status` MUST be `"partial"`.

### 5.5 Bill of Materials (`bom`)
- Preserves `shop-package/bill_of_materials.json` (`franklin.assembly.bom.v1`) and `shop-package/shopping_list.md`.
- `manifest.bom` provides a machine-readable summary explicitly split into:
  - `order_lines`: purchased COTS components and ISO fastener designations (`order_as` text, `source` in `{"manufacturer", "standard"}`, catalogue designation, examples/alternates when grounded in `components/`).
  - `fabricate_print_lines`: custom manufactured/printed parts (`how`: e.g. process/material/export format).
  - `missing_lines`: parts lacking both verified designation and fabricatable geometry.
- **No invented SKUs, vendor URLs, prices, or lead times:** `sourcing_status` remains `"unsourced"` and `lead_time_status` remains `"missing"`. Optional author-supplied cost estimate spreadsheets (such as `bom_cost_breakdown.json`) live separately under `evidence/reports/` with `evidence_class: "declared"` or `"estimated"`, never masquerading as verified distributor checkout state.

### 5.6 Fastener Schedule & Assembly Traveler (`manufacturing/`)
- `manufacturing/fastener_schedule.json` (`franklin.fastener_schedule.v1`): derived from modeled hole geometry; if 0 modeled fastener patterns exist, the schedule still declares `pattern_count: 0` honestly (note in `detail` that thread/torque checks on unmodeled fasteners are not closed).
- `manufacturing/traveler.json` (`franklin.assembly_traveler.v1`) and `traveler.md`: shop steps, torque/adhesive callouts (`missing` unless declared), and bring-up tests (`unevaluated` unless backed by bench evidence).

### 5.7 Requirements & Verification Evidence (`shop-package/` and `evidence/`)
- `shop-package/requirements_report.json` carries requirements evaluation status verbatim.
- `evidence/reports/*.json` preserves supporting report artifacts (`cad-report.json`, `flight-screen.json`, `gimbal-sweep.json`, etc.).
- `evidence/verification_evidence.json` consolidates the evidence table and claims referenced by `device-manifest.json`.

---

## 6. Evidence, Honesty Invariants, and Non-Upgrade on Import

Every claim in `manifest.evidence.claims` carries:
- `id`: stable claim identifier (e.g. `static_interference`, `cable_route_bends`, `rotor_clearance`, `flight_6dof_screen`, `physical_validation`)
- `subject`, `claim`, `value`, `unit`, `status` (`"pass" | "fail" | "unevaluated" | "missing"`)
- `evidence_class`: one of Franklin's strictly ordered fidelity ladder levels:
  1. `missing` (rank 0)
  2. `estimated` (rank 1)
  3. `declared` (rank 2)
  4. `computed` (rank 3)
  5. `measured` / `manufacturer` (rank 4)
  6. `external_fea` (rank 5)
  7. `physical_validation` (rank 6)
- `source_file`: archive-relative path supporting the claim (REQUIRED when `evidence_class >= measured`)
- `source_sha256`: SHA-256 of `source_file` (MUST match `manifest.files[source_file].sha256`)

**Mandatory Invariants (checked by `validate` and `import`):**
1. **`build_ready`, `fab_ready`, `physical_validation` fidelity:**
   - `manifest.evidence.fab_ready` MUST NOT be `true` if `shop-package/fabrication_readiness.json` reports `fab_ready: false`.
   - `manifest.evidence.build_ready` MUST NOT be `true` if `shop-package/manifest.json` reports `build_ready: false` or `manifest.bom.missing_count > 0`.
   - `manifest.evidence.physical_validation` MUST remain `false` unless backed by a hashed physical/HIL validation record inside the archive AND consistent with `fabrication_readiness.json`.
2. **Claim backing:** Any claim marked `measured`, `manufacturer`, `external_fea`, or `physical_validation` MUST reference an existing archive member in `manifest.files` with matching `source_sha256`.
3. **Never upgrade evidence on import (`evidence_upgrade_forbidden`):**
   - Importing a package MAY rerun deterministic geometry/routing/BOM/readiness checks and compute a structured `evidence_diff` showing where recomputed checks differ from recorded values.
   - Import MUST **never overwrite** the package's recorded evidence and MUST **never upgrade** any claim's `evidence_class` or flip `physical_validation` to `true`.
   - Passing overrides or mutated import metadata that increase any claim's rank (`EVIDENCE_RANK[new] > EVIDENCE_RANK[recorded]`) MUST fail with typed fault `evidence_upgrade_forbidden`.

---

## 7. Provenance, Licensing, Forking, and Future Gallery Data Model

### 7.1 Author & Separate SPDX Licenses
- `provenance.author`: `{name, handle, email, organization, url}` (`name: "missing"` if unprovided).
- `provenance.licenses`: valid SPDX license identifier or `LicenseRef-*` string **separately** for:
  - `hardware` (e.g. `CERN-OHL-S-2.0`, `CERN-OHL-P-2.0`, `CERN-OHL-W-2.0`, `CC-BY-SA-4.0`, `TAPR-OHL-1.0`)
  - `software` (e.g. `Apache-2.0`, `MIT`, `GPL-3.0-only`, `BSD-3-Clause`)
  - `documentation` (e.g. `CC-BY-SA-4.0`, `CC-BY-4.0`, `CC0-1.0`)
- **Private-by-default:** When exported without explicit license arguments, all three default to `"LicenseRef-Franklin-Private"`, preventing accidental open-source relicensing of private designs.

### 7.2 Forking (`parent_package_sha256` and `fork_lineage`)
When a package is forked via `fork`:
- It receives a new `package_id` (and/or new `version`).
- `provenance.parent_package_sha256` MUST equal the parent's `package_sha256`.
- `provenance.fork_lineage` appends a `ForkAncestor` snapshot preserving the parent's `package_id`, `version`, `package_sha256`, `author`, `note`, and complete `evidence_snapshot` (`build_ready`, `fab_ready`, `physical_validation`, and per-claim `{evidence_class, status}`).
- `provenance.changelog` appends a `ChangelogEntry` referencing `parent_package_sha256`.
- Forking MUST preserve recorded evidence without upgrading `evidence_class` or `physical_validation`.

### 7.3 Future-Ready Distribution Block (`distribution`)
Although v0.1 operates strictly locally (no public gallery or hosting yet), every manifest carries a reserved `distribution` block designed so a future index/gallery/registry layer can ingest `.fdev.zip` without schema migration:
```json
{
  "visibility": "private",
  "registry_uri": null,
  "canonical_url": null,
  "tags": [],
  "summary_image": null,
  "gallery_schema_version": "0.1-reserved"
}
```
Local Studio workspaces store a matching index at `<workspace>/packages/index.json` keyed by `package_id` and `package_sha256`.

---

## 8. Open Know-How (OKH) Compatibility (`okh.yaml`)

Every `.fdev.zip` emits a companion `okh.yaml` targeting **Internet of Production Alliance (IoPA) Open Know-How (OKH) v1.0** (`okh-manifest-version: "1.0.0"`, compatible with OKH-LOSH indexing concepts) so Franklin packages can be harvested by OKH-aware open-hardware indexes without writing a custom parser first.

### 8.1 Mapped Fields

| Franklin Manifest Path | OKH v1.0 Field | Notes |
| --- | --- | --- |
| `"1.0.0"` | `okh-manifest-version` | Fixed OKH spec target |
| `"en"` | `manifest-language` | Default language tag |
| `title` | `title` | Human-readable machine name |
| `description` | `description` | Project description (`description or title`) |
| `version` | `version` | Semantic or author version string |
| `derived` | `development-stage` | `"prototype"` when geometry + BOM present, `"concept"` otherwise; never `"production"` while `physical_validation` is `false` |
| `provenance.author` | `licensor`, `manifest-author` | Maps `name`, `email`, `affiliation`/`organization` |
| `provenance.licenses.{hardware,software,documentation}` | `license.{hardware,software,documentation}` | Direct 1:1 SPDX mapping (OKH uses identical 3-way HW/SW/docs split) |
| `distribution.tags` | `keywords` | Keyword array |
| `distribution.canonical_url` | `project-link` | Null while private/local |
| `provenance.parent_package_sha256` | `derivative-of` | Populated on fork (`name`, `package_sha256` identifier) |
| `shop-package/bill_of_materials.json` | `bom` | Relative archive path inside bundle |
| `geometry/step/*`, `shop-package/assembly.json` | `design-files` | Title + path entries |
| `geometry/print/*`, `geometry/dxf/*`, `electronics/fab/*` | `manufacturing-files` | Path entries (`stl`, `3mf`, `dxf`, Gerber) |
| `electronics/schematic/*`, `electronics/kicad/*` | `schematics` | Present only when non-empty |
| `manufacturing/traveler.md`, `shop-package/README.md` | `making-instructions` | Assembly instructions |
| `firmware/config/*`, `firmware/source/*`, `firmware/bin/*` | `software` | Path + target board metadata |
| Derived standards from BOM / fasteners | `standards-used` | ISO/metric/JIS/MIL standard designations cited |

### 8.2 Unmappable Fields (Recorded Explicitly in Both Spec & `device-manifest.json`)

The OKH metadata schema focuses on discovery, authorship, licensing, and document links; it does **not** have native typed semantics for machine-verifiable build/honesty guarantees. The following Franklin FDP v0.1 fields have no lossless OKH counterpart and therefore remain authoritative in `device-manifest.json` and `evidence/verification_evidence.json` (and are listed under `manifest.okh_unmapped_fields`):

1. **`package_sha256` and per-file `files[path].sha256` inventory:** OKH supports advisory release URLs/timestamps, not a closed content-addressed cryptographic tree over all archive bytes.
2. **Per-claim `evidence_class` ladder & hash binding (`missing` < `estimated` < `declared` < `computed` < `measured`/`manufacturer` < `external_fea` < `physical_validation`):** OKH has a coarse `development-stage` / `trl` scalar, not per-claim epistemology tied to artifact SHA-256s.
3. **Readiness triad (`build_ready`, `fab_ready`, `physical_validation`):** Separating kit completeness (`build_ready`), manufacturing gate closure (`fab_ready`), and hardware-in-the-loop validation (`physical_validation`) cannot be collapsed into OKH's single `development-stage`.
4. **First-class explicit `missing` section and field declarations:** OKH treats omitted keys ambiguously; FDP explicitly asserts what is `missing` (e.g., `electronics: missing`, `physical_validation: false`).
5. **Non-upgrade import invariant & recomputed-vs-recorded diffing:** OKH has no verification-on-import contract.
6. **ORDER vs FABRICATE/PRINT vs MISSING no-invented-SKU BOM contract:** OKH `bom` is a file path reference, whereas Franklin enforces distributor-searchable designations vs fabricatable geometry vs explicit gaps.
7. **Executable 3D parametric assembly graph (`shop-package/assembly.json`, mates, port constraints, cable polylines) & multi-hop `fork_lineage` evidence history:** Preserved inside `device-manifest.json` and `shop-package/assembly.json`.

---

## 9. Validation Fault Taxonomy

`validate` and `import` emit typed `PackageFault(code, severity, path, detail, recovery_options)` records:

| Fault `code` | Meaning |
| --- | --- |
| `invalid_zip` | File is missing, unreadable, or corrupt zip archive |
| `unsafe_archive_path` | Path traversal (`..`), absolute path, backslash, duplicate member, or symlink inside zip |
| `missing_manifest` | Archive lacks top-level `device-manifest.json` or required `shop-package/` files |
| `invalid_manifest_schema` | `device-manifest.json` fails Pydantic v2 schema or fork lineage rules |
| `missing_referenced_file` | A path declared in `manifest.files` or `manifest.sections` is absent from the zip |
| `unlisted_archive_file` | A zip member exists that is not committed to in `manifest.files` |
| `hash_mismatch` | Archive member bytes or SHA-256 digest differs from `manifest.files` |
| `package_digest_mismatch` | Canonical `package_sha256` does not match `device-manifest.json` |
| `invalid_spdx_license` | Empty or syntactically invalid SPDX / `LicenseRef-*` license string |
| `missing_section_undeclared` | One of the 9 required section keys is absent from `manifest.sections` |
| `evidence_contradiction` | `build_ready` / `fab_ready` / `physical_validation` contradicts `shop-package` reports or BOM state |
| `physical_validation_unbacked` | `physical_validation: true` claimed without valid hardware/HIL verification evidence |
| `unsupported_evidence_claim` | Claim marked `measured`/`manufacturer`/`external_fea`/`physical_validation` lacks a matching hashed `source_file` |
| `evidence_upgrade_forbidden` | Import attempted to silently upgrade an evidence class or `physical_validation` |
| `okh_mapping_mismatch` | `okh.yaml` missing, unparseable, or disagrees with `device-manifest.json` |
