"""Tests for Whole-Device Sharing (`.fdev.zip`, spec v0.1)."""

from __future__ import annotations

import base64
import hashlib
import http.cookiejar
import io
import json
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import pytest
import yaml

from physical_agent.cli import run_cli
from physical_agent.hardware.assembly import Assembly
from physical_agent.hardware.catalogue import build
from physical_agent.hardware.device_package import (
    DEFAULT_PRIVATE_LICENSE,
    export_device_package,
    fork_device_package,
    import_device_package,
    read_device_package_contents,
    validate_device_package,
)
from physical_agent.hardware.samples import build_sample
from physical_agent.hardware.solids import Transform

SCRATCH_ROOT = Path(__file__).resolve().parent / "fixtures" / "device_packages"
AETHER5_DIR = SCRATCH_ROOT / "aether5-v2"
KESTREL4_DIR = SCRATCH_ROOT / "kestrel4-sub300"


def _rewrite_zip_bytes(
    src_zip: Path,
    dst_zip: Path,
    *,
    replacements: dict[str, bytes] | None = None,
    extras: dict[str, bytes] | None = None,
    remove: set[str] | None = None,
) -> None:
    replacements = replacements or {}
    extras = extras or {}
    remove = remove or set()
    with zipfile.ZipFile(src_zip, "r") as zin, zipfile.ZipFile(
        dst_zip, "w", compression=zipfile.ZIP_DEFLATED
    ) as zout:
        for info in zin.infolist():
            if info.filename in remove:
                continue
            payload = replacements.get(info.filename, zin.read(info.filename))
            zout.writestr(info.filename, payload)
        for name, payload in extras.items():
            zout.writestr(name, payload)


# ---------------------------------------------------------------------------
# 1 & 2. Round-Trip Tests on Real Existing Designs
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (AETHER5_DIR / "verified-shop-package" / "assembly.json").is_file(),
    reason="aether5-v2 scratch package not present on disk",
)
def test_roundtrip_aether5_v2(tmp_path: Path) -> None:
    pkg1 = tmp_path / "aether5_1.fdev.zip"
    pkg2 = tmp_path / "aether5_2.fdev.zip"
    ext = tmp_path / "aether5_extract"

    res1 = export_device_package(AETHER5_DIR, pkg1)
    assert res1["ok"] is True
    assert res1["physical_validation"] is False
    assert res1["sections"]["electronics"] == "missing"
    assert res1["sections"]["harness"] == "present"
    # The Aether shop package includes the board in its BOM but has no firmware artifact.
    assert res1["sections"]["firmware"] == "missing"
    assert res1["sections"]["bom"] == "present"

    val = validate_device_package(pkg1)
    assert val["ok"] is True, val["faults"]
    assert val["physical_validation"] is False

    contents = read_device_package_contents(pkg1)
    manifest = contents["manifest"]
    assert manifest.provenance.licenses.hardware == DEFAULT_PRIVATE_LICENSE
    assert manifest.provenance.licenses.software == DEFAULT_PRIVATE_LICENSE
    assert manifest.provenance.licenses.documentation == DEFAULT_PRIVATE_LICENSE
    assert manifest.bom.order_count == 39
    assert manifest.bom.fabricate_print_count == 33
    assert manifest.bom.missing_count == 0

    wireviz = yaml.safe_load(contents["text_previews"]["harness/harness.wireviz.yaml"])
    assert wireviz["connectors"] and wireviz["cables"] and wireviz["connections"]
    okh = yaml.safe_load(contents["text_previews"]["okh.yaml"])
    assert okh["okh-manifest-version"] == "1.0.0"

    imported = import_device_package(pkg1, extract_dir=ext, run_checks=True)
    assert imported.report.ok is True
    assert imported.report.physical_validation is False
    assert imported.report.recomputed_checks["interference"]["passed"] is True
    assert imported.report.recomputed_checks["cable_routes"]["ok"] is True
    assert imported.report.recomputed_checks["route_clearance"]["passed"] is True
    assert imported.report.recomputed_checks["rotor_clearance"]["passed"] is True

    # Re-export produces identical canonical digest
    res2 = export_device_package(imported, pkg2)
    assert res2["package_sha256"] == res1["package_sha256"]


@pytest.mark.skipif(
    not (KESTREL4_DIR / "verified-shop-package" / "assembly.json").is_file(),
    reason="kestrel4-sub300 scratch package not present on disk",
)
def test_roundtrip_kestrel4_sub300(tmp_path: Path) -> None:
    pkg1 = tmp_path / "kestrel4_1.fdev.zip"
    pkg2 = tmp_path / "kestrel4_2.fdev.zip"
    ext = tmp_path / "kestrel4_extract"

    res1 = export_device_package(KESTREL4_DIR, pkg1)
    assert res1["ok"] is True
    assert res1["physical_validation"] is False

    val = validate_device_package(pkg1)
    assert val["ok"] is True, val["faults"]

    contents = read_device_package_contents(pkg1)
    manifest = contents["manifest"]
    assert manifest.bom.order_count == 30
    assert manifest.bom.fabricate_print_count == 12
    assert manifest.bom.missing_count == 0
    assert "GHF405AIO" in str(manifest.sections["firmware"].metadata.get("target_board"))

    imported = import_device_package(pkg1, extract_dir=ext, run_checks=True)
    assert imported.report.ok is True
    assert imported.report.evidence_upgraded is False
    # Imported diff detects genuine recomputed differences without overwriting recorded data
    diff_map = {(d.check_id, d.field): d for d in imported.report.evidence_diff}
    assert ("interference", "passed") in diff_map
    assert diff_map[("interference", "passed")].recorded is True

    # Recorded manifest inside extract dir remains untouched
    extracted_manifest = json.loads((ext / "device-manifest.json").read_text(encoding="utf-8"))
    assert extracted_manifest["package_sha256"] == res1["package_sha256"]

    res2 = export_device_package(imported, pkg2)
    assert res2["package_sha256"] == res1["package_sha256"]


# ---------------------------------------------------------------------------
# 3. Synthetic Sample Round-Trip & Morphology Neutrality
# ---------------------------------------------------------------------------


def test_roundtrip_synthetic_sample_with_custom_spdx(tmp_path: Path) -> None:
    assembly = build_sample("linear-axis")
    pkg1 = tmp_path / "linear1.fdev.zip"
    pkg2 = tmp_path / "linear2.fdev.zip"
    ext = tmp_path / "linear_ext"

    res1 = export_device_package(
        assembly,
        pkg1,
        title="Linear Axis Reference",
        version="1.2.0",
        author={"name": "Test Engineer", "organization": "Open Bench"},
        licenses={
            "hardware": "CERN-OHL-S-2.0",
            "software": "Apache-2.0",
            "documentation": "CC-BY-SA-4.0",
        },
        tags=["linear-axis", "cnc"],
        extra_files={
            "geometry/step/axis.step": b"ISO-10303-21;\nEND-ISO-10303-21;\n",
            "firmware/config/axis.param": b"# Target Board: TestMCU-F4\n# Firmware: Grbl 1.1\nSTEP_MM,80\n",
        },
    )
    assert res1["ok"] is True
    assert res1["licenses"] == {
        "hardware": "CERN-OHL-S-2.0",
        "software": "Apache-2.0",
        "documentation": "CC-BY-SA-4.0",
    }

    val = validate_device_package(pkg1)
    assert val["ok"] is True, val["faults"]

    imp = import_device_package(pkg1, extract_dir=ext, run_checks=True)
    assert imp.report.ok is True
    assert imp.report.recomputed_checks["bom_completeness"]["complete"] is True

    res2 = export_device_package(imp, pkg2)
    assert res2["package_sha256"] == res1["package_sha256"]


def test_device_package_modules_forbid_morphology_branding() -> None:
    for rel in (
        "src/physical_agent/hardware/device_package.py",
        "src/physical_agent/hardware/device_package_page.py",
    ):
        text = Path(rel).read_text(encoding="utf-8").lower()
        assert "humanoid" not in text
        assert "biped" not in text
        assert "dextra" not in text


# ---------------------------------------------------------------------------
# 4. Tamper Detection & Typed Faults
# ---------------------------------------------------------------------------


def test_tampered_file_and_manifest_fail_validation(tmp_path: Path) -> None:
    assembly = build_sample("chair")
    good_zip = tmp_path / "good.fdev.zip"
    export_device_package(assembly, good_zip)

    # 4a. Modify member bytes inside zip without updating manifest -> hash_mismatch
    tampered_file_zip = tmp_path / "tampered_file.fdev.zip"
    _rewrite_zip_bytes(
        good_zip,
        tampered_file_zip,
        replacements={"shop-package/README.md": b"tampered readme bytes\n"},
    )
    val1 = validate_device_package(tampered_file_zip)
    assert val1["ok"] is False
    assert any(f["code"] == "hash_mismatch" and f["path"] == "shop-package/README.md" for f in val1["faults"])

    # Import must refuse tampered package cleanly
    imp_bad = import_device_package(tampered_file_zip)
    assert imp_bad.report.ok is False
    assert imp_bad.assembly is None
    assert any(f.code == "hash_mismatch" for f in imp_bad.report.faults)

    # 4b. Modify manifest title without updating package_sha256 -> package_digest_mismatch
    with zipfile.ZipFile(good_zip, "r") as zin:
        manifest_raw = json.loads(zin.read("device-manifest.json").decode("utf-8"))
    manifest_raw["title"] = "Tampered Title"
    tampered_manifest_zip = tmp_path / "tampered_manifest.fdev.zip"
    _rewrite_zip_bytes(
        good_zip,
        tampered_manifest_zip,
        replacements={"device-manifest.json": (json.dumps(manifest_raw, indent=2) + "\n").encode("utf-8")},
    )
    val2 = validate_device_package(tampered_manifest_zip)
    assert val2["ok"] is False
    assert any(f["code"] == "package_digest_mismatch" for f in val2["faults"])

    # 4c. Inject unlisted member -> unlisted_archive_file
    unlisted_zip = tmp_path / "unlisted.fdev.zip"
    _rewrite_zip_bytes(good_zip, unlisted_zip, extras={"rogue.txt": b"unexpected"})
    val3 = validate_device_package(unlisted_zip)
    assert val3["ok"] is False
    assert any(f["code"] == "unlisted_archive_file" and f["path"] == "rogue.txt" for f in val3["faults"])

    # 4d. Path traversal entry -> unsafe_archive_path
    traversal_zip = tmp_path / "traversal.fdev.zip"
    _rewrite_zip_bytes(good_zip, traversal_zip, extras={"../escape.txt": b"bad"})
    val4 = validate_device_package(traversal_zip)
    assert val4["ok"] is False
    assert any(f["code"] == "unsafe_archive_path" for f in val4["faults"])

    # 4e. Invalid SPDX license expression -> invalid_spdx_license
    with zipfile.ZipFile(good_zip, "r") as zin:
        bad_spdx_raw = json.loads(zin.read("device-manifest.json").decode("utf-8"))
    bad_spdx_raw["provenance"]["licenses"]["hardware"] = "invalid license with spaces"
    bad_spdx_zip = tmp_path / "bad_spdx.fdev.zip"
    _rewrite_zip_bytes(
        good_zip,
        bad_spdx_zip,
        replacements={"device-manifest.json": (json.dumps(bad_spdx_raw, indent=2) + "\n").encode("utf-8")},
    )
    val5 = validate_device_package(bad_spdx_zip)
    assert val5["ok"] is False
    assert any(f["code"] == "invalid_spdx_license" for f in val5["faults"])


# ---------------------------------------------------------------------------
# 5. Evidence Non-Upgrade & Non-Overwrite Invariants
# ---------------------------------------------------------------------------


def test_evidence_cannot_be_upgraded_on_import(tmp_path: Path) -> None:
    assembly = build_sample("chair")
    pkg = tmp_path / "chair.fdev.zip"
    export_device_package(assembly, pkg)

    # Attempt upgrading `bom_completeness` (computed -> measured)
    res_up1 = import_device_package(
        pkg,
        run_checks=False,
        evidence_overrides=[{"id": "bom_completeness", "evidence_class": "measured"}],
    )
    assert res_up1.report.ok is False
    assert any(f.code == "evidence_upgrade_forbidden" for f in res_up1.report.faults)

    # Attempt upgrading `physical_validation` (missing/False -> physical_validation/True)
    res_up2 = import_device_package(
        pkg,
        run_checks=False,
        evidence_overrides={"physical_validation": True},
    )
    assert res_up2.report.ok is False
    assert any(f.code == "evidence_upgrade_forbidden" for f in res_up2.report.faults)

    # Forged manifest claiming physical_validation=True or hashless measured claim fails validate
    with zipfile.ZipFile(pkg, "r") as zin:
        forged_raw = json.loads(zin.read("device-manifest.json").decode("utf-8"))
    forged_raw["evidence"]["physical_validation"] = True
    forged_raw["evidence"]["claims"].append(
        {
            "id": "forged_measure",
            "subject": "chair",
            "claim": "forged",
            "value": 1.0,
            "unit": "mm",
            "status": "pass",
            "evidence_class": "measured",
            "source_file": None,
            "source_sha256": None,
            "note": "",
        }
    )
    from physical_agent.hardware.device_package import DevicePackageManifest

    re_manifest = DevicePackageManifest.model_validate(forged_raw).finalized()
    forged_zip = tmp_path / "forged_pv.fdev.zip"
    _rewrite_zip_bytes(
        pkg,
        forged_zip,
        replacements={
            "device-manifest.json": (
                json.dumps(re_manifest.to_payload(include_digest=True), sort_keys=True, indent=2) + "\n"
            ).encode("utf-8")
        },
    )
    val_forged = validate_device_package(forged_zip)
    assert val_forged["ok"] is False
    fault_codes = {f["code"] for f in val_forged["faults"]}
    assert "physical_validation_unbacked" in fault_codes
    assert "unsupported_evidence_claim" in fault_codes


def test_import_reports_differing_recorded_evidence_without_overwriting(tmp_path: Path) -> None:
    assembly = build_sample("chair")
    stale_cad_report = json.dumps(
        {
            "checks": {
                "static_fit_passed": False,
                "static_fit_checked_pairs": 1,
            },
            "physical_validation": False,
        },
        indent=2,
        sort_keys=True,
    ).encode("utf-8")
    pkg = tmp_path / "stale_report.fdev.zip"
    export_device_package(
        assembly,
        pkg,
        extra_files={"evidence/reports/cad-report.json": stale_cad_report},
    )

    ext = tmp_path / "stale_ext"
    imported = import_device_package(pkg, extract_dir=ext, run_checks=True)
    assert imported.report.ok is True
    diffs = {(d.check_id, d.field): d for d in imported.report.evidence_diff}
    assert diffs[("interference", "passed")].status == "differ"
    assert diffs[("interference", "passed")].recorded is False
    assert diffs[("interference", "passed")].recomputed is True
    # Recorded cad-report.json on disk is NOT overwritten
    assert (ext / "evidence" / "reports" / "cad-report.json").read_bytes() == stale_cad_report


# ---------------------------------------------------------------------------
# 6. Missing Sections Validate Cleanly
# ---------------------------------------------------------------------------


def test_minimal_package_with_missing_sections_validates_cleanly(tmp_path: Path) -> None:
    minimal = Assembly(id="bare_block", name="Bare Block", free_standing=True)
    minimal.add(
        "plate",
        build("panel", width_m=0.1, depth_m=0.1, thickness_m=0.01, material="6061-T6 aluminium"),
        world_transform=Transform(position_m=(0.0, 0.0, 0.005)),
    )
    pkg = tmp_path / "minimal.fdev.zip"
    res = export_device_package(minimal, pkg)
    assert res["ok"] is True
    assert res["sections"]["geometry"] == "missing"
    assert res["sections"]["electronics"] == "missing"
    assert res["sections"]["harness"] == "missing"
    assert res["sections"]["firmware"] == "missing"
    assert res["sections"]["requirements"] == "missing"

    val = validate_device_package(pkg)
    assert val["ok"] is True
    assert val["faults"] == []
    assert any(w["code"] == "missing_sections_declared" for w in val["warnings"])


# ---------------------------------------------------------------------------
# 7. Fork Lineage & Preserved Evidence
# ---------------------------------------------------------------------------


def test_fork_preserves_parent_digest_and_evidence_history(tmp_path: Path) -> None:
    assembly = build_sample("chair")
    parent_zip = tmp_path / "parent.fdev.zip"
    parent = export_device_package(
        assembly,
        parent_zip,
        package_id="chair_orig",
        author={"name": "Alice"},
        licenses={
            "hardware": "CERN-OHL-P-2.0",
            "software": "Apache-2.0",
            "documentation": "CC-BY-4.0",
        },
    )

    fork_zip = tmp_path / "fork.fdev.zip"
    forked = fork_device_package(
        parent_zip,
        fork_zip,
        new_package_id="chair_mod",
        version="0.2.0",
        author={"name": "Bob"},
        note="Widened seat rails",
    )
    assert forked["ok"] is True
    assert forked["parent_package_sha256"] == parent["package_sha256"]
    assert forked["package_sha256"] != parent["package_sha256"]
    assert forked["fork_lineage_depth"] == 1
    assert forked["physical_validation"] is False

    val = validate_device_package(fork_zip)
    assert val["ok"] is True, val["faults"]

    contents = read_device_package_contents(fork_zip)
    m = contents["manifest"]
    assert m.provenance.parent_package_sha256 == parent["package_sha256"]
    assert len(m.provenance.fork_lineage) == 1
    anc = m.provenance.fork_lineage[0]
    assert anc.package_id == "chair_orig"
    assert anc.evidence_snapshot["physical_validation"] is False
    okh = yaml.safe_load(contents["text_previews"]["okh.yaml"])
    assert okh["derivative-of"]["package-sha256"] == parent["package_sha256"]


# ---------------------------------------------------------------------------
# 8. CLI Commands
# ---------------------------------------------------------------------------


def test_cli_device_package_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    doc_path = Path("designs/library_linear_axis.json")
    source_arg: Path | str
    if doc_path.is_file():
        source_arg = doc_path
    else:
        asm = build_sample("chair")
        json_src = tmp_path / "chair_asm.json"
        json_src.write_text(json.dumps(asm.model_dump(mode="json")), encoding="utf-8")
        source_arg = json_src

    pkg = tmp_path / "cli_pkg.fdev.zip"
    fork_pkg = tmp_path / "cli_fork.fdev.zip"
    extract_dir = tmp_path / "cli_ext"

    rc1 = run_cli(["device-package", "export", str(source_arg), "--output", str(pkg), "--package-id", "cli_test"])
    assert rc1 == 0
    out1 = json.loads(capsys.readouterr().out)
    assert out1["status"] == "pass"

    rc2 = run_cli(["device-package", "validate", str(pkg)])
    assert rc2 == 0
    out2 = json.loads(capsys.readouterr().out)
    assert out2["ok"] is True

    rc3 = run_cli(["device-package", "import", str(pkg), "--extract-dir", str(extract_dir)])
    assert rc3 == 0
    out3 = json.loads(capsys.readouterr().out)
    assert out3["ok"] is True

    rc4 = run_cli(
        [
            "device-package",
            "fork",
            str(pkg),
            "--output",
            str(fork_pkg),
            "--package-id",
            "cli_fork",
            "--note",
            "CLI fork test",
        ]
    )
    assert rc4 == 0
    out4 = json.loads(capsys.readouterr().out)
    assert out4["parent_package_sha256"] == out1["package_sha256"]

    # Tampered package via CLI validate exits with code 2
    bad_pkg = tmp_path / "cli_bad.fdev.zip"
    _rewrite_zip_bytes(pkg, bad_pkg, extras={"tamper.txt": b"x"})
    rc_bad = run_cli(["device-package", "validate", str(bad_pkg)])
    assert rc_bad == 2
    out_bad = json.loads(capsys.readouterr().out)
    assert out_bad["ok"] is False


# ---------------------------------------------------------------------------
# 9. MCP Tools
# ---------------------------------------------------------------------------


def test_mcp_device_package_tools(tmp_path: Path) -> None:
    from physical_agent.hardware.design_session import DesignSessionRegistry
    from physical_agent.mcp_server import build_server

    registry = DesignSessionRegistry(workspace=tmp_path)
    server = build_server(design_registry=registry, workspace=str(tmp_path))

    tools = server._tool_manager._tools  # FastMCP tool registry
    for name in (
        "export_device_package",
        "validate_device_package",
        "import_device_package",
        "fork_device_package",
    ):
        assert name in tools

    opened = json.loads(tools["open_design_session"].fn(sample="chair"))
    sid = opened["session_id"]

    exported = json.loads(
        tools["export_device_package"].fn(
            session_id=sid,
            path="artifacts/device-packages/mcp_chair.fdev.zip",
            package_id="mcp_chair",
            author_name="MCP Test",
            license_hardware="CERN-OHL-S-2.0",
        )
    )
    assert exported["ok"] is True
    assert exported["physical_validation"] is False

    validated = json.loads(tools["validate_device_package"].fn(package_path=exported["archive_path"]))
    assert validated["ok"] is True

    sid2 = json.loads(tools["open_design_session"].fn())["session_id"]
    imported = json.loads(
        tools["import_device_package"].fn(
            package_path=exported["archive_path"],
            session_id=sid2,
            run_checks=True,
        )
    )
    assert imported["ok"] is True
    assert imported["loaded_into_session_id"] == sid2

    forked = json.loads(
        tools["fork_device_package"].fn(
            source_path=exported["archive_path"],
            output_path="artifacts/device-packages/mcp_chair_fork.fdev.zip",
            new_package_id="mcp_chair_fork",
        )
    )
    assert forked["ok"] is True
    assert forked["parent_package_sha256"] == exported["package_sha256"]


# ---------------------------------------------------------------------------
# 10. Studio UI, Publish, Package View Page, Fork & Import-from-File
# ---------------------------------------------------------------------------


def test_studio_publish_package_page_and_import(tmp_path: Path) -> None:
    from physical_agent.hardware.app import run_studio

    info = run_studio(tmp_path, port=0, open_browser=False, block=False, sample="chair")
    try:
        base_url = info["url"].rstrip("/")
        cj = http.cookiejar.CookieJar()
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

        # 1. Studio editor page advertises Publish & Import device package controls
        html_home = opener.open(f"{base_url}/studio", timeout=5).read().decode("utf-8")
        assert "Publish device package" in html_home
        assert "Import device package" in html_home
        assert "publishPackageModal" in html_home

        # 2. Publish current assembly locally via POST /api/device-package/export
        pub_req = urllib.request.Request(
            f"{base_url}/api/device-package/export",
            data=json.dumps(
                {
                    "package_id": "studio_chair",
                    "title": "Studio Test Chair",
                    "author_name": "Studio User",
                    "license_hardware": "CERN-OHL-S-2.0",
                    "license_software": "Apache-2.0",
                    "license_documentation": "CC-BY-SA-4.0",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        pub_res = json.loads(opener.open(pub_req, timeout=10).read().decode("utf-8"))
        assert pub_res["ok"] is True
        assert pub_res["visibility"] == "private"

        # 3. Package View page renders 3D canvas, BOM, harness, plain evidence, SPDX licenses
        pkg_html = opener.open(f"{base_url}{pub_res['page_url']}", timeout=5).read().decode("utf-8")
        assert '<canvas id="pkgView3d">' in pkg_html
        assert "Bill of Materials &mdash; ORDER vs FABRICATE / PRINT" in pkg_html
        assert "Wiring Harness" in pkg_html
        assert "Evidence Status (In Plain Words)" in pkg_html
        assert "CERN-OHL-S-2.0" in pkg_html

        # 4. Scene & download endpoints return valid payloads
        scene_json = json.loads(
            opener.open(f"{base_url}/api/device-package/scene?id=studio_chair", timeout=5).read().decode("utf-8")
        )
        assert scene_json["objects"]

        downloaded_bytes = opener.open(f"{base_url}{pub_res['download_url']}", timeout=5).read()
        good_fdev = tmp_path / "downloaded.fdev.zip"
        good_fdev.write_bytes(downloaded_bytes)
        assert validate_device_package(good_fdev)["ok"] is True

        # 5. Fork locally via Studio API
        fork_req = urllib.request.Request(
            f"{base_url}/api/device-package/fork",
            data=json.dumps(
                {
                    "source_package_id": "studio_chair",
                    "new_package_id": "studio_chair_fork",
                    "author_name": "Forker",
                    "note": "Studio fork test",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        fork_res = json.loads(opener.open(fork_req, timeout=10).read().decode("utf-8"))
        assert fork_res["parent_package_sha256"] == pub_res["package_sha256"]

        # 6. Import-from-file via Studio POST /api/device-package/import (valid)
        b64_good = base64.b64encode(downloaded_bytes).decode("ascii")
        imp_req = urllib.request.Request(
            f"{base_url}/api/device-package/import",
            data=json.dumps(
                {
                    "filename": "studio_chair.fdev.zip",
                    "data_url": f"data:application/zip;base64,{b64_good}",
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        imp_res = json.loads(opener.open(imp_req, timeout=10).read().decode("utf-8"))
        assert imp_res["ok"] is True
        assert imp_res["physical_validation"] is False
        assert imp_res["instance_count"] > 0

        # Imported package page shows recomputed-vs-recorded diff section
        imp_html = opener.open(f"{base_url}{imp_res['page_url']}", timeout=5).read().decode("utf-8")
        assert "Recomputed on Import vs Recorded Package Evidence" in imp_html

        # 7. Import tampered package returns 400 with typed hash_mismatch fault
        tampered_zip = tmp_path / "studio_tampered.fdev.zip"
        _rewrite_zip_bytes(
            good_fdev,
            tampered_zip,
            replacements={"shop-package/README.md": b"tampered\n"},
        )
        b64_bad = base64.b64encode(tampered_zip.read_bytes()).decode("ascii")
        bad_req = urllib.request.Request(
            f"{base_url}/api/device-package/import",
            data=json.dumps(
                {
                    "filename": "tampered.fdev.zip",
                    "content_base64": b64_bad,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(bad_req, timeout=10)
        assert exc_info.value.code == 400
        err_payload = json.loads(exc_info.value.read().decode("utf-8"))
        assert err_payload["ok"] is False
        assert any(f["code"] == "hash_mismatch" for f in err_payload["faults"])
    finally:
        info["server"].shutdown()
        info["server"].server_close()


def test_shared_library_merges_and_resolves_without_leaking_sessions(tmp_path):
    import json as _json

    from physical_agent.hardware.device_package_page import (
        merged_package_index,
        package_store_dir,
        resolve_package_any,
    )

    root, session_a, session_b = tmp_path / "root", tmp_path / "a", tmp_path / "b"

    def put(ws, pid):
        store = package_store_dir(ws)
        (store / f"{pid}.fdev.zip").write_bytes(b"PK")
        idx = store / "index.json"
        data = _json.loads(idx.read_text()) if idx.exists() else {"packages": []}
        data["packages"].append({"package_id": pid, "archive_relpath": f"{pid}.fdev.zip"})
        idx.write_text(_json.dumps(data))

    put(root, "shared_drone")
    put(session_a, "private_a")
    merged = merged_package_index(session_a, root)
    assert [(p["package_id"], p["scope"]) for p in merged["packages"]] == [("private_a", "session"), ("shared_drone", "shared")]
    # another session sees the shared library but not session A's upload
    assert [p["package_id"] for p in merged_package_index(session_b, root)["packages"]] == ["shared_drone"]
    path, entry, _ = resolve_package_any(session_b, root, "shared_drone")
    assert path is not None and entry["package_id"] == "shared_drone"
    assert resolve_package_any(session_b, root, "private_a")[0] is None
