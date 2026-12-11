"""Local workspace store and Studio Package Page for `.fdev.zip` (v0.1).

Private by default, zero external network calls, and zero public gallery
hosting yet — while shaping `index.json` so a remote gallery/registry layer
can be added cleanly later without changing the data model.
"""

from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from .device_package import (
    GALLERY_SCHEMA_VERSION,
    SCHEMA_ID,
    DevicePackageManifest,
    plain_english_evidence_summary,
    read_device_package_contents,
)

from .doc_render import markdown_to_html

INDEX_SCHEMA_ID = "franklin.device_package_index.v0.1"


def _safe_id(value: str, fallback: str = "device_package") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip()).strip("._")
    return cleaned or fallback


def package_store_dir(workspace: Path) -> Path:
    root = Path(workspace) / "artifacts" / "device-packages"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _index_path(workspace: Path) -> Path:
    return package_store_dir(workspace) / "index.json"


def _import_report_path(workspace: Path, package_id: str) -> Path:
    reports_dir = package_store_dir(workspace) / "import_reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir / f"{_safe_id(package_id)}.json"


def load_package_index(workspace: Path) -> dict[str, Any]:
    path = _index_path(workspace)
    if path.is_file():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("packages"), list):
                return payload
        except (OSError, json.JSONDecodeError):
            pass
    return {
        "schema": INDEX_SCHEMA_ID,
        "gallery_schema_version": GALLERY_SCHEMA_VERSION,
        "visibility": "private",
        "registry_uri": None,
        "packages": [],
    }


def save_package_index(workspace: Path, index: dict[str, Any]) -> None:
    path = _index_path(workspace)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(index, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def record_package_in_index(
    workspace: Path,
    *,
    manifest: DevicePackageManifest,
    archive_path: Path,
    origin: str = "published",
    import_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Upsert a package summary in the local gallery-ready index (private only)."""

    store = package_store_dir(workspace).resolve()
    try:
        rel_archive = archive_path.resolve().relative_to(store).as_posix()
    except ValueError:
        rel_archive = archive_path.name

    ev_plain = plain_english_evidence_summary(manifest, import_report=import_report)
    entry = {
        "package_id": manifest.package_id,
        "title": manifest.title,
        "description": manifest.description,
        "version": manifest.version,
        "assembly_id": manifest.assembly_id,
        "package_sha256": manifest.package_sha256,
        "parent_package_sha256": manifest.provenance.parent_package_sha256,
        "visibility": manifest.distribution.visibility,
        "registry_uri": manifest.distribution.registry_uri,
        "gallery_schema_version": manifest.distribution.gallery_schema_version,
        "tags": list(manifest.distribution.tags),
        "author": manifest.provenance.author.model_dump(mode="json"),
        "licenses": manifest.provenance.licenses.model_dump(mode="json"),
        "sections": {k: v.status for k, v in manifest.sections.items()},
        "bom_counts": {
            "order": manifest.bom.order_count,
            "fabricate_print": manifest.bom.fabricate_print_count,
            "missing": manifest.bom.missing_count,
        },
        "evidence_summary": {
            "headline": ev_plain["headline"],
            "build_ready": manifest.evidence.build_ready,
            "fab_ready": manifest.evidence.fab_ready,
            "physical_validation": manifest.evidence.physical_validation,
        },
        "archive_relpath": rel_archive,
        "archive_bytes": archive_path.stat().st_size if archive_path.is_file() else 0,
        "origin": origin,
    }

    if import_report is not None:
        _import_report_path(workspace, manifest.package_id).write_text(
            json.dumps(import_report, indent=2, sort_keys=True, default=str) + "\n",
            encoding="utf-8",
        )

    index = load_package_index(workspace)
    remaining = [
        item
        for item in index.get("packages") or []
        if isinstance(item, dict) and item.get("package_id") != manifest.package_id
    ]
    index["packages"] = [entry, *remaining]
    save_package_index(workspace, index)
    return entry


def load_saved_import_report(workspace: Path, package_id: str) -> dict[str, Any] | None:
    path = _import_report_path(workspace, package_id)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def resolve_local_package(
    workspace: Path,
    package_id: str | None = None,
) -> tuple[Path | None, dict[str, Any] | None, dict[str, Any] | None]:
    """Return `(archive_path, index_entry, import_report)` from the local workspace."""

    index = load_package_index(workspace)
    store = package_store_dir(workspace).resolve()
    entries = [item for item in (index.get("packages") or []) if isinstance(item, dict)]
    chosen: dict[str, Any] | None = None
    if package_id:
        for item in entries:
            if item.get("package_id") == package_id:
                chosen = item
                break
    elif entries:
        chosen = entries[0]

    if chosen is None:
        return None, None, None

    rel = str(chosen.get("archive_relpath") or "")
    cand = (store / rel).resolve()
    if not cand.is_relative_to(store) or not cand.is_file():
        return None, chosen, None
    return cand, chosen, load_saved_import_report(workspace, str(chosen.get("package_id") or ""))



def merged_package_index(session_workspace: Path, shared_workspace: Path | None) -> dict[str, Any]:
    """Session packages plus the read-only shared library at the Studio root.

    Each browser session keeps its own private gallery. The shared library is the Studio root's
    ``artifacts/device-packages`` store: only someone with filesystem access to the server (the
    local owner, or the operator of a hosted deploy) can add to it, so listing it never exposes one
    visitor's uploads to another. Session entries win on a package_id clash.
    """

    index = load_package_index(session_workspace)
    own = [dict(item, scope="session") for item in (index.get("packages") or []) if isinstance(item, dict)]
    seen = {item.get("package_id") for item in own}
    shared: list[dict[str, Any]] = []
    if shared_workspace is not None and Path(shared_workspace).resolve() != Path(session_workspace).resolve():
        for item in load_package_index(shared_workspace).get("packages") or []:
            if isinstance(item, dict) and item.get("package_id") not in seen:
                shared.append(dict(item, scope="shared"))
    return {**index, "packages": own + shared}


def resolve_package_any(
    session_workspace: Path,
    shared_workspace: Path | None,
    package_id: str | None = None,
) -> tuple[Path | None, dict[str, Any] | None, dict[str, Any] | None]:
    """`resolve_local_package` in the session first, then in the shared library."""

    found = resolve_local_package(session_workspace, package_id)
    if found[0] is not None or shared_workspace is None:
        return found
    shared = resolve_local_package(shared_workspace, package_id)
    return shared if shared[0] is not None else found

# ---------------------------------------------------------------------------
# HTML Rendering
# ---------------------------------------------------------------------------


_PAGE_CSS = """
:root {
  --bg: #0d1218;
  --panel: #141c24;
  --panel-2: #19232d;
  --line: #273443;
  --text: #e6edf4;
  --dim: #9db0c3;
  --mute: #74879a;
  --accent: #52a8ff;
  --ok: #5fd39a;
  --warn: #e0af4b;
  --bad: #ef7a6a;
  --font: Inter, system-ui, -apple-system, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, monospace;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--text);
  font-family: var(--font); line-height: 1.5; font-size: 14px;
}
header.pkg-top {
  position: sticky; top: 0; z-index: 10;
  background: rgba(13, 18, 24, 0.94); backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--line);
  padding: .75rem 1.25rem;
  display: flex; flex-wrap: wrap; align-items: center; gap: .75rem 1.2rem;
}
.pkg-top h1 { margin: 0; font-size: 1.08rem; font-weight: 650; }
.pkg-top a.back {
  color: var(--accent); text-decoration: none; font-size: .85rem; font-weight: 600;
}
.pkg-top .spacer { flex: 1; }
main.pkg-main {
  max-width: 1180px; margin: 0 auto; padding: 1.25rem;
  display: grid; grid-template-columns: minmax(0, 1fr); gap: 1rem;
}
.card {
  background: var(--panel); border: 1px solid var(--line);
  border-radius: 10px; padding: 1rem 1.15rem;
}
.card h2 {
  margin: 0 0 .65rem; font-size: .9rem; text-transform: uppercase;
  letter-spacing: .07em; color: var(--dim);
}
.grid-2 {
  display: grid; grid-template-columns: minmax(0, 1.35fr) minmax(0, 1fr); gap: 1rem;
}
@media (max-width: 900px) { .grid-2 { grid-template-columns: minmax(0, 1fr); } }
.pill {
  display: inline-block; font-size: .72rem; padding: .16rem .55rem;
  border-radius: 999px; font-weight: 650; letter-spacing: .03em;
  border: 1px solid transparent;
}
.pill-present, .pill-pass { background: rgba(18, 53, 39, .9); color: var(--ok); border-color: rgba(95, 211, 154, .25); }
.pill-partial, .pill-warn { background: rgba(58, 46, 20, .9); color: var(--warn); border-color: rgba(224, 175, 75, .25); }
.pill-missing, .pill-fail { background: rgba(58, 28, 28, .9); color: var(--bad); border-color: rgba(239, 122, 106, .25); }
.pill-priv { background: rgba(28, 39, 53, .95); color: var(--accent); border-color: rgba(82, 168, 255, .3); }
.badges { display: flex; flex-wrap: wrap; gap: .4rem; align-items: center; }
code, pre { font-family: var(--mono); }
.checksum { overflow-wrap: anywhere; }
code {
  background: rgba(10, 14, 19, .85); padding: .08rem .35rem;
  border-radius: 4px; font-size: .84em;
}
pre {
  background: #0a0f14; border: 1px solid var(--line); border-radius: 8px;
  padding: .75rem; overflow-x: auto; font-size: .78rem; margin: .5rem 0 0;
  max-height: 360px;
}
table { width: 100%; border-collapse: collapse; margin-top: .4rem; font-size: .84rem; }
th {
  text-align: left; font-size: .72rem; text-transform: uppercase; letter-spacing: .07em;
  color: var(--mute); border-bottom: 1px solid var(--line); padding: .42rem .5rem .42rem 0;
}
td {
  border-bottom: 1px solid rgba(39, 52, 67, .55); padding: .45rem .5rem .45rem 0;
  vertical-align: top;
}
.btn {
  display: inline-block; font: inherit; font-size: .82rem; font-weight: 600;
  padding: .42rem .8rem; border-radius: 7px; border: 1px solid var(--line);
  background: var(--panel-2); color: var(--text); text-decoration: none; cursor: pointer;
}
.btn:hover { border-color: var(--accent); }
.btn-primary { background: #1d4e7c; border-color: #2c6ca8; color: #fff; }
.btn-primary:hover { background: #255e94; }
.stage-wrap {
  position: relative; height: 380px; border-radius: 8px; overflow: hidden;
  border: 1px solid var(--line); background: #0a0f14;
}
#pkgView3d { width: 100%; height: 100%; display: block; touch-action: none; }
.stage-controls {
  position: absolute; left: .7rem; bottom: .7rem; display: flex; gap: .35rem;
}
.stage-hint {
  position: absolute; right: .75rem; bottom: .75rem; font-size: .74rem; color: var(--mute);
}
.muted { color: var(--dim); font-size: .86rem; }
.form-row { display: flex; flex-wrap: wrap; gap: .6rem; align-items: end; margin-top: .5rem; }
.form-row label { display: block; font-size: .74rem; color: var(--dim); margin-bottom: .2rem; }
.form-row input {
  background: #0a0f14; color: var(--text); border: 1px solid var(--line);
  border-radius: 6px; padding: .4rem .55rem; font: inherit; font-size: .83rem;
}
"""


def _pill(status: str, label: str | None = None) -> str:
    txt = html.escape(label if label is not None else status)
    cls = {
        "present": "pill-present",
        "pass": "pill-pass",
        "match": "pill-pass",
        "partial": "pill-partial",
        "unevaluated": "pill-partial",
        "missing_recorded": "pill-partial",
        "missing": "pill-missing",
        "fail": "pill-fail",
        "differ": "pill-fail",
    }.get(status, "pill-priv")
    return f"<span class='pill {cls}'>{txt}</span>"


def render_package_index_page(local_packages: list[dict[str, Any]]) -> bytes:
    """Render `/package` when no specific package exists yet or to pick among workspace packages."""

    if local_packages:
        rows = "".join(
            "<tr>"
            f"<td><a href='/package?id={html.escape(str(item['package_id']))}' style='color:var(--accent)'>"
            f"{html.escape(str(item.get('title') or item['package_id']))}</a>"
            f"<br><code>{html.escape(str(item['package_id']))}</code> v{html.escape(str(item.get('version', '0.1.0')))}</td>"
            f"<td><code>{html.escape(str(item.get('package_sha256', ''))[:16])}...</code></td>"
            f"<td>{_pill('fail' if not item.get('evidence_summary', {}).get('physical_validation') else 'pass', 'physical_validation: ' + str(item.get('evidence_summary', {}).get('physical_validation', False)))}</td>"
            f"<td>{html.escape(str(item.get('licenses', {}).get('hardware', 'private')))}</td>"
            f"<td><a class='btn' href='/api/device-package/download?id={html.escape(str(item['package_id']))}'>Download .fdev.zip</a></td>"
            "</tr>"
            for item in local_packages
        )
        list_html = (
            "<table><thead><tr><th>Device</th><th>Digest</th><th>Evidence</th><th>HW License</th><th></th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
        )
    else:
        list_html = (
            "<p class='muted'>No device packages have been published or imported in this local Studio session yet. "
            "Use <strong>Publish</strong> in Franklin Studio or import a <code>.fdev.zip</code> below.</p>"
        )

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Franklin Device Packages (Private Local Workspace)</title>
<style>{_PAGE_CSS}</style>
</head>
<body>
<header class="pkg-top">
  <a class="back" href="/studio">&larr; Studio</a>
  <h1>Local Device Packages</h1>
  <span class="pill pill-priv">Private workspace &middot; No remote gallery</span>
  <div class="spacer"></div>
  <label class="btn btn-primary" style="cursor:pointer;">
    Import .fdev.zip
    <input id="pkgImportInput" type="file" accept=".fdev.zip,.zip" hidden>
  </label>
</header>
<main class="pkg-main">
  <section class="card">
    <h2>Packages in Workspace</h2>
    {list_html}
    <p id="pkgImportMsg" class="muted" style="margin-top:.75rem;"></p>
  </section>
</main>
<script>
document.getElementById("pkgImportInput").addEventListener("change", async (e) => {{
  const file = e.target.files && e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const msg = document.getElementById("pkgImportMsg");
  msg.textContent = "Validating and importing " + file.name + "...";
  try {{
    const data_url = await new Promise((resolve, reject) => {{
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("failed to read package"));
      reader.readAsDataURL(file);
    }});
    const resp = await fetch("/api/device-package/import", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{filename: file.name, data_url}}),
    }});
    const out = await resp.json();
    if (!resp.ok || !out.ok) {{
      msg.textContent = "Rejected: " + (out.error || JSON.stringify(out.faults || []));
      return;
    }}
    window.location.href = out.page_url;
  }} catch (err) {{
    msg.textContent = "Import failed: " + err.message;
  }}
}});
</script>
</body>
</html>
"""
    return doc.encode("utf-8")


def render_assembly_guide(markdown: str) -> str:
    """Render a package's recorded work instructions without activating links."""
    if not markdown.strip():
        return ""
    if markdown.startswith("# "):
        _, _, markdown = markdown.partition("\n")
    instructions = markdown_to_html(markdown, page_toc=False, render_links=False)
    return (
        '<section class="card" id="assembly-guide"><h2>Assembly guide</h2>'
        '<p class="muted">Generated from the CAD assembly. Follow the recorded '
        'work sequence and confirm fit and bring-up on the physical build.</p>'
        '<details><summary>Show work instructions and bring-up checks</summary>'
        f"{instructions}</details></section>"
    )


def render_device_package_page(
    package_path: Path,
    *,
    import_report: dict[str, Any] | None = None,
    local_packages: list[dict[str, Any]] | None = None,
) -> bytes:
    """Render the Studio Package Page for a `.fdev.zip` file."""

    contents = read_device_package_contents(package_path)
    manifest: DevicePackageManifest | None = contents.get("manifest")
    if manifest is None:
        faults = (contents.get("validation") or {}).get("faults") or []
        return render_package_index_page(local_packages or [])

    plain = plain_english_evidence_summary(manifest, import_report=import_report)
    previews = contents.get("text_previews") or {}
    guide_bytes = contents["members"].get("manufacturing/traveler.md", b"")
    guide_html = render_assembly_guide(guide_bytes.decode("utf-8", errors="replace"))
    pkg_id_q = html.escape(manifest.package_id)

    # Licenses & provenance
    lic = manifest.provenance.licenses
    lic_badges = (
        f"<span class='pill pill-priv'>HW: {html.escape(lic.hardware)}</span> "
        f"<span class='pill pill-priv'>SW: {html.escape(lic.software)}</span> "
        f"<span class='pill pill-priv'>Docs: {html.escape(lic.documentation)}</span>"
    )
    parent_html = (
        f"<code>{html.escape(manifest.provenance.parent_package_sha256[:16])}...</code>"
        if manifest.provenance.parent_package_sha256
        else "<em>none (root package)</em>"
    )

    # Plain-English evidence section
    bullets_html = "".join(f"<li>{html.escape(b)}</li>" for b in plain["bullets"])
    claim_rows = "".join(
        "<tr>"
        f"<td><code>{html.escape(c['id'])}</code></td>"
        f"<td>{_pill(c['status'])}</td>"
        f"<td><code>{html.escape(c['evidence_class'])}</code><br><span class='muted'>{html.escape(c['plain_class'])}</span></td>"
        f"<td>{html.escape(c['claim'])}"
        + (f"<br><span class='muted'>{html.escape(c['note'])}</span>" if c["note"] else "")
        + "</td>"
        f"<td><code>{html.escape(c['source_file'])}</code></td>"
        "</tr>"
        for c in plain["claims"]
    )

    diff_block = ""
    if plain["evidence_diff"]:
        diff_rows = "".join(
            "<tr>"
            f"<td><code>{html.escape(str(d.get('check_id')))}</code>."
            f"<code>{html.escape(str(d.get('field')))}</code></td>"
            f"<td>{_pill(str(d.get('status')))}</td>"
            f"<td><code>{html.escape(json.dumps(d.get('recorded'), default=str))}</code></td>"
            f"<td><code>{html.escape(json.dumps(d.get('recomputed'), default=str))}</code></td>"
            f"<td class='muted'>{html.escape(str(d.get('detail') or ''))}</td>"
            "</tr>"
            for d in plain["evidence_diff"]
        )
        diff_block = (
            "<h3 style='margin-top:1rem;font-size:.86rem;'>Recomputed on Import vs Recorded Package Evidence</h3>"
            "<p class='muted'>Import never overwrites recorded evidence and never upgrades an evidence class.</p>"
            "<table><thead><tr><th>Check</th><th>Status</th><th>Recorded</th><th>Recomputed</th><th>Detail</th></tr></thead>"
            f"<tbody>{diff_rows}</tbody></table>"
        )

    # BOM split
    order_rows = "".join(
        "<tr>"
        f"<td>{int(line.get('quantity') or 0)}</td>"
        f"<td><code>{html.escape(str(line.get('part_id') or ''))}</code></td>"
        f"<td><code>{html.escape(str(line.get('order_as') or 'missing'))}</code></td>"
        f"<td class='muted'>{html.escape(str(line.get('role') or ''))}</td>"
        "</tr>"
        for line in manifest.bom.order_lines
    ) or "<tr><td colspan='4' class='muted'>No purchased lines.</td></tr>"

    fab_rows = "".join(
        "<tr>"
        f"<td>{int(line.get('quantity') or 0)}</td>"
        f"<td><code>{html.escape(str(line.get('part_id') or ''))}</code></td>"
        f"<td class='muted'>{html.escape(str(line.get('detail') or line.get('how') or 'fabricate / print'))}</td>"
        "</tr>"
        for line in manifest.bom.fabricate_print_lines
    ) or "<tr><td colspan='3' class='muted'>No fabricated/printed lines.</td></tr>"

    missing_bom_html = ""
    if manifest.bom.missing_lines:
        mrows = "".join(
            f"<tr><td>{int(l.get('quantity') or 0)}</td><td><code>{html.escape(str(l.get('part_id') or ''))}</code></td>"
            f"<td>{html.escape(str(l.get('detail') or 'missing designation/geometry'))}</td></tr>"
            for l in manifest.bom.missing_lines
        )
        missing_bom_html = (
            "<h3 style='margin-top:1rem;font-size:.86rem;color:var(--bad);'>Missing BOM Items</h3>"
            f"<table><thead><tr><th>Qty</th><th>Part</th><th>Reason</th></tr></thead><tbody>{mrows}</tbody></table>"
        )

    # Harness section
    harness_sec = manifest.sections["harness"]
    harness_html = f"<p>{_pill(harness_sec.status)} {html.escape(harness_sec.detail)}</p>"
    if "harness/harness.json" in previews:
        try:
            hdata = json.loads(previews["harness/harness.json"])
        except Exception:
            hdata = {}
        cuts = list(hdata.get("cut_list") or [])
        if cuts:
            cut_rows = "".join(
                "<tr>"
                f"<td><code>{html.escape(str(c.get('label') or ''))}</code></td>"
                f"<td>{html.escape(str(c.get('net') or ''))}</td>"
                f"<td><code>{html.escape(str(c.get('from_endpoint') or ''))}</code></td>"
                f"<td><code>{html.escape(str(c.get('to_endpoint') or ''))}</code></td>"
                f"<td>{float(c.get('cut_length_m') or 0) * 1000:.1f} mm</td>"
                f"<td>{html.escape(str(c.get('awg') if c.get('awg') is not None else 'missing'))}</td>"
                "</tr>"
                for c in cuts[:80]
            )
            harness_html += (
                "<table><thead><tr><th>Label</th><th>Net</th><th>From</th><th>To</th><th>Cut Length</th><th>AWG</th></tr></thead>"
                f"<tbody>{cut_rows}</tbody></table>"
            )
    if "harness/harness.wireviz.yaml" in previews:
        harness_html += (
            "<details style='margin-top:.6rem;'><summary style='cursor:pointer;color:var(--accent);'>"
            "WireViz YAML (harness/harness.wireviz.yaml)</summary>"
            f"<pre>{html.escape(previews['harness/harness.wireviz.yaml'])}</pre></details>"
        )

    # Sections matrix
    sec_rows = "".join(
        "<tr>"
        f"<td><code>{html.escape(sec_name)}</code></td>"
        f"<td>{_pill(rec.status)}</td>"
        f"<td>{html.escape(', '.join(rec.present_items) or 'none')}</td>"
        f"<td>{html.escape(', '.join(rec.missing_items) or 'none')}</td>"
        f"<td class='muted'>{html.escape(rec.detail)}</td>"
        "</tr>"
        for sec_name, rec in manifest.sections.items()
    )

    # Firmware + OKH previews
    fw_sec = manifest.sections["firmware"]
    fw_meta_html = (
        f"<p>{_pill(fw_sec.status)} Target board: <code>{html.escape(str(fw_meta_board := fw_sec.metadata.get('target_board', 'missing')))}</code> "
        f"&middot; Firmware: <code>{html.escape(str(fw_sec.metadata.get('firmware_family', 'missing')))}</code></p>"
    )
    param_previews = "".join(
        f"<details style='margin-top:.5rem;'><summary style='cursor:pointer;color:var(--accent);'>{html.escape(p)}</summary>"
        f"<pre>{html.escape(previews[p])}</pre></details>"
        for p in sorted(previews)
        if p.startswith("firmware/")
    )

    okh_text = previews.get("okh.yaml", "")
    unmapped_html = "".join(f"<li><code>{html.escape(u)}</code></li>" for u in manifest.okh_unmapped_fields)

    lineage_html = ""
    if manifest.provenance.fork_lineage:
        lrows = "".join(
            "<tr>"
            f"<td><code>{html.escape(anc.package_id)}</code> v{html.escape(anc.version)}</td>"
            f"<td><code>{html.escape(anc.package_sha256[:16])}...</code></td>"
            f"<td>{html.escape(anc.author.name)}</td>"
            f"<td>build_ready={anc.evidence_snapshot.get('build_ready')}, "
            f"fab_ready={anc.evidence_snapshot.get('fab_ready')}, "
            f"physical_validation={anc.evidence_snapshot.get('physical_validation')}</td>"
            f"<td class='muted'>{html.escape(anc.note)}</td>"
            "</tr>"
            for anc in manifest.provenance.fork_lineage
        )
        lineage_html = (
            "<h3 style='margin-top:.9rem;font-size:.86rem;'>Fork Lineage &amp; Preserved Evidence History</h3>"
            "<table><thead><tr><th>Ancestor</th><th>Digest</th><th>Author</th><th>Evidence Snapshot</th><th>Note</th></tr></thead>"
            f"<tbody>{lrows}</tbody></table>"
        )

    other_pkgs = [
        p for p in (local_packages or [])
        if isinstance(p, dict) and p.get("package_id") != manifest.package_id
    ]
    switcher = ""
    if other_pkgs:
        links = " &middot; ".join(
            f"<a href='/package?id={html.escape(str(p['package_id']))}' style='color:var(--accent)'>"
            f"{html.escape(str(p.get('title') or p['package_id']))}</a>"
            for p in other_pkgs[:8]
        )
        switcher = f"<span class='muted'>Other workspace packages: {links}</span>"

    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(manifest.title)} &mdash; Franklin Device Package</title>
<style>{_PAGE_CSS}</style>
</head>
<body>
<header class="pkg-top">
  <a class="back" href="/studio">&larr; Studio</a>
  <h1>{html.escape(manifest.title)}</h1>
  <span class="pill pill-priv">{html.escape(manifest.distribution.visibility)} &middot; {html.escape(SCHEMA_ID)}</span>
  {switcher}
  <div class="spacer"></div>
  <a class="btn btn-primary" href="/api/device-package/download?id={pkg_id_q}">Download .fdev.zip</a>
  <label class="btn" style="cursor:pointer;">
    Import .fdev.zip
    <input id="pkgImportInput" type="file" accept=".fdev.zip,.zip" hidden>
  </label>
</header>

<main class="pkg-main">
  <section class="card grid-2">
    <div>
      <h2>3D View</h2>
      <div class="stage-wrap">
        <canvas id="pkgView3d"></canvas>
        <div class="stage-controls">
          <button type="button" class="btn" id="pkgFit">Fit</button>
          <button type="button" class="btn" id="pkgExplode">Explode</button>
          <button type="button" class="btn" id="pkgSpin">Spin</button>
        </div>
        <span class="stage-hint" id="pkg3dHint">Loading geometry&hellip;</span>
      </div>
    </div>
    <div>
      <h2>Package Identity &amp; Provenance</h2>
      <p style="margin-top:0;">{html.escape(manifest.description or manifest.title)}</p>
      <div class="badges" style="margin-bottom:.75rem;">
        {lic_badges}
      </div>
      <table>
        <tbody>
          <tr><th>Package ID</th><td><code>{pkg_id_q}</code> (v{html.escape(manifest.version)})</td></tr>
          <tr><th>Package SHA-256</th><td><code class="checksum">{html.escape(manifest.package_sha256)}</code></td></tr>
          <tr><th>Author</th><td>{html.escape(manifest.provenance.author.name)}</td></tr>
          <tr><th>Parent Digest</th><td>{parent_html}</td></tr>
          <tr><th>Files</th><td>{len(manifest.files)} archive members</td></tr>
        </tbody>
      </table>
      {lineage_html}
    </div>
  </section>

  {guide_html}

  <section class="card" id="evidencePanel">
    <h2>Evidence Status (In Plain Words)</h2>
    <p style="font-size:.98rem;font-weight:600;margin-top:0;">{html.escape(plain['headline'])}</p>
    <div class="badges" style="margin-bottom:.6rem;">
      {_pill('pass' if manifest.evidence.build_ready else 'fail', 'build_ready: ' + str(manifest.evidence.build_ready))}
      {_pill('pass' if manifest.evidence.fab_ready else 'fail', 'fab_ready: ' + str(manifest.evidence.fab_ready))}
      {_pill('pass' if manifest.evidence.physical_validation else 'missing', 'physical_validation: ' + str(manifest.evidence.physical_validation))}
    </div>
    <ul style="margin:.4rem 0 .8rem 1.2rem;padding:0;">{bullets_html}</ul>
    <table>
      <thead><tr><th>Claim</th><th>Status</th><th>Evidence Class</th><th>What It Covers</th><th>Source</th></tr></thead>
      <tbody>{claim_rows}</tbody>
    </table>
    {diff_block}
  </section>

  <section class="card">
    <h2>Sections Matrix (9 Required Declarations)</h2>
    <table>
      <thead><tr><th>Section</th><th>Status</th><th>Present</th><th>Missing</th><th>Detail</th></tr></thead>
      <tbody>{sec_rows}</tbody>
    </table>
  </section>

  <section class="card" id="bomPanel">
    <h2>Bill of Materials &mdash; ORDER vs FABRICATE / PRINT</h2>
    <p class="muted">Catalogue designations and ISO standards only. No vendor prices, links, stock, or invented SKUs.</p>
    <div class="grid-2">
      <div>
        <h3 style="margin:.2rem 0 .4rem;font-size:.86rem;">ORDER ({manifest.bom.order_count})</h3>
        <table>
          <thead><tr><th>Qty</th><th>Part ID</th><th>Order As (Designation)</th><th>Role</th></tr></thead>
          <tbody>{order_rows}</tbody>
        </table>
      </div>
      <div>
        <h3 style="margin:.2rem 0 .4rem;font-size:.86rem;">FABRICATE / PRINT ({manifest.bom.fabricate_print_count})</h3>
        <table>
          <thead><tr><th>Qty</th><th>Part ID</th><th>Process / Detail</th></tr></thead>
          <tbody>{fab_rows}</tbody>
        </table>
      </div>
    </div>
    {missing_bom_html}
  </section>

  <section class="card" id="harnessPanel">
    <h2>Wiring Harness &amp; WireViz</h2>
    {harness_html}
  </section>

  <section class="card grid-2">
    <div>
      <h2>Firmware &amp; Configuration</h2>
      {fw_meta_html}
      {param_previews or "<p class='muted'>No firmware config or binary files included.</p>"}
    </div>
    <div>
      <h2>Fork Locally</h2>
      <p class="muted">Creates a local derivative copy under this workspace with <code>parent_package_sha256</code> and preserved evidence history.</p>
      <form id="pkgForkForm">
        <div class="form-row">
          <div><label for="forkPkgId">New Package ID</label><input id="forkPkgId" value="{pkg_id_q}_fork" required></div>
          <div><label for="forkVersion">Version</label><input id="forkVersion" value="0.1.0" style="width:6.5rem;"></div>
          <div><label for="forkAuthor">Author</label><input id="forkAuthor" value="{html.escape(manifest.provenance.author.name)}" style="width:10rem;"></div>
        </div>
        <div class="form-row">
          <div style="flex:1;"><label for="forkNote">Changelog Note</label><input id="forkNote" value="Local fork from {pkg_id_q}" style="width:100%;"></div>
          <button type="submit" class="btn btn-primary">Create Local Fork</button>
        </div>
      </form>
      <p id="forkStatus" class="muted" style="margin-top:.5rem;"></p>
    </div>
  </section>

  <section class="card">
    <h2>Open Know-How (OKH v1.0) &amp; Unmapped Fields</h2>
    <p class="muted">Fields that cannot be losslessly represented in OKH remain authoritative in <code>device-manifest.json</code>:</p>
    <ul style="margin:.3rem 0 .6rem 1.2rem;padding:0;">{unmapped_html}</ul>
    <details><summary style="cursor:pointer;color:var(--accent);">okh.yaml</summary><pre>{html.escape(okh_text)}</pre></details>
  </section>
</main>

<script>
const PKG_ID = {json.dumps(manifest.package_id)};

document.getElementById("pkgForkForm").addEventListener("submit", async (e) => {{
  e.preventDefault();
  const st = document.getElementById("forkStatus");
  st.textContent = "Creating local fork...";
  try {{
    const resp = await fetch("/api/device-package/fork", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{
        source_package_id: PKG_ID,
        new_package_id: document.getElementById("forkPkgId").value.trim(),
        version: document.getElementById("forkVersion").value.trim() || "0.1.0",
        author_name: document.getElementById("forkAuthor").value.trim(),
        note: document.getElementById("forkNote").value.trim() || "Local fork",
      }}),
    }});
    const out = await resp.json();
    if (!resp.ok || !out.ok) {{
      st.textContent = "Fork error: " + (out.error || "failed");
      return;
    }}
    window.location.href = out.page_url;
  }} catch (err) {{
    st.textContent = "Fork error: " + err.message;
  }}
}});

document.getElementById("pkgImportInput").addEventListener("change", async (e) => {{
  const file = e.target.files && e.target.files[0];
  e.target.value = "";
  if (!file) return;
  const hint = document.getElementById("pkg3dHint");
  hint.textContent = "Importing " + file.name + "...";
  try {{
    const data_url = await new Promise((resolve, reject) => {{
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error("failed to read package"));
      reader.readAsDataURL(file);
    }});
    const resp = await fetch("/api/device-package/import", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{filename: file.name, data_url}}),
    }});
    const out = await resp.json();
    if (!resp.ok || !out.ok) {{
      hint.textContent = "Import rejected: " + (out.error || "validation failed");
      return;
    }}
    window.location.href = out.page_url;
  }} catch (err) {{
    hint.textContent = "Import failed: " + err.message;
  }}
}});

(async function init3D() {{
  const canvas = document.getElementById("pkgView3d");
  const hint = document.getElementById("pkg3dHint");
  let scene;
  try {{
    const resp = await fetch("/api/device-package/scene?id=" + encodeURIComponent(PKG_ID));
    scene = await resp.json();
  }} catch (err) {{
    hint.textContent = "Failed to load 3D geometry.";
    return;
  }}
  if (!scene || !scene.objects || !scene.objects.length) {{
    hint.textContent = "No 3D solid meshes in assembly.";
    return;
  }}
  const gl = canvas.getContext("webgl", {{antialias: true, depth: true}});
  if (!gl) {{
    hint.textContent = scene.objects.length + " solids (WebGL unavailable in this browser).";
    return;
  }}
  const bounds = scene.bounds_m || {{minimum: [-0.2,-0.2,-0.2], maximum: [0.2,0.2,0.2]}};
  const centre = [0,1,2].map(i => (bounds.minimum[i] + bounds.maximum[i]) / 2);
  const span = Math.max(...[0,1,2].map(i => bounds.maximum[i] - bounds.minimum[i]), 1e-3);
  let yaw = -0.9, pitch = 0.42, dist = span * 2.1, explode = 0, spinning = false;
  let dragging = false, lastX = 0, lastY = 0;

  function hexRgb(hex) {{
    const h = (hex || "#8da0b3").replace("#", "");
    return [0,2,4].map(i => parseInt(h.substr(i,2) || "80", 16) / 255);
  }}
  const positions = [], normals = [], colors = [], centroids = [];
  for (const obj of scene.objects) {{
    const rgb = hexRgb(obj.color_hex);
    let cx = 0, cy = 0, cz = 0;
    for (const v of obj.vertices) {{ cx += v[0]; cy += v[1]; cz += v[2]; }}
    const n = obj.vertices.length || 1;
    const oc = [cx/n, cy/n, cz/n];
    const smooth = obj.normals && obj.normals.length === obj.vertices.length;
    for (const tri of obj.triangles) {{
      const a = obj.vertices[tri[0]], b = obj.vertices[tri[1]], c = obj.vertices[tri[2]];
      const u = [b[0]-a[0], b[1]-a[1], b[2]-a[2]], w = [c[0]-a[0], c[1]-a[1], c[2]-a[2]];
      let nx = u[1]*w[2]-u[2]*w[1], ny = u[2]*w[0]-u[0]*w[2], nz = u[0]*w[1]-u[1]*w[0];
      const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
      for (let k = 0; k < 3; k++) {{
        const v = [a,b,c][k], nm = smooth ? obj.normals[tri[k]] : [nx,ny,nz];
        positions.push(v[0],v[1],v[2]); normals.push(nm[0],nm[1],nm[2]);
        colors.push(rgb[0],rgb[1],rgb[2]); centroids.push(oc[0],oc[1],oc[2]);
      }}
    }}
  }}
  const count = positions.length / 3;
  const VS = `attribute vec3 aPos,aNormal,aColor,aCentroid; uniform mat4 uProj,uView; uniform float uExplode; uniform vec3 uCentre; varying vec3 vN,vC; void main(){{ vec3 p=aPos+(aCentroid-uCentre)*uExplode; vN=aNormal; vC=aColor; gl_Position=uProj*uView*vec4(p,1.0); }}`;
  const FS = `precision mediump float; varying vec3 vN,vC; void main(){{ vec3 N=normalize(vN); vec3 L=normalize(vec3(0.4,-0.5,0.8)); float d=max(abs(dot(N,L)),0.22); gl_FragColor=vec4(vC*(0.35+0.65*d),1.0); }}`;
  function compile(t, s) {{ const sh = gl.createShader(t); gl.shaderSource(sh, s); gl.compileShader(sh); return sh; }}
  const prog = gl.createProgram();
  gl.attachShader(prog, compile(gl.VERTEX_SHADER, VS));
  gl.attachShader(prog, compile(gl.FRAGMENT_SHADER, FS));
  gl.linkProgram(prog); gl.useProgram(prog);
  function bind(name, arr) {{
    const buf = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(arr), gl.STATIC_DRAW);
    const loc = gl.getAttribLocation(prog, name);
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
  }}
  bind("aPos", positions); bind("aNormal", normals); bind("aColor", colors); bind("aCentroid", centroids);
  gl.enable(gl.DEPTH_TEST);
  const uProj = gl.getUniformLocation(prog, "uProj");
  const uView = gl.getUniformLocation(prog, "uView");
  const uExplode = gl.getUniformLocation(prog, "uExplode");
  const uCentre = gl.getUniformLocation(prog, "uCentre");
  function persp(fovy, asp, n, f) {{ const k=1/Math.tan(fovy/2); return [k/asp,0,0,0,0,k,0,0,0,0,(f+n)/(n-f),-1,0,0,2*f*n/(n-f),0]; }}
  function lookAt(e, t, up) {{
    const z=[e[0]-t[0],e[1]-t[1],e[2]-t[2]]; let l=Math.hypot(...z)||1; z.forEach((_,i)=>z[i]/=l);
    const x=[up[1]*z[2]-up[2]*z[1],up[2]*z[0]-up[0]*z[2],up[0]*z[1]-up[1]*z[0]]; l=Math.hypot(...x)||1; x.forEach((_,i)=>x[i]/=l);
    const y=[z[1]*x[2]-z[2]*x[1],z[2]*x[0]-z[0]*x[2],z[0]*x[1]-z[1]*x[0]];
    return [x[0],y[0],z[0],0,x[1],y[1],z[1],0,x[2],y[2],z[2],0,-(x[0]*e[0]+x[1]*e[1]+x[2]*e[2]),-(y[0]*e[0]+y[1]*e[1]+y[2]*e[2]),-(z[0]*e[0]+z[1]*e[1]+z[2]*e[2]),1];
  }}
  function draw() {{
    const w = Math.max(1, Math.floor(canvas.clientWidth * devicePixelRatio));
    const h = Math.max(1, Math.floor(canvas.clientHeight * devicePixelRatio));
    if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
    gl.viewport(0, 0, w, h); gl.clearColor(0.04, 0.06, 0.09, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const eye = [centre[0]+dist*Math.cos(pitch)*Math.cos(yaw), centre[1]+dist*Math.cos(pitch)*Math.sin(yaw), centre[2]+dist*Math.sin(pitch)];
    gl.uniformMatrix4fv(uProj, false, persp(0.85, Math.max(0.2, w/h), span*0.01, span*40));
    gl.uniformMatrix4fv(uView, false, lookAt(eye, centre, [0,0,1]));
    gl.uniform1f(uExplode, explode); gl.uniform3fv(uCentre, centre);
    gl.drawArrays(gl.TRIANGLES, 0, count);
  }}
  canvas.addEventListener("pointerdown", e => {{ dragging=true; lastX=e.clientX; lastY=e.clientY; canvas.setPointerCapture(e.pointerId); }});
  canvas.addEventListener("pointermove", e => {{ if(!dragging) return; yaw+=(e.clientX-lastX)*0.01; pitch=Math.max(-1.5,Math.min(1.5,pitch+(e.clientY-lastY)*0.01)); lastX=e.clientX; lastY=e.clientY; draw(); }});
  canvas.addEventListener("pointerup", () => {{ dragging=false; }});
  canvas.addEventListener("wheel", e => {{ e.preventDefault(); dist=Math.max(span*0.3,Math.min(span*8,dist+e.deltaY*span*0.002)); draw(); }}, {{passive:false}});
  document.getElementById("pkgFit").onclick = () => {{ yaw=-0.9; pitch=0.42; dist=span*2.1; explode=0; draw(); }};
  document.getElementById("pkgExplode").onclick = () => {{ explode = explode > 0 ? 0 : 0.45; draw(); }};
  document.getElementById("pkgSpin").onclick = () => {{ spinning=!spinning; if(spinning) requestAnimationFrame(function s(){{ if(!spinning) return; yaw+=0.006; draw(); requestAnimationFrame(s); }}); }};
  new ResizeObserver(draw).observe(canvas);
  draw();
  hint.textContent = scene.objects.length + " solids · drag to orbit · wheel to zoom";
}})();
</script>
</body>
</html>
"""
    return doc.encode("utf-8")


__all__ = [
    "INDEX_SCHEMA_ID",
    "load_package_index",
    "load_saved_import_report",
    "package_store_dir",
    "record_package_in_index",
    "render_device_package_page",
    "render_package_index_page",
    "resolve_local_package",
]
