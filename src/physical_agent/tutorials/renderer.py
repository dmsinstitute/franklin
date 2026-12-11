"""Render written and interactive tutorials from one verified trace."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path
from typing import Any, Iterable


def _canonical_hash(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    return hashlib.sha256(data).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalise_trace(trace: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    records = list(trace)
    if not records:
        raise ValueError("tutorial generation requires a verified trace")
    failures = [record for record in records if record.get("status") != "pass"]
    if failures:
        raise ValueError("tutorial generation refuses a trace with failed operations")
    if records[-1].get("acceptance_test") is not True:
        raise ValueError(
            "tutorial generation requires the final trace record to invoke the acceptance test"
        )
    return records


def _markdown(records: list[dict[str, Any]], title: str, mode: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"Mode: **{mode}**",
        "",
        "> Generated from a verified operation trace. Confirm all measurements and "
        "complete the final inspection before physical use.",
        "",
    ]
    for index, record in enumerate(records, start=1):
        name = str(record.get("description") or record["operation_id"].replace("_", " ").title())
        lines.extend([f"## {index}. {name}", ""])
        objects = ", ".join(record.get("objects", [])) or "See operation record"
        tools = ", ".join(record.get("tools", [])) or "No separate tool"
        lines.extend(
            [
                f"- Parts: {objects}",
                f"- Tools: {tools}",
                f"- Verified state: `{record.get('after_hash', record.get('state_hash', 'unknown'))}`",
            ]
        )
        if record.get("torque_nm") is not None:
            lines.append(f"- Torque: {record['torque_nm']} N m")
        checks = record.get("checks") or []
        if checks:
            lines.append("- Inspection: " + "; ".join(str(check) for check in checks))
        warning = record.get("warning")
        if warning:
            lines.append(f"- Warning: {warning}")
        lines.append("")
    lines.extend(
        [
            "## Final inspection",
            "",
            "- Run the scenario acceptance test recorded in the validation report.",
            "- Confirm rail parallelism, full fastener count, carriage travel, and endstop response.",
            "- Record human review before using the build package.",
            "",
        ]
    )
    return "\n".join(lines)


def _interactive_html(records: list[dict[str, Any]], title: str, mode: str) -> str:
    safe_title = html.escape(title)
    payload = json.dumps(records, sort_keys=True, ensure_ascii=True).replace("</", "<\\/")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{safe_title}</title>
<style>
:root {{ color-scheme: light; font-family: system-ui, sans-serif; }}
body {{ max-width: 880px; margin: 2rem auto; padding: 0 1rem; color: #152c47; }}
#stage {{ border: 1px solid #9eb0c3; border-radius: 12px; padding: 1.25rem; background: #f4f7fa; }}
#axis {{ position: relative; height: 160px; margin: 1rem 0; background: #e7ecf1; overflow: hidden; }}
.rail {{ position: absolute; left: 8%; right: 8%; top: 72px; height: 12px; background: #2f5d88; }}
#carriage {{ position: absolute; width: 70px; height: 42px; top: 57px; left: 8%; background: #d97735;
  transition: left .35s ease; border-radius: 4px; }}
button {{ padding: .65rem 1rem; margin-right: .5rem; }}
code {{ overflow-wrap: anywhere; }}
</style>
</head>
<body>
<h1>{safe_title}</h1>
<p>Mode: <strong>{html.escape(mode)}</strong>. This replay is generated from the verified trace.</p>
<div id="stage">
  <h2 id="name"></h2>
  <div id="axis" aria-label="Schematic linear-axis replay">
    <div class="rail"></div><div id="carriage"></div>
  </div>
  <p id="detail"></p><p><code id="state"></code></p>
  <button id="prev">Previous</button><button id="next">Next</button>
</div>
<script>
const trace = {payload};
let index = 0;
function render() {{
  const step = trace[index];
  document.getElementById("name").textContent = `${{index + 1}}. ${{step.description || step.operation_id}}`;
  document.getElementById("detail").textContent =
    `Tools: ${{(step.tools || []).join(", ") || "none"}} | Checks: ${{(step.checks || []).join("; ") || "recorded"}}`;
  document.getElementById("state").textContent = `Verified state: ${{step.after_hash || step.state_hash}}`;
  document.getElementById("carriage").style.left = `${{8 + (index / Math.max(1, trace.length - 1)) * 72}}%`;
  document.getElementById("prev").disabled = index === 0;
  document.getElementById("next").disabled = index === trace.length - 1;
}}
document.getElementById("prev").onclick = () => {{ index = Math.max(0, index - 1); render(); }};
document.getElementById("next").onclick = () => {{ index = Math.min(trace.length - 1, index + 1); render(); }};
render();
</script>
</body>
</html>
"""


def render_tutorial(
    trace: Iterable[dict[str, Any]],
    output_dir: str | Path,
    *,
    title: str,
    mode: str = "beginner",
) -> Path:
    """Write trace-derived Markdown, standalone HTML, and a lineage manifest."""

    if mode not in {"beginner", "expert", "repair", "robot"}:
        raise ValueError(f"unsupported tutorial mode: {mode}")
    records = _normalise_trace(trace)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    markdown_path = root / f"tutorial-{mode}.md"
    html_path = root / f"tutorial-{mode}.html"
    markdown_path.write_text(_markdown(records, title, mode), encoding="utf-8")
    html_path.write_text(_interactive_html(records, title, mode), encoding="utf-8")
    manifest = {
        "schema_version": "1.0",
        "renderer": "verified_trace_html_v0",
        "mode": mode,
        "source_trace_sha256": _canonical_hash(records),
        "files": {
            markdown_path.name: _file_hash(markdown_path),
            html_path.name: _file_hash(html_path),
        },
        "validation": {
            "status": "pass",
            "all_operations_verified": True,
            "final_step_invokes_acceptance_test": (
                records[-1].get("acceptance_test") is True
            ),
        },
        "human_review_status": "required",
        "limitations": ["Blender/video rendering is not implemented in v0.1."],
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return root
