"""Standalone offline review app for verified analytic assembly traces.

Renders a local full-viewport WebGL review application with procedure,
inspector, and acceptance panels. Display primitives are review aids; verified
AABBs remain the engineering envelope. No CDN or network runtime is used.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import hashlib
import html
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


_STATIC_DIR = Path(__file__).resolve().parent / "static_viewer"


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    ).encode()


def _canonical_hash(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "as_dict"):
        result = value.as_dict()
        if isinstance(result, Mapping):
            return dict(result)
    if hasattr(value, "model_dump"):
        result = value.model_dump(mode="json")
        if isinstance(result, Mapping):
            return dict(result)
    if is_dataclass(value):
        result = asdict(value)
        if isinstance(result, Mapping):
            return dict(result)
    raise TypeError(f"cannot serialize {type(value).__name__} as viewer data")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _aabb_from_center_size(center: list[float], size: list[float]) -> dict[str, list[float]]:
    half = [0.5 * float(size[i]) for i in range(3)]
    return {
        "minimum_m": [float(center[i]) - half[i] for i in range(3)],
        "maximum_m": [float(center[i]) + half[i] for i in range(3)],
    }


def _normalise_scene(scene: Any) -> dict[str, Any]:
    if isinstance(scene, (str, Path)):
        scene = _load_json(Path(scene))
    record = _mapping(scene)
    if "scene" in record and isinstance(record["scene"], Mapping):
        record = dict(record["scene"])

    raw_objects = record.get("objects")
    if isinstance(raw_objects, list) and raw_objects:
        objects: list[dict[str, Any]] = []
        for item in raw_objects:
            if not isinstance(item, Mapping) or not isinstance(item.get("bounds"), Mapping):
                raise ValueError("every viewer scene object requires analytic AABB bounds")
            objects.append(dict(item))
        normalised = dict(record)
        normalised["objects"] = objects
        normalised["adapter"] = str(record.get("adapter", "analytic_aabb"))
        return normalised

    raw_objects = record.get("scene_objects")
    if not isinstance(raw_objects, list) or not raw_objects:
        raise ValueError("viewer requires a scene manifest with at least one object")
    objects = []
    for item in raw_objects:
        if not isinstance(item, Mapping):
            raise ValueError("scene object must be a mapping")
        center = item["pose"]["position_m"]
        size = item["geometry"]["bounding_box_m"]
        objects.append(
            {
                "object_id": item["id"],
                "category": item.get("kind", "component"),
                "label": item.get("label", item["id"]),
                "color_hex": item.get("color_hex", "#6C91B2"),
                "bounds": _aabb_from_center_size(list(center), list(size)),
                "support": item.get("support"),
                "display": item.get("display"),
                "collision_enabled": True,
            }
        )

    normalised = {
        "schema_version": str(record.get("schema_version", "1.0")),
        "scene_id": str(record.get("scene_id", "analytic_scene")),
        "seed": int(record.get("seed", 0)),
        "frame": str(record.get("frame", "world")),
        "length_unit": "m",
        "adapter": "analytic_aabb",
        "description": str(record.get("description", "analytic AABB scene")),
        "objects": objects,
    }
    if isinstance(record.get("camera"), Mapping):
        normalised["camera"] = dict(record["camera"])
    if isinstance(record.get("workspace_surface"), Mapping):
        normalised["workspace_surface"] = dict(record["workspace_surface"])
    if isinstance(record.get("drive_train"), Mapping):
        normalised["drive_train"] = dict(record["drive_train"])
    return normalised


def _normalise_trace(trace: Any) -> list[dict[str, Any]]:
    if isinstance(trace, (str, Path)):
        trace = _load_json(Path(trace))
    if isinstance(trace, Mapping):
        trace = trace.get("trace", trace.get("records"))
    if not isinstance(trace, Iterable) or isinstance(trace, (str, bytes, Mapping)):
        raise ValueError("viewer requires an operation trace")
    records = [_mapping(item) for item in trace]
    if not records:
        raise ValueError("viewer requires a non-empty operation trace")
    return records


def _safe_json(value: Any) -> str:
    return (
        json.dumps(value, sort_keys=True, ensure_ascii=True)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _compact_acceptance(review: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(review, Mapping):
        return {}
    acceptance = review.get("acceptance")
    if not isinstance(acceptance, Mapping):
        return dict(review)
    results = []
    for item in acceptance.get("results") or []:
        if not isinstance(item, Mapping):
            continue
        results.append(
            {
                "criterion_id": item.get("criterion_id"),
                "status": item.get("status"),
                "detail": item.get("detail")
                or item.get("message")
                or item.get("criterion_id"),
                "passed": item.get("status") == "pass",
            }
        )
    return {
        "run_id": review.get("run_id"),
        "scene_hash": review.get("scene_hash"),
        "trace_hash": review.get("trace_hash"),
        "acceptance": {
            "passed_count": acceptance.get("passed_count", 0),
            "failed_count": acceptance.get("failed_count", 0),
            "results": results,
        },
        "assumptions": list(review.get("assumptions") or []),
    }


def _read_static(name: str) -> str:
    path = _STATIC_DIR / name
    return path.read_text(encoding="utf-8")


def _document(
    scene: dict[str, Any],
    trace: list[dict[str, Any]],
    *,
    title: str,
    scene_hash: str,
    trace_hash: str,
    assumptions: list[str],
    review: Mapping[str, Any] | None,
) -> str:
    verified = all(record.get("status") == "pass" for record in trace)
    status = "pass" if verified else "fail"
    status_label = "verified" if verified else "unverified"
    compact = _compact_acceptance(review)
    compact.setdefault("scene_hash", scene_hash)
    compact.setdefault("trace_hash", trace_hash)
    compact.setdefault("assumptions", assumptions)
    assumptions_html = "".join(f"<li>{html.escape(item)}</li>" for item in assumptions)
    css = _read_static("app.css")
    js = _read_static("app.js")
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title>
<style>
{css}
</style>
</head>
<body>
<div class="app" id="app">
  <header class="topbar">
    <div class="brand">Franklin <span>Review</span></div>
    <div class="run-meta" id="runLabel">local-scene</div>
    <span class="badge {status}">{status_label}</span>
    <div class="top-actions">
      <button id="reset" type="button">Reset camera</button>
    </div>
  </header>
  <div class="workspace">
    <aside class="panel" aria-label="Procedure">
      <div class="panel-header"><h2>Procedure</h2><span class="muted" id="stepStatus"></span></div>
      <div class="panel-body" id="stepList"></div>
    </aside>
    <section class="viewport-shell" aria-label="Assembly viewport">
      <div class="canvas-wrap">
        <canvas id="viewer" aria-label="Interactive solid analytic assembly on a workbench"></canvas>
        <div class="hud"><span id="hudHint" role="status"></span></div>
      </div>
      <div class="toolbar">
        <button id="previous" type="button">Prev</button>
        <button id="next" type="button">Next</button>
        <label for="step">Step <input id="step" type="range" min="0" max="{len(trace) - 1}" value="0"></label>
        <label for="explode">Explode</label>
        <input id="explode" type="range" min="0" max="100" value="0">
        <span class="muted">analytic AABB</span>
      </div>
    </section>
    <aside class="panel right" aria-label="Inspector">
      <div class="panel-header">
        <div class="tabs" role="tablist">
          <button type="button" class="active" data-tab="inspectPane">Inspect</button>
          <button type="button" data-tab="partsPane">Parts</button>
          <button type="button" data-tab="verifyPane">Verify</button>
          <button type="button" data-tab="aboutPane">About</button>
        </div>
      </div>
      <div class="panel-body">
        <div id="inspectPane" class="tab-pane active"></div>
        <div id="partsPane" class="tab-pane">
          <input id="componentSearch" class="search" type="search" placeholder="Filter parts" aria-label="Filter parts">
          <div id="componentList"></div>
        </div>
        <div id="verifyPane" class="tab-pane"></div>
        <div id="aboutPane" class="tab-pane">
          <p class="muted">Offline review app. No CDN. Geometry remains analytic review solids inside verified envelopes.</p>
          <ul>{assumptions_html}</ul>
          <p class="hash" id="sceneHash"></p>
          <p class="hash" id="traceHash"></p>
        </div>
      </div>
    </aside>
  </div>
  <footer class="statusbar">
    <span>Adapter: analytic_aabb</span>
    <span>Objects: {len(scene["objects"])}</span>
    <span>Trace steps: {len(trace)}</span>
    <span>Human review required</span>
  </footer>
</div>
<script id="sceneData" type="application/json">{_safe_json(scene)}</script>
<script id="traceData" type="application/json">{_safe_json(trace)}</script>
<script id="reviewData" type="application/json">{_safe_json(compact)}</script>
<script>
{js}
</script>
</body>
</html>
"""


def render_viewer(
    scene: Any,
    trace: Any,
    output_dir: str | Path,
    *,
    title: str = "Franklin Review",
    assumptions: Iterable[str] = (),
    review: Mapping[str, Any] | None = None,
) -> Path:
    """Render an offline review app and a provenance manifest.

    The renderer accepts adapter models or their JSON representation. It never
    contacts a CDN and never upgrades analytic geometry into a claim about
    external CAD, physics, or rendering engines.
    """

    scene_record = _normalise_scene(scene)
    trace_records = _normalise_trace(trace)
    resolved_assumptions = list(assumptions) or [
        "Geometry is shown as deterministic analytic solids bounded by verified AABBs.",
        "Optional display cylinders/boxes are review aids inside those envelopes.",
        "Trace replay is symbolic and is not a rigid-body simulation.",
        "Human review is required before physical use.",
    ]
    scene_hash = _canonical_hash(scene_record)
    trace_hash = _canonical_hash(trace_records)
    review_payload = dict(review or {})
    review_payload.setdefault("scene_hash", scene_hash)
    review_payload.setdefault("trace_hash", trace_hash)
    review_payload.setdefault("assumptions", resolved_assumptions)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    html_path = root / "viewer.html"
    html_path.write_text(
        _document(
            scene_record,
            trace_records,
            title=title,
            scene_hash=scene_hash,
            trace_hash=trace_hash,
            assumptions=resolved_assumptions,
            review=review_payload,
        ),
        encoding="utf-8",
        newline="\n",
    )
    verified = all(record.get("status") == "pass" for record in trace_records)
    if isinstance(review, Mapping) and review.get("session_status") == "verified":
        verified = True
    elif isinstance(review, Mapping) and review.get("session_status") in {
        "blocked",
        "budget_exhausted",
        "open",
    }:
        verified = False
    has_bench = isinstance(scene_record.get("workspace_surface"), Mapping)
    manifest = {
        "schema_version": "1.0",
        "renderer": "native_webgl_review_app_v2",
        "adapter": "analytic_aabb",
        "offline": True,
        "workbench": has_bench,
        "app_shell": True,
        "source_scene_sha256": scene_hash,
        "source_trace_sha256": trace_hash,
        "files": {html_path.name: _file_hash(html_path)},
        "validation": {
            "status": "pass" if verified else "fail",
            "all_operations_verified": verified,
        },
        "assumptions": resolved_assumptions,
        "human_review_status": "required",
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return root


__all__ = ["render_viewer"]
