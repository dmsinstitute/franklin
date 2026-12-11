"""Studio page for the DMS Institute FEL world model.

The graph is compiled FEL, not a decorative knowledge map. A node the checker
refused is refused; Lean missing stays missing; ``physical_validation`` is
always false. Self-contained: no CDN.
"""

from __future__ import annotations

from .science_pages import SHARED_STYLE

_BODY = r"""
<header class="top">
  <h1>FEL</h1>
  <span class="ver">DMS Institute</span>
  <span class="ver" id="worldSha">sha —</span>
  <span class="ver" id="worldOk">—</span>
  <span class="spacer"></span>
  <a href="/">Home</a>
  <a href="/studio">Studio</a>
  <a href="/neural-field">Neural field</a>
</header>
<main>
  <p class="lede">FEL is the Institute’s formal knowledge language: plain-English
    definitions compiled into a typed AST, stored as JSON, and optionally emitted
    as Lean. A world model is a hierarchy of causal relations — primitives near
    the origin, derived concepts outward — not a conventional fact graph.
    This local page is a workstation compiler. The published Institute model is
    at <a href="https://dmsinstitute.org/fel/">dmsinstitute.org/fel/</a>.
    The graph is an IDE for constructing and debugging theories. It is not
    <code>physical_validation</code>.</p>

  <div class="fel-shell">
    <section class="graph-card">
      <h2>World model</h2>
      <p class="note">Hyperbolic (Poincaré disk) layout of the dependency DAG.
        Click a concept to inspect its FEL, parse, dependents, and Lean stub.</p>
      <svg id="disk" viewBox="-1.2 -1.2 2.4 2.4" role="img"
           aria-label="FEL world-model dependency graph"></svg>
      <p class="note" id="layoutMeta"></p>
    </section>
    <section class="inspect-card">
      <h2>Concept</h2>
      <p class="note" id="inspectEmpty">Select a node.</p>
      <div id="inspect" hidden></div>
    </section>
  </div>

  <section>
    <h2>Compile FEL</h2>
    <p class="note">The parser and checker decide. An LLM may author source when
      <code>FRANKLIN_LLM_URL</code> is set; otherwise paste FEL. Changing a
      foundational definition flags every dependent for review.</p>
    <div class="controls">
      <span class="stat"><span class="k">LLM</span>
        <span class="v small" id="llmStatus">—</span></span>
      <span class="stat"><span class="k">Lean</span>
        <span class="v small" id="leanStatus">—</span></span>
    </div>
    <textarea class="eq" id="felSource" spellcheck="false"
      placeholder="concept example:&#10;    means: Example is a signal."></textarea>
    <div class="row">
      <button type="button" class="primary" id="btnCompile">Compile source</button>
      <button type="button" id="btnPropose">LLM propose</button>
      <button type="button" id="btnReset">Reload seed</button>
      <button type="button" id="btnSave">Save JSON</button>
    </div>
    <pre class="diag" id="diag"></pre>
  </section>
</main>
"""

_EXTRA = r"""
.fel-shell {
  display:grid; grid-template-columns:minmax(0,1.4fr) minmax(18rem,0.9fr);
  gap:1rem; align-items:stretch;
}
@media (max-width:960px) { .fel-shell { grid-template-columns:1fr; } }
.graph-card svg {
  width:100%; height:min(72vh, 640px); background:var(--bg0);
  border:1px solid var(--line); border-radius:10px;
}
.inspect-card { min-height:24rem; }
.inspect-card dl {
  display:grid; grid-template-columns:7.5rem 1fr; gap:.35rem .7rem;
  font-size:.8rem; margin:.4rem 0 0;
}
.inspect-card dt { color:var(--mute); }
.inspect-card dd { margin:0; }
.inspect-card pre {
  white-space:pre-wrap; word-break:break-word; max-height:14rem; overflow:auto;
  margin:.35rem 0 0;
}
.row { display:flex; flex-wrap:wrap; gap:.5rem; margin:.7rem 0 .4rem; }
button {
  background:var(--bg1); color:var(--text); border:1px solid var(--line-strong);
  border-radius:var(--radius); padding:.35rem .7rem; font:0.78rem var(--font);
  cursor:pointer;
}
button.primary { background:var(--select); border-color:transparent; color:#fff; }
button:hover { filter:brightness(1.08); }
.diag {
  min-height:2.4rem; margin:.4rem 0 0; color:var(--dim);
}
.node-prim { fill:#2a9d8f; }
.node-axiom { fill:#3b82f6; }
.node-definition { fill:#c4a35a; }
.node-theorem { fill:#fbbf24; }
.node-observation { fill:#a78bfa; }
.node-review { stroke:#f87171; stroke-width:0.035; }
.edge { stroke:#424c5c; stroke-width:0.012; fill:none; }
.edge-extra { stroke:#2a9d8f; stroke-width:0.01; stroke-dasharray:0.03 0.025; }
.disk-bound { fill:none; stroke:#2c343f; stroke-width:0.012; }
.label { fill:#eef0f5; font-size:0.055px; font-family: var(--mono);
  pointer-events:none; }
.flag { color:var(--warn); }
"""

_JS = r"""
const esc = (s) => String(s == null ? "" : s)
  .replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");

let SNAP = null;
let SELECTED = null;

async function get(path) {
  const res = await fetch(path, { headers: { Accept: "application/json" } });
  return res.json();
}
async function post(path, body) {
  const res = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json", Accept: "application/json" },
    body: JSON.stringify(body || {}),
  });
  return res.json();
}

function kindClass(kind) {
  if (kind === "primitive") return "node-prim";
  if (kind === "axiom") return "node-axiom";
  if (kind === "theorem") return "node-theorem";
  if (kind === "observation") return "node-observation";
  return "node-definition";
}

function draw() {
  const svg = document.getElementById("disk");
  const layout = SNAP && SNAP.layout;
  if (!layout) { svg.innerHTML = ""; return; }
  const nodes = layout.nodes || {};
  const tree = layout.tree_edges || [];
  const extra = layout.extra_edges || [];
  const parts = ['<circle class="disk-bound" cx="0" cy="0" r="1"/>'];
  const line = (e, cls) => {
    const a = nodes[e.parent], b = nodes[e.child];
    if (!a || !b) return "";
    return '<line class="' + cls + '" x1="' + a.x + '" y1="' + a.y
      + '" x2="' + b.x + '" y2="' + b.y + '"/>';
  };
  extra.forEach((e) => parts.push(line(e, "edge-extra")));
  tree.forEach((e) => parts.push(line(e, "edge")));
  Object.values(nodes).forEach((n) => {
    const r = n.kind === "primitive" || n.kind === "axiom" ? 0.055 : 0.042;
    const review = n.review_flag ? " node-review" : "";
    const sel = n.id === SELECTED ? ' stroke="#eef0f5" stroke-width="0.02"' : "";
    parts.push('<circle class="' + kindClass(n.kind) + review
      + '" data-id="' + esc(n.id) + '" cx="' + n.x + '" cy="' + n.y
      + '" r="' + r + '"' + sel + ' />');
    parts.push('<text class="label" x="' + (n.x + 0.06) + '" y="'
      + (n.y + 0.018) + '">' + esc(n.name) + "</text>");
  });
  svg.innerHTML = parts.join("");
  svg.querySelectorAll("circle[data-id]").forEach((el) => {
    el.addEventListener("click", () => select(el.getAttribute("data-id")));
  });
  document.getElementById("layoutMeta").textContent =
    Object.keys(nodes).length + " concepts · Poincaré disk · extra edges dashed";
}

function conceptById(id) {
  const rows = ((SNAP && SNAP.world && SNAP.world.concepts) || []);
  return rows.find((c) => c.id === id) || null;
}

function dependents(id) {
  const rows = ((SNAP && SNAP.world && SNAP.world.concepts) || []);
  const kids = {};
  rows.forEach((c) => {
    (c.dependencies || []).forEach((dep) => {
      (kids[dep] = kids[dep] || []).push(c.id);
    });
  });
  const seen = [];
  const stack = (kids[id] || []).slice();
  while (stack.length) {
    const current = stack.pop();
    if (seen.indexOf(current) >= 0) continue;
    seen.push(current);
    (kids[current] || []).forEach((n) => stack.push(n));
  }
  return seen;
}

function select(id) {
  SELECTED = id;
  const c = conceptById(id);
  const empty = document.getElementById("inspectEmpty");
  const box = document.getElementById("inspect");
  draw();
  if (!c) {
    empty.hidden = false;
    box.hidden = true;
    return;
  }
  empty.hidden = true;
  box.hidden = false;
  const down = dependents(id);
  const flag = c.review_flag
    ? '<p class="flag">Review: ' + esc(c.review_reason || "upstream changed") + "</p>"
    : "";
  box.innerHTML = flag
    + "<dl>"
    + "<dt>Name</dt><dd>" + esc(c.name) + "</dd>"
    + "<dt>Kind</dt><dd>" + esc(c.kind) + "</dd>"
    + "<dt>FEL definition</dt><dd>" + esc(c.fel_definition) + "</dd>"
    + "<dt>Dependencies</dt><dd>" + esc((c.dependencies || []).join(", ") || "—") + "</dd>"
    + "<dt>Dependents</dt><dd>" + esc(down.join(", ") || "—") + "</dd>"
    + "<dt>Constraints</dt><dd>" + esc((c.constraints || []).join("; ") || "—") + "</dd>"
    + "<dt>Unresolved</dt><dd>" + esc((c.unresolved || []).join(", ") || "—") + "</dd>"
    + "<dt>Revision</dt><dd>" + esc(c.revision) + " · "
    + esc((c.content_sha256 || "").slice(0,16)) + "</dd>"
    + "<dt>Lean</dt><dd>" + esc(c.lean_status) + "</dd>"
    + "</dl>"
    + "<p class='note'>Formal parse</p><pre>"
    + esc(JSON.stringify(c.formal_expression, null, 2)) + "</pre>"
    + "<p class='note'>Lean representation</p><pre>"
    + esc(c.lean_representation || "—") + "</pre>";
}

function showDiag(payload) {
  const el = document.getElementById("diag");
  const rows = ((payload.world && payload.world.diagnostics)
    || payload.diagnostics || []);
  const err = payload.error ? [payload.error] : [];
  const lines = err.concat(rows.map((d) => (d.severity || "note")
    + " [" + (d.code || "") + "] " + (d.message || "")));
  el.textContent = lines.join("\n") || (payload.ok ? "compiled" : "");
}

function applySnap(payload) {
  SNAP = payload;
  const world = payload.world || {};
  document.getElementById("worldSha").textContent =
    "sha " + (world.content_sha256 || "").slice(0, 12);
  document.getElementById("worldOk").textContent = world.ok ? "ok" : "unmet";
  document.getElementById("llmStatus").textContent = payload.llm || "—";
  document.getElementById("leanStatus").textContent =
    (payload.lean_available ? "toolchain" : "missing")
    + " / " + (world.lean_status || "—");
  if (!SELECTED && world.concepts && world.concepts.length) {
    SELECTED = "communication";
  }
  draw();
  if (SELECTED) select(SELECTED);
  showDiag(payload);
  if (world.source) {
    const ta = document.getElementById("felSource");
    if (!ta.value.trim()) ta.value = world.source;
  }
}

async function load() {
  applySnap(await get("/api/fel/world"));
}

document.getElementById("btnCompile").addEventListener("click", async () => {
  const source = document.getElementById("felSource").value;
  applySnap(await post("/api/fel/world/compile", { source, adopt: true }));
});
document.getElementById("btnPropose").addEventListener("click", async () => {
  const request = document.getElementById("felSource").value;
  const payload = await post("/api/fel/world/propose", { request });
  if (payload.source) document.getElementById("felSource").value = payload.source;
  if (payload.world && payload.layout) applySnap(payload);
  else showDiag(payload);
});
document.getElementById("btnReset").addEventListener("click", async () => {
  applySnap(await post("/api/fel/world/reset", {}));
});
document.getElementById("btnSave").addEventListener("click", async () => {
  const payload = await post("/api/fel/world/save", {});
  showDiag(payload);
});

load();
"""


def fel_page() -> bytes:
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
        "<title>FEL — DMS Institute</title>"
        f"<style>{SHARED_STYLE}{_EXTRA}</style></head><body>"
        f"{_BODY}<script>{_JS}</script></body></html>"
    ).encode()
